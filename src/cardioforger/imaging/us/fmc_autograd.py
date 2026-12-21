"""CUDA adjoint for the discrete physical FMC impulse formation.

The primal stays in ``form_row``. The VJP gathers from its impulse-bank cotangent
and differentiates the implemented KB table interpolation, class interpolation,
geometry and weights. Fixed bins, masks and pressure visibility have zero VJP.
No continuous Fourier surrogate is used. Higher derivatives are unsupported.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

# Forward tensor layout includes discrete masks and the immutable KB lookup.
_DIFFERENTIABLE = (0, 1, 2, 4, 5, 6, 7, 8, 10, 11, 12, 13)
_WIDTH = 14  # final tensor packs fixed geometry constants plus alpha/slope_sigma


@dataclass(frozen=True)
class ScalarMaterialVJP:
    """Exact local derivative of one complete FMC input w.r.t. a scalar.

    Every trainable dependency of a replaced input must be listed. Derivatives
    contain values for this graph (including trainable-zero controls), never a
    division by its current value. The geometry cache may own immutable bases.
    Delay derivatives also accept exact FP32 bases (such as normalized screen
    draws), avoiding a second FP64 cache copy solely for the adjoint layout.
    """

    input_index: int
    control: torch.Tensor
    derivative: torch.Tensor


@dataclass(frozen=True)
class MaterialDelayReplay:
    """Fixed CUDA bases for replaying the original two delay terms.

    Coefficients are snapshotted by ``attach_impulse_adjoint``. No combined
    delay tensor is retained. Chords use FP64; normalized screen draws use
    FP32, including their original FP32 multiplication before conversion.
    """

    element_chord: torch.Tensor | None = None
    chief_chord: torch.Tensor | None = None
    element_draw: torch.Tensor | None = None
    chief_draw: torch.Tensor | None = None
    delta_s: object = 0.0
    material: object = 0.0
    rms: object = 0.0


def _replay_delays(values, plan, shape):
    chord, screen, indices = plan
    bases = iter(values[i] for i in indices[:-1])
    coefficients = values[indices[-1]]
    delay = coefficients.new_zeros(shape)
    chief = coefficients.new_zeros(shape[0])
    if chord:
        element_chord, chief_chord = next(bases), next(bases)
        # Keep the primal's two multiplications and accumulation order.
        chief += coefficients[1] * (chief_chord * coefficients[0]).double()
        delay += coefficients[1] * (element_chord * coefficients[0]).double()
    if screen:
        element_draw, chief_draw = next(bases), next(bases)
        delay += (element_draw * coefficients[2]).double()
        chief += (chief_draw * coefficients[2]).double()
    return delay, chief


def _delay_replay_plan(replay, tensors, saved):
    """Append only missing bases and one tiny immutable CUDA snapshot."""
    shape = tensors[5].shape
    chord = replay.element_chord is not None
    screen = replay.element_draw is not None
    if not (chord or screen):
        raise ValueError("FMC delay replay requires a cached delay basis")
    bases = []
    for enabled, element, chief, dtype in (
        (chord, replay.element_chord, replay.chief_chord, torch.float64),
        (screen, replay.element_draw, replay.chief_draw, torch.float32),
    ):
        if enabled:
            for basis, expected in ((element, shape), (chief, (shape[0],))):
                if (
                    not isinstance(basis, torch.Tensor)
                    or basis.shape != expected
                    or basis.dtype != dtype
                    or basis.device != tensors[5].device
                    or not basis.is_contiguous()
                ):
                    raise ValueError("Invalid FMC cached delay replay basis")
                bases.append(basis.detach())

    def key(t):
        return (t.untyped_storage()._cdata, t.dtype, t.storage_offset(), t.shape, t.stride())

    existing = {key(t): i for i, t in enumerate(saved)}
    indices = []
    for basis in bases:
        identity = key(basis)
        if identity not in existing:
            existing[identity] = len(saved)
            saved.append(basis)
        indices.append(existing[identity])
    coefficients = [
        torch.as_tensor(value, dtype=torch.float64, device=tensors[5].device)
        for value in (replay.delta_s, replay.material, replay.rms)
    ]
    if any(value.ndim != 0 for value in coefficients):
        raise ValueError("FMC delay replay coefficients must be scalar")
    saved.append(torch.stack(coefficients).detach())
    indices.append(len(saved) - 1)
    return chord, screen, tuple(indices)


_MATERIAL_MODULES = {}


def _material_kernel(index, precision, reduction, specialization=None, *, interpolator="kb6"):
    import cupy

    key = (index, precision, reduction, specialization, interpolator)
    if key not in _MATERIAL_MODULES:
        source = Path(__file__).with_name("fmc_material_adjoint.cu").read_text()
        if specialization is not None:
            mask, pressure, gaussian, codes = specialization
            definitions = dict(
                COUNT=len(codes),
                MASK=mask,
                PRESSURE=pressure,
                GAUSSIAN=gaussian,
                CODES="{" + ",".join(map(str, codes)) + "}",
            )
            source = (
                "\n".join(
                    f"#define MATERIAL_SPECIAL_{name} {value}"
                    for name, value in definitions.items()
                )
                + "\n"
                + source
            )
        _MATERIAL_MODULES[key] = cupy.RawModule(
            code=source,
            options=("--std=c++17", "--fmad=false")
            + (("-DMATERIAL_FLOAT32",) if precision == "fp32" else ())
            + (("-DMATERIAL_PARTIALS",) if reduction == "partial" else ())
            + (("-DFMC_INTERPOLATOR_CUBIC4",) if interpolator == "cubic4" else ()),
        )
    return _MATERIAL_MODULES[key].get_function("form_row_material_backward")


class _ImpulseAdjoint(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, records, all_inputs, material_plan, *inputs):
        ctx.records = records
        ctx.all_inputs = all_inputs
        (
            ctx.material_indices,
            ctx.material_precision,
            ctx.material_reduction,
            ctx.material_specialize,
            ctx.interpolator,
            ctx.general_precision,
            ctx.delay_replay,
        ) = material_plan
        ctx.save_for_backward(*inputs)
        return bank

    @staticmethod
    @once_differentiable
    def backward(ctx, cotangent):
        import cupy

        from .realism_propagation import _cuda_module

        values = ctx.saved_tensors
        cotangent = cotangent.contiguous()
        index = cotangent.device.index or 0
        gradients = []
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            cotangent_array = cupy.from_dlpack(cotangent.detach())
            for chunk, rows in enumerate(ctx.records):
                tensors = list(values[chunk * _WIDTH : (chunk + 1) * _WIDTH])
                if ctx.delay_replay is not None:
                    tensors[5], tensors[6] = _replay_delays(
                        values, ctx.delay_replay, (len(tensors[0]), len(tensors[8]))
                    )
                requested = {
                    i
                    for i in _DIFFERENTIABLE
                    if (ctx.all_inputs or ctx.needs_input_grad[4 + chunk * _WIDTH + i])
                    and i not in ctx.material_indices
                }
                material_count = len(ctx.material_indices)
                fast_general = ctx.general_precision == "fp32" and all(
                    int(constants[9]) == 0 for _offset, _count, constants in rows
                )
                compact_kernel = (
                    bool(material_count) or ctx.interpolator == "cubic4" or fast_general
                )
                partial = material_count and ctx.material_reduction == "partial"
                max_blocks = max(
                    (
                        min((int(constants[0]) * int(constants[4]) + 255) // 256, 4096)
                        for _offset, _count, constants in rows
                    ),
                    default=0,
                )
                material_grads = torch.zeros(
                    (max_blocks, 10) if partial else material_count,
                    dtype=torch.float64,
                    device=cotangent.device,
                )
                codes = ()
                if material_count:
                    derivatives = values[_WIDTH + material_count : _WIDTH + 2 * material_count]
                    pointers = torch.tensor(
                        [t.data_ptr() for t in derivatives],
                        dtype=torch.uint64,
                        device=cotangent.device,
                    )
                    codes = [
                        i | (16 if i in (5, 6) and derivative.dtype == torch.float32 else 0)
                        for i, derivative in zip(ctx.material_indices, derivatives, strict=True)
                    ]
                    input_indices = torch.tensor(
                        codes,
                        dtype=torch.int32,
                        device=cotangent.device,
                    )
                elif compact_kernel:
                    # The compact shader also supports general/count-zero VJPs.
                    # These pointers are never read with a zero descriptor count.
                    pointers = torch.empty(1, dtype=torch.uint64, device=cotangent.device)
                    input_indices = torch.empty(1, dtype=torch.int32, device=cotangent.device)
                mask = sum(1 << i for i in requested)
                specialization = None
                if compact_kernel and ctx.material_specialize and rows:
                    modes = {(int(c[8]), int(c[9])) for _offset, _count, c in rows}
                    if len(modes) == 1:
                        pressure, gaussian = next(iter(modes))
                        specialization = mask, pressure, gaussian, tuple(codes)
                kernel = (
                    _material_kernel(
                        index,
                        ctx.material_precision
                        if material_count
                        else ("fp32" if fast_general else "fp64"),
                        ctx.material_reduction if material_count else "atomic",
                        specialization,
                        interpolator=ctx.interpolator,
                    )
                    if compact_kernel
                    else _cuda_module(index).get_function("form_row_backward")
                )
                grads = {i: torch.zeros_like(tensors[i]) for i in requested}
                # Masked outputs must never be accessed by the kernel. Supply
                # valid dummy addresses instead of allocating dense unused
                # source/element delay and shadow cotangent arrays.
                dummy = {
                    dtype: torch.empty(1, dtype=dtype, device=cotangent.device)
                    for dtype in (torch.float32, torch.float64)
                }
                # All source/gradient addresses are invariant across transmit
                # rows. Export them once; a row is only a view of the common
                # cotangent allocation, with no tensor copy or numerical work.
                input_arrays = [cupy.from_dlpack(t.detach()) for t in tensors[:13]]
                gradient_arrays = [
                    cupy.from_dlpack(grads.get(i, dummy[tensors[i].dtype])) for i in _DIFFERENTIABLE
                ]
                material_args = (
                    (
                        cupy.from_dlpack(pointers),
                        cupy.from_dlpack(input_indices),
                        np.int32(material_count),
                        cupy.from_dlpack(material_grads),
                    )
                    if compact_kernel
                    else ()
                )
                packed_mask = np.uint32(mask)
                for offset, count, constants in rows:
                    args = (
                        *input_arrays,
                        cotangent_array[offset : offset + count],
                        *gradient_arrays,
                        *constants,
                        packed_mask,
                        *material_args,
                    )
                    work = int(constants[0]) * int(constants[4])
                    if work:
                        kernel(
                            (min((work + 255) // 256, 4096 if material_count else 1 << 20),),
                            (256,),
                            tuple(args),
                        )
                if partial:
                    material_grads = material_grads.sum(0)
                    if 13 in grads:
                        grads[13][2:4].add_(material_grads[8:10])
                gradients.extend(
                    grads.get(i) if ctx.needs_input_grad[4 + chunk * _WIDTH + i] else None
                    for i in range(_WIDTH)
                )
                if material_count:
                    controls = values[_WIDTH : _WIDTH + material_count]
                    gradients.extend(
                        material_grads[k].to(control.dtype) for k, control in enumerate(controls)
                    )
                    gradients.extend([None] * material_count)
                gradients.extend([None] * (len(values) - _WIDTH - 2 * material_count))
        return cotangent, None, None, None, *gradients


def attach_impulse_adjoint(
    bank,
    records,
    inputs,
    *,
    all_inputs=False,
    material_vjps=None,
    material_precision="fp32",
    material_reduction="atomic",
    material_specialize=True,
    interpolator="kb6",
    general_precision="fp32",
    delay_replays=None,
):
    """Attach the CUDA VJP without retaining the multi-GB primal bank.

    Only requested input cotangents are allocated/written. ``all_inputs=True`` retains the original
    all-output kernel path for bounded checks; unrequested cotangents remain excluded from the
    returned autograd graph. Compact material contractions use FP32 local tap sums by default,
    retaining FP64 phase/delay arithmetic and global scalar reductions. ``material_precision=
    "fp64"`` retains double local sums for checks and debugging. Private block partials are
    available via ``material_reduction="partial"`` for explicit contention checks. The default
    retains the measured atomic path. Compile-time requested masks and descriptor layouts remove
    dense spatial work and local-array spills. ``material_specialize=False`` retains the dynamic
    compact kernel for checks and debugging. ``interpolator`` is snapshotted per graph; callers must
    match it to the primal and its Fourier correction. The opt-in cubic4 family retains guard6 and
    the original bounds. Physical general VJPs use FP32 local tap contractions with FP64 phase and
    global geometry accumulation. ``general_precision="fp64"`` retains the original KB6 general
    shader; Gaussian wavefront VJPs keep FP64 local sums. ``delay_replays`` replaces combined
    fixed-geometry delay storage with CUDA replay from immutable cached bases. Coefficients are
    snapshotted per graph; FP64 material/debug and all-output checks retain the saved primals.
    """
    if interpolator not in ("kb6", "cubic4"):
        raise ValueError("FMC interpolator must be kb6 or cubic4")
    if general_precision not in ("fp32", "fp64"):
        raise ValueError("FMC general precision must be fp32 or fp64")
    if not isinstance(material_specialize, bool):
        raise ValueError("FMC material specialization must be bool")
    if material_reduction not in ("partial", "atomic"):
        raise ValueError("FMC material reduction must be partial or atomic")
    if material_precision not in ("fp32", "fp64"):
        raise ValueError("FMC material precision must be fp32 or fp64")
    if material_vjps is not None and len(material_vjps) != len(records):
        raise ValueError("FMC material descriptors must match source chunks")
    if delay_replays is not None and len(delay_replays) != len(records):
        raise ValueError("FMC delay replay descriptors must match source chunks")
    if torch.is_grad_enabled() and (
        any(t.requires_grad for t in inputs)
        or (
            material_vjps is not None
            and any(entry.control.requires_grad for group in material_vjps for entry in group)
        )
    ):
        # Each context saves one source chunk. Saved-tensor CPU offloading can
        # then reload/release each chunk independently instead of materializing
        # every dense delay/shadow matrix at the beginning of backward. Reverse
        # attachment preserves the original ascending chunk accumulation order.
        for chunk in reversed(range(len(records))):
            tensors = inputs[chunk * _WIDTH : (chunk + 1) * _WIDTH]
            material = () if material_vjps is None else material_vjps[chunk]
            if material and any(tensors[i].requires_grad for i in (0, 2, 8, 10, 11, 12)):
                raise ValueError("Compact FMC material VJP requires fixed geometry")
            if len(material) > 8:
                raise ValueError(
                    "FMC compact material VJP supports at most eight local derivatives"
                )
            for entry in material:
                if entry.input_index not in (1, 4, 5, 6):
                    raise ValueError(
                        "FMC compact material input must be amplitude, pressure or delay"
                    )
                value = tensors[entry.input_index]
                if (
                    entry.control.ndim != 0
                    or entry.control.device != bank.device
                    or not entry.control.is_floating_point()
                    or entry.derivative.shape != value.shape
                    or (
                        entry.derivative.dtype != value.dtype
                        and not (
                            entry.input_index in (5, 6) and entry.derivative.dtype == torch.float32
                        )
                    )
                    or entry.derivative.device != value.device
                    or not entry.derivative.is_contiguous()
                ):
                    raise ValueError("Invalid FMC compact material scalar/derivative layout")
            saved = [
                t.detach() if i in {e.input_index for e in material} else t
                for i, t in enumerate(tensors)
            ]
            saved.extend(entry.control for entry in material)
            saved.extend(entry.derivative.detach() for entry in material)
            replay_plan = None
            replay = None if delay_replays is None else delay_replays[chunk]
            if replay is not None and material_precision == "fp32" and not all_inputs:
                if any(tensors[i].requires_grad for i in (0, 2, 8, 10, 11, 12)) or any(
                    tensors[i].requires_grad and i not in {e.input_index for e in material}
                    for i in (5, 6)
                ):
                    raise ValueError("FMC delay replay requires fixed geometry and scalar VJPs")
                if any(int(constants[9]) for _offset, _count, constants in records[chunk]):
                    raise ValueError("FMC delay replay requires physical FMC wavefronts")
                replay_plan = _delay_replay_plan(replay, tensors, saved)
                saved[5] = tensors[5].new_empty(0)
                saved[6] = tensors[6].new_empty(0)
            bank = _ImpulseAdjoint.apply(
                bank,
                records[chunk : chunk + 1],
                all_inputs,
                (
                    tuple(entry.input_index for entry in material),
                    material_precision,
                    material_reduction,
                    material_specialize,
                    interpolator,
                    general_precision,
                    replay_plan,
                ),
                *saved,
            )
    return bank
