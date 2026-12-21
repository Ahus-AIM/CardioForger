"""Compact first-order spectral/material adjoints for fixed-geometry FMC rows.

The causal echo train retains its finite, zero-padded boundary. Only contracted
scalar response derivatives survive forward; impulse banks and complex class
spectra do not. The general Torch expression remains the reference/fallback.
"""

from dataclasses import replace

import torch
from torch.autograd.function import once_differentiable

from .propagation import reverberate


def _mix(spectrum, cp, H):
    return ((spectrum[0] + spectrum[1] * H[None, None]) * cp[:, None]).sum(0)


def _spectrum(row, correction, count):
    return torch.fft.rfft(row, dim=-1)[..., :count] * correction


def _row_forward(row, cp, H, correction, config, rate, harmonic, jacobians):
    count = cp.shape[-1]
    spectrum = _spectrum(reverberate(row, config, rate, harmonic), correction, count)
    result = _mix(spectrum, cp, H)
    derivatives = []
    for dcp, dH in jacobians:
        derivative = torch.zeros_like(result) if dcp is None else _mix(spectrum, dcp, H)
        if dH is not None:
            derivative = derivative + (spectrum[1] * dH[None, None] * cp[:, None]).sum(0)
        derivatives.append(derivative)
    # Differentiate coefficients before applying the same finite causal
    # shifts. Integer powers avoid undefined 0 * decay**(-1) at decay=0.
    strength = config.strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
    ratio = config.harmonic_ratio if harmonic > 1 else 1.0
    step = round(config.delay_s * rate)
    for parameter in ("strength", "decay"):
        value = getattr(config, parameter)
        if not isinstance(value, torch.Tensor) or not value.requires_grad:
            continue
        tangent = torch.zeros_like(row)
        for echo in range(1, config.echoes + 1):
            offset = echo * step
            if offset >= row.shape[-1]:
                break
            power = config.decay ** (echo - 1)
            if parameter == "strength":
                gain = ratio * (1 - config.decay) * power
            else:
                derivative = -power
                if echo > 1:
                    derivative = derivative + (1 - config.decay) * (echo - 1) * config.decay ** (
                        echo - 2
                    )
                gain = strength * derivative
            tangent[..., offset:] += gain * row[..., :-offset]
        derivatives.append(_mix(_spectrum(tangent, correction, count), cp, H))
    return result, derivatives


def _snapshot_config(config):
    return replace(
        config,
        **{
            name: value.detach().clone() if isinstance(value, torch.Tensor) else value
            for name in ("strength", "decay", "harmonic_ratio")
            for value in (getattr(config, name),)
        },
    )


def _row_vjp(
    gradient,
    cp,
    H,
    correction,
    config,
    rate,
    harmonic,
    samples,
    row_dtype,
    *,
    out=None,
    echo_gains=None,
):
    # The real RFFT transpose doubles DC/Nyquist before the normalized
    # IRFFT, then multiplies by N/2. Truncation is zero extension, and
    # the causal echo transpose shifts gradients toward earlier times.
    dtype = torch.complex64 if row_dtype == torch.float32 else torch.complex128
    first = gradient[None] * cp[:, None].conj()
    second = gradient[None] * (cp[:, None] * H[None, None]).conj()
    spectrum_gradient = torch.stack((first, second)).to(dtype) * correction.conj()
    full = torch.nn.functional.pad(spectrum_gradient, (0, samples // 2 + 1 - cp.shape[-1]))
    full[..., 0] *= 2
    full[..., -1] *= 2
    echo_gradient = torch.fft.irfft(full, n=samples, dim=-1) * (samples / 2)
    if echo_gains is not None and out is not None:
        from .echo_vjp import ordered_echo_vjp

        if ordered_echo_vjp(echo_gradient, out, echo_gains, round(config.delay_s * rate)):
            return out
    row_gradient = echo_gradient.clone() if out is None else out.copy_(echo_gradient)
    strength = config.strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
    step = round(config.delay_s * rate)
    for echo in range(1, config.echoes + 1):
        offset = echo * step
        if offset >= samples:
            break
        gain = strength * (1 - config.decay) * config.decay ** (echo - 1)
        row_gradient[..., :-offset] += gain * echo_gradient[..., offset:]
    return row_gradient


class _SpectralRow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, row, cp, H, correction, config, rate, harmonic, jacobians, *controls):
        result, derivatives = _row_forward(
            row, cp, H, correction, config, rate, harmonic, jacobians
        )
        ctx.shape, ctx.dtype = row.shape, row.dtype
        ctx.config = _snapshot_config(config)
        ctx.rate, ctx.harmonic = rate, harmonic
        ctx.control_dtypes = tuple(control.dtype for control in controls)
        ctx.save_for_backward(cp, H, correction, *derivatives)
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        cp, H, correction, *derivatives = ctx.saved_tensors
        row_gradient = None
        if ctx.needs_input_grad[0]:
            row_gradient = _row_vjp(
                gradient,
                cp,
                H,
                correction,
                ctx.config,
                ctx.rate,
                ctx.harmonic,
                ctx.shape[-1],
                ctx.dtype,
            )
        scalars = tuple(
            (gradient.conj() * derivative).real.sum(dtype=torch.float64).to(dtype)
            for derivative, dtype in zip(derivatives, ctx.control_dtypes, strict=True)
        )
        return (row_gradient, None, None, None, None, None, None, None, *scalars)


class _SpectralBank(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, cp, H, correction, config, rate, harmonic, jacobians, layout, *controls):
        sizes, offsets, rows, elements, triangular, samples, _fuse_echo = layout
        output = torch.empty(
            (rows, elements, cp.shape[-1]), dtype=torch.complex64, device=bank.device
        )
        derivatives = []
        for j, (receivers, offset) in enumerate(zip(sizes, offsets, strict=True)):
            first = j if triangular else 0
            count = 2 * cp.shape[0] * receivers * samples
            row = bank[offset : offset + count].reshape(2, cp.shape[0], receivers, samples)
            result, row_derivatives = _row_forward(
                row, cp, H, correction, config, rate, harmonic, jacobians
            )
            output[j, first:] = result
            if triangular:
                output[first:, j] = result
            derivatives.extend(row_derivatives)
            del row, result, row_derivatives
        ctx.layout, ctx.dtype = layout, bank.dtype
        ctx.bank_shape = bank.shape
        ctx.config = _snapshot_config(config)
        ctx.rate, ctx.harmonic = rate, harmonic
        ctx.control_dtypes = tuple(control.dtype for control in controls)
        ctx.save_for_backward(cp, H, correction, *derivatives)
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        cp, H, correction, *derivatives = ctx.saved_tensors
        sizes, offsets, _rows, _elements, triangular, samples, fuse_echo = ctx.layout
        # Every bank interval has exactly one writer. Slicing occurs inside this
        # first-order custom adjoint, so Torch never scatters each row into a
        # separately allocated full-bank SliceBackward buffer.
        bank_gradient = (
            torch.empty(ctx.bank_shape, dtype=ctx.dtype, device=gradient.device)
            if ctx.needs_input_grad[0]
            else None
        )
        totals = torch.zeros(len(ctx.control_dtypes), dtype=torch.float64, device=gradient.device)
        echo_gains = None
        if (
            bank_gradient is not None
            and fuse_echo
            and ctx.dtype == torch.float32
            and gradient.is_cuda
        ):
            from .echo_vjp import cuda_echo_gains

            # Immutable scalar snapshots; computed on CUDA once for every row
            # in this bank, including the normalization cast used by Torch.
            echo_gains = cuda_echo_gains(ctx.config, ctx.harmonic)
        for j, (receivers, offset) in enumerate(zip(sizes, offsets, strict=True)):
            row_gradient = gradient[j, j:].clone() if triangular else gradient[j]
            if triangular and receivers > 1:
                # Off-diagonal entries are mirrored in forward; diagonal is
                # written once and contributes once to the physical row.
                row_gradient[1:] += gradient[j + 1 :, j]
            if bank_gradient is not None:
                count = 2 * cp.shape[0] * receivers * samples
                destination = bank_gradient[offset : offset + count].reshape(
                    2, cp.shape[0], receivers, samples
                )
                _row_vjp(
                    row_gradient,
                    cp,
                    H,
                    correction,
                    ctx.config,
                    ctx.rate,
                    ctx.harmonic,
                    samples,
                    ctx.dtype,
                    out=destination,
                    echo_gains=echo_gains,
                )
                del destination
            for k in range(len(ctx.control_dtypes)):
                derivative = derivatives[j * len(ctx.control_dtypes) + k]
                totals[k] += (row_gradient.conj() * derivative).real.sum(dtype=torch.float64)
            del row_gradient
        scalars = tuple(
            total.to(dtype)
            for total, dtype in zip(totals.unbind(), ctx.control_dtypes, strict=True)
        )
        return (bank_gradient, None, None, None, None, None, None, None, None, *scalars)


def prepare_metadata(base, result, arguments, prepare):
    """Obtain tiny exact pulse/transfer Jacobians with forward-mode AD once."""
    if (
        not torch.is_grad_enabled()
        or not hasattr(base, "class_pulse")
        or not getattr(result, "compact_spectral_adjoint", True)
    ):
        return
    base_transfer = getattr(base, "myocardial_transfer", None)
    if base.class_pulse.requires_grad or (
        base_transfer is not None and base_transfer.requires_grad
    ):
        return
    controls, jacobians = [], []
    for name in (
        "myocardial_power",
        "attenuation_db_cm_mhz",
        "receiver_rolloff_hz",
        "fractional_bandwidth",
        "attenuation_power",
    ):
        control = arguments[name]
        if not isinstance(control, torch.Tensor) or not control.requires_grad:
            continue
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            dual_arguments = dict(arguments)
            dual_arguments[name] = torch.autograd.forward_ad.make_dual(
                control.detach(), torch.ones_like(control)
            )
            dual_engine = prepare(base, **dual_arguments)
            dcp = torch.autograd.forward_ad.unpack_dual(dual_engine.class_pulse).tangent
            H = getattr(dual_engine, "myocardial_transfer", None)
            dH = None if H is None else torch.autograd.forward_ad.unpack_dual(H).tangent
        controls.append(control)
        jacobians.append((dcp, dH))
    cp = result.class_pulse
    H = getattr(result, "myocardial_transfer", None)
    result._spectral_material_metadata = (
        cp,
        (cp._version, cp.requires_grad),
        H,
        None if H is None else (H._version, H.requires_grad),
        tuple(controls),
        tuple(jacobians),
    )


def _compact_arguments(engine, frequency, correction, device, *, pressure):
    if (
        not getattr(engine, "compact_spectral_adjoint", True)
        or frequency.requires_grad
        or correction.requires_grad
    ):
        return None
    metadata = getattr(engine, "_spectral_material_metadata", None)
    cp = engine.class_pulse
    transfer = getattr(engine, "myocardial_transfer", None)
    controls, jacobians = (), ()
    if metadata is not None:
        original_cp, cp_state, original_H, H_state, controls, jacobians = metadata
        if cp is not original_cp or transfer is not original_H:
            return None
        if cp.requires_grad != cp_state[1] or (
            transfer is not None and transfer.requires_grad != H_state[1]
        ):
            return None
        if cp._version != cp_state[0] or (transfer is not None and transfer._version != H_state[0]):
            raise RuntimeError("Spectral material response modified in place after preparation")
    elif cp.requires_grad or (transfer is not None and transfer.requires_grad):
        return None
    p = engine.protocol
    config = getattr(engine, "tensor_reverberation", p.reverberation)
    ratio = config.harmonic_ratio
    if isinstance(ratio, torch.Tensor) and ratio.requires_grad:
        return None
    config = replace(
        config, delay_s=round(config.delay_s * p.sampling_rate_hz) / p.sampling_rate_hz
    )
    count = len(frequency)
    if pressure:
        H = 1j * frequency / p.receive_frequency_hz
    else:
        H = (
            torch.ones(count, device=device, dtype=cp.dtype)
            if transfer is None
            else transfer[:count].detach()
        )
    tiny_jacobians = tuple(
        (
            None if dcp is None else dcp.detach(),
            None if dH is None or pressure else dH[:count].detach(),
        )
        for dcp, dH in jacobians
    )
    controls = (
        *controls,
        *(
            value
            for value in (config.strength, config.decay)
            if isinstance(value, torch.Tensor) and value.requires_grad
        ),
    )
    return (
        cp.detach(),
        H.detach(),
        correction.detach(),
        config,
        2 * p.sampling_rate_hz,
        p.harmonic,
        tiny_jacobians,
        controls,
    )


def compact_spectral_row(row, engine, frequency, correction, *, pressure=False):
    """Row debug adjoint, or None for arbitrary-response/general Torch gradients.

    ``engine.compact_spectral_adjoint=False`` retains the full Torch oracle.
    The whole-bank function avoids this row mode's upstream SliceBackward cost.
    """
    arguments = _compact_arguments(engine, frequency, correction, row.device, pressure=pressure)
    if arguments is None:
        return None
    cp, H, correction, config, rate, harmonic, jacobians, controls = arguments
    return _SpectralRow.apply(row, cp, H, correction, config, rate, harmonic, jacobians, *controls)


def compact_spectral_bank(
    bank,
    engine,
    sizes,
    offsets,
    *,
    rows,
    elements,
    triangular,
    pressure=False,
    frequency,
    correction,
):
    """Exact canonical FMC-bank transform with a single flat bank cotangent.

    ``compact_spectral_bank=False`` retains compact row debugging, while
    ``compact_spectral_adjoint=False`` keeps the general Torch spectral path.
    Unsupported trainable cp/H/FFT weights return None without detaching them.
    Only scalar response Jacobians and small immutable weights survive forward.
    ``fused_echo_adjoint=False`` retains the original Torch echo transpose.
    """
    if not getattr(engine, "compact_spectral_bank", True):
        return None
    arguments = _compact_arguments(engine, frequency, correction, bank.device, pressure=pressure)
    if arguments is None:
        return None
    cp, H, correction, config, rate, harmonic, jacobians, controls = arguments
    sizes, offsets = tuple(sizes), tuple(offsets)
    expected = tuple(elements - j for j in range(rows)) if triangular else (elements,) * rows
    samples = 2 * engine.samples
    position = 0
    if rows < 1 or len(sizes) != rows or sizes != expected or (triangular and rows != elements):
        raise ValueError("Spectral bank row/receiver layout differs from canonical FMC")
    if bank.ndim != 1 or not bank.is_contiguous() or len(offsets) != rows:
        raise ValueError("Spectral bank must be flat contiguous canonical storage")
    for receivers, offset in zip(sizes, offsets, strict=True):
        if offset != position:
            raise ValueError("Spectral bank rows must cover contiguous canonical intervals")
        position += 2 * cp.shape[0] * receivers * samples
    if position != bank.numel() or cp.shape[-1] != len(frequency):
        raise ValueError("Spectral bank shape or spectrum differs from engine acquisition")
    layout = (
        sizes,
        offsets,
        rows,
        elements,
        triangular,
        samples,
        getattr(engine, "fused_echo_adjoint", True),
    )
    return _SpectralBank.apply(
        bank, cp, H, correction, config, rate, harmonic, jacobians, layout, *controls
    )
