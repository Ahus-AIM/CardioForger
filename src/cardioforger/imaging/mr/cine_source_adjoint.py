"""Exact full-pulse interpolation and its first-order source-knot adjoint."""

import math
from itertools import pairwise

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from .cine_transport_autograd import _run
from .cine_transport_cuda import _factor, _launch, _module, strict_reference


class _PulseSources(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank, indices, weights, accumulator, workspace):
        ctx.strict = True
        ctx.save_for_backward(indices, weights, accumulator)
        ctx.bank_shape = bank.shape
        n = bank[0, 0].numel()
        sizes = (np.int32(n), np.int32(bank.shape[1]))
        if workspace is None:
            packed = bank.new_empty((38, *bank.shape[2:]))
            _run(ctx, "pulse_sources", (bank, indices, weights), sizes, packed)
        else:
            varying, packed = workspace
            _run(
                ctx,
                "pulse_sources_sparse",
                (bank, indices, weights, varying),
                (*sizes, np.int32(varying.numel())),
                packed,
            )
        ctx.set_materialize_grads(False)
        # Independent output edges avoid building a full packed cotangent in
        # SplitBackward. CUDA reads the contiguous per-field gradients below.
        return packed.detach().split((1, *((1, 1, 1, 3) * 6), 1))

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        indices, weights, accumulator = ctx.saved_tensors
        _accumulate_source_gradients(indices, weights, accumulator, ctx.bank_shape, gradients)
        return None, None, None, None, None


def _accumulate_source_gradients(indices, weights, accumulator, shape, gradients):
    import cupy
    from cupy_backends.cuda.api import driver

    device = indices.device
    stream = torch.cuda.current_stream(device)
    fields = tuple(None if value is None else value.contiguous() for value in gradients)
    for value in (indices, weights, accumulator, *fields):
        if value is not None:
            value.record_stream(stream)
    controls = np.asarray(
        [value.data_ptr() for value in (indices, weights, accumulator)], dtype=np.uint64
    )
    dimensions = np.asarray((math.prod(shape[2:]), shape[1]), dtype=np.int32)
    pointers = np.asarray(
        [0 if value is None else value.data_ptr() for value in fields], dtype=np.uint64
    )
    # Pass by value in CUDA parameter memory. Captured nodes retain the
    # addresses directly and need no pointer-table host transfer on replay.
    parameters = np.asarray(
        (
            controls.ctypes.data,
            controls.ctypes.data + 8,
            controls.ctypes.data + 16,
            dimensions.ctypes.data,
            dimensions.ctypes.data + 4,
            pointers.ctypes.data,
        ),
        dtype=np.uint64,
    )
    paired = shape[1] == 2
    name = "pulse_sources_backward_pair" if paired else "pulse_sources_backward"
    cells = int(dimensions[0])
    if not paired:
        cells = cells * 38 // 3
    blocks = min((cells + 127) // 128, 65535)
    with torch.cuda.device(device), cupy.cuda.Device(device.index), strict_reference():
        # The autograd worker can have the right runtime device but no
        # driver context on its host thread yet.
        if not driver.ctxGetCurrent():
            cupy.cuda.runtime.free(0)
        kernel = _module(device.index, cupy).get_function(name)
        driver.launchKernel(
            kernel.kernel.ptr,
            blocks,
            8 if paired else 1,
            1,
            128,
            1,
            1,
            0,
            stream.cuda_stream,
            parameters.ctypes.data,
            0,
        )


def pulse_sources(bank, indices, weights, accumulator, workspace=None):
    return _PulseSources.apply(bank, indices, weights, accumulator, workspace)


@torch.no_grad()
def pulse_source_workspace(sources):
    from .cine_graph_source import varying_transport_cells

    varying = varying_transport_cells(sources)
    if varying is None:
        return None
    packed = sources.pd.new_empty((38, *sources.pd.shape[1:]))
    for event in range(6):
        offset = 1 + 6 * event
        packed[offset].copy_(sources.t1_ms[0])
        packed[offset + 1].copy_(sources.t2_ms[0])
        packed[offset + 3 : offset + 6].copy_(sources.velocity_m_s[0])
    return varying, packed


def pulse_receive_fields(bank, indices, weights, *, acquired):
    shape = bank.shape[2:]
    return _launch(
        "pulse_receive_fields",
        (bank, indices, weights),
        (np.int32(bank[0, 0].numel()), np.int32(bank.shape[1]), np.int32(acquired)),
        bank.new_empty((1 + int(acquired), *shape)),
    )


@torch.no_grad()
def stationary_positions(velocity, *, positions_m, origin_m, spacing_m, rotation=None):
    shape = velocity.shape[2:]
    moving = torch.zeros(shape, dtype=torch.bool, device=velocity.device)
    for knot in velocity:
        moving.logical_or_(knot.ne(0).any(dim=0))
    return _launch(
        "stationary_positions",
        (
            moving,
            positions_m,
            origin_m,
            rotation,
            _factor(tuple(shape), float(spacing_m), velocity.device),
        ),
        (np.int32(moving.numel()), *(np.int32(length) for length in shape), np.float32(spacing_m)),
        torch.empty_like(moving),
    )


@torch.no_grad()
def stationary_relaxation(
    t1, t2, stationary, edges, *, positions_m, origin_m, spacing_m, rotation=None
):
    # Every stencil corner must have the same T1 and T2 at every knot; the
    # stationary velocity proof keeps the midpoint stencil fixed across events.
    changes = torch.zeros_like(stationary)
    for longitudinal, transverse in zip(t1[1:], t2[1:], strict=True):
        changes.logical_or_(longitudinal.ne(t1[0])).logical_or_(transverse.ne(t2[0]))
    geometry = dict(
        positions_m=positions_m, origin_m=origin_m, spacing_m=spacing_m, rotation=rotation
    )
    cached = stationary & stationary_positions(changes[None, None], **geometry)
    shape = tuple(stationary.shape)
    factor = _factor(shape, float(spacing_m), positions_m.device)
    factors = t1.new_empty((len(edges) - 1, 2, *shape))
    sizes = (np.int32(stationary.numel()), *(np.int32(v) for v in shape), np.float32(spacing_m))
    with strict_reference():
        for (start, end), output in zip(pairwise(edges), factors, strict=True):
            _launch(
                "cache_relaxation_factors",
                (t1[0], t2[0], positions_m, origin_m, rotation, factor),
                (*sizes, np.float32((end - start) * 1000)),
                output,
            )
    return cached, factors


def advance_from_knots(
    state,
    bank,
    indices,
    weights,
    *,
    slot,
    stationary,
    cached,
    relaxation,
    duration_s,
    gradient_t_m,
    carrier_moment_t_s_m,
    positions_m,
    origin_m,
    spacing_m,
    rotation=None,
    gamma_rad_s_t=267522187.44,
    output=None,
    tape_base=None,
    tape_output=False,
    mirror_output=False,
):
    shape = state.shape[:-1]
    return _launch(
        "advance_from_knot_fields",
        (
            state,
            bank,
            indices,
            weights,
            positions_m,
            origin_m,
            rotation,
            _factor(tuple(shape), float(spacing_m), state.device),
            gradient_t_m,
            carrier_moment_t_s_m,
            stationary,
            cached,
            relaxation,
            tape_base,
        ),
        (
            np.int32(state.numel() // 3),
            *(np.int32(length) for length in shape),
            np.float32(spacing_m),
            np.float32(duration_s),
            np.float32(duration_s / 2),
            np.float32(duration_s * 1000),
            np.float32(gamma_rad_s_t / (2 * math.pi)),
            np.int32(2),
            np.int32(bank.shape[1]),
            np.int32(slot),
            np.int32(tape_output),
            np.int32(mirror_output),
        ),
        torch.empty_like(state) if output is None else output,
        threads=512,
    )
