"""Fused first-order VJP of selected thorax intervals and organ membership.

The CUDA kernel differentiates the existing exact body chords and holds all
sample/cavity/exclusion predicates fixed, matching the retained Torch replay.
"""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def shadow_backward(
    layer, points, origin, upstream, settings, need_points, need_origin, skip_zero, *, batched=False
):
    import cupy

    from .shadow_cuda import _packet

    time, frequency, alphas, baseline, samples, _dtype, _options = settings
    geometry, bodies, field, _gi, _bi = _packet(layer, time, frequency, alphas, baseline)
    grad_points = torch.zeros_like(points) if need_points else None
    grad_origin = torch.zeros_like(origin) if need_origin else None
    if not len(points) or (batched and not len(origin)):
        return grad_points, grad_origin
    index = points.device.index or 0
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            _MODULES[index] = cupy.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
        dummy = points.new_empty(1)
        errors = torch.zeros(1, dtype=torch.int32, device=points.device)
        upstream = upstream.contiguous()
        tensors = (points, origin, geometry, bodies, field, upstream)
        arrays = [cupy.from_dlpack(value.detach()) for value in tensors]
        suffix = "f64" if upstream.dtype == torch.float64 else "f32"
        args = (
            arrays[0],
            np.int64(len(points)),
            arrays[1],
            *((np.int32(len(origin)),) if batched else ()),
            arrays[2],
            arrays[3],
            np.int32(len(bodies)),
            arrays[4],
            *[np.int32(v) for v in field.shape],
            np.int32(samples),
            arrays[5],
            cupy.from_dlpack(grad_points if need_points else dummy),
            cupy.from_dlpack(grad_origin if need_origin else dummy),
            np.int32(need_points),
            np.int32(need_origin),
            np.int32(skip_zero),
            cupy.from_dlpack(errors),
        )
        prefix = "thorax_shadow_batch_backward_" if batched else "thorax_shadow_backward_"
        grid = (min((len(points) + 127) // 128, 4096),)
        if batched:
            grid += (len(origin),)
        _MODULES[index].get_function(prefix + suffix)(grid, (128,), args)
        if bool(errors.item()):
            raise RuntimeError("body chord derivative undefined at quadric tangency")
    return grad_points, grad_origin


def shadow_backward_batched(
    layer, points, origins, upstream, settings, need_points, need_origins, skip_zero
):
    """Aggregate all source/origin VJPs in one bounded launch without sample arrays."""
    return shadow_backward(
        layer,
        points,
        origins,
        upstream,
        settings,
        need_points,
        need_origins,
        skip_zero,
        batched=True,
    )
