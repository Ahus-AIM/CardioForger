"""Eligible CUDA saved-field RK2/OU; Torch remains the fitted/reference oracle.

Random draws remain full-domain Torch draws in their original order and shape.
The CUDA kernel only combines interpolation and elementwise arithmetic; no local
cloud, altered integration clock, or reconstructed stochastic history is used.
"""

from pathlib import Path

import torch

_MODULES = {}


def advect_segment(field, points, duration, subgrid):
    """Return None before drawing RNG for unsupported/fitted inputs."""
    volume = field.velocity if subgrid is None else field.augmented
    tensors = [points, volume, field.origin_m]
    if subgrid is not None and subgrid.velocity is not None:
        tensors.append(subgrid.velocity)
    if (
        not points.is_cuda
        or points.dtype != torch.float64
        or points.shape[0] == 0
        or volume.dtype != torch.float32
        or (subgrid is not None and torch.get_default_dtype() != torch.float32)
        or (
            subgrid is not None
            and subgrid.velocity is not None
            and (subgrid.velocity.dtype != torch.float32 or subgrid.velocity.shape != points.shape)
        )
        or field.origin_m.dtype != torch.float64
        or min(field.shape) <= 1
        or any(
            t.device != points.device
            or not t.is_contiguous()
            or t.requires_grad
            or torch.autograd.forward_ad.unpack_dual(t).tangent is not None
            for t in tensors
        )
    ):
        return None
    import cupy
    import numpy as np

    index = points.device.index or 0
    output = torch.empty_like(points)
    stochastic = subgrid is not None
    initial = stochastic and subgrid.velocity is None
    empty = torch.empty(0, device=points.device)
    stationary = empty
    noise = empty
    velocity = empty
    old = empty
    if stochastic:
        if initial:
            stationary = torch.randn(
                len(points), 3, device=points.device, generator=subgrid.generator
            )
        else:
            old = subgrid.velocity
        noise = torch.randn(len(points), 3, device=points.device, generator=subgrid.generator)
        velocity = torch.empty_like(noise)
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
        _MODULES[index].get_function("advect")(
            (min((len(points) + 255) // 256, 65535),),
            (256,),
            (
                *(cupy.from_dlpack(t.detach()) for t in [points, output, volume, field.origin_m]),
                np.float64(field.spacing_m),
                *(np.int32(size) for size in field.shape),
                np.int64(len(points)),
                np.float64(duration),
                np.bool_(stochastic),
                np.bool_(initial),
                np.float32(0 if subgrid is None else subgrid.constant * field.spacing_m),
                *(cupy.from_dlpack(t) for t in [old, stationary, noise, velocity]),
            ),
        )
    if stochastic:
        subgrid.velocity = velocity
    return output
