"""Bounded native splat of already prepared coherent source coefficients."""

from functools import cache
from pathlib import Path

import numpy as np
import torch


def _supported(density, *values):
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    return (
        density.is_cuda
        and density.dtype == torch.complex64
        and not torch.is_grad_enabled()
        and not torch.are_deterministic_algorithms_enabled()
        and density.is_contiguous()
        and all(v.device == density.device for v in values)
        and all(type(v) is torch.Tensor and v.layout == torch.strided for v in (density, *values))
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch.compiler.is_compiling()
    )


def eligible(density, *values):
    i, f = torch.int64, torch.float32
    return _supported(density, *values) and tuple(v.dtype for v in values) == (
        torch.complex64,
        i,
        i,
        f,
        i,
        i,
        f,
        i,
        i,
        f,
        f,
    )


def supports_weighted(density, frame, factor):
    if factor is None:
        return False
    q, a, w = frame.q, frame.source_A, frame.source_W
    return (
        w is not None
        and _supported(density, q, a, w, frame.mask, factor)
        and all(v.dtype == torch.float32 for v in (q, a, w, factor))
        and q.shape == w.shape == (len(q), 3)
        and a.shape == frame.mask.shape == factor.shape == (len(q),)
    )


@cache
def _kernel(device, name):
    import cupy

    with cupy.cuda.Device(device):
        return cupy.RawKernel(
            Path(__file__).with_suffix(".cu").read_text(),
            name,
            options=("--std=c++17", "--fmad=false"),
        )


def deposit(
    density,
    coefficient,
    component,
    dl,
    dh,
    df,
    al,
    ah,
    af,
    ri,
    ai,
    rf,
    fraction,
    height,
    width,
    depth_count,
    angle_count,
):
    if not isinstance(component, torch.Tensor):
        component = torch.full_like(dl, component)
    values = [coefficient, component, dl, dh, df, al, ah, af, ri, ai, rf, fraction]
    _launch("deposit", density, values, height, width, depth_count, angle_count)


def weighted(psf, density, keep, coords, beam, phase, amplitude, pressure, kind, factor):
    if beam.shape != keep.shape or phase.shape != keep.shape:
        raise ValueError("One beam and phase per source row required")
    values = [
        keep,
        *coords,
        beam.float(),
        phase.float(),
        amplitude,
        pressure,
        kind,
        factor,
        psf.depths,
        psf.angles,
        psf.log_gain,
    ]
    _launch(
        "weighted",
        density,
        values,
        psf.height,
        psf.width,
        psf.depth_count,
        psf.angle_count,
        psf.field_pad_a - psf.half_a,
    )


def _launch(name, density, values, *dims):
    import cupy

    n = len(values[0])
    if not n:
        return
    values = [v.resolve_conj().resolve_neg().contiguous() for v in values]
    device = density.device.index
    stream = torch.cuda.current_stream(device)
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(device),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _kernel(device, name)(
            ((n + 255) // 256,),
            (256,),
            (
                cupy.from_dlpack(density),
                *(cupy.from_dlpack(v.detach()) for v in values),
                np.int64(n),
                *map(np.int64, dims),
            ),
        )
    for v in values:
        v.record_stream(stream)
