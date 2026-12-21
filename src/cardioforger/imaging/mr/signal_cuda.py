"""Stable FP32 bSSFP magnitude; retained FP64 Torch reference lives in signal.py."""

from functools import lru_cache
from numbers import Real
from pathlib import Path

import numpy as np
import torch

_KERNELS = {}


def eligible(pd, t1, t2, tr, te, flip):
    values = (pd, t1, t2)
    device = next((v.device for v in values if isinstance(v, torch.Tensor) and v.is_cuda), None)
    if device is None or not all(isinstance(v, Real) for v in (tr, te, flip)):
        return False
    return all(
        isinstance(v, Real)
        or (
            isinstance(v, torch.Tensor)
            and v.dtype in (torch.float32, torch.float64)
            and not v.requires_grad
            and v.ndim <= 1
            and (v.device == device or (v.ndim == 0 and v.device.type == "cpu"))
        )
        for v in values
    )


@lru_cache(maxsize=32)
def _angles(flip):
    # Tiny calibration constants retain the source's CPU float64 trigonometry.
    angle = torch.deg2rad(torch.tensor(float(flip), dtype=torch.float64))
    c, s = float(torch.cos(angle)), float(torch.sin(angle))
    return np.float32(1 + c), np.float32(1 - c), np.float32(s)


def evaluate(pd, t1, t2, tr, te, flip):
    import cupy

    values = (pd, t1, t2)
    device = next(v.device for v in values if isinstance(v, torch.Tensor) and v.is_cuda)
    values = tuple(
        v.to(device)
        if isinstance(v, torch.Tensor)
        else torch.tensor(float(v), dtype=torch.float32, device=device)
        for v in values
    )
    shape = torch.broadcast_shapes(*(v.shape for v in values))
    out = torch.empty(shape, dtype=torch.float32, device=device)
    n = out.numel()
    if not n:
        return out
    strides = [np.int64(0 if v.numel() == 1 else v.stride(0)) for v in values]
    double = [np.int32(v.dtype == torch.float64) for v in values]
    index = device.index if device.index is not None else torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _KERNELS:
            source = Path(__file__).with_name("signal_kernels.cu").read_text()
            module = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
            _KERNELS[index] = module.get_function("bssfp_magnitude")
        _KERNELS[index](
            (min((n + 255) // 256, 65535),),
            (256,),
            (
                *(np.uint64(v.data_ptr()) for v in values),
                np.uint64(out.data_ptr()),
                np.int64(n),
                *strides,
                *double,
                np.float32(tr),
                np.float32(te),
                *_angles(flip),
            ),
        )
    return out
