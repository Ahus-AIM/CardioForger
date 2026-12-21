"""One-pass CUDA transpose of the unchanged finite causal echo train.

Only first-order backward execution changes. Scalar snapshots evaluate their
original coefficient expression on CUDA once per bank. Unsupported layouts or
scalar configurations retain the ordinary Torch transpose.
"""

from pathlib import Path

import torch

_MODULES = {}


def cuda_echo_gains(config, harmonic):
    """Original CUDA scalar arithmetic, then the existing wrapped FP32 cast.

    Fixed Python coefficients retain the Torch reference path. This avoids
    introducing host model calculations or changing mixed scalar promotion.
    """
    strength, decay = config.strength, config.decay
    if not all(
        isinstance(value, torch.Tensor) and value.is_cuda and value.ndim == 0
        for value in (strength, decay)
    ):
        return None
    strength = strength * (config.harmonic_ratio if harmonic > 1 else 1.0)
    return torch.stack(
        [strength * (1 - decay) * decay**echo for echo in range(config.echoes)]
    ).float()


def ordered_echo_vjp(source, out, gains, step):
    """Write an ordered FP32 CUDA echo transpose, returning False for fallback.

    Both arrays must be contiguous and disjoint. This backward-only operation
    does not create an autograd graph, cast the source, clip values or inspect
    device values on the host. Explicit non-FTZ PTX preserves subnormals despite
    CuPy's global FTZ compiler default.
    """
    if (
        not source.is_cuda
        or source.dtype != torch.float32
        or out.dtype != torch.float32
        or not source.is_contiguous()
        or not out.is_contiguous()
        or source.ndim < 1
        or source.numel() == 0
        or source.shape[-1] > 2**31 - 1
        or source.shape != out.shape
        or source.device != out.device
        or gains.device != source.device
        or gains.dtype != torch.float32
        or not gains.is_contiguous()
        or gains.ndim != 1
        or not 0 < len(gains) <= 8
        or type(step) is not int
        or not 1 <= step <= (2**31 - 1) // 8
        or source.untyped_storage()._cdata == out.untyped_storage()._cdata
        or (torch.is_grad_enabled() and (source.requires_grad or gains.requires_grad))
    ):
        return False
    import cupy
    import numpy as np

    index = source.device.index or 0
    if index not in _MODULES:
        _MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _MODULES[index].get_function("echo_vjp")(
            (min((source.numel() + 255) // 256, 65535),),
            (256,),
            (
                cupy.from_dlpack(source),
                cupy.from_dlpack(out),
                cupy.from_dlpack(gains),
                np.int64(source.numel()),
                np.int32(source.shape[-1]),
                np.int32(step),
                np.int32(len(gains)),
            ),
        )
    return True
