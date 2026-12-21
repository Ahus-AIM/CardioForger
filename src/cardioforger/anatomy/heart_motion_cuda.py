"""Direct Gaussian passes for scan-time CUDA motion field construction."""

from functools import cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils._python_dispatch import _get_current_dispatch_mode

SOURCE = Path(__file__).with_suffix(".cu")
THREADS = 256


@cache
def _stencil(index):
    import cupy

    with cupy.cuda.Device(index):
        return cupy.RawKernel(SOURCE.read_text(), "gaussian_motion_stencil")


def eligible(volume, kernel):
    """Keep Torch for tracing, autograd and grids outside the CUDA fast path."""
    return (
        type(volume) is torch.Tensor
        and type(kernel) is torch.Tensor
        and volume.ndim == 4
        and volume.shape[0] == 3
        and volume.is_cuda
        and volume.dtype == torch.float32
        and volume.is_contiguous()
        and not volume.is_neg()
        and 400_000 <= volume.numel() < 2**31
        and kernel.device == volume.device
        and kernel.ndim == 1
        and 3 <= len(kernel) <= 65
        and len(kernel) % 2 == 1
        and kernel.dtype == torch.float32
        and kernel.is_contiguous()
        and not kernel.is_neg()
        and (not torch.is_grad_enabled() or not (volume.requires_grad or kernel.requires_grad))
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch.compiler.is_compiling()
        and not torch._C._are_functorch_transforms_active()
        and not torch.are_deterministic_algorithms_enabled()
        and not torch.backends.cudnn.deterministic
        and not torch.is_autocast_enabled("cuda")
        and volume.device.index == torch.cuda.current_device()
        and torch.cuda.get_device_capability(volume.device) == (12, 0)
        and not torch.cuda.is_current_stream_capturing()
    )


def blur(volume, kernel):
    """Preserve the native first axis and apply ascending padded FMAs to the others."""
    import cupy

    radius = len(kernel) // 2
    current = F.conv3d(volume[:, None], kernel.reshape(1, 1, -1, 1, 1), padding=(radius, 0, 0))[
        :, 0
    ].contiguous()
    stream = torch.cuda.current_stream(volume.device)
    with cupy.cuda.Device(volume.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        run = _stencil(volume.device.index)
        weights = cupy.from_dlpack(kernel.detach())
        for axis in (2, 3):
            result = torch.empty_like(current)
            run(
                ((current.numel() + THREADS - 1) // THREADS,),
                (THREADS,),
                (
                    cupy.from_dlpack(current.detach()),
                    weights,
                    cupy.from_dlpack(result),
                    np.int32(current.numel()),
                    np.int32(current.shape[axis]),
                    np.int32(current.stride(axis)),
                    np.int32(radius),
                ),
            )
            current = result
    kernel.record_stream(stream)
    return current
