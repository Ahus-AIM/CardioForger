"""Inference-only fused PD coefficient/signal sampling, with the original ATen order.

The installed Torch/CUDA policy is guarded by the existing transport eligibility.
The original Torch sampler remains the reference and differentiable fallback.
The slab mean, receive weighting and FFT keep their original implementations.
"""

import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from .advection_cuda import _OPTIONS, _compiler
from .cine_transport_cuda import _tensors_eligible

_MODULES = {}


def _module(index, cupy):
    module_key = index
    if module_key not in _MODULES:
        source = Path(__file__).with_suffix(".cu")
        compiler, version = _compiler()
        options = _OPTIONS
        key = hashlib.sha256(source.read_bytes() + repr((version, options)).encode()).hexdigest()
        cache = Path(cupy.cuda.compiler.get_cache_dir())
        cache.mkdir(parents=True, exist_ok=True)
        ptx = cache / f"mr_pd_slab_{key}.ptx"
        if not ptx.is_file():
            descriptor, temporary = tempfile.mkstemp(prefix="mr_pd_slab_", suffix=".ptx", dir=cache)
            os.close(descriptor)
            try:
                subprocess.run(
                    [compiler, *options, str(source), "-o", temporary],
                    check=True,
                    capture_output=True,
                )
                os.replace(temporary, ptx)
            finally:
                Path(temporary).unlink(missing_ok=True)
        _MODULES[module_key] = cupy.RawModule(path=str(ptx))
    return _MODULES[module_key]


def sample(lower, difference, weight, signal, coordinates):
    """Return the fused image, or None when the original sampler is required."""
    if torch.is_grad_enabled() or not _tensors_eligible((lower, difference, weight)):
        return None
    if (
        lower.ndim != 4
        or difference.shape != lower.shape
        or weight.ndim != 0
        or type(signal) is not torch.Tensor
        or type(coordinates) is not torch.Tensor
        or signal.shape != lower.shape[-3:]
        or signal.dtype != torch.complex64
        or coordinates.dtype not in (torch.float32, torch.float64)
        or coordinates.ndim != 4
        or coordinates.shape[-1] != 3
        or any(
            t.device != lower.device
            or t.layout != torch.strided
            or not t.is_contiguous()
            or t.requires_grad
            or t.is_conj()
            or t.is_neg()
            for t in (signal, coordinates)
        )
        or min(*lower.shape, *coordinates.shape[:-1]) <= 0
        or max(lower.numel(), 2 * lower.shape[0] * coordinates.numel() // 3) >= 2**31
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    import cupy

    roles, depth, height, width = lower.shape
    planes, ny, nx, _ = coordinates.shape
    coordinates = coordinates.to(dtype=torch.float32)
    output = torch.empty((2 * roles, planes, ny, nx), dtype=torch.float32, device=lower.device)
    stream = torch.cuda.current_stream(lower.device)
    tensors = (lower, difference, weight, signal, coordinates, output)
    with (
        cupy.cuda.Device(lower.device.index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        for value in tensors:
            value.record_stream(stream)
        pointers = tuple(np.uint64(value.data_ptr()) for value in tensors)
        scalars = tuple(np.int32(value) for value in (roles, planes, ny, nx, depth, height, width))
        _module(lower.device.index, cupy).get_function("fused")(
            (min((roles * planes * ny * nx + 255) // 256, 65535),),
            (256,),
            (*pointers, *scalars),
        )
    real, imag = output.mean(1).chunk(2, 0)
    return torch.complex(real, imag)
