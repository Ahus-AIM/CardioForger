"""Fused receive multiplication and selected phase-encoding DFT reduction."""

import hashlib
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

_MODULES = {}


@lru_cache(maxsize=1)
def _compiler():
    candidates = ("/usr/local/cuda-12.9/bin/nvcc", shutil.which("nvcc"))
    return next((str(Path(p).resolve()) for p in candidates if p and Path(p).is_file()), None)


def eligible(image, sensitivities, weights, row):
    tensors = (image, sensitivities, weights)
    return (
        image.is_cuda
        and image.dtype == torch.complex64
        and (not torch.is_grad_enabled() or not any(t.requires_grad for t in tensors))
        and all(
            type(t) is torch.Tensor
            and t.is_contiguous()
            and not t.is_conj()
            and not t.is_neg()
            and t.untyped_storage().resizable()
            and t.dtype == torch.complex64
            for t in tensors
        )
        and (not isinstance(row, torch.Tensor) or row.is_contiguous())
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch.compiler.is_compiling()
        and torch.cuda.get_device_capability(image.device) in ((8, 9), (12, 0))
        and _compiler() is not None
    )


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("cine_fourier_row_kernels.cu")
        options = ("--ptx", "-std=c++17", "-arch=compute_89", "--fmad=false", "--ftz=false")
        compiler = _compiler()
        key = hashlib.sha256(source.read_bytes() + repr((compiler, options)).encode()).hexdigest()
        cache = Path(cupy.cuda.compiler.get_cache_dir())
        cache.mkdir(parents=True, exist_ok=True)
        ptx = cache / f"mr_fourier_row_{key}.ptx"
        if not ptx.is_file():
            descriptor, temporary = tempfile.mkstemp(
                prefix="mr_fourier_row_", suffix=".ptx", dir=cache
            )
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
        _MODULES[index] = cupy.RawModule(path=str(ptx)).get_function("fourier_row")
    return _MODULES[index]


def project(image, sensitivities, weights, row):
    import cupy

    device = image.device
    index = device.index if device.index is not None else torch.cuda.current_device()
    ny, nx = image.shape
    out = image.new_empty((len(sensitivities), nx))
    dynamic = isinstance(row, torch.Tensor)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        stream = torch.cuda.current_stream(index)
        values = (image, sensitivities, weights, out, *((row,) if dynamic else ()))
        for value in values:
            value.record_stream(stream)
        _module(index, cupy)(
            ((nx + 31) // 32, len(sensitivities)),
            (32, 8),
            (
                *(np.uint64(t.data_ptr()) for t in (image, sensitivities, weights, out)),
                np.int32(ny),
                np.int32(nx),
                np.int32(0 if dynamic else row),
                np.uint64(row.data_ptr() if dynamic else 0),
            ),
        )
    return out
