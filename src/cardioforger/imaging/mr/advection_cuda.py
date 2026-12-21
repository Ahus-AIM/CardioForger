"""Two-step MR RK2 with the installed ATen sampler's exact operation order."""

import hashlib
import math
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from cardioforger.imaging.kernel_args import launch_arguments

_TORCH_BUILD = "449b1768410104d3ed79d3bcfe4ba1d65c7f22c0"
_NVCC_RELEASE = "V12.9.86"
_OPTIONS = (
    "-std=c++17",
    "--ptx",
    "-arch=compute_89",
    "--fmad=false",
    "--ftz=false",
    "--prec-div=true",
    "--prec-sqrt=true",
)
_MODULES = {}


@lru_cache(maxsize=1)
def _compiler():
    # CuPy's normal RawModule compiler appends -ftz=true. Use NVCC
    # directly, then load PTX without recompiling CUDA through that policy.
    candidates = ("/usr/local/cuda-12.9/bin/nvcc", shutil.which("nvcc"))
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            compiler = str(Path(candidate).resolve())
            try:
                result = subprocess.run([compiler, "--version"], capture_output=True, text=True)
            except OSError:
                continue
            if result.returncode == 0 and _NVCC_RELEASE in result.stdout:
                return compiler, result.stdout
    return None


def eligible(pos, alive, f0, f1, dt, substeps, mask, low, size, spacing_m):
    """Metadata-only domain check; never read particle/grid values on the host."""
    tensors = (pos, alive, f0, f1, mask, low, size)
    return (
        all(type(x) is torch.Tensor for x in tensors)
        and pos.is_cuda
        and torch.version.git_version == _TORCH_BUILD
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and pos.device.index == torch.cuda.current_device()
        and torch.cuda.get_device_capability(pos.device) in ((8, 9), (12, 0))
        and all(
            x.layout == torch.strided
            and x.device == pos.device
            and x.is_contiguous()
            and not x.requires_grad
            and not x.is_neg()
            and not x.is_conj()
            and not torch.is_inference(x)
            and x.untyped_storage().resizable()
            for x in tensors
        )
        and not torch.is_inference_mode_enabled()
        and pos.dtype == torch.float32
        and pos.ndim == 2
        and pos.shape[1] == 3
        and alive.dtype == torch.bool
        and alive.shape == (len(pos),)
        and mask.dtype == torch.bool
        and mask.ndim == 3
        and all(x.dtype == torch.float32 for x in (f0, f1, low, size))
        and f0.shape == f1.shape == (1, 3, *mask.shape)
        and low.shape == size.shape == (3,)
        and all(1 <= v < 2**24 for v in mask.shape)
        and f0.numel() < 2**31
        and 0 < pos.numel() < 2**31
        and type(substeps) is int
        and substeps == 2
        and type(dt) in (float, int)
        and math.isfinite(dt)
        and abs(dt) <= float(np.finfo(np.float32).max)
        and type(spacing_m) in (float, int)
        and math.isfinite(spacing_m)
        and float(np.finfo(np.float32).tiny) <= spacing_m <= float(np.finfo(np.float32).max)
        and torch.cuda.memory.get_allocator_backend() == "native"
        and not torch.cuda.is_current_stream_capturing()
        and _compiler() is not None
    )


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("advection_kernels.cu")
        compiler, version = _compiler()
        key = hashlib.sha256(
            source.read_bytes() + repr((compiler, version, _OPTIONS)).encode()
        ).hexdigest()
        cache = Path(cupy.cuda.compiler.get_cache_dir())
        cache.mkdir(parents=True, exist_ok=True)
        ptx = cache / f"mr_advection_{key}.ptx"
        if not ptx.is_file():
            descriptor, temporary = tempfile.mkstemp(
                prefix="mr_advection_", suffix=".ptx", dir=cache
            )
            os.close(descriptor)
            try:
                subprocess.run(
                    [compiler, *_OPTIONS, str(source), "-o", temporary],
                    check=True,
                    capture_output=True,
                )
                os.replace(temporary, ptx)
            finally:
                Path(temporary).unlink(missing_ok=True)
        _MODULES[index] = cupy.RawModule(path=str(ptx)).get_function("advance_two")
    return _MODULES[index]


def advance(pos, alive, f0, f1, dt, mask, low, size, spacing_m):
    """Launch only after ``eligible``; inputs stay owned and outputs are fresh.

    Earlier producers must be ordered before the current Torch stream, as for
    ATen. The matching CuPy ExternalStream adds no device-wide synchronization;
    per-input record_stream/DLPack retains allocator and consumer lifetime.
    """
    import cupy

    out, out_alive = torch.empty_like(pos), torch.empty_like(alive)
    factor = 2.0 / size  # Original Torch scalar division, shared by all eight samples.
    index = pos.device.index
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        convert = launch_arguments(cupy)
        tensors = (pos, alive, f0, f1, mask, low, factor, out, out_alive)
        scalars = (
            np.int32(len(pos)),
            *(np.int32(v) for v in mask.shape),
            np.float32(dt),
            np.float32(0.5 * dt),
            np.float32(np.float32(1.0) / np.float32(spacing_m)),
        )
        _module(index, cupy)(
            (min((len(pos) + 127) // 128, 65535),),
            (128,),
            (*(convert(t) for t in tensors), *scalars),
        )
    return out, out_alive
