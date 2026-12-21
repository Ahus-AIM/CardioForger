"""Tensor arguments for the imaging tet kernels, with an explicit DLPack reference.

The pointer path is conditional on ordinary Torch-owned, resizable CUDA storage
and the native allocator. Imported storage and other allocation backends retain
DLPack. Native MemPool allocations still use native block/stream bookkeeping;
uncached native allocations use synchronous cudaFree. Arbitrary extensions that
replace StorageImpl ownership must select ``kernel_argument_backend('dlpack')``.
"""

from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache

import numpy as np
import torch

_BACKEND = ContextVar("imaging_kernel_argument_backend", default="auto")


@contextmanager
def kernel_argument_backend(backend):
    """Select ``auto`` or the original ``dlpack`` export in this context only."""
    if backend not in ("auto", "dlpack"):
        raise ValueError("kernel argument backend must be auto or dlpack")
    token = _BACKEND.set(backend)
    try:
        yield
    finally:
        _BACKEND.reset(token)


@lru_cache(maxsize=1)
def _legacy_default_stream():
    # CuPy's default-stream policy is fixed at import. Read its actual stream tag,
    # not the environment on each tensor. Tag2 must preserve Torch's PTDS error.
    from cupy_backends.cuda.stream import get_default_stream_ptr

    return get_default_stream_ptr() == 1


def _pointer_stream(tensor, cupy):
    if (
        type(tensor) is not torch.Tensor
        or not tensor.is_cuda
        or tensor.layout != torch.strided
        or tensor.requires_grad
        or tensor.is_conj()
        or tensor.is_neg()
        or torch.is_inference(tensor)
        or torch.is_inference_mode_enabled()
        or not tensor.untyped_storage().resizable()
    ):
        return None
    index = tensor.device.index
    if index != torch.cuda.current_device() or index != cupy.cuda.runtime.getDevice():
        return None
    if (
        torch.cuda.memory.get_allocator_backend() != "native"
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    stream = torch.cuda.current_stream(index)
    pointer = stream.cuda_stream
    if (
        pointer != cupy.cuda.get_current_stream().ptr
        or pointer in (1, 2)
        or (pointer == 0 and not _legacy_default_stream())
    ):
        return None
    return stream


def kernel_argument(tensor, cupy):
    """Export a tet pointer on an already selected matching Torch/CuPy stream.

    Same-stream DLPack inserts no ordering event. Callers must still order earlier
    producers before this current stream, exactly as for the original export.
    Wrapper locals own inputs/outputs through launch; record_stream additionally
    protects native allocator consumption after enqueue, including temporary views.
    Any failed stream registration retains the original export and its exceptions.
    CUDA capture always uses DLPack; no graph-lifetime claim is made for raw pointers.
    """
    if _BACKEND.get() == "auto":
        stream = _pointer_stream(tensor, cupy)
        if stream is not None:
            try:
                tensor.record_stream(stream)
            except Exception:
                pass
            else:
                return np.uint64(tensor.data_ptr())
    return cupy.from_dlpack(tensor)


def launch_arguments(cupy):
    """Use only within the same device/stream/backend scope, through enqueue.

    The existing tet wrappers have no context switches between snapshot and launch.
    This is not a cached stream or a callable to retain across launch scopes.
    """
    if _BACKEND.get() == "dlpack":
        return cupy.from_dlpack
    index = torch.cuda.current_device()
    if (
        index != cupy.cuda.runtime.getDevice()
        or torch.cuda.memory.get_allocator_backend() != "native"
        or torch.cuda.is_current_stream_capturing()
    ):
        return cupy.from_dlpack
    stream = torch.cuda.current_stream(index)
    pointer = stream.cuda_stream
    if (
        pointer != cupy.cuda.get_current_stream().ptr
        or pointer in (1, 2)
        or (pointer == 0 and not _legacy_default_stream())
    ):
        return cupy.from_dlpack

    def argument(tensor):
        if (
            type(tensor) is torch.Tensor
            and tensor.is_cuda
            and tensor.layout == torch.strided
            and not tensor.requires_grad
            and not tensor.is_conj()
            and not tensor.is_neg()
            and not torch.is_inference(tensor)
            and not torch.is_inference_mode_enabled()
            and tensor.untyped_storage().resizable()
            and tensor.device.index == index
        ):
            try:
                tensor.record_stream(stream)
            except Exception:
                pass
            else:
                return np.uint64(tensor.data_ptr())
        return cupy.from_dlpack(tensor)

    return argument
