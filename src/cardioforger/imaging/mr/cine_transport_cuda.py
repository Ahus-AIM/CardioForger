"""FP32 CUDA execution of the unchanged cine transport/Bloch step.

Inference retains fast transcendental math; first-order fixed-geometry adjoints
retain original Torch-like transcendental precision. Unsupported derivatives,
dtypes and devices keep the independent Torch operator. Only normalization
constants are cached, never live physical fields, states or autograd graphs.
"""

import hashlib
import math
import os
import subprocess
import tempfile
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode

from .advection_cuda import _OPTIONS, _TORCH_BUILD, _compiler

_MODULES = {}
_STRICT_REFERENCE = ContextVar("mr_strict_math_reference", default=False)


def math_policy():
    """Policy for eligible CUDA inference; gradient primitives retain strict math."""
    return "strict_reference" if _STRICT_REFERENCE.get() else "fast_transcendentals"


@contextmanager
def strict_reference():
    """Explicit numerical-oracle scope; ordinary acquisition calls always use fast math."""
    token = _STRICT_REFERENCE.set(True)
    try:
        yield
    finally:
        _STRICT_REFERENCE.reset(token)


def _tensors_eligible(tensors, *, allow_grad=False):
    first = tensors[0]
    return (
        type(first) is torch.Tensor
        and first.is_cuda
        and first.dtype == torch.float32
        and torch.version.git_version == _TORCH_BUILD
        and torch.cuda.get_device_capability(first.device) == (12, 0)
        and not torch.backends.cuda.matmul.allow_tf32
        and torch.cuda.memory.get_allocator_backend() == "native"
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch.jit.is_tracing()
        and not torch.compiler.is_compiling()
        and first.device.index == torch.cuda.current_device()
        and all(
            type(t) is torch.Tensor
            and t.device == first.device
            and t.dtype == torch.float32
            and t.layout == torch.strided
            and t.is_contiguous()
            and (allow_grad or not t.requires_grad)
            and not t.is_conj()
            and not t.is_neg()
            for t in tensors
        )
        and _compiler() is not None
    )


@lru_cache(maxsize=16)
def _factor(shape, spacing, device):
    size = torch.tensor(shape, device=device, dtype=torch.float32) * spacing
    return 2.0 / size


def _module(index, cupy):
    strict = _STRICT_REFERENCE.get()
    module_key = (index, strict)
    if module_key not in _MODULES:
        source = Path(__file__).with_suffix(".cu")
        compiler, version = _compiler()
        options = (*_OPTIONS, "-DCARDIAC_MR_STRICT_REFERENCE=1") if strict else _OPTIONS
        key = hashlib.sha256(source.read_bytes() + repr((version, options)).encode()).hexdigest()
        cache = Path(cupy.cuda.compiler.get_cache_dir())
        cache.mkdir(parents=True, exist_ok=True)
        ptx = cache / f"mr_cine_transport_{key}.ptx"
        if not ptx.is_file():
            descriptor, temporary = tempfile.mkstemp(prefix="mr_cine_", suffix=".ptx", dir=cache)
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


def _launch(name, tensors, scalars, output, *, threads=128):
    import cupy

    index = output.device.index
    stream = torch.cuda.current_stream(index)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        for t in (*tensors, output):
            if t is not None:
                t.record_stream(stream)
        pointers = tuple(np.uint64(0 if t is None else t.data_ptr()) for t in tensors)
        _module(index, cupy).get_function(name)(
            (min((output.numel() // 3 + threads - 1) // threads, 65535),),
            (threads,),
            (*pointers, np.uint64(output.data_ptr()), *scalars),
        )
    return output


def rotate(state, degrees, excitation, sign):
    need_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (state, degrees, excitation)
    )
    # Match Torch's existing cast for native FP64 scalar controls. Graph capture
    # already prepares this cast once; eager inference must use the same math.
    if (
        type(degrees) is torch.Tensor
        and degrees.dtype == torch.float64
        and degrees.ndim == 0
        and degrees.device == state.device
        and (need_grad or not degrees.requires_grad)
        and _tensors_eligible((state, excitation), allow_grad=need_grad)
    ):
        degrees = degrees.to(dtype=torch.float32)
    extra = (degrees,) if isinstance(degrees, torch.Tensor) else ()
    if not _tensors_eligible((state, excitation, *extra), allow_grad=need_grad):
        return None
    if state.shape != (*excitation.shape, 3):
        return None
    if extra:
        if degrees.ndim != 0:
            return None
        pointer, value = degrees, 0.0
    else:
        if type(degrees) not in (float, int) or not math.isfinite(degrees):
            return None
        pointer, value = None, degrees
    n = excitation.numel()
    if not 0 < n < 2**31 // 3:
        return None
    if need_grad:
        from . import cine_transport_autograd

        degrees = torch.as_tensor(degrees, dtype=state.dtype, device=state.device)
        return cine_transport_autograd.rotate(state, degrees, excitation, sign)
    return _launch(
        "rotate",
        (state, excitation, pointer),
        (np.int32(n), np.float32(value), np.int32(sign)),
        torch.empty_like(state),
    )


def advance(
    state,
    source,
    *,
    positions_m,
    origin_m,
    spacing_m,
    duration_s,
    rotation,
    gradient_t_m,
    carrier_moment_t_s_m,
    gamma_rad_s_t,
    replayed_state=None,
    taped_input=None,
    stationary=None,
):
    # The explicitly encoded diagnostic retains the original GEMV. Its large spatial carrier needs
    # its own rounding contract.
    if gradient_t_m is not None and carrier_moment_t_s_m is None:
        return None
    fields = (
        state,
        source.velocity_m_s,
        source.t1_ms,
        source.t2_ms,
        source.frequency_hz,
        positions_m,
        origin_m,
    )
    extras = tuple(t for t in (rotation, gradient_t_m, carrier_moment_t_s_m) if t is not None)
    need_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (*fields[:5], gradient_t_m, carrier_moment_t_s_m)
    )
    # Their derivatives continue through the independent Torch implementation.
    if need_grad and (
        any(isinstance(t, torch.Tensor) and t.requires_grad for t in (*fields[5:], rotation))
        or torch.are_deterministic_algorithms_enabled()
    ):
        return None
    if (
        type(spacing_m) not in (float, int)
        or type(duration_s) not in (float, int)
        or type(gamma_rad_s_t) not in (float, int)
        or not _tensors_eligible((*fields, *extras), allow_grad=need_grad)
    ):
        return None
    shape = state.shape[:-1]
    if (
        len(shape) != 3
        or state.shape[-1] != 3
        or source.velocity_m_s.shape != (3, *shape)
        or not 0 < state.numel() < 2**31
    ):
        return None
    if any(t.shape != shape for t in (source.t1_ms, source.t2_ms, source.frequency_hz)):
        return None
    # Coincident lower/upper bounds have a distinct Torch clamp subgradient.
    # Retain that operator for degenerate axes rather than widening this scope.
    if need_grad and min(shape) < 2:
        return None
    if (
        positions_m.shape != state.shape
        or origin_m.shape != (3,)
        or (rotation is not None and rotation.shape != (3, 3))
    ):
        return None
    if any(t.shape != (3,) for t in (gradient_t_m, carrier_moment_t_s_m) if t is not None):
        return None
    if not (math.isfinite(spacing_m) and spacing_m > 0 and math.isfinite(duration_s)):
        return None
    support = getattr(source, "velocity_gradient_support", None)
    if support is not None and not (
        type(support) is torch.Tensor
        and support.device == state.device
        and support.dtype == state.dtype
        and support.shape == shape
        and support.is_contiguous()
        and not support.requires_grad
    ):
        return None
    if need_grad:
        from . import cine_transport_autograd

        return cine_transport_autograd.advance(
            state,
            source,
            positions_m=positions_m,
            origin_m=origin_m,
            spacing_m=spacing_m,
            duration_s=duration_s,
            rotation=rotation,
            gradient_t_m=gradient_t_m,
            carrier_moment_t_s_m=carrier_moment_t_s_m,
            gamma_rad_s_t=gamma_rad_s_t,
            replayed_state=replayed_state,
            taped_input=taped_input,
        )
    factor = _factor(tuple(shape), float(spacing_m), state.device)
    mode = 0 if gradient_t_m is None else 2
    tensors = (
        *fields[:5],
        positions_m,
        origin_m,
        rotation,
        factor,
        gradient_t_m,
        carrier_moment_t_s_m,
    )
    scalars = (
        np.int32(state.numel() // 3),
        *(np.int32(v) for v in shape),
        np.float32(spacing_m),
        np.float32(duration_s),
        np.float32(0.5 * duration_s),
        np.float32(duration_s * 1000),
        np.float32(gamma_rad_s_t / (2 * math.pi)),
        np.int32(mode),
    )
    output = torch.empty_like(state)
    if stationary is not None:
        return _launch("advance_stationary", (*tensors, stationary), scalars, output)
    return _launch("advance", tensors, scalars, output)


def capture_supported(state, source, geometry, flip_deg):
    """Metadata-only check for the inference graph scheduler.

    The scheduler must warm ``advance``/``rotate`` before capture. Gradients and
    carrier moments supplied inside a graph must be contiguous FP32 vectors.
    """
    fields = (
        state,
        source.velocity_m_s,
        source.t1_ms,
        source.t2_ms,
        source.frequency_hz,
        source.excitation_scale,
        geometry["positions_m"],
        geometry["origin_m"],
    )
    rotation = geometry.get("rotation")
    fields += () if rotation is None else (rotation,)
    if isinstance(flip_deg, torch.Tensor):
        if flip_deg.ndim != 0:
            return False
        fields += (flip_deg,)
    elif type(flip_deg) not in (float, int) or not math.isfinite(flip_deg):
        return False
    shape = state.shape[:-1]
    spacing = geometry["spacing_m"]
    return (
        _tensors_eligible(fields)
        and type(spacing) in (float, int)
        and math.isfinite(spacing)
        and spacing > 0
        and type(geometry.get("gamma_rad_s_t", 267522187.44)) in (float, int)
        and len(shape) == 3
        and state.shape[-1] == 3
        and all(
            t.shape == shape
            for t in (source.t1_ms, source.t2_ms, source.frequency_hz, source.excitation_scale)
        )
        and source.velocity_m_s.shape == (3, *shape)
        and geometry["positions_m"].shape == state.shape
        and geometry["origin_m"].shape == (3,)
        and (rotation is None or rotation.shape == (3, 3))
        and 0 < state.numel() < 2**31
    )


def capture_resources(state, geometry):
    """Keep these tiny external tensors alive for the captured graph lifetime."""
    return (_factor(tuple(state.shape[:-1]), float(geometry["spacing_m"]), state.device),)
