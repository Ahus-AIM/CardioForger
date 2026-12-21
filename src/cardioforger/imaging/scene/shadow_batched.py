"""Batch the unchanged thorax straight-ray law over multiple probe origins."""

import copy
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_MODULES = {}


def _forward(layer, points, origins, settings):
    import cupy

    from .shadow_cuda import _packet

    time, frequency, alphas, baseline, samples, dtype, options = settings
    mode = options.get("geometry_backend") or getattr(layer, "shadow_geometry_backend", "auto")
    sample_mode = options.get("sample_backend") or getattr(layer, "shadow_sample_backend", "auto")
    if mode not in ("auto", "interval", "fp64"):
        raise ValueError("shadow geometry backend must be auto, interval or fp64")
    if sample_mode not in ("auto", "direct"):
        raise ValueError("shadow sample backend must be auto or direct")
    shared = mode != "fp64" and sample_mode == "auto" and 1 <= samples <= 128
    result = torch.empty((len(origins), len(points)), device=points.device, dtype=dtype)
    if not result.numel():
        return result.T.contiguous()
    geometry, bodies, field, gi, bi = _packet(layer, time, frequency, alphas, baseline)
    index = points.device.index or 0
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            source = Path(__file__).with_name("shadow_kernels.cu").read_text()
            source += "\n" + Path(__file__).with_suffix(".cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        arrays = [
            cupy.from_dlpack(value.detach())
            for value in (points, origins, geometry, bodies, field, gi, bi, result)
        ]
        suffix = "f64" if dtype == torch.float64 else "f32"
        backend = "fp64" if mode == "fp64" else "shared" if shared else "interval"
        _MODULES[index].get_function(f"thorax_shadow_batch_{backend}_{suffix}")(
            (min((len(points) + 127) // 128, 4096), len(origins)),
            (128,),
            (
                arrays[0],
                np.int64(len(points)),
                arrays[1],
                arrays[2],
                arrays[3],
                np.int32(len(bodies)),
                arrays[4],
                *[np.int32(value) for value in field.shape],
                np.int32(samples),
                arrays[5],
                arrays[6],
                arrays[7],
            ),
            shared_mem=8 * samples if shared else 0,
        )
    return result.T.contiguous()


class _ShadowBatch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, origins, layer, settings):
        from .shadow_autograd import _replay_chunk

        _replay_chunk(layer, settings[4])
        ctx.settings = settings
        ctx.backend = getattr(layer, "shadow_backward_backend", "cuda")
        if ctx.backend not in ("cuda", "torch"):
            raise ValueError("shadow_backward_backend must be cuda or torch")
        ctx.skip_zero = getattr(layer, "shadow_backward_skip_zero", True)
        if not isinstance(ctx.skip_zero, bool):
            raise ValueError("shadow_backward_skip_zero must be bool")
        ctx.layer = copy.copy(layer)
        ctx.layer.model = copy.copy(layer.model)
        occluders = tuple(layer.model.occluders())
        ctx.layer.model.occluders = lambda: occluders
        ctx.layer.exclusion = copy.copy(layer.exclusion)
        ctx.save_for_backward(points, origins, layer.exclusion.distance)
        return _forward(layer, points, origins, settings)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        points, origins, _field = ctx.saved_tensors
        need_points, need_origins = ctx.needs_input_grad[:2]
        if ctx.backend == "cuda":
            from .shadow_adjoint import shadow_backward_batched

            gradients = shadow_backward_batched(
                ctx.layer,
                points,
                origins,
                upstream,
                ctx.settings,
                need_points,
                need_origins,
                ctx.skip_zero,
            )
        else:
            from .shadow_autograd import shadowing_with_grad

            time, frequency, alphas, baseline, samples, dtype, options = ctx.settings
            grad_points = torch.zeros_like(points) if need_points else None
            grad_origins = torch.zeros_like(origins) if need_origins else None
            for index in range(len(origins)):
                with (
                    torch.enable_grad(),
                    torch.autograd.graph.saved_tensors_hooks(
                        lambda value: value.detach(), lambda value: value
                    ),
                ):
                    p = points.detach().requires_grad_(need_points)
                    o = origins[index].detach().requires_grad_(need_origins)
                    value = shadowing_with_grad(
                        ctx.layer, p, o, time, frequency, alphas, baseline, samples, dtype, options
                    )
                    active = [v for v in (p, o) if v.requires_grad]
                    local = iter(torch.autograd.grad(value, active, upstream[:, index]))
                    if need_points:
                        grad_points.add_(next(local))
                    if need_origins:
                        grad_origins[index] = next(local)
            gradients = grad_points, grad_origins
        return *gradients, None, None


def shadowing_batched(
    layer,
    points,
    origins,
    time_s,
    frequency_hz,
    alphas=None,
    baseline=0.0,
    samples=32,
    dtype=torch.float32,
    *,
    geometry_backend=None,
    sample_backend=None,
):
    """Same factors ``[point, origin]`` with one first-order graph/launch batch.

    The Torch layer/backend remains a direct stacked reference. The fused path
    retains FP64 body intervals, original sample fractions and selected Boolean
    memberships. CUDA adjoints aggregate the shared points and all origins.
    """
    from .shadow_autograd import MAX_SAMPLES_PER_RAY

    if dtype not in (torch.float32, torch.float64):
        raise ValueError("shadow output dtype must be float32 or float64")
    if torch.is_grad_enabled():
        values = (time_s, frequency_hz, baseline, samples)
        if any(torch.is_tensor(value) and value.requires_grad for value in values):
            raise NotImplementedError("thorax shadow acquisition gradients are unsupported")
        if layer.exclusion.distance.requires_grad:
            raise NotImplementedError("thorax exclusion-field gradients are unsupported")
    if not 1 <= samples <= MAX_SAMPLES_PER_RAY:
        raise ValueError("shadow gradient samples exceed the per-ray replay budget")
    alphas = layer._alphas(alphas)
    points = points.to(device=layer.device, dtype=torch.float64).contiguous()
    origins = origins.to(device=layer.device, dtype=torch.float64).contiguous()
    if points.ndim != 2 or points.shape[1] != 3 or origins.ndim != 2 or origins.shape[1] != 3:
        raise ValueError("Batched shadow points and origins must have shape (N, 3)")
    if len(origins) > 65535:
        raise ValueError("Batched shadow supports at most 65535 origins")
    if not len(points) or not len(origins):
        return (
            points.new_zeros((len(points), len(origins)), dtype=dtype)
            + (points.sum() + origins.sum()).to(dtype) * 0
        )
    if getattr(layer, "shadow_backend", None) != "fused" or not points.is_cuda:
        result = torch.stack(
            [
                layer.shadowing_reference(
                    points, origin, time_s, frequency_hz, alphas, baseline, samples
                ).to(dtype)
                for origin in origins
            ],
            1,
        )
        return result + (points.sum() + origins.sum()).to(dtype) * 0
    settings = (
        time_s,
        frequency_hz,
        dict(alphas),
        baseline,
        samples,
        dtype,
        dict(geometry_backend=geometry_backend, sample_backend=sample_backend, diagnostics=False),
    )
    if torch.is_grad_enabled() and (points.requires_grad or origins.requires_grad):
        return _ShadowBatch.apply(points, origins, layer, settings)
    return _forward(layer, points, origins, settings)
