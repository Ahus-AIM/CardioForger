"""First-order CUDA adjoint of the fixed-membership thorax shadow reference.

The unchanged fused kernel supplies forward values. The default CUDA backward
keeps selected analytic interval and Boolean sample branches; the bounded Torch
oracle remains available via ``layer.shadow_backward_backend = "torch"``.
These derivatives do not include membership-boundary jump terms.
"""

import copy

import torch
from torch.autograd.function import once_differentiable

BACKWARD_CHUNK = 16384
BACKWARD_SAMPLE_BUDGET = 1 << 19
MAX_SAMPLES_PER_RAY = 1 << 16


def _replay_chunk(layer, samples):
    """Bound live organ samples independently of the fixed per-ray input limit."""
    chunk = getattr(layer, "shadow_backward_chunk", BACKWARD_CHUNK)
    if isinstance(chunk, bool) or not isinstance(chunk, int) or chunk < 1:
        raise ValueError("shadow_backward_chunk must be a positive integer")
    return min(chunk, max(1, BACKWARD_SAMPLE_BUDGET // samples))


class _Shadow(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, origin, layer, settings):
        from .shadow_cuda import _shadowing_forward

        time, frequency, alphas, baseline, samples, dtype, options = settings
        if not 1 <= samples <= MAX_SAMPLES_PER_RAY:
            raise ValueError("shadow gradient samples exceed the per-ray replay budget")
        ctx.backend = getattr(layer, "shadow_backward_backend", "cuda")
        if ctx.backend not in ("cuda", "torch"):
            raise ValueError("shadow_backward_backend must be cuda or torch")
        ctx.settings = settings
        ctx.chunk = _replay_chunk(layer, samples)
        ctx.skip_zero = getattr(layer, "shadow_backward_skip_zero", True)
        if not isinstance(ctx.skip_zero, bool):
            raise ValueError("shadow_backward_skip_zero must be bool")
        # Snapshot immutable pose/body settings so later packet/cache changes do
        # not alter this VJP. Tensor versions also detect exclusion-field edits.
        ctx.layer = copy.copy(layer)
        ctx.layer.model = copy.copy(layer.model)
        occluders = tuple(layer.model.occluders())
        ctx.layer.model.occluders = lambda: occluders
        ctx.layer.exclusion = copy.copy(layer.exclusion)
        ctx.save_for_backward(points, origin, layer.exclusion.distance)
        result = _shadowing_forward(
            layer,
            points.detach(),
            origin.detach(),
            time,
            frequency,
            alphas,
            baseline,
            samples,
            dtype,
            **options,
        )
        if options["diagnostics"]:
            ctx.mark_non_differentiable(result[1])
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream, *unused):
        points, origin, _field = ctx.saved_tensors
        time, frequency, alphas, baseline, samples, dtype, _options = ctx.settings
        need_points, need_origin = ctx.needs_input_grad[:2]
        if ctx.backend == "cuda":
            from .shadow_adjoint import shadow_backward

            return (
                *shadow_backward(
                    ctx.layer,
                    points,
                    origin,
                    upstream,
                    ctx.settings,
                    need_points,
                    need_origin,
                    ctx.skip_zero,
                ),
                None,
                None,
            )
        grad_points = torch.zeros_like(points) if need_points else None
        grad_origin = torch.zeros_like(origin) if need_origin else None
        chunk = ctx.chunk
        # Coefficient derivatives still consume every unchanged fused forward
        # factor. Only rays with exactly zero shadow cotangents skip geometry VJP.
        active_rows = (upstream != 0).nonzero().flatten() if ctx.skip_zero else None
        count = len(points) if active_rows is None else len(active_rows)
        for first in range(0, count, chunk):
            last = min(first + chunk, count)
            rows = slice(first, last) if active_rows is None else active_rows[first:last]
            # Consume this bounded local graph on CUDA. Detaching packed
            # values avoids the self-reference cycles of an identity pack hook.
            with (
                torch.enable_grad(),
                torch.autograd.graph.saved_tensors_hooks(
                    lambda value: value.detach(), lambda value: value
                ),
            ):
                p = points[rows].detach().requires_grad_(need_points)
                o = origin.detach().requires_grad_(need_origin)
                active = [value for value in (p, o) if value.requires_grad]
                value = ctx.layer.shadowing_reference(
                    p, o, time, frequency, alphas, baseline, samples
                ).to(dtype)
                gradients = (
                    torch.autograd.grad(value, active, upstream[rows], allow_unused=True)
                    if value.requires_grad
                    else (None,) * len(active)
                )
            # No graph or body-by-sample tensor survives the current chunk.
            gradients = iter(gradients)
            if need_points:
                gradient = next(gradients)
                if gradient is not None:
                    grad_points[rows] = gradient
            if need_origin:
                gradient = next(gradients)
                if gradient is not None:
                    grad_origin.add_(gradient)
            del value, p, o, active, gradients
        return grad_points, grad_origin, None, None


def shadowing_with_grad(
    layer, points, origin, time, frequency, alphas, baseline, samples, dtype, options
):
    points = points.to(device=layer.device, dtype=torch.float64).contiguous()
    origin = (
        torch.as_tensor(origin, device=layer.device, dtype=torch.float64).reshape(3).contiguous()
    )
    settings = (time, frequency, dict(alphas), baseline, samples, dtype, dict(options))
    return _Shadow.apply(points, origin, layer, settings)
