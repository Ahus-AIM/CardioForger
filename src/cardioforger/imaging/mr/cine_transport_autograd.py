"""First-order CUDA adjoints for fixed-geometry MR history primitives.

The full moving-field/RK2/Bloch equations are unchanged. Geometry and gamma
derivatives retain the original Torch operator; live state,
relaxation, off-resonance, velocity, envelope gradient/moment, flip and excitation
use these exact adjoints.
"""

import numpy as np
import torch
from torch.autograd.function import once_differentiable

from . import cine_transport_cuda as fused


def _run(ctx, name, tensors, scalars, output):
    token = fused._STRICT_REFERENCE.set(ctx.strict)
    try:
        return fused._launch(name, tensors, scalars, output)
    finally:
        fused._STRICT_REFERENCE.reset(token)


class _Rotate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, state, degrees, excitation, sign):
        # Differentiable history retains the original Torch transcendental
        # precision; inference keeps its fast policy.
        ctx.strict = True
        ctx.sign = sign
        ctx.save_for_backward(state, degrees, excitation)
        return _run(
            ctx,
            "rotate",
            (state, excitation, degrees),
            (np.int32(excitation.numel()), np.float32(0), np.int32(sign)),
            torch.empty_like(state),
        )

    @staticmethod
    def backward(ctx, gradient):
        state, degrees, excitation = ctx.saved_tensors
        if torch.is_grad_enabled():
            # Standalone RF rotation supported higher derivatives before this
            # optimization; retain them through ordinary Torch operations.
            angle = torch.deg2rad(degrees) * excitation * ctx.sign
            c, s = angle.cos(), angle.sin()
            gx, gy, gz = gradient.unbind(-1)
            _, y, z = state.unbind(-1)
            ga = gy * (-s * y - c * z) + gz * (c * y - s * z)
            gs = torch.stack((gx, c * gy + s * gz, -s * gy + c * gz), -1)
            gd = (ga * excitation * (torch.pi / 180) * ctx.sign).sum().reshape_as(degrees)
            ge = ga * torch.deg2rad(degrees) * ctx.sign
            return (
                gs if ctx.needs_input_grad[0] else None,
                gd if ctx.needs_input_grad[1] else None,
                ge if ctx.needs_input_grad[2] else None,
                None,
            )
        gradient = gradient.contiguous()
        gs = torch.empty_like(state) if ctx.needs_input_grad[0] else None
        ge = torch.empty_like(excitation) if ctx.needs_input_grad[2] else None
        blocks = min((excitation.numel() + 127) // 128, 65535)
        partial = degrees.new_empty(blocks) if ctx.needs_input_grad[1] else None
        _run(
            ctx,
            "rotate_backward",
            (state, excitation, degrees, gradient, gs, ge, partial),
            (np.int32(excitation.numel()), np.int32(ctx.sign)),
            gradient,
        )
        return gs, None if partial is None else partial.sum().reshape_as(degrees), ge, None


class _Advance(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        state,
        velocity,
        t1,
        t2,
        frequency,
        positions,
        origin,
        rotation,
        gradient,
        moment,
        spacing,
        duration,
        gamma,
        velocity_support,
        replayed_state,
        taped_input,
    ):
        # Differentiable history retains the original Torch transcendental
        # precision; inference keeps its fast policy.
        ctx.strict = True
        shape = state.shape[:-1]
        factor = fused._factor(tuple(shape), float(spacing), state.device)
        tensors = (
            state,
            velocity,
            t1,
            t2,
            frequency,
            positions,
            origin,
            rotation,
            factor,
            gradient,
            moment,
        )
        ctx.save_for_backward(*tensors, velocity_support, taped_input)
        ctx.scalars = (
            np.int32(state.numel() // 3),
            *(np.int32(v) for v in shape),
            np.float32(spacing),
            np.float32(duration),
            np.float32(0.5 * duration),
            np.float32(duration * 1000),
            np.float32(gamma / (2 * np.pi)),
            np.int32(0 if gradient is None else 2),
        )
        if replayed_state is not None:
            return replayed_state.detach()
        return _run(ctx, "advance", tensors, ctx.scalars, torch.empty_like(state))

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        saved_all = ctx.saved_tensors
        saved = saved_all[:-2]
        velocity_support, taped_input = saved_all[-2:]
        state, velocity, t1, t2, frequency = saved[:5]
        gradient = gradient.contiguous()
        shapes = [v.shape for v in (state, velocity, t1, t2, frequency)]
        sizes = [
            v.numel() if need else 0
            for v, need in zip(saved[:5], ctx.needs_input_grad[:5], strict=True)
        ]
        packed = gradient.new_zeros(sum(sizes))
        chunks = iter(packed.split([n for n in sizes if n]))
        outputs = [
            next(chunks).reshape(shape) if n else None
            for n, shape in zip(sizes, shapes, strict=True)
        ]
        blocks = min((state.numel() // 3 + 127) // 128, 65535)
        partial = (
            gradient.new_empty((blocks, 3))
            if ctx.needs_input_grad[8] or ctx.needs_input_grad[9]
            else None
        )
        _run(
            ctx,
            "advance_backward",
            (*saved, gradient, *outputs, partial, velocity_support, taped_input),
            ctx.scalars,
            gradient,
        )
        # E = moment + half_dt * gradient. The CUDA reduction returns dL/dE;
        # the ordinary moment recurrence carries earlier-event contributions.
        effective = None if partial is None else partial.sum(0)
        grad_g = effective * float(ctx.scalars[6]) if ctx.needs_input_grad[8] else None
        grad_m = effective if ctx.needs_input_grad[9] else None
        return (*outputs, None, None, None, grad_g, grad_m, None, None, None, None, None, None)


def rotate(state, degrees, excitation, sign):
    return _Rotate.apply(state, degrees, excitation, sign)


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
):
    return _Advance.apply(
        state,
        source.velocity_m_s,
        source.t1_ms,
        source.t2_ms,
        source.frequency_hz,
        positions_m,
        origin_m,
        rotation,
        gradient_t_m,
        carrier_moment_t_s_m,
        spacing_m,
        duration_s,
        gamma_rad_s_t,
        getattr(source, "velocity_gradient_support", None),
        replayed_state,
        taped_input,
    )
