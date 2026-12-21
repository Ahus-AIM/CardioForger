"""Bounded CUDA Torch adjoints for the original fused receive/aperture model.

The CUDA kernels remain the forward implementation. Only requested first derivatives
recompute local float32 expressions, including cubic time and attenuation-class
interpolation. Integer bins, visibility, depth gates and clamp boundaries retain the
Torch reference's piecewise derivative. These are discretized-model derivatives;
no derivative of visibility events or stochastic screen construction is inferred.
"""

import torch
from torch.autograd.function import once_differentiable

# Bound per-(source, element) temporaries independently of the forward chunk size.
_ADJOINT_PAIRS = 65536


def requested(*inputs):
    return torch.is_grad_enabled() and any(
        isinstance(value, torch.Tensor) and value.requires_grad for value in inputs
    )


def fixed_parameters(values, screen=None):
    """Fail explicitly for model parameters outside this first-derivative interface."""
    parameters = list(values)
    if screen is not None:
        parameters.extend((screen.frequency, screen.phase, screen.scale))
        parameters.extend(vars(screen.config).values())
    if any(isinstance(value, torch.Tensor) and value.requires_grad for value in parameters):
        raise ValueError("Fused ultrasound gradients require fixed constants and screen parameters")


def _receive_objective(inputs, spec, upstream):
    q, path, gain, element_x, vectors, incident, transmit_delay = inputs
    samples, classes, constants, wavenumber, screen, _ = spec
    speed, rate, directivity, reference, alpha, slope_sigma, max_path, power = constants
    q, path, gain, element_x = (x.float() for x in (q, path, gain, element_x))
    delta_x = q[:, :1] - element_x[None]
    r2 = delta_x.square() + q[:, 1:2].square() + q[:, 2:3].square()
    receive = r2.clamp_min(1e-12).sqrt()
    total = path[:, None] + receive
    if screen is None:
        sample = total / speed * rate
    else:
        precise_dx = q[:, :1].double() - element_x[None].double()
        precise_receive = (
            (precise_dx.square() + q[:, 1:2].double().square() + q[:, 2:3].double().square())
            .clamp_min(1e-12)
            .sqrt()
        )
        arrival = (path[:, None].double() + precise_receive) / speed
        sample = (
            (arrival + transmit_delay[:, None].double() + screen.delay(q, element_x).double())
            * rate
        ).float()
    base = sample.floor().long()
    u = sample - base
    weights = (
        -u * (u - 1) * (u - 2) / 6,
        (u + 1) * (u - 1) * (u - 2) / 2,
        -(u + 1) * u * (u - 2) / 2,
        (u + 1) * u * (u - 1) / 6,
    )
    loss_exponent = -alpha * total
    if power:
        loss_exponent = loss_exponent + 0.5 * (slope_sigma * total).square()
    amplitude = (
        gain[:, None]
        * torch.sinc(directivity * delta_x / receive)
        * (reference / receive)
        * loss_exponent.exp()
    )
    if vectors is not None:
        vector = vectors.float()[:, None, :]
        outward = torch.stack(
            (-delta_x, -q[:, 1:2].expand_as(delta_x), -q[:, 2:3].expand_as(delta_x)), -1
        )
        projection = (outward / receive[..., None] * vector).sum(-1)
        incoming = (incident.float() * vectors.float()).sum(-1)[:, None]
        visible = ((incoming > 0) & (projection < 0)) | ((incoming < 0) & (projection > 0))
        amplitude = amplitude * torch.where(visible, projection, 0)
    if power:
        position = (total / max_path).clamp(0, 1) * (classes - 1)
        lower = position.floor().clamp_max(classes - 2)
        upper_weight = position - lower
        split = ((lower, amplitude * (1 - upper_weight)), (lower + 1, amplitude * upper_weight))
    else:
        split = ((torch.zeros_like(base), amplitude),)
    rows = torch.arange(len(element_x), device=q.device)[None] * samples
    size = len(element_x) * samples
    objective = amplitude.sum() * 0
    for cls, class_gain in split:
        for offset, weight in zip((-1, 0, 1, 2), weights, strict=True):
            index = base + offset
            valid = (index >= 0) & (index < samples)
            flat = cls.long() * size + rows + index.clamp(0, samples - 1)
            if vectors is None:
                source = class_gain * weight
                adjoint = upstream[flat]
            else:
                source = class_gain * weight
                adjoint = upstream[flat] / (wavenumber * receive)
                adjoint = adjoint + upstream[flat + classes * size]
            objective = objective + (source * valid * adjoint).sum()
    return objective


class Receive(torch.autograd.Function):
    @staticmethod
    def forward(ctx, impulses, points, path, gain, element_x, vectors, incident, tx_delay, spec):
        ctx.spec = spec
        ctx.save_for_backward(points, path, gain, element_x, vectors, incident, tx_delay)
        ctx.mark_dirty(impulses)
        spec[-1](impulses, points, path, gain, element_x, vectors, incident, tx_delay)
        return impulses

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        saved = ctx.saved_tensors
        needed = ctx.needs_input_grad[1:8]
        gradients = [
            torch.zeros_like(x) if need else None for x, need in zip(saved, needed, strict=True)
        ]
        chunk = max(1, _ADJOINT_PAIRS // max(1, len(saved[3])))
        for start in range(0, len(saved[0]), chunk):
            end = start + chunk
            with torch.enable_grad():
                local = [
                    (value if i == 3 else value[start:end]).detach().requires_grad_(need)
                    if value is not None
                    else None
                    for i, (value, need) in enumerate(zip(saved, needed, strict=True))
                ]
                variables = [value for value, need in zip(local, needed, strict=True) if need]
                objective = _receive_objective(local, ctx.spec, upstream)
                # Hard visibility depends on incident direction only through bools.
                objective = objective + sum(value.sum() * 0 for value in variables)
                result = torch.autograd.grad(objective, variables, allow_unused=True)
            cursor = 0
            for i, need in enumerate(needed):
                if not need:
                    continue
                derivative = result[cursor]
                cursor += 1
                if derivative is not None:
                    if i == 3:
                        gradients[i].add_(derivative)
                    else:
                        gradients[i][start:end].copy_(derivative)
        return (upstream, *gradients, None)


def _aperture(points, element_x, delay, apod, constants):
    k, speed, directivity, reference, scale = constants
    q, ex, delay, apod = (x.float() for x in (points, element_x, delay, apod))
    dx = q[:, :1] - ex[None]
    r = (dx.square() + q[:, 1:2].square() + q[:, 2:3].square()).clamp_min(1e-12).sqrt()
    phase = -k * (speed * delay[None] + r)
    amplitude = apod[None] * torch.sinc(directivity * dx / r) * (reference / r)
    field = torch.complex(amplitude * phase.cos(), amplitude * phase.sin()).sum(-1)
    return field.abs() / scale * (q[:, 2] > 0)


class Aperture(torch.autograd.Function):
    @staticmethod
    def forward(ctx, points, element_x, delay, apod, constants, launch):
        ctx.constants = constants
        ctx.save_for_backward(points, element_x, delay, apod)
        return launch(points, element_x, delay, apod)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        saved = ctx.saved_tensors
        needed = ctx.needs_input_grad[:4]
        gradients = [
            torch.zeros_like(x) if need else None for x, need in zip(saved, needed, strict=True)
        ]
        chunk = max(1, _ADJOINT_PAIRS // max(1, len(saved[1])))
        for start in range(0, len(saved[0]), chunk):
            end = start + chunk
            with torch.enable_grad():
                local = [
                    (value[start:end] if i == 0 else value).detach().requires_grad_(need)
                    for i, (value, need) in enumerate(zip(saved, needed, strict=True))
                ]
                variables = [value for value, need in zip(local, needed, strict=True) if need]
                result = torch.autograd.grad(
                    _aperture(*local, ctx.constants), variables, upstream[start:end]
                )
            cursor = 0
            for i, need in enumerate(needed):
                if need:
                    if i == 0:
                        gradients[i][start:end].copy_(result[cursor])
                    else:
                        gradients[i].add_(result[cursor])
                    cursor += 1
        return (*gradients, None, None)
