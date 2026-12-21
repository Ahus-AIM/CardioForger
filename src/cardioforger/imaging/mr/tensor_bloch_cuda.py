"""Exact full-history Bloch recurrence and its explicit, particle-local VJP."""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def _relax(state, pd, e1, e2, cosine, sine):
    x, y, z = state.unbind(-1)
    x, y = x * e2, y * e2
    return torch.stack((cosine * x - sine * y, sine * x + cosine * y, pd + (z - pd) * e1), -1)


def _torch_forward(values, excited, first_pulse, catalysation):
    initial, pd, e1t, e2t, e1r, e2r, crf, srf, ct, st, cr, sr = values
    state = torch.zeros_like(initial)
    signals, states, incoming, active_history = [], [], [], []
    for k in range(excited.shape[0]):
        state = torch.where((first_pulse == k)[:, None], initial, state)
        incoming.append(state)
        active = first_pulse <= k
        sign = 1 if (k - catalysation) % 2 == 0 else -1
        x, y, z = state.unbind(-1)
        rotated = torch.stack(
            (x, y * crf[k] - z * sign * srf[k], y * sign * srf[k] + z * crf[k]), -1
        )
        state = torch.where((excited[k] & active)[:, None], rotated, state)
        echo = _relax(state, pd, e1t, e2t, ct[k], st[k])
        state = torch.where(active[:, None], echo, state)
        states.append(state)
        active_history.append(active)
        signals.append(torch.stack((-sign * state[:, 1], sign * state[:, 0]), -1) * active[:, None])
        recovered = _relax(state, pd, e1r, e2r, cr[k], sr[k])
        state = torch.where(active[:, None], recovered, state)
    return (
        torch.stack(signals),
        state,
        torch.stack(states),
        torch.stack(active_history),
        torch.stack(incoming),
    )


def _relax_vjp(state, adjoint, pd, e1, e2, cosine, sine):
    x, y, z = state.unbind(-1)
    gx, gy, gz = adjoint.unbind(-1)
    gradient = torch.stack(
        (e2 * (cosine * gx + sine * gy), e2 * (-sine * gx + cosine * gy), e1 * gz), -1
    )
    return (
        gradient,
        (1 - e1) * gz,
        (z - pd) * gz,
        (cosine * x - sine * y) * gx + (sine * x + cosine * y) * gy,
        e2 * x * gx + e2 * y * gy,
        -e2 * y * gx + e2 * x * gy,
    )


def _torch_vjp(values, excited, first_pulse, catalysation, incoming, states, gradients):
    """Explicit reverse algebra, CPU-testable against the original autograd map."""
    initial, pd, e1t, e2t, e1r, e2r, crf, srf, ct, st, cr, sr = values
    gs, gf, gh = gradients
    state_adjoint = torch.zeros_like(initial) if gf is None else gf
    ginitial = torch.zeros_like(initial)
    shared = [torch.zeros_like(v) for v in (pd, e1t, e2t, e1r, e2r)]
    spatial = [[] for _ in range(6)]
    for k in range(excited.shape[0] - 1, -1, -1):
        active = first_pulse <= k
        sign = 1 if (k - catalysation) % 2 == 0 else -1
        echo = states[k]
        result = _relax_vjp(echo, state_adjoint, pd, e1r, e2r, cr[k], sr[k])
        g = torch.where(active[:, None], result[0], state_adjoint)
        shared[0] = shared[0] + result[1] * active
        shared[3] = shared[3] + result[2] * active
        shared[4] = shared[4] + result[3] * active
        spatial[4].append(result[4] * active)
        spatial[5].append(result[5] * active)
        if gh is not None:
            g = g + gh[k]
        if gs is not None:
            g = (
                g
                + torch.stack((sign * gs[k, :, 1], -sign * gs[k, :, 0], torch.zeros_like(pd)), -1)
                * active[:, None]
            )
        x, y, z = incoming[k].unbind(-1)
        rotation = torch.stack(
            (x, y * crf[k] - z * sign * srf[k], y * sign * srf[k] + z * crf[k]), -1
        )
        rf = active & excited[k]
        rotation = torch.where(rf[:, None], rotation, incoming[k])
        result = _relax_vjp(rotation, g, pd, e1t, e2t, ct[k], st[k])
        g = torch.where(active[:, None], result[0], g)
        shared[0] = shared[0] + result[1] * active
        shared[1] = shared[1] + result[2] * active
        shared[2] = shared[2] + result[3] * active
        spatial[2].append(result[4] * active)
        spatial[3].append(result[5] * active)
        gx, gy, gz = g.unbind(-1)
        spatial[0].append((y * gy + z * gz) * rf)
        spatial[1].append((-sign * z * gy + sign * y * gz) * rf)
        before = torch.stack(
            (gx, crf[k] * gy + sign * srf[k] * gz, -sign * srf[k] * gy + crf[k] * gz), -1
        )
        g = torch.where(rf[:, None], before, g)
        born = first_pulse == k
        ginitial = ginitial + g * born[:, None]
        state_adjoint = g * (~born)[:, None]
    return (ginitial, *shared, *(torch.stack(v[::-1]) for v in spatial))


def _higher_order_vjp(values, excited, first_pulse, catalysation, gradients, needs_input_grad):
    """Differentiable PARTIAL VJPs at independent custom-function input ports.

    Original inputs can be correlated or occupy multiple ports. Differentiating
    the replay directly with respect to those originals would include ancestry
    between ports and then count it again when autograd chains the returned VJPs.
    Separate differentiable views cut that replay ancestry at each input port,
    while preserving the original parent graph for correct higher derivatives.
    """
    proxies = tuple(value.view_as(value) for value in values)
    outputs = _torch_forward(proxies, excited, first_pulse, catalysation)[:3]
    pairs = [(out, grad) for out, grad in zip(outputs, gradients, strict=True) if grad is not None]
    selected = [value for value, needed in zip(proxies, needs_input_grad, strict=True) if needed]
    derivatives = torch.autograd.grad(
        [out for out, grad in pairs],
        selected,
        [grad for out, grad in pairs],
        create_graph=True,
        allow_unused=True,
    )
    iterator = iter(derivatives)
    return tuple(next(iterator) if needed else None for needed in needs_input_grad)


def _launch(
    name, values, excited, first_pulse, catalysation, outputs, *, gradients=(), flags=0, needs=4095
):
    import cupy

    initial = values[0]
    device = initial.device.index
    if device is None:
        device = torch.cuda.current_device()
    particles, pulses = initial.shape[0], excited.shape[0]
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(device),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
    ):
        key = device, initial.dtype, needs
        if key not in _MODULES:
            dtype = "double" if initial.dtype == torch.float64 else "float"
            source = Path(__file__).with_suffix(".cu").read_text().replace("SCALAR_T", dtype)
            source = "#define GRAD_MASK " + str(needs) + "\n" + source
            _MODULES[key] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        args = (
            *values,
            excited,
            first_pulse,
            np.int64(particles),
            np.int32(pulses),
            np.int32(catalysation),
            *outputs,
            *gradients,
            np.int32(flags),
        )
        stream = torch.cuda.current_stream(device)
        for value in args:
            if isinstance(value, torch.Tensor):
                value.record_stream(stream)
        # DLPack exports raw storage only. The enclosing autograd Function
        # supplies the full VJP and retains original tensors/version guards;
        # this ABI view never replaces an input in the differentiable graph.
        converted = tuple(
            cupy.from_dlpack(v.detach()) if isinstance(v, torch.Tensor) else v for v in args
        )
        if particles:
            _MODULES[key].get_function(name)(((particles + 127) // 128,), (128,), converted)


class _FusedBloch(torch.autograd.Function):
    @staticmethod
    def forward(ctx, *arguments):
        values, excited, first_pulse, catalysation = (
            arguments[:12],
            arguments[12],
            arguments[13],
            arguments[14],
        )
        packed = tuple(v.contiguous() for v in values)
        exc, first = excited.contiguous(), first_pulse.contiguous()
        pulses, particles = exc.shape
        initial = values[0]
        signal = initial.new_empty((pulses, particles, 2))
        final = initial.new_empty((particles, 3))
        states = initial.new_empty((pulses, particles, 3))
        incoming = initial.new_empty((pulses, particles, 3))
        active = torch.empty((pulses, particles), dtype=torch.bool, device=initial.device)
        _launch(
            "bloch_forward",
            packed,
            exc,
            first,
            catalysation,
            (signal, final, states, incoming, active),
        )
        # Save originals as well as packed numerical values: changed views/inputs
        # must trigger PyTorch's mutation/version guard before any backward launch.
        ctx.save_for_backward(*values, *packed, excited, first_pulse, exc, first, incoming, states)
        ctx.catalysation = catalysation
        ctx.set_materialize_grads(False)
        ctx.mark_non_differentiable(active)
        return signal, final, states, active

    @staticmethod
    def backward(ctx, gs, gf, gh, _ga):
        saved = ctx.saved_tensors
        original, packed = saved[:12], saved[12:24]
        excited, first_pulse, exc, first, incoming, states = saved[24:]
        if torch.is_grad_enabled():
            # Full higher-order graph through the unchanged Torch recurrence.
            with torch.enable_grad():
                result = _higher_order_vjp(
                    original,
                    excited,
                    first_pulse,
                    ctx.catalysation,
                    (gs, gf, gh),
                    ctx.needs_input_grad[:12],
                )
        else:
            needs = ctx.needs_input_grad[:12]
            empty = packed[0].new_empty(0)
            result = tuple(
                torch.empty_like(v) if need else empty
                for v, need in zip(packed, needs, strict=True)
            )
            empty = packed[0].new_empty(0)
            grads = tuple(empty if g is None else g.contiguous() for g in (gs, gf, gh))
            flags = int(gs is not None) + 2 * int(gf is not None) + 4 * int(gh is not None)
            _launch(
                "bloch_backward",
                packed,
                exc,
                first,
                ctx.catalysation,
                (incoming, states),
                gradients=(*grads, *result),
                flags=flags,
                needs=sum(int(need) << i for i, need in enumerate(needs)),
            )
        return (
            *(
                r if need else None
                for r, need in zip(result, ctx.needs_input_grad[:12], strict=True)
            ),
            None,
            None,
            None,
        )


def fused_bloch(values, excited, first_pulse, catalysation):
    """CUDA coefficient map, retaining signal/state/final-state and all input VJPs."""
    if len(values) != 12:
        raise ValueError("Bloch coefficient map needs twelve continuous tensor inputs")
    initial = values[0]
    if initial.device.type != "cuda" or initial.dtype not in (torch.float32, torch.float64):
        raise ValueError("Fused Bloch needs CUDA float32/float64 inputs")
    pulses, particles = excited.shape
    expected = [
        (particles, 3),
        *((particles,) for _ in range(5)),
        *((pulses, particles) for _ in range(6)),
    ]
    if any(
        v.shape != shape or v.dtype != initial.dtype or v.device != initial.device
        for v, shape in zip(values, expected, strict=True)
    ):
        raise ValueError("Bloch coefficient shapes/dtypes/devices differ")
    if (
        excited.dtype != torch.bool
        or first_pulse.dtype != torch.long
        or first_pulse.shape != (particles,)
    ):
        raise ValueError("Fused Bloch needs boolean pulse masks and int64 first-pulse vector")
    if excited.device != initial.device or first_pulse.device != initial.device:
        raise ValueError("Fused Bloch masks/first-pulse devices differ")
    return _FusedBloch.apply(*values, excited, first_pulse, catalysation)
