"""One differentiable interpreter for ideal RF, evolution, spoiling and ADC events.

Prepared inflow follows nonselective RF history; selective RF does not reset it.
The reservoir extends boundary materials, not unobserved whole-body geometry.
"""

import math

import torch
from torch.utils.checkpoint import checkpoint

from .cine_spin_history import advance
from .pulse_sequence import scalar
from .tensor_flow import _relax


def rotate(state, flip_deg, phase_deg, excitation):
    """Rodrigues RF rotation about any transverse axis, with live flip/phase/B1."""
    flip = torch.as_tensor(flip_deg, device=state.device, dtype=state.dtype)
    phase = torch.as_tensor(phase_deg, device=state.device, dtype=state.dtype)
    angle, phase = torch.deg2rad(flip) * excitation, torch.deg2rad(phase)
    nx, ny = phase.cos(), phase.sin()
    x, y, z = state.unbind(-1)
    dot, cosine, sine = nx * x + ny * y, angle.cos(), angle.sin()
    return torch.stack(
        (
            cosine * x + sine * ny * z + (1 - cosine) * nx * dot,
            cosine * y - sine * nx * z + (1 - cosine) * ny * dot,
            cosine * z + sine * (nx * y - ny * x),
        ),
        -1,
    )


def spoil(state):
    """Explicit ideal complete transverse spoiling; longitudinal history retained."""
    return torch.stack(
        (torch.zeros_like(state[..., 0]), torch.zeros_like(state[..., 1]), state[..., 2]), -1
    )


def evolve(
    state,
    reservoir,
    *,
    bank,
    start_s,
    duration_s,
    nominal_duration_s,
    gradient,
    moment,
    geometry,
    max_step_s,
):
    steps = max(1, math.ceil(nominal_duration_s / max_step_s) + 1)
    if not bool(torch.isfinite(duration_s) & (duration_s >= 0)):
        raise ValueError("Pulse timing override creates negative/nonfinite evolution")
    # Subdivision topology is fixed at preparation; reject oversized fits rather
    # than silently changing the numerical accuracy of a requested gradient.
    if bool(duration_s > steps * max_step_s * (1 + 1e-6)):
        raise ValueError("Pulse duration exceeds prepared substep support; rebuild the protocol")
    dt = duration_s / steps
    for step in range(steps):
        source = bank.at(start_s + (step + 0.5) * dt)
        state = advance(
            state,
            source,
            duration_s=dt,
            gradient_t_m=gradient,
            carrier_moment_t_s_m=moment,
            boundary_state=reservoir,
            **geometry,
        )
        reservoir = _relax(
            reservoir, 1.0, source.t1_ms, source.t2_ms, dt * 1000, source.frequency_hz
        )
        moment = moment + dt * gradient
    return state, reservoir, moment


def execute_shot(
    state,
    reservoir,
    *,
    bank,
    program,
    variant,
    start_s,
    geometry,
    axes_world,
    global_excitation,
    controls=None,
    shot_index=0,
    checkpoint_history=True,
):
    """Execute one program shot without resetting previous magnetisation.

    Encoding gradients must be balanced at RF/ADC events. Nominal Cartesian
    spatial encoding is the existing echo-center Fourier operator, so only
    additional gradient history (e.g. velocity encoding) is represented here.
    """
    base = {**dict(program.parameters), **dict(variant.parameters)}
    overrides = {} if controls is None else controls
    if overrides.keys() - base.keys():
        raise ValueError("Unknown pulse parameter override")
    live = program.controls(device=state.device, dtype=state.dtype)
    live.update({k: state.new_tensor(v) for k, v in variant.parameters})
    for key, value in overrides.items():
        if (
            not isinstance(value, torch.Tensor)
            or value.device != state.device
            or value.ndim != 0
            or not value.is_floating_point()
            or not bool(torch.isfinite(value))
        ):
            raise ValueError("Pulse overrides must be finite floating scalars on the source device")
        live[key] = value
    phase = program.phase_increment_deg * shot_index * (shot_index + 1) / 2
    source_time = torch.as_tensor(start_s, device=state.device, dtype=torch.float64)

    def run(m, outside):
        moment = m.new_zeros(3)
        clock = source_time
        signal = None
        for event in program.events:
            values = dict(event.values)
            if event.kind == "evolve":
                duration = torch.as_tensor(
                    scalar(values["duration_s"], live, "duration_s"), device=m.device, dtype=m.dtype
                )
                gradient = (
                    torch.stack(
                        [
                            torch.as_tensor(
                                scalar(v, live, "gradient_t_m"), device=m.device, dtype=m.dtype
                            )
                            for v in values["gradient_t_m"]
                        ]
                    )
                    @ axes_world
                )
                m, outside, moment = evolve(
                    m,
                    outside,
                    bank=bank,
                    start_s=clock,
                    duration_s=duration,
                    nominal_duration_s=float(scalar(values["duration_s"], base, "duration_s")),
                    gradient=gradient,
                    moment=moment,
                    geometry=geometry,
                    max_step_s=program.max_step_s,
                )
                clock = clock + duration
            elif event.kind == "spoil":
                m, outside, moment = spoil(m), spoil(outside), moment * 0
            else:
                if not bool((moment.abs() < 1e-8).all()):
                    raise ValueError("RF/ADC requires balanced additional gradient moments")
                if event.kind == "rf":
                    flip = torch.as_tensor(
                        scalar(values["flip_deg"], live, "flip_deg"), device=m.device, dtype=m.dtype
                    )
                    if not bool((flip >= 0) & (flip <= 360)):
                        raise ValueError("RF flip override must be in [0,360]")
                    angle = scalar(values["phase_deg"], live, "phase_deg") + phase
                    excitation = (
                        bank.at(clock).excitation_scale
                        if values["selective"]
                        else global_excitation
                    )
                    m = rotate(m, flip, angle, excitation)
                    if not values["selective"]:
                        outside = rotate(outside, flip, angle, global_excitation)
                elif event.kind == "adc":
                    receiver_phase = torch.as_tensor(
                        scalar(values["phase_deg"], live, "phase_deg") + phase,
                        device=m.device,
                        dtype=m.dtype,
                    )
                    signal = torch.complex(-m[..., 1], m[..., 0]) * bank.at(clock).pd
                    signal = signal * torch.exp(-1j * torch.deg2rad(receiver_phase))
        return m, outside, signal

    if checkpoint_history and torch.is_grad_enabled():
        return checkpoint(run, state, reservoir, use_reentrant=False)
    return run(state, reservoir)
