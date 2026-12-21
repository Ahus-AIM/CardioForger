"""Eulerian moving-spin Bloch history on a fixed, fully covered scanner grid.

Magnetisation is per unit proton density. Semi-Lagrangian characteriztics carry
all three components, including transverse phase, between actual RF pulses.
Outside the prepared domain the explicit boundary condition is fresh equilibrium
(0,0,1); it is not an instantaneous velocity-dependent brightness correction.
This discretization is diffusive and is not a conservative two-compartment model.
The caller supplies periodic source interpolation when replaying one saved beat.
"""

from collections.abc import Callable
from dataclasses import dataclass, replace
from itertools import pairwise
from typing import Protocol

import torch
from torch.utils.checkpoint import checkpoint

from . import cine_transport_cuda
from .tensor_flow import _relax, sample_velocity


class TransportFields(Protocol):
    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    frequency_hz: torch.Tensor
    velocity_m_s: torch.Tensor


@dataclass(frozen=True)
class SpinSource:
    """Fields on (nx,ny,nz); velocity is world-component-first, in m/s."""

    pd: torch.Tensor
    t1_ms: torch.Tensor
    t2_ms: torch.Tensor
    frequency_hz: torch.Tensor
    velocity_m_s: torch.Tensor
    excitation_scale: torch.Tensor


def equilibrium(shape, *, device, dtype=torch.float32):
    """Fresh normalized magnetisation, with every cell populated."""
    state = torch.zeros((*shape, 3), device=device, dtype=dtype)
    state[..., 2] = 1
    return state


def grid_positions(shape, origin_m, spacing_m, rotation=None):
    """World cell centers; origin is the lower corner of cell zero."""
    index = torch.stack(
        torch.meshgrid(
            *(torch.arange(n, device=origin_m.device, dtype=origin_m.dtype) for n in shape),
            indexing="ij",
        ),
        -1,
    )
    local = (index + 0.5) * spacing_m
    return origin_m + (local if rotation is None else local @ rotation.T)


def rf_rotate(state, flip_deg, excitation_scale, *, pulse_index):
    """Instantaneous alternating +/-x RF pulse; no steady-state substitution."""
    fused = cine_transport_cuda.rotate(
        state, flip_deg, excitation_scale, 1 if pulse_index % 2 == 0 else -1
    )
    if fused is not None:
        return fused
    angle = torch.deg2rad(torch.as_tensor(flip_deg, device=state.device, dtype=state.dtype))
    angle = angle * excitation_scale * (1 if pulse_index % 2 == 0 else -1)
    c, s = angle.cos(), angle.sin()
    x, y, z = state.unbind(-1)
    return torch.stack((x, y * c - z * s, y * s + z * c), -1)


def advance(
    state,
    source: TransportFields,
    *,
    positions_m,
    origin_m,
    spacing_m,
    duration_s,
    rotation=None,
    gradient_t_m=None,
    carrier_moment_t_s_m=None,
    gamma_rad_s_t=267522187.44,
    boundary_state=None,
    _replayed_state=None,
    _taped_input=None,
    _stationary=None,
):
    """One RK2 characteriztic and Bloch relaxation/precession substep.

    Source fields represent the substep midpoint. Optional
    ``carrier_moment_t_s_m`` enables analytic spatial-carrier removal and
    transport of its smooth envelope; it is the integrated gradient at substep
    start. Without it, the explicit fully encoded reference is used.
    A rectangular gradient is
    integrated at the traced midpoint, hence uniform velocity gives exactly
    gamma*G*(x_end*dt-v*dt**2/2). Split events at RF/echo/gradient boundaries;
    subdivide to control interpolation and curved-trajectory error. Gradient
    phase remains in state after the echo and influences later RF pulses.
    ``boundary_state`` supplies the prepared global RF reservoir at substep
    start. Its material is extended by clamping, like the existing material
    boundary; it is not a claim of resolved whole-body spin recirculation.
    All continuous inputs retain first-order derivatives, including velocity,
    frequency, timing, material, position and gradient controls. Grid support
    and any source interpolation knot identities remain piecewise branches.
    """
    # Prepared sequences may carry inverted/saturated inflow from the global RF
    # history. The existing fused cine kernel retains its equilibrium boundary.
    fused = None
    if boundary_state is None:
        fused = cine_transport_cuda.advance(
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
            replayed_state=_replayed_state,
            taped_input=_taped_input,
            stationary=_stationary,
        )
    if fused is not None:
        return fused
    shape = state.shape[:-1]
    points = positions_m.reshape(-1, 3)

    def sample(field, world_points, *, clamp=False):
        local = world_points if rotation is None else (world_points - origin_m) @ rotation
        base = origin_m if rotation is None else torch.zeros_like(origin_m)
        if clamp:
            lower = base + 0.5 * spacing_m
            upper = base + (points.new_tensor(shape) - 0.5) * spacing_m
            local = torch.minimum(torch.maximum(local, lower), upper)
        return sample_velocity(
            field,
            local.to(field.dtype),
            base.to(field.dtype),
            torch.as_tensor(spacing_m, device=field.device, dtype=field.dtype),
        )

    velocity = source.velocity_m_s
    v_end = sample(velocity, points, clamp=True)
    midpoint = points - 0.5 * duration_s * v_end
    v_mid = sample(velocity, midpoint, clamp=True)
    departure = points - duration_s * v_mid
    # Interpolate deviation from fresh equilibrium: zero padding then means
    # fresh inflow, including fractional interpolation at the domain boundary.
    fresh = torch.zeros_like(state)
    fresh[..., 2] = 1
    if boundary_state is None:
        transported = sample((state - fresh).movedim(-1, 0), departure).reshape(*shape, 3) + fresh
    else:
        if boundary_state.shape != state.shape or boundary_state.device != state.device:
            raise ValueError("boundary magnetisation must match the state shape/device")
        transported = sample((state - boundary_state).movedim(-1, 0), departure).reshape(
            *shape, 3
        ) + sample(boundary_state.movedim(-1, 0), departure, clamp=True).reshape(*shape, 3)
    properties = torch.stack(
        torch.broadcast_tensors(source.t1_ms, source.t2_ms, source.frequency_hz)
    )
    # Boundary material extension is clamped; magnetisation uses fresh padding.
    local = midpoint if rotation is None else (midpoint - origin_m) @ rotation
    local_origin = origin_m if rotation is None else torch.zeros_like(origin_m)
    lower = local_origin + 0.5 * spacing_m
    upper = local_origin + (points.new_tensor(shape) - 0.5) * spacing_m
    material_points = torch.minimum(torch.maximum(local, lower), upper)
    sampled = sample_velocity(
        properties,
        material_points.to(properties.dtype),
        local_origin.to(properties.dtype),
        torch.as_tensor(spacing_m, device=properties.device, dtype=properties.dtype),
    )
    t1, t2, frequency = sampled.T.reshape(3, *shape)
    if gradient_t_m is not None:
        if carrier_moment_t_s_m is None:
            gradient_frequency = (midpoint @ gradient_t_m.to(midpoint.dtype)).reshape(shape)
        else:
            # Analytic carrier cancellation along the same RK2 characteriztic.
            # Envelope interpolation avoids aliasing of the nominal spatial
            # encoding carrier without removing moving-spin gradient history.
            effective_moment = carrier_moment_t_s_m + 0.5 * duration_s * gradient_t_m
            gradient_frequency = -(v_mid @ effective_moment.to(v_mid.dtype)).reshape(shape)
        frequency = frequency + gamma_rad_s_t / (2 * torch.pi) * gradient_frequency
    return _relax(transported, 1.0, t1, t2, duration_s * 1000, frequency)


def echo_signal(state, source: SpinSource, *, pulse_index):
    """RF-demodulated complex signal with current mixed proton density."""
    sign = 1 if pulse_index % 2 == 0 else -1
    return torch.complex(-sign * state[..., 1], sign * state[..., 0]) * source.pd


def checkpoint_block(function: Callable, state, *controls):
    """Recompute a pure pulse block during backward instead of retaining steps.

    The closure must recreate source tensors from the explicit controls and
    return state plus bounded readouts. It must not mutate caches or detach
    sources. CUDA grid_sample backward supports first-order gradients only.
    """
    if torch.is_grad_enabled():
        return checkpoint(function, state, *controls, use_reentrant=False)
    return function(state, *controls)


@dataclass(frozen=True)
class CineHistory:
    final_state: torch.Tensor
    readouts: tuple[torch.Tensor, ...]
    pulse_indices: tuple[int, ...]


def run_history(
    initial_state,
    *,
    rf_times_s,
    event_edges_s,
    gradient_t_m,
    te_s,
    source_at,
    geometry,
    flip_deg,
    acquired_pulses,
    readout,
    block_pulses=16,
    checkpoint_history=True,
    gradient_transport="envelope",
    source_schedule=None,
):
    """Run continuous RF/gradient history and stream only acquired echo data.

    ``event_edges_s`` is a Python tuple of offsets from RF, including zero,
    TE and TR. ``gradient_t_m`` is (pulses,events,3), rectangular world gradients.
    ``source_at(time_tensor)`` returns fresh differentiable ``SpinSource`` fields.
    It must interpolate/replay the source beat explicitly; this function does
    not infer periodic physiology. ``readout(signal,source,pulse,time)`` reduces
    the de-encoded echo grid to bounded data (e.g. one receive-weighted k-space
    row). RF is applied at every pulse, including unacquired dummy pulses.

    ``source_schedule``, when supplied, prepares discrete source brackets once
    for these RF/event/echo identities. Its weights and fields remain live device
    tensors; this removes per-query scalar transfers without changing clocks.

    Checkpoints retain only block boundary states and acquired reduced data;
    source/RF/transport/gradient operations are recomputed during backward.
    Callable sources/readouts must be pure, including during recomputation.
    All their differentiable controls may be captured tensors. Event identities,
    acquired pulse identities and block sizes are explicit discrete controls.
    Default envelope transport analytically removes the known spatial carrier
    while retaining its complete trajectory-dependent residual in the state.
    Balanced zeroth moment is required at every RF. ``encoded_reference`` instead
    transports the carrier explicitly and removes it only from returned echoes;
    this debug reference needs enough spatial resolution to resolve that carrier.
    """
    if gradient_transport not in ("envelope", "encoded_reference"):
        raise ValueError("unknown gradient transport")
    edges = tuple(float(v) for v in event_edges_s)
    if block_pulses < 1 or len(edges) < 2 or edges[0] != 0:
        raise ValueError("positive block size and event edges starting at zero required")
    if any(b <= a for a, b in pairwise(edges)):
        raise ValueError("event edges must be strictly increasing")
    if te_s not in edges[1:]:
        raise ValueError("TE must be an explicit event boundary")
    pulses = len(rf_times_s)
    if pulses > 1 and not bool(
        torch.isclose(
            rf_times_s[1:] - rf_times_s[:-1],
            rf_times_s.new_tensor(edges[-1]),
            atol=2e-6,
            rtol=1e-4,
        ).all()
    ):
        raise ValueError("RF time spacing must match the complete event TR")
    if gradient_t_m.shape != (pulses, len(edges) - 1, 3):
        raise ValueError("gradient_t_m must be (pulses,events,3)")
    durations = gradient_t_m.new_tensor(tuple(b - a for a, b in pairwise(edges)))
    total_moment = (gradient_t_m * durations[None, :, None]).sum(1)
    if gradient_transport == "envelope" and not bool((total_moment.abs() < 1e-10).all()):
        raise ValueError("envelope RF history requires balanced zeroth moment before every RF")
    acquired = tuple(int(p) for p in acquired_pulses)
    if len(set(acquired)) != len(acquired) or any(p < 0 or p >= pulses for p in acquired):
        raise ValueError("acquired pulse identities must be unique and inside RF history")
    acquired_set = set(acquired)
    from .cine_graph import run_if_supported

    graphed = run_if_supported(
        initial_state,
        source_schedule=source_schedule,
        gradient_t_m=gradient_t_m,
        edges=edges,
        te_s=te_s,
        geometry=geometry,
        flip_deg=flip_deg,
        acquired=acquired,
        readout=readout,
        gradient_transport=gradient_transport,
    )
    if graphed is not None:
        return graphed
    from . import cine_block_adjoint

    local_adjoint = checkpoint_history and cine_block_adjoint.eligible(
        initial_state, source_schedule, gradient_t_m, geometry, readout, flip_deg
    )
    from .cine_transport_cuda import capture_supported

    graph_pulses = False
    if local_adjoint and gradient_transport == "envelope" and hasattr(readout, "row_readout"):
        sample_source = SpinSource(
            *(value[0].detach() for value in vars(source_schedule.sources).values())
        )
        sample_flip = flip_deg.detach().float() if isinstance(flip_deg, torch.Tensor) else flip_deg
        graph_pulses = capture_supported(initial_state, sample_source, geometry, sample_flip)
    if graph_pulses and source_schedule.event_count != 6:
        graph_pulses = False
    if graph_pulses:
        from .cine_pulse_adjoint import pulse_workspaces
        from .cine_source_adjoint import stationary_positions, stationary_relaxation

        sources = source_schedule.sources
        source_workspace, tape_workspace = pulse_workspaces(
            initial_state, block_pulses, len(edges) - 1, sources
        )
        stationary = stationary_positions(sources.velocity_m_s, **geometry)
        relaxation = stationary_relaxation(
            sources.t1_ms, sources.t2_ms, stationary, edges, **geometry
        )
        maximum = max(
            len({i + offset for i in row for offset in (0, 1)})
            for row in source_schedule._host_indices
        )
        object.__setattr__(source_schedule, "_graph_knot_count", maximum)
        object.__setattr__(source_schedule, "_forward_gradient_scratch", {})
    pulse_graphs = {}
    state, outputs, identities = initial_state, [], []
    unit_pd = initial_state.new_ones(()) if getattr(readout, "requires_unit_pd", False) else None
    for first in range(0, pulses, block_pulses):
        last = min(first + block_pulses, pulses)
        block_ids = tuple(p for p in range(first, last) if p in acquired_set)

        def block(
            m,
            source_schedule=source_schedule,
            flip_deg=flip_deg,
            readout=readout,
            first=first,
            last=last,
            gradient_t_m=gradient_t_m,
            gradient_first=0,
        ):
            rows = []
            for pulse in range(first, last):
                time = rf_times_s[pulse]
                if graph_pulses:
                    from .cine_pulse_adjoint import pulse as graph_pulse

                    result = graph_pulse(
                        pulse_graphs,
                        m,
                        source_schedule,
                        flip_deg,
                        gradient_t_m[pulse - gradient_first],
                        geometry,
                        stationary,
                        relaxation,
                        source_workspace,
                        tape_workspace,
                        edges,
                        te_s,
                        readout,
                        pulse,
                        pulse in acquired_set,
                    )
                    m = result[0]
                    rows.extend(result[1:])
                    continue
                if source_schedule is None:
                    excitation = source_at(time).excitation_scale
                elif hasattr(source_schedule, "excitation_at_rf"):
                    excitation = source_schedule.excitation_at_rf(pulse)
                else:
                    excitation = source_schedule.at_rf(pulse).excitation_scale
                m = rf_rotate(m, flip_deg, excitation, pulse_index=pulse)
                moment = gradient_t_m.new_zeros(3)
                for event, (start, end) in enumerate(pairwise(edges)):
                    duration = end - start
                    gradient = gradient_t_m[pulse - gradient_first, event]
                    if source_schedule is None:
                        source = source_at(time + (start + end) * 0.5)
                    elif hasattr(source_schedule, "transport_at_event"):
                        source = source_schedule.transport_at_event(pulse, event)
                    else:
                        source = source_schedule.at_event(pulse, event)
                    m = advance(
                        m,
                        source,
                        duration_s=duration,
                        gradient_t_m=gradient,
                        carrier_moment_t_s_m=(moment if gradient_transport == "envelope" else None),
                        **geometry,
                    )
                    moment = moment + duration * gradient
                    if end == te_s and pulse in acquired_set:
                        source = (
                            source_at(time + te_s)
                            if source_schedule is None
                            else source_schedule.at_echo(pulse)
                        )
                        signal = echo_signal(m, source, pulse_index=pulse)
                        if gradient_transport == "encoded_reference":
                            phase = 267522187.44 * (
                                geometry["positions_m"] @ moment.to(geometry["positions_m"].dtype)
                            )
                            signal = signal * torch.complex(phase.cos(), -phase.sin())
                        if unit_pd is None:
                            rows.append(readout(signal, source, pulse, time + te_s))
                        else:
                            unit_signal = echo_signal(
                                m, replace(source, pd=unit_pd), pulse_index=pulse
                            )
                            if gradient_transport == "encoded_reference":
                                unit_signal = unit_signal * torch.complex(phase.cos(), -phase.sin())
                            rows.append(
                                readout(signal, source, pulse, time + te_s, unit_signal=unit_signal)
                            )
            return (m, *rows)

        if local_adjoint:
            result = cine_block_adjoint.checkpoint(
                block, state, source_schedule, flip_deg, readout, first, last, gradient_t_m
            )
        else:
            result = checkpoint_block(block, state) if checkpoint_history else block(state)
        state = result[0]
        outputs.extend(result[1:])
        identities.extend(block_ids)
    return CineHistory(state, tuple(outputs), tuple(identities))
