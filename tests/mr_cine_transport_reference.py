"""Independent original Torch operators for checking the CUDA execution."""

import torch

from cardioforger.imaging.mr.cine_spin_history import SpinSource
from cardioforger.imaging.mr.tensor_flow import _relax, sample_velocity


def reference_rf_rotate(state, flip_deg, excitation_scale, *, pulse_index):
    """Instantaneous alternating +/-x RF pulse; no steady-state substitution."""
    angle = torch.deg2rad(torch.as_tensor(flip_deg, device=state.device, dtype=state.dtype))
    angle = angle * excitation_scale * (1 if pulse_index % 2 == 0 else -1)
    c, s = angle.cos(), angle.sin()
    x, y, z = state.unbind(-1)
    return torch.stack((x, y * c - z * s, y * s + z * c), -1)


def reference_advance(
    state,
    source: SpinSource,
    *,
    positions_m,
    origin_m,
    spacing_m,
    duration_s,
    rotation=None,
    gradient_t_m=None,
    carrier_moment_t_s_m=None,
    gamma_rad_s_t=267522187.44,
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
    All continuous inputs retain first-order derivatives, including velocity,
    frequency, timing, material, position and gradient controls. Grid support
    and any source interpolation knot identities remain piecewise branches.
    """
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
    transported = sample((state - fresh).movedim(-1, 0), departure).reshape(*shape, 3) + fresh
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
