"""Explicit prescribed-support quadrature and endpoint geometry/work accounting."""

import math

import torch


def hermite_midpoint(position0, velocity0, position1, velocity1, dt_s):
    """Exact cubic-Hermite midpoint from accepted/trial CUDA support endpoints."""
    if not math.isfinite(dt_s) or not 0 < dt_s <= 0.001:
        raise ValueError("A finite support interval in(0,1ms] is required")
    values = (position0, velocity0, position1, velocity1)
    if (
        position0.ndim != 2
        or position0.shape[1] != 3
        or any(
            value.shape != position0.shape
            or value.device != position0.device
            or value.dtype != torch.float64
            for value in values
        )
    ):
        raise ValueError("Matching FP64 position/velocity support endpoints required")
    return 0.5 * (position0 + position1) + (dt_s / 8) * (velocity0 - velocity1)


def complete_prescribed_forcing_report(
    model, old, updated, old_source, force_source, endpoint_source, report
):
    """Recheck ACTUAL endpoint geometry and close the prescribed-support ledger.

    The original advance work identity is evaluated at the force-quadrature
    pose. Transport at fixed old/new reduced coordinates supplies explicit
    external support work. This bookkeeping does not return that work/reaction
    to the heart and is not full energy-conserving FSI.
    """
    model._validate_inputs(old, old_source)
    model._validate_inputs(updated, endpoint_source)
    old_context, end_context = model._context(old_source), model._context(endpoint_source)
    points = model._vertices(updated.q, end_context)
    domain, jacobian, intersections = model._domain(points, end_context)
    chord = model._chord_collision_diagnostics(points)
    chord_ok = chord["chord_crossing_count"] == 0
    gaps = model._coaptation_gaps(points, end_context)
    penetration = (-gaps).clamp_min(0)
    maximum = penetration.max() if len(gaps) else updated.q.new_zeros(())
    coaptation_ok = maximum <= model.options.maximum_contact_penetration_fraction * model.thickness
    domain = domain & model._opening_admissible(updated.q)
    initial = model._elastic(old.q, old_context) + model.kinetic_energy(old)
    final = model._elastic(updated.q, end_context) + model.kinetic_energy(updated)
    # Re-evaluate only two scalar energies at the quadrature pose; no additional
    # dynamics, Hessian, timestep or history mutation is introduced.
    force_context = model._context(force_source)
    initial_force = model._elastic(old.q, force_context) + model.kinetic_energy(old)
    final_force = model._elastic(updated.q, force_context) + model.kinetic_energy(updated)
    support_work = (initial_force - initial) + (final - final_force)
    error = (
        final
        - initial
        - support_work
        - report["pressure_work_j"]
        + report["damping_loss_j"]
        + report["kinetic_numerical_loss_j"]
        + report["closure_impact_loss_j"]
    )
    triangle = points[model.triangles]
    minimum_area = (
        torch.linalg.cross(triangle[:, 1] - triangle[:, 0], triangle[:, 2] - triangle[:, 0])
        .norm(dim=1)
        .min()
        / 2
    )
    output = {
        **report,
        **chord,
        "finite": report["finite"] & torch.isfinite(points).all() & torch.isfinite(final),
        "admissible": report["admissible"] & domain & chord_ok & coaptation_ok,
        "self_injective": domain,
        "chord_route_admissible": chord_ok,
        "coaptation_penetration_acceptable": coaptation_ok,
        "minimum_signed_projected_jacobian": jacobian,
        "projected_boundary_intersections": intersections,
        "minimum_triangle_area_m2": minimum_area,
        "initial_energy_j": initial,
        "final_energy_j": final,
        "initial_energy_at_force_pose_j": initial_force,
        "final_energy_at_force_pose_j": final_force,
        "prescribed_support_work_j": support_work,
        "energy_balance_error_j": error,
        "minimum_coaptation_gap_m": gaps.min() if len(gaps) else updated.q.new_full((), torch.inf),
        "maximum_coaptation_penetration_m": maximum,
        "maximum_coaptation_penetration_mm": 1000 * maximum,
        "maximum_coaptation_force_n": (model.contact_stiffness * penetration).max()
        if len(gaps)
        else updated.q.new_zeros(()),
        "actual_endpoint_checked": torch.ones((), dtype=torch.bool, device=model.device),
    }
    if len(model.chords):
        lengths = (points[model.chords[:, 1]] - points[model.chords[:, 0]]).norm(dim=1)
        stretch = (lengths - model.chord_rest).clamp_min(0)
        output["maximum_chord_extension_m"] = stretch.max()
        output["maximum_chord_tension_n"] = (model.chord_stiffness * stretch).max()
    if len(model.proximity_pairs):
        output["minimum_proximity_distance_m"] = (
            (points[model.proximity_pairs[:, 0]] - points[model.proximity_pairs[:, 1]])
            .norm(dim=1)
            .min()
        )
    if model.wall_contact is not None:
        wall = model.wall_contact
        wall_ok = (
            wall.barrier_domain(points, end_context[5])
            if wall.is_barrier
            else (wall.clearance(points, end_context[5]) >= 0).all()
        )
        output["wall_contact_admissible"] = wall_ok
        output["wall_contact_minimum_clearance_m"] = wall.clearance(points, end_context[5]).min()
        output["wall_contact_energy_j"] = wall.energy(points, end_context[5])
        output["admissible"] = output["admissible"] & wall_ok
    return {key: value.detach() for key, value in output.items()}
