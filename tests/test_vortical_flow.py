"""Independent projection, viscous vortex, transport and moving-port controls."""

import math

import pytest
import torch

from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow, _MarkerTransfer
from cardioforger.flow.vortical_transfer import CompositeBSplineTransfer, TraceTransfer


@pytest.fixture(params=["cpu", "cuda"])
def device(request):
    if request.param == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable for the optional device-resident fluid control")
    return request.param


def test_discrete_projection_is_divergence_free_orthogonal_and_idempotent(device):
    solver = VorticalFlow(
        (10, 12, 8), [-0.01] * 3, [0.002, 0.003, 0.004], device=device, dtype=torch.float64
    )
    generator = torch.Generator(device=device).manual_seed(1851)
    original = torch.randn(
        solver.velocity.shape, generator=generator, device=device, dtype=torch.float64
    )
    other = torch.randn(original.shape, generator=generator, device=device, dtype=torch.float64)
    projected, impulse = solver.project_velocity(original)
    # Random O(1 m/s) samples differentiated on millimeter cells amplify FFT
    # roundoff by 1/h; CUDA and CPU FFTs need not round in the same direction.
    assert float(solver.divergence(projected).abs().max()) < 3e-12
    torch.testing.assert_close(
        solver.project_velocity(projected)[0], projected, atol=2e-15, rtol=1e-14
    )
    gradient = torch.stack(
        [(impulse - torch.roll(impulse, 1, c)) / solver.spacing_m[c] for c in range(3)]
    )
    torch.testing.assert_close(original - projected, gradient, atol=2e-15, rtol=1e-14)
    assert abs(float((projected * gradient).sum())) < 1e-12
    torch.testing.assert_close(
        (projected * other).sum(),
        (original * solver.project_velocity(other)[0]).sum(),
        atol=2e-13,
        rtol=1e-13,
    )
    assert float(projected.square().sum()) < float(original.square().sum())


def test_marker_transfer_is_adjoint_and_complete_projected_operator_is_spd(device):
    solver = VorticalFlow((12,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64)
    generator = torch.Generator(device=device).manual_seed(42)
    position = 0.004 + 0.014 * torch.rand(
        (35, 3), generator=generator, device=device, dtype=torch.float64
    )
    transfer = _MarkerTransfer(solver, position)
    grid = torch.randn(
        solver.velocity.shape, generator=generator, device=device, dtype=torch.float64
    )
    first = torch.randn(position.shape, generator=generator, device=device, dtype=torch.float64)
    second = torch.randn(position.shape, generator=generator, device=device, dtype=torch.float64)
    torch.testing.assert_close(
        (transfer.interpolate(grid) * first).sum(),
        (grid * transfer.spread(first)).sum(),
        atol=1e-13,
        rtol=1e-13,
    )

    def operator(value):
        return (
            transfer.interpolate(solver.project_velocity(transfer.spread(value))[0]) + 1e-5 * value
        )

    torch.testing.assert_close(
        (first * operator(second)).sum(), (operator(first) * second).sum(), atol=1e-13, rtol=1e-13
    )
    assert float((first * operator(first)).sum()) > 0


def test_native_blood_viscosity_decays_an_independent_vorticity_mode(device):
    size, length, duration = 16, 0.016, 0.02
    solver = VorticalFlow(
        (size,) * 3,
        [0] * 3,
        length / size,
        device=device,
        dtype=torch.float64,
        max_timestep_s=0.002,
    )
    position = solver.face_positions_m(0)
    initial = torch.zeros_like(solver.velocity)
    initial[0] = 0.025 * torch.sin(2 * math.pi * position[..., 1] / length)
    solver.set_velocity(initial)
    before = solver.diagnostics()
    report = solver.advance(duration)
    discrete_wavenumber_squared = (2 * math.sin(math.pi / size) / (length / size)) ** 2
    decay = math.exp(-3.5e-6 * discrete_wavenumber_squared * duration)
    torch.testing.assert_close(solver.velocity, initial * decay, atol=5e-16, rtol=2e-13)
    assert report["kinematic_viscosity_m2_s"] == 3.5e-6
    assert report["enstrophy_box_m3_s2"] > 0
    assert report["enstrophy_box_m3_s2"] / before["enstrophy_box_m3_s2"] == pytest.approx(
        decay**2, rel=1e-12
    )
    assert report["kinetic_energy_box_j"] < before["kinetic_energy_box_j"]
    assert report["divergence_max_s_inv"] < 1e-12


def _advected_shear_error(size, device):
    solver = VorticalFlow(
        (size,) * 3, [0] * 3, 1 / size, device=device, dtype=torch.float64, max_timestep_s=0.005
    )
    y = solver.face_positions_m(0)[..., 1]
    initial = torch.zeros_like(solver.velocity)
    initial[0] = 0.2 * torch.sin(2 * math.pi * y)
    initial[1] = 0.5
    solver.set_velocity(initial)
    duration = 0.1
    solver.advance(duration)
    exact = (
        0.2
        * torch.sin(2 * math.pi * (y - 0.5 * duration))
        * math.exp(-3.5e-6 * (2 * math.pi) ** 2 * duration)
    )
    return float((solver.velocity[0] - exact).square().mean().sqrt() / exact.square().mean().sqrt())


def test_conservative_momentum_really_advects_vorticity_and_converges_in_space(device):
    coarse = _advected_shear_error(12, device)
    fine = _advected_shear_error(24, device)
    assert fine < 0.02
    assert fine < 0.6 * coarse


def test_three_dimensional_taylor_green_generates_cross_plane_velocity(device):
    solver = VorticalFlow(
        (12,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64, max_timestep_s=0.001
    )
    initial = torch.zeros_like(solver.velocity)
    for component, sign in ((0, 1), (1, -1)):
        point = solver.face_positions_m(component) * (2 * math.pi / 0.024)
        initial[component] = (
            sign
            * 0.05
            * torch.sin(point[..., component])
            * torch.cos(point[..., 1 - component])
            * torch.cos(point[..., 2])
        )
    solver.set_velocity(initial)
    before = solver.diagnostics()
    report = solver.advance(0.005)
    assert float(solver.velocity[2].abs().max()) > 1e-4
    assert report["divergence_max_s_inv"] < 1e-12
    assert 0 < report["kinetic_energy_box_j"] < before["kinetic_energy_box_j"]
    assert float(solver.pressure_pa.std()) > 0


def test_momentum_flux_preserves_constant_flow_and_conserves_periodic_momentum(device):
    solver = VorticalFlow((8,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64)
    constant = solver.velocity + solver.velocity.new_tensor([0.12, -0.1, 0.03])[:, None, None, None]
    assert float(solver.momentum_rhs(constant).abs().max()) == 0
    generator = torch.Generator(device=device).manual_seed(38)
    random = (
        torch.randn(solver.velocity.shape, generator=generator, device=device, dtype=solver.dtype)
        * 0.03
    )
    derivative = solver.momentum_rhs(solver.project_velocity(random)[0])
    torch.testing.assert_close(
        derivative.sum((1, 2, 3)),
        torch.zeros(3, device=device, dtype=solver.dtype),
        atol=2e-14,
        rtol=0,
    )


def test_velocity_transport_changes_converge_with_timestep_refinement(device):
    states = []
    for timestep in (0.002, 0.001, 0.0005):
        solver = VorticalFlow(
            (10,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64, max_timestep_s=timestep
        )
        initial = torch.zeros_like(solver.velocity)
        for component, sign in ((0, 1), (1, -1)):
            point = solver.face_positions_m(component) * (2 * math.pi / 0.02)
            initial[component] = (
                sign
                * 0.05
                * torch.sin(point[..., component])
                * torch.cos(point[..., 1 - component])
                * torch.cos(point[..., 2])
            )
        solver.set_velocity(initial)
        solver.advance(0.01)
        states.append(solver.velocity)
    coarse_change = float((states[0] - states[1]).norm())
    fine_change = float((states[1] - states[2]).norm())
    assert 0 < fine_change < 0.4 * coarse_change


def _moving_pipe_boundary(solver):
    # Six independent square surface patches: two relative-flow ports and four
    # translating walls. Uniform target velocity is compatible with the closed
    # net flux, while relative port flow is nonzero and signed independently.
    coordinate = torch.linspace(0.008, 0.024, 4, dtype=solver.dtype, device=solver.device)
    first, second = torch.meshgrid(coordinate, coordinate, indexing="ij")
    positions, normals, groups = [], [], []
    for axis in range(3):
        for sign in (-1, 1):
            points = torch.zeros((16, 3), dtype=solver.dtype, device=solver.device)
            points[:, axis] = 0.006 if sign < 0 else 0.026
            other = [c for c in range(3) if c != axis]
            points[:, other[0]], points[:, other[1]] = first.flatten(), second.flatten()
            normal = torch.zeros_like(points)
            normal[:, axis] = sign
            positions.append(points)
            normals.append(normal)
            groups.extend([sign if axis == 2 else 0] * len(points))
    position, normal = torch.cat(positions), torch.cat(normals)
    group = torch.tensor(groups, device=solver.device)
    target = position.new_tensor([0.015, 0, 0.02]).expand_as(position).clone()
    wall = target.clone()
    wall[group != 0, 2] = 0
    return MarkerBoundary(
        position,
        target,
        normal=normal,
        area_m2=position.new_full((len(position),), 0.02**2 / 16),
        wall_velocity_m_s=wall,
        port_id=group,
    )


def test_moving_wall_and_independent_port_flux_errors_are_actually_measured(device):
    solver = VorticalFlow(
        (16,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        boundary_regularization=1e-8,
        boundary_max_iterations=160,
        boundary_rtol=1e-8,
        boundary_atol_m_s=1e-10,
    )
    boundary = _moving_pipe_boundary(solver)
    report = solver.advance(0.001, boundary)
    assert report["divergence_max_s_inv"] < 1e-12
    assert report["boundary_solve"]["converged_regularized_system"]
    actual = solver.boundary_diagnostics(boundary)
    assert actual["velocity_error_rms_m_s"] < 1e-7
    assert abs(actual["target_absolute_flux_m3_s"]) < 1e-19
    assert actual["normal_error_rms_m_s"] < 1e-7
    by_group = {entry["group_id"]: entry for entry in actual["groups"]}
    assert by_group[-1]["target_relative_flux_m3_s"] == pytest.approx(-8e-6)
    assert by_group[1]["target_relative_flux_m3_s"] == pytest.approx(8e-6)
    assert abs(by_group[-1]["flux_error_m3_s"]) < 1e-10
    assert abs(by_group[1]["flux_error_m3_s"]) < 1e-10
    # A fresh independent measurement must expose a deliberately perturbed
    # target; diagnostics cannot merely return the requested port flux.
    boundary.target_velocity_m_s = boundary.target_velocity_m_s + 0.01 * boundary.normal
    perturbed = solver.boundary_diagnostics(boundary)
    assert perturbed["normal_error_rms_m_s"] > 0.009
    assert abs(perturbed["absolute_flux_error_m3_s"]) > 1e-5


def test_boundary_initialization_is_explicit_and_does_not_advance_time(device):
    solver = VorticalFlow((16,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64)
    report = solver.initialize_boundary(_moving_pipe_boundary(solver))
    assert solver.time_s == 0
    assert solver.step_count == 0
    assert report["boundary"]["velocity_error_rms_m_s"] < 1e-5
    assert float(solver.velocity.square().sum()) > 0
    assert float(solver.pressure_pa.abs().max()) == 0


def test_exported_pressure_accounts_for_the_complete_split_momentum_update(device):
    spacing, timestep, viscosity = 0.002, 0.0003, 5e-4
    solver = VorticalFlow(
        (8,) * 3,
        [0] * 3,
        spacing,
        device=device,
        dtype=torch.float64,
        kinematic_viscosity_m2_s=viscosity,
        max_timestep_s=timestep,
    )
    initial = torch.zeros_like(solver.velocity)
    for component, sign in ((0, 1), (1, -1)):
        point = solver.face_positions_m(component) * (2 * math.pi / (8 * spacing))
        initial[component] = (
            sign
            * 0.05
            * torch.sin(point[..., component])
            * torch.cos(point[..., 1 - component])
            * torch.cos(point[..., 2])
        )
    solver.set_velocity(initial)
    initial = solver.velocity.clone()

    # Independent small dense matrix exponential of the 1D finite-volume heat
    # operator, applied by tensor products; no production FFT heat multiplier.
    identity = torch.eye(8, dtype=solver.dtype, device=device)
    laplacian = (
        torch.roll(identity, 1, 0) + torch.roll(identity, -1, 0) - 2 * identity
    ) / spacing**2

    def heat(value, duration):
        matrix = torch.matrix_exp(viscosity * duration * laplacian)
        for axis in range(3):
            shifted = value.movedim(axis + 1, -1)
            value = (shifted @ matrix.T).movedim(-1, axis + 1)
        return value

    start = heat(initial, timestep / 2)
    advection_first = solver.momentum_rhs(start)
    first = solver.project_velocity(start + timestep * advection_first)[0]
    advection_second = solver.momentum_rhs(first)
    second = solver.project_velocity(0.75 * start + 0.25 * (first + timestep * advection_second))[0]
    advection_third = solver.momentum_rhs(second)
    unprojected_momentum = heat(initial, timestep) + timestep * heat(
        (advection_first + advection_second) / 6 + 2 * advection_third / 3, timestep / 2
    )
    solver.advance(timestep)
    gradient_impulse = torch.stack(
        [(solver.pressure_pa - torch.roll(solver.pressure_pa, 1, c)) / spacing for c in range(3)]
    ) * (timestep / solver.density_kg_m3)
    torch.testing.assert_close(
        unprojected_momentum - solver.velocity, gradient_impulse, atol=3e-16, rtol=1e-11
    )
    assert float(gradient_impulse.norm()) > 1e-4


def test_interval_diagnostics_preserve_all_substep_boundary_errors(device, monkeypatch):
    solver = VorticalFlow(
        (16,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        boundary_max_iterations=1,
        max_timestep_s=0.00025,
    )
    records = []
    original = solver._boundary_correction

    def record(boundary, **kwargs):
        impulse = original(boundary, **kwargs)
        records.append(solver.last_boundary_solve.copy())
        return impulse

    monkeypatch.setattr(solver, "_boundary_correction", record)
    report = solver.advance(0.001, _moving_pipe_boundary(solver))
    summary = report["substep_boundary_summary"]
    assert len(records) == report["substeps"] == summary["boundary_substeps"] == 4
    assert summary["regularized_nonconverged_substeps"] == sum(
        not r["converged_regularized_system"] for r in records
    )
    assert summary["iterations_max"] == 1
    assert summary["iterations_total"] == 4
    assert summary["velocity_residual_rms_min_m_s"] == min(
        r["velocity_residual_rms_m_s"] for r in records
    )
    assert summary["velocity_residual_rms_max_m_s"] == max(
        r["velocity_residual_rms_m_s"] for r in records
    )
    assert summary["velocity_residual_max_max_m_s"] == max(
        r["velocity_residual_max_m_s"] for r in records
    )
    assert summary["max_speed_m_s"] >= report["max_speed_m_s"]
    assert summary["maximum_advective_courant"] >= summary["maximum_transport_stage_courant"]
    assert summary["maximum_advective_courant"] >= summary["maximum_post_boundary_courant"]
    assert summary["timestep_min_s"] == pytest.approx(0.00025)
    assert summary["timestep_mean_s"] == pytest.approx(0.00025)
    assert summary["timestep_max_s"] == pytest.approx(0.00025)


def test_cfl_subdivision_and_moving_boundary_callback_use_real_endpoint_times(device):
    solver = VorticalFlow(
        (8,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64, max_timestep_s=1
    )
    initial = torch.zeros_like(solver.velocity)
    initial[0] = 0.2
    solver.set_velocity(initial)
    callbacks = []

    def moving(time):
        callbacks.append(time)
        point = initial.new_tensor([[0.008 + 0.001 * time, 0.008, 0.008]])
        return MarkerBoundary(point, initial.new_tensor([[0.2, 0, 0]]))

    report = solver.advance(0.01, moving)
    assert report["substeps"] >= 3
    assert report["maximum_advective_courant"] <= 0.35 + 1e-14
    assert solver.time_s == pytest.approx(0.01)
    assert any(0 < time < 0.01 for time in callbacks)
    assert callbacks[-1] == pytest.approx(0.01)


def test_marker_wrap_and_nonpositive_boundary_regularization_are_rejected():
    solver = VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu")
    with pytest.raises(ValueError, match="margin"):
        solver.sample_velocity(torch.tensor([[0.0001, 0.008, 0.008]]))
    with pytest.raises(ValueError, match="regularization"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_regularization=0)


def test_cbs_partition_affine_and_continuous_divergence_identity(device):
    solver = VorticalFlow(
        (8,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64, interpolation_kernel="cbs4-3"
    )
    generator = torch.Generator(device=device).manual_seed(111)
    position = (
        0.005 + 0.004 * torch.rand((17, 3), device=device, dtype=solver.dtype, generator=generator)
    ).requires_grad_()
    transfer = CompositeBSplineTransfer(solver, position)
    torch.testing.assert_close(
        transfer.weight.sum(-1), torch.ones_like(transfer.weight[..., 0]), atol=5e-16, rtol=0
    )
    affine = torch.stack(
        [
            1
            + 2 * solver.face_positions_m(c)[..., 0]
            - 3 * solver.face_positions_m(c)[..., 1]
            + 4 * solver.face_positions_m(c)[..., 2]
            for c in range(3)
        ]
    )
    expected = (1 + 2 * position[:, 0] - 3 * position[:, 1] + 4 * position[:, 2])[:, None].expand(
        -1, 3
    )
    torch.testing.assert_close(transfer.interpolate(affine), expected, atol=8e-16, rtol=0)
    random = torch.randn(
        solver.velocity.shape, device=device, dtype=solver.dtype, generator=generator
    )
    projected = solver.project_velocity(random)[0]
    sampled = transfer.interpolate(projected)
    continuous_divergence = sum(
        torch.autograd.grad(sampled[:, c].sum(), position, retain_graph=True)[0][:, c]
        for c in range(3)
    )
    assert float(continuous_divergence.detach().abs().max()) < 1e-12
    # Public physical sampling must use the same interpolant as constraints.
    solver.set_velocity(projected, project=False)
    torch.testing.assert_close(solver.sample_velocity(position), sampled)


def test_mixed_weighted_trace_is_adjoint_and_projected_complete_operator_is_spd(device):
    solver = VorticalFlow(
        (8,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64, interpolation_kernel="cbs4-3"
    )
    generator = torch.Generator(device=device).manual_seed(29)
    position = 0.005 + 0.004 * torch.rand(
        (19, 3), device=device, dtype=solver.dtype, generator=generator
    )
    normal = torch.randn(position.shape, device=device, dtype=solver.dtype, generator=generator)
    normal /= normal.norm(dim=1)[:, None]
    only = torch.arange(len(position), device=device) % 2 == 0
    weights = torch.linspace(0.3, 1.7, len(position), device=device, dtype=solver.dtype)
    transfer = TraceTransfer(
        CompositeBSplineTransfer(solver, position), normal=normal, normal_only=only, weights=weights
    )
    grid = torch.randn(
        solver.velocity.shape, device=device, dtype=solver.dtype, generator=generator
    )
    first = torch.randn(position.shape, device=device, dtype=solver.dtype, generator=generator)
    second = torch.randn(position.shape, device=device, dtype=solver.dtype, generator=generator)
    torch.testing.assert_close(
        (transfer.interpolate(grid) * first).sum(),
        (grid * transfer.spread(first)).sum(),
        atol=2e-14,
        rtol=2e-14,
    )

    def operator(value):
        return (
            transfer.interpolate(solver.project_velocity(transfer.spread(value))[0]) + 1e-4 * value
        )

    torch.testing.assert_close(
        (first * operator(second)).sum(), (operator(first) * second).sum(), atol=2e-14, rtol=2e-14
    )
    assert float((first * operator(first)).sum()) > 0
    tangent = first - normal * (first * normal).sum(-1)[:, None]
    tangent[~only] = 0
    torch.testing.assert_close(transfer.spread(tangent), torch.zeros_like(grid), atol=3e-16, rtol=0)


def test_normal_only_boundary_keeps_raw_targets_and_reports_physical_error_separately(device):
    solver = VorticalFlow(
        (8,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        interpolation_kernel="cbs4-3",
        boundary_regularization=1e-8,
        boundary_max_iterations=120,
    )
    position = solver.velocity.new_tensor([[0.006, 0.006, 0.006], [0.010, 0.010, 0.010]])
    target = solver.velocity.new_tensor([[0.01, 0, 0], [0.02, 100, -100]])
    saved = target.clone()
    boundary = MarkerBoundary(
        position,
        target,
        normal=solver.velocity.new_tensor([[1, 0, 0], [1, 0, 0]]),
        normal_only=torch.tensor([False, True], device=device),
        constraint_weights=solver.velocity.new_tensor([1, 0.4]),
        area_m2=solver.velocity.new_tensor([10, 0.001]),
        wall_velocity_m_s=torch.zeros_like(target),
        port_id=torch.tensor([0, 1], device=device),
    )
    report = solver.initialize_boundary(boundary)
    torch.testing.assert_close(boundary.target_velocity_m_s, saved, rtol=0, atol=0)
    assert report["boundary_solve"]["normal_only_error_rms_m_s"] < 1e-6
    assert report["boundary_solve"]["full_velocity_error_rms_m_s"] < 1e-6
    assert report["max_speed_m_s"] < 0.2
    # Flux integrates distributed rows alone rather than duplicating centroid
    # and quadrature surfaces. The huge centroid area must not enter this sum.
    assert [entry["group_id"] for entry in report["boundary"]["groups"]] == [1]
    assert report["boundary"]["groups"][0]["target_relative_flux_m3_s"] == pytest.approx(0.00002)


def test_cfl_rejected_moving_step_matches_explicitly_replayed_accepted_steps(device, monkeypatch):
    arguments = dict(
        grid_shape=(8,) * 3,
        origin_m=[0] * 3,
        spacing_m=0.002,
        device=device,
        dtype=torch.float64,
        max_timestep_s=0.001,
        boundary_regularization=1e-8,
    )
    guarded = VorticalFlow(**arguments, max_actual_cfl=0.09)
    reference = VorticalFlow(**arguments)
    accepted = []
    original = guarded._candidate_step

    def record(timestep, boundary, speed):
        result = original(timestep, boundary, speed)
        if max(result) <= guarded.max_actual_cfl:
            accepted.append(timestep)
        return result

    monkeypatch.setattr(guarded, "_candidate_step", record)

    def moving(time):
        return MarkerBoundary(
            guarded.velocity.new_tensor([[0.008 + 0.01 * time, 0.008, 0.008]]),
            guarded.velocity.new_tensor([[0.2 + 0.01 * time, 0, 0]]),
        )

    result = guarded.advance(0.001, moving)
    assert result["substep_boundary_summary"]["cfl_rejected_substeps"] > 0
    assert result["maximum_advective_courant"] <= 0.09
    assert sum(accepted) == pytest.approx(0.001)
    for timestep in accepted:
        reference.max_timestep_s = timestep
        reference.advance(timestep, moving)
    torch.testing.assert_close(guarded.velocity, reference.velocity, atol=2e-14, rtol=2e-13)
    torch.testing.assert_close(guarded.pressure_pa, reference.pressure_pa, atol=1e-10, rtol=2e-12)
    assert guarded.time_s == pytest.approx(reference.time_s)
    assert guarded.step_count == reference.step_count == len(accepted)


def test_exhausted_cfl_retries_roll_back_entire_interval_including_accepted_steps(device):
    solver = VorticalFlow(
        (8,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        max_timestep_s=0.001,
        max_actual_cfl=0.001,
        max_cfl_retries=0,
    )
    solver.pressure_pa.fill_(23)
    solver.last_boundary_solve = {"sentinel": 17}
    velocity, pressure = solver.velocity.clone(), solver.pressure_pa.clone()

    def delayed(time):
        speed = 0.0 if time <= 0.001 + 1e-14 else 0.2
        return MarkerBoundary(
            solver.velocity.new_tensor([[0.008] * 3]), solver.velocity.new_tensor([[speed, 0, 0]])
        )

    with pytest.raises(RuntimeError, match="rolled back"):
        solver.advance(0.002, delayed)
    torch.testing.assert_close(solver.velocity, velocity, rtol=0, atol=0)
    torch.testing.assert_close(solver.pressure_pa, pressure, rtol=0, atol=0)
    assert solver.time_s == 0
    assert solver.step_count == 0
    assert solver.last_boundary_solve == {"sentinel": 17}


def test_manual_interrupt_rolls_back_an_interval_after_an_accepted_substep(device, monkeypatch):
    solver = VorticalFlow(
        (8,) * 3,
        [0] * 3,
        0.002,
        device=device,
        dtype=torch.float64,
        max_timestep_s=0.001,
        max_actual_cfl=0.45,
    )
    solver.velocity[0].fill_(0.02)
    solver.pressure_pa.fill_(23)
    solver.last_boundary_solve = {"sentinel": 17}
    velocity, pressure = solver.velocity.clone(), solver.pressure_pa.clone()
    original = solver._candidate_step
    calls = []

    def interrupt_second(timestep, boundary, speed):
        calls.append(solver.time_s)
        result = original(timestep, boundary, speed)
        if len(calls) == 2:
            raise KeyboardInterrupt
        return result

    monkeypatch.setattr(solver, "_candidate_step", interrupt_second)
    with pytest.raises(KeyboardInterrupt):
        solver.advance(0.002)
    assert calls == [0, 0.001]
    torch.testing.assert_close(solver.velocity, velocity, rtol=0, atol=0)
    torch.testing.assert_close(solver.pressure_pa, pressure, rtol=0, atol=0)
    assert solver.time_s == 0 and solver.step_count == 0
    assert solver.last_boundary_solve == {"sentinel": 17}


def test_normal_block_inverse_matches_independent_dense_spd_blocks_and_subspaces(device):
    solver = VorticalFlow((8,) * 3, [0] * 3, 0.002, device=device, dtype=torch.float64)
    generator = torch.Generator(device=device).manual_seed(87)
    position = 0.005 + 0.004 * torch.rand(
        (20, 3), device=device, dtype=solver.dtype, generator=generator
    )
    normal = torch.randn(position.shape, device=device, dtype=solver.dtype, generator=generator)
    normal /= normal.norm(dim=1)[:, None]
    only = torch.arange(len(position), device=device) % 2 == 0
    trace = TraceTransfer(
        CompositeBSplineTransfer(solver, position),
        normal=normal,
        normal_only=only,
        weights=torch.linspace(0.5, 1.5, len(position), device=device, dtype=solver.dtype),
    )
    epsilon = 1e-4
    diagonal = trace.diagonal_proxy * (2 / 3) + epsilon
    identity = torch.eye(3, device=device, dtype=solver.dtype)
    projector = normal[:, :, None] * normal[:, None, :]
    eigenvalue = trace.diagonal_proxy.sum(-1) * (2 / 3)
    matrix = torch.where(
        only[:, None, None],
        epsilon * identity + eigenvalue[:, None, None] * projector,
        torch.diag_embed(diagonal),
    )
    residual = torch.randn(position.shape, device=device, dtype=solver.dtype, generator=generator)
    expected = torch.linalg.solve(matrix, residual[..., None])[..., 0]
    actual = trace.precondition_normal_block(residual, diagonal, epsilon)
    torch.testing.assert_close(actual, expected, atol=3e-9, rtol=3e-12)
    assert float(torch.linalg.eigvalsh(matrix).min()) > 0
    assert float((residual * actual).sum()) > 0
    normal_result = trace.precondition_normal_block(normal, diagonal, epsilon)
    normal_tangent = normal_result - normal * (normal_result * normal).sum(-1)[:, None]
    assert float(normal_tangent[only].abs().max()) < 2e-12
    tangent = residual - normal * (residual * normal).sum(-1)[:, None]
    tangent_result = trace.precondition_normal_block(tangent, diagonal, epsilon)
    torch.testing.assert_close(
        tangent_result[only], tangent[only] / epsilon, atol=3e-11, rtol=3e-12
    )


def test_normal_block_and_diagonal_solve_same_regularized_mixed_equations(device):
    generator = torch.Generator(device=device).manual_seed(99)
    position = 0.005 + 0.004 * torch.rand(
        (24, 3), device=device, dtype=torch.float64, generator=generator
    )
    normal = torch.randn(position.shape, device=device, dtype=torch.float64, generator=generator)
    normal /= normal.norm(dim=1)[:, None]
    only = torch.arange(len(position), device=device) % 2 == 0
    target = position.new_tensor([0.03, -0.01, 0.02]).expand_as(position).clone()
    boundary = MarkerBoundary(
        position,
        target,
        normal=normal,
        normal_only=only,
        constraint_weights=torch.linspace(
            0.6, 1.3, len(position), device=device, dtype=torch.float64
        ),
    )
    states = []
    for mode in ("diagonal", "normal-block"):
        solver = VorticalFlow(
            (8,) * 3,
            [0] * 3,
            0.002,
            device=device,
            dtype=torch.float64,
            interpolation_kernel="cbs4-3",
            boundary_preconditioner=mode,
            boundary_regularization=1e-4,
            boundary_max_iterations=512,
            boundary_rtol=1e-10,
            boundary_atol_m_s=1e-11,
        )
        report = solver.initialize_boundary(boundary)
        assert report["boundary_solve"]["boundary_preconditioner"] == mode
        assert report["boundary_solve"]["converged_regularized_system"]
        assert report["boundary_solve"]["regularized_residual_rms_m_s"] < 2e-11
        states.append(solver.velocity)
    torch.testing.assert_close(states[0], states[1], atol=3e-9, rtol=3e-8)


def test_normal_block_option_preserves_legacy_full_velocity_control(device):
    states = []
    for mode in ("diagonal", "normal-block"):
        solver = VorticalFlow(
            (16,) * 3,
            [0] * 3,
            0.002,
            device=device,
            dtype=torch.float64,
            boundary_preconditioner=mode,
        )
        solver.advance(0.001, _moving_pipe_boundary(solver))
        states.append(solver.velocity)
    torch.testing.assert_close(states[0], states[1], atol=2e-14, rtol=2e-13)


def test_invalid_boundary_preconditioner_is_rejected():
    with pytest.raises(ValueError, match="preconditioner"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_preconditioner="unknown")


def test_numerical_policy_controls_actual_boundary_stopping_and_diagnostics():
    import json

    solver = VorticalFlow(
        (4,) * 3,
        [0] * 3,
        0.002,
        device="cpu",
        dtype=torch.float64,
        numerical_policy={
            "groups": {
                "flow": {
                    "iterations": 3,
                    "absolute_m_s": 0.2,
                    "cfl": 0.2,
                    "max_cfl_retries": 2,
                    "max_timestep_ms": 0.1,
                }
            }
        },
    )
    boundary = MarkerBoundary(
        position_m=torch.tensor([[0.003, 0.003, 0.003]], dtype=torch.float64),
        target_velocity_m_s=torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float64),
    )
    result = solver.initialize_boundary(boundary)
    assert result["boundary_solve"]["iterations"] == 0
    assert solver.boundary_max_iterations == 3
    assert solver.cfl == 0.2
    assert solver.max_cfl_retries == 2
    diagnostics = solver.diagnostics()
    assert diagnostics["numerical_policy"]["groups"]["flow"]["absolute_m_s"] == 0.2
    json.dumps(diagnostics)


def test_boundary_graph_rebuilds_when_numerical_controls_change(monkeypatch):
    import cardioforger.flow.vortical_flow as module

    class FakePcg:
        @staticmethod
        def signature_of(rhs, bindings, iterations, graph, block, key):
            return iterations, graph, block, key

        def __init__(
            self,
            operator,
            precondition,
            rhs,
            bindings,
            iterations,
            *,
            graph,
            key,
            recycler,
            block,
            fused_block=None,
        ):
            self.signature = self.signature_of(rhs, bindings, iterations, graph, block, key)

        def bind(self, bindings):
            pass

    monkeypatch.setattr(module, "FusedPcg", FakePcg)
    solver = VorticalFlow((4,) * 3, [0] * 3, 0.002, device="cpu")
    rhs = torch.zeros((1, 3))
    previous = solver._fused_pcg_for(None, None, rhs, ())
    assert solver._fused_pcg_for(None, None, rhs, ()) is previous
    for key, value in (
        ("boundary_max_iterations", 9),
        ("boundary_rtol", 0.02),
        ("boundary_atol_m_s", 0.01),
        ("boundary_tolerance_mode", "relative"),
        ("boundary_relative_tolerance", 0.03),
    ):
        setattr(solver, key, value)
        current = solver._fused_pcg_for(None, None, rhs, ())
        assert current is not previous
        previous = current


def test_numerical_policy_substep_budget_is_enforced_and_recorded():
    solver = VorticalFlow(
        (4,) * 3,
        [0] * 3,
        0.002,
        device="cpu",
        numerical_policy={"groups": {"flow": {"max_substeps": 1, "max_timestep_ms": 0.1}}},
    )
    with pytest.raises(RuntimeError, match="max_substeps"):
        solver.advance(0.0002)
    assert solver.numerical_policy_snapshot()["groups"]["flow"]["max_substeps"] == 1


def test_registry_defaults_preserve_custom_flow_constructor_context():
    from cardioforger.core.numerical_policy import resolve_numerical_policy

    solver = VorticalFlow(
        (4,) * 3,
        [0] * 3,
        0.002,
        device="cpu",
        boundary_max_iterations=19,
        max_timestep_s=0.001,
        numerical_policy=resolve_numerical_policy("connected-flow-replay"),
    )
    assert solver.boundary_max_iterations == 19
    assert solver.boundary_tolerance_mode == "absolute"
    assert solver.max_actual_cfl is None
    assert solver.max_timestep_s == 0.001
    snapshot = solver.numerical_policy_snapshot()
    assert snapshot["groups"]["flow"]["iterations"] == 19
    assert snapshot["sources"]["flow"]["iterations"] == "runtime instance"
