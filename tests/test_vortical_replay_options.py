"""boundary-solver options: tolerance modes, guess acceptance and spectral recycling."""

import pytest
import torch

from cardioforger.flow.vortical_flow import MarkerBoundary, VorticalFlow
from cardioforger.flow.vortical_recycle import SpectralRecycler

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused flow kernels need CUDA")


def _solver(**kwargs):
    kwargs.setdefault("boundary_max_iterations", 400)
    kwargs.setdefault("boundary_regularization", 1e-4)
    return VorticalFlow(
        (16,) * 3,
        [0] * 3,
        0.002,
        device="cuda",
        interpolation_kernel="cbs4-3",
        boundary_preconditioner="normal-block-cached",
        **kwargs,
    )


def _boundary(markers=160, seed=7):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    position = 0.010 + 0.010 * torch.rand((markers, 3), device="cuda", generator=generator)
    normal = torch.randn(position.shape, device="cuda", generator=generator)
    normal /= normal.norm(dim=1, keepdim=True)
    return MarkerBoundary(
        position,
        position.new_tensor([0.03, -0.01, 0.02]).expand_as(position).clone(),
        normal=normal,
        normal_only=torch.arange(markers, device="cuda") % 4 != 0,
        constraint_weights=torch.linspace(0.6, 1.2, markers, device="cuda"),
    )


@cuda
def test_absolute_mode_keeps_the_original_tolerance_and_relative_mode_only_relaxes():
    absolute = _solver(boundary_atol_m_s=1e-6, boundary_rtol=1e-4)
    relative = _solver(
        boundary_atol_m_s=1e-6,
        boundary_rtol=1e-4,
        boundary_tolerance_mode="relative",
        boundary_relative_tolerance=1e-3,
    )
    boundary = _boundary()
    for solver in (absolute, relative):
        solver._boundary_correction(boundary)
    a, r = absolute.last_boundary_solve, relative.last_boundary_solve
    assert a["boundary_tolerance_mode"] == "absolute" and a["target_rms_m_s"] is None
    assert a["regularized_tolerance_m_s"] == max(1e-6, 1e-4 * a["initial_residual_rms_m_s"])
    assert r["regularized_tolerance_m_s"] == pytest.approx(1e-3 * r["target_rms_m_s"])
    assert r["regularized_tolerance_m_s"] >= a["regularized_tolerance_m_s"]
    assert r["iterations"] <= a["iterations"]
    assert a["true_regularized_residual_passed"] and r["true_regularized_residual_passed"]


def test_invalid_options_raise():
    with pytest.raises(ValueError, match="tolerance mode"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_tolerance_mode="loose")
    with pytest.raises(ValueError, match="relative boundary tolerance"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_relative_tolerance=0)
    with pytest.raises(ValueError, match="acceptance"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_guess_acceptance="any")
    with pytest.raises(ValueError, match="fused"):
        VorticalFlow((8,) * 3, [0] * 3, 0.002, device="cpu", boundary_spectral_vectors=8)


@cuda
@pytest.mark.parametrize(
    "guess,acceptance",
    [("extrapolated-guarded", "residual"), ("projected-guarded", "energy")],
)
def test_warm_start_variants_pass_the_unchanged_true_residual_gate(guess, acceptance):
    solver = _solver(boundary_initial_guess=guess, boundary_guess_acceptance=acceptance)
    reference = _solver()
    boundary = _boundary()
    base = boundary.position_m.clone()
    for step in range(5):
        boundary.position_m = base + 0.0001 * step
        solver._boundary_correction(boundary, timestep_s=1e-4)
        reference._boundary_correction(boundary)
        report = solver.last_boundary_solve
        assert report["true_regularized_residual_passed"] and not report["breakdown"]
    assert report["previous_guess_used"]
    scale = reference.velocity.norm()
    assert (solver.velocity - reference.velocity).norm() / scale < 5e-3


@cuda
@pytest.mark.parametrize("graph", [True, False])
def test_spectral_recycling_is_exact_to_tolerance_and_reduces_iterations(graph):
    # Guarded mode verifies the true residual; without a timestep no warm guess is used.
    options = {"pcg_cuda_graph": graph, "boundary_initial_guess": "previous-guarded"}
    plain = _solver(**options)
    recycled = _solver(**options, boundary_spectral_vectors=24, boundary_spectral_keep=64)
    boundary = _boundary(markers=240, seed=3)
    base = boundary.position_m.clone()
    totals = {"plain": 0, "recycled": 0}
    for step in range(6):
        boundary.position_m = base + 0.00005 * step
        for name, solver in (("plain", plain), ("recycled", recycled)):
            solver.velocity.zero_()
            solver._boundary_correction(boundary)
            report = solver.last_boundary_solve
            assert report["true_regularized_residual_passed"] and not report["breakdown"]
            if step >= 2:
                totals[name] += report["iterations"]
        scale = plain.velocity.norm()
        # Same exact operator and tolerance: velocities agree at the tolerance level.
        assert (recycled.velocity - plain.velocity).norm() / scale < 5e-3
    assert recycled._recycler.filled > 0
    assert recycled.last_boundary_solve["spectral_recycling"] is not None
    assert totals["recycled"] < totals["plain"]


@cuda
def test_spectral_correction_is_symmetric_positive_definite():
    recycler = SpectralRecycler(4, keep=8)
    like = torch.zeros((50, 3), device="cuda")
    recycler.ensure(like)
    generator = torch.Generator(device="cuda").manual_seed(5)
    recycler.basis.copy_(torch.randn(recycler.basis.shape, device="cuda", generator=generator))
    recycler.coefficient.copy_(torch.tensor([3.0, 0.5, 10.0, 0.0], device="cuda"))
    x = torch.randn((50, 3), device="cuda", generator=generator)
    y = torch.randn((50, 3), device="cuda", generator=generator)

    def apply(value):
        return recycler.apply(value * 2.0, value)  # base: 2 I

    xy, yx = (x * apply(y)).sum(), (y * apply(x)).sum()
    assert torch.isclose(xy, yx, rtol=1e-4)
    assert float((x * apply(x)).sum()) > 2.0 * float((x * x).sum()) * 0.999


@cuda
def test_device_mask_matches_cpu_locator_on_a_closed_surface():
    import numpy as np

    from cardioforger.flow.mask_cuda import grid_mask
    from cardioforger.flow.vortical_audit import SurfaceLocator

    # Icosahedron-like closed surface: octahedron refined by random rotation.
    vertices = np.array(
        [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float
    )
    faces = np.array(
        [[0, 2, 4], [2, 1, 4], [1, 3, 4], [3, 0, 4], [2, 0, 5], [1, 2, 5], [3, 1, 5], [0, 3, 5]]
    )
    angle = 0.37
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    vertices = (vertices @ rotation.T) * 0.01 + 0.0213
    shape, origin, spacing = (23, 21, 25), np.array([0.0101, 0.0102, 0.0099]), 0.00097
    reference = SurfaceLocator(vertices, faces).grid_mask(shape, origin, spacing)
    device = grid_mask(vertices, faces, shape, origin, spacing, device="cuda")
    assert reference.sum() > 100
    assert np.array_equal(reference, device)


@cuda
def test_explicit_graph_replays_the_eager_stages():
    solver = VorticalFlow(
        (32, 30, 28),
        [0] * 3,
        0.002,
        device="cuda",
        interpolation_kernel="cbs4-3",
        kinematic_viscosity_m2_s=3.5e-6,
        explicit_cuda_graph=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(1)
    solver.set_velocity(
        0.1 * torch.randn(solver.velocity.shape, device="cuda", generator=generator)
    )
    for scale, timestep in ((1.0, 1e-4), (2.0, 3e-4), (0.5, 5e-5)):
        state = solver.velocity * scale
        eager = solver._explicit_stages(state, timestep)
        solver.velocity = state
        graphed = solver._explicit_graphed(timestep)
        # Identical operations; only the float32 rounding of the device timestep differs.
        for a, b in zip(eager, graphed, strict=True):
            assert float((a - b).norm() / a.norm()) < 1e-5
        assert graphed[0].data_ptr() != solver._explicit["outputs"][0].data_ptr()


@cuda
def test_penalty_sweeps_drive_the_band_to_the_sheet_velocity():
    solver = _solver()
    generator = torch.Generator(device="cuda").manual_seed(2)
    solver.set_velocity(
        0.05 * torch.randn(solver.velocity.shape, device="cuda", generator=generator)
    )
    # A resting square sheet x = 0.016 m, markers at half-cell spacing.
    axis = torch.arange(0.010, 0.022, 0.001, device="cuda")
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    position = torch.stack([torch.full_like(y, 0.016), y, z], -1).reshape(-1, 3)
    normal = position.new_tensor([1.0, 0.0, 0.0]).expand_as(position)

    def normal_speed():
        return float((solver.sample_velocity(position) * normal).sum(-1).abs().mean())

    before = normal_speed()
    errors = []
    for sweeps in (1, 16):
        solver.set_velocity(
            0.05 * torch.randn(solver.velocity.shape, device="cuda", generator=generator)
        )
        before = normal_speed()
        solver._apply_penalty(
            {
                "position_m": position,
                "velocity_m_s": torch.zeros_like(position),
                "area_m2": torch.full((len(position),), 1e-6, device="cuda"),
                "scale": 6.0,
                "iterations": sweeps,
            }
        )
        errors.append(normal_speed() / before)
        assert solver.divergence().abs().max() < 1e-2
    assert errors[1] < errors[0] < 1
    assert errors[1] < 0.2


@cuda
def test_porous_penalty_band_transmits_the_open_fraction_of_the_relative_velocity():
    generator = torch.Generator(device="cuda").manual_seed(5)
    axis = torch.arange(0.010, 0.022, 0.001, device="cuda")
    y, z = torch.meshgrid(axis, axis, indexing="ij")
    position = torch.stack([torch.full_like(y, 0.016), y, z], -1).reshape(-1, 3)
    normal = position.new_tensor([1.0, 0.0, 0.0]).expand_as(position)
    start = 0.05 * torch.randn((3, 16, 16, 16), device="cuda", generator=generator)

    def residual(open_fraction):
        solver = _solver()
        solver.set_velocity(start.clone())
        penalty = {
            "position_m": position,
            "velocity_m_s": torch.zeros_like(position),
            "area_m2": torch.full((len(position),), 1e-6, device="cuda"),
            "scale": 6.0,
            "iterations": 8,
        }
        if open_fraction is not None:
            penalty["open_fraction"] = torch.full((len(position),), open_fraction, device="cuda")
        before = float((solver.sample_velocity(position) * normal).sum(-1).abs().mean())
        solver._apply_penalty(penalty)
        after = float((solver.sample_velocity(position) * normal).sum(-1).abs().mean())
        return after / before

    closed, half, open_ = residual(0.0), residual(0.5), residual(1.0)
    assert closed == pytest.approx(residual(None), rel=1e-3)  # phi = 0 is the stock band
    assert closed < half < open_
    assert open_ == pytest.approx(1.0, abs=1e-4)  # phi = 1: the band transmits everything


@cuda
def test_valve_patch_follows_the_parent_one_way():
    from cardioforger.flow.valve_patch import ValvePatch

    parent = _solver(boundary_initial_guess="previous-guarded")
    generator = torch.Generator(device="cuda").manual_seed(4)
    parent.set_velocity(
        0.02 * torch.randn(parent.velocity.shape, device="cuda", generator=generator)
    )
    markers = _boundary(markers=120, seed=9)
    count = len(markers.position_m)
    markers.port_id = torch.zeros(count, device="cuda", dtype=torch.long)
    markers.area_m2 = torch.full((count,), 1e-6, device="cuda")
    markers.wall_velocity_m_s = markers.target_velocity_m_s.clone()
    patch = ValvePatch(
        "AV",
        parent,
        [0.016, 0.016, 0.016],
        half_width_m=0.006,
        spacing_m=0.001,
        initial_markers=markers,
    )
    assert patch.initialize(markers) is not None and patch.failure is None
    before = parent.velocity.clone()
    patch(parent.time_s, parent.time_s + 2e-4, markers)
    summary = patch.summary()
    assert summary["failure"] is None and summary["patch_substeps"] >= 1
    assert summary["face_markers"] == 6 * 12**2
    assert torch.equal(parent.velocity, before)  # one-way: the parent is untouched
    # Face markers carry the parent velocity: the patch matches it there.
    face = patch.face_position
    error = patch.solver.sample_velocity(face) - parent.sample_velocity(face)
    assert float(error.norm(dim=1).max()) < 0.2 * float(parent.velocity.abs().max())


@cuda
def test_valve_patch_parks_rows_that_leave_the_box():
    from cardioforger.flow.valve_patch import ValvePatch

    parent = _solver()
    markers = _boundary(markers=60, seed=11)
    count = len(markers.position_m)
    markers.port_id = torch.zeros(count, device="cuda", dtype=torch.long)
    markers.area_m2 = torch.full((count,), 1e-6, device="cuda")
    markers.wall_velocity_m_s = markers.target_velocity_m_s.clone()
    patch = ValvePatch(
        "AV", parent, [0.016] * 3, half_width_m=0.006, spacing_m=0.001, initial_markers=markers
    )
    rows = markers
    rows.position_m = rows.position_m.clone()
    rows.position_m[0] = rows.position_m.new_tensor([0.05, 0.016, 0.016])
    parked = patch._park(rows)
    assert int(patch.parked_rows) == 1
    assert float((parked.position_m - patch.center.to(parked.position_m.dtype)).abs().max()) <= (
        patch.limit_m + 1e-9
    )
    assert float(parked.constraint_weights[0]) > 0
    assert float(parked.constraint_weights[0]) < 1e-3 * float(markers.constraint_weights[0])


@cuda
@pytest.mark.parametrize("block", [1, 3])
def test_pcg_block_size_keeps_the_solution(block):
    fixed = _solver(boundary_initial_guess="projected-guarded")
    small = _solver(boundary_initial_guess="projected-guarded", pcg_block=block)
    boundary = _boundary(markers=200, seed=13)
    base = boundary.position_m.clone()
    totals = [0, 0]
    for step in range(6):
        boundary.position_m = base + 0.00005 * step
        for solver in (fixed, small):
            solver._boundary_correction(boundary, timestep_s=1e-4)
        assert small.last_boundary_solve["true_regularized_residual_passed"]
        totals[0] += fixed.last_boundary_solve["iterations"]
        totals[1] += small.last_boundary_solve["iterations"]
        scale = fixed.velocity.norm()
        assert float((fixed.velocity - small.velocity).norm() / scale) < 1e-3
    # Atomic spreads make even repeated runs differ by a few iterations per solve.
    assert abs(totals[0] - totals[1]) <= 0.05 * totals[0]
    assert small._fused_pcg.block == block


@cuda
def test_deferred_marker_checks_raise_at_the_end_of_the_interval():
    solver = _solver(boundary_initial_guess="previous-guarded", deferred_marker_checks=True)
    boundary = _boundary(markers=40, seed=5)
    solver.advance(2e-4, boundary=boundary)  # valid markers: no error
    assert solver._pending_marker_flags is None
    boundary.position_m = boundary.position_m.clone()
    boundary.position_m[0, 0] = 0.0005  # inside the two-cell margin
    before = solver.velocity.clone()
    with pytest.raises(ValueError, match="two-cell margin"):
        solver.advance(2e-4, boundary=boundary)
    assert torch.equal(solver.velocity, before)  # the interval is rolled back
