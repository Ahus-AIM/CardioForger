"""Reduced passive mechanics: work balance, histories, supports and derivatives."""

import json
import os
from dataclasses import replace

import numpy as np
import pytest
import torch

from cardioforger.valves.passive_valves import (
    PassiveValveModel,
    PassiveValveOptions,
    PassiveValveState,
)
from cardioforger.valves.valve_geometry import prepare_template_valve


def fixture(name="mitral", *, chordae=False, options=None, device="cpu"):
    angle = np.arange(24) * 2 * np.pi / 24
    source = np.column_stack((0.015 * np.cos(angle), 0.012 * np.sin(angle), np.zeros(24)))
    if chordae:
        source = np.concatenate((source, [[-0.006, 0, 0.025], [0.006, 0, 0.025]]))
    geometry = prepare_template_valve(
        name,
        source,
        np.arange(24),
        np.array([0.0, 0, 1.0]),
        radial_rows=2,
        segments_per_leaflet=4,
        chord_root_source_ids=np.array([24, 25]) if chordae else None,
    )
    model = PassiveValveModel(geometry, options=options, device=device)
    return model, torch.tensor(source, dtype=torch.float64, device=device)


def test_equilibrium_reference_keeps_optional_stage_diagnostics_and_rejects_cpu_graph():
    model, source = fixture("aortic", options=PassiveValveOptions(kinematics="unilateral_columns"))
    kwargs = {"continuation_steps": 2, "iterations_per_stage": 16}
    ordinary, report = model.initialize_equilibrium(source, 100.0, **kwargs)
    detailed, details = model.initialize_equilibrium(
        source, 100.0, record_continuation=True, **kwargs
    )
    torch.testing.assert_close(detailed.q, ordinary.q, atol=0, rtol=0)
    assert "continuation_force_residuals_nm" not in report
    assert details["continuation_force_residuals_nm"].shape == (3,)
    assert details["continuation_q"].shape == (3, model.dofs)
    torch.testing.assert_close(details["continuation_q"][-1], detailed.q, atol=0, rtol=0)
    torch.testing.assert_close(
        details["continuation_force_residuals_nm"][-1], details["absolute_force_residual_nm"]
    )
    with pytest.raises(ValueError, match="explicit CUDA graph"):
        model.initialize_equilibrium(source, 100.0, execution_backend="cuda_graph", **kwargs)


@pytest.mark.parametrize(
    ("device", "backend"),
    [("cpu", "reference"), ("cuda:0", "reference"), ("cuda:0", "cuda_graph")],
)
def test_static_early_exit_preserves_every_equilibrium_and_rechecks_each_load(device, backend):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for static early-exit parity")
    model, source = fixture(
        "aortic", device=device, options=PassiveValveOptions(kinematics="unilateral_columns")
    )
    original_source = source.clone()
    kwargs = dict(
        continuation_steps=2,
        iterations_per_stage=16,
        record_continuation=True,
        execution_backend=backend,
    )
    fixed, report = model.initialize_equilibrium(source, 100.0, **kwargs)
    stopped, details = model.initialize_equilibrium(
        source, 100.0, stop_when_converged=True, **kwargs
    )
    assert report["converged"] and details["converged"]
    for name, value in report.items():
        torch.testing.assert_close(details[name], value, atol=0, rtol=0)
    torch.testing.assert_close(stopped.q, fixed.q, atol=0, rtol=0)
    torch.testing.assert_close(stopped.velocity, fixed.velocity, atol=0, rtol=0)
    torch.testing.assert_close(source, original_source, atol=0, rtol=0)
    counts = details["continuation_iteration_counts"]
    assert details["static_early_exit"] and counts.shape == (3,)
    assert counts[0] == 1 and (counts[1:] > 1).all() and (counts < 16).all()
    # Exhausting the budget remains a failure, even with early exit enabled.
    _, unfinished = model.initialize_equilibrium(
        source, 1000.0, stop_when_converged=True, **{**kwargs, "iterations_per_stage": 1}
    )
    assert not unfinished["converged"]
    assert (unfinished["continuation_iteration_counts"] == 1).all()
    with pytest.raises(ValueError, match="explicit boolean"):
        model.initialize_equilibrium(source, 100.0, stop_when_converged="yes")


def test_aortic_initialization_does_not_stall_under_perturbations_with_energy_noise():
    """The whole load continuation of the closed aortic valve (-74 mmHg) under input perturbations
    of 1e-15 to 1e-9 relative, with a pseudo-random energy evaluation noise (amplitude 4e-16 J,
    3.6 times the 7.7e-17 J measured on CUDA, a deterministic function of q): no stage stalls,
    every start converges and the state agrees with the unperturbed one to the solver tolerance
    (1e-10 N m over the smallest stiffness 2e-4 N m, so about 1e-6). The former tie band stalled
    2 stages in these 21 starts (checked on the former source)."""
    model, source = fixture("aortic", options=PassiveValveOptions(kinematics="unilateral_columns"))
    original = model._elastic

    def noisy(q, context):
        return original(q, context) + 4e-16 * torch.sin(q.detach().abs().sum() * 1e12)

    model._elastic = noisy
    options = {"iterations_per_stage": 32, "stop_when_converged": True, "record_continuation": True}
    reference, base = model.initialize_equilibrium(source, -9865.8, **options)
    assert bool(base["converged"])
    generator = torch.Generator().manual_seed(1)
    for relative in (1e-15, 1e-13, 1e-11, 1e-9):
        for _ in range(5):
            noise = torch.randn(source.shape, generator=generator, dtype=torch.float64)
            state, report = model.initialize_equilibrium(
                source * (1 + relative * noise), -9865.8, **options
            )
            assert int(report["continuation_iteration_counts"].max()) < 32  # zero stalled stages
            assert bool(report["converged"])
            assert float(state.q.sub(reference.q).abs().max()) < 2e-6


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for explicit CUDA0 preparation execution qualification",
)
@pytest.mark.parametrize("wall", [False, True])
@pytest.mark.parametrize("search_metric", ["coordinates", "material"])
@pytest.mark.parametrize("line_search", ["reference", "extended"])
@pytest.mark.parametrize("search_directions", ["newton", "newton_cauchy"])
def test_equilibrium_cuda_graph_matches_reference_with_geometric_bending_and_wall(
    wall, search_metric, line_search, search_directions
):
    if not torch.cuda.is_available():
        pytest.skip("CUDA0 unavailable")
    from cardioforger.valves.leaflet_bending import prepare_leaflet_bending

    if wall:
        from test_leaflet_wall_contact import contact_fixture

        geometry, _, _, source = contact_fixture()
        source = source.to("cuda:0")
    else:
        base, source = fixture("aortic", device="cuda:0")
        geometry = base.definition
    geometry = prepare_leaflet_bending(geometry, rationale="Preparation graph execution oracle")
    model = PassiveValveModel(
        geometry,
        device="cuda:0",
        wall_search_backend="cuda" if wall else "reference",
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_circumferential"),
    )
    saved_source = source.clone()
    kwargs = {
        "continuation_steps": 2,
        "iterations_per_stage": 16,
        "record_continuation": True,
        "search_metric": search_metric,
        "line_search": line_search,
        "search_directions": search_directions,
    }
    reference, reference_report = model.initialize_equilibrium(source, 100.0, **kwargs)
    graph, graph_report = model.initialize_equilibrium(
        source, 100.0, execution_backend="cuda_graph", **kwargs
    )
    assert reference_report["converged"] and graph_report["converged"]
    torch.testing.assert_close(graph.q, reference.q, atol=1e-11, rtol=0)
    torch.testing.assert_close(graph.velocity, reference.velocity, atol=0, rtol=0)
    torch.testing.assert_close(
        graph_report["continuation_force_residuals_nm"],
        reference_report["continuation_force_residuals_nm"],
        atol=1e-12,
        rtol=0,
    )
    torch.testing.assert_close(source, saved_source, atol=0, rtol=0)


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_rotated_column_candidate_preserves_curved_vector_length_and_rigid_motion(name):
    model, source = fixture(
        name, options=PassiveValveOptions(kinematics="unilateral_rotated_columns")
    )
    old, _ = fixture(name, options=PassiveValveOptions(kinematics="unilateral_columns"))
    rest = model.initial_state()
    q = source.new_tensor([0.3, 0.0] * model.leaflet_count)
    state = PassiveValveState(q, rest.velocity)
    vertices = model.vertices(state, source)
    context = model._context(source)
    foot = context[0][model.column_hinge_ids]
    shell = torch.unique(model.triangles)
    moving = shell[~torch.isin(shell, model.fixed_ids)]
    reference_length = (context[0][moving] - foot[moving]).norm(dim=1)
    torch.testing.assert_close(
        (vertices[moving] - foot[moving]).norm(dim=1), reference_length, rtol=0, atol=1e-14
    )
    # Older columns rotate only the planar component and retain reference height.
    assert (
        (old.vertices(state, source)[moving] - foot[moving]).norm(dim=1) - reference_length
    ).abs().max() > 1e-5
    axis = source.new_tensor([0.3, -0.7, 0.4])
    axis /= axis.norm()
    rotation = model._rotate(
        torch.eye(3, dtype=source.dtype), axis.expand(3, -1), source.new_full((3,), 0.8)
    )
    translation = source.new_tensor([0.01, -0.02, 0.03])
    torch.testing.assert_close(
        model.vertices(state, source @ rotation + translation),
        vertices @ rotation + translation,
        rtol=1e-10,
        atol=1e-12,
    )
    assert model.configuration_metadata["model"] == "passive-reduced-leaflet-v4"
    assert old.configuration_metadata["model"] == "passive-reduced-leaflet-v3"
    assert model.dofs == old.dofs


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_rotated_column_candidate_actual_dynamics_work_and_tangent(name):
    model, source = fixture(
        name,
        chordae=name == "mitral",
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns"),
    )
    initial = model.initial_state()
    state, report = model.advance(initial, 0.00025, source, 1000.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) < 1e-10
    assert state.q.norm() > 0
    torch.testing.assert_close(initial.q, source.new_zeros(model.dofs), rtol=0, atol=0)
    context = model._context(source)
    q = source.new_tensor([0.15, 0.1] * model.leaflet_count)
    force = torch.func.grad(lambda q: model._elastic(q, context))
    tangent = torch.func.jacrev(force)(q)
    epsilon = 1e-6
    direction = source.new_tensor([0.1, -0.3] * model.leaflet_count)
    finite_difference = (force(q + epsilon * direction) - force(q - epsilon * direction)) / (
        2 * epsilon
    )
    torch.testing.assert_close(tangent @ direction, finite_difference, rtol=2e-6, atol=1e-9)


@pytest.mark.parametrize("name", ["aortic", "mitral"])
@pytest.mark.parametrize("circumferential", [False, True])
@pytest.mark.parametrize("reference_coordinates", [4, 6])
def test_richer_rotated_column_reference_contains_original_subspace(
    name, circumferential, reference_coordinates
):
    base, source = fixture(name)
    geometry = prepare_template_valve(
        name,
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=6,
    )
    base = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(
            kinematics="unilateral_rotated_columns_circumferential"
            if circumferential
            else "unilateral_rotated_columns"
        ),
    )
    rich = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(
            kinematics="unilateral_rotated_columns_reference6"
            if reference_coordinates == 6
            else "unilateral_rotated_columns_reference"
        ),
    )
    native = source.new_zeros((base.leaflet_count, base.coordinates_per_leaflet))
    native[:, 0], native[:, 1] = 0.2, 0.1
    if circumferential:
        native[:, 2] = 0.05
    q = native.flatten()
    expanded = source.new_zeros((base.leaflet_count, reference_coordinates))
    expanded[:, :2] = native[:, :2]
    if circumferential:
        expanded[:, 3] = native[:, 2]
    base_state = PassiveValveState(q, q.new_zeros(q.shape))
    rich_state = PassiveValveState(expanded.flatten(), expanded.new_zeros(rich.dofs))
    torch.testing.assert_close(
        rich.vertices(rich_state, source), base.vertices(base_state, source), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        rich.elastic_energy(rich_state, source),
        base.elastic_energy(base_state, source),
        rtol=1e-12,
        atol=1e-14,
    )
    assert (torch.linalg.eigvalsh(rich.mass) > 0).all()
    assert rich.dofs == reference_coordinates * base.leaflet_count
    assert base.dofs == (3 if circumferential else 2) * base.leaflet_count
    richer_q = expanded.clone()
    richer_q[:, 2], richer_q[:, 3] = 0.5, -0.2
    richer = PassiveValveState(richer_q.flatten(), rich_state.velocity)
    richer_vertices = rich.vertices(richer, source)
    shell = rich.vertices(rich_state, source)
    free = np.unique(np.concatenate(geometry.free_edges))
    torch.testing.assert_close(richer_vertices[free], shell[free], rtol=0, atol=0)
    assert (richer_vertices - shell).abs().max() > 1e-5
    state, diagnostic = rich.advance(rich.initial_state(), 0.00025, source, 100.0)
    assert diagnostic["finite"] and diagnostic["converged"] and diagnostic["admissible"]
    assert abs(diagnostic["energy_balance_error_j"]) < 1e-10
    assert state.q.norm() > 0


def test_five_coordinate_mitral_candidate_is_contained_in_six_coordinate_reference():
    _, source = fixture("mitral")
    geometry = prepare_template_valve(
        "mitral",
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=6,
    )
    candidate = PassiveValveModel(
        geometry, options=PassiveValveOptions(kinematics="unilateral_rotated_columns_enriched")
    )
    reference = PassiveValveModel(
        geometry, options=PassiveValveOptions(kinematics="unilateral_rotated_columns_reference6")
    )
    q = source.new_tensor([[0.2, 0.1, 0.03, -0.05, 0.02]] * 2)
    richer = source.new_zeros((2, 6))
    richer[:, :5] = q
    a = PassiveValveState(q.flatten(), source.new_zeros(10))
    b = PassiveValveState(richer.flatten(), source.new_zeros(12))
    torch.testing.assert_close(
        candidate.vertices(a, source), reference.vertices(b, source), rtol=0, atol=1e-15
    )
    torch.testing.assert_close(
        candidate.elastic_energy(a, source),
        reference.elastic_energy(b, source),
        rtol=1e-12,
        atol=1e-14,
    )
    assert (torch.linalg.eigvalsh(candidate.mass) > 0).all()
    _, diagnostic = candidate.advance(candidate.initial_state(), 0.00025, source, 100.0)
    assert diagnostic["finite"] and diagnostic["converged"] and diagnostic["admissible"]
    assert abs(diagnostic["energy_balance_error_j"]) < 1e-10


@pytest.mark.parametrize("name,count", [("mitral", 2), ("tricuspid", 3), ("aortic", 3)])
def test_actual_passive_pressure_motion_and_work_balance(name, count):
    model, source = fixture(name)
    old = model.initial_state()
    before = old.state_dict()
    state, diagnostic = model.advance(old, 0.001, source, 1000.0)
    assert len(state.q) == 2 * count
    assert diagnostic["finite"] and diagnostic["converged"]
    assert diagnostic["minimum_triangle_area_m2"] > 0
    assert diagnostic["pressure_work_j"] > 0
    assert state.q.norm() > 0
    assert not torch.equal(model.vertices(old, source), model.vertices(state, source))
    torch.testing.assert_close(old.q, before["q"], rtol=0, atol=0)
    torch.testing.assert_close(old.velocity, before["velocity"], rtol=0, atol=0)
    assert abs(diagnostic["energy_balance_error_j"]) < 1e-10
    assert state.q.grad_fn is None
    json.dumps(model.configuration_metadata)


def test_unloaded_rest_and_damped_release_conserve_or_dissipate_energy():
    model, source = fixture()
    rest = model.initial_state()
    still, d = model.advance(rest, 0.001, source, 0.0)
    torch.testing.assert_close(still.q, rest.q, atol=1e-12, rtol=0)
    assert d["converged"]
    state = PassiveValveState(rest.q.new_tensor([0.02, -0.01, -0.015, 0.01]), rest.velocity)
    for _ in range(4):
        state, diagnostic = model.advance(state, 0.001, source, 0.0)
        assert diagnostic["converged"]
        assert diagnostic["final_energy_j"] <= diagnostic["initial_energy_j"] + 1e-11
        assert diagnostic["damping_loss_j"] >= 0
        assert abs(diagnostic["energy_balance_error_j"]) < 1e-10
    undamped, source = fixture(options=PassiveValveOptions(damping_ratio=0))
    state = PassiveValveState(state.q, state.velocity)
    _, diagnostic = undamped.advance(state, 0.0005, source, 0.0)
    assert diagnostic["converged"]
    assert abs(diagnostic["final_energy_j"] - diagnostic["initial_energy_j"]) < 1e-10


def test_pressure_reversal_and_history_are_not_a_prescribed_opening():
    model, source = fixture()
    rest = model.initial_state()
    positive, _ = model.advance(rest, 0.00025, source, 100.0)
    negative, _ = model.advance(rest, 0.00025, source, -100.0)
    assert (positive.q * negative.q).sum() < 0
    released, _ = model.advance(positive, 0.00025, source, 0.0)
    resting, _ = model.advance(rest, 0.00025, source, 0.0)
    assert not torch.equal(released.q, resting.q)


def test_objective_rotation_transports_saddle_offsets_normal_and_modes():
    model, source = fixture(chordae=True)
    state = PassiveValveState(source.new_tensor([0.04, 0.02, -0.03, 0.01]), source.new_zeros(4))
    axis = source.new_tensor([0.3, -0.7, 0.4])
    axis /= axis.norm()
    angle = source.new_tensor(0.9)
    rotation = model._rotate(torch.eye(3, dtype=source.dtype), axis.expand(3, -1), angle.expand(3))
    translation = source.new_tensor([0.01, -0.02, 0.03])
    moved_source = source @ rotation + translation
    expected = model.vertices(state, source) @ rotation + translation
    torch.testing.assert_close(
        model.vertices(state, moved_source), expected, atol=1e-12, rtol=1e-10
    )
    torch.testing.assert_close(
        model.elastic_energy(state, moved_source),
        model.elastic_energy(state, source),
        atol=1e-12,
        rtol=1e-10,
    )
    a, b = model._context(source), model._context(moved_source)
    torch.testing.assert_close(
        model._pressure_displacement(state.q, a),
        model._pressure_displacement(state.q, b),
        atol=1e-15,
        rtol=1e-10,
    )
    next_a, da = model.advance(state, 0.0005, source, 50.0)
    next_b, db = model.advance(state, 0.0005, moved_source, 50.0)
    assert da["converged"] and db["converged"]
    torch.testing.assert_close(next_a.q, next_b.q, atol=1e-10, rtol=1e-8)


def test_annular_attachments_and_tension_only_chord_support():
    model, source = fixture(chordae=True)
    state = model.initial_state()
    moved = source.clone()
    moved[24:, 2] += 0.005
    coordinates = model.vertices(state, moved)
    torch.testing.assert_close(
        coordinates[model.root_ids] - model.reference[model.root_ids],
        source.new_tensor([[0, 0, 0.005], [0, 0, 0.005]]),
    )
    _, diagnostic = model.advance(state, 0.00025, moved, 0.0)
    assert diagnostic["maximum_chord_extension_m"] > 0
    assert diagnostic["maximum_chord_tension_n"] > 0
    assert diagnostic["converged"]
    aortic, source_aortic = fixture("aortic")
    _, diagnostic = aortic.advance(aortic.initial_state(), 0.001, source_aortic, 0.0)
    assert diagnostic["maximum_chord_tension_n"] == 0
    assert not len(aortic.chords)


def test_reduced_force_and_tangent_match_finite_difference():
    model, source = fixture(chordae=True)
    source = source.clone()
    source[24:, 2] += 0.005  # Taut chords exercise differentiated underside normals.
    context = model._context(source)
    q = source.new_tensor([0.03, 0.02, -0.01, 0.01])

    def potential(q):
        return model._elastic(q, context) - 100.0 * model._pressure_displacement(q, context)

    gradient = torch.func.grad(potential)
    tangent = torch.func.jacrev(gradient)(q)
    direction = source.new_tensor([0.2, -0.4, 0.1, 0.3])
    step = 1e-6
    numerical_force = (potential(q + step * direction) - potential(q - step * direction)) / (
        2 * step
    )
    numerical_tangent = (gradient(q + step * direction) - gradient(q - step * direction)) / (
        2 * step
    )
    torch.testing.assert_close(gradient(q) @ direction, numerical_force, rtol=1e-6, atol=1e-11)
    torch.testing.assert_close(tangent @ direction, numerical_tangent, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(tangent, tangent.T, rtol=1e-10, atol=1e-12)


def test_timestep_refinement_reduces_trajectory_error():
    model, source = fixture()

    def trajectory(dt):
        state = model.initial_state()
        for _ in range(round(0.002 / dt)):
            state, diagnostic = model.advance(state, dt, source, 100.0)
            assert diagnostic["converged"]
        return state.q

    coarse, medium, reference = (trajectory(dt) for dt in (0.001, 0.0005, 0.000125))
    assert (medium - reference).norm() < (coarse - reference).norm() * 0.6


def test_state_persistence_validation_and_nonfinite_diagnostics():
    model, source = fixture()
    original = model.initial_state()
    saved = {"velocity": original.velocity + 1, "q": original.q + 2}
    state = PassiveValveState.from_state_dict(saved)
    torch.testing.assert_close(state.q, original.q + 2)
    torch.testing.assert_close(state.velocity, original.velocity + 1)
    for dt in (0.0, -0.1, float("nan"), 0.0011):
        with pytest.raises(ValueError, match="timestep"):
            model.advance(original, dt, source, 0.0)
    with pytest.raises(ValueError, match="float64"):
        model.advance(original, 0.001, source.float(), 0.0)
    with pytest.raises(ValueError, match="float64"):
        PassiveValveModel(model.definition, dtype=torch.float32)
    with pytest.raises(ValueError):
        replace(PassiveValveOptions(), max_internal_dt_s=0.002)
    for dtype in (torch.float32, torch.int64):
        with pytest.raises(ValueError, match="float64"):
            PassiveValveState.from_state_dict(
                {"q": original.q.to(dtype), "velocity": original.velocity}
            )


def test_whole_leaflet_domain_rejects_fold_coordinates_and_keeps_barrier_finite():
    model, source = fixture()
    context = model._context(source)
    # Finite hinge/billow coordinates that fold the closed reference projection.
    # The separate preserved real-replay audit also rejects its original folds.
    q = source.new_tensor([2.9955628775, 2.4237779081, 2.8320739442, -2.3294220898])
    valid, signed_jacobian, _ = model._domain(model._vertices(q, context), context)
    assert not valid
    assert signed_jacobian <= model.options.minimum_projected_jacobian
    assert torch.isfinite(model._elastic(q, context))
    assert torch.isfinite(torch.func.grad(lambda q: model._elastic(q, context))(q)).all()
    old = PassiveValveState(q, torch.zeros_like(q))
    saved = old.state_dict()
    _, report = model.advance(old, 0.0005, source, 0.0)
    assert not report["admissible"]
    assert not report["converged"]
    torch.testing.assert_close(old.q, saved["q"], rtol=0, atol=0)


@pytest.mark.parametrize("name", ["mitral", "tricuspid", "aortic"])
def test_closed_seam_contact_has_no_negative_curvature_at_coincidence(name):
    model, source = fixture(name)
    q = model.initial_state().q
    context = model._context(source)
    assert len(model.contact_pairs) > 0
    torch.testing.assert_close(
        model._coaptation_gaps(model.reference, context),
        q.new_zeros(len(model.contact_pairs)),
        atol=1e-14,
        rtol=0,
    )
    gradient = torch.func.grad(lambda q: model._elastic(q, context))(q)
    tangent = torch.func.hessian(lambda q: model._elastic(q, context))(q)
    assert gradient.norm() < 1e-10
    assert torch.linalg.eigvalsh(tangent).min() > -1e-10
    assert torch.linalg.eigvalsh(model.damping).min() >= -1e-15
    assert torch.isfinite(model.contact_stiffness).all()
    assert model.contact_stiffness.min() > 0


@pytest.mark.parametrize("field", ["chord_stiffness_n_m", "proximity_stiffness_n_m"])
def test_removed_explicit_stiffness_overrides_are_refused(field):
    with pytest.raises(ValueError, match="overrides were removed"):
        PassiveValveOptions(**{field: 100.0})


def test_chord_and_contact_stiffness_have_declared_geometric_physical_scales():
    model, _ = fixture(chordae=True)
    expected = (
        model.options.chord_young_modulus_pa
        * model.options.chord_cross_section_m2
        * model.options.chord_bundle_multiplicity
        / model.chord_rest
    )
    torch.testing.assert_close(model.chord_stiffness, expected)
    # Contact patch areas are tributary shell areas, not a fitted image amplitude.
    assert model.options.proximity_stiffness_n_m is None
    assert model.options.chord_stiffness_n_m is None
    assert model.contact_stiffness.max() > 1000


def test_incompatible_donor_projection_and_internal_branch_dynamics_are_rejected():
    model, _ = fixture(chordae=True)
    geometry = model.definition
    plain, _ = fixture("aortic")
    reversed_shell = replace(plain.definition, triangles=plain.definition.triangles[:, ::-1])
    with pytest.raises(ValueError, match="projection"):
        PassiveValveModel(reversed_shell)
    a, b = geometry.chord_edges[0]
    middle = len(geometry.vertices_m)
    points = np.concatenate(
        (geometry.vertices_m, [(geometry.vertices_m[a] + geometry.vertices_m[b]) / 2])
    )
    branches = np.concatenate((geometry.chord_edges[1:], [[a, middle], [middle, b]]))
    branched = replace(
        geometry,
        vertices_m=points,
        chord_edges=branches,
        radial_coordinates=np.append(geometry.radial_coordinates, 0.5),
    )
    with pytest.raises(ValueError, match="Branched structural chord dynamics"):
        PassiveValveModel(branched)


def test_exact_chord_gate_rejects_proper_interior_hits_and_keeps_endpoint_contact():
    model, _ = fixture(chordae=True)
    chord_id, triangle_id = model.chord_face_pairs[0].tolist()
    model.chord_face_pairs = torch.tensor([[chord_id, triangle_id]], dtype=torch.long)
    vertices = model.reference.clone()
    triangle = vertices[model.triangles[triangle_id]]
    center = triangle.mean(0)
    normal = torch.linalg.cross(triangle[1] - triangle[0], triangle[2] - triangle[0])
    normal /= normal.norm()
    a, b = model.chords[chord_id].tolist()
    vertices[a], vertices[b] = center - normal * 0.001, center + normal * 0.001
    report = model._chord_collision_diagnostics(vertices)
    assert report["chord_crossing_count"] == 1
    assert report["first_chord_crossing_triangle_id"] == triangle_id
    assert report["maximum_chord_crossing_face_interior_distance_m"] > 0
    assert report["minimum_chord_crossing_endpoint_distance_m"] == pytest.approx(0.001)
    vertices[a] = center  # Explicit attachment touch, not a proper segment-interior hit.
    assert model._chord_collision_diagnostics(vertices)["chord_crossing_count"] == 0


def test_underside_endpoints_follow_deformed_parent_normals_without_extra_dofs():
    model, source = fixture(chordae=True)
    assert len(model.attachment_ids) > 0
    state = model.initial_state()
    state = PassiveValveState(state.q + 0.03, state.velocity)
    vertices = model.vertices(state, source)
    displacement = vertices[model.attachment_ids] - vertices[model.attachment_parents]
    torch.testing.assert_close(displacement.norm(dim=1), model.attachment_offsets)
    assert model.dofs == 4


def test_equilibrium_initialization_is_new_zero_velocity_history_not_a_time_step():
    model, source = fixture("aortic")
    rest = model.initial_state()
    equilibrated, report = model.initialize_equilibrium(
        source, -500.0, continuation_steps=8, iterations_per_stage=16
    )
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["absolute_force_residual_nm"] <= model.options.absolute_tolerance_nm
    assert equilibrated.q.norm() > 0
    torch.testing.assert_close(equilibrated.velocity, rest.velocity, rtol=0, atol=0)
    torch.testing.assert_close(rest.q, torch.zeros_like(rest.q), rtol=0, atol=0)
    advanced, dynamic = model.advance(equilibrated, 0.0005, source, -500.0)
    assert dynamic["converged"]
    torch.testing.assert_close(advanced.q, equilibrated.q, atol=1e-7, rtol=1e-5)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="GPU tests require coordinated ECHO_VALVE_CUDA_TESTS=1",
)
@pytest.mark.parametrize("kinematics", ["hinge_billow", "unilateral_columns"])
def test_cpu_cuda_geometry_force_tangent_and_step_consistency(kinematics):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    options = PassiveValveOptions(kinematics=kinematics, newton_iterations=12)
    cpu, source = fixture(chordae=True, options=options)
    gpu = PassiveValveModel(cpu.definition, device="cuda:0", options=options)
    q = source.new_tensor([0.03, 0.02, -0.01, 0.01])
    for model, points in ((cpu, source), (gpu, source.cuda())):
        context = model._context(points)
        gradient = torch.func.grad(
            lambda value, model=model, context=context: model._elastic(value, context)
        )
        force = gradient(q.to(model.device))
        tangent = torch.func.jacrev(gradient)(q.to(model.device))
        if model is cpu:
            expected_force, expected_tangent = force, tangent
        else:
            torch.testing.assert_close(force.cpu(), expected_force, rtol=1e-8, atol=1e-11)
            torch.testing.assert_close(tangent.cpu(), expected_tangent, rtol=1e-8, atol=1e-11)
    a, da = cpu.advance(cpu.initial_state(), 0.001, source, 1000.0)
    b, db = gpu.advance(gpu.initial_state(), 0.001, source.cuda(), 1000.0)
    assert da["converged"] and db["converged"]
    torch.testing.assert_close(a.q, b.q.cpu(), rtol=1e-7, atol=1e-10)
    torch.testing.assert_close(
        da["energy_balance_error_j"], db["energy_balance_error_j"].cpu(), atol=1e-10, rtol=0
    )


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="GPU tests require coordinated ECHO_VALVE_CUDA_TESTS=1",
)
@pytest.mark.parametrize("kinematics", ["hinge_billow", "unilateral_columns"])
def test_cuda_graph_matches_eager_across_load_reversal_and_moving_supports(kinematics):
    from cardioforger.valves.valve_graph import PassiveValveGraphRunner

    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    models = [
        fixture(
            name,
            device="cuda:0",
            options=PassiveValveOptions(kinematics=kinematics, newton_iterations=12),
        )[0]
        for name in ("mitral", "tricuspid", "aortic")
    ]
    source = models[0].reference_source.clone()
    runner = PassiveValveGraphRunner(models, 0.001, source_position=source)
    eager = tuple(model.initial_state() for model in models)
    graphed = tuple(model.initial_state() for model in models)
    saved_state = None
    for index, pressure in enumerate((100.0, -200.0, 500.0, -100.0)):
        moved = source.clone()
        moved[:, 0] *= 1 + index * 0.001
        moved[:, 2] += index * 0.00001
        loads = source.new_tensor([pressure, -pressure / 2, pressure / 3])
        outputs = tuple(
            model.advance(state, 0.001, moved, loads[i])
            for i, (model, state) in enumerate(zip(models, eager, strict=True))
        )
        eager = tuple(output[0] for output in outputs)
        graphed, reports = runner.advance(graphed, 0.001, moved, loads)
        for state, expected, report, output in zip(graphed, eager, reports, outputs, strict=True):
            assert report["finite"] and report["converged"] and report["linear_solve_ok"]
            torch.testing.assert_close(state.q, expected.q, rtol=1e-7, atol=1e-10)
            torch.testing.assert_close(state.velocity, expected.velocity, rtol=1e-7, atol=1e-8)
            for name, value in report.items():
                torch.testing.assert_close(value, output[1][name], rtol=1e-6, atol=1e-9)
        if saved_state is None:
            saved_state = (
                graphed[0],
                graphed[0].state_dict(),
                reports[0],
                {name: value.clone() for name, value in reports[0].items()},
            )
    state, saved, report, saved_report = saved_state
    torch.testing.assert_close(state.q, saved["q"], rtol=0, atol=0)
    torch.testing.assert_close(state.velocity, saved["velocity"], rtol=0, atol=0)
    for name, value in saved_report.items():
        torch.testing.assert_close(report[name], value, rtol=0, atol=0)
    with pytest.raises(ValueError, match="timestep"):
        runner.advance(graphed, 0.0005, source, loads)
    with pytest.raises(ValueError, match="layout"):
        runner.advance(graphed, 0.001, source, loads[:2])


def test_unilateral_columns_close_open_and_account_constraint_work():
    options = PassiveValveOptions(kinematics="unilateral_columns", newton_iterations=12)
    model, source = fixture("aortic", options=options)
    closed, report = model.initialize_equilibrium(source, -1000.0)
    assert report["converged"]
    torch.testing.assert_close(
        closed.q[::2], torch.zeros(3, dtype=torch.float64), atol=1e-12, rtol=0
    )
    assert (report["closure_reaction_nm"][::2] > 0).all()
    for left, right in model.contact_pairs:
        torch.testing.assert_close(
            model.vertices(closed, source)[left],
            model.vertices(closed, source)[right],
            atol=1e-12,
            rtol=0,
        )
    opened, report = model.initialize_equilibrium(source, 1000.0)
    assert report["converged"] and (opened.q[::2] > 0).all()
    old = PassiveValveState(opened.q, -torch.ones_like(opened.q) * 10)
    for _ in range(8):
        state, d = model.advance(old, 0.001, source, -1000.0)
        assert d["converged"]
        assert (state.q[::2] >= -1e-12).all()
        assert d["kinetic_numerical_loss_j"] >= 0
        assert d["closure_impact_loss_j"] >= -1e-12
        assert abs(d["energy_balance_error_j"]) < 1e-10
        old = state


def test_unilateral_columns_first_order_refinement():
    outputs = []
    for h in [0.001, 0.0005, 0.00025, 0.000125]:
        model, source = fixture(
            "aortic",
            options=PassiveValveOptions(
                kinematics="unilateral_columns",
                max_internal_dt_s=h,
                newton_iterations=12,
                relative_tolerance=1e-9,
                absolute_tolerance_nm=1e-12,
            ),
        )
        old = model.initial_state()
        state, d = model.advance(old, 0.001, source, 100.0)
        assert d["converged"]
        assert abs(d["energy_balance_error_j"]) < 1e-10
        outputs.append(model.vertices(state, source))
    errors = [(x - outputs[-1]).norm() for x in outputs[:-1]]
    assert errors[1] < 0.7 * errors[0]
    assert errors[2] < 0.7 * errors[1]


def test_external_actual_tricuspid_contact_step_refinement():
    """A saved actual closing transient rejects1ms and resolves on refinement."""
    from pathlib import Path

    from cardioforger.valves.valve_geometry import load_valve_geometry

    root = Path(os.environ.get("ECHO_VALVE_ACTUAL_FIXTURES", "/nonexistent"))
    candidate = root / "two-beat-replay-v5d/rejected-step-input.npz"
    prepared = root / "prepared-v5"
    if not candidate.is_file() or not (prepared / "valves.json").is_file():
        pytest.skip("Set ECHO_VALVE_ACTUAL_FIXTURES to immutable external replay fixtures")
    with np.load(candidate) as data:
        source = torch.tensor(data["source_position_m"])
        old = PassiveValveState(
            torch.tensor(data["tricuspid_old_q"]),
            torch.tensor(data["tricuspid_old_velocity"]),
        )
        pressure = float(data["delta_pressure_pa"][1])
    geometry = load_valve_geometry(prepared / "tricuspid.npz")
    options = PassiveValveOptions(
        **json.loads((prepared / "valves.json").read_text())["mechanical_options"]
    )
    baseline = old.state_dict()
    outputs = []
    for h in (0.001, 0.00025, 0.000125, 0.0000625):
        model = PassiveValveModel(geometry, options=replace(options, max_internal_dt_s=h))
        state, report = model.advance(old, 0.001, source, pressure)
        if h == 0.001:
            assert not report["converged"], "Unresolved contact transient must remain rejected"
            continue
        assert report["finite"] and report["converged"] and report["admissible"]
        assert abs(report["energy_balance_error_j"]) < 1e-10
        outputs.append(model.vertices(state, source))
    coarse = (outputs[0] - outputs[-1]).norm()
    fine = (outputs[1] - outputs[-1]).norm()
    assert fine < 0.6 * coarse
    torch.testing.assert_close(old.q, baseline["q"], rtol=0, atol=0)
    torch.testing.assert_close(old.velocity, baseline["velocity"], rtol=0, atol=0)


def test_explicit_generated_curved_columns_preserve_rest_and_objectivity():
    from cardioforger.valves.valve_geometry import prepare_generated_clearance_patch

    options = PassiveValveOptions(kinematics="unilateral_columns", newton_iterations=12)
    original, source = fixture(chordae=True, options=options)
    geometry = original.definition
    seed = np.flatnonzero((geometry.radial_coordinates > 0) & (geometry.radial_coordinates < 1))[:1]
    corrected = prepare_generated_clearance_patch(
        geometry,
        seed_vertex_ids=seed,
        source_case_sha256="a" * 64,
        maximum_offset_m=0.00005,
        rationale="Synthetic bounded curved-column binding regression",
    )
    model = PassiveValveModel(corrected, options=options)
    rest = model.initial_state()
    torch.testing.assert_close(model.vertices(rest, source), model.reference, rtol=0, atol=1e-12)
    assert model.dofs == original.dofs
    torch.testing.assert_close(
        model.column_hinge_ids[model.attachment_ids],
        model.column_hinge_ids[model.attachment_parents],
    )
    q = source.new_tensor([0.1, 0.2, 0.08, -0.1])
    state = PassiveValveState(q, torch.zeros_like(q))
    axis = source.new_tensor([0.3, -0.2, 0.7])
    axis /= axis.norm()
    rotation = model._rotate(
        torch.eye(3, dtype=source.dtype), axis.expand(3, -1), source.new_full((3,), 0.7)
    )
    moved_source = source @ rotation + 0.001
    torch.testing.assert_close(
        model.vertices(state, moved_source),
        model.vertices(state, source) @ rotation + 0.001,
        atol=1e-12,
        rtol=1e-10,
    )
    torch.testing.assert_close(
        model.elastic_energy(state, moved_source),
        model.elastic_energy(state, source),
        atol=1e-12,
        rtol=1e-10,
    )
    _, report = model.advance(rest, 0.00025, source, 100.0)
    assert report["converged"]
    assert abs(report["energy_balance_error_j"]) < 1e-10
    # Curved binding requires its explicit declaration; the strict old inference
    # threshold is deliberately not weakened for an arbitrary perturbed mesh.
    provenance = dict(corrected.provenance)
    provenance.pop("material_column_hinge_vertex_ids")
    provenance.pop("material_column_mapping")
    without_binding = replace(corrected, provenance=provenance)
    with pytest.raises(ValueError, match="admissible material columns"):
        PassiveValveModel(without_binding, options=options)


def test_generated_chord_reference_compatibility_is_fixed_passive_and_explicit():
    from cardioforger.valves.passive_valves import prepare_reference_compatible_chords

    options = PassiveValveOptions(kinematics="unilateral_columns", newton_iterations=12)
    original, source = fixture(chordae=True, options=options)
    fingerprint = original.definition.fingerprint()
    moved = source.clone()
    moved[24:, 2] += 0.003
    designed = prepare_reference_compatible_chords(
        original.definition,
        [
            (source.numpy(), {"sample": "reference"}),
            (moved.numpy(), {"sample": "tensile support motion"}),
        ],
        options=options,
        rationale="Synthetic geometric-compatibility regression; no valve targets",
    )
    model = PassiveValveModel(designed, options=options)
    assert original.definition.fingerprint() == fingerprint
    assert "chord_rest_design" not in original.configuration_metadata
    assert "chord_rest_design" in model.configuration_metadata
    np.testing.assert_array_equal(designed.vertices_m, original.definition.vertices_m)
    np.testing.assert_array_equal(designed.chord_edges, original.definition.chord_edges)
    assert (model.chord_rest >= original.chord_rest).all()
    assert (model.chord_rest > original.chord_rest).any()
    torch.testing.assert_close(
        model.chord_stiffness,
        options.chord_young_modulus_pa * options.chord_cross_section_m2 / model.chord_rest,
    )
    metadata = designed.provenance["chord_reference_length_design"]
    assert len(metadata["support_samples"]) == 2
    assert all(len(x["source_position_sha256"]) == 64 for x in metadata["support_samples"])
    q = model.initial_state().q
    for points in (source, moved):
        vertices = model.vertices(model.initial_state(), points)
        length = (vertices[model.chords[:, 1]] - vertices[model.chords[:, 0]]).norm(dim=1)
        assert (length <= model.chord_rest + 1e-12).all()
    further = moved.clone()
    further[24:, 2] += 0.003
    vertices = model.vertices(model.initial_state(), further)
    length = (vertices[model.chords[:, 1]] - vertices[model.chords[:, 0]]).norm(dim=1)
    assert ((length - model.chord_rest).clamp_min(0) * model.chord_stiffness).max() > 0
    before = model.chord_rest.clone()
    state, report = model.advance(PassiveValveState(q, torch.zeros_like(q)), 0.00025, moved, 100.0)
    assert report["converged"] and abs(report["energy_balance_error_j"]) < 1e-10
    torch.testing.assert_close(model.chord_rest, before, rtol=0, atol=0)
    assert state.q.norm() > 0
    with pytest.raises(ValueError, match="slack differs"):
        PassiveValveModel(designed, options=replace(options, chord_slack_fraction=0.03))
    with pytest.raises(ValueError, match="unmodified"):
        prepare_reference_compatible_chords(
            designed, [], options=options, rationale="double preparation"
        )


def test_chord_reference_reader_rejects_malformed_and_stale_designs():
    from cardioforger.valves.passive_valves import prepare_reference_compatible_chords

    original, source = fixture(chordae=True)
    geometry = prepare_reference_compatible_chords(
        original.definition, [(source.numpy(), {})], rationale="Synthetic validation fixture"
    )
    for value in ([float("nan")] * len(original.chords), [-0.001] * len(original.chords), [0.01]):
        provenance = dict(geometry.provenance)
        provenance["chord_reference_lengths_m"] = value
        with pytest.raises(ValueError, match=r"rest lengths|JSON compliant"):
            PassiveValveModel(replace(geometry, provenance=provenance))
    provenance = dict(geometry.provenance)
    provenance["chord_reference_lengths_m"] = [
        x + 0.001 for x in provenance["chord_reference_lengths_m"]
    ]
    with pytest.raises(ValueError, match="declared fixed support-envelope"):
        PassiveValveModel(replace(geometry, provenance=provenance))
    provenance = dict(geometry.provenance)
    design = dict(provenance["chord_reference_length_design"])
    design["reference_chord_lengths_m"] = [0.0] * len(original.chords)
    provenance["chord_reference_length_design"] = design
    with pytest.raises(ValueError, match="ordered cable geometry"):
        PassiveValveModel(replace(geometry, provenance=provenance))


def test_external_v6_configuration_metadata_is_exactly_preserved():
    """Compare against archived pre-v7 checkpoint identity, not a rebuilt expectation."""
    from pathlib import Path

    from cardioforger.valves.valve_geometry import load_valve_geometry

    root = Path(os.environ.get("ECHO_VALVE_ACTUAL_FIXTURES", "/nonexistent"))
    archived = root / "one-beat-replay-v6/metrics.json"
    prepared = root / "prepared-v6"
    if not archived.is_file() or not (prepared / "valves.json").is_file():
        pytest.skip("Set ECHO_VALVE_ACTUAL_FIXTURES to archived pre-v7 identities")
    expected = json.loads(archived.read_text())["configuration"]["models"]
    options = PassiveValveOptions(
        **json.loads((prepared / "valves.json").read_text())["mechanical_options"]
    )
    for name, old_metadata in zip(("mitral", "tricuspid", "aortic"), expected, strict=True):
        model = PassiveValveModel(load_valve_geometry(prepared / f"{name}.npz"), options=options)
        assert model.configuration_metadata == old_metadata
        assert "chord_rest_design" not in model.configuration_metadata


def test_chord_reference_preparation_rejects_missing_chords_or_support_identity():
    from cardioforger.valves.passive_valves import prepare_reference_compatible_chords

    aortic, source = fixture("aortic")
    with pytest.raises(ValueError, match="generated chordal"):
        prepare_reference_compatible_chords(
            aortic.definition, [(source.numpy(), {})], rationale="No cables"
        )
    mitral, source = fixture(chordae=True)
    with pytest.raises(ValueError, match="At least one"):
        prepare_reference_compatible_chords(mitral.definition, [], rationale="Missing supports")
    with pytest.raises(ValueError, match="float64 source identity"):
        prepare_reference_compatible_chords(
            mitral.definition,
            [(source.numpy().astype(np.float32), {})],
            rationale="Lost source precision",
        )


def _shared_seam_fixture(name, options):
    _, source = fixture(name, chordae=name == "mitral")
    geometry = prepare_template_valve(
        name,
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=8,
        chord_root_source_ids=np.array([24, 25]) if name == "mitral" else None,
    )
    return PassiveValveModel(geometry, options=options), source


@pytest.mark.parametrize(
    "name,kinematics",
    [
        ("aortic", "unilateral_rotated_columns_circumferential_shared_seam"),
        ("mitral", "unilateral_rotated_columns_enriched_shared_seam"),
    ],
)
def test_shared_seam_is_an_independent_passive_mode_with_closed_contact_and_rigid_objectivity(
    name, kinematics
):
    from cardioforger.valves.coarse_valve_hydraulics import projected_valve_aperture

    options = PassiveValveOptions(kinematics=kinematics)
    model, source = _shared_seam_fixture(name, options)
    assert model.dofs == model.leaflet_count * model.coordinates_per_leaflet + 1
    assert not model.opening_coordinates[-1]
    assert torch.linalg.eigvalsh(model.mass).min() > 0
    state = model.initial_state()
    state.q[-1] = 0.2
    points = model.vertices(state, source)
    context = model._context(source)
    gaps = model._coaptation_gaps(points, context)
    torch.testing.assert_close(gaps, torch.zeros_like(gaps), rtol=0, atol=1e-14)
    assert projected_valve_aperture(model, state, source)["geometric_aperture_m2"] < 1e-16
    torch.testing.assert_close(
        points[model.fixed_ids], model.reference[model.fixed_ids], rtol=0, atol=1e-14
    )
    pressure_force = torch.func.grad(lambda q: model._pressure_displacement(q, context))(state.q)
    assert pressure_force[-1] > 0
    axis = source.new_tensor([0.3, -0.2, 0.7])
    axis /= axis.norm()
    rotation = model._rotate(
        torch.eye(3, dtype=source.dtype), axis.expand(3, -1), source.new_full((3,), 0.7)
    )
    translation = source.new_tensor([0.04, -0.02, 0.01])
    moved = source @ rotation + translation
    torch.testing.assert_close(
        model.vertices(state, moved), points @ rotation + translation, rtol=1e-11, atol=1e-12
    )
    torch.testing.assert_close(
        model.elastic_energy(state, moved),
        model.elastic_energy(state, source),
        rtol=1e-9,
        atol=1e-12,
    )


def test_shared_mitral_seam_motion_recruits_fixed_material_chordae():
    options = PassiveValveOptions(kinematics="unilateral_rotated_columns_enriched_shared_seam")
    model, source = _shared_seam_fixture("mitral", options)
    state = model.initial_state()
    state.q[-1] = -0.5
    points = model.vertices(state, source)
    lengths = (points[model.chords[:, 1]] - points[model.chords[:, 0]]).norm(dim=1)
    assert (lengths - model.chord_rest).max() > 0
    baseline = model.chord_rest.clone()
    q = state.q.clone()
    model.elastic_energy(state, source)
    torch.testing.assert_close(model.chord_rest, baseline, rtol=0, atol=0)
    torch.testing.assert_close(state.q, q, rtol=0, atol=0)
    assert "shared_seam_motion" in model.configuration_metadata


def test_shared_seam_force_tangent_and_actual_discrete_work():
    options = PassiveValveOptions(kinematics="unilateral_rotated_columns_enriched_shared_seam")
    model, source = _shared_seam_fixture("mitral", options)
    context = model._context(source)
    q = source.new_full((model.dofs,), 0.03)
    q[model.opening_coordinates] = 0.08
    q[-1] = -0.04
    direction = torch.zeros_like(q)
    direction[-1] = 0.7
    direction[1] = 0.2

    def potential(value):
        return model._elastic(value, context) - 1000 * model._pressure_displacement(value, context)

    gradient = torch.func.grad(potential)
    tangent = torch.func.hessian(potential)(q) @ direction
    eps = 1e-6
    finite = (gradient(q + eps * direction) - gradient(q - eps * direction)) / (2 * eps)
    torch.testing.assert_close(tangent, finite, rtol=1e-5, atol=1e-9)
    old = model.initial_state()
    state, report = model.advance(old, 0.00025, source, 1000.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert abs(report["energy_balance_error_j"]) < 1e-10
    assert state.q[-1] != 0
    torch.testing.assert_close(old.q, torch.zeros_like(old.q), rtol=0, atol=0)


def _preparation_stage(model, source, load):
    """Context, potential, force and tie-band magnitude of one preparation stage."""
    context = model._context(source)

    def potential(value):
        return model._elastic(value, context) - load * model._pressure_displacement(value, context)

    def magnitude(value):
        return (
            model._elastic(value, context).abs()
            + (load * model._pressure_displacement(value, context)).abs()
        )

    return context, potential, torch.func.grad(potential), magnitude


def test_equilibrium_step_survives_energy_evaluation_noise_at_the_acceptance_limit():
    """The last Newton step of a stage has an energy decrease f^2 / 2k near the evaluation noise
    of the closed-valve potential (a difference of two mJ terms, noise std 7.7e-17 J on the real
    valves) when f is of the order of the acceptance limit 1e-10 N m. With the former tie band
    (64 eps |E_net|) the full step was rejected for some noise realisations and the stage stalled
    at f = 1-3e-10 N m; the band of 256 eps (|E_elastic| + |W_load|) accepts it. The injected
    noise (amplitude 4e-16 J, std 2.8e-16) is 3.6 times the measured one, so that the former band
    fails within these 24 realisations (13 of 40 in a probe); the new band holds 40 of 40."""
    model, source = fixture("aortic", options=PassiveValveOptions(kinematics="unilateral_columns"))
    load = -9865.8
    solution, report = model.initialize_equilibrium(
        source, load, iterations_per_stage=32, stop_when_converged=True
    )
    assert bool(report["converged"])
    context, potential, gradient, magnitude = _preparation_stage(model, source, load)
    eye = torch.eye(model.dofs, dtype=model.dtype)
    tolerance = model.options.absolute_tolerance_nm
    free = ~model.opening_coordinates
    start = solution.q.clone()
    start[free] += 1.3e-6  # force of about 2e-10 N m on the free coordinates (k ~ 2e-4 N m)
    start_force = model._constraint_residual(start, gradient(start), torch.ones_like(start)).norm()
    assert 1.5e-10 < float(start_force) < 5e-10
    original = model._elastic
    rejected = 0
    for realisation in range(24):
        phase = 1.0e12 + 7.31 * realisation

        def noisy(q, ctx, phase=phase):
            noise = 4e-16 * torch.sin(q.detach().abs().sum() * phase)
            return original(q, ctx) + noise

        model._elastic = noisy
        try:
            result = model._equilibrium_iteration(
                start.clone(),
                torch.ones((), dtype=torch.bool),
                context,
                potential,
                gradient,
                eye,
                energy_magnitude=magnitude,
            )
        finally:
            model._elastic = original
        after = model._constraint_residual(result[0], gradient(result[0]), torch.ones_like(start))
        rejected += int(after.norm() > tolerance)
    assert rejected == 0


def test_equilibrium_tie_band_is_the_declared_multiple_of_the_term_magnitudes():
    from cardioforger.valves import passive_valves

    model, source = fixture("aortic", options=PassiveValveOptions(kinematics="unilateral_columns"))
    context, _, _, magnitude = _preparation_stage(model, source, -9865.8)
    q = model.initial_state().q + 0.1
    expected = float(
        model._elastic(q, context).abs()
        + (-9865.8 * model._pressure_displacement(q, context)).abs()
    )
    assert float(magnitude(q)) == pytest.approx(expected, rel=1e-14)
    assert passive_valves.ENERGY_TIE_BAND == 256
    # the band exceeds the noise measured on closed valves (7.7e-17 J on a sum of 7 mJ) by 5x
    assert 256 * torch.finfo(torch.float64).eps * 7e-3 > 5 * 7.7e-17 * 0.99


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1: the energy evaluation noise is a CUDA effect",
)
@pytest.mark.parametrize("relative", [1e-15, 1e-13, 1e-11, 1e-9])
def test_aortic_initialization_does_not_stall_under_input_perturbations_on_cuda(relative):
    # A guard on the real evaluation noise. The small fixture does not reproduce the former stall
    # by itself (the former source also passes it); the discriminating tests are the two above.
    model, source = fixture(
        "aortic", options=PassiveValveOptions(kinematics="unilateral_columns"), device="cuda:0"
    )
    options = {"iterations_per_stage": 32, "stop_when_converged": True, "record_continuation": True}
    reference, base = model.initialize_equilibrium(source, -9865.8, **options)
    assert bool(base["converged"])
    generator = torch.Generator().manual_seed(7)
    for _ in range(12):
        noise = torch.randn(source.shape, generator=generator, dtype=torch.float64)
        state, report = model.initialize_equilibrium(
            source * (1 + relative * noise.to(source.device)), -9865.8, **options
        )
        assert bool(report["converged"])
        assert int(report["continuation_iteration_counts"].max()) < 32  # zero stalled stages
        assert float(report["continuation_force_residuals_nm"].max()) <= 1e-10
        # same state to the solver tolerance (1e-10 N m over the smallest stiffness 2e-4 N m)
        assert float((state.q - reference.q).abs().max()) < 2e-6


def test_initialization_record_carries_stage_residuals_margins_and_the_refusal_numbers(tmp_path):
    from types import SimpleNamespace

    from cardioforger.cli import _write_passive_valve_initialization
    from cardioforger.valves.valve_system import PassiveValveSystem

    model, source = fixture("aortic", options=PassiveValveOptions(kinematics="unilateral_columns"))
    reports = [
        model.initialize_equilibrium(
            source,
            -9865.8,
            iterations_per_stage=32,
            stop_when_converged=True,
            record_continuation=True,
        )[1]
        for _ in range(3)
    ]
    system = SimpleNamespace(models=[model] * 3)
    record = PassiveValveSystem._initialization_record(system, reports, [True, True, False])
    assert record["schema"] == "passive-valve-initialization-v1"
    assert list(record["valves"]) == ["mitral", "tricuspid", "aortic"]
    aortic = record["valves"]["aortic"]
    assert aortic["accepted"] is False and record["valves"]["mitral"]["accepted"] is True
    assert len(aortic["stage_force_residuals_nm"]) == 17 == len(aortic["stage_iteration_counts"])
    assert aortic["tolerance_nm"] == 1e-10 and aortic["iterations_per_stage_cap"] == 32
    assert aortic["maximum_stage_margin"] == pytest.approx(
        max(aortic["stage_force_residuals_nm"]) / 1e-10
    )
    assert aortic["final_margin"] <= 1 and aortic["stages_at_cap"] == []
    system.initialization_record = record
    summary = PassiveValveSystem._initialization_summary(system)
    assert "aortic: REJECTED" in summary and "mitral: ok" in summary
    heart = SimpleNamespace(passive_valves=system)
    _write_passive_valve_initialization(tmp_path / "seed", heart)
    assert (
        json.loads((tmp_path / "seed" / "passive-valve-initialization.json").read_text()) == record
    )
