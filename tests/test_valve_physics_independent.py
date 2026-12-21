"""Independent physical invariants for the optional passive structural valves."""

import pytest
import torch

from cardioforger.mechanics.activation import Land17, Land17State


def test_all_four_valve_materials_remain_electromechanically_passive():
    """Even populated crossbridge histories cannot create valve muscle force."""
    model = Land17([31, 34, 35, 36, 37], device="cpu")
    values = model.initial_state().values.clone()
    values[:, :7] = torch.tensor([0.05, 0.15, 0.15, 0.5, 0.2, 0.05, 0.01])
    state = Land17State(values)
    snapshot = values.clone()
    stretch = torch.full((5,), 1.08, dtype=torch.float64)
    calcium = torch.full_like(stretch, 0.0005)
    _, tension, derivative = model.evaluate_with_derivative(state, 0.001, stretch, calcium)
    assert tension[0] > 0, "Myocardium control must exercise a force-producing history"
    assert torch.equal(tension[1:], torch.zeros(4, dtype=torch.float64))
    assert torch.equal(derivative[1:], torch.zeros(4, dtype=torch.float64))
    assert not model.active[1:].any()
    assert torch.equal(state.values, snapshot)


def _prepared_valve(*, options=None, name="mitral"):
    import numpy as np

    from cardioforger.valves.passive_valves import PassiveValveModel
    from cardioforger.valves.valve_geometry import prepare_template_valve

    angles = np.arange(12) * (2 * np.pi / 12)
    ring = np.column_stack((0.012 * np.cos(angles), 0.012 * np.sin(angles), angles * 0))
    source = np.vstack((ring, [[-0.004, 0, 0.016], [0.004, 0, 0.016], [0, 0.004, 0.016]]))
    geometry = prepare_template_valve(
        name,
        source,
        np.arange(12),
        [0, 0, 1],
        radial_rows=2,
        segments_per_leaflet=4,
        chord_root_source_ids=(
            None if name == "aortic" else np.arange(12, 15 if name == "tricuspid" else 14)
        ),
    )
    model = PassiveValveModel(geometry, options=options)
    return model, torch.tensor(source, dtype=torch.float64)


@pytest.mark.parametrize("name", ["mitral", "tricuspid", "aortic"])
def test_pressure_virtual_work_matches_independent_nodal_traction_finite_difference(name):
    """Pressure in Pa times reference face area gives nodal forces in newtons."""
    from cardioforger.valves.passive_valves import PassiveValveState

    model, source = _prepared_valve(name=name)
    q = torch.linspace(-0.08, 0.12, model.dofs, dtype=torch.float64)
    direction = torch.linspace(-0.5, 0.7, model.dofs, dtype=torch.float64)
    context = model._context(source)
    triangles = torch.tensor(model.definition.triangles.copy())
    reference = torch.tensor(model.definition.vertices_m.copy())
    reference_faces = reference[triangles]
    area = (
        torch.linalg.cross(
            reference_faces[:, 1] - reference_faces[:, 0],
            reference_faces[:, 2] - reference_faces[:, 0],
        ).norm(dim=1)
        / 2
    )
    pressure_pa = 1347.0
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)
    nodal_force = torch.zeros_like(reference)
    face_load = pressure_pa * area[:, None] * normal[None] / 3
    for corner in range(3):
        nodal_force.index_add_(0, triangles[:, corner], face_load)
    eps = 1e-6
    velocity = torch.zeros_like(q)
    plus = model.vertices(PassiveValveState(q + eps * direction, velocity), source)
    minus = model.vertices(PassiveValveState(q - eps * direction, velocity), source)
    expected_work_derivative = (nodal_force * (plus - minus)).sum() / (2 * eps)
    pressure_gradient = pressure_pa * torch.func.grad(model._pressure_displacement)(q, context)
    torch.testing.assert_close(
        pressure_gradient @ direction, expected_work_derivative, rtol=2e-8, atol=1e-11
    )
    assert abs(expected_work_derivative) > 1e-6


def test_prescribed_source_rigid_motion_cannot_change_passive_shape_or_strain():
    """Generated saddle offsets must rotate with their source supports."""
    from cardioforger.valves.passive_valves import PassiveValveState

    model, source = _prepared_valve()
    state = PassiveValveState(
        torch.tensor([0.11, 0.02, -0.07, 0.04], dtype=torch.float64),
        torch.zeros(4, dtype=torch.float64),
    )
    angle = torch.tensor(0.6, dtype=torch.float64)
    cosine, sine = angle.cos(), angle.sin()
    rotation = torch.tensor([[1, 0, 0], [0, cosine, -sine], [0, sine, cosine]], dtype=torch.float64)
    translation = torch.tensor([0.02, -0.03, 0.04], dtype=torch.float64)
    moved_source = source @ rotation.T + translation
    expected = model.vertices(state, source) @ rotation.T + translation
    actual = model.vertices(state, moved_source)
    torch.testing.assert_close(actual, expected, rtol=1e-10, atol=1e-11)
    torch.testing.assert_close(
        model.elastic_energy(state, moved_source),
        model.elastic_energy(state, source),
        rtol=1e-10,
        atol=1e-13,
    )


def test_chords_are_slack_in_compression_and_store_only_tensile_energy():
    """Move prescribed roots along chords; subtract unchanged shell energy."""
    from cardioforger.valves.passive_valves import PassiveValveOptions

    model, source = _prepared_valve(options=PassiveValveOptions(chord_slack_fraction=0.0))
    old = model.initial_state()
    reference_vertices = model.vertices(old, source)
    root_nodes = torch.tensor(model.definition.roots.source_node_ids[:, 0].copy())
    root_vertices = model.definition.roots.vertex_ids
    attachments = []
    for root_vertex in root_vertices:
        attached = model.chords[model.chords[:, 1] == int(root_vertex), 0]
        attachments.append(reference_vertices[attached].mean(0))
    attachments = torch.stack(attachments)
    root_reference = source[root_nodes]
    shortened = source.clone()
    shortened[root_nodes] = root_reference + 0.2 * (attachments - root_reference)
    lengthened = source.clone()
    lengthened[root_nodes] = root_reference + 0.2 * (root_reference - attachments)
    # Isolate chord work by changing only its stiffness; shell geometry is identical.
    other, _ = _prepared_valve(
        options=PassiveValveOptions(chord_slack_fraction=0.0, chord_young_modulus_pa=40.0e6)
    )
    compressed_difference = other.elastic_energy(old, shortened) - model.elastic_energy(
        old, shortened
    )
    tensile_difference = other.elastic_energy(old, lengthened) - model.elastic_energy(
        old, lengthened
    )
    torch.testing.assert_close(
        compressed_difference, torch.zeros((), dtype=torch.float64), atol=1e-14, rtol=0
    )
    assert tensile_difference > 1e-7


def test_leaflet_update_reports_failure_instead_of_silently_claiming_convergence():
    from cardioforger.valves.passive_valves import PassiveValveOptions

    model, source = _prepared_valve(
        options=PassiveValveOptions(
            newton_iterations=1, relative_tolerance=1e-12, absolute_tolerance_nm=1e-16
        )
    )
    old = model.initial_state()
    q_before, velocity_before = old.q.clone(), old.velocity.clone()
    _, diagnostics = model.advance(old, 0.001, source, 1e7)
    assert not diagnostics["converged"], "An intentionally insufficient solve must be rejected"
    assert diagnostics["residual"] > model.options.relative_tolerance
    assert torch.equal(old.q, q_before)
    assert torch.equal(old.velocity, velocity_before)


def test_passive_leaflet_transient_approaches_finer_timestep_reference():
    from cardioforger.valves.passive_valves import PassiveValveOptions, PassiveValveState

    outputs = []
    for internal_dt in (0.001, 0.0005, 0.00025, 0.000125):
        model, source = _prepared_valve(
            options=PassiveValveOptions(
                kinematics="unilateral_columns",
                max_internal_dt_s=internal_dt,
                newton_iterations=12,
                relative_tolerance=1e-9,
                absolute_tolerance_nm=1e-12,
            )
        )
        state = PassiveValveState(
            torch.tensor([0.015, 0.005, 0.01, 0.003], dtype=torch.float64),
            torch.zeros(4, dtype=torch.float64),
        )
        result, diagnostics = model.advance(state, 0.001, source, 100.0)
        assert diagnostics["finite"] and diagnostics["converged"]
        assert diagnostics["damping_loss_j"] >= 0
        assert abs(diagnostics["energy_balance_error_j"]) < 1e-10
        outputs.append(model.vertices(result, source))
    coarse_error = (outputs[0] - outputs[-1]).norm()
    fine_error = (outputs[2] - outputs[-1]).norm()
    assert coarse_error > 1e-9, "Refinement test must exercise a resolved transient"
    assert fine_error < 0.6 * coarse_error


def test_structural_system_rejects_a_failed_local_solve_before_publication():
    """A finite candidate is insufficient when its actual Newton solve fails."""
    from types import SimpleNamespace

    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_system import PassiveValveSystem

    model, source = _prepared_valve(
        options=PassiveValveOptions(
            newton_iterations=1, relative_tolerance=1e-12, absolute_tolerance_nm=1e-16
        )
    )
    system = PassiveValveSystem.__new__(PassiveValveSystem)
    system.models = [model, model, model]
    system.last_diagnostics = None
    system.backend = "eager"
    system.pressure_differences = lambda *_: torch.full((3,), 1e7, dtype=torch.float64)
    state = SimpleNamespace(mechanics=SimpleNamespace(position=source))
    old = tuple(model.initial_state() for _ in range(3))
    with pytest.raises(RuntimeError, match="mechanical step rejected"):
        system.advance(old, state, None, 0.001)
    assert system.last_diagnostics is None
    for accepted in old:
        assert torch.count_nonzero(accepted.q) == 0
        assert torch.count_nonzero(accepted.velocity) == 0


def test_leaflet_checkpoint_restoration_cannot_swap_position_and_velocity():
    from cardioforger.valves.passive_valves import PassiveValveState

    q = torch.tensor([0.1, 0.2], dtype=torch.float64)
    velocity = torch.tensor([7.0, -3.0], dtype=torch.float64)
    restored = PassiveValveState.from_state_dict({"velocity": velocity, "q": q})
    assert torch.equal(restored.q, q)
    assert torch.equal(restored.velocity, velocity)
