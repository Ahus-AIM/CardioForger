"""Physical force, tangent and objectivity checks for opt-in prescribed-wall contact."""

from dataclasses import replace

import numpy as np
import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.leaflet_wall_contact import (
    LeafletWallContact,
    _closest_on_triangles,
    prepare_leaflet_wall_contact,
)


def contact_fixture():
    model, source = fixture("aortic")
    n = len(source)
    floor = np.array(
        [[-0.1, -0.1, -0.0003], [0.1, -0.1, -0.0003], [0.1, 0.1, -0.0003], [-0.1, 0.1, -0.0003]]
    )
    nodes = np.concatenate((source.numpy(), floor))
    faces = np.array([[n, n + 2, n + 1], [n, n + 3, n + 2]])  # outward from upper lumen: downward
    g = replace(model.definition, reference_source_nodes_m=nodes)
    g = prepare_leaflet_wall_contact(g, faces, rationale="Exact oriented plane contact oracle")
    contact = LeafletWallContact(g, young_modulus_pa=2e6, device="cpu", dtype=torch.float64)
    positions = torch.tensor(g.vertices_m)
    positions[:, 2] = 0
    return g, contact, positions, torch.tensor(nodes)


def test_contact_has_analytic_plane_force_tangent_and_no_distant_attraction():
    _, contact, points, source = contact_fixture()
    direction = torch.zeros_like(points)
    direction[:, 2] = 1

    def energy(z):
        return contact.energy(points + z * direction, source)

    zero = points.new_zeros(())
    gap = 0.0003
    overlap = contact.onset - gap
    stiffness = contact.stiffness_per_area * contact.weights.sum()
    torch.testing.assert_close(energy(zero), 0.5 * stiffness * overlap**2)
    torch.testing.assert_close(torch.func.grad(energy)(zero), -stiffness * overlap)
    torch.testing.assert_close(torch.func.hessian(energy)(zero), stiffness)
    assert energy(zero + 0.002) == 0
    assert torch.func.grad(energy)(zero + 0.002) == 0
    assert energy(zero - 0.001) > energy(zero)


def test_closest_triangle_branches_include_edges_and_vertices():
    triangle = torch.tensor([[[0.0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=torch.float64)
    points = torch.tensor([[0.2, 0.3, 2], [-1, 0.3, 1], [2, 2, 0]], dtype=torch.float64)
    expected = torch.tensor([[0.2, 0.3, 0], [0, 0.3, 0], [0.5, 0.5, 0]], dtype=torch.float64)
    torch.testing.assert_close(_closest_on_triangles(points, triangle), expected)


def test_contact_design_rejects_stale_source_wall_identity():
    geometry, _, _, _ = contact_fixture()
    stale = geometry.reference_source_nodes_m.copy()
    stale[0, 0] += 1e-6
    with pytest.raises(ValueError, match="immutable"):
        LeafletWallContact(
            replace(geometry, reference_source_nodes_m=stale),
            young_modulus_pa=2e6,
            device="cpu",
            dtype=torch.float64,
        )


def test_wall_contact_is_included_in_model_energy_with_distinct_identity():
    from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions

    geometry, contact, _, source = contact_fixture()
    options = PassiveValveOptions(young_modulus_pa=2e6)
    model = PassiveValveModel(geometry, options=options)
    rest = model.initial_state()
    context = model._context(source)
    vertices = model._vertices(rest.q, context)
    contact_energy = contact.energy(vertices, source)
    torch.testing.assert_close(
        model._elastic(rest.q, context) - model._elastic(rest.q, context, include_wall=False),
        contact_energy,
    )
    assert "leaflet_wall_contact" in model.configuration_metadata
    assert len(context) == 6
    # Material damping excludes the unrelated stiffness of the wall cushion.
    plain = replace(
        geometry,
        provenance={k: v for k, v in geometry.provenance.items() if k != "leaflet_wall_contact"},
    )
    control = PassiveValveModel(plain, options=options)
    torch.testing.assert_close(model.damping, control.damping, rtol=0, atol=0)


def test_cuda_wall_contact_matches_plane_force_tangent_oracle():
    import os

    if os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1":
        pytest.skip("Set ECHO_VALVE_CUDA_TESTS=1 for the explicit CUDA wall-contact oracle")
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA contact qualification requested but CUDA is unavailable")
    geometry, cpu, points, source = contact_fixture()
    gpu = LeafletWallContact(geometry, young_modulus_pa=2e6, device="cuda:0", dtype=torch.float64)

    def evaluate(contact, points, source):
        direction = torch.zeros_like(points)
        direction[:, 2] = 1

        def energy(z):
            return contact.energy(points + z * direction, source)

        zero = points.new_zeros(())
        return torch.stack(
            (energy(zero), torch.func.grad(energy)(zero), torch.func.hessian(energy)(zero))
        )

    torch.testing.assert_close(
        evaluate(gpu, points.cuda(0), source.cuda(0)).cpu(),
        evaluate(cpu, points, source),
        rtol=1e-11,
        atol=1e-12,
    )


def test_sharp_edge_uses_both_oriented_faces_to_classify_outside():
    geometry, _, points, source = contact_fixture()
    n = len(source) - 4
    source[-4:] = torch.tensor(
        [[0, 0, -0.1], [0, 0, 0.1], [0.2, 0, 0], [0.1, 0.1 * np.sqrt(3), 0]], dtype=torch.float64
    )
    plain = replace(
        geometry,
        reference_source_nodes_m=source.numpy(),
        provenance={k: v for k, v in geometry.provenance.items() if k != "leaflet_wall_contact"},
    )
    faces = np.array([[n, n + 2, n + 1], [n, n + 1, n + 3]])
    changed = prepare_leaflet_wall_contact(plain, faces, rationale="Sharp convex wedge sign oracle")
    contact = LeafletWallContact(changed, young_modulus_pa=2e6, device="cpu", dtype=torch.float64)
    # Closest point lies on the shared edge. The first face normal alone calls
    # this point inside; the complete oriented wedge correctly calls it outside.
    points[:] = points.new_tensor([-0.01, 0.001, 0])
    clearance = contact.clearance(points, source)
    torch.testing.assert_close(clearance, torch.full_like(clearance, -np.hypot(0.01, 0.001)))


def test_positive_contact_rule_integrates_reference_triangle_cubics():
    from math import factorial

    from cardioforger.valves.leaflet_wall_contact import (
        _BARYCENTRIC,
        _QUADRATURE_WEIGHTS,
    )

    assert np.all(_QUADRATURE_WEIGHTS > 0)
    x, y = _BARYCENTRIC[:, 1], _BARYCENTRIC[:, 2]
    for i in range(4):
        for j in range(4 - i):
            expected = 2 * factorial(i) * factorial(j) / factorial(i + j + 2)
            assert np.dot(_QUADRATURE_WEIGHTS, x**i * y**j) == pytest.approx(expected, abs=1e-15)


def test_wall_penalty_trials_are_not_inconsistently_clipped_at_a_hard_wall():
    from cardioforger.valves.passive_valves import PassiveValveModel

    geometry, _, _, source = contact_fixture()
    model = PassiveValveModel(geometry)
    q = model.initial_state().q
    q[1::2] = -20
    context = model._context(source)
    points = model._vertices(q, context)
    assert model.wall_contact.clearance(points, source).min() < 0
    assert model._domain(points, context)[0]  # Self-injective search trial only.
    assert torch.isfinite(model._elastic(q, context))
    assert model.wall_contact.energy(points, source) > 0
    assert torch.isfinite(torch.func.grad(lambda x: model._elastic(x, context))(q)).all()


@pytest.mark.parametrize("backend", ["reference", "cuda"])
def test_cuda_graph_wall_contact_matches_eager_with_moving_wall(backend):
    import os

    from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions
    from cardioforger.valves.valve_graph import PassiveValveGraphRunner

    if os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1":
        pytest.skip("Set ECHO_VALVE_CUDA_TESTS=1 for explicit contact graph qualification")
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA is unavailable")
    geometry, _, _, source = contact_fixture()
    model = PassiveValveModel(
        geometry,
        device="cuda:0",
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns"),
        wall_search_backend=backend,
    )
    pose = source.cuda(0)
    eager, graphed = model.initial_state(), model.initial_state()
    runner = PassiveValveGraphRunner([model], 0.001, source_position=pose)
    for step, pressure in enumerate((1000.0, -1000.0)):
        moving = pose.clone()
        moving[-4:, 2] += step * 2e-5
        load = moving.new_tensor([pressure])
        eager, reference = model.advance(eager, 0.001, moving, load[0])
        states, reports = runner.advance([graphed], 0.001, moving, load)
        graphed = states[0]
        torch.testing.assert_close(graphed.q, eager.q, rtol=1e-10, atol=1e-11)
        torch.testing.assert_close(graphed.velocity, eager.velocity, rtol=1e-9, atol=1e-8)
        for key in ("finite", "converged", "wall_contact_admissible"):
            torch.testing.assert_close(reports[0][key], reference[key])
        torch.testing.assert_close(
            reports[0]["wall_contact_energy_j"],
            reference["wall_contact_energy_j"],
            rtol=1e-10,
            atol=1e-13,
        )


def test_invalid_moving_wall_cannot_be_hidden_by_nearest_face_selection():
    _, contact, points, source = contact_fixture()
    broken = source.clone()
    broken[-1, 0] = torch.nan
    assert torch.isnan(contact.energy(points, broken))
    collapsed = source.clone()
    collapsed[-1] = collapsed[-2]
    assert torch.isnan(contact.energy(points, collapsed))
