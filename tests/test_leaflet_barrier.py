"""Multi-facet barrier: analytic planes/corners, work, overflow and CUDA parity."""

import os
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.leaflet_bending import prepare_leaflet_bending
from cardioforger.valves.leaflet_wall_contact import (
    _BARYCENTRIC,
    LeafletWallContact,
    prepare_leaflet_wall_contact,
)
from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions


def barrier_fixture(
    name="aortic",
    *,
    corner=False,
    capacity=16,
    gap=0.0003,
    law="multifacet_barrier",
    thickness_barrier_range=0.1,
):
    base, source = fixture(name, chordae=name == "mitral")
    geometry = base.definition
    n = len(source)
    radial = geometry.radial_coordinates[geometry.triangles] @ _BARYCENTRIC.T
    samples = np.einsum("qv,fvj->fqj", _BARYCENTRIC, geometry.vertices_m[geometry.triangles])
    height = samples[..., 2][radial > 0.1].min() - gap
    wall = np.array([[-1.0, -1, height], [0, 2, height], [2, -1, height]])
    faces = np.array([[n, n + 1, n + 2]])
    if corner:
        wall = np.array([[0.0, -1, -1], [0, 1, -1], [0, 0, 2], [-1, 0, -1], [1, 0, -1], [0, 0, 2]])
        faces = np.array([[n, n + 2, n + 1], [n + 3, n + 4, n + 5]])
    nodes = np.concatenate((source.numpy(), wall))
    geometry = replace(geometry, reference_source_nodes_m=nodes)
    geometry = prepare_leaflet_wall_contact(
        geometry,
        faces,
        law=law,
        rationale="Analytic plane/corner barrier oracle",
        thickness_barrier_range=thickness_barrier_range,
    )
    contact = LeafletWallContact(
        geometry, young_modulus_pa=2e6, device="cpu", dtype=torch.float64, pair_capacity=capacity
    )
    points = torch.tensor(geometry.vertices_m.copy())
    if not corner:
        points[:, 2] = height + gap
    return geometry, contact, points, torch.tensor(nodes)


def analytic_barrier(d, onset, stiffness):
    u = d - onset
    value = -0.5 * stiffness * u.square() * (d / onset).log()
    first = -0.5 * stiffness * (2 * u * (d / onset).log() + u.square() / d)
    second = -0.5 * stiffness * (2 * (d / onset).log() + 4 * u / d - u.square() / d.square())
    return value, first, second


def test_single_plane_barrier_matches_analytic_force_tangent_and_c2_activation():
    _, contact, points, source = barrier_fixture()
    direction = torch.zeros_like(points)
    direction[:, 2] = 1

    def energy(z):
        return contact.energy(points + z * direction, source)

    zero = points.new_zeros(())
    expected = analytic_barrier(
        zero + 0.0003, contact.onset, contact.stiffness_per_area * contact.weights.sum()
    )
    for actual, target in zip(
        (energy(zero), torch.func.grad(energy)(zero), torch.func.hessian(energy)(zero)),
        expected,
        strict=True,
    ):
        torch.testing.assert_close(actual, target, atol=1e-12, rtol=1e-11)
    for distance in (contact.onset, 2 * contact.onset):
        value = zero + distance - 0.0003
        assert abs(float(energy(value))) < 1e-20
        assert abs(float(torch.func.grad(energy)(value))) < 1e-12
        assert abs(float(torch.func.hessian(energy)(value))) < 1e-7
    assert torch.isinf(energy(zero - 0.0004))
    assert torch.isfinite(torch.func.grad(energy)(zero - 0.0004))


def test_corner_has_both_smooth_contact_reactions_and_balances_applied_load():
    _, contact, points, source = barrier_fixture(corner=True)
    p = points.new_tensor([0.0003, 0.0003, 0.0])

    def energy(position, support=source):
        return contact.energy(position.expand_as(points), support)

    stiffness = contact.stiffness_per_area * contact.weights.sum()
    value, first, second = analytic_barrier(p[0], contact.onset, stiffness)
    torch.testing.assert_close(energy(p), 2 * value)
    torch.testing.assert_close(torch.func.grad(energy)(p), torch.stack((first, first, first * 0)))
    torch.testing.assert_close(
        torch.func.hessian(energy)(p), torch.diag(torch.stack((second, second, second * 0)))
    )
    for shift in (-1e-9, 0.0, 1e-9):
        moved = p + points.new_tensor([shift, -shift, 0])
        targets = [analytic_barrier(moved[i], contact.onset, stiffness)[1] for i in (0, 1)]
        torch.testing.assert_close(
            torch.func.grad(energy)(moved), torch.stack((*targets, first * 0))
        )

    def balanced(position):
        return energy(position) - first * (position[0] + position[1])

    assert torch.func.grad(balanced)(p).norm() < 1e-9
    point_gradient, support_gradient = torch.func.grad(energy, argnums=(0, 1))(p, source)
    torch.testing.assert_close(
        point_gradient + support_gradient.sum(0), torch.zeros_like(p), atol=1e-9, rtol=0
    )
    rotation = p.new_tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
    translation = p.new_tensor([0.12, -0.05, 0.008])
    torch.testing.assert_close(
        energy(p @ rotation + translation, source @ rotation + translation),
        energy(p),
        atol=1e-12,
        rtol=1e-11,
    )


def test_pair_capacity_overflow_rejects_instead_of_truncating_contact_energy():
    _, contact, points, source = barrier_fixture(corner=True, capacity=1)
    points = points.new_tensor([0.0003, 0.0003, 0.0]).expand_as(points)
    assert not contact.barrier_domain(points, source)
    assert torch.isinf(contact.energy(points, source))


@pytest.mark.parametrize("fraction", [0.025, 0.05, 0.1])
def test_thickness_barrier_uses_actual_skin_gap_with_analytic_force_and_tangent(fraction):
    base, _ = fixture("aortic")
    gap = base.definition.thickness_m * (0.5 + 0.5 * fraction)
    _, contact, points, source = barrier_fixture(
        gap=gap, law="sampled_thickness_barrier", thickness_barrier_range=fraction
    )
    direction = torch.zeros_like(points)
    direction[:, 2] = 1
    zero = points.new_zeros(())

    def energy(offset):
        return contact.energy(points + offset * direction, source)

    assert contact.onset == contact.thickness * fraction
    skin_gap = zero + gap - 0.5 * contact.thickness
    expected = analytic_barrier(
        skin_gap, contact.onset, contact.stiffness_per_area * contact.weights.sum() / 6
    )
    for actual, target in zip(
        (energy(zero), torch.func.grad(energy)(zero), torch.func.hessian(energy)(zero)),
        expected,
        strict=True,
    ):
        torch.testing.assert_close(actual, target, atol=1e-10, rtol=1e-10)
    assert contact.barrier_domain(points, source)
    assert not contact.barrier_domain(points - 0.0001 * direction, source)
    assert torch.isinf(energy(zero - 0.0001))


def test_thickness_barrier_does_not_impose_an_isotropic_thickness_cushion():
    _, contact, points, source = barrier_fixture(gap=0.00038, law="sampled_thickness_barrier")
    height = source[contact.wall_faces[0, 0], 2]
    vertical = points.clone()
    vertical[:, 2] = height + 0.0001 + (points[:, 1] - points[:, 1].min()) * 0.001
    vertical[:, 1] = 0.1
    assert contact.barrier_domain(vertical, source)
    assert contact.clearance(vertical, source).min() < 0.5 * contact.thickness
    assert contact.energy(vertical, source) == 0
    _, isotropic, _, old_source = barrier_fixture(gap=0.00038)
    assert isotropic.energy(vertical, old_source) > 0


def test_thickness_barrier_differentiates_current_normals_and_is_objective():
    _, contact, points, source = barrier_fixture(gap=0.00038, law="sampled_thickness_barrier")
    shape = torch.zeros_like(points)
    shape[:, 2] = points[:, 0] / points[:, 0].abs().max() * 0.001
    q = points.new_tensor(0.0001)

    def energy(value):
        return contact.energy(points + value * shape, source)

    epsilon = 1e-6
    gradient = torch.func.grad(energy)
    torch.testing.assert_close(
        gradient(q),
        (energy(q + epsilon) - energy(q - epsilon)) / (2 * epsilon),
        atol=1e-10,
        rtol=5e-6,
    )
    torch.testing.assert_close(
        torch.func.hessian(energy)(q),
        (gradient(q + epsilon) - gradient(q - epsilon)) / (2 * epsilon),
        atol=1e-9,
        rtol=5e-5,
    )
    rotation = points.new_tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
    translation = points.new_tensor([0.12, -0.05, 0.008])
    torch.testing.assert_close(
        contact.energy(
            (points + q * shape) @ rotation + translation, source @ rotation + translation
        ),
        energy(q),
        atol=1e-12,
        rtol=1e-10,
    )


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_thickness_barrier_actual_work_preserves_history(name):
    geometry, _, _, source = barrier_fixture(name, gap=0.00038, law="sampled_thickness_barrier")
    geometry = prepare_leaflet_bending(geometry, rationale="Actual thickness-barrier work")
    model = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_circumferential"),
    )
    old = model.initial_state()
    new, report = model.advance(old, 0.00025, source, 100.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["wall_contact_admissible"] and report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert new.q.norm() > 0
    torch.testing.assert_close(old.q, source.new_zeros(model.dofs), atol=0, rtol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for actual-thickness CUDA tangent/graph qualification",
)
def test_thickness_barrier_cuda_normal_force_tangent_and_graph_match_reference():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    geometry, _, points, source = barrier_fixture(gap=0.00038, law="sampled_thickness_barrier")
    points, source = points.cuda(0), source.cuda(0)
    shapes = torch.zeros((len(points), 3, 3), device=points.device, dtype=points.dtype)
    shapes[:, 2, 0] = 0.001
    shapes[:, 2, 1] = points[:, 0] / points[:, 0].abs().max() * 0.001
    shapes[:, 0, 2] = points[:, 1] / points[:, 1].abs().max() * 0.001
    q = points.new_zeros(3)
    contacts = [
        LeafletWallContact(
            geometry,
            young_modulus_pa=2e6,
            device="cuda:0",
            dtype=points.dtype,
            search_backend=backend,
            pair_capacity=8 if backend == "cuda" else 16,
        )
        for backend in ("reference", "cuda")
    ]

    def evaluate(contact, value):
        return contact.energy(points + torch.einsum("vjk,k->vj", shapes, value), source)

    for value in (q, q + 0.0001):
        results = [
            (
                evaluate(c, value),
                torch.func.grad(lambda v, c=c: evaluate(c, v))(value),
                torch.func.hessian(lambda v, c=c: evaluate(c, v))(value),
            )
            for c in contacts
        ]
        for actual, expected in zip(*results, strict=True):
            torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-10)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.func.hessian(lambda v: evaluate(contacts[1], v))(q)
    q.add_(0.0001)
    graph.replay()
    torch.cuda.synchronize()
    expected = torch.func.hessian(lambda v: evaluate(contacts[0], v))(q)
    torch.testing.assert_close(captured, expected, atol=1e-12, rtol=1e-10)


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_barrier_actual_timestep_work_with_geometric_bending_and_immutable_history(name):
    geometry, _, _, source = barrier_fixture(name, gap=0.0006)
    geometry = prepare_leaflet_bending(geometry, rationale="Actual barrier/bending work test")
    model = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_circumferential"),
    )
    old = model.initial_state()
    assert model.wall_contact.energy(model.reference, source) > 0
    new, report = model.advance(old, 0.00025, source, 0.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["wall_contact_admissible"] and report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert new.q.norm() > 0
    torch.testing.assert_close(old.q, source.new_zeros(model.dofs), atol=0, rtol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Explicit CUDA0 barrier parity/graph qualification requires ECHO_VALVE_CUDA_TESTS=1",
)
def test_cuda_barrier_energy_gradient_hessian_and_graph_match_reference():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    geometry, _, points, source = barrier_fixture(corner=True)
    points, source = points.cuda(0), source.cuda(0)
    q = points.new_zeros(3)
    contacts = [
        LeafletWallContact(
            geometry,
            young_modulus_pa=2e6,
            device="cuda:0",
            dtype=torch.float64,
            search_backend=backend,
        )
        for backend in ("reference", "cuda")
    ]

    origin = points.new_tensor([0.0003, 0.0003, 0.0])

    def evaluate(contact, value):
        position = value * 0.001 + origin
        return contact.energy(position.expand_as(points), source)

    for value in (q, q + points.new_tensor([1e-5, -1e-5, 0.0])):
        results = [
            (
                evaluate(c, value),
                torch.func.grad(lambda v, c=c: evaluate(c, v))(value),
                torch.func.hessian(lambda v, c=c: evaluate(c, v))(value),
            )
            for c in contacts
        ]
        for a, b in zip(*results, strict=True):
            torch.testing.assert_close(a, b, atol=1e-12, rtol=1e-11)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.func.hessian(lambda value: evaluate(contacts[1], value))(q)
    q[0] = 1e-5
    graph.replay()
    torch.cuda.synchronize()
    expected = torch.func.hessian(lambda value: evaluate(contacts[0], value))(q)
    torch.testing.assert_close(captured, expected, atol=1e-12, rtol=1e-11)
