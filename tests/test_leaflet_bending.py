"""Analytic folding, rigid-motion/work and reduced-coordinate bending checks."""

import os
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.leaflet_bending import (
    IDENTITY,
    LeafletBending,
    prepare_leaflet_bending,
)
from cardioforger.valves.passive_valves import (
    PassiveValveModel,
    PassiveValveOptions,
    PassiveValveState,
)
from cardioforger.valves.valve_geometry import (
    load_valve_geometry,
    prepare_template_valve,
    save_valve_geometry,
)


def hinge(thickness=0.001, modulus=1e6, device="cpu", reference_angle=0.0):
    geometry = SimpleNamespace(
        vertices_m=np.array([[0.0, 0, 0], [1, 0, 0], [0, 0.8, 0], [0, -0.8, 0]]),
        triangles=np.array([[0, 1, 2], [1, 0, 3]]),
        triangle_leaflet_ids=np.array([0, 0]),
        thickness_m=thickness,
        provenance={"leaflet_bending": {"identity": IDENTITY}},
    )
    geometry.vertices_m[-1] = [0, -0.8 * np.cos(reference_angle), -0.8 * np.sin(reference_angle)]
    model = LeafletBending(
        geometry, young_modulus_pa=modulus, poisson_ratio=0.3, device=device, dtype=torch.float64
    )
    return model, torch.tensor(geometry.vertices_m, device=device)


def test_fold_has_analytic_energy_force_tangent_and_material_scaling():
    model, points = hinge()

    def folded(angle):
        zero = angle * 0
        last = torch.stack((zero, -0.8 * angle.cos(), -0.8 * angle.sin()))
        return torch.cat((points[:3], last[None]))

    def energy(angle):
        return model.energy(folded(angle))

    angle = points.new_tensor(0.4)
    rigidity = 1e6 * 0.001**3 / (12 * (1 - 0.3**2))
    stiffness = rigidity * 3 / 0.8
    torch.testing.assert_close(energy(angle), 0.5 * stiffness * angle.square())
    torch.testing.assert_close(torch.func.grad(energy)(angle), stiffness * angle)
    torch.testing.assert_close(torch.func.hessian(energy)(angle), angle.new_tensor(stiffness))
    assert model.energy(points) == 0
    double_e, _ = hinge(modulus=2e6)
    double_h, _ = hinge(thickness=0.002)
    torch.testing.assert_close(double_e.energy(folded(angle)), 2 * energy(angle))
    torch.testing.assert_close(double_h.energy(folded(angle)), 8 * energy(angle))


def test_signed_curved_reference_is_stress_free_and_resists_curvature_reversal():
    model, reference = hinge(reference_angle=0.4)
    assert model.energy(reference) == 0
    torch.testing.assert_close(
        torch.func.grad(model.energy)(reference), torch.zeros_like(reference), atol=0, rtol=0
    )
    reversed_curve = reference.clone()
    reversed_curve[-1, 2] *= -1
    torch.testing.assert_close(
        model.energy(reversed_curve), 0.5 * model.weight.sum() * (2 * 0.4) ** 2
    )


def test_bending_force_is_objective_and_conserves_force_and_moment():
    model, points = hinge()
    points = points.clone()
    points[-1, 2] = 0.2
    force = torch.func.grad(model.energy)(points)
    rotation = points.new_tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
    moved = points @ rotation + points.new_tensor([0.12, -0.05, 0.008])
    torch.testing.assert_close(model.energy(moved), model.energy(points))
    torch.testing.assert_close(torch.func.grad(model.energy)(moved), force @ rotation)
    torch.testing.assert_close(force.sum(0), points.new_zeros(3), atol=1e-16, rtol=0)
    torch.testing.assert_close(
        torch.linalg.cross(points, force).sum(0), points.new_zeros(3), atol=1e-16, rtol=0
    )


@pytest.mark.parametrize("coarse_coordinates,fine_coordinates", [(6, 8), (8, 10)])
def test_extended_bases_are_nested_with_the_same_geometric_energy_and_actual_work(
    coarse_coordinates, fine_coordinates
):
    _, source = fixture("mitral", chordae=True)
    original = prepare_template_valve(
        "mitral",
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=8,
        chord_root_source_ids=np.array([24, 25]),
    )
    modes = {
        6: "unilateral_rotated_columns_reference6",
        8: "unilateral_rotated_columns_enriched8",
        10: "unilateral_rotated_columns_reference10",
    }
    geometry = prepare_leaflet_bending(original, rationale="Nested spatial refinement test")
    coarse = PassiveValveModel(
        geometry, options=PassiveValveOptions(kinematics=modes[coarse_coordinates])
    )
    fine = PassiveValveModel(
        geometry, options=PassiveValveOptions(kinematics=modes[fine_coordinates])
    )
    q = source.new_full((coarse.leaflet_count, coarse_coordinates), 0.05)
    q[:, 0] = 0.2
    expanded = source.new_zeros((fine.leaflet_count, fine_coordinates))
    expanded[:, :coarse_coordinates] = q
    coarse_state = PassiveValveState(q.flatten(), source.new_zeros(coarse.dofs))
    fine_state = PassiveValveState(expanded.flatten().clone(), source.new_zeros(fine.dofs))
    torch.testing.assert_close(
        coarse.vertices(coarse_state, source), fine.vertices(fine_state, source), atol=1e-15, rtol=0
    )
    torch.testing.assert_close(
        coarse.elastic_energy(coarse_state, source),
        fine.elastic_energy(fine_state, source),
        atol=1e-14,
        rtol=1e-12,
    )
    assert (torch.linalg.eigvalsh(fine.mass) > 0).all()
    expanded[:, -1] = 0.1
    changed = PassiveValveState(expanded.flatten(), fine_state.velocity)
    assert (fine.vertices(changed, source) - fine.vertices(fine_state, source)).abs().max() > 1e-6
    old = fine.initial_state()
    new, report = fine.advance(old, 0.00025, source, 100.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert new.q.norm() > 0
    with pytest.raises(ValueError, match="identified geometric bending"):
        PassiveValveModel(original, options=fine.options)


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_bending_has_separate_identity_mass_and_actual_work_gate(name, tmp_path):
    original, source = fixture(
        name,
        chordae=name == "mitral",
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_circumferential"),
    )
    geometry = prepare_leaflet_bending(original.definition, rationale="Geometric bending test")
    path = tmp_path / f"{name}.npz"
    save_valve_geometry(path, geometry)
    model = PassiveValveModel(load_valve_geometry(path), options=original.options)
    assert model.configuration_metadata["model"] == "passive-reduced-leaflet-v9-geometric-bending"
    assert original.configuration_metadata["model"] == "passive-reduced-leaflet-v5-circumferential"
    assert geometry.fingerprint() != original.definition.fingerprint()
    np.testing.assert_array_equal(geometry.vertices_m, original.definition.vertices_m)
    torch.testing.assert_close(model.mass, original.mass, atol=0, rtol=0)
    context = model._context(source)
    q = source.new_tensor([0.2, 0.15, -0.05] * model.leaflet_count)
    force = torch.func.grad(lambda value: model._elastic(value, context))
    tangent = torch.func.jacrev(force)(q)
    direction = source.new_tensor([0.1, -0.2, 0.3] * model.leaflet_count)
    epsilon = 1e-6
    difference = (force(q + epsilon * direction) - force(q - epsilon * direction)) / (2 * epsilon)
    torch.testing.assert_close(tangent @ direction, difference, rtol=2e-6, atol=1e-9)
    old = model.initial_state()
    state, report = model.advance(old, 0.00025, source, 100.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert state.q.norm() > 0
    torch.testing.assert_close(old.q, source.new_zeros(model.dofs), rtol=0, atol=0)
    with pytest.raises(ValueError, match="immutable"):
        prepare_leaflet_bending(geometry, rationale="Cannot silently replace an identified law")


def test_nodal_reference_contains_polynomial_surface_and_preserves_actual_energy_work():
    _, source = fixture("mitral", chordae=True)
    geometry = prepare_template_valve(
        "mitral",
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=8,
        chord_root_source_ids=np.array([24, 25]),
    )
    geometry = prepare_leaflet_bending(geometry, rationale="Complete interior-normal reference")
    coarse = PassiveValveModel(
        geometry, options=PassiveValveOptions(kinematics="unilateral_rotated_columns_reference10")
    )
    fine = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_nodal_reference"),
    )
    assert fine.coordinates_per_leaflet == 22
    assert (torch.linalg.eigvalsh(fine.mass) > 0).all()
    q = source.new_full((2, 10), 0.05)
    q[:, 0] = 0.2
    coarse_state = PassiveValveState(q.flatten(), source.new_zeros(coarse.dofs))
    coordinates = source.new_zeros((2, fine.coordinates_per_leaflet))
    coordinates[:, 0] = q[:, 0]
    opening = PassiveValveState(coordinates.flatten().clone(), source.new_zeros(fine.dofs))
    difference = coarse.vertices(coarse_state, source) - fine.vertices(opening, source)
    normal = fine._context(source)[3]
    interior = torch.where(fine.nodal_interior_mask > 0)[0]
    scale = fine.spans[fine.vertex_leaflet] * 0.25 * fine.radial.square() * (1 - fine.radial)
    coordinates[fine.vertex_leaflet[interior], fine.nodal_coordinate_ids[interior]] = (
        difference[interior] @ normal
    ) / scale[interior]
    state = PassiveValveState(coordinates.flatten(), opening.velocity)
    torch.testing.assert_close(fine.vertices(state, source), coarse.vertices(coarse_state, source))
    torch.testing.assert_close(
        fine.elastic_energy(state, source), coarse.elastic_energy(coarse_state, source)
    )
    old = fine.initial_state()
    new, report = fine.advance(old, 0.00025, source, 100.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert new.q.norm() > 0
    torch.testing.assert_close(old.q, source.new_zeros(fine.dofs), atol=0, rtol=0)


@pytest.mark.parametrize("components", [1, 3])
def test_column_opening_reference_preserves_constant_angle_energy_and_actual_work(components):
    _, source = fixture("mitral", chordae=True)
    geometry = prepare_template_valve(
        "mitral",
        source.numpy(),
        np.arange(24),
        np.array([0.0, 0.0, 1.0]),
        radial_rows=4,
        segments_per_leaflet=8,
        chord_root_source_ids=np.array([24, 25]),
    )
    geometry = prepare_leaflet_bending(geometry, rationale="Independent material-column opening")
    reference = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(kinematics="unilateral_rotated_columns_nodal_reference"),
    )
    flexible = PassiveValveModel(
        geometry,
        options=PassiveValveOptions(
            kinematics="unilateral_rotated_columns_shell_reference"
            if components == 3
            else "unilateral_rotated_columns_flexible_reference"
        ),
    )
    assert flexible.opening_count == 7
    assert flexible.coordinates_per_leaflet == 7 + 21 * components
    assert (torch.linalg.eigvalsh(flexible.mass) > 0).all()
    torch.testing.assert_close(flexible.opening_weights.reshape(2, 7).sum(1), source.new_ones(2))
    for angle in (0.2, 1.55):
        q = source.new_full((2, reference.coordinates_per_leaflet), 0.05)
        q[:, 0] = angle
        expanded = source.new_zeros((2, flexible.coordinates_per_leaflet))
        expanded[:, :7] = angle
        expanded[:, 7::components] = q[:, 1:]
        old_shape = PassiveValveState(q.flatten(), source.new_zeros(reference.dofs))
        new_shape = PassiveValveState(expanded.flatten(), source.new_zeros(flexible.dofs))
        torch.testing.assert_close(
            flexible.vertices(new_shape, source), reference.vertices(old_shape, source)
        )
        torch.testing.assert_close(
            flexible.elastic_energy(new_shape, source), reference.elastic_energy(old_shape, source)
        )
    rotation = source.new_tensor([[0.0, -1, 0], [0, 0, -1], [1, 0, 0]])
    translation = source.new_tensor([0.12, -0.05, 0.008])
    moved_source = source @ rotation + translation
    torch.testing.assert_close(
        flexible.vertices(new_shape, moved_source),
        flexible.vertices(new_shape, source) @ rotation + translation,
    )
    torch.testing.assert_close(
        flexible.elastic_energy(new_shape, moved_source),
        flexible.elastic_energy(new_shape, source),
    )
    old = flexible.initial_state()
    new, report = flexible.advance(old, 0.00025, source, 100.0)
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["chord_route_admissible"]
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    assert new.q.norm() > 0
    torch.testing.assert_close(old.q, source.new_zeros(flexible.dofs), atol=0, rtol=0)


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for column-opening CUDA tangent/graph qualification",
)
@pytest.mark.parametrize(
    "kinematics",
    [
        "unilateral_rotated_columns_flexible_reference",
        "unilateral_rotated_columns_shell_reference",
    ],
)
def test_column_opening_cuda_force_tangent_and_graph_match_cpu_reference(kinematics):
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA qualification requested but CUDA unavailable")
    original, source = fixture("mitral", chordae=True)
    geometry = prepare_leaflet_bending(original.definition, rationale="Column-opening CUDA oracle")
    options = PassiveValveOptions(kinematics=kinematics)
    cpu = PassiveValveModel(geometry, options=options)
    cuda = PassiveValveModel(geometry, options=options, device="cuda:0")
    q = source.new_full((cpu.dofs,), 0.05)
    q[cpu.opening_ids] = 0.2
    device_q = q.cuda(0)
    cpu_context, cuda_context = cpu._context(source), cuda._context(source.cuda(0))

    def host(value):
        return cpu._elastic(value, cpu_context)

    def device(value):
        return cuda._elastic(value, cuda_context)

    for actual, expected in zip(
        (device(device_q), torch.func.grad(device)(device_q), torch.func.hessian(device)(device_q)),
        (host(q), torch.func.grad(host)(q), torch.func.hessian(host)(q)),
        strict=True,
    ):
        torch.testing.assert_close(actual.cpu(), expected, rtol=1e-11, atol=1e-13)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.func.hessian(device)(device_q)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.func.hessian(device)(device_q)
    device_q.add_(0.0001)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(
        captured, torch.func.hessian(device)(device_q), rtol=1e-11, atol=1e-13
    )


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for explicit CUDA0 bending parity/graph qualification",
)
def test_bending_cuda_force_tangent_and_graph_match_reference():
    if not torch.cuda.is_available():
        pytest.skip("CUDA0 unavailable")
    cpu, points = hinge()
    cuda, device_points = hinge(device="cuda:0")
    points[-1, 2] = 0.2
    device_points.copy_(points)
    energy, force, tangent = (
        cpu.energy(points),
        torch.func.grad(cpu.energy)(points),
        torch.func.hessian(cpu.energy)(points),
    )
    torch.testing.assert_close(cuda.energy(device_points).cpu(), energy, rtol=1e-12, atol=1e-16)
    torch.testing.assert_close(
        torch.func.grad(cuda.energy)(device_points).cpu(), force, rtol=1e-12, atol=1e-16
    )
    torch.testing.assert_close(
        torch.func.hessian(cuda.energy)(device_points).cpu(), tangent, rtol=1e-12, atol=1e-16
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            torch.func.hessian(cuda.energy)(device_points)
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = torch.func.hessian(cuda.energy)(device_points)
    graph.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(captured.cpu(), tangent, rtol=1e-12, atol=1e-16)
