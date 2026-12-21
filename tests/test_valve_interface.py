"""Material triangle sampling and independent fluid-constraint controls."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.flow.valve_interface import TriangleInterfaceQuadrature
from cardioforger.flow.vortical_flow import VorticalFlow


def mesh():
    points = torch.tensor(
        [
            [0.006, 0.003, 0.003],
            [0.006, 0.009, 0.003],
            [0.006, 0.009, 0.009],
            [0.006, 0.003, 0.009],
        ],
        dtype=torch.float64,
    )
    faces = [[0, 1, 2], [0, 2, 3]]
    return points, faces


def test_actual_triangle_area_material_velocity_and_flux_quadrature():
    points, faces = mesh()
    interface = TriangleInterfaceQuadrature(points, faces, fluid_spacing_m=0.001)
    velocity = torch.stack(
        (2 * points[:, 1] + 3 * points[:, 2], points[:, 0] * 0, points[:, 0] * 0), 1
    )
    boundary = interface.sample(points, velocity)
    assert boundary.normal_only.all()
    assert boundary.area_m2.min() > 0
    torch.testing.assert_close(boundary.area_m2.sum(), points.new_tensor(36e-6), rtol=2e-15, atol=0)
    torch.testing.assert_close(
        boundary.normal, points.new_tensor([1, 0, 0]).expand_as(boundary.normal)
    )
    expected = 2 * boundary.position_m[:, 1] + 3 * boundary.position_m[:, 2]
    torch.testing.assert_close(boundary.target_velocity_m_s[:, 0], expected)
    integrated = (boundary.area_m2 * boundary.target_velocity_m_s[:, 0]).sum()
    torch.testing.assert_close(integrated, points.new_tensor(36e-6 * 0.03), rtol=2e-15, atol=0)
    torch.testing.assert_close(boundary.wall_velocity_m_s, boundary.target_velocity_m_s)


def test_independent_dense_absolute_flux_does_not_cancel_opposite_leaks():
    points, faces = mesh()
    interface = TriangleInterfaceQuadrature(points, faces, fluid_spacing_m=0.001)

    def velocity_at(query):
        value = torch.zeros_like(query)
        value[:, 0] = query[:, 1] - 0.006
        return value

    report = interface.dense_audit(
        SimpleNamespace(sample_velocity=velocity_at), points, torch.zeros_like(points), order=8
    )
    assert abs(report["signed_relative_flux_m3_s"]) < 1e-20
    assert report["absolute_relative_flux_m3_s"] > 4e-8
    assert report["normal_error_max_m_s"] > 0.002


@pytest.mark.parametrize("change", ["stretch", "degenerate", "nan", "rate_dtype"])
def test_unresolved_motion_and_invalid_material_rates_are_rejected(change):
    points, faces = mesh()
    interface = TriangleInterfaceQuadrature(points, faces, fluid_spacing_m=0.001)
    velocity = torch.zeros_like(points)
    if change == "stretch":
        points = points * 2
    elif change == "degenerate":
        points = points * 0
    elif change == "nan":
        velocity[0, 0] = torch.nan
    else:
        velocity = velocity.float()
    with pytest.raises(ValueError):
        interface.sample(points, velocity)


def test_compatible_stationary_surface_changes_actual_incompressible_fluid():
    points, faces = mesh()
    interface = TriangleInterfaceQuadrature(points, faces, fluid_spacing_m=0.001)
    solver = VorticalFlow(
        (12,) * 3,
        [0] * 3,
        0.001,
        device="cpu",
        dtype=torch.float64,
        interpolation_kernel="cbs4-3",
        boundary_regularization=1e-7,
        boundary_max_iterations=256,
        boundary_rtol=1e-6,
        boundary_atol_m_s=1e-9,
        boundary_preconditioner="normal-block",
    )
    initial = torch.zeros_like(solver.velocity)
    initial[0] = 0.01
    solver.set_velocity(initial)
    target = torch.zeros_like(points)
    before = interface.dense_audit(solver, points, target, order=8)
    solver.initialize_boundary(interface.sample(points, target))
    after = interface.dense_audit(solver, points, target, order=8)
    assert after["absolute_relative_flux_m3_s"] < 0.01 * before["absolute_relative_flux_m3_s"]
    assert after["normal_error_max_m_s"] < 0.1 * before["normal_error_max_m_s"]
    assert solver.divergence().abs().max() < 1e-10


@pytest.mark.parametrize(
    "change", ["index_dtype", "index_range", "collapsed", "negative_spacing", "undersized_envelope"]
)
def test_preparation_rejects_invalid_topology_resolution_and_edge_envelope(change):
    points, faces = mesh()
    options = {"fluid_spacing_m": 0.001}
    if change == "index_dtype":
        faces = [[0.0, 1.0, 2.0], [0.0, 2.0, 3.0]]
    elif change == "index_range":
        faces[0][0] = 999
    elif change == "collapsed":
        points *= 0
    elif change == "negative_spacing":
        options["fluid_spacing_m"] = -1
    else:
        options["edge_length_bound_m"] = [1e-6, 1e-6]
    with pytest.raises(ValueError):
        TriangleInterfaceQuadrature(points, faces, **options)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="graphed leaflet rows need CUDA")
def test_capturable_penalty_rows_equal_the_interface_sample():
    generator = torch.Generator(device="cuda").manual_seed(1)
    vertices = torch.rand((30, 3), device="cuda", dtype=torch.float64, generator=generator) * 0.01
    triangles = torch.tensor(
        [[i, i + 1, i + 2] for i in range(0, 27)], device="cuda", dtype=torch.long
    )
    interface = TriangleInterfaceQuadrature(vertices, triangles, fluid_spacing_m=0.0015)
    rate = torch.randn(vertices.shape, device="cuda", dtype=torch.float64, generator=generator)
    eager = interface.sample(vertices, rate, dtype=torch.float32)
    position, velocity, area, valid = interface.penalty_rows_device(
        vertices, rate, dtype=torch.float32
    )
    assert bool(valid)
    assert torch.equal(position, eager.position_m)
    assert torch.equal(velocity, eager.target_velocity_m_s)
    assert torch.equal(area, eager.area_m2)
    stretched = vertices.clone()
    stretched[0] += 1.0  # beyond the prepared edge envelope
    assert not bool(interface.penalty_rows_device(stretched, rate, dtype=torch.float32)[3])
    with pytest.raises(ValueError, match="edge envelope"):
        interface.sample(stretched, rate, dtype=torch.float32)
