"""Independent volume and virtual-work controls for boundary potential flow.

These small CPU algebra controls do not run the cardiac nonlinear solver.
The optional external ES fixture exercises a strongly non-star-shaped cavity.
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.flow.coarse_flow import (
    FluidAddedMassBoundary,
    HarmonicBasis,
    PotentialChamber,
)


def tetrahedron():
    nodes = torch.tensor(
        [[0.0, 0, 0], [0.021, 0, 0], [0.003, 0.031, 0], [0.002, 0.004, 0.041]],
        dtype=torch.float64,
    ) + torch.tensor([0.13, -0.08, 0.21], dtype=torch.float64)
    faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]])
    # Three columns represent signed relative flux through three distinct ports.
    ports = torch.zeros((4, 3), dtype=torch.float64)
    ports[0, 0], ports[1, 1], ports[2, 2] = 1, -1, 1
    return nodes, faces, ports


def tetrahedron_volume_quadrature(nodes):
    """Independent interior Duffy Gauss rule, including physical Jacobian."""
    points, weights = np.polynomial.legendre.leggauss(5)
    points, weights = (points + 1) / 2, weights / 2
    shapes, quadrature = [], []
    determinant = torch.linalg.det((nodes[1:] - nodes[0]).T).item()
    for u, wu in zip(points, weights, strict=True):
        for v, wv in zip(points, weights, strict=True):
            for w, ww in zip(points, weights, strict=True):
                x, y, z = u, (1 - u) * v, (1 - u) * (1 - v) * w
                shapes.append([1 - x - y - z, x, y, z])
                quadrature.append(wu * wv * ww * (1 - u) ** 2 * (1 - v) * determinant)
    return nodes.new_tensor(shapes) @ nodes, nodes.new_tensor(quadrature)


@pytest.mark.parametrize("degree,modes", [(1, 3), (2, 8), (3, 15)])
def test_complete_basis_gradient_and_laplacian(degree, modes):
    basis = HarmonicBasis([0.1, -0.2, 0.3], degree=degree)
    position = torch.tensor([0.11, -0.18, 0.27], dtype=torch.float64, requires_grad=True)
    values, gradients = basis.evaluate(position)
    assert values.shape == (modes,)
    for mode in range(modes):
        exact_gradient = torch.autograd.grad(values[mode], position, create_graph=True)[0]
        torch.testing.assert_close(gradients[mode], exact_gradient, atol=1e-12, rtol=1e-14)
        laplacian = sum(
            torch.autograd.grad(exact_gradient[axis], position, retain_graph=True)[0][axis]
            for axis in range(3)
        )
        assert laplacian.item() == pytest.approx(0, abs=2e-11)


def test_boundary_gram_matches_independent_interior_energy_and_exact_linear_field():
    nodes, faces, ports = tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports)
    op = chamber.operators(nodes)
    point, weight = tetrahedron_volume_quadrature(nodes)
    _, gradient = chamber.basis.evaluate(point)
    interior = torch.einsum("qic,qjc,q->ij", gradient, gradient, weight)
    volume = torch.linalg.det((nodes[1:] - nodes[0]).T) / 6
    torch.testing.assert_close(op.volume_m3, volume, rtol=2e-14, atol=1e-19)
    torch.testing.assert_close(op.stiffness, interior, rtol=3e-12, atol=2e-17)
    torch.testing.assert_close(
        op.stiffness[:3, :3],
        torch.eye(3, dtype=nodes.dtype) * volume / chamber.basis.scale**2,
        rtol=3e-14,
        atol=2e-17,
    )
    assert op.gram_asymmetry.item() < 1e-13
    assert op.minimum_eigenvalue.item() > 0
    coefficient = torch.sin(torch.arange(15, dtype=nodes.dtype))
    kinetic_energy = 0.5 * 1060 * coefficient @ op.stiffness @ coefficient
    assert kinetic_energy.item() > 0
    torch.testing.assert_close(
        kinetic_energy,
        0.5 * 1060 * torch.einsum("qmc,m->qc", gradient, coefficient).square().sum(1) @ weight,
        rtol=2e-13,
        atol=1e-15,
    )


def test_volume_mean_pressure_gauge_and_uniform_velocity_are_exact():
    nodes, faces, ports = tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports)
    op = chamber.operators(nodes)
    points, weight = tetrahedron_volume_quadrature(nodes)
    values, _ = chamber.basis.evaluate(points)
    torch.testing.assert_close(
        op.mean_basis,
        (values * weight[:, None]).sum(0) / weight.sum(),
        rtol=1e-12,
        atol=1e-15,
    )
    acceleration = torch.cos(torch.arange(15, dtype=nodes.dtype)) * 0.2
    velocity = torch.tensor([0.11, -0.22, 0.33], dtype=nodes.dtype)
    coefficients = torch.zeros(15, dtype=nodes.dtype)
    coefficients[:3] = velocity * chamber.basis.scale
    sampled_velocity, pressure = chamber.sample(
        points, coefficients, acceleration, op, density=1060
    )
    torch.testing.assert_close(sampled_velocity, velocity.expand_as(sampled_velocity))
    assert (pressure @ weight / weight.sum()).item() == pytest.approx(0, abs=1e-11)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_wall_volume_flux_matches_independent_volume_derivative(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable for optional device-resident flux control")
    nodes, faces, ports = (value.to(device) for value in tetrahedron())
    chamber = PotentialChamber(nodes, faces, ports)
    velocity = (
        torch.cos(torch.arange(nodes.numel(), dtype=nodes.dtype, device=device)).reshape_as(nodes)
        * 0.03
    )

    def exact_volume(position):
        return torch.linalg.det((position[1:] - position[0]).T) / 6

    flux = chamber.wall_volume_flux(nodes, velocity)
    assert flux.device == nodes.device and flux.shape == ()
    dt = 1e-5
    finite_difference = (
        exact_volume(nodes + dt * velocity) - exact_volume(nodes - dt * velocity)
    ) / (2 * dt)
    torch.testing.assert_close(flux, finite_difference, rtol=1e-8, atol=1e-14)
    # A closed surface has zero net flux under rigid translation or rotation.
    torch.testing.assert_close(
        chamber.wall_volume_flux(nodes, nodes.new_tensor([0.3, -0.1, 0.2]).expand_as(nodes)),
        nodes.new_zeros(()),
        atol=1e-18,
        rtol=0,
    )
    angular_velocity = nodes.new_tensor([0.1, 0.2, -0.3]).expand_as(nodes)
    rotation = torch.linalg.cross(angular_velocity, nodes - nodes.mean(0))
    torch.testing.assert_close(
        chamber.wall_volume_flux(nodes, rotation), nodes.new_zeros(()), atol=1e-19, rtol=0
    )


def test_wall_volume_flux_homothety_and_finite_increment_are_distinct():
    nodes, faces, ports = tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports)
    center, rate, dt = nodes.mean(0), 2.0, 0.001
    volume = torch.linalg.det((nodes[1:] - nodes[0]).T) / 6
    velocity = rate * (nodes - center)
    expanded = center + (1 + rate * dt) * (nodes - center)
    flux = chamber.wall_volume_flux(expanded, velocity)
    torch.testing.assert_close(
        flux, 3 * rate * volume * (1 + rate * dt) ** 2, rtol=1e-13, atol=1e-18
    )
    secant = volume * ((1 + rate * dt) ** 3 - 1) / dt
    # Endpoint Neumann compatibility and a conserved finite volume increment
    # need separate diagnostics, even for exact homothetic geometry.
    expected_difference = volume * (3 * rate**2 * dt + 2 * rate**3 * dt**2)
    torch.testing.assert_close(flux - secant, expected_difference, rtol=1e-10, atol=1e-18)
    assert flux > secant


def test_wall_and_port_operators_obey_direct_boundary_virtual_power():
    nodes, faces, ports = tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports)
    op = chamber.operators(nodes)
    coefficient = torch.cos(torch.arange(15, dtype=nodes.dtype))
    velocity = torch.sin(torch.arange(nodes.numel(), dtype=nodes.dtype)).reshape_as(nodes) * 0.01
    flow = torch.tensor([2e-5, -3e-5, 4e-5], dtype=nodes.dtype)
    triangles = nodes[faces]
    normal = (
        torch.linalg.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]) / 2
    )
    # A separate higher-order surface rule checks node interpolation and port signs.
    xi, wi = np.polynomial.legendre.leggauss(5)
    shape, weight = [], []
    for u, wu in zip((xi + 1) / 2, wi / 2, strict=True):
        for v, wv in zip((xi + 1) / 2, wi / 2, strict=True):
            shape.append([(1 - u) * (1 - v), u, (1 - u) * v])
            weight.append(2 * wu * wv * (1 - u))
    shape, weight = nodes.new_tensor(shape), nodes.new_tensor(weight)
    point = torch.einsum("qv,tvc->tqc", shape, triangles)
    potential = (chamber.basis.evaluate(point)[0] - op.mean_basis) @ coefficient
    wall_velocity = torch.einsum("qv,tvc->tqc", shape, velocity[faces])
    wall_power = torch.einsum("tq,tqc,tc,q->", potential, wall_velocity, normal, weight)
    normalized = ports * normal.norm(dim=1)[:, None]
    normalized /= normalized.abs().sum(0)
    port_power = torch.einsum("tq,q,tf,f->", potential, weight, normalized, flow)
    rhs = op.wall @ velocity[chamber.node_ids].reshape(-1) + op.ports @ flow
    torch.testing.assert_close(coefficient @ rhs, wall_power + port_power, rtol=2e-13, atol=1e-18)
    fluid_coefficients = torch.linalg.solve(op.stiffness, rhs)
    assert (fluid_coefficients @ op.stiffness @ fluid_coefficients).item() > 0
    torch.testing.assert_close(
        fluid_coefficients @ rhs,
        fluid_coefficients @ op.stiffness @ fluid_coefficients,
    )


@pytest.mark.parametrize("constrain", [False, True])
def test_frozen_added_mass_force_tangent_and_finite_be_loss(constrain):
    nodes, faces, ports = tetrahedron()
    chamber = PotentialChamber(nodes, faces, ports, degree=2)
    op = chamber.operators(nodes)
    dt, density = 0.002, 1060.0
    options = SimpleNamespace(gamma=0.6, beta=0.3)
    predicted_velocity = (
        torch.sin(torch.arange(nodes.numel(), dtype=nodes.dtype)).reshape_as(nodes) * 0.01
    )
    prepared = SimpleNamespace(
        predicted_position=nodes.clone(), predicted_velocity=predicted_velocity
    )
    state = SimpleNamespace(
        mechanics=SimpleNamespace(position=nodes), circulation=nodes.new_zeros(3)
    )
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    if constrain:
        fixed[0] = True
        fixed[2, 1] = True
    previous = torch.cos(torch.arange(8, dtype=nodes.dtype)) * 0.001
    boundary = FluidAddedMassBoundary(
        (chamber,),
        (op,),
        state,
        prepared,
        dt,
        density,
        (previous,),
        newmark_options=options,
        fixed=fixed,
    )
    flow = nodes.new_tensor([2e-5, -1e-5, 3e-5])
    boundary.set_flow(flow)
    position = (
        nodes + torch.cos(torch.arange(nodes.numel(), dtype=nodes.dtype)).reshape_as(nodes) * 1e-6
    )
    velocity = predicted_velocity + options.gamma / (options.beta * dt) * (position - nodes)
    rhs = op.wall @ velocity.reshape(-1) + op.ports @ flow
    current = torch.linalg.solve(op.stiffness, rhs)
    torch.testing.assert_close(boundary.coefficients(position)[0], current, atol=1e-14, rtol=1e-12)
    expected_force = (density / dt * op.wall.T @ (current - previous)).reshape_as(nodes)
    torch.testing.assert_close(
        boundary.force(position), expected_force.masked_fill(fixed, 0), rtol=1e-12, atol=1e-12
    )
    expected_tangent = (
        density
        * options.gamma
        / (options.beta * dt**2)
        * op.wall.T
        @ torch.linalg.solve(op.stiffness, op.wall)
    )
    free = (~fixed).reshape(-1)
    expected_tangent *= free[:, None] * free[None, :]
    linearized = boundary.linearize(position)
    factor = linearized.factor.reshape(nodes.numel(), -1)
    torch.testing.assert_close(factor @ factor.T, expected_tangent, rtol=2e-12, atol=1e-9)
    direction = (
        torch.sin(torch.arange(nodes.numel(), dtype=nodes.dtype) + 1)
        .reshape_as(nodes)
        .masked_fill(fixed, 0)
    )
    epsilon = 1e-6
    fd = (
        boundary.force(position + epsilon * direction)
        - boundary.force(position - epsilon * direction)
    ) / (2 * epsilon)
    torch.testing.assert_close(linearized.apply(direction), fd, rtol=3e-10, atol=1e-6)
    _, autograd_jvp = torch.autograd.functional.jvp(boundary.force, position, direction)
    torch.testing.assert_close(linearized.apply(direction), autograd_jvp, rtol=2e-12, atol=1e-8)
    assert (direction * linearized.apply(direction)).sum().item() > 0
    assert not boundary.force(position)[fixed].count_nonzero()
    if not constrain:
        # BE inertia work equals kinetic-energy change plus a nonnegative
        # first-order loss; the latter must not be reported as solver error.
        port_reaction = density / dt * op.ports.T @ (current - previous)
        work = dt * ((velocity * expected_force).sum() + flow @ port_reaction)
        change = (
            0.5 * density * (current @ op.stiffness @ current - previous @ op.stiffness @ previous)
        )
        increment = current - previous
        loss = 0.5 * density * increment @ op.stiffness @ increment
        assert loss.item() > 0
        torch.testing.assert_close(work, change + loss, rtol=1e-12, atol=1e-15)
