"""Continuous geometry controls, quadrature references and ownership boundaries."""

import math

import pytest
import torch

from cardioforger.imaging.mr.tensor_geometry import (
    MaterialPoints,
    deposit_material_points,
    prepare_leaflet_attachment,
    prepare_tetrahedral_attachment,
    sample_material_density_reference,
    tensor_slab_coordinates,
)

DTYPE = torch.float64


def _tetra(order=2, vertices=None):
    if vertices is None:
        vertices = torch.tensor(
            [
                [0.003, 0.004, 0.005],
                [0.023, 0.004, 0.005],
                [0.003, 0.024, 0.005],
                [0.003, 0.004, 0.025],
            ],
            dtype=DTYPE,
        )
    attachment = prepare_tetrahedral_attachment(
        torch.tensor([[0, 1, 2, 3]]), torch.tensor([1]), vertex_count=4, quadrature_order=order
    )
    return attachment, vertices


def _leaflet(order=3, depth=2):
    vertices = torch.tensor(
        [[0.003, 0.004, 0.013], [0.023, 0.004, 0.013], [0.003, 0.024, 0.013]], dtype=DTYPE
    )
    attachment = prepare_leaflet_attachment(
        torch.tensor([[0, 1, 2]]),
        torch.tensor([2]),
        vertex_count=3,
        quadrature_order=order,
        thickness_order=depth,
    )
    return attachment, vertices


def _fd(function, x, direction, step=1e-6):
    analytic = (torch.autograd.grad(function(x), x)[0] * direction).sum()
    numeric = (
        function(x.detach() + step * direction) - function(x.detach() - step * direction)
    ) / (2 * step)
    torch.testing.assert_close(analytic, numeric, rtol=3e-5, atol=1e-9)
    return analytic


def test_tetra_translation_deformation_and_exact_volume():
    attachment, vertices = _tetra()
    scale = torch.tensor(1.17, dtype=DTYPE, requires_grad=True)
    offset = torch.tensor([0.03, -0.02, 0.014], dtype=DTYPE, requires_grad=True)
    points = attachment.evaluate(vertices * scale + offset)
    base = attachment.evaluate(vertices)
    torch.testing.assert_close(points.positions_m, base.positions_m * scale + offset)
    torch.testing.assert_close(points.volume_weights_m3.sum(), scale**3 * 0.02**3 / 6)
    torch.testing.assert_close(
        torch.autograd.grad(points.volume_weights_m3.sum(), scale, retain_graph=True)[0],
        3 * scale**2 * 0.02**3 / 6,
    )
    torch.testing.assert_close(
        torch.autograd.grad(points.positions_m.sum(), offset)[0],
        torch.full((3,), len(points.positions_m), dtype=DTYPE),
    )
    assert torch.equal(points.role_ids, torch.ones(len(points.positions_m), dtype=torch.long))
    assert torch.equal(
        points.source_element_ids, torch.zeros(len(points.positions_m), dtype=torch.long)
    )


def test_leaflet_independent_motion_physical_thickness_and_volume():
    attachment, vertices = _leaflet()
    thickness = torch.tensor(0.002, dtype=DTYPE, requires_grad=True)
    tilt = torch.tensor(0.13, dtype=DTYPE, requires_grad=True)
    moving = torch.stack(
        (vertices[:, 0], vertices[:, 1], vertices[:, 2] + tilt * vertices[:, 0]), dim=-1
    )
    points = attachment.evaluate(moving, thickness)
    expected_volume = (1 + tilt**2).sqrt() * 0.02**2 / 2 * thickness
    torch.testing.assert_close(points.volume_weights_m3.sum(), expected_volume)
    # Two-point through-thickness Gauss quadrature exactly integrates normal variance.
    normal = torch.stack((-tilt, tilt * 0, tilt * 0 + 1)) / (1 + tilt**2).sqrt()
    distance = (points.positions_m - moving[0]) @ normal
    variance = (distance.square() * points.volume_weights_m3).sum() / points.volume_weights_m3.sum()
    torch.testing.assert_close(variance, thickness**2 / 12, rtol=1e-12, atol=1e-20)
    torch.testing.assert_close(torch.autograd.grad(variance, thickness)[0], thickness / 6)
    _fd(
        lambda x: attachment.evaluate(
            torch.stack((vertices[:, 0], vertices[:, 1], vertices[:, 2] + x * vertices[:, 0]), -1),
            thickness,
        ).volume_weights_m3.sum(),
        tilt,
        torch.ones_like(tilt),
    )
    assert points.role_ids.unique().tolist() == [2]


def test_slab_matches_legacy_points_and_preserves_pose_gradients():
    from types import SimpleNamespace

    from cardioforger.imaging.mr.slice import slab_points

    center = torch.tensor([0.013, 0.02, -0.006], dtype=DTYPE)
    normal = torch.tensor([0.0, 0.6, 0.8], dtype=DTYPE)
    readout = torch.tensor([1.0, 0.0, 0.0], dtype=DTYPE)
    phase = torch.linalg.cross(normal, readout)
    protocol = SimpleNamespace(
        matrix=(4, 5), fov_m=(0.14, 0.12), slice_subsamples=8, slice_thickness_m=0.008
    )
    plane = SimpleNamespace(
        center_m=center.tolist(),
        normal=normal.tolist(),
        readout_axis=readout.tolist(),
        phase_axis=phase.tolist(),
    )
    actual = tensor_slab_coordinates(
        center, normal, readout, matrix=protocol.matrix, fov_m=protocol.fov_m, thickness_m=0.008
    )
    torch.testing.assert_close(
        actual, slab_points(None, plane, protocol, "cpu"), rtol=1e-14, atol=1e-16
    )
    pose = torch.cat(
        (center, normal, readout, torch.tensor([0.008, 0.14, 0.12], dtype=DTYPE))
    ).requires_grad_()
    pattern = torch.arange(actual.numel(), dtype=DTYPE).reshape_as(actual).sin()

    def loss(x):
        return (
            tensor_slab_coordinates(
                x[:3], x[3:6], x[6:9], matrix=(4, 5), fov_m=x[10:12], thickness_m=x[9]
            )
            * pattern
        ).sum()

    direction = torch.arange(1, 13, dtype=DTYPE).cos()
    assert _fd(loss, pose, direction).abs() > 0
    gradient = torch.autograd.grad(loss(pose), pose)[0]
    # Axis length is a gauge degree of freedom; rotation tangent directions respond.
    assert gradient[:3].abs().min() > 1e-7
    assert gradient[3:6].norm() > 1e-7
    assert gradient[6:9].norm() > 1e-7
    assert gradient[9:].abs().min() > 1e-7


@pytest.mark.parametrize("complex_signal", [False, True])
def test_deposition_matches_dense_reference_values_and_gradients(complex_signal):
    attachment, vertices = _tetra(3)
    vertices = vertices.requires_grad_()
    points = attachment.evaluate(vertices)
    spacing = torch.tensor([0.008, 0.009, 0.007], dtype=DTYPE)
    origin = torch.tensor([-0.02, -0.02, -0.02], dtype=DTYPE)
    shape = (9, 8, 9)
    axes = [origin[i] + (torch.arange(shape[i], dtype=DTYPE) + 0.5) * spacing[i] for i in range(3)]
    queries = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    signal = torch.linspace(0.4, 1.4, len(points.positions_m), dtype=DTYPE)
    if complex_signal:
        signal = signal * torch.exp(1j * signal)
    signal = signal.requires_grad_()
    deposited = deposit_material_points(
        points, origin_m=origin, spacing_m=spacing, shape=shape, values=signal
    )[0]
    reference = sample_material_density_reference(
        points, queries, kernel_width_m=spacing, values=signal, pair_budget=1000
    )[..., 0]
    torch.testing.assert_close(deposited, reference, rtol=2e-13, atol=1e-15)
    pattern = torch.arange(math.prod(shape), dtype=DTYPE).sin().reshape(shape)
    grad_fast = torch.autograd.grad(
        (deposited * pattern).real.sum(), (vertices, signal), retain_graph=True
    )
    grad_dense = torch.autograd.grad((reference * pattern).real.sum(), (vertices, signal))
    for actual, expected in zip(grad_fast, grad_dense, strict=True):
        torch.testing.assert_close(actual, expected, rtol=2e-12, atol=1e-12)
    # Partition of unity on a padded grid retains physical source mass.
    torch.testing.assert_close(
        deposited.sum() * spacing.prod(), (signal * points.volume_weights_m3).sum()
    )


def test_geometry_to_signal_fd_includes_jacobian_and_boundary_motion():
    attachment, vertices = _tetra(3)
    vertices = vertices.requires_grad_()
    grid_pattern = torch.arange(8**3, dtype=DTYPE).sin().reshape(8, 8, 8)

    def loss(x):
        return (
            deposit_material_points(
                attachment.evaluate(x),
                origin_m=(-0.02,) * 3,
                spacing_m=0.009,
                shape=(8,) * 3,
                role_count=2,
            )[1]
            * grid_pattern
        ).sum()

    direction = torch.arange(12, dtype=DTYPE).cos().reshape(4, 3)
    assert _fd(loss, vertices, direction, step=1e-8).abs() > 1e-4


def test_leaflet_motion_and_thickness_change_partial_volume_not_integer_labels():
    attachment, vertices = _leaflet()
    parameters = torch.tensor([0.0013, 0.002], dtype=DTYPE, requires_grad=True)
    pattern = torch.arange(8**3, dtype=DTYPE).cos().reshape(8, 8, 8)

    def loss(x):
        moved = vertices + torch.stack((x[0] * 0, x[0] * 0, x[0]))
        return (
            deposit_material_points(
                attachment.evaluate(moved, x[1]),
                origin_m=(-0.02,) * 3,
                spacing_m=0.009,
                shape=(8,) * 3,
                role_count=3,
            )[2]
            * pattern
        ).sum()

    gradient = torch.autograd.grad(loss(parameters), parameters)[0]
    assert bool((gradient.abs() > 1e-4).all())
    for axis in range(2):
        _fd(loss, parameters, torch.eye(2, dtype=DTYPE)[axis], step=1e-8)


def test_dense_quadrature_convergence_and_affine_moments():
    # Smooth sine density is an independent analytic tetrahedral moment control.
    values = []
    for order in (2, 4, 8, 16):
        attachment, vertices = _tetra(order)
        p = attachment.evaluate(vertices)
        phase = p.positions_m @ torch.tensor([31.0, -27.0, 23.0], dtype=DTYPE)
        values.append((phase.sin() * p.volume_weights_m3).sum())
        centroid = (p.positions_m * p.volume_weights_m3[:, None]).sum(0) / p.volume_weights_m3.sum()
        torch.testing.assert_close(centroid, vertices.mean(0), rtol=2e-14, atol=1e-16)
    assert (values[1] - values[-1]).abs() < (values[0] - values[-1]).abs() * 0.01
    torch.testing.assert_close(values[2], values[-1], rtol=1e-12, atol=1e-19)
    # The nonsmooth tent model is separately converged at fixed spatial width.
    densities = []
    query = torch.tensor([[0.011, 0.012, 0.013]], dtype=DTYPE)
    for order in (2, 6, 12, 24, 48):
        attachment, vertices = _tetra(order)
        densities.append(
            sample_material_density_reference(
                attachment.evaluate(vertices), query, kernel_width_m=0.014, role_count=2
            )[0, 1]
        )
    # Piecewise tent quadrature can refine nonmonotonically (order 6 is worse
    # than order 2 here). The retained intermediate errors must not be hidden.
    assert (densities[3] - densities[-1]).abs() < (densities[2] - densities[-1]).abs()
    assert (densities[3] - densities[-1]).abs() < (densities[0] - densities[-1]).abs() * 0.1


def test_attachment_copy_identity_mutation_and_fresh_optimizer_graphs():
    topology = torch.tensor([[0, 1, 2, 3]])
    roles = torch.tensor([1])
    attachment = prepare_tetrahedral_attachment(
        topology, roles, vertex_count=4, source_identity="native-heart-A"
    )
    _, vertices = _tetra()
    topology[0, 0], roles[0] = 3, 0
    assert attachment.topology[0, 0] == 0
    exposed = attachment.topology
    exposed.zero_()
    for shift in (0.0, 0.001):
        current = (vertices + shift).detach().requires_grad_()
        points = attachment.evaluate(current, source_identity="native-heart-A")
        points.positions_m.square().sum().backward()
        assert current.grad.abs().sum() > 0
        points.role_ids.zero_()
        assert attachment.evaluate(current).role_ids.unique().tolist() == [1]
    with pytest.raises(ValueError, match="Source identity"):
        attachment.evaluate(vertices, source_identity="different-heart")
    attachment._bary[0, 0] += 0.1
    with pytest.raises(RuntimeError, match="mutated"):
        attachment.evaluate(vertices)


def test_out_of_domain_mass_is_explicitly_lost_and_empty_sources_work():
    p = MaterialPoints(
        torch.tensor([[0.0, 0.0, 0.0]], dtype=DTYPE),
        torch.ones(1, dtype=DTYPE),
        torch.tensor([0]),
        torch.tensor([0]),
        "boundary",
    )
    density = deposit_material_points(
        p, origin_m=(0.0,) * 3, spacing_m=1.0, shape=(2,) * 3, role_count=1
    )
    torch.testing.assert_close(density.sum(), torch.tensor(0.125, dtype=DTYPE))
    empty = MaterialPoints(
        p.positions_m[:0],
        p.volume_weights_m3[:0],
        p.role_ids[:0],
        p.source_element_ids[:0],
        "empty",
    )
    assert (
        deposit_material_points(
            empty, origin_m=(0.0,) * 3, spacing_m=1.0, shape=(2,) * 3, role_count=1
        ).sum()
        == 0
    )


@pytest.mark.parametrize("order", [0, -1, True, 1.2])
def test_invalid_quadrature_order_rejected(order):
    with pytest.raises(ValueError, match="quadrature_order"):
        _tetra(order)


def test_translation_preserves_interior_mass_and_geometry_validation():
    attachment, vertices = _tetra(3)
    expected = torch.tensor(0.02**3 / 6, dtype=DTYPE)
    for translation in (
        torch.zeros(3, dtype=DTYPE),
        torch.tensor([0.0043, -0.0017, 0.0079], dtype=DTYPE),
    ):
        points = attachment.evaluate(vertices + translation, validate_geometry=True)
        density = deposit_material_points(
            points, origin_m=(-0.03,) * 3, spacing_m=0.008, shape=(12,) * 3, role_count=2
        )
        torch.testing.assert_close(density.sum() * 0.008**3, expected)
    collapsed = vertices.clone()
    collapsed[3] = collapsed[0]
    with pytest.raises(ValueError, match="nondegenerate"):
        attachment.evaluate(collapsed, validate_geometry=True)
    leaflet, triangle = _leaflet()
    with pytest.raises(ValueError, match="positive"):
        leaflet.evaluate(triangle, -0.002, validate_geometry=True)
    with pytest.raises(ValueError, match="vertex count"):
        attachment.evaluate(vertices[:3])


@pytest.mark.parametrize("kind", ["vertices", "thickness"])
def test_mutation_between_forward_and_backward_rejected(kind):
    attachment, vertices = _leaflet()
    vertices = vertices.requires_grad_()
    thickness = torch.tensor(0.002, dtype=DTYPE, requires_grad=True)
    points = attachment.evaluate(vertices, thickness)
    loss = points.positions_m.square().sum() + points.volume_weights_m3.sum()
    with torch.no_grad():
        if kind == "vertices":
            vertices.add_(0.001)
        else:
            thickness.add_(0.001)
    with pytest.raises(RuntimeError, match=r"modified by an inplace operation|modified inplace"):
        loss.backward()


def test_literal_slab_axes_reference_and_invalid_setup():
    center = torch.zeros(3, dtype=DTYPE)
    normal = torch.tensor([0.0, 0.0, 1.0], dtype=DTYPE)
    readout = torch.tensor([1.0, 0.0, 5e-7], dtype=DTYPE)
    kwargs = dict(matrix=(2, 3), fov_m=(0.02, 0.03), thickness_m=0.008, subsamples=2)
    literal = tensor_slab_coordinates(center, normal, readout, preserve_axes=True, **kwargs)
    u = (torch.arange(3, dtype=DTYPE) - 1) * 0.01
    v = (torch.arange(2, dtype=DTYPE) - 0.5) * 0.01
    w = torch.tensor([-0.002, 0.002], dtype=DTYPE)
    expected = (
        center
        + u[None, None, :, None] * readout
        + v[None, :, None, None] * torch.linalg.cross(normal, readout)
        + w[:, None, None, None] * normal
    )
    torch.testing.assert_close(literal, expected, rtol=0, atol=0)
    for invalid in (normal, center, normal * torch.nan):
        with pytest.raises(ValueError, match="nonzero, nonparallel"):
            tensor_slab_coordinates(center, normal, invalid, **kwargs)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA hardware unavailable for tensor geometry parity"
)
def test_cuda_current_stream_geometry_slab_and_density_parity():
    def execute(device):
        topology = torch.tensor([[0, 1, 2, 3]], device=device)
        roles = torch.tensor([1], device=device)
        tetra = prepare_tetrahedral_attachment(topology, roles, vertex_count=4, quadrature_order=3)
        _, host_vertices = _tetra()
        vertices = host_vertices.to(device).requires_grad_()
        leaflet, host_triangle = _leaflet()
        leaflet = prepare_leaflet_attachment(
            leaflet.topology.to(device), torch.tensor([2], device=device), vertex_count=3
        )
        triangle = host_triangle.to(device).requires_grad_()
        thickness = torch.tensor(0.0017, dtype=DTYPE, device=device, requires_grad=True)
        center = torch.tensor([0.0, 0.0, 0.013], dtype=DTYPE, device=device, requires_grad=True)
        normal = torch.tensor([0.02, 0.03, 1.0], dtype=DTYPE, device=device, requires_grad=True)
        signal = torch.tensor(0.8 + 0.3j, dtype=torch.complex128, device=device, requires_grad=True)
        heart = tetra.evaluate(vertices)
        shell = leaflet.evaluate(triangle, thickness)
        density = deposit_material_points(
            heart,
            origin_m=(-0.02,) * 3,
            spacing_m=0.009,
            shape=(8,) * 3,
            values=signal.expand(len(heart.positions_m)),
        )[0]
        shell_density = deposit_material_points(
            shell, origin_m=(-0.02,) * 3, spacing_m=0.009, shape=(8,) * 3, role_count=3
        )[2]
        slab = tensor_slab_coordinates(
            center,
            normal,
            (1.0, 0.0, 0.0),
            matrix=(4, 5),
            fov_m=(0.04, 0.05),
            thickness_m=thickness,
            validate_axes=False,
        )
        pattern = torch.arange(8**3, dtype=DTYPE, device=device).sin().reshape(8, 8, 8)
        loss = ((density.real + shell_density) * pattern).sum() + slab.square().sum()
        gradients = torch.autograd.grad(
            loss, (vertices, triangle, thickness, center, normal, signal)
        )
        return [
            density.detach().cpu(),
            shell_density.detach().cpu(),
            slab.detach().cpu(),
            *[g.cpu() for g in gradients],
        ]

    reference = execute("cpu")
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        actual = execute("cuda:0")
    stream.synchronize()
    for value, expected in zip(actual, reference, strict=True):
        torch.testing.assert_close(value, expected, rtol=2e-11, atol=2e-12)


def _concave_closed_surface():
    # U-shaped polygon has no star center. Exact volume is the union of three
    # disjoint rectangular prisms, providing an independent integral reference.
    xy = [[0, 0], [3, 0], [3, 3], [2, 3], [2, 1], [1, 1], [1, 3], [0, 3]]
    # Consistent nonoverlapping triangulation of the original U polygon.
    flat = [[0, 1, 4], [0, 4, 5], [0, 5, 7], [5, 6, 7], [1, 2, 4], [2, 3, 4]]
    vertices = torch.tensor([[x, y, z] for z in (0, 1) for x, y in xy], dtype=DTYPE)
    faces = [[a, c, b] for a, b, c in flat] + [[a + 8, b + 8, c + 8] for a, b, c in flat]
    for i in range(8):
        j = (i + 1) % 8
        faces.extend([[i, j, j + 8], [i, j + 8, i + 8]])
    return vertices, torch.tensor(faces)


def _box_tent_density(query, width):
    def cdf(x):
        return torch.where(
            x < 0, 0.5 * (x + 1).clamp(0, 1).square(), 1 - 0.5 * (1 - x).clamp(0, 1).square()
        )

    result = query.new_zeros(query.shape[:-1])
    for low, high in [([0, 0, 0], [3, 1, 1]), ([0, 1, 0], [1, 3, 1]), ([2, 1, 0], [3, 3, 1])]:
        low, high = query.new_tensor(low), query.new_tensor(high)
        result = result + (cdf((query - low) / width) - cdf((query - high) / width)).prod(-1)
    return result
