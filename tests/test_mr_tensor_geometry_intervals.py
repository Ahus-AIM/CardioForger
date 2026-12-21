"""Exact physical triangle ray intervals and independent distance controls."""

import math

import pytest
import torch

from cardioforger.imaging.mr.tensor_geometry_intervals import (
    PRIMITIVE_NAMES,
    triangle_ray_intervals,
    triangle_ray_intervals_paired,
    triangle_ray_membership_reference,
)

DTYPE = torch.float64


def _triangle():
    return torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=DTYPE)


def _membership(intervals, parameter):
    low, high, valid = intervals
    return (
        (parameter[None, :, None] >= low[:, None])
        & (parameter[None, :, None] <= high[:, None])
        & valid[:, None]
    ).any(-1)


@pytest.mark.parametrize(
    "kind,origin,primitive,half_width",
    [
        ("face", [0.25, 0.25, -1.0], 0, 0.1),
        ("edge", [0.5, -0.06, -1.0], 1, 0.08),
        ("vertex", [-0.03, -0.04, -1.0], 4, math.sqrt(0.1**2 - 0.03**2 - 0.04**2)),
    ],
)
def test_analytic_face_edge_vertex_intervals(kind, origin, primitive, half_width):
    o = torch.tensor([origin], dtype=DTYPE)
    d = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    enter, exit, valid = triangle_ray_intervals_paired(o, d, _triangle()[None], 0.2)
    assert valid[0, primitive]
    torch.testing.assert_close(
        enter[0, primitive], torch.tensor(1 - half_width, dtype=DTYPE), rtol=2e-14, atol=1e-14
    )
    torch.testing.assert_close(
        exit[0, primitive], torch.tensor(1 + half_width, dtype=DTYPE), rtol=2e-14, atol=1e-14
    )
    assert PRIMITIVE_NAMES[primitive].startswith(kind if kind != "edge" else "edge")
    assert valid.sum() == 1
    assert torch.isfinite(enter).all() and torch.isfinite(exit).all()
    assert bool((enter[~valid] == 0).all()) and bool((exit[~valid] == 0).all())


def test_parallel_inside_and_outside_plane_are_finite_and_correct():
    triangle = _triangle()
    faces = torch.tensor([[0, 1, 2]])
    origins = torch.tensor([[-0.5, 0.2, 0.05], [-0.5, 0.2, 0.2]], dtype=DTYPE, requires_grad=True)
    directions = torch.tensor([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0]], dtype=DTYPE, requires_grad=True)
    intervals = triangle_ray_intervals(origins, directions, triangle, faces, 0.2)
    torch.testing.assert_close(intervals[0][0, 0], torch.tensor(0.5, dtype=DTYPE))
    torch.testing.assert_close(intervals[1][0, 0], torch.tensor(1.3, dtype=DTYPE))
    assert not intervals[2][1].any()
    parameter = torch.linspace(0.2, 1.6, 701, dtype=DTYPE)
    reference = triangle_ray_membership_reference(
        origins, directions, triangle, faces, 0.2, parameter
    )
    assert torch.equal(_membership(intervals, parameter), reference)
    gradients = torch.autograd.grad((intervals[0] + intervals[1]).sum(), (origins, directions))
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


def test_arbitrary_direction_magnitude_and_sign_preserve_physical_parameter():
    triangle = _triangle()[None]
    origin = torch.tensor([[0.25, 0.25, -1.0]], dtype=DTYPE)
    direction = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    first = triangle_ray_intervals_paired(origin, direction, triangle, 0.2)
    for scale in (0.003, 2.7, -2.3, 1e-200, 1e200):
        result = triangle_ray_intervals_paired(origin, direction * scale, triangle, 0.2)
        assert torch.equal(result[2], first[2])
        valid = result[2]
        low, high = (
            (first[0] / scale, first[1] / scale)
            if scale > 0
            else (first[1] / scale, first[0] / scale)
        )
        torch.testing.assert_close(result[0][valid], low[valid], rtol=2e-13, atol=0)
        torch.testing.assert_close(result[1][valid], high[valid], rtol=2e-13, atol=0)


def test_edge_parallel_and_distant_origin_quadratics_do_not_cancel_radius():
    triangle = _triangle()[None]
    ray = torch.tensor([[-0.5, -0.06, 0.05]], dtype=DTYPE)
    direction = torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE)
    result = triangle_ray_intervals_paired(ray, direction, triangle, 0.2)
    assert result[2][0, 1]
    torch.testing.assert_close(result[0][0, 1], torch.tensor(0.5, dtype=DTYPE))
    torch.testing.assert_close(result[1][0, 1], torch.tensor(1.5, dtype=DTYPE))
    origin = torch.tensor([[-0.03, -0.04, -1e6]], dtype=DTYPE)
    sphere = triangle_ray_intervals_paired(
        origin, torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE), triangle, 0.2
    )
    half = math.sqrt(0.1**2 - 0.03**2 - 0.04**2)
    torch.testing.assert_close(
        sphere[0][0, 4], torch.tensor(1e6 - half, dtype=DTYPE), rtol=0, atol=2e-10
    )
    torch.testing.assert_close(
        sphere[1][0, 4], torch.tensor(1e6 + half, dtype=DTYPE), rtol=0, atol=2e-10
    )


def test_tangency_zero_thickness_and_zero_direction_have_safe_placeholders():
    triangle = _triangle()[None].expand(3, -1, -1).clone().requires_grad_()
    origins = torch.tensor(
        [[-0.1, 0.0, -1.0], [0.2, 0.2, -1.0], [0.2, 0.2, 0.0]], dtype=DTYPE, requires_grad=True
    )
    directions = torch.tensor(
        [[0.0, 0.0, 1.0], [0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=DTYPE, requires_grad=True
    )
    thickness = torch.tensor([0.2, 0.0, 0.2], dtype=DTYPE, requires_grad=True)
    result = triangle_ray_intervals_paired(origins, directions, triangle, thickness)
    assert result[2][0, 4]
    torch.testing.assert_close(result[0][0, 4], result[1][0, 4])
    assert result[2][1, 0]
    torch.testing.assert_close(result[0][1, 0], result[1][1, 0])
    assert not result[2][2].any()
    gradients = torch.autograd.grad(
        (result[0] + result[1]).sum(), (origins, directions, triangle, thickness)
    )
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


@pytest.mark.parametrize("collapse", ["segment", "point"])
def test_degenerate_triangle_hulls_use_exact_capsules_or_balls(collapse):
    triangle = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=DTYPE)
    if collapse == "point":
        triangle.zero_()
    origin = (
        torch.tensor([[1.5, 0.06, -1.0]], dtype=DTYPE)
        if collapse == "segment"
        else torch.tensor([[0.03, 0.04, -1.0]], dtype=DTYPE)
    )
    direction = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    intervals = triangle_ray_intervals_paired(origin, direction, triangle[None], 0.2)
    assert not intervals[2][0, 0]
    assert intervals[2].any()
    parameter = torch.linspace(0.7, 1.3, 1001, dtype=DTYPE)
    expected = triangle_ray_membership_reference(
        origin, direction, triangle, torch.tensor([[0, 1, 2]]), 0.2, parameter
    )
    assert torch.equal(_membership(intervals, parameter), expected)
    assert torch.isfinite(intervals[0]).all() and torch.isfinite(intervals[1]).all()


def test_dense_chunks_match_paired_layout_and_independent_full_distance_union():
    generator = torch.Generator().manual_seed(318)
    vertices = torch.rand((12, 3), generator=generator, dtype=DTYPE)
    faces = torch.arange(12).reshape(4, 3)
    origins = torch.rand((9, 3), generator=generator, dtype=DTYPE) - 0.2
    directions = torch.randn((9, 3), generator=generator, dtype=DTYPE)
    thickness = torch.tensor([0.12, 0.08, 0.2, 0.16], dtype=DTYPE)
    dense = triangle_ray_intervals(origins, directions, vertices, faces, thickness, pair_budget=7)
    paired = triangle_ray_intervals_paired(
        origins[:, None].expand(-1, 4, -1).reshape(-1, 3),
        directions[:, None].expand(-1, 4, -1).reshape(-1, 3),
        vertices[faces][None].expand(9, -1, -1, -1).reshape(-1, 3, 3),
        thickness[None].expand(9, -1).reshape(-1),
    )
    for actual, reference in zip(dense, paired, strict=True):
        torch.testing.assert_close(actual, reference.reshape(9, 28), rtol=1e-14, atol=1e-14)
    parameter = torch.linspace(-1.0, 2.0, 1001, dtype=DTYPE)
    reference = triangle_ray_membership_reference(
        origins, directions, vertices, faces, thickness, parameter, pair_budget=71
    )
    assert torch.equal(_membership(dense, parameter), reference)


@pytest.mark.parametrize(
    "origin,primitive",
    [
        (torch.tensor([0.25, 0.25, -1.0], dtype=DTYPE), 0),
        (torch.tensor([0.5, -0.06, -1.0], dtype=DTYPE), 1),
        (torch.tensor([-0.03, -0.04, -1.0], dtype=DTYPE), 4),
    ],
)
def test_endpoint_geometry_all_input_blocks_match_directional_finite_differences(origin, primitive):
    origins = origin[None].requires_grad_()
    directions = torch.tensor([[0.0, 0.0, 1.3]], dtype=DTYPE, requires_grad=True)
    vertices = _triangle().requires_grad_()
    thickness = torch.tensor(0.2, dtype=DTYPE, requires_grad=True)
    variables = (origins, directions, vertices, thickness)

    def objective(values):
        o, d, v, h = values
        low, high, valid = triangle_ray_intervals_paired(o, d, v[None], h)
        assert valid[0, primitive]
        return 0.37 * low[0, primitive] + 0.83 * high[0, primitive]

    gradients = torch.autograd.grad(objective(variables), variables)
    assert all(bool(torch.isfinite(g).all()) and g.norm() > 0 for g in gradients)
    perturbations = [
        torch.arange(value.numel(), dtype=DTYPE).add(0.4).sin().reshape_as(value) * 0.1
        for value in variables
    ]
    step = 1e-6
    for index, perturbation in enumerate(perturbations):
        plus = [value.detach() for value in variables]
        minus = list(plus)
        plus[index] = plus[index] + step * perturbation
        minus[index] = minus[index] - step * perturbation
        numeric = (objective(plus) - objective(minus)) / (2 * step)
        analytic = (gradients[index] * perturbation).sum()
        torch.testing.assert_close(analytic, numeric, rtol=3e-5, atol=1e-9)


def test_overlap_raw_primitives_are_unmerged_and_exact_thin_film_partition():
    from cardioforger.imaging.mr.tensor_slab_partition import (
        IntervalPaint,
        partition_slab,
    )

    vertices = _triangle()
    faces = torch.tensor([[0, 1, 2], [0, 1, 2]])
    origin = torch.tensor([[0.25, 0.25, 0.0]], dtype=DTYPE)
    direction = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    thickness = torch.tensor(0.00045, dtype=DTYPE, requires_grad=True)
    intervals = triangle_ray_intervals(origin, direction, vertices, faces, thickness)
    assert intervals[0].shape == (1, 14)
    result = partition_slab(
        torch.tensor(-0.004, dtype=DTYPE),
        torch.tensor(0.004, dtype=DTYPE),
        base_part_id=131,
        part_ids=(131, 2601),
        paints=[IntervalPaint("AV", 2601, (131,), intervals)],
    )
    fraction = result.material_fractions[0, 1]
    torch.testing.assert_close(
        fraction, torch.tensor(0.00045 / 0.008, dtype=DTYPE), rtol=1e-13, atol=1e-15
    )
    derivative = torch.autograd.grad(fraction, thickness)[0]
    torch.testing.assert_close(derivative, torch.tensor(125.0, dtype=DTYPE), rtol=1e-13, atol=1e-12)


@pytest.mark.parametrize("rays,face_count", [(0, 1), (3, 0), (0, 0)])
def test_empty_layout_is_preserved(rays, face_count):
    o = torch.zeros((rays, 3), dtype=DTYPE)
    d = torch.ones_like(o)
    faces = torch.tensor([[0, 1, 2]])[:face_count]
    result = triangle_ray_intervals(o, d, _triangle(), faces, 0.1)
    assert all(value.shape == (rays, 7 * face_count) for value in result)
    assert torch.isfinite(result[0]).all() and torch.isfinite(result[1]).all()


def test_source_storage_mutation_and_fresh_graphs():
    origins = torch.tensor([[0.25, 0.25, -1.0]], dtype=DTYPE)
    directions = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    faces = torch.tensor([[0, 1, 2]])
    for change in (0.0, 0.01):
        vertices = (_triangle() + change).requires_grad_()
        low, high, _valid = triangle_ray_intervals(origins, directions, vertices, faces, 0.2)
        (low + high).sum().backward()
        assert torch.isfinite(vertices.grad).all() and vertices.grad.norm() > 0
    vertices = _triangle().requires_grad_()
    low, high, _ = triangle_ray_intervals(origins, directions, vertices, faces, 0.2)
    with torch.no_grad():
        vertices.add_(0.01)
    with pytest.raises(RuntimeError, match="modified"):
        (low + high).sum().backward()


def _single_face_endpoint_objective(origins, directions, triangle, thickness):
    low, high, valid = triangle_ray_intervals_paired(origins, directions, triangle, thickness)
    # A single triangle plus a ball is convex, so its nonempty line section is
    # one interval. This test-only oracle bounds that section; production leaves
    # the general multi-face union to the acquisition partition.
    enter = torch.where(valid, low, float("inf")).amin(-1)
    exit = torch.where(valid, high, -float("inf")).amax(-1)
    assert bool(valid.any(-1).all())
    return (0.37 * enter + 0.83 * exit).sum()


def test_parallel_physical_union_endpoint_all_blocks_have_finite_difference_derivatives():
    values = (
        torch.tensor([[-0.5, 0.2, 0.05]], dtype=DTYPE, requires_grad=True),
        torch.tensor([[1.0, 0.0, 0.0]], dtype=DTYPE, requires_grad=True),
        _triangle()[None].requires_grad_(),
        torch.tensor(0.2, dtype=DTYPE, requires_grad=True),
    )
    gradients = torch.autograd.grad(_single_face_endpoint_objective(*values), values)
    assert all(bool(torch.isfinite(g).all()) and g.norm() > 0 for g in gradients)
    for index, value in enumerate(values):
        delta = torch.arange(value.numel(), dtype=DTYPE).add(0.7).cos().reshape_as(value) * 0.1
        plus, minus = [v.detach() for v in values], [v.detach() for v in values]
        plus[index] = plus[index] + 1e-6 * delta
        minus[index] = minus[index] - 1e-6 * delta
        finite = (
            _single_face_endpoint_objective(*plus) - _single_face_endpoint_objective(*minus)
        ) / 2e-6
        torch.testing.assert_close((gradients[index] * delta).sum(), finite, rtol=3e-5, atol=1e-9)


@pytest.mark.parametrize("kind", ["segment", "point"])
def test_degenerate_hull_rigid_motion_and_thickness_fd_on_preserved_degenerate_branch(kind):
    base = torch.tensor([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=DTYPE)
    if kind == "point":
        base.zero_()
    origin = (
        torch.tensor([[1.5, 0.06, -1.0]], dtype=DTYPE)
        if kind == "segment"
        else torch.tensor([[0.03, 0.04, -1.0]], dtype=DTYPE)
    )
    direction = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE)
    parameter = torch.tensor([0.0, 0.0, 0.0, 0.2], dtype=DTYPE, requires_grad=True)

    def objective(p):
        return _single_face_endpoint_objective(origin, direction, (base + p[:3])[None], p[3])

    gradient = torch.autograd.grad(objective(parameter), parameter)[0]
    assert bool(torch.isfinite(gradient).all()) and gradient.norm() > 0
    delta = torch.tensor([0.03, -0.04, 0.02, 0.07], dtype=DTYPE)
    finite = (
        objective(parameter.detach() + 1e-6 * delta) - objective(parameter.detach() - 1e-6 * delta)
    ) / 2e-6
    torch.testing.assert_close((gradient * delta).sum(), finite, rtol=3e-5, atol=1e-9)


def test_fp32_paired_values_and_finite_gradients_with_physical_metre_scale():
    triangle = (
        (_triangle() * 0.02 + torch.tensor([0.01, -0.04, 0.04], dtype=DTYPE))
        .float()[None]
        .requires_grad_()
    )
    origin = torch.tensor([[0.015, -0.035, 0.0392]], dtype=torch.float32, requires_grad=True)
    direction = torch.tensor([[0.0, 0.0, 1.0]], dtype=torch.float32, requires_grad=True)
    thickness = torch.tensor(0.00045, dtype=torch.float32, requires_grad=True)
    low, high, valid = triangle_ray_intervals_paired(origin, direction, triangle, thickness)
    assert valid[0, 0]
    distance = triangle[0, 0, 2] - origin[0, 2]
    torch.testing.assert_close(low[0, 0], distance - thickness / 2, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(high[0, 0], distance + thickness / 2, rtol=1e-6, atol=1e-10)
    gradient = torch.autograd.grad((low + high).sum(), (origin, direction, triangle, thickness))
    assert all(bool(torch.isfinite(g).all()) for g in gradient)


@pytest.mark.parametrize("which", ["origins", "directions", "triangle", "thickness"])
@pytest.mark.parametrize("bad_value", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_paired_inputs_have_finite_zero_outputs_and_all_input_vjps(which, bad_value):
    values = {
        "origins": torch.tensor([[0.25, 0.25, -1.0]], dtype=DTYPE),
        "directions": torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE),
        "triangle": _triangle()[None],
        "thickness": torch.tensor([0.2], dtype=DTYPE),
    }
    values[which].reshape(-1)[0] = bad_value
    inputs = tuple(value.requires_grad_() for value in values.values())
    low, high, valid = triangle_ray_intervals_paired(*inputs)
    assert not valid.any()
    assert bool((low == 0).all()) and bool((high == 0).all())
    gradients = torch.autograd.grad((low + high).sum(), inputs)
    assert all(bool(torch.isfinite(g).all()) and bool((g == 0).all()) for g in gradients)


@pytest.mark.parametrize("which", ["zero_direction", "negative_thickness"])
def test_invalid_finite_pairs_are_sanitized_before_geometry_and_return_zero_vjps(which):
    origins = torch.tensor([[0.25, 0.25, -1.0]], dtype=DTYPE, requires_grad=True)
    directions = torch.tensor(
        [[0.0, 0.0, 0.0 if which == "zero_direction" else 1.0]], dtype=DTYPE, requires_grad=True
    )
    triangle = _triangle()[None].requires_grad_()
    thickness = torch.tensor(
        [-0.2 if which == "negative_thickness" else 0.2], dtype=DTYPE, requires_grad=True
    )
    inputs = (origins, directions, triangle, thickness)
    low, high, valid = triangle_ray_intervals_paired(*inputs)
    assert not valid.any() and bool((low == 0).all()) and bool((high == 0).all())
    gradients = torch.autograd.grad((low + high).sum(), inputs)
    assert all(bool(torch.isfinite(g).all()) and bool((g == 0).all()) for g in gradients)


@pytest.mark.parametrize("which", ["origins", "directions", "triangle", "thickness"])
def test_invalid_pair_does_not_suppress_or_contaminate_valid_rows(which):
    values = {
        "origins": torch.tensor([[0.25, 0.25, -1.0], [0.25, 0.25, -1.0]], dtype=DTYPE),
        "directions": torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=DTYPE),
        "triangle": _triangle()[None].repeat(2, 1, 1),
        "thickness": torch.tensor([0.2, 0.2], dtype=DTYPE),
    }
    values[which][0].reshape(-1)[0] = float("nan")
    inputs = tuple(value.requires_grad_() for value in values.values())
    low, high, valid = triangle_ray_intervals_paired(*inputs)
    assert not valid[0].any() and valid[1, 0]
    torch.testing.assert_close(low[1, 0], torch.tensor(0.9, dtype=DTYPE))
    torch.testing.assert_close(high[1, 0], torch.tensor(1.1, dtype=DTYPE))
    gradients = torch.autograd.grad((low + high * 0.37).sum(), inputs)
    assert all(bool(torch.isfinite(g).all()) and bool((g[0] == 0).all()) for g in gradients)
    assert all(g[1].norm() > 0 for g in gradients)


def test_dense_invalid_source_face_leaves_other_face_outputs_and_vjps_finite():
    vertices = torch.cat((_triangle(), _triangle()))
    vertices[0, 0] = float("nan")
    vertices.requires_grad_()
    origins = torch.tensor([[0.25, 0.25, -1.0]], dtype=DTYPE, requires_grad=True)
    directions = torch.tensor([[0.0, 0.0, 1.0]], dtype=DTYPE, requires_grad=True)
    thickness = torch.tensor([0.2, 0.2], dtype=DTYPE, requires_grad=True)
    faces = torch.tensor([[0, 1, 2], [3, 4, 5]])
    low, high, valid = triangle_ray_intervals(origins, directions, vertices, faces, thickness)
    assert not valid[:, :7].any() and valid[0, 7]
    gradients = torch.autograd.grad(
        (low + high * 0.37).sum(), (origins, directions, vertices, thickness)
    )
    assert all(bool(torch.isfinite(g).all()) for g in gradients)
    assert bool((gradients[2][:3] == 0).all()) and gradients[2][3:].norm() > 0
