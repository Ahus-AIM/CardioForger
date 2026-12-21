"""Independent ownership references and continuous endpoint/field derivatives."""

from itertools import pairwise

import pytest
import torch

from cardioforger.imaging.mr.tensor_slab_partition import (
    IntervalPaint,
    partition_slab,
)

DTYPE = torch.float64


def _intervals(enter, exit, valid=None):
    enter = torch.as_tensor(enter, dtype=DTYPE)
    exit = torch.as_tensor(exit, dtype=DTYPE)
    if valid is None:
        valid = torch.ones_like(enter, dtype=torch.bool)
    return enter, exit, torch.as_tensor(valid, dtype=torch.bool)


def _reference(low, high, base, ids, paints):
    """Scalar interval-membership oracle; no event sweep or candidate helpers."""
    lengths = low.new_zeros((len(low), len(ids)))
    regions = low.new_zeros((len(low), 1 + len(paints)))
    for ray in range(len(low)):
        lo, hi = float(low[ray]), float(high[ray])
        if hi <= lo:
            continue
        points = {lo, hi}
        for paint in paints:
            enter, exit, valid = paint.intervals
            for a, b, ok in zip(enter[ray], exit[ray], valid[ray], strict=True):
                if ok and torch.isfinite(a) and torch.isfinite(b) and b > a:
                    points.update((max(lo, min(hi, float(a))), max(lo, min(hi, float(b)))))
        points = sorted(points)
        for a, b in pairwise(points):
            middle = (a + b) * 0.5
            owner, region = int(base[ray]), 0
            for index, paint in enumerate(paints, 1):
                enter, exit, valid = paint.intervals
                if owner in paint.eligible_part_ids and any(
                    ok and float(left) < middle < float(right)
                    for left, right, ok in zip(enter[ray], exit[ray], valid[ray], strict=True)
                ):
                    owner, region = paint.target_part_id, index
            lengths[ray, ids.index(owner)] += b - a
            regions[ray, region] += b - a
    return lengths, regions


def _fd(function, value, direction, *, step=1e-6):
    analytic = (torch.autograd.grad(function(value), value)[0] * direction).sum()
    numeric = (
        function(value.detach() + step * direction) - function(value.detach() - step * direction)
    ) / (2 * step)
    torch.testing.assert_close(analytic, numeric, rtol=1e-6, atol=1e-9)
    return analytic


def test_ordered_union_overlap_nested_duplicate_clipped_and_protected_native():
    low = torch.tensor([-1.0, -1.0, -1.0], dtype=DTYPE)
    high = torch.tensor([1.0, 1.0, 1.0], dtype=DTYPE)
    paints = [
        IntervalPaint(
            "AV", 4, (0, 4), _intervals([[-2, -0.5, -0.5, 0.2]] * 3, [[-0.6, 0.4, 0.4, 0.3]] * 3)
        ),
        IntervalPaint("MV", 5, (0, 4), _intervals([[0.1, 0.5]] * 3, [[0.6, 2]] * 3)),
        IntervalPaint("repaint", 5, (5,), _intervals([[0.3]] * 3, [[0.7]] * 3)),
        IntervalPaint("ineligible", 4, (), _intervals([[-1.0]] * 3, [[1.0]] * 3)),
    ]
    base = torch.tensor([0, 9, 4])
    result = partition_slab(low, high, base_part_id=base, part_ids=(9, 5, 0, 4), paints=paints)
    lengths, regions = _reference(low, high, base, (9, 5, 0, 4), paints)
    torch.testing.assert_close(result.material_lengths, lengths)
    torch.testing.assert_close(result.region_lengths, regions)
    torch.testing.assert_close(result.material_fractions, lengths / 2)
    torch.testing.assert_close(result.region_fractions.sum(1), torch.ones(3, dtype=DTYPE))
    torch.testing.assert_close(result.material_lengths[1], torch.tensor([2, 0, 0, 0], dtype=DTYPE))
    assert result.region_names == ("base", "AV", "MV", "repaint", "ineligible")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_random_event_sweep_against_independent_scalar_oracle(dtype):
    generator = torch.Generator().manual_seed(534)
    low = torch.full((7,), -0.7, dtype=dtype)
    high = torch.full((7,), 0.9, dtype=dtype)
    paints = []
    for i, eligible in enumerate(((0,), (0, 1), (0, 2), (1, 2, 3)), 1):
        a = torch.randn(7, 11, generator=generator, dtype=dtype)
        b = a + torch.rand(7, 11, generator=generator, dtype=dtype) * 0.4
        paints.append(IntervalPaint(str(i), i, eligible, (a, b, a > -1.3)))
    result = partition_slab(low, high, base_part_id=0, part_ids=tuple(range(5)), paints=paints)
    expected, regions = _reference(low, high, torch.zeros(7), tuple(range(5)), paints)
    torch.testing.assert_close(result.material_lengths, expected, atol=2e-7, rtol=1e-6)
    torch.testing.assert_close(result.region_lengths, regions, atol=2e-7, rtol=1e-6)


def test_thin_leaflet_not_missed_between_point_quadrature_planes():
    result = partition_slab(
        torch.tensor(-0.004, dtype=DTYPE),
        torch.tensor(0.004, dtype=DTYPE),
        base_part_id=0,
        part_ids=(0, 1),
        paints=[IntervalPaint("leaflet", 1, (0,), _intervals([[0.00001]], [[0.00003]]))],
    )
    torch.testing.assert_close(result.material_lengths[0, 1], torch.tensor(0.00002, dtype=DTYPE))
    torch.testing.assert_close(result.material_fractions[0, 1], torch.tensor(0.0025, dtype=DTYPE))


def test_endpoint_overlap_clipping_and_slab_bound_gradients():
    # Fixed branch: AV/MV overlap, AV clipped by low, MV clipped by high.
    x = torch.tensor([-0.8, 0.4, 0.2, 1.4, -0.6, 1.1], dtype=DTYPE, requires_grad=True)

    def loss(v):
        paints = [
            IntervalPaint(
                "AV", 1, (0,), (v[0:1, None], v[1:2, None], torch.ones(1, 1, dtype=torch.bool))
            ),
            IntervalPaint(
                "MV", 2, (0, 1), (v[2:3, None], v[3:4, None], torch.ones(1, 1, dtype=torch.bool))
            ),
        ]
        result = partition_slab(v[4], v[5], base_part_id=0, part_ids=(0, 1, 2), paints=paints)
        return (result.material_fractions * v.new_tensor([1, 3, 7])).sum()

    _fd(loss, x, torch.tensor([0.2, -0.3, 0.5, 0.1, -0.2, 0.4], dtype=DTYPE))
    gradient = torch.autograd.grad(loss(x), x)[0]
    assert gradient[0] == gradient[1] == gradient[3] == 0  # clipped or hidden endpoints
    assert gradient[2] != 0 and gradient[4] != 0 and gradient[5] != 0


def test_normal_scaling_slab_thickness_translation_and_reparameterization():
    x = torch.tensor([0.9, 0.8, 0.12], dtype=DTYPE, requires_grad=True)

    def value(v):
        normal_scale, thickness, translation = v.unbind()
        enter = (translation - 0.13) / normal_scale
        exit = (translation + 0.13) / normal_scale
        result = partition_slab(
            -thickness / 2,
            thickness / 2,
            base_part_id=0,
            part_ids=(0, 1),
            paints=[
                IntervalPaint(
                    "wall",
                    1,
                    (0,),
                    (enter.reshape(1, 1), exit.reshape(1, 1), torch.ones(1, 1, dtype=torch.bool)),
                )
            ],
        )
        # Position-dependent signal detects translation, unlike integrated length alone.
        positions = result.sample_points(
            v.new_zeros((1, 3)),
            torch.stack((normal_scale * 0, normal_scale * 0, normal_scale))[None],
        )
        signal = torch.where(
            result.owner_part_ids == 1, 2 + positions[..., 2], positions[..., 2] * 0
        )
        return result.integrate_samples(signal).sum()

    _fd(value, x, torch.tensor([0.3, -0.2, 0.4], dtype=DTYPE))
    assert torch.all(torch.autograd.grad(value(x), x)[0] != 0)


def test_complex_material_signal_joint_loss_and_fresh_graphs():
    geometry = torch.tensor([-0.4, 0.25], dtype=DTYPE, requires_grad=True)
    materials = torch.tensor([0.7, 1.3, 0.2], dtype=DTYPE, requires_grad=True)

    def loss(g, m):
        result = partition_slab(
            g.new_tensor(-0.8),
            g.new_tensor(0.9),
            base_part_id=2,
            part_ids=(2, 7),
            paints=[
                IntervalPaint(
                    "leaflet",
                    7,
                    (2,),
                    (g[:1, None], g[1:, None], torch.ones(1, 1, dtype=torch.bool)),
                )
            ],
        )
        signal = torch.where(result.owner_part_ids == 7, m[1], m[0]) * torch.exp(
            1j * m[2] * result.midpoints
        )
        z = result.integrate_samples(signal)
        return (z.abs().square() + z.imag * 0.37).sum()

    _fd(lambda g: loss(g, materials), geometry, geometry.new_tensor([0.31, -0.27]))
    _fd(lambda m: loss(geometry, m), materials, materials.new_tensor([0.2, -0.4, 0.3]))
    first = torch.autograd.grad(loss(geometry, materials), (geometry, materials))
    second = torch.autograd.grad(loss(geometry, materials), (geometry, materials))
    for a, b in zip(first, second, strict=True):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_invalid_empty_zero_tied_boundaries_finite_zero_gradients():
    enter = torch.tensor([[float("nan"), 0.2, 0.5, -2.0]], dtype=DTYPE, requires_grad=True)
    exit = torch.tensor([[0.4, 0.1, 0.5, -1.0]], dtype=DTYPE, requires_grad=True)
    low = torch.tensor([0.0], dtype=DTYPE, requires_grad=True)
    high = torch.tensor([1.0], dtype=DTYPE, requires_grad=True)
    result = partition_slab(
        low,
        high,
        base_part_id=0,
        part_ids=(0, 1),
        paints=[
            IntervalPaint("invalid", 1, (0,), (enter, exit, torch.ones(1, 4, dtype=torch.bool)))
        ],
    )
    torch.testing.assert_close(result.material_fractions, low.new_tensor([[1, 0]]))
    gradients = torch.autograd.grad(
        result.material_fractions.square().sum(), (enter, exit, low, high)
    )
    for gradient in gradients:
        assert torch.isfinite(gradient).all()
        assert torch.count_nonzero(gradient) == 0
    for bounds in [(0.0, 0.0), (1.0, -1.0), (float("nan"), 1.0)]:
        lo = torch.tensor(bounds[0], dtype=DTYPE, requires_grad=True)
        hi = torch.tensor(bounds[1], dtype=DTYPE, requires_grad=True)
        empty = partition_slab(lo, hi, base_part_id=0, part_ids=(0,))
        assert empty.material_lengths.sum() == empty.material_fractions.sum() == 0
        for gradient in torch.autograd.grad(empty.material_fractions.sum(), (lo, hi)):
            assert torch.isfinite(gradient).all() and gradient == 0


def test_empty_rays_empty_paint_and_channel_integrals():
    low = torch.empty(0, dtype=DTYPE)
    result = partition_slab(low, low, base_part_id=0, part_ids=(0,))
    assert result.material_lengths.shape == (0, 1)
    result = partition_slab(
        torch.zeros(2, dtype=DTYPE),
        torch.ones(2, dtype=DTYPE),
        base_part_id=0,
        part_ids=(0, 1),
        paints=[IntervalPaint("empty", 1, (0,), _intervals(torch.empty(2, 0), torch.empty(2, 0)))],
    )
    torch.testing.assert_close(result.material_lengths, torch.tensor([[1, 0], [1, 0]], dtype=DTYPE))
    values = torch.ones((*result.segment_lengths.shape, 3), dtype=DTYPE)
    torch.testing.assert_close(result.integrate_samples(values), torch.ones(2, 3, dtype=DTYPE))
    torch.testing.assert_close(
        result.integrate_samples(values, average=False), torch.ones(2, 3, dtype=DTYPE)
    )


def test_tied_union_boundary_is_explicitly_nondifferentiable_but_finite():
    def union_length(boundary):
        enter = torch.stack((boundary * 0 - 0.5, boundary * 0))[None]
        exit = torch.stack((boundary, boundary * 0 + 0.5))[None]
        result = partition_slab(
            boundary.new_tensor(-1),
            boundary.new_tensor(1),
            base_part_id=0,
            part_ids=(0, 1),
            paints=[
                IntervalPaint(
                    "touching", 1, (0,), (enter, exit, torch.ones_like(enter, dtype=torch.bool))
                )
            ],
        )
        return result.material_lengths[0, 1]

    zero = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    center = union_length(zero)
    torch.testing.assert_close(center, zero.new_tensor(1))
    assert torch.isfinite(torch.autograd.grad(center, zero)[0])
    epsilon = 1e-5
    left = (center.detach() - union_length(zero.detach() - epsilon)) / epsilon
    right = (union_length(zero.detach() + epsilon) - center.detach()) / epsilon
    torch.testing.assert_close(left, zero.new_tensor(1))
    torch.testing.assert_close(right, zero.new_tensor(0))


def test_complete_endpoint_and_slab_jacobian_away_from_branch_crossings():
    values = torch.tensor([-0.55, 0.31, -0.12, 0.71, -0.8, 0.9], dtype=DTYPE, requires_grad=True)

    def evaluate(v):
        valid = torch.ones(1, 1, dtype=torch.bool)
        result = partition_slab(
            v[4],
            v[5],
            base_part_id=0,
            part_ids=(0, 1, 2),
            paints=[
                IntervalPaint("first", 1, (0,), (v[:1, None], v[1:2, None], valid)),
                IntervalPaint("second", 2, (0, 1), (v[2:3, None], v[3:4, None], valid)),
            ],
        )
        return result.material_lengths, result.material_fractions, result.region_fractions

    assert torch.autograd.gradcheck(evaluate, (values,), eps=1e-6, atol=1e-8, rtol=1e-6)


@pytest.mark.parametrize("port", ["low", "high", "enter", "exit", "valid", "base"])
@pytest.mark.parametrize("empty", [False, True])
def test_caller_input_mutation_before_backward_is_rejected(port, empty):
    low = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    high = torch.tensor(2.0, dtype=DTYPE, requires_grad=True)
    enter = torch.full((1, 0 if empty else 1), 0.3, dtype=DTYPE, requires_grad=True)
    exit = torch.full_like(enter, 1.7, requires_grad=True)
    valid = torch.ones_like(enter, dtype=torch.bool)
    base = torch.tensor([0])
    result = partition_slab(
        low,
        high,
        base_part_id=base,
        part_ids=(0, 1),
        paints=[IntervalPaint("test", 1, (0,), (enter, exit, valid))],
    )
    inputs = {"low": low, "high": high, "enter": enter, "exit": exit, "valid": valid, "base": base}
    with torch.no_grad():
        if port == "valid":
            inputs[port].logical_not_()
        else:
            inputs[port].add_(1 if port == "base" else 0.1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.material_fractions.square().sum().backward()


@pytest.mark.parametrize("port", ["low", "high"])
def test_bound_only_partition_preserves_input_version_checks(port):
    low = torch.tensor(0.0, dtype=DTYPE, requires_grad=True)
    high = torch.tensor(2.0, dtype=DTYPE, requires_grad=True)
    result = partition_slab(low, high, base_part_id=0, part_ids=(0,))
    with torch.no_grad():
        (low if port == "low" else high).add_(0.1)
    with pytest.raises(RuntimeError, match="modified by an inplace operation"):
        result.material_lengths.sum().backward()


@pytest.mark.parametrize(
    "change", ["names", "ids", "eligible", "shape", "dtype", "base", "base_tensor"]
)
def test_input_contract_rejections(change):
    low, high = torch.zeros(1, dtype=DTYPE), torch.ones(1, dtype=DTYPE)
    paint = IntervalPaint("paint", 1, (0,), _intervals([[0.2]], [[0.4]]))
    ids, base = (0, 1), 0
    if change == "names":
        paint = IntervalPaint("base", 1, (0,), paint.intervals)
    elif change == "ids":
        ids = (0, 0)
    elif change == "eligible":
        paint = IntervalPaint("paint", 1, (9,), paint.intervals)
    elif change == "shape":
        high = torch.ones(2, dtype=DTYPE)
    elif change == "dtype":
        high = high.float()
    elif change == "base":
        base = 9
    elif change == "base_tensor":
        base = torch.tensor([9])
    with pytest.raises(ValueError):
        partition_slab(low, high, base_part_id=base, part_ids=ids, paints=[paint])
