"""Exact point identity survives changing carrier/receiver source partitions."""

import pytest
import torch

from cardioforger.imaging.us.harmonic_geometry_cache import PointGeometryCache


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_point_cache_reuses_exact_fields_after_source_reordering(device):
    q = torch.tensor(
        [
            [0.001, 0, 0.04],
            [0.002, 0, 0.045],
            [-0.001, 0, 0.05],
            [0.003, 0.001, 0.06],
            [0.005, 0, 0.07],
        ],
        dtype=torch.float32,
        device=device,
    )
    calls = []

    def build(points):
        calls.append(len(points))
        return (
            torch.zeros((len(points), 3), dtype=torch.float64, device=device),
            points.double().square(),
            points.float().cos(),
            points.float().sin(),
        )

    cache = PointGeometryCache(q, 1 << 20, zero_fields=(0,))
    cache.get(q[:3], build)
    cache.get(q[3:], build)
    reordered = q[torch.tensor([4, 0, 2], device=device)]
    actual = cache.get(reordered, build)
    assert calls == [3, 2]
    expected = build(reordered)
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b)
    assert cache.statistics["host_hits"] == 1
    assert cache.bytes <= 1 << 20
    outside = q[:1] + 0.123
    for a, b in zip(cache.get(outside, build), build(outside), strict=True):
        assert torch.equal(a, b)
    assert cache.statistics["unknown_coordinate_queries"] == 1


def test_tiny_budget_retains_uncached_reference():
    q = torch.ones((2, 3))
    cache = PointGeometryCache(q, 1)

    def build(points):
        return (points.square(),)

    assert torch.equal(cache.get(q, build)[0], q.square())
    assert cache.disabled
    assert cache.bytes == 0
