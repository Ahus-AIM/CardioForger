import pytest
import torch

from cardioforger.imaging.us.harmonic_device_cache import DevicePointGeometryCache


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
        ),
    ],
)
def test_exact_device_fields_reorder_and_unknown_coordinates(device):
    torch.manual_seed(7)
    q = torch.randn((10000, 3), device=device)
    q[0] = 0
    duplicate = q[:5].clone()
    duplicate[0] = -0.0
    cache = DevicePointGeometryCache(torch.cat((q, duplicate)), 1 << 24)
    assert not cache.disabled and cache.statistics["hash_collisions"] == 0
    assert cache.statistics["source_points"] == len(q)
    assert cache.statistics["index_device"] == ("cuda" if device == "cuda" else "host")
    calls = []

    def build(points):
        calls.append(True)
        return (points.sin(), points.cos())

    expected = cache.get(q, build)
    rows = torch.tensor([4, 19, 0, 82, 3], device=device)
    actual = cache.get(q[rows], build)
    assert len(calls) == 1
    for a, b in zip(actual, expected, strict=True):
        assert torch.equal(a, b[rows])
    unknown = q[rows] + 0.123
    value = cache.get(unknown, build)
    assert cache.statistics["unknown_coordinate_queries"] == 1
    assert torch.equal(value[0], unknown.sin())
