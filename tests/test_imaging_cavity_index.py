"""Conservative ray candidate lists retain exact parity and immutable geometry."""

import pytest
import torch
from imaging_support import hollow_block

from cardioforger.imaging.scene.cavity_index import CavityIndex
from cardioforger.imaging.scene.solids import cavity_contains

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity index control")


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("shift", [0.0, 0.173])
def test_indexed_parity_keeps_half_open_edges_reversed_faces_and_stream(dtype, shift):
    positions, _, _, cavity = hollow_block(n=4, size_m=0.08, core=(1, 3))
    stream = torch.cuda.Stream(device="cuda:0")
    with torch.cuda.stream(stream):
        triangles = torch.tensor(positions[cavity], dtype=torch.float64, device="cuda:0") + shift
        generator = torch.Generator(device="cuda:0").manual_seed(143)
        points = torch.rand(4099, 3, dtype=dtype, device="cuda:0", generator=generator) * 0.1
        points[:7] = points.new_tensor(
            [
                [0.04] * 3,
                [0.01, 0.04, 0.04],
                [0.07, 0.04, 0.04],
                [float("nan"), 0.04, 0.04],
                [0.04, float("inf"), 0.04],
                [0.04, 0.04, -float("inf")],
                [-float("inf"), 0.04, 0.04],
            ]
        )
        points = points + shift
        for tri in (triangles, triangles[:, [0, 2, 1]]):
            index = CavityIndex(tri)
            before = tri.clone()
            # Exact YZ bin boundaries and adjacent floating point numbers remain conservative.
            values = torch.linspace(0.0, 1.0, index.shape[0], device="cuda:0")
            edge = points.new_tensor(index.origin[0]) + values * (
                index.spacing[0] * (index.shape[0] - 1)
            )
            points[7 : 7 + len(edge), 1] = edge
            expected = cavity_contains(points, tri, backend="torch")
            assert torch.equal(index.contains(points), expected)
            assert index.contains(points[:0]).shape == (0,)
            assert torch.equal(tri, before)
    stream.synchronize()


def test_index_declines_bounded_overflow_inference_and_detects_geometry_mutation(monkeypatch):
    from cardioforger.imaging.scene import cavity_index

    positions, _, _, cavity = hollow_block(n=4, size_m=0.08, core=(1, 3))
    triangles = torch.tensor(positions[cavity], dtype=torch.float64, device="cuda:0")
    points = triangles[:, 0].clone()
    index = CavityIndex(triangles)
    triangles.add_(0.01)
    with pytest.raises(ValueError, match="geometry changed"):
        index.contains(points)
    monkeypatch.setattr(cavity_index, "MAX_REFERENCES", 1)
    assert CavityIndex(triangles).contains(points) is None
    with torch.inference_mode():
        assert CavityIndex(triangles.clone()).contains(points) is None
    assert CavityIndex(triangles[:0]).contains(points) is None
