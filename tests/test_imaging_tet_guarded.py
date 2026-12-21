"""Certified raster decisions, whole-chunk fallback and bounded collector interfaces."""

import pytest
import torch

from cardioforger.imaging import tet_guarded, volume, volume_cuda
from cardioforger.imaging.tet_hits import TetHitCollector


@pytest.mark.parametrize("override", ["1", "unexpected"])
def test_forced_precision_override_retains_reference(monkeypatch, override):
    monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", override)
    assert not tet_guarded.supported()


CASES = [
    ("normal", 0.1, [1, 1, 1], [0, 0, 0], True),
    ("boundary", 0.1, [1, 1, 1], [0.05001] * 3, True),
    ("illconditioned", 0.1, [1e8, 1, 1], [0, 0, 0], False),
    ("subnormal_inverse", 0.1, [1e-40, 1, 1], [0, 0, 0], True),
    ("subnormal_product", 1e-10, [1e-30, 1, 1], [0, 0, 0], True),
    ("tiny_product", 0.1, [1e-23, 1, 1], [0, 0, 0], True),
    ("overflow", 10, [1e38] * 3, [0, 0, 0], True),
    ("nonfinite_inverse", 0.1, [float("inf"), 1, 1], [0, 0, 0], True),
    ("nonfinite_corner", 0.1, [1, 1, 1], [float("nan"), 0, 0], True),
]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("shape", [(3, 3, 3), (3, 3, 4)])
@pytest.mark.parametrize("name,spacing,diagonal,corner,safe", CASES, ids=[c[0] for c in CASES])
def test_guard_and_mask_tails_match_original_torch(name, spacing, diagonal, corner, safe, shape):
    device = "cuda:0"
    grid = volume.VoxelGrid((0, 0, 0), spacing, shape)
    first = torch.zeros((1, 3), dtype=torch.int64, device=device)
    last = torch.tensor([[n - 1 for n in shape]], device=device)
    corner = torch.tensor([corner], dtype=torch.float64, device=device)
    inverse = torch.diag(torch.tensor(diagonal, dtype=torch.float32, device=device))[
        None
    ].transpose(1, 2)
    labels = torch.tensor([30], dtype=torch.int32, device=device)
    tracked = torch.tensor([True], device=device)
    elements = torch.tensor([7], device=device)
    expected = torch.zeros(shape, dtype=torch.int32, device=device)
    actual = torch.zeros_like(expected)
    relative = volume_cuda.tet_relative(first, corner, shape, spacing)
    bary = torch.einsum("eij,ebj->ebi", inverse, relative)
    pairs = volume_cuda.tet_scatter(
        expected,
        first,
        last,
        bary,
        1 - bary.sum(-1),
        labels,
        shape,
        volume.BARYCENTRIC_TOLERANCE,
        tracked,
        elements,
    )
    collector = TetHitCollector(shape, device, [int(torch.tensor(shape).prod())])
    chunk = tet_guarded.TetChunk(
        first,
        last,
        corner,
        inverse,
        labels,
        tracked,
        elements,
        shape,
        torch.tensor([safe], device=device),
    )
    fallbacks = tet_guarded.scatter_chunks(
        actual, [chunk], grid, spacing, volume.BARYCENTRIC_TOLERANCE, collector
    )
    hit, element = collector.finish()
    reference = volume._element_pairs(([pairs[0]], [pairs[1]]), device)
    result = volume._element_pairs(([hit], [element]), device)
    assert torch.equal(actual, expected)
    assert all(torch.equal(x, y) for x, y in zip(reference, result, strict=True))
    if name != "normal":
        assert fallbacks == 1
    else:
        assert fallbacks == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_illconditioned_inverse_uses_original_chunk(monkeypatch):
    points = torch.tensor(
        [[0, 0, 0.05], [0.5, 0, 0.05], [0, 0.5, 0.05], [0, 0, 0.05000001]],
        dtype=torch.float64,
        device="cuda:0",
    )
    cells = torch.tensor([[0, 1, 2, 3]], device="cuda:0")
    labels = torch.tensor([30], device="cuda:0")
    grid = volume.VoxelGrid((0, 0, 0), 0.1, (5, 5, 5))
    original = tet_guarded.scatter_chunks
    fallbacks = []

    def observe(*args, **kwargs):
        result = original(*args, **kwargs)
        fallbacks.append(result)
        return result

    monkeypatch.setattr(tet_guarded, "scatter_chunks", observe)
    expected = volume._rasterize_tets(points, cells, labels, grid, 128, [30])
    actual = volume._rasterize_tets(points, cells, labels, grid, 128, [30], guard_tets=True)
    assert fallbacks == [1]
    assert torch.equal(actual[0], expected[0]) and actual[1] == expected[1]
    assert all(torch.equal(x, y) for x, y in zip(actual[2], expected[2], strict=True))
