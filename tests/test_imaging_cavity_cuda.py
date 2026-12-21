"""Exact cavity event counts, chamber precedence and conservative fallback policy."""

import numpy as np
import pytest
import torch

from cardioforger.imaging import cavity_cuda, volume

GRID = volume.VoxelGrid((-0.2, -0.3, -0.4), 0.1, (8, 7, 6))


def triangle_cases():
    jy, jz = volume.COLUMN_OFFSET
    y = GRID.origin_m[1] + (2.5 + jy) * GRID.spacing_m
    z = GRID.origin_m[2] + (2.5 + jz) * GRID.spacing_m
    v = np.array([[0.15, y, z], [0.15, y + 0.3, z], [0.15, y, z + 0.3]])
    return {
        "voxel_vertex_edge": v[None],
        "opposite_winding": v[[0, 2, 1]][None],
        "duplicate_crossings": np.stack([v, v[[0, 2, 1]]]),
        "degenerate": np.zeros((2, 3, 3)),
        "clipped_left": (v + np.array([-2, 0, 0]))[None],
        "clipped_right": (v + np.array([2, 0, 0]))[None],
        "outside_yz": (v + np.array([0, 2, 2]))[None],
        "empty": np.zeros((0, 3, 3)),
    }


CASES = triangle_cases()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
@pytest.mark.parametrize("case", CASES)
@pytest.mark.parametrize("budget", [7, 4096])
@pytest.mark.parametrize("scratch", ["auto", "full", "roi"])
def test_events_parity_and_ordered_empty_only_paint(case, budget, scratch):
    triangles = torch.tensor(CASES[case], dtype=torch.float64, device="cuda:0")
    expected = volume.cavity_counts(triangles, GRID, budget, backend="torch")
    actual = volume.cavity_counts(triangles, GRID, budget)
    assert expected.dtype == actual.dtype == torch.int32
    assert torch.equal(actual, expected)
    assert torch.equal(
        volume.cavity_parity(triangles, GRID, budget),
        volume.cavity_parity(triangles, GRID, budget, backend="torch"),
    )
    initial = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
    initial[::2, 3, 3] = 30
    initial[5, 3, 3] = 132  # any pre-existing nonzero label is protected
    cavities = [(label, triangles) for label in (131, 132, 130, 133)]
    reference = initial.clone()
    empty = reference == 0
    for label, tri in cavities:
        inside = volume.cavity_parity(tri, GRID, budget, backend="torch") & empty
        reference[inside] = label
        empty &= ~inside
    result = initial.clone()
    assert cavity_cuda.try_paint(
        result, cavities, GRID, budget, volume.COLUMN_OFFSET, scratch=scratch
    )
    assert torch.equal(result, reference)
    assert torch.equal(result[initial != 0], initial[initial != 0])
    if case == "voxel_vertex_edge":
        assert actual[4, 3, 3] == 1 and actual[3, 3, 3] == 0
    if case == "clipped_left":
        # Open surfaces may have odd parity through the final global X slice.
        assert volume.cavity_parity(triangles, GRID, budget, backend="torch")[-1].any()


@pytest.mark.parametrize("case", ["cpu", "float32", "autograd", "nonfinite", "range", "inference"])
def test_unsupported_inputs_use_original_torch(case, monkeypatch):
    if case != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    device = "cpu" if case == "cpu" else "cuda:0"
    dtype = torch.float32 if case == "float32" else torch.float64
    values = CASES["voxel_vertex_edge"].copy()
    if case == "nonfinite":
        values.fill(float("nan"))
    if case == "range":
        values += 1e7

    def unexpected(*args, **kwargs):
        pytest.fail("unsupported input reached the new event kernel")

    monkeypatch.setattr(cavity_cuda, "_events", unexpected)
    with torch.inference_mode(case == "inference"):
        tri = torch.tensor(values, dtype=dtype, device=device, requires_grad=case == "autograd")
        assert torch.equal(
            volume.cavity_counts(tri, GRID, 4096),
            volume.cavity_counts(tri, GRID, 4096, backend="torch"),
        )
        assert torch.equal(
            volume.cavity_parity(tri, GRID, 4096),
            volume.cavity_parity(tri, GRID, 4096, backend="torch"),
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_noncontiguous_geometry_and_current_stream():
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0").transpose(1, 2)
        assert not tri.is_contiguous()
        actual = volume.cavity_counts(tri, GRID, 4096)
        expected = volume.cavity_counts(tri, GRID, 4096, backend="torch")
    stream.synchronize()
    assert torch.equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_producer_input_lifetime_on_consumer_stream(monkeypatch):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    expected_tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")
    expected = volume.cavity_counts(expected_tri, GRID, 4096, backend="torch")
    torch.cuda.synchronize()
    original = cavity_cuda._events

    def delayed(*args, **kwargs):
        torch.cuda._sleep(10_000_000)
        return original(*args, **kwargs)

    monkeypatch.setattr(cavity_cuda, "_events", delayed)
    with torch.cuda.stream(producer):
        tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        actual = volume.cavity_counts(tri, GRID, 4096)
    del tri
    with torch.cuda.stream(producer):
        pressure = [torch.empty_like(expected_tri).fill_(1e7) for _ in range(64)]
    consumer.synchronize()
    assert torch.equal(actual, expected)
    del pressure


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_small_auto_avoids_roi_bounds(monkeypatch):
    tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")

    def unexpected(*args, **kwargs):
        pytest.fail("small auto/full paint performed ROI bounds work")

    monkeypatch.setattr(cavity_cuda, "_paint_layouts", unexpected)
    for scratch in ("auto", "full"):
        part = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
        assert cavity_cuda.try_paint(
            part, [(131, tri)], GRID, 4096, volume.COLUMN_OFFSET, scratch=scratch
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_auto_threshold_selects_roi_without_changing_physics(monkeypatch):
    tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")
    original = cavity_cuda._paint_layouts
    calls = []

    def tracked(*args):
        calls.append(True)
        return original(*args)

    monkeypatch.setattr(cavity_cuda, "_paint_layouts", tracked)
    part = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
    monkeypatch.setattr(cavity_cuda, "ROI_SCRATCH_THRESHOLD", part.numel() * part.element_size())
    assert cavity_cuda.try_paint(part, [(131, tri)], GRID, 4096, volume.COLUMN_OFFSET)
    assert calls == [True]
    reference = torch.zeros_like(part)
    reference[volume.cavity_parity(tri, GRID, 4096, backend="torch")] = 131
    assert torch.equal(part, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_roi_buffer_reuse_with_different_chamber_shapes():
    v = CASES["voxel_vertex_edge"]
    values = [v, v[..., [0, 2, 1]], CASES["empty"], v + np.array([0.2, -0.1, -0.1])]
    cavities = [
        (label, torch.tensor(vertices, dtype=torch.float64, device="cuda:0"))
        for label, vertices in zip((131, 132, 130, 133), values, strict=True)
    ]
    part = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
    reference = part.clone()
    for label, tri in cavities:
        reference[volume.cavity_parity(tri, GRID, 4096, backend="torch") & (reference == 0)] = label
    assert cavity_cuda.try_paint(part, cavities, GRID, 4096, volume.COLUMN_OFFSET, scratch="roi")
    assert torch.equal(part, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA cavity geometry")
def test_roi_producer_input_lifetime_on_consumer_stream(monkeypatch):
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    expected_tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")
    expected = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
    expected[volume.cavity_parity(expected_tri, GRID, 4096, backend="torch")] = 131
    torch.cuda.synchronize()
    original = cavity_cuda._events

    def delayed(*args, **kwargs):
        torch.cuda._sleep(10_000_000)
        return original(*args, **kwargs)

    monkeypatch.setattr(cavity_cuda, "_events", delayed)
    with torch.cuda.stream(producer):
        tri = torch.tensor(CASES["voxel_vertex_edge"], device="cuda:0")
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        actual = torch.zeros(GRID.shape, dtype=torch.int32, device="cuda:0")
        assert cavity_cuda.try_paint(
            actual, [(131, tri)], GRID, 4096, volume.COLUMN_OFFSET, scratch="roi"
        )
    del tri
    with torch.cuda.stream(producer):
        pressure = [torch.empty_like(expected_tri).fill_(1e7) for _ in range(64)]
    consumer.synchronize()
    assert torch.equal(actual, expected)
    del pressure


def test_invalid_scratch_policy():
    with pytest.raises(ValueError, match="scratch"):
        cavity_cuda.try_paint(None, [], GRID, 4096, volume.COLUMN_OFFSET, scratch="invalid")
