"""MR cache selection and exact existing tet guard on native oriented-grid semantics."""

import os
import subprocess
import sys

import numpy as np
import pytest
import torch
from imaging_support import cube_mesh, make_frame, make_parts
from test_imaging_mr import BOUNDS, make_protocol, mr_set

from cardioforger.imaging import tet_guarded, volume
from cardioforger.imaging.raster_cache import RasterCache
from cardioforger.imaging.renderers import MRRenderer

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA MR tet guard controls")


def fixtures(device="cpu"):
    roles, materials = mr_set()
    points, cells, _ = cube_mesh(1, 0.02, origin=(-0.01, -0.01, -0.01))
    parts, positions = make_parts(
        points, cells, np.full(len(cells), 30), wall_band_m=roles.wall_bands_m(), device=device
    )
    return parts, make_frame(positions, 0), materials


def equal_raster(a, b):
    assert torch.equal(a.part_id, b.part_id)
    assert a.counts == b.counts
    assert all(torch.equal(x, y) for x, y in zip(a.elements, b.elements, strict=True))


@pytest.mark.parametrize("guard", [True, False])
def test_renderer_cache_selection_and_forwarding(guard, monkeypatch):
    parts, frame, materials = fixtures()
    renderer = MRRenderer(0.002, BOUNDS, 1, guard_tets=guard)
    prepared = renderer.prepare(parts, materials, make_protocol(), "cpu")
    assert prepared.cache.guard_tets is guard
    observed, original = [], volume._rasterize_tets

    def observe(*args, **kwargs):
        observed.append(kwargs["guard_tets"])
        return original(*args, **kwargs)

    monkeypatch.setattr(volume, "_rasterize_tets", observe)
    actual = prepared.cache.get(frame, parts, prepared.grid)
    reference = RasterCache("cpu").get(frame, parts, prepared.grid)
    assert observed == [guard, False]
    assert torch.equal(actual.part_id, reference.part_id) and actual.counts == reference.counts


def test_default_and_explicit_reference_cache_are_owned_by_caller():
    parts, _, materials = fixtures()
    assert (
        MRRenderer(0.002, BOUNDS, 1)
        .prepare(parts, materials, make_protocol(), "cpu")
        .cache.guard_tets
    )
    # The benchmark's --reference-scene-execution supplies this Torch cache.
    cache = RasterCache("cpu", raster_backend="torch")
    prepared = MRRenderer(0.002, BOUNDS, 1).prepare(
        parts, materials, make_protocol(), "cpu", cache=cache
    )
    assert prepared.cache is cache and not cache.guard_tets and cache.raster_backend == "torch"
    guarded = RasterCache("cpu", guard_tets=True)
    prepared = MRRenderer(0.002, BOUNDS, 1, guard_tets=False).prepare(
        parts, materials, make_protocol(), "cpu", cache=guarded
    )
    assert prepared.cache is guarded and guarded.guard_tets


@CUDA
@pytest.mark.parametrize("angle", [0.0, 0.31, -0.63])
@pytest.mark.parametrize("spacing", [0.0015, 0.002])
def test_oriented_mr_raster_labels_counts_and_tracked_elements_exact(angle, spacing):
    parts, frame, _ = fixtures("cuda:0")
    c, s = np.cos(angle), np.sin(angle)
    grid = volume.VoxelGrid(
        (-0.02, -0.02, -0.02), spacing, (27, 29, 11), ((c, -s, 0), (s, c, 0), (0, 0, 1))
    )
    expected = volume.rasterize_grid(frame, parts, grid, "cuda:0", element_labels=[30])
    actual = volume.rasterize_grid(
        frame, parts, grid, "cuda:0", element_labels=[30], guard_tets=True
    )
    equal_raster(actual, expected)


@CUDA
@pytest.mark.parametrize("mode", ["autograd", "untracked", "torch", "precision"])
def test_unsupported_execution_uses_original_torch_path(mode, monkeypatch):
    points, cells, _ = cube_mesh(1, 0.02)
    points = torch.tensor(points, device="cuda:0", dtype=torch.float64)
    cells = torch.tensor(cells, device="cuda:0")
    labels = torch.full((len(cells),), 30, device="cuda:0", dtype=torch.int64)
    grid = volume.VoxelGrid((0, 0, 0), 0.002, (11, 11, 11))
    kwargs = {}
    tracked = [30]
    if mode == "autograd":
        points.requires_grad_()
    elif mode == "untracked":
        tracked = None
    elif mode == "torch":
        kwargs["backend"] = "torch"
    else:
        monkeypatch.setenv("NVIDIA_TF32_OVERRIDE", "1")
    monkeypatch.setattr(
        tet_guarded, "scatter_chunks", lambda *args, **kwargs: pytest.fail("unexpected classifier")
    )
    expected = volume._rasterize_tets(points, cells, labels, grid, 128, tracked, **kwargs)
    actual = volume._rasterize_tets(
        points, cells, labels, grid, 128, tracked, guard_tets=True, **kwargs
    )
    assert actual[1] == expected[1] and torch.equal(actual[0], expected[0])
    if tracked is not None:
        assert all(torch.equal(x, y) for x, y in zip(actual[2], expected[2], strict=True))


@CUDA
def test_capture_keeps_original_unsupported_host_boundary(monkeypatch):
    # A deliberately rejected CUDA capture can leave the installed Torch
    # generator in capture state. Keep that reference failure in a child so
    # later current-stream/RNG controls exercise a clean parent context.
    child_flag = "CARDIAC_MR_GUARD_CAPTURE_CHILD"
    if os.environ.get(child_flag) != "1":
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                f"{__file__}::test_capture_keeps_original_unsupported_host_boundary",
            ],
            env={**os.environ, child_flag: "1"},
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return
    points, cells, _ = cube_mesh(1, 0.02)
    points = torch.tensor(points, device="cuda:0", dtype=torch.float64)
    cells = torch.tensor(cells, device="cuda:0")
    labels = torch.full((len(cells),), 30, device="cuda:0", dtype=torch.int64)
    grid = volume.VoxelGrid((0, 0, 0), 0.002, (11, 11, 11))
    monkeypatch.setattr(
        tet_guarded, "scatter_chunks", lambda *args, **kwargs: pytest.fail("unexpected classifier")
    )
    errors = []
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    for guard in (False, True):
        graph = torch.cuda.CUDAGraph()
        with pytest.raises(RuntimeError) as caught, torch.cuda.graph(graph, stream=stream):
            volume._rasterize_tets(points, cells, labels, grid, 128, [30], guard_tets=guard)
        errors.append((type(caught.value), str(caught.value)))
    assert errors[0] == errors[1]
