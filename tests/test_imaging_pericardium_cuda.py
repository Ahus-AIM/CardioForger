"""CSR assignment versus the retained full Torch pericardial painter."""

import math

import pytest
import torch
from imaging_support import make_frame
from test_imaging_scene import block, uniform_spec

from cardioforger.imaging.scene.paint import _block_triangles, paint_pericardium
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA CSR pericardial painter"
)


@pytest.mark.parametrize("rotated", [False, True])
@pytest.mark.parametrize("lobulation", [0.0, 0.3])
def test_csr_assignment_preserves_labels_counts_protection_and_current_stream(rotated, lobulation):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        parts, positions, scene = block("cuda:0", uniform_spec(fat_lobulation=lobulation))
        grid = VoxelGrid.from_bounds(((-0.02,) * 3, (0.1,) * 3), 0.002)
        if rotated:
            c, s = math.cos(0.17), math.sin(0.17)
            grid = VoxelGrid(
                grid.origin_m, grid.spacing_m, grid.shape, ((c, -s, 0), (s, c, 0), (0, 0, 1))
            )
        frame = make_frame(positions.cpu().numpy(), 0.0)
        raster = rasterize_grid(frame, parts, grid, "cuda:0")
        before = raster.part_id.clone()
        expected, ec = paint_pericardium(
            before, grid, scene, frame.positions_m, "cuda:0", backend="torch"
        )
        actual, ac = paint_pericardium(
            before, grid, scene, frame.positions_m, "cuda:0", backend="csr"
        )
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    assert torch.equal(actual, expected)
    assert ac == ec and sum(ac.values()) > 0
    assert torch.equal(raster.part_id, before)


@pytest.mark.parametrize("budget", [97, 1 << 22])
@pytest.mark.parametrize("empty", [False, True])
def test_block_candidate_csr_matches_reference_including_chunking_and_empty_rows(budget, empty):
    g = torch.Generator(device="cuda:0").manual_seed(546)
    blocks = torch.cartesian_prod(*[torch.arange(n, device="cuda:0") for n in (5, 4, 3)])
    centroid = torch.rand((257, 3), device="cuda:0", generator=g) * 0.08
    radius = torch.rand(257, device="cuda:0", generator=g) * 0.006
    depths = torch.rand(257, device="cuda:0", generator=g) * 0.01
    if empty:
        centroid += 1.0
    data = (centroid, radius, centroid - radius[:, None], centroid + radius[:, None], depths)
    expected = _block_triangles(blocks, 0.004, data, 0.01, budget)
    actual = _block_triangles(blocks, 0.004, data, 0.01, budget, backend="csr")
    for x, y in zip(actual, expected, strict=True):
        assert torch.equal(x, y)


@pytest.mark.parametrize("backend", ["csr", "auto", "fused"])
def test_interatrial_contact_matches_torch_background_writes(backend):
    from test_imaging_scene import atrial_pair

    parts, positions, scene = atrial_pair("cuda:0", interatrial_contact_gap_m=0.006)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    grid = VoxelGrid.from_bounds(((-0.01,) * 3, (0.095, 0.05, 0.05)), 0.001)
    raster = rasterize_grid(frame, parts, grid, "cuda:0")
    reference, expected_counts = paint_pericardium(
        raster.part_id, grid, scene, frame.positions_m, "cuda:0", backend="torch"
    )
    actual, counts = paint_pericardium(
        raster.part_id, grid, scene, frame.positions_m, "cuda:0", backend=backend
    )
    assert torch.equal(actual, reference)
    assert counts == expected_counts


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Fused AABB predicate requires CUDA")
def test_box_overlap_matches_inclusive_torch_predicate():
    from cardioforger.imaging.scene.query_fused import box_overlap

    generator = torch.Generator(device="cuda:0").manual_seed(79)
    low = torch.randn((31, 3), generator=generator, device="cuda:0")
    high = low + 0.4
    boxes = torch.cat((low, high, low + 3), 0)
    ends = boxes + 0.2
    expected = (boxes[None] <= high[:, None]).all(2)
    expected &= (ends[None] >= low[:, None]).all(2)
    assert torch.equal(box_overlap(low, high, boxes, ends), expected)
