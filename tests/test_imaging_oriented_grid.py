"""Oriented voxel grids, the slab grid, and the rasterizer's culling and float32 inverses."""

import numpy as np
import pytest
import torch
from imaging_support import devices, hollow_block, make_frame, make_parts
from test_imaging_cache import small_acquisition
from test_imaging_flow import linear_field
from test_imaging_mr import BOUNDS, make_protocol, phantom

from cardioforger.imaging import roi
from cardioforger.imaging.ct import projector, reconstruction
from cardioforger.imaging.flow import velocity_volume
from cardioforger.imaging.mr import slice as mr_slice
from cardioforger.imaging.mr.protocol import MRPlane
from cardioforger.imaging.raster_cache import RasterCache, flow_key, raster_key
from cardioforger.imaging.renderers import MRRenderer
from cardioforger.imaging.volume import VoxelGrid, rasterize, rasterize_grid


def rotation(seed=3):
    q, r = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else q * np.array([1, 1, -1])


def oriented(shape=(6, 7, 5), spacing=0.004, seed=3, origin=(0.01, -0.02, 0.03)):
    return VoxelGrid(origin, spacing, shape, tuple(map(tuple, rotation(seed).tolist())))


def test_grid_transforms_round_trip_and_world_centres():
    grid = oriented()
    assert grid.kind == "oriented slab" and not grid.axis_aligned
    box = VoxelGrid.from_bounds(BOUNDS, 0.002)
    assert box.axis_aligned and box.kind == "axis-aligned box"
    assert box.rotation == ((1.0, 0, 0), (0, 1.0, 0), (0, 0, 1.0))
    points = torch.tensor(np.random.default_rng(0).normal(size=(5, 4, 3)), dtype=torch.float64)
    assert torch.allclose(grid.to_world(grid.to_grid(points)), points, atol=1e-12)
    assert torch.allclose(grid.to_grid(grid.to_world(points)), points, atol=1e-12)
    centres = grid.world_centres("cpu")
    assert centres.shape == (6, 7, 5, 3)
    matrix = np.array(grid.rotation)
    expected = np.array(grid.origin_m) + matrix @ (np.array([2, 3, 1]) + 0.5) * grid.spacing_m
    assert np.allclose(centres[2, 3, 1].numpy(), expected, atol=1e-12)
    # the grid axes are the columns of R: one voxel step along x moves by R[:, 0] * spacing
    step = (centres[3, 3, 1] - centres[2, 3, 1]).numpy()
    assert np.allclose(step, matrix[:, 0] * grid.spacing_m, atol=1e-12)
    assert torch.equal(
        box.world_centres("cpu")[1, 2, 3],
        torch.tensor(
            [box.centres_1d(i, "cpu")[k].item() for i, k in zip(range(3), (1, 2, 3), strict=True)],
            dtype=torch.float64,
        ),
    )


def test_grid_rotation_is_validated():
    with pytest.raises(ValueError, match="orthonormal"):
        VoxelGrid((0, 0, 0), 0.001, (2, 2, 2), ((1, 1, 0), (0, 1, 0), (0, 0, 1)))
    with pytest.raises(ValueError, match="3x3"):
        VoxelGrid((0, 0, 0), 0.001, (2, 2, 2), ((1, 0), (0, 1)))
    with pytest.raises(ValueError, match="axis-aligned"):
        oriented().require_axis_aligned("test")


@pytest.mark.parametrize("device", devices())
def test_rotated_block_on_oriented_grid_equals_axis_aligned(device):
    points, cells, labels, cavity = hollow_block(n=8, size_m=0.08, core=(3, 5))
    parts, positions = make_parts(points, cells, labels, cavity, device=device)
    spacing, shape = 0.0021, (44, 44, 44)  # off-lattice voxels: no center on a face
    base = rasterize(
        make_frame(positions, 0.0),
        parts,
        spacing,
        ((-0.006,) * 3, (-0.006 + 44 * spacing,) * 3),
        device,
    ).part_id
    matrix = rotation(5)
    shift = np.array([0.02, -0.03, 0.01])
    moved = positions @ matrix.T + shift
    grid = VoxelGrid(
        tuple((matrix @ np.full(3, -0.006) + shift).tolist()),
        spacing,
        shape,
        tuple(map(tuple, matrix.tolist())),
    )
    got = rasterize_grid(make_frame(moved, 0.0), parts, grid, device)
    assert got.grid == grid
    a, b = base.cpu().numpy(), got.part_id.cpu().numpy()
    assert set(np.unique(a)) == set(np.unique(b)) == {0, 30, 131}
    assert (a == 131).sum() == (b == 131).sum() > 0
    # same lattice, rotated frame: only float rounding at faces can differ
    assert (a != b).sum() <= 0.001 * a.size
    assert abs(int((a == 30).sum()) - int((b == 30).sum())) <= 0.001 * a.size


def test_oriented_grid_for_slab_covers_slab_and_margin():
    plane = MRPlane(center_m=(0.01, -0.02, 0.03), normal=(1, 2, 3), readout_axis=(2, -1, 0))
    fov, thickness, margin, spacing = (0.12, 0.1), 0.008, 0.004, 0.001
    grid = roi.oriented_grid_for_slab(plane, fov, thickness, margin, spacing)
    assert grid.shape[0] == 108 and grid.shape[1] == 128 and grid.shape[2] == 16
    matrix = np.array(grid.rotation)
    assert np.allclose(matrix[:, 0], plane.readout_axis) and np.allclose(matrix[:, 2], plane.normal)
    assert np.allclose(matrix[:, 1], plane.phase_axis)
    centre = grid.to_world(torch.tensor(grid.shape, dtype=torch.float64) * spacing / 2)
    assert np.allclose(centre.numpy(), plane.center_m, atol=1e-12)
    corners = torch.tensor(roi.slab_corners(plane, fov, thickness))
    local = grid.to_grid(corners)
    size = torch.tensor(grid.shape, dtype=torch.float64) * spacing
    assert (local >= margin - 1e-9).all() and (local <= size - margin + 1e-9).all()
    with pytest.raises(ValueError):
        roi.oriented_grid_for_slab(plane, fov, thickness, -1.0, spacing)


def test_slab_sampling_oriented_equals_axis_aligned_for_a_linear_phantom():
    plane = MRPlane(center_m=(0.005, -0.004, 0.002), normal=(1, 1, 2), readout_axis=(1, -1, 0))
    proto = make_protocol(
        matrix=[12, 14], views_per_segment=12, fov_m=[0.036, 0.042], slice_thickness_m=0.006
    )

    def field(points):
        return 1.0 + 3.0 * points[..., 0] - 2.0 * points[..., 1] + 5.0 * points[..., 2]

    big = VoxelGrid.from_bounds(((-0.06,) * 3, (0.06,) * 3), 0.002)
    big_volume = field(big.world_centres("cpu")).float()
    slab = roi.oriented_grid_for_slab(plane, proto.fov_m, proto.slice_thickness_m, 0.006, 0.002)
    slab_volume = field(slab.world_centres("cpu")).float()
    a = mr_slice.sample_slab(big_volume, big, plane, proto, "cpu")
    b = mr_slice.sample_slab(slab_volume, slab, plane, proto, "cpu")
    assert torch.allclose(a, b, rtol=1e-4, atol=1e-4)
    points = mr_slice.slab_points(slab, plane, proto, "cpu")
    assert torch.allclose(a, field(points).float().mean(0), rtol=1e-4, atol=1e-4)


def test_identity_rotation_sampling_is_bit_identical_to_the_pre_rotation_formula():
    grid = VoxelGrid.from_bounds(BOUNDS, 0.002)
    plane = MRPlane(center_m=(0.001, 0.002, 0.003), normal=(0, 0, 1), readout_axis=(1, 0, 0))
    proto = make_protocol()
    volume = torch.rand(grid.shape)
    points = mr_slice.slab_points(grid, plane, proto, "cpu")
    low = torch.tensor(grid.origin_m, dtype=torch.float64)
    size = torch.tensor(grid.shape, dtype=torch.float64) * grid.spacing_m
    old = (points - low) * (2.0 / size) - 1.0
    new = grid.to_grid(points) * (2.0 / size) - 1.0
    assert torch.equal(old, new)
    assert mr_slice.sample_slab(volume, grid, plane, proto, "cpu").shape == (16, 16)


def test_flow_resampling_on_an_oriented_grid_keeps_world_vectors():
    flow = linear_field(None)  # vx = 2 x, vy = 3 y
    matrix = rotation(2)
    grid = VoxelGrid((0.02, 0.02, 0.02), 0.002, (6, 5, 4), tuple(map(tuple, matrix.tolist())))
    velocity, has_flow = velocity_volume(flow, grid, "cpu")
    centres = grid.world_centres("cpu").numpy()
    assert has_flow.all() and velocity.shape == (3, 6, 5, 4)
    assert np.allclose(velocity[0].numpy(), 2 * centres[..., 0], atol=1e-5)
    assert np.allclose(velocity[1].numpy(), 3 * centres[..., 1], atol=1e-5)
    assert np.allclose(velocity[2].numpy(), 0, atol=1e-6)
    # an identity-rotation grid takes the unchanged axis-aligned path and agrees at the same points
    box = VoxelGrid((0.02, 0.02, 0.02), 0.002, (6, 5, 4))
    v_box, _ = velocity_volume(flow, box, "cpu")
    assert np.allclose(v_box[0].numpy(), 2 * box.world_centres("cpu").numpy()[..., 0])
    far = VoxelGrid((1.0, 1.0, 1.0), 0.004, (4, 4, 4), grid.rotation)
    v_far, f_far = velocity_volume(flow, far, "cpu")
    assert not f_far.any() and (v_far == 0).all()


def test_cache_keys_separate_rotation():
    parts, _, frames = phantom([0.0], "cpu")
    a = oriented(seed=3)
    b = oriented(seed=4)
    assert raster_key(frames[0], parts, a) != raster_key(frames[0], parts, b)
    box = VoxelGrid(a.origin_m, a.spacing_m, a.shape)
    assert raster_key(frames[0], parts, a) != raster_key(frames[0], parts, box)
    assert raster_key(frames[0], parts, a) == raster_key(frames[0], parts, oriented(seed=3))
    flow_frame = type("F", (), {"flow": type("L", (), {"sha256": "0" * 64})()})()
    assert flow_key(flow_frame, a) != flow_key(flow_frame, b)
    cache = RasterCache("cpu")
    first, second = cache.get(frames[0], parts, a), cache.get(frames[0], parts, b)
    assert first is not second and cache.rasterisations == 2 and first.grid == a
    assert cache.get(frames[0], parts, a) is first and cache.hits == 1


def test_ct_requires_an_axis_aligned_grid():
    grid = oriented()
    with pytest.raises(ValueError, match="CT projector needs an axis-aligned grid"):
        projector.project(torch.zeros(grid.shape), grid, small_acquisition(), 0.0)
    with pytest.raises(ValueError, match="FDK reconstruction needs an axis-aligned grid"):
        reconstruction.fdk(torch.zeros(1, 1, 1), small_acquisition(), grid)


def test_mr_renderer_derives_an_oriented_slab_for_an_oblique_plane():
    parts, materials, frames = phantom([0.0] * 9, "cpu")
    plane = {"center_m": [0, 0, 0], "normal": [1, 1, 1], "readout_axis": [1, -1, 0]}
    proto = make_protocol(plane=plane, fov_m=[0.04, 0.04], noise_relative=0.0)
    explicit = MRRenderer(0.002, BOUNDS, seed=1)
    ref = explicit.render(explicit.prepare(parts, materials, proto, "cpu"), frames)
    derived = MRRenderer(0.002, None, seed=1)
    result = derived.render(derived.prepare(parts, materials, proto, "cpu"), frames)
    meta = result.metadata()["grid"]
    assert meta["kind"] == "oriented slab" and ref.metadata()["grid"]["kind"] == "axis-aligned box"
    assert meta["bounds_source"] == "derived" and meta["rotation"] == result.grid.rotation
    assert np.prod(result.grid.shape) < np.prod(ref.grid.shape) / 3
    # different lattices: only partial volume of the cube's faces differs
    diff = (result.cine - ref.cine).abs()
    assert float(diff.mean()) < 0.03 * float(ref.cine.max())
    assert float(diff.max()) < 0.35 * float(ref.cine.max())


@pytest.mark.parametrize("device", devices())
def test_rasteriser_matches_an_independent_expectation_with_culling(device):
    points, cells, labels, cavity = hollow_block(n=8, size_m=0.08, core=(3, 5))
    shift = np.array([0.00031, 0.00047, 0.00023])  # off-lattice: no voxel center on a face
    parts, positions = make_parts(points, cells, labels, cavity, device=device)
    moved = positions.copy()
    moved[: len(points)] += shift
    spacing = 0.002
    # the grid cuts the block: tetrahedra outside it must be culled, not mis-rasterized
    bounds = ((0.01, -0.01, 0.0), (0.1, 0.05, 0.06))
    raster = rasterize(make_frame(moved, 0.0), parts, spacing, bounds, device)
    grid = VoxelGrid.from_bounds(bounds, spacing)
    axes = [bounds[0][i] + (np.arange(n) + 0.5) * spacing for i, n in enumerate(grid.shape)]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    cx = [(c - s) for c, s in zip((x, y, z), shift, strict=True)]
    block = np.all([(c >= 0) & (c <= 0.08) for c in cx], axis=0)
    core = np.all([(c >= 0.03) & (c <= 0.05) for c in cx], axis=0)
    expected = np.where(core, 131, np.where(block, 30, 0))
    got = raster.part_id.cpu().numpy()
    assert raster.part_id.dtype == torch.int32
    assert (got == expected).all()
    counts = raster.counts
    assert counts["voxels_by_part_id"] == {int(k): int((got == k).sum()) for k in np.unique(got)}
    assert 0 < counts["tetrahedra_intersecting_grid"] < len(cells)
    # everything outside the grid: nothing intersects
    empty = rasterize(make_frame(moved, 0.0), parts, spacing, ((1, 1, 1), (1.1, 1.1, 1.1)), device)
    assert empty.counts["tetrahedra_intersecting_grid"] == 0 and not empty.part_id.any()
