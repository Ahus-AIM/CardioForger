import numpy as np
import pytest
import torch
from imaging_support import IDENTITY, cube_mesh, devices, hollow_block, make_frame, make_parts

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.volume import VoxelGrid, rasterize


def test_parts_chamber_derivation_and_errors():
    points, cells, labels, cavity = hollow_block()
    parts, _ = make_parts(points, cells, labels, cavity)
    chamber = parts.element_chamber
    assert parts.summary["myocardium_elements"] == len(cells)
    touching = parts.summary["myocardium_elements_with_chamber"]
    assert 0 < touching < len(cells)
    assert (chamber[chamber >= 0] == 0).all()  # LV cavity
    assert parts.summary["label_counts"] == {30: len(cells)}
    with pytest.raises(ValueError, match="without a role-table entry"):
        make_parts(points, cells, np.full(len(cells), 99), cavity)
    with pytest.raises(ValueError, match="Wall bands"):
        make_parts(points, cells, labels, cavity, {30: 0.001})
    with pytest.raises(ValueError, match="Wall bands"):
        make_parts(points, cells, labels, cavity, {39: 0.0})
    assert make_parts(points, cells, labels, cavity, {38: 0.0})[0].wall_band_m == {38: 0.0}
    with pytest.raises(ValueError, match="Cell vertex"):
        mesh_parts.MeshParts.from_arrays(
            cells + 10**6, labels, {}, len(points), IDENTITY, {}, "cpu"
        )


@pytest.mark.parametrize("device", devices())
def test_single_tetrahedron_matches_brute_force(device):
    points = np.array([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], float)
    parts, positions = make_parts(points, [[0, 1, 2, 3]], [35], wall_band_m={})
    bounds = ((-0.001, -0.001, -0.001), (0.012, 0.012, 0.012))
    raster = rasterize(make_frame(positions, 0.0), parts, 0.0005, bounds, device)
    grid = VoxelGrid.from_bounds(bounds, 0.0005)
    centres = [grid.centres_1d(i, "cpu").numpy() for i in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij")
    expected = (x >= 0) & (y >= 0) & (z >= 0) & (x + y + z <= 0.01 + 1e-12)
    got = raster.part_id.cpu().numpy() == 35
    # Voxel centers exactly on the slanted face may fall either side by roundoff.
    assert (got != expected).sum() <= 3
    assert abs(got.sum() - 0.01**3 / 6 / 0.0005**3) < 0.1 * got.sum()
    assert set(np.unique(raster.part_id.cpu().numpy())) == {0, 35}


@pytest.mark.parametrize("device", devices())
def test_cube_of_tetrahedra_fills_exactly(device):
    points, cells, _ = cube_mesh(3, 0.03, origin=(0.005, 0.005, 0.005))
    parts, positions = make_parts(points, cells, np.full(len(cells), 31))
    bounds = ((0, 0, 0), (0.04, 0.04, 0.04))
    raster = rasterize(make_frame(positions, 0.0), parts, 0.001, bounds, device)
    part = raster.part_id.cpu().numpy()
    assert (part[5:35, 5:35, 5:35] == 31).all()
    assert (part[:4] == 0).all() and (part[:, :, 36:] == 0).all()
    mu = raster.property_volume({31: 2.0}, 0.5)
    assert float(mu.sum()) == pytest.approx(30**3 * 2.0 + (40**3 - 30**3) * 0.5)
    with pytest.raises(ValueError, match="lacking values"):
        raster.property_volume({}, 0.5)


@pytest.mark.parametrize("device", devices())
def test_cavity_lumen_and_motion(device):
    points, cells, labels, cavity = hollow_block(n=8, size_m=0.08, core=(3, 5))
    parts, positions = make_parts(points, cells, labels, cavity, device=device)
    bounds = ((-0.01,) * 3, (0.09,) * 3)
    raster = rasterize(make_frame(positions, 0.0), parts, 0.001, bounds, device)
    part = raster.part_id.cpu().numpy()
    # Core spans 0.03..0.05 m: voxels 40..59 in a grid starting at -0.01.
    lv = part == 131
    assert lv.sum() == 20**3
    assert (part[40:60, 40:60, 40:60] == 131).all()
    assert (part == 30).sum() > 0 and (part[0] == 0).all()
    moved = positions.copy()
    moved[:, 0] += 0.005
    shifted = rasterize(make_frame(moved, 0.1), parts, 0.001, bounds, device).part_id.cpu().numpy()
    assert (shifted[45:65, 40:60, 40:60] == 131).all() and (shifted == 131).sum() == 20**3


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("label", [34, 35, 36, 37])
def test_valve_proxy_box_erosion_is_unchanged(device, label):
    points, cells, _ = cube_mesh(2, 0.02, origin=(0.005, 0.005, 0.005))
    parts, positions = make_parts(
        points, cells, np.full(len(cells), label), wall_band_m={label: 0.002}, device=device
    )
    bounds = ((0, 0, 0), (0.03, 0.03, 0.03))
    part = rasterize(make_frame(positions, 0.0), parts, 0.001, bounds, device).part_id.cpu().numpy()
    # 20^3 block; a 2 voxel band leaves 16^3 lumen inside a wall of the raw label.
    assert (part == mesh_parts.PROXY_ID_OFFSET + label).sum() == 16**3
    assert (part == label).sum() == 20**3 - 16**3
    assert part[15, 15, 15] == mesh_parts.PROXY_ID_OFFSET + label
    assert part[6, 15, 15] == label


def _tube(device, stub_label, exposed=False, rotation=None, spacing=0.001, band=0.002, over=False):
    """Atrial block (33) at x 5-10 mm with a 15 mm open stub block beyond it.

    ``exposed`` removes the atrial cells at y > 15 mm, so half of the stub's proximal
    end faces blood without a shared face (as at the real vein mouths). ``over``
    overlays non-conforming surround cells (60) on the stub; the larger label owns
    their voxels, as where surround overlaps the real stubs.
    """
    points, cells, cube = cube_mesh(4, 0.02, origin=(0.005, 0.005, 0.005))
    labels = np.where(cube[:, 0] == 0, 33, stub_label)
    if exposed:
        drop = (cube[:, 0] == 0) & (cube[:, 1] >= 2)
        cells, labels = cells[~drop], labels[~drop]
    if over:  # non-conforming: the overlay has its own nodes
        stub = cells[labels == stub_label] + len(points)
        points = np.concatenate((points, points))
        cells = np.concatenate((cells, stub))
        labels = np.concatenate((labels, np.full(len(stub), 60)))
    if rotation is not None:
        points = (points - 0.015) @ rotation.T + 0.015
    parts, positions = make_parts(
        points, cells, labels, wall_band_m={stub_label: band}, device=device
    )
    bounds = ((-0.003,) * 3, (0.033,) * 3) if rotation is not None else ((0,) * 3, (0.03,) * 3)
    raster = rasterize(make_frame(positions, 0.0), parts, spacing, bounds, device)
    return raster.part_id.cpu().numpy()


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("exposed", [False, True])
def test_vessel_stub_wall_is_lateral_only(device, exposed):
    part = _tube(device, 39, exposed)
    lumen = part == mesh_parts.PROXY_ID_OFFSET + 39
    stub = lumen | (part == 39)
    assert (part[5:10, 5:15, 5:25] == 33).all()
    assert stub[10:25, 5:25, 5:25].all() and stub.sum() == 15 * 400
    # The opening (x = 10) and the free distal end (x = 24) are lumen, not wall.
    assert lumen[10, 15, 15] and lumen[24, 15, 15]
    per_slice = lumen.sum((1, 2))[10:25]
    assert (per_slice == per_slice[0]).all() and 15**2 <= per_slice[0] <= 16**2
    assert (np.nonzero(lumen.any((1, 2)))[0] == np.arange(10, 25)).all()
    # The lateral band keeps the raw label over the whole length.
    assert (part[10:25, 5, 15] == 39).all() and (part[10:25, 15, 24] == 39).all()


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("exposed", [False, True])
def test_oblique_stub_wall_is_one_sheet_without_specks(device, exposed):
    from scipy import ndimage
    from scipy.spatial.transform import Rotation

    rotation = Rotation.from_euler("zyx", (31, -23, 17), degrees=True).as_matrix()
    part = _tube(device, 39, exposed, rotation, spacing=0.0005, band=0.001)
    _, count = ndimage.label(part == 39, np.ones((3, 3, 3)))
    assert count == 1
    # The band is geometric: surround cells owning the element raster change nothing.
    covered = _tube(device, 39, exposed, rotation, spacing=0.0005, band=0.001, over=True)
    assert (covered == 60).any() and np.array_equal(covered == 39, part == 39)


@pytest.mark.parametrize("device", devices())
def test_closure_proxy_is_entirely_lumen(device):
    part = _tube(device, 38)
    assert (part == 38).sum() == 0
    assert (part == mesh_parts.PROXY_ID_OFFSET + 38).sum() == 15 * 400


def test_rasterize_rejects_wrong_mesh():
    points, cells, _ = cube_mesh(1, 0.01)
    parts, positions = make_parts(points, cells, np.full(len(cells), 30))
    frame = make_frame(positions, 0.0)
    object.__setattr__(frame, "mesh_identity", "other")
    with pytest.raises(ValueError, match="different meshes"):
        rasterize(frame, parts, 0.001, ((0,) * 3, (0.01,) * 3), "cpu")


@pytest.mark.parametrize("device", devices())
def test_mixed_size_tetrahedra_match_brute_force(device):
    """Box grouping must give each tetrahedron its own candidate box, large or small."""
    big = np.array([[0, 0, 0], [0.03, 0, 0], [0, 0.03, 0], [0, 0, 0.03]], float)
    small = np.array(
        [[0.02, 0.02, 0.02], [0.023, 0.02, 0.02], [0.02, 0.023, 0.02], [0.02, 0.02, 0.023]]
    )
    points = np.concatenate([big, small])
    parts, positions = make_parts(points, [[0, 1, 2, 3], [4, 5, 6, 7]], [30, 35], wall_band_m={})
    bounds = ((-0.001, -0.001, -0.001), (0.032, 0.032, 0.032))
    spacing = 0.0005
    raster = rasterize(make_frame(positions, 0.0), parts, spacing, bounds, device)
    grid = VoxelGrid.from_bounds(bounds, spacing)
    centres = [grid.centres_1d(i, "cpu").numpy() for i in range(3)]
    x, y, z = np.meshgrid(*centres, indexing="ij")
    in_big = (x >= 0) & (y >= 0) & (z >= 0) & (x + y + z <= 0.03 + 1e-12)
    xs, ys, zs = x - 0.02, y - 0.02, z - 0.02
    in_small = (xs >= 0) & (ys >= 0) & (zs >= 0) & (xs + ys + zs <= 0.003 + 1e-12)
    expected = np.where(in_small, 35, np.where(in_big, 30, 0))
    got = raster.part_id.cpu().numpy()
    assert (got != expected).sum() <= 6  # slanted-face roundoff only
    assert raster.counts["tetrahedra_intersecting_grid"] == 2


@pytest.mark.parametrize("device", devices())
def test_property_volume_preserves_lookup_values_and_missing_part_errors(device):
    import torch

    from cardioforger.imaging.volume import RasterVolume

    labels = torch.tensor([[[0, 31, 1039], [31, 0, 1039]]], dtype=torch.int32, device=device)
    before = labels.clone()
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, tuple(labels.shape))
    raster = RasterVolume(labels, grid, 0.0, "property-control", {})
    expected = torch.tensor(
        [[[0.125, -2.5, 9.75], [-2.5, 0.125, 9.75]]], dtype=torch.float32, device=device
    )
    actual = raster.property_volume({31: -2.5, 1039: 9.75}, 0.125)
    assert torch.equal(actual, expected)
    assert actual.is_contiguous() and actual.dtype == torch.float32
    assert torch.equal(labels, before)
    with pytest.raises(ValueError, match="lacking values: \\[1039\\]"):
        raster.property_volume({31: -2.5}, 0.125)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA tetrahedral execution")
@pytest.mark.parametrize("budget", [127, 4096])
@pytest.mark.parametrize("track", [False, True])
@pytest.mark.parametrize("guard_tets", [False, True])
@pytest.mark.parametrize("batch_metadata", [False, True])
def test_fused_tetrahedra_keep_torch_labels_elements_and_ties(
    budget, track, guard_tets, batch_metadata
):
    import torch

    from cardioforger.imaging.volume import rasterize_grid

    points, cells, _ = cube_mesh(3, 0.03, origin=(0.005, 0.005, 0.005))
    # Duplicate overlapping cells exercise the larger-label and largest-element rules.
    cells = np.concatenate((cells, cells[:10]))
    labels = np.full(len(cells), 30)
    labels[-10:] = 31
    parts, positions = make_parts(points, cells, labels, wall_band_m={}, device="cuda:0")
    frame = make_frame(positions, 0.0)
    grid = VoxelGrid.from_bounds(((0.0,) * 3, (0.04,) * 3), 0.001)
    kwargs = {"chunk_elements": budget, "element_labels": [30, 31] if track else None}
    expected = rasterize_grid(frame, parts, grid, "cuda:0", backend="torch", **kwargs)
    actual = rasterize_grid(
        frame,
        parts,
        grid,
        "cuda:0",
        backend="fused",
        guard_tets=guard_tets,
        batch_metadata=batch_metadata,
        **kwargs,
    )
    assert torch.equal(actual.part_id, expected.part_id)
    assert actual.counts == expected.counts
    if track:
        assert all(
            torch.equal(x, y) for x, y in zip(actual.elements, expected.elements, strict=True)
        )
    else:
        assert actual.elements is None and expected.elements is None


def test_root_continuity_labels_are_optional_roles_unless_present():
    from cardioforger.imaging.materials import (
        RoleAssignment,
        default_config_path,
        load_role_assignment,
    )

    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    assert roles.parts["40"].role == "vessel_wall" and roles.parts["41"].role == "connective"
    reduced = RoleAssignment(
        {k: v for k, v in roles.parts.items() if k not in ("40", "41")}, roles.provenance
    )
    points, cells, labels, cavity = hollow_block()
    plain, _ = make_parts(points, cells, labels, cavity)
    plain.require_roles(reduced)  # a mesh without 40/41 needs no role for them
    assert "40" not in plain.active_part_names()
    labels = labels.copy()
    labels[:5], labels[5:9] = 40, 41
    rooted, _ = make_parts(points, cells, labels, cavity)
    assert {"40", "41"} <= set(rooted.active_part_names())
    rooted.require_roles(roles)
    with pytest.raises(ValueError, match="lacks parts of this mesh"):
        rooted.require_roles(reduced)
