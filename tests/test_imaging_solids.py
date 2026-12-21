"""Image-side blood exclusion: analytic cavity, painted rule and moving geometry."""

import numpy as np
import pytest
import torch
from imaging_support import CavityShellLayer, devices, make_frame
from test_imaging_texture import hollow

from cardioforger.imaging.scene.layer import Scene
from cardioforger.imaging.scene.solids import cavity_contains
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid


@pytest.mark.parametrize("device", devices())
def test_closed_cavity_contains_inside_outside_and_projected_edges(device):
    parts, positions = hollow(device)
    triangles = torch.as_tensor(positions, device=device)[parts.cavity_triangles["LV"]]
    # Rays hit face diagonals and projected vertices; these must count only once.
    points = torch.tensor(
        [
            [0.04, 0.04, 0.04],
            [0.031, 0.031, 0.031],
            [0.049, 0.049, 0.049],
            [0.029, 0.04, 0.04],
            [0.051, 0.04, 0.04],
            [0.04, 0.029, 0.04],
            [0.04, 0.04, 0.051],
        ],
        dtype=torch.float64,
        device=device,
    )
    expected = torch.tensor([True, True, True, False, False, False, False], device=device)
    assert torch.equal(cavity_contains(points, triangles), expected)
    assert torch.equal(cavity_contains(points, triangles[:, [0, 2, 1]]), expected)
    assert cavity_contains(points[:0], triangles).shape == (0,)


@pytest.mark.parametrize("device", devices())
def test_occupancy_matches_painted_lumen_and_tracks_moving_frame(device):
    parts, positions = hollow(device)
    layer = CavityShellLayer(parts, positions)
    scene = Scene([layer])
    frame = make_frame(positions, 0.0)
    grid = VoxelGrid((0.03, 0.03, 0.03), 0.001, (20, 20, 20))
    raster = rasterize_grid(frame, parts, grid, device)
    painted, _ = scene.paint(raster.part_id, grid, frame)
    lumen = raster.part_id == 131
    points = grid.world_centres(device)[lumen]
    # As for the existing rigid-motion painter control, omit the cube's
    # equidistant faces: world/grid arithmetic can choose different nearest
    # faces at these geometric ties. No threshold or image tolerance changes.
    depths = torch.cat((points - 0.03, 0.05 - points), 1).sort(1).values
    unique = depths[:, 1] - depths[:, 0] > 1e-12
    points = points[unique]
    before = points.clone()
    occupied = scene.solid_occupancy(points, frame)
    assert occupied.any() and (~occupied).any()
    assert torch.equal(occupied, painted[lumen][unique] == 2501)
    assert torch.equal(points, before)
    # Rigid translation preserves the material rule, with the supplied frame,
    # while retaining the old frame at the moved points does not.
    shift = np.array([0.08, -0.025, 0.011])
    moved = make_frame(positions + shift, 0.1)
    shifted = points + torch.tensor(shift, device=device)
    assert torch.equal(scene.solid_occupancy(shifted, moved), occupied)
    assert not scene.solid_occupancy(shifted, frame).any()
    assert scene.solid_occupancy(points[:0], frame).shape == (0,)
    # Mesh-surface and band-edge points, and the cavity core, contribute no solid.
    boundary = points.new_tensor([[0.03, 0.04, 0.04], [0.034, 0.04, 0.04], [0.04] * 3])
    assert not scene.solid_occupancy(boundary, frame).any()
    assert scene.metadata()["solid_exclusion"]["providers"] == ["trabeculae"]


class NoSolidLayer:
    name, identity, part_names, epicardial_outside_role = "no_solid", "fixture", (), None

    def metadata(self):
        return {"name": self.name}


@pytest.mark.parametrize("device", devices())
def test_absent_provider_is_exact_no_exclusion_with_explicit_coverage(device):
    points = torch.tensor([[0.04] * 3, [float("inf")] * 3], device=device)
    scene = Scene([NoSolidLayer()])
    assert not scene.has_solid_occupancy
    assert torch.equal(
        scene.solid_occupancy(points, None), torch.zeros(2, dtype=torch.bool, device=device)
    )
    assert "solid_exclusion" not in scene.metadata()  # older metadata stays exact
    parts, positions = hollow(device)
    scene = Scene([NoSolidLayer(), CavityShellLayer(parts, positions)])
    assert scene.has_solid_occupancy
    assert scene.metadata()["solid_exclusion"]["without_provider"] == ["no_solid"]
    with pytest.raises(ValueError, match="world points"):
        scene.solid_occupancy(points[:, 0], None)
