"""Publication rejects undeclared acquisition, material and grid substitutions."""

import torch

from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.volume import VoxelGrid


def test_stationary_texture_cannot_capture_moving_native_fat_partition():
    layer = AnatomyLayer.__new__(AnatomyLayer)
    layer.device, layer.part_names, layer._grid_owners = "cpu", ("scene:epicardial_fat",), None
    layer._query = lambda points, strict: torch.tensor([2001, 31])
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (2, 1, 1))
    index, _ = layer.material_points(torch.full(grid.shape, 2001), grid, None)
    assert index.tolist() == [0]
