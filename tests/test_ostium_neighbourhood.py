"""The ostium of a coronary opens the root wall beside the aortic root blood, relabeled or not."""


def test_the_ostium_neighbourhood_is_the_root_blood_whether_it_is_the_ventricles_or_relabelled():
    import torch

    from cardioforger.imaging import parts as mesh_parts
    from cardioforger.imaging.scene.coronary_tree import ostium_neighbourhood
    from cardioforger.imaging.volume import VoxelGrid

    ids = mesh_parts.part_ids()
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (40, 12, 12))
    for blood in (ids["lumen:LV"], ids["scene:fitted_chest_left_blood"]):
        volume = torch.zeros(grid.shape, dtype=torch.int32)
        volume[:, :, :] = ids["40"]  # root wall everywhere
        volume[20:24, 4:8, 4:8] = blood
        near = ostium_neighbourhood(volume, grid, ids)
        assert bool(near[22, 6, 6]) and bool(near[22, 6, 10])  # 2 mm beside the blood
        assert not bool(near[5, 6, 6])  # 15 mm away
    nothing = torch.zeros(grid.shape, dtype=torch.int32)
    assert not bool(ostium_neighbourhood(nothing, grid, ids).any())
