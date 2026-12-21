"""The chest supplies material geometry, never scanner pixels."""

from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.imaging import parts as mp
from cardioforger.imaging.anatomy_materials import load_anatomy_materials
from cardioforger.imaging.scene.categorical import CategoricalVolume
from cardioforger.imaging.volume import VoxelGrid


def layer():
    vertices = np.array(
        [[x, y, z] for x in (-10.0, 10.0) for y in (-10.0, 10.0) for z in (-10.0, 10.0)]
    )
    triangles = np.array(
        [
            [0, 1, 3],
            [0, 3, 2],
            [4, 6, 7],
            [4, 7, 5],
            [0, 4, 5],
            [0, 5, 1],
            [2, 3, 7],
            [2, 7, 6],
            [0, 2, 6],
            [0, 6, 4],
            [1, 5, 7],
            [1, 7, 3],
        ]
    )
    chest = SimpleNamespace(
        names=["Air", "Soft tissue (body)", "Heart (fitted)", "HOLE"],
        chest_v_ct=vertices,
        tri=triangles,
        front=np.zeros(len(triangles), dtype=int),
        back=np.ones(len(triangles), dtype=int),
        placement=SimpleNamespace(
            heart_rotation=np.eye(3), ct_rotation=np.eye(3), heart_to_ct=lambda p: p * 1000
        ),
        label_surface=lambda name: (
            triangles if name == "Soft tissue (body)" else np.empty((0, 3), dtype=int)
        ),
        vessel_layers={},
        vessel_vertices_ct=lambda p: vertices,
        sha256=lambda: "chest-fixture",
    )
    parts = SimpleNamespace(
        cells=torch.empty((0, 4), dtype=torch.int64), node_count=8, mesh_identity="fixture"
    )
    return CategoricalVolume(
        chest, load_anatomy_materials(), {"regions": {}, "max_scatterers": 300}, parts
    )


def test_paint_preserves_native_tissue_and_covers_surround_on_rotated_grid():
    chest = layer()
    angle = 0.3
    rotation = ((np.cos(angle), -np.sin(angle), 0), (np.sin(angle), np.cos(angle), 0), (0, 0, 1))
    grid = VoxelGrid((-0.0163, -0.0163, -0.0163), 0.004, (8, 8, 8), rotation)
    original = torch.zeros(grid.shape, dtype=torch.int32)
    original[4, 4, 4] = 30
    original[2, 2, 2] = 60
    result, counts = chest.paint(original, grid, SimpleNamespace(positions_m=np.zeros((8, 3))))
    centres = grid.world_centres("cpu")
    expected = torch.where(
        (centres.abs() < 0.01).all(-1), chest.ids["Soft tissue (body)"], chest.ids["Air"]
    ).int()
    expected[4, 4, 4] = 30
    torch.testing.assert_close(result, expected)
    assert original[2, 2, 2] == 60
    assert counts["scene:fitted_chest:Soft tissue (body)"] > 0


def test_soft_tissue_scatterers_remain_present_and_use_actual_density():
    chest = layer()
    cloud = chest.scatterers(1.0, 7)
    assert len(cloud.part_id) > 0
    assert torch.all(cloud.part_id == mp.CHEST_PART_IDS["scene:fitted_chest:Soft tissue (body)"])
    torch.testing.assert_close(cloud.move(None), chest.scatterers(1.0, 7).move(None))
    assert 0 < cloud.effective_density_per_mm3 < 1
    assert cloud.move(None).abs().max() <= 0.01


def test_interfaces_are_geometry_with_bounded_native_node_arrays():
    chest = layer()
    interfaces = chest.interfaces(None)
    assert interfaces
    assert sum(len(x.triangles) for x in interfaces) == len(chest.chest.tri)
    assert all(x.positions.shape == (8, 3) for x in interfaces)
    assert all(int(x.triangles.max()) < 8 for x in interfaces)


def test_chest_part_names_do_not_replace_existing_thorax_materials():
    assert not (mp.CHEST_PART_IDS.keys() & mp.THORAX_PART_IDS.keys())
    assert mp.part_ids()["scene:chest_muscle"] == 2109
    assert len(mp.CHEST_LABEL_NAMES) == 106
    assert len(set(mp.CHEST_PART_IDS.values())) == len(mp.CHEST_PART_IDS)
    assert set(mp.CHEST_PART_IDS.values()).isdisjoint(mp.THORAX_PART_IDS.values())


def test_label_volume_replaces_body_inside_its_cube_and_keeps_native_tissue(tmp_path):
    from cardioforger.anatomy import chest_labels

    labels = np.full((10, 19, 19), 7, np.uint16)
    labels[:, :, :4] = 2  # z <= -5.5 mm
    chest_labels.pack(
        labels,
        (-9.5, -9.0, -9.0),
        1.0,
        {7: "blood", 2: "body"},
        {7: chest_labels.LEFT_BLOOD, 2: "Soft tissue (body)"},
        tmp_path,
        {},
    )
    base = layer()
    chest = CategoricalVolume(
        base.chest,
        base.catalog,
        base.spec,
        SimpleNamespace(
            cells=torch.empty((0, 4), dtype=torch.int64), node_count=8, mesh_identity="fixture"
        ),
        chest_labels.load(tmp_path),
    )
    assert chest.identity != base.identity
    grid = VoxelGrid((-0.0163, -0.0163, -0.0163), 0.004, (8, 8, 8))
    original = torch.zeros(grid.shape, dtype=torch.int32)
    original[3, 3, 3] = 30
    result, counts = chest.paint(original, grid, SimpleNamespace(positions_m=np.zeros((8, 3))))
    plain, _ = base.paint(original, grid, SimpleNamespace(positions_m=np.zeros((8, 3))))
    blood = mp.CHEST_PART_IDS["scene:fitted_chest_left_blood"]
    # centers -14.3 + 4 i mm: x indices 2, 3 and y/z indices 2..5 fall in the volume cube
    inside = torch.zeros(grid.shape, dtype=torch.bool)
    inside[2:4, 2:6, 2:6] = True
    expected = torch.where(inside, blood, plain)
    expected[2:4, 2:6, 2] = chest.ids["Soft tissue (body)"]  # z = -6.3 mm: label index 3
    expected[3, 3, 3] = 30
    torch.testing.assert_close(result, expected)
    assert counts["scene:fitted_chest_left_blood"] == int((expected == blood).sum())
    assert chest.metadata()["labels_sha256"] == chest_labels.load(tmp_path).sha256()


def test_batched_shadow_preserves_every_material_sample_and_physical_origin():
    chest = layer()
    points = torch.tensor(
        [[0.001, 0.002, 0.003], [-0.009, 0.003, 0.001], [0.015, 0.005, 0.002]], dtype=torch.float64
    )
    origins = torch.tensor(
        [[x, 0.0, -0.009] for x in np.linspace(-0.008, 0.008, 11)], dtype=torch.float64
    )
    for dtype in [torch.float32, torch.float64]:
        expected = torch.stack(
            [
                chest.shadowing(points, o, 0.0, 2.5e6, baseline_db_cm_mhz=0.5, output_dtype=dtype)
                for o in origins
            ],
            1,
        )
        actual = chest.shadowing_batched(
            points, origins, 0.0, 2.5e6, baseline_db_cm_mhz=0.5, output_dtype=dtype
        )
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert chest.shadowing_batched(points, origins[:0], 0.0, 2.5e6).shape == (len(points), 0)
    assert chest.shadowing_batched(points[:0], origins, 0.0, 2.5e6).shape == (0, len(origins))
