"""Native solid vessel proxies have blood interiors and open lateral walls."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.scene.native_outlets import NativeOutletLayer
from cardioforger.imaging.scene.shell_leaflets import append_shell_scene
from cardioforger.imaging.volume import VoxelGrid


def fixture(*, tagged=True, device="cpu"):
    points = torch.tensor(
        [[x, y, z] for z in (0.0, 0.04) for y in (-0.01, 0.01) for x in (-0.01, 0.01)],
        dtype=torch.float64,
        device=device,
    )
    points = torch.cat((points, points.new_tensor([[0, 0, 0.02], [0, 0, -0.01]])))
    faces = torch.tensor(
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
        ],
        device=device,
    )
    cells = torch.cat(
        (
            torch.cat((faces, faces.new_full((12, 1), 8)), 1),
            torch.cat((faces[:2], faces.new_full((2, 1), 9)), 1),
        )
    )
    parts = SimpleNamespace(
        cells=cells,
        labels=cells.new_tensor([39] * 12 + [35] * 2),
        node_count=10,
        mesh_identity="native-outlet-fixture",
        outlet_triangles=faces[2:4] if tagged else None,
        wall_band_m={39: 0.001},
    )
    frame = SimpleNamespace(positions_m=points, time_s=0.0)
    return NativeOutletLayer(parts, frame, device), frame


@pytest.mark.parametrize("tagged", [True, False])
def test_open_ends_are_blood_while_lateral_wall_remains(tagged):
    layer, frame = fixture(tagged=tagged)
    assert layer.summary["lateral_faces"] == 8
    assert layer.summary["removed_cap_faces"] == 2
    assert layer.summary["proximal_open_faces"] == 2
    points = torch.tensor(
        [[0, 0, 0.02], [0, 0, 0], [0, 0, 0.04], [0.0096, 0, 0.02], [0.02, 0, 0.02]],
        dtype=torch.float64,
    )
    assert layer.solid_occupancy(points, frame).tolist() == [False, False, False, True, False]
    assert layer.material_role_overrides == {39: "blood"}
    (interface,) = layer.interfaces(frame)
    assert (interface.first_role, interface.second_role) == ("blood", "vessel_unknown")
    assert len(interface.triangles) == 8


def test_voxel_paint_defers_to_the_raster_split():
    layer, frame = fixture()
    grid = VoxelGrid((-0.010, -0.010, -0.0005), 0.001, (20, 20, 41))
    part = torch.full(grid.shape, 39, dtype=torch.int32)
    painted, counts = layer.paint(part, grid, frame)
    assert painted is part and counts == {}


def test_wall_samples_are_persistent_move_rigidly_and_retain_geometry_gradients():
    layer, frame = fixture()
    cloud = layer.scatterers(0.5, 7)
    a, b = cloud.move(frame), layer.scatterers(0.5, 7).move(frame)
    torch.testing.assert_close(a, b, rtol=0, atol=0)
    assert len(a) > 0
    assert cloud.part_id.unique().tolist() == [39]
    shift = a.new_tensor([0.003, -0.005, 0.002])
    moved = SimpleNamespace(positions_m=frame.positions_m + shift)
    torch.testing.assert_close(cloud.move(moved), a + shift, rtol=1e-12, atol=1e-12)
    x = frame.positions_m.clone().requires_grad_()
    live = SimpleNamespace(positions_m=x)
    loss = cloud.move(live).square().sum() + layer.interfaces(live)[0].positions.square().sum()
    (grad,) = torch.autograd.grad(loss, x)
    assert torch.isfinite(grad).all() and grad.abs().max() > 0


def test_common_scene_always_uses_native_blood_lumen(tmp_path):
    layer, frame = fixture()
    args = SimpleNamespace(run=tmp_path, no_shell_leaflets=True)
    scene = append_shell_scene(None, args, frame, "cpu", parts=layer.parts)
    assert scene.material_role_overrides == {39: "blood"}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA native outlet occupancy parity")
def test_cuda_wall_occupancy_matches_reference():
    layer, frame = fixture(device="cuda:0")
    rng = np.random.default_rng(81)
    points = torch.tensor(
        rng.uniform([-0.012, -0.012, 0], [0.012, 0.012, 0.04], (300, 3)), device="cuda:0"
    )
    actual = layer.solid_occupancy(points, frame)
    cpu_layer, cpu_frame = fixture()
    torch.testing.assert_close(actual.cpu(), cpu_layer.solid_occupancy(points.cpu(), cpu_frame))


def test_pericardial_echo_exclusion_keeps_only_sources_outside_native_passage():
    from cardioforger.imaging.scene.layer import LayerInterface, LayerScatterers
    from cardioforger.imaging.scene.passage_exclusion import PassageExclusion

    layer, frame = fixture()
    exclusion = PassageExclusion(layer.parts, frame, [39])
    samples = torch.tensor([[0, 0, 0.02], [0.02, 0, 0.02]], dtype=torch.float64)
    cloud = LayerScatterers(
        torch.tensor([2001, 2001]),
        {"scene:epicardial_fat": 2},
        7,
        lambda f: samples + (f.positions_m[0] - frame.positions_m[0]),
    )
    clipped = exclusion.filter_cloud(cloud)
    assert clipped.counts_by_part == {"scene:epicardial_fat": 1}
    torch.testing.assert_close(clipped.move(frame), samples[1:])
    x = frame.positions_m.clone().requires_grad_()
    clipped.move(SimpleNamespace(positions_m=x)).sum().backward()
    torch.testing.assert_close(x.grad[0], torch.ones(3, dtype=x.dtype))
    positions = samples.repeat_interleave(3, dim=0)
    positions[:, 1] += positions.new_tensor([0, 0.001, -0.001] * 2)
    faces = torch.arange(6).reshape(2, 3)
    item = LayerInterface(
        "pericardium:fluid",
        positions,
        faces,
        "serous_fluid",
        "pericardial_surface",
        _normal_valid_provider=lambda: torch.tensor([True, False]),
    )
    (filtered,) = exclusion.filter_interfaces([item], [item])
    torch.testing.assert_close(filtered.triangles, faces[1:])
    assert filtered.normal_validity().tolist() == [False]


def test_rf_bound_contains_moving_wall_cloud_and_complete_interface_packet():
    layer, frame = fixture()
    cloud = layer.scatterers(0.1, 13)
    origin = torch.tensor([0.021, -0.012, -0.03], dtype=torch.float64)
    for scale in (0.7, 1.3):
        moved = SimpleNamespace(positions_m=frame.positions_m * scale + 0.02)
        bound = layer.rf_record_radius_bound([moved], origin)
        assert cloud.rf_record_radius_bound([moved], origin) == bound
        native_radius = (moved.positions_m.double() - origin).norm(dim=-1).max()
        reused = layer.rf_record_radius_bound(
            [moved], origin, motion_reach=SimpleNamespace(native_vertex_radius=native_radius)
        )
        assert reused <= bound
        for points in (cloud.move(moved), layer.interfaces(moved)[0].positions):
            assert float((points.double() - origin).norm(dim=-1).max()) <= reused
    # A native vertex outside the lateral wall is still in the interface packet.
    moved.positions_m[-1] = torch.tensor([0.8, 0.0, 0.0])
    assert layer.rf_record_radius_bound([moved], origin) > 0.7
    moved.positions_m[-1, 0] = float("nan")
    assert layer.rf_record_radius_bound([moved], origin) is None
