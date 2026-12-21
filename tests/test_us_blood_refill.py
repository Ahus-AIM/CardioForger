"""Moving-lumen coverage with persistent source identity, without inferred flow."""

from types import SimpleNamespace

import torch

from cardioforger.imaging.us.flow import WallFollowingRefill
from cardioforger.imaging.volume import VoxelGrid


def test_wall_refill_covers_new_lumen_and_keeps_material_identity():
    vertices = torch.tensor(
        [[0.0, 0.0, 0.0], [0.004, 0.0, 0.0], [0.0, 0.004, 0.0], [0.0, 0.0, 0.004]],
        dtype=torch.float64,
    )
    blood = SimpleNamespace(
        chamber=torch.tensor([0]),
        wall_mask=torch.tensor([True]),
        seed_positions=torch.tensor([[0.0005, 0.0005, 0.0005]], dtype=torch.float64),
        amplitude=torch.tensor([-0.7]),
        wall_vertices=torch.arange(4),
        wall_neighbours=torch.tensor([[0, 1, 2, 3]]),
        wall_weights=torch.full((1, 4), 0.25, dtype=torch.float64),
        wall_rest=vertices,
        count=1,
    )
    cloud = WallFollowingRefill(blood, 0, 0.75, 8.0, 0.015, 0.001, 7, "cpu")
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.001, (4, 4, 4))
    lumen = torch.ones((4, 4, 4), dtype=torch.bool)
    points, amplitude, ids = cloud.update(vertices, grid, lumen)
    assert len(ids) > 400  # actual 64 mm³ raster lumen, 512 expected particles
    assert torch.unique(ids).numel() == len(ids)
    assert ids[0] == 0 and amplitude[0] == -0.7
    original_ids, original_amplitude = ids.clone(), amplitude.clone()
    # Pure wall translation preserves all anchors and signs; no invented fluid speed.
    shift = vertices.new_tensor([0.001, 0.0, 0.0])
    torch.testing.assert_close(cloud.positions(vertices + shift), points + shift)
    moved_grid = VoxelGrid((0.001, 0.0, 0.0), 0.001, (4, 4, 4))
    _, amplitude, ids = cloud.update(vertices + shift, moved_grid, lumen)
    assert torch.equal(ids, original_ids)
    assert torch.equal(amplitude, original_amplitude)
    assert cloud.describe()["resolved_blood_velocity"].startswith("unknown")
    # Drop all old sources, then refill: retired identities may never be reused.
    empty = torch.zeros_like(lumen)
    cloud.update(vertices + shift, moved_grid, empty)
    _, _, new_ids = cloud.update(vertices + shift, moved_grid, lumen)
    assert new_ids.min() > original_ids.max()


def test_renderer_eight_moving_lumens_keep_dynamic_source_and_spectral_identities():
    from dataclasses import replace

    import numpy as np
    from imaging_support import make_frame
    from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.us.protocol import USProbe
    from cardioforger.imaging.us.realism import USRealism
    from cardioforger.imaging.us.renderer import USRenderer

    points, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, surfaces, roles.wall_bands_m())
    centre = np.array([0.04, 0.04, 0.04])
    frames = [
        make_frame(centre + (points - centre) * (1 + 0.5 * t / 0.07), t)
        for t in np.arange(9) * 0.01
    ]
    p = small_protocol(
        elements=4,
        transmits=2,
        samples_axial=16,
        lines=4,
        frames=8,
        start_time_s=0.0,
        frame_interval_s=0.01,
        scatterers_per_mm3=0.0001,
        blood_scatterers_per_mm3=0.01,
        motion_sampling="linear_saved_state",
        myocardial_backscatter_power=3.9,
        receive_noise_db=None,
        depth_gain="geometric",
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        realism=USRealism(wall_blood_refill=0.75),
    )
    renderer = USRenderer(7, deposit="torch")
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), p, "cpu", frames[0])
    initial_count = prepared.scene["blood"].count
    master = prepared.scene["amplitude"].clone()
    captured = []
    simulate = prepared.engine.simulate_transmit

    def checked(tx, positions, amplitude, *, myocardial_mask=None):
        if myocardial_mask is None:
            return simulate(tx, positions, amplitude)
        assert len(positions) == len(amplitude) == len(myocardial_mask)
        ids = prepared.scene["current_source_ids"]
        assert len(ids) == len(amplitude) and len(ids.unique()) == len(ids)
        assert not myocardial_mask[ids < 0].any()
        captured.append(len(prepared.scene["current_blood_ids"]))
        return simulate(tx, positions, amplitude, myocardial_mask=myocardial_mask)

    prepared.engine.simulate_transmit = checked
    result = renderer.render(prepared, frames)
    assert len(result.bmode) == 8 and torch.isfinite(result.bmode).all()
    expected = np.arange(8)[:, None] * 0.01 + p.pulse_repetition_interval_s * np.arange(2)[None]
    np.testing.assert_array_equal(result.transmit_times_s, expected)
    assert captured[-1] > initial_count * 1.5
    assert torch.equal(prepared.scene["amplitude"], master)
    report = result.metadata()["scatterers"]["wall_blood_refill"]
    assert report["enabled"] and len(report["blood_count_per_transmit"]) == 16
    assert all(info["persistent_source_ids"] for info in report["chambers"].values())
    assert any(sum(info["born"]) > 0 for info in report["chambers"].values())
    # Zero remains the explicit original fixed-count source policy.
    off = replace(p, realism=USRealism())
    original = USRenderer(7, deposit="torch")
    base = original.prepare(parts, MaterialSet(roles, materials), off, "cpu", frames[0])
    before = base.scene["blood"].count
    old_result = original.render(base, frames)
    assert not old_result.metadata()["scatterers"]["wall_blood_refill"]["enabled"]
    assert base.scene["blood"].count == before


def test_renderer_linear_saved_state_and_actual_flow_keep_current_material_mask(tmp_path):
    import numpy as np
    from imaging_support import make_frame
    from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.us.flow import FlowSeries
    from cardioforger.imaging.us.protocol import USProbe
    from cardioforger.imaging.us.renderer import USRenderer

    # Compatible saved MAC fields, not a velocity invented from wall displacement.
    for time in [0.0, 0.1]:
        faces = np.zeros((3, 64, 16, 16), dtype=np.float32)
        faces[0] = 0.1
        np.savez(
            tmp_path / f"flow-LH-{int(time * 1000):06d}.npz",
            time_s=time,
            velocity_m_s=faces,
            fluid_mask=np.ones((64, 16, 16), bool),
            origin_m=np.array([-0.02, -0.02, -0.02]),
            spacing_m=0.01,
            velocity_layout="mac-lower-faces",
        )
    points, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(points, cells, labels, surfaces, roles.wall_bands_m())
    frames = [make_frame(points, t) for t in [0.0, 0.01]]
    p = small_protocol(
        elements=4,
        transmits=2,
        samples_axial=16,
        lines=4,
        frames=1,
        start_time_s=0.001,
        motion_sampling="linear_saved_state",
        myocardial_backscatter_power=3.9,
        blood_reseed_threshold=0,
        scatterers_per_mm3=0.0001,
        blood_scatterers_per_mm3=0.001,
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        receive_noise_db=None,
    )
    renderer = USRenderer(7, flow_directory=tmp_path, deposit="torch")
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), p, "cpu", frames[0])
    assert isinstance(prepared.scene["flow"], FlowSeries)
    initial = prepared.scene["blood"].seed_positions.clone()
    result = renderer.render(prepared, frames)
    ids = prepared.scene["current_source_ids"]
    assert len(ids.unique()) == len(ids)
    expected = p.start_time_s + p.pulse_repetition_interval_s * np.arange(2)[None]
    np.testing.assert_array_equal(result.transmit_times_s, expected)
    report = result.metadata()["scatterers"]
    assert report["flow_files"] == 2
    assert len(report["wall_blood_refill"]["blood_count_per_transmit"]) == 2
    assert torch.equal(prepared.scene["blood"].seed_positions, initial)
    assert torch.isfinite(result.bmode).all()
