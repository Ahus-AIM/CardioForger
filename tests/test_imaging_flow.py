import json

import numpy as np
import pytest
import torch
from imaging_support import hollow_block, make_parts
from test_imaging_frames_cli import write_frame
from test_imaging_mr import protocol_values

from cardioforger.cli import main
from cardioforger.imaging import frames
from cardioforger.imaging.flow import apply_flow_factors, velocity_volume
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr.protocol import MRProtocol, load_protocol
from cardioforger.imaging.mr.signal import SIGNAL_MODELS
from cardioforger.imaging.volume import VoxelGrid

FLOW = {"t_inflow_s": 0.01, "v_dephase_m_s": 0.5}


def flow_protocol(**changes):
    return MRProtocol.from_dict(protocol_values(sequence="bssfp_flow", flow=FLOW, **changes))


def write_flow(path, time_s, faces, mask, origin, spacing):
    np.savez_compressed(
        path,
        time_s=time_s,
        velocity_m_s=np.asarray(faces, dtype=np.float32),
        fluid_mask=mask,
        origin_m=np.asarray(origin, dtype=float),
        spacing_m=spacing,
        velocity_layout="mac-lower-faces",
    )


def field(tmp_path, faces, mask=None, origin=(0.0, 0.0, 0.0), spacing=0.01, time_s=0.0):
    mask = np.ones(faces.shape[1:], bool) if mask is None else mask
    write_flow(tmp_path / "flow-LH-000000.npz", time_s, faces, mask, origin, spacing)
    return frames.load_flow_field(tmp_path / "flow-LH-000000.npz")


def test_mac_faces_average_to_cell_centres(tmp_path):
    faces = np.zeros((3, 5, 4, 4), np.float32)
    faces[0] = np.arange(5, dtype=np.float32)[:, None, None]  # vx on x-lower faces: value i
    faces[1] = 10 * np.arange(4, dtype=np.float32)[None, :, None]
    mask = np.ones((5, 4, 4), bool)
    mask[0] = False
    flow = field(tmp_path, faces, mask)
    assert flow.velocity_m_s.dtype == np.float32 and len(flow.sha256) == 64
    assert np.allclose(flow.velocity_m_s[0][1:4], (np.arange(1, 4) + 0.5)[:, None, None])
    assert np.allclose(flow.velocity_m_s[1][1:, :3], 10 * (np.arange(3) + 0.5)[None, :, None])
    assert (flow.velocity_m_s[:, 0] == 0).all()  # masked cells carry nothing
    assert flow.velocity_m_s[0, -1, 0, 0] == 2.0  # last cell: missing upper face counts as zero


@pytest.mark.parametrize("order", ["C", "F"])
def test_mac_mask_preserves_reference_bits_and_nonfinite_background(order):
    values = np.arange(3 * 5 * 7 * 9, dtype=np.float32).reshape(3, 5, 7, 9) / 13
    values[:, 0, 0, 0] = np.nan
    values[:, -1, -1, -1] = np.inf
    faces = np.array(values, order=order)
    mask = np.ones(faces.shape[1:], dtype=bool)
    mask[:2] = False
    mask[-2:] = False
    expected = np.empty(faces.shape, dtype=np.float32)
    for axis in range(3):
        upper = np.zeros_like(faces[axis])
        low, high = [slice(None)] * 3, [slice(None)] * 3
        low[axis], high[axis] = slice(None, -1), slice(1, None)
        upper[tuple(low)] = faces[axis][tuple(high)]
        expected[axis] = 0.5 * (faces[axis] + upper)
    expected[:, ~mask] = 0.0
    snapshot = faces.copy()
    faces.flags.writeable = False
    mask.flags.writeable = False
    actual = frames.mac_to_cell_centres(faces, mask)
    assert actual.tobytes() == expected.tobytes()
    assert np.isfinite(actual).all()
    np.testing.assert_array_equal(faces, snapshot)


def test_flow_loader_rejects_other_layouts(tmp_path):
    np.savez(
        tmp_path / "flow-LH-000000.npz",
        time_s=0.0,
        velocity_m_s=np.zeros((3, 2, 2, 2), np.float32),
        fluid_mask=np.ones((2, 2, 2), bool),
        origin_m=np.zeros(3),
        spacing_m=0.01,
        velocity_layout="cell-centered",
    )
    with pytest.raises(ValueError, match="mac-lower-faces"):
        frames.load_flow_field(tmp_path / "flow-LH-000000.npz")


def linear_field(tmp_path, mask=None):
    """Cell-centered vx = 2 (x - 0.005) and vy = 3 (y - 0.005); built directly, not from faces."""
    n, h = 6, 0.01
    x = (np.arange(n) * h)[:, None, None] * np.ones((n, n, n))
    y = (np.arange(n) * h)[None, :, None] * np.ones((n, n, n))
    velocity = np.stack([2 * x, 3 * y, np.zeros_like(x)]).astype(np.float32)
    mask = np.ones((n, n, n), bool) if mask is None else mask
    return frames.FlowField(0.0, velocity, mask, (0.0, 0.0, 0.0), h, "0" * 64)


def test_resampling_onto_shifted_grid_is_trilinear_exact():
    flow = linear_field(None)
    grid = VoxelGrid((0.013, 0.007, 0.011), 0.004, (8, 8, 8))
    velocity, has_flow = velocity_volume(flow, grid, "cpu")
    x = 0.013 + (np.arange(8) + 0.5) * 0.004
    y = 0.007 + (np.arange(8) + 0.5) * 0.004
    assert velocity.dtype == torch.float32 and has_flow.dtype == torch.bool and has_flow.all()
    assert np.allclose(velocity[0, :, 3, 3].numpy(), 2 * x, atol=1e-6)
    assert np.allclose(velocity[1, 3, :, 3].numpy(), 3 * y, atol=1e-6)
    far = VoxelGrid((1.0, 1.0, 1.0), 0.004, (4, 4, 4))  # outside the saved block
    velocity, has_flow = velocity_volume(flow, far, "cpu")
    assert not has_flow.any() and (velocity == 0).all()


def test_resampling_respects_the_fluid_mask():
    mask = np.ones((6, 6, 6), bool)
    mask[:, :, :3] = False
    flow = linear_field(None, mask)
    grid = VoxelGrid((0.002, 0.002, 0.002), 0.01, (6, 6, 6))  # voxel k nearest to cell k + 1
    velocity, has_flow = velocity_volume(flow, grid, "cpu")
    assert has_flow[:5, :5, 2:5].all() and not has_flow[:, :, :2].any()
    assert (velocity[:, ~has_flow] == 0).all() and velocity[0, 2, 2, 3] != 0


def test_flow_sequence_matches_times_exactly(tmp_path):
    run, flows = tmp_path / "run", tmp_path / "flows"
    run.mkdir()
    flows.mkdir()
    positions = np.random.default_rng(0).random((5, 3))
    faces = np.ones((3, 3, 3, 3), np.float32)
    mask = np.ones((3, 3, 3), bool)
    for ms in (0, 2, 4):
        write_frame(run / f"frame-{ms:06d}.npz", positions, ms / 1000)
        write_flow(flows / f"flow-LH-{ms:06d}.npz", ms / 1000 + 5e-10, faces, mask, (0, 0, 0), 0.01)
    got = frames.frame_sequence(run, 5, "synthetic-mesh", flow_directory=flows)
    assert [f.flow.time_s for f in got] == pytest.approx([0.0, 0.002, 0.004], abs=1e-9)
    assert frames.frame_sequence(run, 5, "synthetic-mesh")[0].flow is None
    write_flow(flows / "flow-LH-000004.npz", 0.004 + 1e-6, faces, mask, (0, 0, 0), 0.01)
    with pytest.raises(ValueError, match="never interpolated"):
        frames.frame_sequence(run, 5, "synthetic-mesh", flow_directory=flows)
    (flows / "flow-LH-000004.npz").unlink()
    with pytest.raises(ValueError, match="No flow field"):
        frames.frame_sequence(run, 5, "synthetic-mesh", flow_directory=flows)


def uniform(velocity, shape=(8, 8, 8)):
    return torch.tensor(velocity, dtype=torch.float32)[:, None, None, None].expand(3, *shape)


def test_inflow_factor_zero_partial_and_saturating():
    protocol = flow_protocol()  # t_inflow 10 ms, slice 6 mm: saturates at 0.6 m/s through-plane
    signal = torch.full((8, 8, 8), 0.2)
    has_flow = torch.ones(8, 8, 8, dtype=torch.bool)
    normal = (0.0, 0.0, 1.0)

    def run(v, flagged=has_flow):
        return apply_flow_factors(
            signal, uniform(v), flagged, normal, protocol, spacing_m=0.001, fresh_signal=0.8
        )

    assert torch.allclose(run([0, 0, 0]), signal)
    assert torch.allclose(run([0, 0, 0.3]), torch.full_like(signal, 0.5))  # f = 0.5
    assert torch.allclose(run([0, 0, -0.3]), torch.full_like(signal, 0.5))  # direction-free
    assert torch.allclose(run([0, 0, 2.0]), torch.full_like(signal, 0.8))  # saturated
    assert torch.allclose(run([2.0, 0, 0]), signal)  # in-plane flow does not refresh
    assert torch.allclose(run([0, 0, 2.0], torch.zeros_like(has_flow)), signal)  # off: unchanged


def test_dephasing_factor_uniform_versus_sheared():
    protocol = flow_protocol()
    signal = torch.full((8, 8, 8), 1.0)
    has_flow = torch.ones(8, 8, 8, dtype=torch.bool)
    spacing, shear = 0.001, 250.0  # dv = 0.25 m/s per voxel, v_dephase 0.5 m/s
    y = (torch.arange(8, dtype=torch.float32) * spacing)[None, :, None].expand(8, 8, 8)
    sheared = torch.stack([shear * y, torch.zeros_like(y), torch.zeros_like(y)])
    out = apply_flow_factors(
        signal, sheared, has_flow, (0, 0, 1.0), protocol, spacing_m=spacing, fresh_signal=0.9
    )
    assert torch.allclose(out, torch.full_like(out, float(np.exp(-0.25))), atol=1e-6)
    still = apply_flow_factors(
        signal, uniform([0.2, 0.1, 0]), has_flow, (0, 0, 1.0), protocol, spacing_m=spacing,
        fresh_signal=0.9,
    )  # fmt: skip
    assert torch.allclose(still, signal)  # uniform in-plane velocity: no spread, no inflow


def test_flow_protocol_validation():
    assert flow_protocol().flow.t_inflow_s == 0.01
    assert "flow" not in MRProtocol.from_dict(protocol_values()).to_dict()
    with pytest.raises(ValueError, match="requires a flow block"):
        MRProtocol.from_dict(protocol_values(sequence="bssfp_flow"))
    with pytest.raises(ValueError, match="only valid"):
        MRProtocol.from_dict(protocol_values(flow=FLOW))
    for bad in (
        {"t_inflow_s": 0.0, "v_dephase_m_s": 0.5},
        {"t_inflow_s": 0.01, "v_dephase_m_s": -1.0},
        {"t_inflow_s": True, "v_dephase_m_s": 0.5},
        {"t_inflow_s": 0.01},
        {**FLOW, "extra": 1},
    ):
        with pytest.raises(ValueError):
            MRProtocol.from_dict(protocol_values(sequence="bssfp_flow", flow=bad))
    shipped = load_protocol(default_config_path("mr_bssfp_cine_flow_default.json"))
    assert shipped.sequence == "bssfp_flow" and shipped.flow is not None
    assert "bssfp_flow" in SIGNAL_MODELS
    assert "provenance" in json.loads(
        default_config_path("mr_bssfp_cine_flow_default.json").read_text()
    )


def write_case(root, parts, positions):
    root.mkdir()
    surfaces = [parts.cavity_triangles[n].numpy() for n in ("LV", "RA", "RV", "LA")]
    ids = np.concatenate(
        [np.full(len(s), i) for s, i in zip(surfaces, (131, 132, 130, 133), strict=True)]
    )
    params = np.zeros((len(parts.labels), 12))
    params[:, 10] = 30
    cells = parts.cells.numpy()
    np.savez(
        root / "case.npz",
        nodes=positions,
        initial_position=positions,
        cells=cells,
        gradient=np.zeros((len(cells), 4, 3)),
        volume=np.ones(len(cells)),
        basis=np.zeros((len(cells), 3, 3)),
        parameters=params,
        fixed=np.zeros((len(positions), 3), bool),
        triangles=np.vstack(surfaces),
        surface_ids=ids,
    )
    (root / "case.json").write_text(
        json.dumps({"settings_sha256": "s", "source_sha256": {"Nodes": "n"}})
    )


def test_render_mr_with_flow_end_to_end(tmp_path):
    points, cells, labels, surface = hollow_block()
    parts, positions = make_parts(points, cells, labels, cavity=surface)
    write_case(tmp_path / "case", parts, positions)
    run, flows = tmp_path / "run", tmp_path / "flows"
    run.mkdir()
    flows.mkdir()
    n, h = 20, 0.004
    faces = np.zeros((3, n, n, n), np.float32)
    faces[2] = 0.5  # through-plane (z) blood speed, m/s
    mask = np.zeros((n, n, n), bool)
    mask[:, :, 10:] = True  # flow only in the upper half of the domain (z > 0.04)
    for k in range(9):
        write_frame(run / f"frame-{k * 4:06d}.npz", positions, k * 0.004)
        write_flow(flows / f"flow-LH-{k * 4:06d}.npz", k * 0.004, faces, mask, (h / 2,) * 3, h)
    from beat_record_support import write_case_run

    write_case_run(
        run, tmp_path / "case", [{"time_s": k * 0.004, "position": positions} for k in range(9)]
    )
    bounds = ("0", "0", "0", "0.08", "0.08", "0.08")
    plane = {"center_m": [0.04, 0.04, 0.04], "normal": [0, 0, 1], "readout_axis": [1, 0, 0]}
    base = tmp_path / "protocol-static.json"
    base.write_text(json.dumps(protocol_values(plane=plane, fov_m=[0.08, 0.08])))
    moving = tmp_path / "protocol-flow.json"
    values = protocol_values(plane=plane, fov_m=[0.08, 0.08], sequence="bssfp_flow", flow=FLOW)
    moving.write_text(json.dumps(values))

    def render(protocol, name, *extra):
        out = tmp_path / name
        args = [
            "render-mr", "--native-only", str(run), "--case", str(tmp_path / "case"),
            "--roles", str(default_config_path("roles_karlsruhe_default.json")),
            "--materials", str(default_config_path("mr_materials_default.json")),
            "--protocol", str(protocol), "--output", str(out), "--device", "cpu",
            "--spacing-m", "0.002", "--bounds-m", *bounds, "--seed", "1", *extra,
        ]  # fmt: skip
        return main(args), out

    code, static_out = render(base, "static")
    assert code == 0
    code, flow_out = render(moving, "flow", "--flow", str(flows))
    assert code == 0
    static = np.load(static_out / "cine.npz")["magnitude"]
    flowing = np.load(flow_out / "cine.npz")["magnitude"]
    assert flowing.max() > static.max()  # inflow refreshes blood signal
    assert np.allclose(flowing[:, :2], static[:, :2])  # wall rows far from the cavity unchanged
    meta = json.loads((flow_out / "metadata.json").read_text())
    block = meta["flow"]
    assert block["carried_flow"] == ["lumen:LV"] and block["static"] == []
    lv = block["blood_compartments"]["lumen:LV"]
    assert 0 < lv["flow_voxel_frames"] < lv["blood_voxel_frames"]  # lower half stays static
    assert "right heart" in block["domain_note"] and len(block["source"]) == 9
    assert meta["plane"]["display_convention"].startswith("image array [row, col]")
    assert json.loads((static_out / "metadata.json").read_text())["flow"] is None
    with pytest.raises(ValueError, match="--flow"):
        render(moving, "missing")
    with pytest.raises(ValueError, match="--flow"):
        render(base, "extra", "--flow", str(flows))


def _group_dir(tmp_path, name, groups):
    directory = tmp_path / name
    directory.mkdir()
    faces = np.zeros((3, 3, 3, 3), np.float32)
    mask = np.ones((3, 3, 3), bool)
    for group in groups:
        for ms in (0, 4):
            write_flow(
                directory / f"flow-{group}-{ms:06d}.npz", ms / 1000, faces, mask, (0,) * 3, 0.01
            )
    return directory


def test_flow_groups_table_and_discovery(tmp_path):
    from cardioforger.imaging import flow_groups
    from cardioforger.imaging.us.flow import FlowSeries

    assert flow_groups.group_chambers("FH") == ("LV", "LA", "RV", "RA")
    assert flow_groups.group_chambers("LH") == ("LV", "LA")
    assert flow_groups.group_chambers("RH") == ("RV", "RA")
    with pytest.raises(ValueError, match="no chamber mapping"):
        flow_groups.group_chambers("XX")
    directory = _group_dir(tmp_path, "fh", ["FH"])
    assert [t for t, _ in frames.flow_index(directory)] == [0.0, 0.004]
    field_fh = frames.load_flow_field(directory / "flow-FH-000004.npz")
    assert field_fh.group == "FH" and field_fh.chambers == ("LV", "LA", "RV", "RA")
    assert FlowSeries(directory, "cpu").chambers == ("LV", "LA", "RV", "RA")
    lh = _group_dir(tmp_path, "lh", ["LH"])
    assert frames.load_flow_field(lh / "flow-LH-000000.npz").group == "LH"


def test_mixed_flow_groups_are_an_error(tmp_path):
    from cardioforger.imaging.us.flow import FlowSeries

    directory = _group_dir(tmp_path, "mixed", ["LH", "FH"])
    with pytest.raises(ValueError, match="Several flow groups"):
        frames.flow_index(directory)
    with pytest.raises(ValueError, match="Several flow groups"):
        FlowSeries(directory, "cpu")
    with pytest.raises(ValueError, match="No flow"):
        frames.flow_index(tmp_path / "mixed" / ".." / "mixed" / "..")


def test_flow_discovery_keeps_disk_order_then_unique_virtual_order(tmp_path, monkeypatch):
    from cardioforger.flow import replay_fields
    from cardioforger.imaging.flow_groups import discover

    first = tmp_path / "flow-FH-000001.npz"
    third = tmp_path / "flow-FH-000003.npz"
    first.touch()
    third.touch()
    (tmp_path / "unrelated.txt").touch()
    second = tmp_path / "flow-FH-000002.npz"
    fourth = tmp_path / "flow-FH-000004.npz"
    monkeypatch.setattr(
        replay_fields,
        "field_paths",
        lambda _: {3: third, 2: second, 4: fourth, 1: first, 99: second},
    )
    assert discover(tmp_path) == ("FH", [first, third, second, fourth])


def test_flow_discovery_rejects_mixed_disk_and_virtual_groups(tmp_path, monkeypatch):
    from cardioforger.flow import replay_fields
    from cardioforger.imaging.flow_groups import discover

    (tmp_path / "flow-LH-000001.npz").touch()
    monkeypatch.setattr(
        replay_fields, "field_paths", lambda _: {1: tmp_path / "flow-RH-000001.npz"}
    )
    with pytest.raises(ValueError, match="Several flow groups"):
        discover(tmp_path)
