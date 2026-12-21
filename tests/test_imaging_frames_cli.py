import json

import numpy as np
import pytest
from imaging_support import IDENTITY, cube_mesh, make_parts

from cardioforger.cli import main
from cardioforger.imaging import frames
from cardioforger.imaging.materials import default_config_path


def write_frame(path, positions, time_s, circulation=True):
    extra = {}
    if circulation:
        extra = {
            "pressure_mmhg_lv_ra_rv_la": np.array([100.0, 5, 20, 8]),
            "circulation": np.arange(17.0),
        }
    from beat_record_support import write_run

    directory = path.parent
    steps = []
    chunk = directory / "beat-000000.npz"
    if chunk.exists():
        with np.load(chunk) as saved:
            steps = [
                {key: saved[key][i] for key in saved.files} for i in range(len(saved["time_s"]))
            ]
    steps.append(dict(time_s=time_s, position=positions, **extra))
    write_run(directory, sorted(steps, key=lambda row: float(row["time_s"])))


def test_load_frame_and_sequence(tmp_path):
    positions = np.random.default_rng(0).random((5, 3))
    for ms in (30, 10, 20, 0):
        write_frame(tmp_path / f"frame-{ms:06d}.npz", positions + ms, ms / 1000)
    frame = frames.frame_sequence(tmp_path, 5, IDENTITY, start=0.01, end=0.01)[0]
    assert frame.time_s == 0.01 and frame.schema_version == 1
    assert frame.pressures_mmhg["LV"] == 100.0
    assert frame.valve_openings == dict(zip(frames.VALVE_ORDER, [12.0, 13, 14, 15], strict=True))
    assert frame.valve_flows["mitral"] == 11.0
    assert len(frame.source_identity) == 64
    assert not frame.positions_m.flags.writeable
    seq = frames.frame_sequence(tmp_path, 5, IDENTITY)
    assert [f.time_s for f in seq] == [0.0, 0.01, 0.02, 0.03]
    sub = frames.frame_sequence(tmp_path, 5, IDENTITY, start=0.005, stride=2, limit=1)
    assert [f.time_s for f in sub] == [0.01]
    with pytest.raises(ValueError, match="mesh has"):
        frames.frame_sequence(tmp_path, 6, IDENTITY, start=0.01, end=0.01)
    with pytest.raises(ValueError):
        frames.frame_sequence(tmp_path, 5, IDENTITY, stride=0)


def test_optional_arrays_stay_missing(tmp_path):
    write_frame(tmp_path / "frame-000000.npz", np.zeros((3, 3)), 0.0, circulation=False)
    frame = frames.frame_sequence(tmp_path, 3, IDENTITY, start=0.0, end=0.0)[0]
    assert frame.pressures_mmhg is None and frame.valve_openings is None


def test_render_ct_cli_on_synthetic_case(tmp_path):
    points, cells, _ = cube_mesh(2, 0.02, origin=(-0.01, -0.01, -0.01))
    parts, positions = make_parts(points, cells, np.full(len(cells), 30))
    case = tmp_path / "case"
    case.mkdir()
    surfaces = np.vstack([parts.cavity_triangles[n].numpy() for n in ("LV", "RA", "RV", "LA")])
    ids = np.repeat([131, 132, 130, 133], 4)
    params = np.zeros((len(cells), 12))
    params[:, 10] = 30
    np.savez(
        case / "case.npz",
        nodes=positions,
        initial_position=positions,
        cells=cells,
        gradient=np.zeros((len(cells), 4, 3)),
        volume=np.ones(len(cells)),
        basis=np.zeros((len(cells), 3, 3)),
        parameters=params,
        fixed=np.zeros((len(positions), 3), bool),
        triangles=surfaces,
        surface_ids=ids,
    )
    (case / "case.json").write_text(
        json.dumps({"settings_sha256": "s", "source_sha256": {"Nodes": "n"}})
    )
    run = tmp_path / "run"
    run.mkdir()
    for k in range(6):
        write_frame(run / f"frame-{k * 10:06d}.npz", positions, k * 0.01)
    from beat_record_support import write_case_run

    write_case_run(run, case, [{"time_s": k * 0.01, "position": positions} for k in range(6)])
    acq = json.loads((default_config_path("ct_acquisition_default.json")).read_text())
    acq.update(
        detector_rows=8,
        detector_cols=16,
        detector_pitch_m=[0.008, 0.008],
        projections=6,
        rotation_time_s=0.06,
        start_time_s=0.0,
        photons_per_ray=1e5,
    )
    acq_path = tmp_path / "acq.json"
    acq_path.write_text(json.dumps(acq))
    out = tmp_path / "out"
    code = main(
        [
            "render-ct",
            "--native-only",
            str(run),
            "--case",
            str(case),
            "--roles",
            str(default_config_path("roles_karlsruhe_default.json")),
            "--materials",
            str(default_config_path("ct_materials_default.json")),
            "--acquisition",
            str(acq_path),
            "--output",
            str(out),
            "--device",
            "cpu",
            "--spacing-m",
            "0.004",
            "--bounds-m",
            "-0.03",
            "-0.03",
            "-0.03",
            "0.03",
            "0.03",
            "0.03",
            "--seed",
            "1",
        ]
    )
    assert code == 0
    for name in ("projections.npz", "reconstruction.npz", "metadata.json"):
        assert (out / name).exists()
    meta = json.loads((out / "metadata.json").read_text())
    assert meta["device"] == "cpu" and len(meta["frames"]["used"]) == 6


def test_frame_selection_includes_accumulated_clock_boundary_without_filling_missing_frames():
    from cardioforger.imaging.ct.gating import default_max_gap, nearest_frames
    from cardioforger.imaging.frames import select_index

    # Same cumsum-versus-protocol arithmetic as accepted 1 ms native steps.
    clock = np.cumsum(np.full(2404, 0.001))
    rows = [(float(clock[i - 1]), str(i)) for i in range(4, 2405, 4)]
    selected = select_index(rows, 0.804, 0.804 + 0.032)
    assert len(selected) == 9 and selected[-1][1] == "836"
    times = np.array([t for t, _ in selected])
    queries = 0.804 + np.arange(160) * 0.032 / 160
    assert nearest_frames(queries, times, default_max_gap(times)).shape == (160,)
    later = select_index(rows, 1.604, 2.404)
    assert len(later) == 201 and later[0][1] == "1604" and later[-1][1] == "2404"
    # A genuinely missing endpoint remains a coverage error, not interpolation.
    with pytest.raises(ValueError, match="extend the frame range"):
        nearest_frames(queries, times[:-1], default_max_gap(times[:-1]))
    assert select_index([(0.836 + 1e-10, "outside")], end=0.836) == []


def test_imaging_frame_retains_shell_pose_without_duplicate_mechanics():
    from test_imaging_shell_leaflets import FakeRecord

    from cardioforger.core.beat_record import BeatFrame
    from cardioforger.imaging.frames import beat_frame_to_imaging

    pose = BeatFrame(
        index=0,
        time_s=1.0,
        position=np.zeros((3, 3)),
        velocity=np.ones((3, 3)),
        acceleration=np.ones((3, 3)),
        shell_aortic_position_m=np.ones((4, 3)),
        shell_mitral_position_m=np.ones((4, 3)),
    )
    record = FakeRecord(valid=(True,))
    record.times = np.array([1.0])
    record.frame = lambda index: pose
    record.step_source = lambda index: ("source", "a" * 64)
    image = beat_frame_to_imaging(record, 0, 3, "mesh")
    from dataclasses import fields

    assert "_source_frame" not in {f.name for f in fields(image)}
    owner, saved = image._source_frame
    assert owner() is record and saved.position is not image.positions_m
    assert np.array_equal(saved.position, image.positions_m)
    assert saved.shell_aortic_position_m is not pose.shell_aortic_position_m
    assert np.array_equal(saved.shell_aortic_position_m, pose.shell_aortic_position_m)
    assert not saved.shell_aortic_position_m.flags.writeable
    assert not saved.position.flags.writeable
    assert not hasattr(saved, "acceleration") and not hasattr(saved, "velocity")
    from cardioforger.imaging.scene.shell_leaflets import (
        AcceptedShellLayer,
        RecordShellSource,
    )

    def no_reread(index):
        pytest.fail("canonical accepted pose must not be reread")

    record.frame = no_reread
    layer = AcceptedShellLayer(RecordShellSource(record), image, "cpu")
    assert np.array_equal(layer._surfaces(image)[0].vertices_m, pose.shell_aortic_position_m)

    image.positions_m.setflags(write=True)
    image.positions_m[:] += 1
    assert not np.array_equal(saved.position, image.positions_m)
    with pytest.raises(ValueError, match="differs from actual"):
        layer._surfaces(image)


def test_scanner_frame_uses_selective_kinematics_and_keeps_shell_snapshot_with_flow(
    tmp_path, monkeypatch
):
    from beat_record_support import write_run

    position = np.arange(15).reshape(5, 3) * 0.001
    velocity = np.full_like(position, 0.03)
    shell = np.arange(12).reshape(4, 3) * 0.002
    write_run(
        tmp_path,
        [
            {
                "time_s": 0.004,
                "position": position,
                "velocity": velocity,
                "shell_valid": True,
                "shell_aortic_position_m": shell,
                "pressure_mmhg_lv_ra_rv_la": np.array([100.0, 5, 20, 8]),
                "circulation": np.arange(17.0),
            }
        ],
        voltage=[np.ones(100, np.float16)],
    )
    record = frames.open_record(tmp_path)
    get = record._cache.get

    def selected_only(path, name):
        assert name not in {"stretch", "tension_pa", "acceleration", "voltage_mv"}
        return get(path, name)

    monkeypatch.setattr(record._cache, "get", selected_only)
    monkeypatch.setattr(record, "frame", lambda index: pytest.fail("full frame read"))
    image = frames.beat_frame_to_imaging(record, 0, len(position), "mesh")
    np.testing.assert_array_equal(image.positions_m, position)
    np.testing.assert_array_equal(image.velocities_m_s, velocity)
    assert image.pressures_mmhg["LV"] == 100
    assert image.valve_openings["aortic"] == 12
    with_flow = frames._with_flow(image, None)
    assert with_flow._source_frame is image._source_frame
    np.testing.assert_array_equal(with_flow._source_frame[1].shell_aortic_position_m, shell)
    assert not with_flow._source_frame[1].shell_aortic_position_m.flags.writeable
