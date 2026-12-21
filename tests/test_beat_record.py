"""Beat record: chunking, manifest, resume and shell registration."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.core.beat_record import (
    COORDINATE_SYSTEM,
    MANIFEST,
    BeatRecord,
    BeatRecordWriter,
    ShellRegistrar,
)

NODES = 12


def definition(seed=0, vertices=9, source_nodes=NODES):
    """Minimal stand-in with the attributes ``registered_shell_positions`` reads."""
    rng = np.random.default_rng(seed)
    reference = rng.normal(size=(source_nodes, 3)) * 0.01
    ids = rng.integers(0, source_nodes, size=(5, 3))
    weights = rng.random((5, 3))
    weights /= weights.sum(1, keepdims=True)
    return SimpleNamespace(
        annulus=SimpleNamespace(
            source_node_ids=ids, weights=weights, vertex_ids=np.arange(5), provenance={}
        ),
        reference_source_nodes_m=reference,
        vertices_m=rng.normal(size=(vertices, 3)) * 0.01,
        pressure_normal=np.array([0.2, 0.3, 0.9]),
        fingerprint=lambda: "synthetic",
    )


def heart_arrays(step, rng):
    position = rng.normal(size=(NODES, 3)) + step
    return {
        "position": position,
        "velocity": rng.normal(size=(NODES, 3)),
        "acceleration": rng.normal(size=(NODES, 3)),
        "stretch": rng.random(7),
        "tension_pa": rng.random(7),
        "pressure_mmhg_lv_ra_rv_la": rng.random(4),
        "circulation": rng.random(5),
        "valve_tricuspid_position_m": rng.random((4, 3)),
        "valve_tricuspid_triangles": np.arange(6).reshape(2, 3),
        "valve_aortic_position_m": rng.random((4, 3)),
    }


def static_arrays():
    return {
        "coordinate_system": np.str_(COORDINATE_SYSTEM),
        "mesh_node_count": np.int64(NODES),
        "reduced_valve_tricuspid_triangles": np.arange(6).reshape(2, 3),
    }


def write_steps(directory, count, chunk_steps, *, registrar=None, locals_=None, checkpoint_at=()):
    rng = np.random.default_rng(1)
    writer = BeatRecordWriter(
        directory,
        chunk_steps=chunk_steps,
        static_arrays=static_arrays(),
        registrar=registrar,
        cadence={"export_every_steps": 1},
    )
    stored = []
    for step in range(count + 1):
        arrays = heart_arrays(step, rng)
        shell = None if locals_ is None else locals_(step)
        writer.append(step * 0.001, arrays, shell=shell, initial=step == 0)
        stored.append(arrays)
        if step in checkpoint_at:
            writer.checkpoint()
    return writer, stored


def test_chunking_counts_accepted_steps_and_closes_partial(tmp_path):
    writer, stored = write_steps(tmp_path, 7, 3)
    writer.close()
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    sizes = [c["n_steps"] for c in manifest["chunks"]]
    # initial state rides in the first chunk without counting toward its 3 accepted steps
    assert sizes == [4, 3, 1]
    assert manifest["status"] == "complete" and manifest["steps"] == 8
    assert [c["first_step"] for c in manifest["chunks"]] == [0, 4, 7]
    assert manifest["coordinate_system"] == COORDINATE_SYSTEM
    for chunk in manifest["chunks"]:
        assert (tmp_path / chunk["file"]).stat().st_size == chunk["bytes"]
    assert sorted(p.name for p in tmp_path.glob("beat-0*.npz")) == [
        c["file"] for c in manifest["chunks"]
    ]
    record = BeatRecord.open(tmp_path)
    assert record.layout == "unified" and len(record) == 8
    np.testing.assert_array_equal(record.times, np.arange(8) * 0.001)
    for i in (0, 3, 4, 7):
        frame = record.frame(i)
        assert frame.position.dtype == np.float64
        np.testing.assert_array_equal(frame.position, stored[i]["position"])
        # the position alone: the same array, without decoding the step's other arrays
        np.testing.assert_array_equal(record.positions(i), frame.position)
        assert record.positions(i).dtype == np.float64
        np.testing.assert_array_equal(frame.circulation, stored[i]["circulation"])
        # reduced valve without a shell is kept; its constant topology is not repeated
        assert set(frame.reduced_valves) == {
            "valve_tricuspid_position_m",
            "valve_aortic_position_m",
        }
    stacked = record.series("position")
    assert stacked.shape == (8, NODES, 3)
    np.testing.assert_array_equal(stacked[5], stored[5]["position"])
    assert record.at_time(0.004).index == 4
    with pytest.raises(ValueError):
        record.at_time(0.0042)
    assert [f.index for f in record.iter_frames(2, 5)] == [2, 3, 4]
    assert record.static.reduced_valves["valve_tricuspid_triangles"].shape == (2, 3)


def test_checkpoint_publishes_partial_chunk_and_continues(tmp_path):
    writer, _ = write_steps(tmp_path, 5, 100, checkpoint_at=(2,))
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert [c["n_steps"] for c in manifest["chunks"]] == [3]  # readable before close
    assert len(BeatRecord.open(tmp_path)) == 3
    writer.close()
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert [c["n_steps"] for c in manifest["chunks"]] == [3, 3]
    assert len(BeatRecord.open(tmp_path)) == 6


def test_error_exit_keeps_accepted_steps(tmp_path):
    writer = BeatRecordWriter(tmp_path, chunk_steps=10, static_arrays=static_arrays())
    with pytest.raises(RuntimeError, match="solver"), writer:
        rng = np.random.default_rng(0)
        for step in range(4):
            writer.append(step * 0.001, heart_arrays(step, rng), initial=step == 0)
        raise RuntimeError("solver failed")
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest["status"] == "error-exit"
    assert len(BeatRecord.open(tmp_path)) == 4


def test_resume_appends_and_skips_duplicate_start_state(tmp_path):
    writer, stored = write_steps(tmp_path, 3, 2)
    writer.close()
    rng = np.random.default_rng(9)
    again = BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=static_arrays())
    again.append(0.003, stored[3], initial=True)  # resumed segment re-exports its start state
    for step in (4, 5):
        again.append(step * 0.001, heart_arrays(step, rng))
    again.close()
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    assert manifest["skipped_duplicate_times"] == 1 and manifest["resumed_segments"] == 1
    record = BeatRecord.open(tmp_path)
    np.testing.assert_allclose(record.times, np.arange(6) * 0.001)


def test_orphan_chunk_and_changed_static_are_refused(tmp_path):
    writer, _ = write_steps(tmp_path, 3, 2)
    writer.close()
    (tmp_path / "beat-000099.npz").write_bytes(b"x")
    with pytest.raises(ValueError, match="orphan"):
        BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=static_arrays())
    (tmp_path / "beat-000099.npz").unlink()
    (tmp_path / "beat-static.npz").write_bytes(b"changed")
    with pytest.raises(ValueError, match="static"):
        BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=static_arrays())


def test_nothing_written_without_accepted_step(tmp_path):
    writer = BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=static_arrays())
    writer.checkpoint()
    assert not list(tmp_path.glob("beat-0*.npz"))
    writer.close()


def test_times_must_increase(tmp_path):
    writer = BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=static_arrays())
    rng = np.random.default_rng(0)
    writer.append(0.002, heart_arrays(0, rng))
    with pytest.raises(ValueError, match="increase"):
        writer.append(0.001, heart_arrays(1, rng))
    writer.close()


# ---- shells: the writer marks steps without a shell sample --------------------------


def synthetic_shells(steps=4):
    """Local float32 shell samples, chord anchors, series rows and their definitions."""
    rng = np.random.default_rng(3)
    definitions = {"aortic": definition(1), "mitral": definition(2, vertices=11)}
    series = [
        [step * 0.001, 100.0 + step, 0.0, 200.0 + step, 1e-4 * step, 2e-4, 1.0]
        for step in range(1, steps + 1)
    ]
    local = {
        "aortic": rng.normal(size=(steps, 9, 3)).astype(np.float32) * 0.01,
        "mitral": rng.normal(size=(steps, 11, 3)).astype(np.float32) * 0.01,
    }
    anchors = {"aortic": np.zeros((0, 3)), "mitral": rng.normal(size=(3, 3)) * 0.01}
    return definitions, local, anchors, series


def test_unified_marks_steps_without_shell_sample(tmp_path):
    defs, local, anchors, series = synthetic_shells()
    registrar = ShellRegistrar(defs, anchors, {}, None)
    writer = BeatRecordWriter(
        tmp_path / "u", chunk_steps=4, static_arrays=static_arrays(), registrar=registrar
    )
    rng = np.random.default_rng(0)
    snapshot = {"local": {n: local[n][0] for n in local}, "row": list(series[0])}
    writer.append(0.001, heart_arrays(1, rng), shell=snapshot)
    writer.append(0.002, heart_arrays(2, rng), shell=None)  # shell cadence slower than export
    writer.close()
    record = BeatRecord.open(tmp_path / "u")
    assert record.frame(0).shell_aortic_position_m is not None
    assert record.frame(1).shell_aortic_position_m is None
    assert record.frame(1).shell_mitral_area_m2 is None
    assert record.series("shell_valid").tolist() == [True, False]
    stacked = record.series("shell_aortic_position_m")
    assert np.isnan(stacked[1]).all()


def test_open_rejects_directory_without_record(tmp_path):
    with pytest.raises(FileNotFoundError):
        BeatRecord.open(tmp_path)


def test_simulate_parses_record_options_with_unified_default(monkeypatch):
    from cardioforger import cli

    seen = []
    monkeypatch.setattr(cli, "simulate", lambda args: seen.append(args) or 0)
    base = ["simulate", "--case", "c", "--electrical", "e", "--mapping", "m", "--feedback", "f"]
    base += ["--settings", "s", "--output", "o"]
    cli.main(base)
    cli.main([*base, "--record-chunk-steps", "25"])
    assert seen[0].record_chunk_steps == 100
    assert seen[1].record_chunk_steps == 25
    with pytest.raises(SystemExit):  # the record layout is not selectable
        cli.main([*base, "--record-layout", "unified"])


def test_profile_run_option_reaches_the_simulate_command(tmp_path):
    from cardioforger.core.main_simulation import (
        THIN_IAS_PROFILE,
        plan_main_simulation,
    )

    profile = json.loads(Path(THIN_IAS_PROFILE).read_text())
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile))
    for name in ("electrical-main", "ecg-main"):
        (tmp_path / "data/prepared" / name).mkdir(parents=True)
    (tmp_path / "data/main-prepared.json").write_text(
        json.dumps(
            {
                "schema": 1,
                "status": "complete",
                "model": "thin-ias-v6+conduction-av-v1",
                "anatomy": "thin-ias-v6",
                "electrical": "prepared/electrical-main",
                "ecg": "prepared/ecg-main",
            }
        )
    )
    plan = plan_main_simulation(tmp_path / "data", tmp_path / "out", profile=path)
    command = plan["commands"][-1]["argv"]
    assert "--record-layout" not in command


def test_aortic_wave_arrays_round_trip_and_stay_optional(tmp_path):
    """Per-segment wave history (N pressures, N volumes, N - 1 flows) is stored and read back;
    a record without them opens with None."""
    rng = np.random.default_rng(3)
    writer = BeatRecordWriter(
        tmp_path / "wave",
        chunk_steps=2,
        static_arrays=static_arrays(),
        cadence={"export_every_steps": 1},
    )
    wave = []
    for step in range(5):
        arrays = heart_arrays(step, rng)
        extra = {
            "aortic_wave_pressure_mmhg": rng.random(16),
            "aortic_wave_volume_ml": rng.random(16),
            "aortic_wave_flow_ml_s": rng.random(15),
        }
        writer.append(step * 0.001, {**arrays, **extra}, initial=step == 0)
        wave.append(extra)
    writer.close()
    record = BeatRecord.open(tmp_path / "wave")
    for i in (0, 2, 4):
        frame = record.frame(i)
        for name, value in wave[i].items():
            np.testing.assert_array_equal(getattr(frame, name), value)
    series = np.asarray(record.series("aortic_wave_pressure_mmhg"))
    assert series.shape == (5, 16)
    plain, _ = write_steps(tmp_path / "plain", 3, 2)
    plain.close()
    frame = BeatRecord.open(tmp_path / "plain").frame(1)
    assert frame.aortic_wave_pressure_mmhg is None
