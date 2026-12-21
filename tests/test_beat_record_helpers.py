"""Helpers that diagnostics share instead of re-creating readers (core/beat_record.py)."""

import hashlib
import json

import numpy as np
import pytest
from beat_record_support import write_run

from cardioforger.core.beat_record import (
    BeatRecord,
    display_arrays,
    frame_digest,
    frame_key,
    read_ecg_store,
    rigid_basis,
    run_ecg,
)
from cardioforger.diagnostics import mesh_quality as mq


def steps(count=3, **extra):
    return [
        {"time_s": 1.0 + 0.001 * i, "position": np.full((4, 3), float(i)), **extra}
        for i in range(count)
    ]


def test_frame_digest_and_key_identify_a_step_not_a_file(tmp_path):
    write_run(tmp_path / "a", steps())
    write_run(tmp_path / "b", steps(), chunk_steps=2)  # same steps, other chunking
    a, b = BeatRecord.open(tmp_path / "a"), BeatRecord.open(tmp_path / "b")
    assert frame_digest(a.frame(1)) == frame_digest(b.frame(1))
    assert frame_digest(a.frame(1)) != frame_digest(a.frame(2))
    assert frame_key(1.001) == "beat-us-001001000"


def test_display_arrays_expose_shells_with_anchors_and_reduced_valves(tmp_path):
    static = {
        "shell_mitral_triangles": np.array([[0, 1, 2]]),
        "shell_mitral_leaflet": np.array([0]),
        "shell_mitral_fixed": np.array([True, False, False]),
        "shell_mitral_chords": np.array([[0, 0], [1, 0]]),
        "shell_mitral_chord_anchors_m": np.zeros((2, 3)),
        "shell_mitral_reference_vertices_m": np.zeros((3, 3)),
        "shell_mitral_triangle_thickness_m": np.array([1e-3]),
        "reduced_valve_tricuspid_triangles": np.array([[0, 1, 2]]),
    }
    step = {
        "shell_valid": np.bool_(True),
        "shell_mitral_position_m": np.ones((3, 3)),
        "shell_mitral_chord_anchor_m": np.full((2, 3), 2.0),
        "valve_tricuspid_position_m": np.zeros((3, 3)),
    }
    write_run(tmp_path, steps(1, **step), static=static)
    record = BeatRecord.open(tmp_path)
    shown = display_arrays(record.frame(0), record.static)
    assert shown["valve_mitral_position_m"].shape == (5, 3)
    assert shown["valve_mitral_chord_edges"].tolist() == [[0, 3], [1, 4]]
    assert shown["valve_tricuspid_triangles"].shape == (1, 3)
    assert "valve_tricuspid_position_m" in shown
    assert "pressure_mmhg_lv_ra_rv_la" not in shown  # absent stays absent, never filled


def test_ecg_store_is_verified_and_windowed(tmp_path):
    write_run(tmp_path, steps(), ecg_identity={"run_id": "r", "configuration": {}})
    chunk = tmp_path / "ecg/chunk.npz"
    leads = np.zeros((3, 12))
    np.savez(chunk, time_s=[1.0, 1.001, 1.002], leads_v=leads)
    sha = hashlib.sha256(chunk.read_bytes()).hexdigest()
    (tmp_path / "ecg/manifest.json").write_text(
        json.dumps(
            {
                "source_identity": {"run_id": "r"},
                "chunks": [
                    {
                        "path": "chunk.npz",
                        "sha256": sha,
                        "first_tick": round(1.0 * 1e10),
                        "last_tick": round(1.002 * 1e10),
                    }
                ],
            }
        )
    )
    store = BeatRecord.open(tmp_path).ecg(1.0005, 1.002)
    assert store["time_s"].tolist() == [1.001, 1.002]
    assert run_ecg(tmp_path)["manifest_sha256"] == store["manifest_sha256"]
    assert BeatRecord.open(tmp_path).files()["ecg"][1].name == "chunk.npz"
    chunk.write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        read_ecg_store(tmp_path / "ecg")
    assert run_ecg(tmp_path / "missing") is None


def test_folded_voltage_describes_its_own_sampling(tmp_path):
    write_run(
        tmp_path,
        steps(2),
        voltage=[np.zeros(3), np.ones(3)],
        voltage_meta={"every_ms": 1.0},
        provenance={"run_id": "abc"},
    )
    index = BeatRecord.open(tmp_path).voltage_index
    assert index["every_ms"] == 1.0 and index["units"] == "millivolt, float16"
    assert index["coupled_sampling"]["run_id"] == "abc" and index["start_time_s"] == 1.0
    write_run(tmp_path / "none", steps(2))
    assert BeatRecord.open(tmp_path / "none").voltage_index is None


def test_rigid_basis_rejects_nothing_and_recovers_a_rotation():
    rng = np.random.default_rng(0)
    local = rng.normal(size=(5, 3))
    rotation = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    basis, offset = rigid_basis(local, local @ rotation + 3.0)
    np.testing.assert_allclose(local @ basis + offset, local @ rotation + 3.0, atol=1e-12)


def test_mesh_quality_audits_reduced_valves_and_shells_of_a_record(tmp_path):
    tri = np.array([[0, 1, 2]])
    static = {
        "shell_aortic_triangles": tri,
        "shell_aortic_leaflet": np.array([0]),
        "shell_aortic_fixed": np.zeros(3, bool),
        "shell_aortic_chords": np.zeros((0, 2), int),
        "shell_aortic_chord_anchors_m": np.zeros((0, 3)),
        "shell_aortic_reference_vertices_m": np.zeros((3, 3)),
        "shell_aortic_triangle_thickness_m": np.array([1e-3]),
    }
    corners = np.array([[0.0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]])
    step = {"shell_valid": np.bool_(True), "shell_aortic_position_m": corners}
    write_run(tmp_path, steps(2, **step), static=static)
    record = BeatRecord.open(tmp_path)
    report = mq.audit_shell_frames(record)["aortic"]
    assert report["frames"] == 2 and report["frames_with_reversed_triangles"] == 0
    assert report["min_angle_deg_over_run"] == pytest.approx(45.0)
