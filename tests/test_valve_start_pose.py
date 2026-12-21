"""Start pose of the tricuspid shell (relaxation at zero pressure) and the first-frame move gate."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.components.ct_mesh import valve_start_pose as vsp
from cardioforger.core.hashing import file_sha256


# ------------------------------------------------------------------------------- the relaxation
class _Orifice:
    def area(self, x):
        return torch.tensor([float(x[0, :, 2].mean()) * 1e-3])


class _Shell:
    dtype = torch.float32

    def forces(self, x, pressure):
        return torch.zeros_like(x) + 1e-6


def _entry(n=6, chords=3):
    fixed = np.array([True, True] + [False] * (n - 2))
    mesh = SimpleNamespace(
        fixed=fixed,
        chords=np.column_stack((np.arange(2, 2 + chords), np.arange(chords))),
        chord_anchors=np.zeros((chords, 3)),
        chord_rest_m=np.full(chords, 0.01),
        vertices=np.zeros((n, 3)),
    )
    x = torch.zeros(1, n, 3)
    x[0, 2:, 2] = 0.02  # chords at twice their rest length
    return {
        "mesh": mesh,
        "shell": _Shell(),
        "orifice": _Orifice(),
        "x": x,
        "v": torch.zeros(1, n, 3),
    }


class _Shells:
    """Shells whose free nodes decay toward a rest pose: each valve its own rate (ms)."""

    device = "cpu"

    def __init__(self, tau_ms, rest_z=0.011, frozen=()):
        self.valves = {"tricuspid": _entry(), "mitral": _entry()}
        self.tau = tau_ms
        self.rest_z = rest_z
        self.frozen = frozen
        self.calls = 0

    def advance(self, load, dt, t):
        self.calls += 1
        for name, entry in self.valves.items():
            if name in self.frozen:  # an oscillation of period 5 steps, 0.1 mm: never at rest, and
                # every pose WINDOW steps back repeats the newest (the excursion catches it)
                entry["x"][0, 2:, 0] = 1e-4 * np.sin(2 * np.pi * self.calls / 5)
                entry["v"][0, 2:, 0] = 2e-3
                continue
            x = entry["x"][0, 2:, 2]
            new = self.rest_z + (x - self.rest_z) * np.exp(-1.0 / self.tau[name])
            entry["v"][0, 2:, 2] = (new - x) / dt
            entry["x"][0, 2:, 2] = new


def test_settle_records_the_pose_at_the_step_each_valve_came_to_rest():
    shells = _Shells({"tricuspid": 30.0, "mitral": 3.0})
    positions, record = vsp.settle(shells, max_s=2.0, log=lambda *_: None)
    tricuspid, mitral = record["valves"]["tricuspid"], record["valves"]["mitral"]
    assert tricuspid["converged"] and mitral["converged"]
    assert mitral["steps"] < tricuspid["steps"] < 2000  # the quicker valve is read earlier
    assert tricuspid["drift_over_last_window_mm"] < vsp.DRIFT_TOL_MM
    assert tricuspid["final_max_speed_m_s"] < 1e-2
    assert tricuspid["move_from_start_mm"]["max"] == pytest.approx(9.0, abs=0.2)
    assert tricuspid["chord_length_over_rest_max"]["start"] == pytest.approx(2.0)
    assert tricuspid["chord_length_over_rest_max"]["relaxed"] == pytest.approx(1.1, abs=0.01)
    assert tricuspid["chords_over_1p2"] == {"start": 3, "relaxed": 0}
    assert tricuspid["orifice_area_mm2"] > 0
    # the mitral pose is the one of its own settling step, not the later steps of the tricuspid
    assert positions["tricuspid"].shape == (6, 3)
    np.testing.assert_allclose(positions["tricuspid"][2:, 2], 0.011, atol=5e-4)
    json.dumps(record)


def test_a_shell_that_does_not_rest_is_a_named_refusal_with_its_record():
    shells = _Shells({"tricuspid": 5.0, "mitral": 3.0}, frozen=("tricuspid",))
    _positions, record = vsp.settle(shells, max_s=0.05, log=lambda *_: None)
    assert (
        not record["valves"]["tricuspid"]["converged"] and record["valves"]["mitral"]["converged"]
    )
    error = vsp.StartPoseError(record)
    assert error.gate == "tricuspid_start_pose" == vsp.GATE
    assert "tricuspid shell did not come to rest" in str(error) and "mitral" not in str(error)
    assert error.numbers["valves"]["tricuspid"]["steps"] == 50


def test_the_mitral_gets_a_start_pose_only_above_the_criterion():
    quiet = {"valves": {"mitral": {"move_from_start_mm": {"max": 0.44}}}}
    moved = {"valves": {"mitral": {"move_from_start_mm": {"max": 3.2}}}}
    assert vsp.decide(quiet) == ["tricuspid"]
    assert vsp.decide(moved) == ["tricuspid", "mitral"]
    assert vsp.APPLY_ABOVE_MM == vsp.FIRST_FRAME_MOVE_LIMIT_MM == 2.0


# --------------------------------------------------------------------------------- the file write
def _ring_directory(tmp_path):
    ring = tmp_path / "valves" / "ring-valves"
    ring.mkdir(parents=True)
    rng = np.random.default_rng(3)
    reference = rng.normal(size=(8, 3)) * 0.01
    fixed = np.array([True, True, False, False, False, False, False, False])
    shas = {}
    for name in ("tricuspid", "mitral", "aortic", "pulmonary"):
        np.savez(
            ring / f"{name}.npz",
            reference_vertices_m=reference,
            fixed_mask=fixed,
            triangles=np.array([[2, 3, 4], [3, 4, 5]]),
        )
        shas[f"{name}.npz"] = file_sha256(ring / f"{name}.npz")
    (ring / "right-valves.json").write_text(json.dumps({"files_sha256": shas, "schema": "x"}))
    return tmp_path / "valves", reference, shas


def test_write_changes_only_the_applied_files_and_keeps_the_supports_exact(tmp_path):
    valves_dir, reference, shas = _ring_directory(tmp_path)
    relaxed = reference + 0.001
    manifest = vsp.write(
        valves_dir, {"tricuspid": relaxed, "mitral": relaxed}, {"valves": {}}, ["tricuspid"]
    )
    ring = valves_dir / "ring-valves"
    # the mitral, aortic and pulmonary files are bit-identical
    for name in ("mitral", "aortic", "pulmonary"):
        assert file_sha256(ring / f"{name}.npz") == shas[f"{name}.npz"]
        assert manifest["files_sha256"][f"{name}.npz"] == shas[f"{name}.npz"]
    assert manifest["files_sha256"]["tricuspid.npz"] == file_sha256(ring / "tricuspid.npz")
    assert manifest["files_sha256"]["tricuspid.npz"] != shas["tricuspid.npz"]
    with np.load(ring / "tricuspid.npz") as saved:
        start = saved["start_vertices_m"]
        np.testing.assert_array_equal(saved["reference_vertices_m"], reference)  # the funnel stays
    np.testing.assert_array_equal(
        start[:2], reference[:2]
    )  # fixed supports exactly as the reference
    np.testing.assert_allclose(start[2:], reference[2:] + 0.001)
    assert manifest["start_pose"]["applied"] == ["tricuspid"]
    assert json.loads((ring / "right-valves.json").read_text()) == manifest


def test_the_written_start_pose_is_what_the_tricuspid_shell_starts_from(tmp_path):
    from cardioforger.components.shell_right_valves import tricuspid_mesh

    valves_dir, reference, _ = _ring_directory(tmp_path)
    vsp.write(valves_dir, {"tricuspid": reference + 0.001}, {"valves": {}}, ["tricuspid"])
    with np.load(valves_dir / "ring-valves" / "tricuspid.npz") as saved:
        arrays = {k: saved[k] for k in saved.files}
    arrays.update(
        chords=np.array([[2, 0]]),
        chord_anchors_m=np.zeros((1, 3)),
        chord_rest_m=np.array([0.01]),
        chord_strut=np.array([False]),
        triangle_leaflet_ids=np.array([0, 0]),
        thickness_scale=np.ones(8),
    )
    mesh = tricuspid_mesh(arrays)
    np.testing.assert_array_equal(mesh.vertices, reference)
    np.testing.assert_array_equal(mesh.start_vertices, arrays["start_vertices_m"])


# ------------------------------------------------------------------- the first-frame move gate
def _first_frame(tricuspid_max, mitral_max=0.4, with_start=True):
    row = lambda mx: {"free_vertices": 100, "mean_mm": mx / 4, "max_mm": mx, "vertices_over_1mm": 5}  # noqa: E731
    record = {
        "time_s": 0.004,
        "reference_pose_to_first_recorded_frame": {
            "tricuspid": row(13.8),
            "mitral": row(mitral_max),
        },
    }
    if with_start:
        record["start_pose_to_first_recorded_frame"] = {
            "tricuspid": row(tricuspid_max),
            "mitral": row(mitral_max),
        }
    return record


def test_the_first_frame_move_is_judged_from_the_start_pose_against_two_millimetres():
    assert vsp.FIRST_FRAME_MOVE_LIMIT_MM == 2.0
    ok = vsp.judge_first_frame(_first_frame(0.7))
    assert ok["status"] == "pass" and ok["measured_from"] == "start pose"
    assert ok["valves"]["tricuspid"]["max_mm"] == 0.7
    bad = vsp.judge_first_frame(_first_frame(2.6))
    assert bad["status"] == "refused" and bad["valves"]["tricuspid"]["status"] == "refused"
    assert bad["valves"]["mitral"]["status"] == "pass"
    # an older record: judged from the reference pose (the 13.8 mm of the funnel snap)
    old = vsp.judge_first_frame(_first_frame(0.0, with_start=False))
    assert old["measured_from"] == "reference pose" and old["status"] == "refused"
    assert vsp.judge_first_frame(None) is None


def _runs(tmp_path, record, applied):
    run = tmp_path / "full-beat"
    (run / "shell-valves").mkdir(parents=True)
    (run / "shell-valves" / "shell-valves.json").write_text(
        json.dumps({"first_frame_displacement": record})
    )
    valves = tmp_path / "valves"
    valves.mkdir()
    records = {"start_pose": {"status": "applied", "applied": ["tricuspid"]}} if applied else {}
    (valves / "ct-valves.json").write_text(json.dumps({"right_valve_records": records}))
    return run, valves


def test_the_beats_check_refuses_only_a_valves_stage_that_carries_a_start_pose(tmp_path):
    run, valves = _runs(tmp_path / "new", _first_frame(5.0), applied=True)
    judgement, refuse = vsp.check_first_frame_move(run, valves)
    assert refuse and judgement["enforced"] and judgement["status"] == "refused"
    run, valves = _runs(tmp_path / "ok", _first_frame(0.8), applied=True)
    assert vsp.check_first_frame_move(run, valves)[1] is False
    # hearts built before the start pose: reported, never refused
    run, valves = _runs(tmp_path / "old", _first_frame(0.0, with_start=False), applied=False)
    judgement, refuse = vsp.check_first_frame_move(run, valves)
    assert judgement["status"] == "refused" and judgement["enforced"] is False and not refuse
    assert vsp.check_first_frame_move(tmp_path / "none", tmp_path) == (None, False)


def test_the_launch_record_reports_the_move_from_the_start_pose():
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    reference = np.zeros((4, 3))
    start = reference.copy()
    start[2:, 2] = 0.010  # the relaxed pose, 10 mm from the reference
    frame = start.copy()
    frame[2:, 2] += 0.0005  # the first frame moves 0.5 mm from where the shell started
    mesh = SimpleNamespace(
        fixed=np.array([True, True, False, False]), vertices=reference, start_vertices=start
    )
    plain = SimpleNamespace(fixed=mesh.fixed, vertices=reference, start_vertices=None)
    owner = SimpleNamespace(
        valves={
            "tricuspid": {"mesh": mesh, "frames": [frame]},
            "pulmonary": {"mesh": plain, "frames": [reference + 0.0003]},
        },
        _wall_certificate=lambda entry: {},
    )
    rows = np.array([[0.004, 0, 0, 0, 0, 0, 1.0]])
    record = ShellHeartValves._launch_record(owner, rows)["first_frame_displacement"]
    assert record["reference_pose_to_first_recorded_frame"]["tricuspid"]["max_mm"] == pytest.approx(
        10.5
    )
    from_start = record["start_pose_to_first_recorded_frame"]
    assert (
        from_start["tricuspid"]["max_mm"] == pytest.approx(0.5)
        and from_start["tricuspid"]["start_pose"]
    )
    # a shell without a start pose starts at the reference: the two measures agree
    assert from_start["pulmonary"]["max_mm"] == pytest.approx(
        record["reference_pose_to_first_recorded_frame"]["pulmonary"]["max_mm"]
    )
    assert from_start["pulmonary"]["start_pose"] is False
