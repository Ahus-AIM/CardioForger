"""The beat-frame screen of coronary trees: arguments of the 879 route, verdict, refusals."""

import json

import pytest

from cardioforger.components.ct_mesh import beat_screen as screen
from cardioforger.core.hashing import file_sha256


def _verdict(minima, **extra):
    base = {
        "status": "rejected",
        "inside_native_myocardium_samples": 0,
        "wall_clearance_minima": {
            k: {"clearance_m": v, "point_m": [0, 0, 0]} for k, v in minima.items()
        },
        "samples_more_than_0_2mm_inside_epicardium": 0,
        "nonjunction_near_centreline_crossings": [],
        "junction_max_gap_m": 0.0,
    }
    return {**base, **extra}


def _line(kind, verdict):
    return f"ValueError: {kind} coronary geometry screen failed: " + json.dumps(verdict)


def test_a_screen_without_a_named_chest_is_refused():
    from cardioforger.anatomy.chest_registry import ChestNotNamed

    with pytest.raises(ChestNotNamed):
        screen.fit_arguments("823", "/b/run", "/o", "/o/t/vascular.json", "n", chest=None)


def test_a_screen_failure_names_the_worst_segment_and_the_failing_ones():
    verdict = _verdict({"rca.1": 0.0003, "left_main": -5.27e-5, "left_branch_2.1": 0.0002})
    (found,) = screen.parse_refusal(_line("Cleared", verdict))
    assert found["worst_segment"] == "left_main"
    assert found["worst_clearance_mm"] == pytest.approx(-0.0527)
    assert found["failing_segments"] == ["left_main"]
    assert found["message"].endswith("Cleared coronary geometry screen failed")


def test_a_crossing_without_a_clearance_deficit_is_reported_as_such():
    crossing = [{"segments": ["a", "b"], "min_centreline_distance_m": 0.00028, "near_samples": 1}]
    verdict = _verdict({"rca.2": 9.2e-5}, nonjunction_near_centreline_crossings=crossing)
    (found,) = screen.parse_refusal(_line("Cleared", verdict))
    assert found["failing_segments"] == [] and found["centreline_crossings"] == crossing


def test_another_error_is_kept_by_its_message():
    (found,) = screen.parse_refusal("Traceback...\nValueError: No exposed root-wall face\n")
    assert found == {"message": "ValueError: No exposed root-wall face"}


def _model(tmp_path, left, right, deficits=(0.5, 0.02)):
    def row(n, clearance):
        return {
            "connected_components": 1,
            "samples_inside_native_beyond_ostium": n,
            "length_inside_native_beyond_ostium_mm": 0.5 * n,
            "min_clearance_beyond_ostium_mm": clearance,
            "ostium_opening_length_mm": 3.0,
            "segments": ["s"],
        }

    summary = {
        "coronary_tree_checks": {
            "rca.1": row(right, 0.3),
            "left_main": row(left, -1.4 if left else 0.3),
        },
        "coronary_clearing": {"worst_deficit_mm_by_iteration": list(deficits)},
    }
    path = tmp_path / "model.json"
    path.write_text(json.dumps({"pericardium": {"composition_summary": summary}}))
    return path


def test_the_screen_passes_only_with_no_sample_inside_beyond_either_ostium(tmp_path):
    clean = screen.screen_record(0, "", _model(tmp_path, 0, 0))
    assert clean["pass"] is True and clean["clearing_iterations"] == 2
    assert clean["clearing_final_worst_deficit_mm"] == 0.02
    dirty = screen.screen_record(0, "", _model(tmp_path, 18, 0))
    assert dirty["pass"] is False
    assert dirty["tree_checks"]["left_main"]["samples_inside_native_beyond_ostium"] == 18
    assert "segments" not in dirty["tree_checks"]["left_main"]


def test_a_model_with_no_tree_checked_does_not_pass(tmp_path):
    """``all`` of an empty mapping is true: a model that lists no tree must not pass the screen."""
    summary = {
        "coronary_tree_checks": {},
        "coronary_clearing": {"worst_deficit_mm_by_iteration": []},
    }
    path = tmp_path / "empty.json"
    path.write_text(json.dumps({"pericardium": {"composition_summary": summary}}))
    assert screen.screen_record(0, "", path)["pass"] is False


def test_a_fit_that_did_not_run_is_a_failed_screen_with_its_refusal(tmp_path):
    log = _line("Lifted", _verdict({"rca.1": -0.0013}))
    record = screen.screen_record(1, log, tmp_path / "missing.json")
    assert record["pass"] is False and record["fit_refusal"][0]["worst_segment"] == "rca.1"


def test_the_run_folder_gives_the_beat_the_heart_and_the_replay(monkeypatch, tmp_path):
    seen = {}

    def run(case, beat_run, replay, heart, trees, output, **keywords):
        seen.update(case=case, beat_run=beat_run, replay=replay, heart=heart)
        return {"pass": True, "screen": {}}

    monkeypatch.setattr(screen, "run", run)
    screen.main(
        [
            "--case",
            "823",
            "--run-folder",
            str(tmp_path),
            "--trees",
            "t",
            "--output",
            str(tmp_path / "o"),
            "--chest",
            "s0011",
        ]
    )
    assert seen["beat_run"] == tmp_path / "beat" / "run"
    assert seen["heart"] == tmp_path / "beat" / "inputs" / "heart.npz"
    assert seen["replay"] == tmp_path / "replay-run" / "replay"
    with pytest.raises(SystemExit):
        screen.main(["--case", "823", "--trees", "t", "--output", "o"])


# ----------------------------------------------------------------------------- conversion reuse
def _conversion(folder, key="K", registry="/old/registry/vessel-registry.json", case="/old/case"):
    """A finished ``bind_and_convert`` output with its record (no heavy conversion)."""

    template = folder / "arterial-template"
    template.mkdir(parents=True)
    (folder / "registry").mkdir()
    for name, text in (
        ("conversion.json", "{}"),
        ("geometry-audit.json", "{}"),
        ("geometry.npz", "arrays"),
    ):
        (template / name).write_text(text)
    document = {"metadata": {"input": {"case_directory": case, "registry": registry}}, "x": 1}
    (template / "vascular.json").write_text(json.dumps(document, indent=2) + "\n")
    (folder / screen.CONVERSION_RECORD).write_text(
        json.dumps(
            {
                "key": {"key": key},
                "files": {name: file_sha256(template / name) for name in screen.CONVERSION_FILES},
                "static_conversion_status": "rejected",
            }
        )
    )


def test_a_conversion_with_the_same_key_is_copied_and_pointed_at_this_runs_paths(tmp_path):
    _conversion(tmp_path / "earlier")
    (tmp_path / "now/registry").mkdir(parents=True)
    taken = screen._taken_conversion(
        [tmp_path / "nowhere", tmp_path / "earlier"],
        {"key": "K"},
        tmp_path / "now",
        tmp_path / "case",
    )
    record, folder = taken
    assert folder == tmp_path / "earlier" and record["static_conversion_status"] == "rejected"
    document = json.loads((tmp_path / "now/arterial-template/vascular.json").read_text())
    assert document["metadata"]["input"] == {
        "case_directory": str((tmp_path / "case").resolve()),
        "registry": str((tmp_path / "now/registry/vessel-registry.json").resolve()),
    }
    assert document["x"] == 1 and (tmp_path / "now/arterial-template/geometry.npz").is_file()


def test_a_conversion_of_another_key_or_with_changed_files_is_computed(tmp_path):
    _conversion(tmp_path / "earlier")
    for output, key in (("a", "other"), ("b", "K")):
        if output == "b":  # a file that is not the recorded one
            (tmp_path / "earlier/arterial-template/geometry.npz").write_text("changed")
        (tmp_path / output / "registry").mkdir(parents=True)
        assert (
            screen._taken_conversion(
                [tmp_path / "earlier"], {"key": key}, tmp_path / output, tmp_path
            )
            is None
        )
        assert not (tmp_path / output / "arterial-template").exists()
