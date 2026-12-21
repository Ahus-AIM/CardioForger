"""Whole-model chain: config and sha checks, stage reuse, exit checks, dry run (no GPU)."""

import hashlib
import json

import pytest

from cardioforger.components.ct_mesh import whole_model as W


def _config(tmp_path):
    root = tmp_path / "artifacts"
    (root / "cardiac").mkdir(parents=True)
    for name, data in (("heart.npz", b"heart"), ("fat.npz", b"fat")):
        (root / "cardiac" / name).write_bytes(data)
    config = json.loads(W.CONFIG.read_text())
    config["heart"] = {"path": "cardiac/heart.npz", "sha256": hashlib.sha256(b"heart").hexdigest()}
    config["fat"] = {"path": "cardiac/fat.npz", "sha256": hashlib.sha256(b"fat").hexdigest()}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    return path, root


def test_the_default_config_names_case_250_inputs_and_the_study_assumptions():
    config = json.loads(W.CONFIG.read_text())
    assert config["case"] == "250" and config["settings"] is None
    assert config["heart"]["sha256"].startswith("1fee704b")
    assert config["fat"]["sha256"].startswith("3443bea9")
    assert config["aortic_wall"]["target_wall_compliance_ml_per_mmhg"] == 0.8
    assert config["beats"]["steps"] == 2400 and config["replay"]["beat"] == "last"


def test_inputs_are_resolved_and_a_sha_mismatch_or_a_missing_file_is_a_named_error(tmp_path):
    path, root = _config(tmp_path)
    config = W.load_config(path, artifact_root=root)
    assert config["heart"]["resolved"] == str(root / "cardiac/heart.npz")
    (root / "cardiac/fat.npz").write_bytes(b"other")
    with pytest.raises(W.WholeModelError, match="InputShaMismatch: fat"):
        W.load_config(path, artifact_root=root)
    (root / "cardiac/fat.npz").unlink()
    with pytest.raises(W.WholeModelError, match="InputMissing: fat"):
        W.load_config(path, artifact_root=root)


def _identity(**changes):
    return {"options": {"a": 1}, "source_tree_sha256": "s", **changes}


def _write_stage(tmp_path, index, identity, exit_code=0):
    path = W.stage_path(tmp_path, index)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"identity": identity, "exit_code": exit_code}))


def test_a_stage_is_reused_only_with_exit_zero_and_an_unchanged_identity(tmp_path):
    _write_stage(tmp_path, 1, _identity())
    assert W.reusable(tmp_path, 1, _identity())
    assert not W.reusable(tmp_path, 1, _identity(source_tree_sha256="t"))
    assert not W.reusable(tmp_path, 1, _identity(options={"a": 2}))
    assert not W.reusable(tmp_path, 2, _identity())  # no stage json
    _write_stage(tmp_path, 1, _identity(), exit_code=1)
    assert not W.reusable(tmp_path, 1, _identity())


def test_beats_and_replay_are_never_reused(tmp_path):
    for index in (5, 6):
        _write_stage(tmp_path, index, _identity())
        assert not W.reusable(tmp_path, index, _identity())


def test_a_stage_that_runs_again_moves_its_output_aside(tmp_path):
    (tmp_path / "preparation").mkdir()
    (tmp_path / "preparation" / "x").write_text("old")
    W.retire(tmp_path, ("preparation", "absent"))
    assert not (tmp_path / "preparation").exists()
    assert [p.read_text() for p in (tmp_path / "stale").rglob("x")] == ["old"]


def _pipeline(tmp_path, counts, gate):
    (tmp_path / "pipeline.json").write_text(
        json.dumps({"contract": {"counts": counts}, "launch_gate": gate})
    )
    return tmp_path


def test_the_preparation_check_needs_a_clean_contract_and_an_unoverridden_gate(tmp_path):
    clean = {"pass": 42, "fail": 0, "unknown": 0, "info": 5}
    allowed = {"allowed": True, "reasons": [], "overrides": []}
    assert W.check_preparation(_pipeline(tmp_path, clean, allowed))["contract"] == clean
    with pytest.raises(W.WholeModelError, match="ContractNotClean"):
        W.check_preparation(_pipeline(tmp_path, {**clean, "unknown": 1}, allowed))
    with pytest.raises(W.WholeModelError, match="ContractNotClean"):
        W.check_preparation(_pipeline(tmp_path, {**clean, "fail": 1}, allowed))
    with pytest.raises(W.WholeModelError, match="LaunchGateBlocked"):
        W.check_preparation(_pipeline(tmp_path, clean, {**allowed, "overrides": [{"x": 1}]}))
    with pytest.raises(W.WholeModelError, match="LaunchGateBlocked"):
        W.check_preparation(_pipeline(tmp_path, clean, {**allowed, "allowed": False}))


def test_the_aortic_wall_check_needs_every_calibration_row_measured(tmp_path):
    record = {
        "calibration": [{"factor": 1.0, "measured": True}, {"factor": 8.0, "measured": True}],
        "selected_cells": 5,
        "target_wall_compliance_ml_per_mmhg": 0.631,
        "factor": 8.42,
        "measured_wall_compliance_ml_per_mmhg": 0.6308,
    }
    (tmp_path / "aortic-wall.json").write_text(json.dumps(record))
    with pytest.raises(W.WholeModelError, match="AorticWaveMissing"):
        W.check_aortic_wall(tmp_path, 0.631)
    (tmp_path / "aortic-wave.npz").write_bytes(b"x")
    (tmp_path / "aortic-wave.json").write_text(
        json.dumps(
            {
                "segments": 16,
                "centreline_length_mm": 323.0,
                "characteristic_impedance_mmhg_s_ml": 0.183,
                "predicted_transit_time_ms": 61.9,
                "total_compliance_ml_per_mmhg": 0.7995,
                "closure_difference_ml": 1e-13,
                "sha256": "abc",
            }
        )
    )
    assert W.check_aortic_wall(tmp_path, 0.631)["factor"] == 8.42
    record["calibration"][1]["measured"] = False
    (tmp_path / "aortic-wall.json").write_text(json.dumps(record))
    with pytest.raises(W.WholeModelError, match="CalibrationNotConverged"):
        W.check_aortic_wall(tmp_path, 0.631)

    def refused(*failed):
        record["calibration"] = [
            {"factor": f, "measured": f not in failed} for f in (4.0, 8.0, 12.0, 16.0, 8.42)
        ]
        (tmp_path / "aortic-wall.json").write_text(json.dumps(record))
        try:
            return W.check_aortic_wall(tmp_path, 0.631)["not_converged_factors"]
        except W.WholeModelError as error:
            return str(error).split(":")[0]

    # the points next to the written factor and the factor itself are needed, the others reported
    assert refused() == []
    assert refused(16.0) == [16.0] and refused(4.0) == [4.0]
    for needed in (8.0, 12.0, 8.42):
        assert refused(needed) == "CalibrationNotConverged"


def test_the_valves_must_be_those_of_the_case_they_run_on(tmp_path):
    (tmp_path / "stiff/case").mkdir(parents=True)
    (tmp_path / "stiff/case/case.npz").write_bytes(b"stiffened")
    valves = tmp_path / "valves"
    valves.mkdir()
    sha = hashlib.sha256(b"stiffened").hexdigest()
    (valves / "ct-valves.json").write_text(json.dumps({"case_npz_sha256": sha}))
    assert W.check_valves_on_stiffened(valves, tmp_path / "stiff")["case_npz_sha256"] == sha
    (valves / "ct-valves.json").write_text(json.dumps({"case_npz_sha256": "other"}))
    with pytest.raises(W.WholeModelError, match="ValvesNotOnSacCase"):
        W.check_valves_on_stiffened(valves, tmp_path / "stiff")


def test_beat_health_reads_the_per_beat_numbers_of_the_step_record(tmp_path):
    rows = [
        {
            "time_s": 0.001 * (i + 1),
            "solver_retry_count": 0,
            "invalid_deformation_cells": 0,
            "mechanical_relative_residual": 1e-9,
            "minimum_jacobian": 0.5,
            "wall_seconds": 0.25,
            "coarse_flow": {
                "aortic_lumen": {
                    "pressure_mmhg": 70 + i % 5,
                    "volume_ml": 180 + i % 3,
                    "mass_residual_ml": 1e-9,
                }
            },
        }
        for i in range(1600)
    ]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"steps": rows}))
    health = W.beat_health(path, 1600)
    assert sorted(health) == ["beat1", "beat2"] and health["beat1"]["steps"] == 800
    assert health["beat2"]["lumen_pressure_mmhg"] == [70, 74]
    with pytest.raises(W.WholeModelError, match="BeatSteps"):
        W.beat_health(path, 2400)


def test_the_replay_window_is_the_last_beat_unless_a_beat_is_named():
    assert W.replay_window(3) == (1600, 798)
    assert W.replay_window(2) == (800, 798)
    assert W.replay_window(3, beat=1) == (0, 798)
    assert W.replay_window(2, 0.6) == (600, 598)  # the beat less its first 2 ms
    with pytest.raises(ValueError, match="BeatNumber"):
        W.replay_window(2, beat=3)


def test_the_plan_builds_valves_and_beats_on_the_sac_case_and_a_dry_run_touches_nothing(
    tmp_path,
):
    path, root = _config(tmp_path)
    config = W.load_config(path, artifact_root=root)
    out = tmp_path / "run"
    lines = []
    plan = W.run(config, out, dry_run=True, log=lines.append)
    assert not out.exists() and len(lines) == 8 and len(plan) == 7
    assert lines[0].startswith("heart: CT case 250")  # the first line names the heart
    by_name = {stage["name"]: stage for stage in plan}
    sac_case = str(out / "sac" / "250")
    assert all(sac_case in command for command in by_name["valves"]["command"])
    beats = by_name["beats"]["command"]
    assert sac_case in beats and "--aortic-lumen" in beats and "--valves" in beats
    assert beats[beats.index("--steps") + 1] == "2400"
    assert "--settings" not in by_name["preparation"]["command"]
    assert str(out / "preparation") in by_name["preparation"]["command"]
    only = []
    W.run(config, out, to="valves", dry_run=True, log=only.append)
    assert len(only) == 6
    replay = by_name["replay"]["command"]
    assert replay[replay.index("--start-offset-ms") + 1] == "1600"
    assert replay[replay.index("--duration-ms") + 1] == "798"
    assert replay[replay.index("--device") + 1] == "cuda:0" and replay[3] == str(out / "full-beat")
    assert replay[replay.index("--output") + 1] == str(out / "replay")


def _replay_dir(tmp_path, *, complete=True, nonconverged=0, mismatch=0.0019, domain="withheld"):
    frame = {
        "time_s": 1.604,
        "substeps": 20,
        "max_speed_m_s": 2.0,
        "phase_wall_seconds": {"advance": 0.7},
        "dense_surface": {
            "wall_normal_rms_m_s": 0.004,
            "wall_absolute_leak_ml_s": 60.0,
            "target_global_compatibility_residual_ml_s": -5e-14,
        },
        "substep_boundary_summary": {
            "true_regularized_nonconverged_substeps": nonconverged,
            "regularized_nonconverged_substeps": 0,
            "breakdown_substeps": 0,
            "cfl_rejected_substeps": 0,
            "iterations_total": 2000,
            "iterations_max": 300,
        },
    }
    metrics = {
        "complete": complete,
        "setup_wall_seconds": 140.0,
        "wall_seconds": 420.0,
        "grid": {"shape": [96, 98, 210]},
        "steps": [{"time_s": 1.602}, frame, {**frame, "time_s": 2.4}],
        "source_provenance": {
            "aortic_root": {
                "lumen_volume_mismatch_max_ml": mismatch,
                "lumen_volume_tolerance_ml": 0.01,
                "outlet_flux_rule": "valve flow minus storage",
                "lumen_storage_rate_range_ml_s": [-90.0, 210.0],
            }
        },
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics))
    (tmp_path / "leaflet-clock-preflight.json").write_text(
        json.dumps({"status": "matched-native-clocks"})
    )
    if domain:
        (tmp_path / "leaflet-domain-preflight.json").write_text(json.dumps({"status": domain}))
    return tmp_path


def test_the_replay_check_reports_numbers_and_writes_withheld_as_withheld(tmp_path):
    checks = W.check_replay(_replay_dir(tmp_path), lumen_coupled=True)
    assert checks["complete"] and checks["nonconverged_substeps"] == 0 and checks["frames"] == 2
    assert checks["boundary_iterations_per_substep"] == 100.0
    assert checks["leaflet_domain_preflight"] == "withheld"
    assert checks["leaflet_clock_preflight"] == "matched-native-clocks"
    assert checks["lumen"]["passed"] and checks["lumen"]["mismatch_max_ml"] == 0.0019
    assert checks["setup_wall_seconds"] == 140.0 and checks["advance_wall_seconds"] == 1.4


def test_a_missing_preflight_file_is_unknown_not_a_pass(tmp_path):
    checks = W.check_replay(_replay_dir(tmp_path, domain=None), lumen_coupled=False)
    assert checks["leaflet_domain_preflight"] == "unknown" and checks["lumen"] == {"coupled": False}


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"complete": False}, "ReplayNotComplete"),
        ({"nonconverged": 1}, "ReplayNonConvergedSubsteps"),
        ({"mismatch": 0.02}, "LumenVolumeAgreement"),
    ],
)
def test_the_replay_check_refuses_an_incomplete_nonconverged_or_disagreeing_replay(
    tmp_path, changes, message
):
    with pytest.raises(W.WholeModelError, match=message):
        W.check_replay(_replay_dir(tmp_path, **changes), lumen_coupled=True)


def test_a_lumen_coupled_record_without_the_agreement_numbers_is_refused(tmp_path):
    directory = _replay_dir(tmp_path)
    metrics = json.loads((directory / "metrics.json").read_text())
    del metrics["source_provenance"]["aortic_root"]["lumen_volume_mismatch_max_ml"]
    (directory / "metrics.json").write_text(json.dumps(metrics))
    with pytest.raises(W.WholeModelError, match="LumenVolumeAgreement"):
        W.check_replay(directory, lumen_coupled=True)


def _captured(left=1.0, right=1.0):
    """The rows of ``ventricular_capture.measure`` of one beat."""
    return [
        {
            "beat": 1,
            "LV": {"cells": 100, "activated": round(100 * left), "fraction": left},
            "RV": {"cells": 90, "activated": round(90 * right), "fraction": right},
        }
    ]


def _fake_chain(monkeypatch, tmp_path, *, replay_kwargs=None, capture=None):
    """Run the whole chain with every heavy step replaced by files of the right shape."""
    monkeypatch.setattr(
        W.ventricular_capture, "measure", lambda *a: _captured() if capture is None else capture
    )
    pin = tmp_path / "pin"
    (pin / "src").mkdir(parents=True)
    (pin / "pinned-source.json").write_text(json.dumps({"source_tree_sha256": "s"}))
    monkeypatch.setattr(W, "pin_source", lambda output: pin)
    monkeypatch.setattr(W, "assert_import_path", lambda *a: "")
    monkeypatch.setattr(W, "concurrent_load", lambda device: {"gpu": {}, "compute_processes": []})
    monkeypatch.setattr(
        "cardioforger.components.ct_mesh.fat_assembly.assemble",
        lambda heart, fat, target: (target.write_bytes(b"mesh"), {"cells": 1})[1],
        raising=False,
    )
    monkeypatch.setattr(W, "check_preparation", lambda case: {"contract": {"fail": 0}})
    monkeypatch.setattr(W, "check_aortic_wall", lambda *a: {"factor": 8.42, "wave": WAVE_PREPARED})
    monkeypatch.setattr(W, "check_sac", lambda *a: {"triangles": 1})
    monkeypatch.setattr(W, "check_valves_on_stiffened", lambda *a: {"case_npz_sha256": "x"})
    monkeypatch.setattr(
        W, "check_beats", lambda *a: {"beat3": {"retries": 0, "wave": {"foot_10_percent_ms": 46.2}}}
    )
    commands = []

    def fake_run(command, environment, log, cwd):
        commands.append(command)
        out = tmp_path / "run"
        if "whole_model_replay" in " ".join(command):
            _replay_dir(_mk(out / "replay"), **(replay_kwargs or {}))
        if "first_beat" in " ".join(command):
            (out / "full-beat").mkdir(parents=True)
            identity = {
                "characteristic_impedance_mmhg_s_ml": 0.2,
                "peripheral_resistance_mmhg_s_ml": 0.8,
            }
            (out / "full-beat" / "metrics.json").write_text(
                json.dumps({"configuration": {"coarse_flow": {"aortic_lumen": identity}}})
            )
            (out / "full-beat.main-run.json").write_text(
                json.dumps({"commands": [{"stage": "coupled", "argv": ["--aortic-lumen"]}]})
            )
        return 0

    monkeypatch.setattr(W, "_run", fake_run)
    return commands


WAVE_PREPARED = {"segments": 16, "characteristic_impedance_mmhg_s_ml": 0.2}


def _mk(path):
    path.mkdir(parents=True)
    return path


def test_the_chain_ends_in_a_receipt_with_the_replay_block_and_the_total(monkeypatch, tmp_path):
    path, root = _config(tmp_path)
    config = W.load_config(path, artifact_root=root)
    _fake_chain(monkeypatch, tmp_path)
    out = tmp_path / "run"
    W.run(config, out, log=lambda line: None)
    receipt = json.loads((out / "whole-model.json").read_text())
    assert receipt["replay"]["lumen"]["passed"] and receipt["replay"]["nonconverged_substeps"] == 0
    assert receipt["replay"]["leaflet_domain_preflight"] == "withheld"
    assert receipt["wave"]["preparation"] == WAVE_PREPARED
    assert receipt["wave"]["last_beat"] == {"foot_10_percent_ms": 46.2}
    assert receipt["wave"]["impedance_share_of_total_resistance"] == pytest.approx(0.2)
    assert set(receipt["wall_seconds"]) == set(W.STAGES[:7])
    assert receipt["total_wall_seconds"] >= receipt["heart_stage_wall_seconds"]
    stage = json.loads(W.stage_path(out, 6).read_text())
    assert stage["exit_code"] == 0 and stage["checks"]["complete"] and stage["wall_seconds"] >= 0
    # the run viewer finds the coronary trees of the input mesh through input/SHA256SUMS
    assert (
        out / "input/SHA256SUMS"
    ).read_text() == f"{hashlib.sha256(b'mesh').hexdigest()}  250/mesh.npz\n"


def test_a_failed_replay_check_stops_the_chain_with_the_failure_in_the_stage_record(
    monkeypatch, tmp_path
):
    path, root = _config(tmp_path)
    config = W.load_config(path, artifact_root=root)
    _fake_chain(monkeypatch, tmp_path, replay_kwargs={"nonconverged": 3})
    out = tmp_path / "run"
    with pytest.raises(W.WholeModelError, match="StageFailed: replay: ReplayNonConvergedSubsteps"):
        W.run(config, out, log=lambda line: None)
    stage = json.loads(W.stage_path(out, 6).read_text())
    assert stage["exit_code"] == 1 and "ReplayNonConvergedSubsteps" in stage["failed_check"]
    assert not (out / "whole-model.json").exists()


def test_a_run_whose_ventricles_do_not_activate_stops_at_the_beats_stage_by_name(
    monkeypatch, tmp_path
):
    path, root = _config(tmp_path)
    config = W.load_config(path, artifact_root=root)
    _fake_chain(monkeypatch, tmp_path, capture=_captured(left=0.0, right=0.6))
    out = tmp_path / "run"
    with pytest.raises(W.WholeModelError, match=r"StageFailed: beats: ventricular_capture"):
        W.run(config, out, log=lambda line: None)
    stage = json.loads(W.stage_path(out, 5).read_text())
    assert stage["exit_code"] == 1 and "beat 1 LV 0.000, RV 0.600" in stage["failed_check"]
    assert stage["ventricular_capture"][0]["LV"]["activated"] == 0
    assert not (out / "replay").exists() and not (out / "whole-model.json").exists()
    # the driver reads it as a refusal named by the check, not as a failure
    from cardioforger.components.ct_mesh import cohort_chain_report as report

    verdict, problem = report.beat_verdict(out, 1)
    assert verdict == "refused" and problem["criterion"] == "ventricular_capture"


def _pulse(t):
    return lambda delay: 70 + 40 * min(max((t - 0.25 - delay) / 0.06, 0.0), 1.0)


def _wave_rows(beats=2):
    """A synthetic record: a pressure pulse that reaches the distal end 40 ms after the root."""
    rows = []
    for i in range(800 * beats):
        t = (i % 800) * 1e-3
        pulse = _pulse(t)
        rows.append(
            {
                "time_s": 1e-3 * (i + 1),
                "solver_retry_count": 0,
                "invalid_deformation_cells": 0,
                "mechanical_relative_residual": 1e-9,
                "minimum_jacobian": 0.5,
                "wall_seconds": 0.25,
                "coarse_flow": {
                    "aortic_lumen": {
                        "pressure_mmhg": 80.0,
                        "volume_ml": 180.0,
                        "mass_residual_ml": 1e-9,
                        "inflow_ml_s": 300.0 if t < 0.4 else 0.0,
                        "wave_pressure_mmhg": [pulse(0.0), pulse(0.040)],
                        "wave_node_pressure_mmhg": 60.0,
                        "wave_segment_mass_residual_ml": [1e-9, -2e-9],
                        "wave_node_residual_ml": 3e-9,
                    }
                },
            }
        )
    return rows


def test_the_wave_numbers_of_a_beat_are_read_from_the_step_record(tmp_path):
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"steps": _wave_rows()}))
    wave = W.beat_health(path, 1600)["beat2"]["wave"]
    assert wave["foot_10_percent_ms"] == pytest.approx(40.0, abs=1.0)
    assert wave["foot_50_percent_ms"] == pytest.approx(40.0, abs=1.0)
    assert wave["root_pressure_mmhg"]["max"] == pytest.approx(110.0)
    assert wave["distal_pressure_mmhg"]["min"] == pytest.approx(70.0)
    assert wave["segment_mass_residual_max_ml"] == pytest.approx(2e-9)
    assert wave["node_residual_max_ml"] == pytest.approx(3e-9)


def test_the_wave_geometry_of_stage_two_is_required_and_reported(tmp_path):
    with pytest.raises(W.WholeModelError, match="AorticWaveMissing"):
        W.wave_preparation(tmp_path)
    (tmp_path / "aortic-wave.npz").write_bytes(b"x")
    (tmp_path / "aortic-wave.json").write_text(
        json.dumps(
            {
                "segments": 16,
                "centreline_length_mm": 323.0,
                "characteristic_impedance_mmhg_s_ml": 0.183,
                "predicted_transit_time_ms": 61.9,
                "total_compliance_ml_per_mmhg": 0.7995,
                "closure_difference_ml": 1e-13,
                "sha256": "abc",
            }
        )
    )
    block = W.wave_preparation(tmp_path)
    assert block["segments"] == 16 and block["predicted_transit_time_ms"] == 61.9


def test_a_record_run_with_the_uniform_lumen_is_refused(tmp_path):
    receipt = {
        "status": "complete",
        "commands": [
            {
                "argv": [
                    "--aortic-lumen",
                    "1",
                    "2",
                    "--aortic-uniform",
                    "--startup-acceptance",
                    "require",
                ]
            }
        ],
    }
    (tmp_path / "full-beat").mkdir()
    (tmp_path / "full-beat.main-run.json").write_text(json.dumps(receipt))
    (tmp_path / "full-beat" / "metrics.json").write_text(json.dumps({"steps": _wave_rows(1)}))
    with pytest.raises(W.WholeModelError, match="BeatsLaunchedWithUniformLumen"):
        W.check_beats(tmp_path / "full-beat", 800, tmp_path / "sac" / "250", {})


def test_lift_preflight_trees_resolve_under_the_data_root_and_a_missing_folder_is_named(
    tmp_path, monkeypatch
):
    from cardioforger.core import artifacts

    path, root = _config(tmp_path)
    config = json.loads(path.read_text())
    config["coronary_lift_preflight"] = {"trees": "data/ct9-mesh/trees"}
    path.write_text(json.dumps(config))
    data = tmp_path / "data"
    monkeypatch.setenv(artifacts.DATA_ENVIRONMENT_VARIABLE, str(data))
    with pytest.raises(Exception, match="ct9-mesh") as error:  # a named unpack error, not a crash
        W.load_config(path, artifact_root=root)
    assert type(error.value).__name__ in ("PackageMissing", "WholeModelError")
    (data / "ct9-mesh" / "trees").mkdir(parents=True)
    (data / "ct9-mesh" / "trees" / "vessel-registry.json").write_text("{}")
    loaded = W.load_config(path, artifact_root=root)
    assert loaded["coronary_lift_preflight"]["resolved"] == str(data / "ct9-mesh" / "trees")
    config["coronary_lift_preflight"] = {"trees": str(tmp_path / "nowhere")}
    path.write_text(json.dumps(config))
    with pytest.raises(W.WholeModelError, match="InputMissing: coronary_lift_preflight trees"):
        W.load_config(path, artifact_root=root)


def test_an_absolute_wall_target_is_resolved_against_the_circulation_the_beat_runs_with():
    # Heart 464 gives 0.8 mL/mmHg: against its launch SysArtCompli 0.919 that is a share of 0.870,
    # not the 0.32 of the unscaled 2.5; the stage must be told the beat's circulation either way.
    for wall in (
        {"target_wall_compliance_ml_per_mmhg": 0.8},
        {"target_share_of_sys_art_compli": 0.65439672801636},
    ):
        config = json.loads(W.CONFIG.read_text())
        config["heart"]["resolved"] = config["fat"]["resolved"] = "/x"
        config["aortic_wall"] = {**wall, "factors": [1, 2]}
        stage = {s["name"]: s for s in W.build_plan(config, "/out", "cuda:0")}["aortic_wall"]
        command = stage["command"]
        assert command[command.index("--circulation") + 1] == config["beats"]["circulation"]
        assert stage["options"]["circulation"] == config["beats"]["circulation"]


def test_a_refusal_outside_a_stage_names_its_exception_at_the_start_of_the_line(tmp_path, capsys):
    """The driver names a failed stage from the last ``Name: message`` line of its log; the line
    began with ``whole_model:`` and the stage read as "exit 2"."""
    from cardioforger.components.ct_mesh import cohort_chain_report as report

    config = tmp_path / "config.json"
    config.write_text(json.dumps({"schema": "something-else"}))
    code = W.main(["run", "--config", str(config), "--output", str(tmp_path / "out"), "--dry-run"])
    assert code == 2
    error = report.last_error(capsys.readouterr().err)
    assert error["name"] == "WholeModelError" and "is not a whole-model config" in error["message"]
    assert report.last_error("PackageMissing: data/x is not unpacked; run scripts/y")["name"] == (
        "PackageMissing"
    )


def test_a_run_says_first_which_heart_it_simulates():
    config = json.loads(W.CONFIG.read_text())
    assert W.heart_line(config) == (
        "heart: CT case 250, pack ct250-mesh, heart file data/ct250-mesh/joint-vessels-v5-cs.npz "
        "(the repository's default heart)"
    )
    other = {"case": "7", "heart": {"path": "data/ct7-mesh/heart.npz", "resolved": "/d/h.npz"}}
    assert W.heart_line(other) == "heart: CT case 7, pack ct7-mesh, heart file /d/h.npz"
