"""Whole-model chain with the fixed pericardial sac: plan, defaults, exit checks, launch."""

import hashlib
import json
from pathlib import Path

import pytest

from cardioforger.components.ct_mesh import first_beat, sac_defaults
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
    return W.load_config(path, artifact_root=root)


# The stages of the plan of ``whole_model`` on origin/main before the pad pericardium chain was
# removed that do not depend on the pericardium (assembly, preparation, aortic wall, replay), for
# config sha values of the shipped case 250 inputs and the output directory /out; PY stands for the
# interpreter. The chain has to build exactly these commands and identity options.
EARLIER_PLAN = [
    {
        "name": "assembly",
        "command": None,
        "options": {
            "heart": "1fee704bf5e2578929542003e0457a92bd25835e0754f089f3becb74abf6fe71",
            "fat": "3443bea9be1a0998566097a1509f83ac2f58b109c74d848472a5f7a9b7c1c81f",
        },
    },
    {
        "name": "preparation",
        "command": [
            "PY",
            "-m",
            "cardioforger.components.ct_mesh.pipeline",
            "/out/input/250/mesh.npz",
            "--output",
            "/out/preparation",
            "--device",
            "cuda:0",
        ],
        "options": {"settings": None},
    },
    {
        "name": "aortic_wall",
        "command": [
            "PY",
            "-m",
            "cardioforger.components.ct_mesh.aortic_wall",
            "prepare",
            "/out/preparation/250",
            "/out/stiffened/250",
            "--target-wall-compliance",
            "0.8",
            "--factors",
            "1,2,4,8,12,16",
            "--circulation",  # since 10 December 2026 an absolute target too is resolved against
            "periodic-lv",  # the circulation the beat runs with (its record and gate)
            "--device",
            "cuda:0",
        ],
        "options": {
            "target_wall_compliance_ml_per_mmhg": 0.8,
            "factors": [1, 2, 4, 8, 12, 16],
            "circulation": "periodic-lv",
        },
    },
    {
        "name": "replay",
        "command": [
            "PY",
            "-m",
            "cardioforger.components.ct_mesh.whole_model_replay",
            "/out/full-beat",
            "--output",
            "/out/replay",
            "--device",
            "cuda:0",
            "--start-offset-ms",
            "1600",
            "--duration-ms",
            "798",
        ],
        "options": {"beat": "last", "start_offset_ms": 1600, "duration_ms": 798},
    },
]


def _normalised(plan):
    import sys

    def walk(x):
        if isinstance(x, str):
            return "PY" if x == sys.executable else x
        if isinstance(x, list):
            return [walk(i) for i in x]
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        return x

    return walk(plan)


def test_the_default_is_the_sac_with_the_declared_defaults_in_one_module(tmp_path):
    assert sac_defaults.DEFAULT_PERICARDIUM == "sac"
    config = _config(tmp_path)
    out = tmp_path / "run"
    lines = []
    plan = W.run(config, out, dry_run=True, log=lines.append)
    assert not out.exists() and len(plan) == 7 and len(lines) == 8
    assert [s["name"] for s in plan] == list(W.STAGES[:7])
    by_name = {s["name"]: s for s in plan}
    sac_case = str(out / "sac" / "250")
    command = by_name["sac"]["command"]
    assert command[command.index("-m") + 1].endswith("fixed_sac_case")
    assert command[3] == str(out / "stiffened" / "250") and command[4] == sac_case
    assert command[command.index("--wave-source") + 1] == str(out / "stiffened" / "250")
    options = by_name["sac"]["options"]
    assert options == W.sac_options()
    assert options["film_stiffness_pa_per_m"] == sac_defaults.DEFAULT_FILM_STIFFNESS_PA_PER_M
    assert options["film_damping_pa_s_per_m"] == sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M
    assert command[command.index("--film-damping-pa-s-per-m") + 1] == repr(
        sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M
    )
    assert options["offset_mm"] == pytest.approx(sac_defaults.DEFAULT_FILM_OFFSET_M * 1e3)
    assert options["smoothing_sigma_mm"] == (sac_defaults.DEFAULT_SMOOTHING_SIGMA_M or 0.0) * 1e3
    assert options["backstop"] == sac_defaults.DEFAULT_BACKSTOP
    assert options["crossed_area_limit"] == sac_defaults.DEFAULT_CROSSED_AREA_LIMIT
    # the normal heart: no effusion, no constriction
    assert options["added_fluid_ml"] == 0.0 and options["capacity_reduction_ml"] == 0.0
    assert options["load_ramp_s"] is None
    # valves are prepared on, and the beats run on, the sac case (valves.json embeds case.metadata)
    assert all(sac_case in step for step in by_name["valves"]["command"])
    beats = by_name["beats"]["command"]
    assert sac_case in beats and "--aortic-lumen" in beats and "--valves" in beats
    assert str(out / "stiffened" / "250") not in beats
    wanted = sac_defaults.DEFAULT_NEWTON_GLOBALIZATION
    assert options["newton_globalization"] == wanted
    assert ("--newton-globalization" in beats) == (wanted != "none")
    chosen = W.build_plan(config, out, "cuda:0", {"newton_globalization": "backtracking"})
    chosen_beats = next(s for s in chosen if s["name"] == "beats")["command"]
    assert chosen_beats[chosen_beats.index("--newton-globalization") + 1] == "backtracking"
    none = W.build_plan(config, out, "cuda:0", {"newton_globalization": "none"})
    assert "--newton-globalization" not in next(s for s in none if s["name"] == "beats")["command"]


def test_the_declared_defaults_are_the_tighter_sac_of_29_november_2026():
    d = sac_defaults
    assert d.DEFAULT_PERICARDIUM == "sac"
    assert d.DEFAULT_FILM_OFFSET_M == 0.002
    assert d.DEFAULT_SMOOTHING_SIGMA_M == 0.004
    assert d.DEFAULT_FILM_STIFFNESS_PA_PER_M == 4.0e6
    assert d.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO == 2.5
    assert d.DEFAULT_FILM_STIFFNESS_PA_PER_M * d.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO == 1.0e7
    assert d.DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M == 2.0e5
    assert d.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT == 1.0
    assert d.DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M == 2.0e-4
    assert d.DEFAULT_FILM_DAMPING_PA_S_PER_M == 5.0e3
    assert d.DEFAULT_FILM_PATCH == "epicardium" and d.DEFAULT_BACKSTOP == "none"
    assert d.DEFAULT_CROSSED_AREA_LIMIT == 0.03
    assert d.DEFAULT_FILM_STIFFNESS_BY_LABEL == {}
    # the builder's own defaults are the same numbers
    from cardioforger.components.ct_mesh import fixed_sac

    parameters = fixed_sac.FixedSacParameters()
    assert parameters.film_offset_m == 0.002 and parameters.smoothing_sigma_m == 0.004
    assert parameters.smoothing_inward_limit_m == 0.001


def test_the_cli_has_the_sac_options_and_no_pericardium_selector():
    import argparse

    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command")
    del commands  # the module builds its own parser in main; its flags are read from the source
    source = Path(W.__file__).read_text()
    assert '"--pericardium"' not in source
    with pytest.raises(SystemExit):  # the earlier pad chain is not selectable any more
        W.main(["run", "--output", "x", "--pericardium", "pad", "--dry-run"])
    for flag in (
        "--film-stiffness-pa-per-m",
        "--sac-offset-mm",
        "--sac-smoothing-sigma-mm",
        "--added-fluid-ml",
        "--capacity-reduction-ml",
        "--load-ramp-s",
        "--backstop",
        "--crossed-area-limit",
    ):
        assert f'"{flag}"' in source


def test_the_stages_that_do_not_depend_on_the_pericardium_keep_their_commands_and_options(
    tmp_path,
):
    config = _config(tmp_path)
    plan = {stage["name"]: stage for stage in W.build_plan(config, "/out", "cuda:0")}
    expected = [dict(stage) for stage in EARLIER_PLAN]  # the fake input files have their own sha256
    expected[0]["options"] = {"heart": config["heart"]["sha256"], "fat": config["fat"]["sha256"]}
    assert _normalised([plan[stage["name"]] for stage in EARLIER_PLAN]) == expected
    assert W.STAGES == (
        "assembly",
        "preparation",
        "aortic_wall",
        "sac",
        "valves",
        "beats",
        "replay",
        "receipt",
    )
    assert W.stage_path(tmp_path, 3).name == "03-sac.json"


def test_options_and_stage_names_that_do_not_belong_are_refused_by_name(tmp_path):
    config = _config(tmp_path)
    out = tmp_path / "run"
    with pytest.raises(W.WholeModelError, match="UnknownStage"):
        W.run(config, out, dry_run=True, to="hull")
    for bad, match in (
        ({"film_stiffness_pa_per_m": -1.0}, "FilmStiffnessInvalid"),
        ({"film_stiffness_pa_per_m": float("nan")}, "FilmStiffnessInvalid"),
        ({"film_damping_pa_s_per_m": -1.0}, "SacOptionInvalid"),
        ({"offset_mm": 0.0}, "SacOffsetInvalid"),
        ({"added_fluid_ml": -5.0}, "SacOptionInvalid"),
        ({"capacity_reduction_ml": -1.0}, "SacOptionInvalid"),
        ({"load_ramp_s": -2.0}, "SacOptionInvalid"),
        ({"backstop": "soft"}, "SacBackstopUnknown"),
        ({"newton_globalization": "line"}, "NewtonGlobalizationUnknown"),
        ({"crossed_area_limit": 1.5}, "SacCrossedAreaLimitInvalid"),
        ({"film": 1.0}, "UnknownSacOption"),
    ):
        with pytest.raises(W.WholeModelError, match=match):
            W.sac_options(**bad)


def test_effusion_and_constriction_options_reach_the_builder_command(tmp_path):
    config = _config(tmp_path)
    plan = W.build_plan(
        config,
        tmp_path / "o",
        "cuda:0",
        {"added_fluid_ml": 150.0, "capacity_reduction_ml": 40.0, "load_ramp_s": 0.5},
    )
    command = next(s for s in plan if s["name"] == "sac")["command"]
    assert command[command.index("--added-fluid-ml") + 1] == "150.0"
    assert command[command.index("--capacity-reduction-ml") + 1] == "40.0"
    assert command[command.index("--load-ramp-s") + 1] == "0.5"


# ---- the exit check of the sac stage reads the builder's record, nothing is recomputed


# the keys the builder writes for the declared bilinear film (none when the ratio is 1)
_BILINEAR_RECORD = (
    {
        "film_outward_stiffness_ratio": sac_defaults.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO,
        "film_outward_blend_width_m": sac_defaults.DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M,
    }
    if sac_defaults.DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO != 1.0
    else {}
)


def _sac_case(tmp_path, **changes):
    """A sac case directory with the record the builder writes (arrays are stand-ins)."""
    root = tmp_path / "sac" / "250"
    (root / "case").mkdir(parents=True)
    field = root / "case" / "sac_field.npz"
    field.write_bytes(b"field")
    for name in ("aortic-wave.npz", "aortic-wave.json", "aortic-wall.json", "aortic-wall-mask.npy"):
        (root / name).write_bytes(b"x")
    record = {
        "format": "fixed-hull-sac-v1",
        "film_stiffness_pa_per_m": sac_defaults.DEFAULT_FILM_STIFFNESS_PA_PER_M,
        "film_damping_pa_s_per_m": sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M,
        "film_form": "field",
        # the keys the builder writes for the declared defaults (film faces, backstop)
        **(
            {
                "film_patch": "epicardium",
                "film_stiffness_fat_pa_per_m": sac_defaults.DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M,
            }
            if sac_defaults.DEFAULT_FILM_PATCH == "epicardium"
            else {}
        ),
        **(
            {"backstop": "none", "crossed_area_limit": sac_defaults.DEFAULT_CROSSED_AREA_LIMIT}
            if sac_defaults.DEFAULT_BACKSTOP == "none"
            else {}
        ),
        **_BILINEAR_RECORD,
        "added_fluid_ml": 0.0,
        "capacity_reduction_ml": 0.0,
        "maximum_contact_penetration_m": 0.0005,
        "pad_cells_removed": 4683,
        "field": {"sha256": hashlib.sha256(b"field").hexdigest()},
        "checks": [{"name": n, "status": "pass"} for n in W.SAC_CHECKS],
        "wave_lumen_files": {
            "verified": True,
            "stiffened_parameters_equal": True,
            "wall_cells_before": 30509,
            "wall_cells_after": 30509,
            "mask_rows_before": 298834,
            "mask_rows_after": 294151,
        },
        "fibres_check": None,
        "surface_statistics": {"patch_faces": 10, "rest_gap_patch_nodes_mm": {"min": 1.5}},
        "build": {
            "shape": {"rule": "closing"},
            "parameters": {
                "film_offset_m": sac_defaults.DEFAULT_FILM_OFFSET_M,
                "smoothing_sigma_m": sac_defaults.DEFAULT_SMOOTHING_SIGMA_M,
            },
            "triangles": 3274,
            "area_cm2": 300.0,
            "boundary_loops": 1,
            "minimum_faced_gap_mm": 1.57,
        },
    }
    record.update(changes)
    (root / "case" / "case.json").write_text(json.dumps({"fixed_sac": record}))
    return root


def test_the_sac_check_reports_the_record_and_names_every_refusal(tmp_path):
    options = W.sac_options()
    done = W.check_sac(_sac_case(tmp_path / "a"), options)
    assert done["triangles"] == 3274 and done["field_sha256"]
    assert done["offset_mm"] == sac_defaults.DEFAULT_FILM_OFFSET_M * 1e3
    assert set(done["checks"]) == set(W.SAC_CHECKS)
    assert (
        done["surface"]["patch_faces"] == 10 and done["backstop"] == sac_defaults.DEFAULT_BACKSTOP
    )

    count = iter(range(100))

    def refused(match, **changes):
        with pytest.raises(W.WholeModelError, match=match):
            W.check_sac(_sac_case(tmp_path / f"r{next(count)}", **changes), options)

    failed = [{"name": n, "status": "pass"} for n in W.SAC_CHECKS]
    failed[0]["status"] = "fail"
    refused("SacChecksFailed", checks=failed)
    refused("SacChecksFailed", checks=failed[1:])
    refused("SacWaveFilesNotVerified", wave_lumen_files=None)
    refused(
        "SacWaveFilesNotVerified",
        wave_lumen_files={"verified": True, "stiffened_parameters_equal": False},
    )
    refused("SacFieldHashMismatch", field={"sha256": "0" * 64})
    refused("SacRecordMismatch", film_stiffness_pa_per_m=1e6)
    refused("SacRecordMismatch", film_form="search")
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch"):
        W.check_sac(_sac_case(tmp_path / "offset"), W.sac_options(offset_mm=5.0))
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch: backstop"):
        W.check_sac(_sac_case(tmp_path / "bs"), W.sac_options(backstop="contact"))
    missing = _sac_case(tmp_path / "m1")
    (missing / "case/sac_field.npz").unlink()
    with pytest.raises(W.WholeModelError, match="SacFieldMissing"):
        W.check_sac(missing, options)
    unstiffened = _sac_case(tmp_path / "m2")
    (unstiffened / "aortic-wall.json").unlink()
    with pytest.raises(W.WholeModelError, match="SacCaseWithoutStiffening"):
        W.check_sac(unstiffened, options)
    nothing = tmp_path / "m3" / "250"
    (nothing / "case").mkdir(parents=True)
    (nothing / "case/case.json").write_text("{}")
    with pytest.raises(W.WholeModelError, match="SacRecordMissing"):
        W.check_sac(nothing, options)


def test_the_backstop_none_record_needs_its_limit(tmp_path):
    options = W.sac_options(backstop="none")
    limit = sac_defaults.DEFAULT_CROSSED_AREA_LIMIT
    case = _sac_case(tmp_path, backstop="none", crossed_area_limit=limit)
    assert W.check_sac(case, options)["crossed_area_limit"] == limit
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch"):
        W.check_sac(_sac_case(tmp_path / "w", backstop="none", crossed_area_limit=0.05), options)


def test_the_launch_directory_carries_the_field_and_the_stiffening_files(tmp_path):
    case = _sac_case(tmp_path)
    (case / "case/case.npz").write_bytes(b"arrays")
    (case / "ep/prepared/mapping").mkdir(parents=True)
    (case / "ep/prepared/mapping/mapping.npz").write_bytes(b"m")
    (case / "ep/prepared/mapping/mapping.json").write_text("{}")
    first_beat.prepare_launch_directory(case)
    launch = case.resolve() / "launch-prepared/mechanics"
    assert (launch / "sac_field.npz").read_bytes() == b"field"
    assert (launch / "case.json").is_file() and (launch / "case.npz").is_file()
    # the stiffening record and the wave files stay beside the case (the run reads them from there)
    for name in ("aortic-wave.npz", "aortic-wave.json", "aortic-wall.json", "aortic-wall-mask.npy"):
        assert (case / name).is_file()


# ---- the valve and beats checks never accept another case as the sac case


def test_valves_must_be_those_of_the_sac_case(tmp_path):
    case = tmp_path / "sac" / "250"
    (case / "case").mkdir(parents=True)
    (case / "case/case.npz").write_bytes(b"sac")
    valves = tmp_path / "valves"
    valves.mkdir()
    (valves / "ct-valves.json").write_text(
        json.dumps({"case_npz_sha256": hashlib.sha256(b"stiffened").hexdigest()})
    )
    with pytest.raises(W.WholeModelError, match="ValvesNotOnSacCase"):
        W.check_valves_on_stiffened(valves, case, "ValvesNotOnSacCase")
    (valves / "ct-valves.json").write_text(
        json.dumps({"case_npz_sha256": hashlib.sha256(b"sac").hexdigest()})
    )
    assert W.check_valves_on_stiffened(valves, case, "ValvesNotOnSacCase")


def _beat_record(
    tmp_path,
    *,
    case,
    with_law=True,
    film=sac_defaults.DEFAULT_FILM_STIFFNESS_PA_PER_M,
    sac_in_steps=True,
    globalized=True,
):
    run = tmp_path / "full-beat"
    run.mkdir(parents=True)
    step = {
        "solver_retry_count": 0,
        "invalid_deformation_cells": 0,
        "mechanical_relative_residual": 1e-9,
        "minimum_jacobian": 0.5,
        "wall_seconds": 0.3,
        "coarse_flow": {
            "fixed_sac": {
                "sac_pressure_mmhg": 0.1,
                "sac_excess_volume_ml": 1.0,
                "sac_film_volume_ml": 80.0,
                "minimum_matched_gap_mm": 0.9,
                "penetrating_contact_fraction": 0.0,
                "film_traction_max_abs_pa": 100.0,
                "sac_pressure_failed": 0.0,
            }
            if sac_in_steps
            else {}
        },
    }
    rows = [{**step, "time_s": 1e-3 * (i + 1)} for i in range(800)]
    law = {"film_stiffness_pa_per_m": film}
    if sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M > 0:
        law["film_damping_pa_s_per_m"] = sac_defaults.DEFAULT_FILM_DAMPING_PA_S_PER_M
    configuration = {
        "fixed_sac": {"field_law": law}
        | ({"film_patch": "epicardium"} if sac_defaults.DEFAULT_FILM_PATCH == "epicardium" else {})
        | {k: v for k, v in _BILINEAR_RECORD.items() if k == "film_outward_stiffness_ratio"}
    }
    (run / "metrics.json").write_text(
        json.dumps({"steps": rows, "configuration": configuration if with_law else {}})
    )
    (tmp_path / "full-beat.main-run.json").write_text(
        json.dumps(
            {
                "status": "complete",
                "commands": [
                    {
                        "argv": [
                            "run",
                            f"{case}/launch-prepared/mechanics",
                            f"{case}/ep/prepared/feedback",
                            "--aortic-lumen",
                            "--startup-acceptance",
                            "require",
                            *(["--newton-globalization", "backtracking"] if globalized else []),
                        ]
                    }
                ],
            }
        )
    )
    return run


def test_the_beats_check_needs_the_sac_case_the_field_law_and_a_sac_report_per_beat(tmp_path):
    options = W.sac_options(newton_globalization="backtracking")
    case = tmp_path / "sac" / "250"
    health = W.check_beats(_beat_record(tmp_path / "a", case=case), 800, case, options)
    sac = health["beat1"]["sac"]
    assert sac["sac_pressure_mmhg"] == [0.1, 0.1] and sac["penetrating_contact_fraction_max"] == 0.0
    assert sac["retried_steps_s"] == []
    assert set(sac["crossed_split"]) == {"fat", "wall", "wall_under_fat"}
    assert sac["crossed_area_fraction_max"] is None  # the contact backstop has no crossed area

    def beats(name, **kw):
        directory = tmp_path / name
        return _beat_record(directory, case=kw.pop("case", case), **kw)

    with pytest.raises(W.WholeModelError, match="SacNotInRun"):
        W.check_beats(beats("b", case=tmp_path / "stiffened" / "250"), 800, case, options)
    with pytest.raises(W.WholeModelError, match="SacNotInRun"):
        W.check_beats(beats("c", with_law=False), 800, case, options)
    with pytest.raises(W.WholeModelError, match="SacNotInRun"):
        W.check_beats(beats("d", film=1e6), 800, case, options)
    with pytest.raises(W.WholeModelError, match="SacNotInRun"):
        W.check_beats(beats("e", sac_in_steps=False), 800, case, options)
    with pytest.raises(W.WholeModelError, match=r"SacNotInRun: .*globalization"):
        W.check_beats(beats("f", globalized=False), 800, case, options)


def test_the_beats_check_accepts_a_run_folder_reached_through_a_link(tmp_path):
    options = W.sac_options(newton_globalization="backtracking")
    case = tmp_path / "disk" / "sac" / "250"
    case.mkdir(parents=True)
    (tmp_path / "runs").symlink_to(tmp_path / "disk")
    linked = tmp_path / "runs" / "sac" / "250"
    assert "beat1" in W.check_beats(_beat_record(tmp_path / "a", case=case), 800, linked, options)
    other = tmp_path / "disk" / "sac" / "2501"
    with pytest.raises(W.WholeModelError, match="SacNotInRun"):
        W.check_beats(_beat_record(tmp_path / "b", case=other), 800, linked, options)


def test_the_sac_chain_runs_its_stages_in_order_and_the_receipt_names_the_pericardium(
    monkeypatch, tmp_path
):
    from test_ct_mesh_whole_model import WAVE_PREPARED, _fake_chain

    config = _config(tmp_path)
    commands = _fake_chain(monkeypatch, tmp_path)
    sac_checks = {"triangles": 3274, "film_stiffness_pa_per_m": 2e6, "field_sha256": "abc"}
    monkeypatch.setattr(W, "check_sac", lambda case, options: sac_checks)
    seen = {}
    monkeypatch.setattr(
        W,
        "check_valves_on_stiffened",
        lambda valves, case: seen.update(valves_case=str(case)) or {"x": 1},
    )
    monkeypatch.setattr(
        W,
        "check_beats",
        lambda run, steps, case, options, period, count: (
            seen.update(beats_case=str(case))
            or {"beat3": {"retries": 0, "wave": {"foot_10_percent_ms": 46.2}}}
        ),
    )
    monkeypatch.setattr(W, "check_aortic_wall", lambda *a: {"factor": 8.42, "wave": WAVE_PREPARED})
    out = tmp_path / "run"
    W.run(config, out, log=lambda line: None, sac={"film_stiffness_pa_per_m": 4e5})
    receipt = json.loads((out / "whole-model.json").read_text())
    assert receipt["pericardium"]["model"] == "sac"
    assert receipt["pericardium"]["options"]["film_stiffness_pa_per_m"] == 4e5
    assert receipt["pericardium"]["sac"] == sac_checks
    assert list(receipt["wall_seconds"]) == list(W.STAGES[:7])  # the sac stage has its time
    names = [p.name for p in sorted((out / "stages").iterdir())]
    assert names[3] == "03-sac.json" and names[-1] == "06-replay.json"
    assert seen["valves_case"] == str(out / "sac" / "250") == seen["beats_case"]
    assert any("fixed_sac_case" in " ".join(c) for c in commands)


def test_the_film_faces_option_reaches_the_builder_and_is_checked_against_the_record(tmp_path):
    config = _config(tmp_path)
    plan = W.build_plan(
        config,
        tmp_path / "o",
        "cuda:0",
        {
            "film_patch": "epicardium",
            "film_stiffness_pa_per_m": 2e6,
            "film_stiffness_fat_pa_per_m": 2e5,
        },
    )
    command = next(s for s in plan if s["name"] == "sac")["command"]
    assert command[command.index("--film-patch") + 1] == "epicardium"
    assert command[command.index("--film-stiffness-fat-pa-per-m") + 1] == "200000.0"
    options = W.sac_options(
        film_patch="epicardium",
        film_stiffness_pa_per_m=2e6,
        film_stiffness_fat_pa_per_m=2e5,
    )
    record = {
        "film_stiffness_pa_per_m": 2e6,
        "film_patch": "epicardium",
        "film_stiffness_fat_pa_per_m": 2e5,
    }
    done = W.check_sac(_sac_case(tmp_path / "a", **record), options)
    assert done["film_patch"] == "epicardium" and done["film_stiffness_fat_pa_per_m"] == 2e5
    # a record of the other film faces, or another fat stiffness, is refused by name
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch: film patch"):
        W.check_sac(_sac_case(tmp_path / "b", film_patch="all"), options)
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch: film patch"):
        W.check_sac(
            _sac_case(tmp_path / "c", **{**record, "film_stiffness_fat_pa_per_m": 1e5}), options
        )
    for bad, match in (
        ({"film_patch": "wall"}, "FilmPatchUnknown"),
        (
            {"film_patch": "epicardium", "film_stiffness_fat_pa_per_m": 5e6},
            "FilmStiffnessFatInvalid",
        ),
        (
            {"film_patch": "epicardium", "film_stiffness_fat_pa_per_m": -1.0},
            "FilmStiffnessFatInvalid",
        ),
    ):
        with pytest.raises(W.WholeModelError, match=match):
            W.sac_options(**bad)


def test_the_receipt_reports_the_crossed_area_split_next_to_the_gate_total(tmp_path):
    options = W.sac_options(backstop="none", newton_globalization="backtracking")
    case = tmp_path / "sac" / "250"
    run = _beat_record(tmp_path / "a", case=case)
    path = run / "metrics.json"
    metrics = json.loads(path.read_text())
    metrics["steps"][400]["coarse_flow"]["fixed_sac"] |= {
        "sac_crossed_area_fraction": 0.015,
        "sac_crossed_depth_mm": 2.3,
        "sac_crossed_area_fraction_fat": 0.012,
        "sac_crossed_area_fraction_wall": 0.003,
        "sac_crossed_depth_mm_fat": 2.3,
        "sac_crossed_depth_mm_wall": 0.4,
        "sac_crossed_depth_mm_wall_under_fat": 0.0,
    }
    path.write_text(json.dumps(metrics))
    sac = W.check_beats(run, 800, case, options)["beat1"]["sac"]
    assert sac["crossed_area_fraction_max"] == 0.015 and sac["crossed_depth_mm_max"] == 2.3
    split = sac["crossed_split"]
    assert split["fat"] == {"area_fraction_max": 0.012, "depth_mm_max": 2.3}
    assert split["wall"] == {"area_fraction_max": 0.003, "depth_mm_max": 0.4}
    assert split["wall_under_fat"] == {"area_fraction_max": None, "depth_mm_max": 0.0}


def test_start_up_repeats_of_the_seed_run_are_reported_with_the_first_beat(tmp_path):
    options = W.sac_options(newton_globalization="backtracking")
    case = tmp_path / "sac" / "250"
    run = _beat_record(tmp_path / "a", case=case)
    assert "startup_repeats" not in W.check_beats(run, 800, case, options)["beat1"]
    seed = Path(str(run) + "-seed")
    seed.mkdir()
    record = {"solve": 2, "first_attempt": {"relative_residual": 5.2e-7}, "repeat": {"newton": 6}}
    (seed / "metrics.json").write_text(json.dumps({"startup_repeats": [record]}))
    assert W.check_beats(run, 800, case, options)["beat1"]["startup_repeats"] == [record]


def test_the_bilinear_film_options_reach_the_builder_and_are_checked_against_the_record(tmp_path):
    config = _config(tmp_path)
    # on by default (the tighter sac): the ratio is in the options (and so in the stage identity)
    defaults = W.sac_options()
    assert defaults["film_outward_stiffness_ratio"] == 2.5
    assert defaults["film_outward_blend_width_mm"] == pytest.approx(0.2)
    assert "film_outward_stiffness_ratio_fat" not in defaults
    on = next(s for s in W.build_plan(config, tmp_path / "o", "cuda:0", {}) if s["name"] == "sac")
    assert on["command"][on["command"].index("--film-outward-stiffness-ratio") + 1] == "2.5"
    # a ratio of 1 is the single-stiffness film of the earlier records: no key, no flag value
    assert "film_outward_stiffness_ratio" not in W.sac_options(film_outward_stiffness_ratio=1.0)
    plain = next(
        s
        for s in W.build_plan(
            config, tmp_path / "o", "cuda:0", {"film_outward_stiffness_ratio": 1.0}
        )
        if s["name"] == "sac"
    )
    assert plain["command"][plain["command"].index("--film-outward-stiffness-ratio") + 1] == "1.0"
    assert plain["options"] == {k: v for k, v in defaults.items() if "outward" not in k}
    given = {"film_outward_stiffness_ratio": 5.0}
    options = W.sac_options(**given)
    assert options["film_outward_blend_width_mm"] == pytest.approx(
        sac_defaults.DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M * 1e3
    )
    assert "film_outward_stiffness_ratio_fat" not in options
    plan = W.build_plan(config, tmp_path / "o", "cuda:0", given)
    command = next(s for s in plan if s["name"] == "sac")["command"]
    assert command[command.index("--film-outward-stiffness-ratio") + 1] == "5.0"
    assert command[command.index("--film-outward-stiffness-ratio-fat") + 1] == "1.0"
    width_m = options["film_outward_blend_width_mm"] * 1e-3
    record = {"film_outward_stiffness_ratio": 5.0, "film_outward_blend_width_m": width_m}
    done = W.check_sac(_sac_case(tmp_path / "a", **record), options)
    assert done["film_outward_stiffness_ratio"] == 5.0
    assert done["film_outward_stiffness_ratio_fat"] == 1.0
    # a record without the bilinear film, with another ratio or another fat ratio is refused by name
    for index, changes in enumerate(
        (
            {"film_outward_stiffness_ratio": 1.0, "film_outward_blend_width_m": None},
            {**record, "film_outward_stiffness_ratio": 3.0},
            {**record, "film_outward_stiffness_ratio_fat": 2.5},
        )
    ):
        with pytest.raises(W.WholeModelError, match="SacRecordMismatch: bilinear film"):
            W.check_sac(_sac_case(tmp_path / f"b{index}", **changes), options)
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch: bilinear film"):
        W.check_sac(_sac_case(tmp_path / "c", **record), W.sac_options())
    fat_only = W.sac_options(film_outward_stiffness_ratio=1.0, film_outward_stiffness_ratio_fat=2.5)
    assert (
        fat_only["film_outward_stiffness_ratio"] == 1.0
        and fat_only["film_outward_stiffness_ratio_fat"] == 2.5
    )
    for bad in (
        {"film_outward_stiffness_ratio": 0.5},
        {"film_outward_stiffness_ratio_fat": float("nan")},
        {"film_outward_stiffness_ratio": 5.0, "film_outward_blend_width_mm": 0.0},
    ):
        with pytest.raises(W.WholeModelError, match="FilmOutwardInvalid"):
            W.sac_options(**bad)


def test_the_film_map_option_reaches_the_builder_and_is_checked_against_the_record(tmp_path):
    config = _config(tmp_path)
    # off by default: options (stage identity) and command are what they were
    assert "film_stiffness_by_label" not in W.sac_options()
    assert "film_stiffness_by_label" not in W.sac_options(film_stiffness_by_label="")
    plain = next(
        s for s in W.build_plan(config, tmp_path / "o", "cuda:0", {}) if s["name"] == "sac"
    )
    assert "--film-stiffness-by-label" not in plain["command"]
    given = {"film_outward_stiffness_ratio": 2.5, "film_stiffness_by_label": "30=1e7:1"}
    options = W.sac_options(**given)
    assert options["film_stiffness_by_label"] == "30=10000000.0:1.0"
    plan = W.build_plan(config, tmp_path / "o", "cuda:0", given)
    command = next(s for s in plan if s["name"] == "sac")["command"]
    assert command[command.index("--film-stiffness-by-label") + 1] == "30=10000000.0:1.0"
    width_m = options["film_outward_blend_width_mm"] * 1e-3
    bilinear = {"film_outward_stiffness_ratio": 2.5, "film_outward_blend_width_m": width_m}
    mapped = {"30": {"stiffness_pa_per_m": 1e7, "outward_ratio": 1.0}}
    done = W.check_sac(
        _sac_case(tmp_path / "a", film_stiffness_by_label=mapped, **bilinear), options
    )
    assert done["film_stiffness_by_label"] == mapped
    # a record without the map, with another stiffness or another label is refused by name
    for changes in (
        {},
        {"film_stiffness_by_label": {"30": {"stiffness_pa_per_m": 5e6, "outward_ratio": 1.0}}},
        {"film_stiffness_by_label": {"31": {"stiffness_pa_per_m": 1e7, "outward_ratio": 1.0}}},
    ):
        with pytest.raises(W.WholeModelError, match="SacRecordMismatch: film stiffness by label"):
            W.check_sac(
                _sac_case(tmp_path / f"b{len(str(changes))}", **bilinear, **changes), options
            )
    with pytest.raises(W.WholeModelError, match="SacRecordMismatch: film stiffness by label"):
        W.check_sac(
            _sac_case(tmp_path / "c", film_stiffness_by_label=mapped, **bilinear),
            W.sac_options(film_outward_stiffness_ratio=2.5),
        )
    # a labeled ratio alone switches the bilinear options on (with the default blend width)
    ratio_only = W.sac_options(film_outward_stiffness_ratio=1.0, film_stiffness_by_label="31=4e6:3")
    assert ratio_only["film_outward_stiffness_ratio"] == 1.0
    assert ratio_only["film_outward_blend_width_mm"] > 0
    assert "film_outward_stiffness_ratio" not in W.sac_options(
        film_outward_stiffness_ratio=1.0, film_stiffness_by_label="30=1e7:1"
    )
    for bad in ("40=1e7", "30=-1", "30=1e7:0.5", "30", "30=1e7,30=2e7", "x=1"):
        with pytest.raises(W.WholeModelError, match="FilmStiffnessByLabelInvalid"):
            W.sac_options(film_stiffness_by_label=bad)


def test_a_pad_rule_in_the_config_reaches_the_preparation_command_and_its_identity(tmp_path):
    config = _config(tmp_path)
    default = next(s for s in W.build_plan(config, "/out", "cuda:0") if s["name"] == "preparation")
    assert "--pad-rule" not in default["command"] and "pad_rule" not in default["options"]
    config["pad"] = {"rule": "all-faces-v2"}
    named = next(s for s in W.build_plan(config, "/out", "cuda:0") if s["name"] == "preparation")
    assert named["command"][named["command"].index("--pad-rule") + 1] == "all-faces-v2"
    assert named["options"]["pad_rule"] == "all-faces-v2"
    assert W.preparation_inputs(config)[-2:] == ["--pad-rule", "all-faces-v2"]


def test_a_config_with_an_unknown_pad_rule_is_refused(tmp_path):
    root = tmp_path / "artifacts"
    (root / "cardiac").mkdir(parents=True)
    for name, data in (("heart.npz", b"heart"), ("fat.npz", b"fat")):
        (root / "cardiac" / name).write_bytes(data)
    config = json.loads(W.CONFIG.read_text())
    config["heart"] = {"path": "cardiac/heart.npz", "sha256": hashlib.sha256(b"heart").hexdigest()}
    config["fat"] = {"path": "cardiac/fat.npz", "sha256": hashlib.sha256(b"fat").hexdigest()}
    config["pad"] = {"rule": "v9"}
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config))
    with pytest.raises(W.WholeModelError, match="unknown pad rule 'v9'"):
        W.load_config(path, artifact_root=root)


def test_the_coronary_lift_preflight_refuses_by_name_and_only_when_configured(
    tmp_path, monkeypatch
):
    from cardioforger.components.ct_mesh import lift_preflight

    assert W.check_coronary_lift_preflight({"heart": {"resolved": "h"}}, tmp_path, "9") is None
    record = {
        "pass": False,
        "status": "rejected",
        "worst_segment": "rca.1",
        "worst_clearance_mm": 0.0026,
        "failing_segments": [],
        "samples_inside_myocardium": 0,
        "local_repair_steps": 2,
        "heart_scale": 1.0,
        "build_recorded_heart_scale": 0.9,
        "frame": {"reference_minus_ct_frame_mm": {"mean": 4.2, "p95": 9.9, "max": 16.3}},
        "seconds_total": 35.0,
        "fallback": {
            "replaced_verdict": {"crossings": [[["left_branch_3.2", "left_branch_20.1"], 0.2908]]},
            "used_rule": None,
        },
    }
    seen = {}

    def preflight(case, beat_run, heart, trees, output, reuse_from=()):
        seen.update(case=case, beat_run=Path(beat_run), heart=heart, trees=trees, output=output)
        return record

    monkeypatch.setattr(lift_preflight, "preflight", preflight)
    config = {"heart": {"resolved": "/h/heart.npz"}, "coronary_lift_preflight": {"trees": "/t"}}
    with pytest.raises(W.WholeModelError) as refused:
        W.check_coronary_lift_preflight(config, tmp_path, "9")
    text = str(refused.value)
    assert text.startswith("coronary_lift_preflight: ")
    assert "left_branch_3.2/left_branch_20.1 0.2908 mm" in text and "rca.1" in text
    assert "at heart scale 1.0 (the build recorded 0.9" in text
    assert seen["trees"] == "/t" and seen["heart"] == "/h/heart.npz"
    assert seen["output"] == tmp_path / "lift-preflight" and seen["beat_run"] == tmp_path
    record["pass"] = True
    summary = W.check_coronary_lift_preflight(config, tmp_path, "9")
    assert summary["pass"] is True and summary["worst_segment"] == "rca.1"
    assert summary["trees"] == "/t"  # the folder the preflight read is in the stage record
