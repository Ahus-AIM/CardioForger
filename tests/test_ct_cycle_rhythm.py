"""Cycle length, beat count, declared beat and electrical overlay of the cohort chain (no GPU)."""

import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import (
    beat_realism,
    beat_screen,
    cycle,
    electrical_variant,
    ep,
    variant,
)
from cardioforger.components.ct_mesh import (
    cohort_chain as chain,
)
from cardioforger.components.ct_mesh import (
    cohort_chain_report as report,
)
from cardioforger.components.ct_mesh import (
    cohort_fit_content as content,
)
from cardioforger.components.ct_mesh import (
    whole_model as W,
)

SETTINGS = """<Materials>
<Mat_30><Land17><cycleLength>0.8</cycleLength><Tref>440</Tref></Land17></Mat_30>
<Mat_31><Land17><cycleLength>0.8</cycleLength><Tref>400</Tref></Land17></Mat_31>
<Mat_32><Land17><cycleLength>0.8</cycleLength><Tref>160</Tref></Land17></Mat_32>
<Mat_33><Land17><cycleLength>0.8</cycleLength><Tref>220</Tref></Land17></Mat_33>
</Materials>
<Plugins><Circulation><Circs><Circ_1>
<SteadyStateCheck><Active>true</Active><Period>0.8</Period><Threshold>1.0</Threshold></SteadyStateCheck>
<CircParameters><SysPerResist>0.60</SysPerResist></CircParameters>
</Circ_1></Circs></Circulation></Plugins>
"""


def overlay(**sections):
    return {"schema": "ct-variant-v1", "name": "t", **sections}


# ---------------------------------------------------------------------------- the period


def test_the_default_cycle_reproduces_every_constant_of_the_one_beat_test():
    assert cycle.DEFAULT_CYCLE_S == 0.8 and chain.BEATS == 1
    assert cycle.beat_steps(1) == 1050  # one beat and the 250 ms trailing window
    assert cycle.replay_window_ms(1) == (0, 798)
    assert cycle.fit_route_arguments() == (
        "--time-s", "0.252", "--sweep-relative", ".25", ".55", ".04",
    )  # fmt: skip
    assert beat_screen.fit_route() == (
        "--time-s", "0.252", "--initial-pose", "landmarks",
        "--sweep-relative", ".25", ".55", ".04", "--positions", "ct_mr",
    )  # fmt: skip
    assert cycle.dense_times() == list(np.arange(0.002, 0.8001, 0.002))
    assert cycle.cine_phase_duration_s() == 0.0399 and cycle.cine_fixed_until_s() == 0.55
    assert cycle.ep_rules() == ep.EPRules()
    assert cycle.beat_tag() == "one-beat" and cycle.beat_note() == "Beat 1 from rest"


def test_more_beats_and_other_cycles_move_the_steps_windows_and_fit_frame():
    assert cycle.beat_steps(3) == 2650 and cycle.beat_steps(2, 0.6) == 1450
    assert cycle.replay_window_ms(3) == (1600, 798) and cycle.replay_window_ms(2, 0.6) == (600, 598)
    assert cycle.beat_start_s(3, 0.6) == pytest.approx(1.2)
    # source frame 0.252 s into the beat, sweep of the beat from its first frame
    assert cycle.fit_route_arguments(3, 0.8) == (
        "--time-s", "1.852", "--sweep-relative", ".25", ".55", ".04",
    )  # fmt: skip
    assert cycle.fit_route_arguments(1, 0.6)[1:] == (
        "0.252",
        "--sweep-relative",
        ".25",
        ".35",
        ".04",
    )
    assert cycle.fit_route_arguments(1, 1.0)[-2] == ".75"
    assert cycle.dense_times(2, 0.6)[0] == pytest.approx(0.602)
    assert (
        cycle.dense_times(2, 0.6)[-1] == pytest.approx(1.2)
        and len(cycle.dense_times(2, 0.6)) == 300
    )
    assert cycle.cine_phase_duration_s(0.6) == 0.0299 and cycle.cine_phase_duration_s(1.0) == 0.0499
    assert cycle.cine_fixed_until_s(0.6) == pytest.approx(0.4122)  # 0.55 x 0.0299 / 0.0399
    assert cycle.beat_tag(2, 3) == "beat2-of-3"
    assert "after 1 beat from rest" in cycle.beat_note(2, 3, 0.8)


@pytest.mark.parametrize("value", [0.3, 2.5, 0.8005, float("nan"), "x", True, None])
def test_a_cycle_length_outside_the_windows_or_off_the_record_grid_is_refused(value):
    with pytest.raises(cycle.CycleError, match="CycleLength"):
        cycle.validate(value)


def test_the_declared_beat_defaults_to_the_last_and_must_be_one_of_the_beats_run():
    assert cycle.declared_beat(None, 3) == 3 and cycle.declared_beat(1, 3) == 1
    for beat in (0, 4, 1.5):
        with pytest.raises(cycle.CycleError, match="BeatNumber"):
            cycle.declared_beat(beat, 3)
    with pytest.raises(cycle.CycleError, match="BeatCount"):
        cycle.declared_beat(None, 0)


def test_the_electrical_rules_take_the_cycle_in_the_sinus_and_the_his_rows_only():
    rules, base = cycle.ep_rules(0.6), ep.EPRules()
    assert rules.sinus_row == (80.0, 0.6, 0.003, 0.0)
    assert rules.ventricular_placeholder_row == (-80.0, 0.6, 0.003, 0.16)
    assert {k: v for k, v in vars(rules).items() if "row" not in k} == {
        k: v for k, v in vars(base).items() if "row" not in k
    }


# ---------------------------------------------------------------------------- the whole model


def test_the_beats_configuration_names_its_cycle_and_count_and_refuses_inconsistent_steps():
    assert W.beats_cycle({"steps": 2400}) == (0.8, 3)  # the case 250 configurations
    assert W.beats_cycle({"steps": 1050}) == (0.8, 1)
    assert W.beats_cycle({"steps": 1450, "count": 2, "cycle_length_s": 0.6}) == (0.6, 2)
    # 0.5 s: rounding the steps would count two beats of one; without a count the steps still give
    # the whole beats they hold
    assert W.beats_cycle({"steps": 750, "cycle_length_s": 0.5}) == (0.5, 1)
    assert W.beats_cycle({"steps": 1450, "cycle_length_s": 0.6}) == (0.6, 2)
    assert W.beats_cycle({"steps": 4000}) == (0.8, 5)
    assert W.beats_cycle({"steps": 750, "count": 1, "cycle_length_s": 0.5}) == (0.5, 1)
    with pytest.raises(W.WholeModelError, match="BeatSteps"):
        W.beats_cycle({"steps": 1050, "count": 2})
    with pytest.raises(cycle.CycleError, match="CycleLength"):
        W.beats_cycle({"steps": 1050, "cycle_length_s": 0.2})


def _metrics(tmp_path, steps):
    rows = [
        {
            "time_s": 0.001 * (i + 1),
            "solver_retry_count": 0,
            "invalid_deformation_cells": 0,
            "mechanical_relative_residual": 1e-9,
            "minimum_jacobian": 0.5,
            "wall_seconds": 0.25,
        }
        for i in range(steps)
    ]
    path = tmp_path / "metrics.json"
    path.write_text(json.dumps({"steps": rows}))
    return path


def test_beat_health_counts_the_beats_of_the_declared_cycle_not_by_rounding_steps(tmp_path):
    path = _metrics(tmp_path, 750)  # one beat of 0.5 s and a trailing window of 250 ms
    health = W.beat_health(path, 750, 0.5, 1)
    assert sorted(health) == ["beat1"] and health["beat1"]["steps"] == 500
    assert sorted(W.beat_health(path, 750, 0.5)) == ["beat1"]  # the steps alone give the same


def test_the_plan_carries_the_cycle_to_the_preparation_and_the_overlay_to_the_beats(tmp_path):
    config = json.loads(W.CONFIG.read_text())
    config.update(case="9", heart={"sha256": "h"}, fat={"sha256": "f"})
    out = tmp_path / "out"
    default = {s["name"]: s for s in W.build_plan(config, out, "cuda:0")}
    assert "--cycle-length-s" not in default["preparation"]["command"]
    assert "--electrical-overlay" not in default["beats"]["command"]
    assert "electrical" not in default["beats"]["options"]
    config["beats"] = {**config["beats"], "steps": 1450, "count": 2, "cycle_length_s": 0.6}
    config["electrical"] = {"ventricular_foci": [{"name": "f"}]}
    plan = {s["name"]: s for s in W.build_plan(config, out, "cuda:0")}
    prep = plan["preparation"]["command"]
    assert prep[prep.index("--cycle-length-s") + 1] == "0.6"
    assert plan["preparation"]["options"]["cycle_length_s"] == 0.6
    beats = plan["beats"]["command"]
    assert beats[beats.index("--electrical-overlay") + 1] == str(out / W.ELECTRICAL_OVERLAY_FILE)
    assert beats[beats.index("--steps") + 1] == "1450"
    assert plan["beats"]["options"]["electrical"] == config["electrical"]  # in the identity
    replay = plan["replay"]["command"]
    assert replay[replay.index("--start-offset-ms") + 1] == "600"
    assert replay[replay.index("--duration-ms") + 1] == "598"


# ---------------------------------------------------------------------------- the chain driver


def _base(tmp_path):
    base = {
        "case": "853",
        "heart": {"path": "/b/heart.npz", "sha256": "h"},
        "fat": {"path": "/b/fat.npz", "sha256": "f"},
        "beats": {"steps": 4000, "checkpoint_every": 200, "circulation": "periodic-lv"},
        "aortic_wall": {"target_share_of_sys_art_compli": 0.654},
        "pad": {"rule": "all-faces-v2"},
    }
    path = tmp_path / "config.json"
    path.write_text(json.dumps(base))
    return path


def test_the_default_beat_configuration_is_unchanged_and_others_name_count_and_cycle(tmp_path):
    path = _base(tmp_path)
    one = chain.beat_config(path, "/i/h.npz", "/i/f.npz", 1050)
    assert one["beats"] == {"steps": 1050, "checkpoint_every": 200, "circulation": "periodic-lv"}
    three = chain.beat_config(path, "/i/h.npz", "/i/f.npz", 2650, beats=3)
    assert three["beats"]["count"] == 3 and "cycle_length_s" not in three["beats"]
    fast = variant.parse(overlay(cycle_length_s=0.6, electrical={"ventricular_foci": FOCI}))
    two = chain.beat_config(path, "/i/h.npz", "/i/f.npz", 1450, variant=fast, beats=2)
    assert two["beats"]["count"] == 2 and two["beats"]["cycle_length_s"] == 0.6
    assert (
        two["electrical"] == fast.electrical and two["variant"]["overlay"]["cycle_length_s"] == 0.6
    )
    with pytest.raises(chain.ChainError, match="BeatSteps"):
        chain.beat_config(path, "/i/h.npz", "/i/f.npz", 1050, variant=fast, beats=2)


def test_the_stage_specs_follow_the_cycle_the_beats_and_the_declared_beat(tmp_path, monkeypatch):
    heart = chain.Heart(tmp_path, "9", tmp_path / "fit", None, "cuda:0", chest="s0011")
    assert heart.beat_steps == 1050 and heart.beat_number == 1
    assert heart.cycle_settings() == {} and heart.stage_settings() == {}  # receipts unchanged
    assert heart.beat_config.name == "whole-model-config-1050.json"
    heart.beats = 3
    assert heart.beat_steps == 2650 and heart.beat_number == 3
    assert heart.cycle_settings() == {"beats": 3, "cycle_length_s": 0.8}
    heart.declared = 2
    assert heart.stage_settings() == {"beats": 3, "cycle_length_s": 0.8, "beat": 2}
    heart.variant = variant.parse(overlay(cycle_length_s=0.6))
    assert heart.cycle_s == 0.6 and heart.beat_steps == 2050


def test_the_replay_and_the_screens_read_the_declared_beat(tmp_path):
    heart = chain.Heart(tmp_path, "9", tmp_path / "fit", None, "cuda:0", chest="s0011")
    heart.beats, heart.declared = 3, 2
    (heart.full_beat).mkdir(parents=True)
    (heart.full_beat / "metrics.json").write_text("{}")
    (heart.run / "full-beat.main-run.json").write_text("{}")
    spec = chain.replay_spec(heart)
    command = [str(x) for x in spec["command"]]
    assert command[command.index("--start-offset-ms") + 1] == "800"
    assert command[command.index("--duration-ms") + 1] == "798"
    assert spec["settings"]["start_offset_ms"] == 800


# ---------------------------------------------------------------------------- the overlay

FOCI = [
    {
        "name": "lv_lateral_focus",
        "chamber": "LV",
        "wall": "free",
        "height": 0.4,
        "angle_deg": 180,
        "radius_mm": 6.0,
        "period_s": 0.4,
        "offset_s": 0.3,
    }
]
LBBB = {
    "branches": {
        n: {"enabled": False} for n in ("lbb", "lbb_anterior", "lbb_posterior", "lbb_septal")
    },
    "distal": {"LV": {"enabled": False}},
}


def test_the_overlay_takes_a_cycle_length_and_an_electrical_section_and_names_them_in_its_hash():
    plain = variant.parse(overlay())
    fast = variant.parse(overlay(cycle_length_s=0.6))
    assert fast.cycle_length_s == 0.6 and plain.cycle_length_s == 0.8
    assert fast.sha256 != plain.sha256
    both = variant.parse(overlay(electrical={"conduction": LBBB, "ventricular_foci": FOCI}))
    assert both.electrical["conduction"] == LBBB
    assert both.sha256 != variant.parse(overlay(electrical={"conduction": LBBB})).sha256
    assert both.record()["overlay"]["electrical"]["ventricular_foci"] == FOCI


@pytest.mark.parametrize(
    "section, match",
    [
        ({"cycle_length_s": 0.2}, "CycleLength"),
        ({"cycle_length_s": 0.8005}, "CycleLength"),
        ({"electrical": {}}, "ElectricalOverlay"),
        ({"electrical": {"sinus": {"period_s": 0.5}}}, "the sinus rate is the overlay"),
        (
            {"electrical": {"conduction": {"branches": {"nope": {"enabled": False}}}}},
            "ElectricalOverlay",
        ),
        ({"electrical": {"ventricular_foci": [{"name": "x"}]}}, "ElectricalOverlay"),
        ({"electrical": {"ventricular_foci": []}}, "ElectricalOverlay"),
        ({"electrical": {"ventricular_foci": [{**FOCI[0], "amplitude": 40}]}}, "negative"),
    ],
)
def test_a_bad_cycle_or_electrical_section_is_a_named_refusal(section, match):
    with pytest.raises(variant.VariantError, match=match):
        variant.parse(overlay(**section))


def test_a_cycle_variant_writes_the_cycle_leaves_into_the_derived_settings(tmp_path):
    template = tmp_path / "t.xml"
    template.write_text(SETTINGS)
    fast = variant.parse(overlay(cycle_length_s=0.6))
    edits = variant.apply_settings(template, fast, tmp_path / "d.xml")["edits"]
    assert sorted(e["key"] for e in edits) == sorted(variant.CYCLE_LEAVES)
    text = (tmp_path / "d.xml").read_text()
    assert text.count("<cycleLength>0.6</cycleLength>") == 4 and "<Period>0.6</Period>" in text
    assert "<SysPerResist>0.60</SysPerResist>" in text  # nothing else changed
    plain = variant.apply_settings(template, variant.parse(overlay()), tmp_path / "e.xml")
    assert plain["edits"] == [] and (tmp_path / "e.xml").read_text() == SETTINGS


def test_the_derived_electrical_copy_never_touches_the_base_files(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    for name in ("manifest.json", "stimulation.npy", "points.npy"):
        (base / name).write_bytes(name.encode())
    electrical_variant._copy_base(base, tmp_path / "copy")
    (tmp_path / "copy" / "manifest.json").write_text("changed")
    (tmp_path / "copy" / "stimulation.npy").write_text("changed")
    assert (base / "manifest.json").read_bytes() == b"manifest.json"
    assert (base / "stimulation.npy").read_bytes() == b"stimulation.npy"
    assert (tmp_path / "copy" / "points.npy").stat().st_ino == (base / "points.npy").stat().st_ino


def test_the_launch_takes_the_derived_electrical_folder_as_its_second_input_path(tmp_path):
    from cardioforger.components.ct_mesh import first_beat

    own = first_beat.case_inputs(tmp_path / "case")
    assert own["electrical"] == (tmp_path / "case").resolve() / "ep/prepared/electrical-main"
    other = first_beat.case_inputs(tmp_path / "case", electrical=tmp_path / "derived")
    assert other["electrical"] == tmp_path / "derived" and other["mapping"] == own["mapping"]


# ---------------------------------------------------------------------------- the reports


def _record(period=0.8, beats=3, cadence=0.002):
    """A synthetic record: LV volume drifts by 10 mL in beat 1 and by 1 mL in later beats."""
    times = np.arange(cadence, beats * period + 0.25 + 1e-9, cadence)
    phase = (times % period) / period
    volume = 100 + 30 * np.sin(2 * np.pi * phase) ** 2 + 0.0
    return times, volume


def test_the_periodicity_step_is_the_lv_volume_from_the_last_frame_of_a_beat_to_its_first():
    times, lv = _record()
    n = len(times)
    circulation = np.zeros((n, 17))
    circulation[:, beat_realism.VOLUME_COLUMN["LV"]] = lv
    circulation[:, beat_realism.VOLUME_COLUMN["RV"]] = lv
    circulation[:, beat_realism.VOLUME_COLUMN["LA"]] = 30
    circulation[:, beat_realism.VOLUME_COLUMN["RA"]] = 30
    circulation[:, beat_realism.VALVE_COLUMN["aortic"]] = np.where(lv > 110, 50.0, 0.0)
    pressures = np.full((n, 4), 20.0)
    for beat in (0, 1):
        found = beat_realism.beat_report(times, circulation, pressures, None, beat)
        row, stroke = found["periodicity"], found["ventricles"]["LV"]["stroke_volume_ml"]
        keep = beat_realism._beat_windows(times) == beat
        assert row["lv_first_frame_ml"] == pytest.approx(lv[keep][0])
        assert row["lv_step_last_to_first_ml"] == pytest.approx(lv[keep][0] - lv[keep][-1])
        assert row["lv_step_over_stroke_volume"] == pytest.approx(
            abs(lv[keep][0] - lv[keep][-1]) / stroke
        )


def test_a_beat_that_the_report_does_not_hold_is_unknown_never_another_beats_numbers():
    document = {"beats": [{"beat": 1, "flags": []}, {"beat": 2, "flags": [{"flag": "x"}]}]}
    assert report.beat_of(document, 2)["flags"] == [{"flag": "x"}]
    assert report.beat_of(document, 3) == {} and report.beat_of(None, 1) == {}


def test_the_per_beat_rows_join_the_solver_health_and_the_realism_report():
    health = {
        "beat1": {
            "steps": 800,
            "retries": 0,
            "min_jacobian": 0.3,
            "sac": {"crossed_area_fraction_max": 0.01},
        },
        "beat2": {"steps": 800, "retries": 1, "min_jacobian": 0.2},
    }
    realism = {
        "beats": [
            {
                "beat": 2,
                "ventricles": {
                    "LV": {
                        "edv_ml": 120.0,
                        "esv_ml": 50.0,
                        "stroke_volume_ml": 70.0,
                        "ejection_fraction": 0.58,
                    },
                    "RV": {"stroke_volume_ml": 65.0},
                },
                "pressures_mmhg": {"lv_peak": 130.0, "rv_peak": 30.0},
                "periodicity": {"lv_step_last_to_first_ml": -3.0},
                "flags": [{"flag": "stroke_volume_mismatch"}],
            }
        ]
    }
    rows = report.per_beat_numbers(health, realism)
    assert [r["beat"] for r in rows] == [1, 2]
    assert rows[0]["lv_edv_ml"] is None and rows[0]["min_det_f"] == 0.3  # beat 1 not reported
    assert rows[1]["lv_peak_mmhg"] == 130.0 and rows[1]["flags"] == ["stroke_volume_mismatch"]
    assert rows[1]["periodicity"]["lv_step_last_to_first_ml"] == -3.0


def test_the_fit_inputs_key_holds_the_declared_beat_and_the_cycle(tmp_path, monkeypatch):
    from cardioforger.anatomy import merged

    monkeypatch.setattr(
        merged,
        "chest_identity",
        lambda chest: {"name": chest, "asset": None, "asset_manifest_sha256": "a"},
    )
    run, replay = tmp_path / "run", tmp_path / "replay"
    (run / "sac/9/launch-prepared/mechanics").mkdir(parents=True)
    (run / "sac/9/launch-prepared/mechanics/case.npz").write_bytes(b"c")
    (run / "full-beat").mkdir()
    (run / "full-beat/beat-manifest.json").write_bytes(b"m")
    replay.mkdir()
    (replay / "metrics.json").write_bytes(b"r")
    template = tmp_path / "t.json"
    template.write_text("{}")
    first = content.inputs_key("9", run, template, beat_screen.fit_route(), "s0011")
    assert first["parts"]["arguments"] == list(beat_screen.fit_route())
    last = content.inputs_key("9", run, template, beat_screen.fit_route(3, 0.8), "s0011")
    assert last["key"] != first["key"] and "1.852" in last["parts"]["arguments"]
    assert (
        content.inputs_key("9", run, template, beat_screen.fit_route(), "s0011")["key"]
        == first["key"]
    )


def test_a_cycle_other_than_the_default_declares_its_cine_clock_in_the_request():
    from cardioforger.components.ct_mesh import cohort_imaging as imaging

    assert imaging.declared_clock(0.8) is None  # the pinned protocol's own clock, nothing declared
    assert imaging.declared_clock(0.6) == 0.0299  # (0.6 - 0.002) / 20
    template = json.loads(imaging.TEMPLATE.read_text())
    pose = {"center_m": [0, 0, 0], "normal": [0, 0, 1], "readout_axis": [1, 0, 0]}
    arguments = {
        "case": "9",
        "view": "a4c",
        "pose": pose,
        "sources": {"run": "/r", "case": "/c", "flow": "/f"},
        "model": "/m",
        "scene": "/s",
        "start_s": 1.602,
        "output": "/o",
        "materials": "/mat",
        "roles": "/roles",
    }
    default = imaging.compose_request(template, **arguments)
    declared = imaging.compose_request(template, phase_duration_s=0.0299, **arguments)
    assert default["jobs"][0]["timing"] == {"start_s": 1.602, "phases": 20}
    assert declared["jobs"][0]["timing"] == {
        "start_s": 1.602,
        "phases": 20,
        "phase_duration_s": 0.0299,
    }
    declared["jobs"][0]["timing"].pop("phase_duration_s")
    assert declared == default  # nothing else of the request changes


def test_the_cohort_table_lists_the_beats_of_a_run_with_several_beats():
    beat = {
        "cycle_length_s": 0.8,
        "beats": [
            {"beat": 1, "lv_peak_mmhg": 147.0, "lv_ejection_fraction": 0.58, "flags": ["a"],
             "periodicity": {"lv_step_last_to_first_ml": 26.7, "lv_step_over_stroke_volume": 0.3}},
            {"beat": 2, "lv_peak_mmhg": 150.0, "periodicity": {}},
        ],
    }  # fmt: skip
    one = {
        "case": "7",
        "line": "x",
        "wall_s_recorded": 0,
        "stages": [{"stage": "beat", "verdict": "complete", "numbers": {}}],
    }
    many = {
        "case": "9",
        "line": "y",
        "wall_s_recorded": 0,
        "stages": [{"stage": "beat", "verdict": "complete", "numbers": beat}],
    }
    assert "Per beat" not in chain.cohort_markdown([one])
    text = chain.cohort_markdown([many])
    assert "| 9 | 0.8 | 1 | 147.0 |" in text and "+26.7 | 30.0 | a |" in text
    assert "| 9 | 0.8 | 2 | 150.0 |" in text


def test_the_overlay_finds_the_preparation_through_the_link_of_a_later_stages_case(tmp_path):
    prep = tmp_path / "preparation/9/ep/prepared"
    for name in ("electrical", "electrical-main", "mechanics"):
        (prep / name).mkdir(parents=True)
    sac = tmp_path / "sac/9/ep/prepared"  # the sac case links electrical-main only
    sac.mkdir(parents=True)
    (sac / "electrical-main").symlink_to(prep / "electrical-main", target_is_directory=True)
    assert electrical_variant.prepared_folder(tmp_path / "sac/9") == prep.resolve()
    (prep / "mechanics").rmdir()
    with pytest.raises(electrical_variant.ElectricalOverlayError, match="no mechanics"):
        electrical_variant.prepared_folder(tmp_path / "sac/9")


def test_the_prepared_manifest_names_a_derived_electrical_file_by_its_path(tmp_path):
    from cardioforger.components.ct_mesh import first_beat

    case = tmp_path / "case"
    derived = tmp_path / "attempt/electrical/electrical-main"
    derived.mkdir(parents=True)
    for name, data in (("manifest.json", b"m"), ("points.npy", b"p")):
        (derived / name).write_bytes(data)
    (case / "launch-prepared/mechanics").mkdir(parents=True)
    (case / "launch-prepared/mapping").mkdir(parents=True)
    for part, names in (("mechanics", ("case.npz",)), ("mapping", ("mapping.npz", "mapping.json"))):
        for name in names:
            (case / "launch-prepared" / part / name).write_bytes(b"x")
    inputs = first_beat.case_inputs(case, prepared_layout=True, electrical=derived)
    path = first_beat.write_prepared_manifest(case, inputs)
    files = json.loads(path.read_text())["files_sha256"]
    assert str(derived / "manifest.json") in files and "launch-prepared/mechanics/case.npz" in files


def test_ventricular_capture_counts_the_cells_that_activate_in_each_beat_and_names_the_misses():
    from cardioforger.components.ct_mesh import ventricular_capture as capture

    left = np.array([True, True, False, False, False, False])
    right = np.array([False, False, True, True, True, True])
    rest, up = -85.0, 20.0
    # frames 0-2 are beat 1, frames 3-5 beat 2, frame 6 is outside every beat
    frames = [
        (0, np.full(6, rest)),
        (1, np.array([up, up, up, up, up, up])),  # beat 1: every ventricular cell fires
        (2, np.full(6, rest)),
        (3, np.full(6, rest)),
        (4, np.array([rest, rest, up, up, up, rest])),  # beat 2: the left never, one right cell not
        (5, np.full(6, rest)),
        (6, np.array([up, up, up, up, up, up])),
        (7, None),  # a frame without voltage is skipped
    ]
    window = np.array([0, 0, 0, 1, 1, 1, -1, -1])
    rows = capture.fractions(frames, window, 2, left, right, 0.0)
    assert [r["beat"] for r in rows] == [1, 2]
    assert rows[0]["LV"]["fraction"] == 1.0 and rows[0]["RV"]["fraction"] == 1.0
    assert rows[1]["LV"] == {"cells": 2, "activated": 0, "fraction": 0.0}
    assert rows[1]["RV"]["activated"] == 3 and rows[1]["RV"]["fraction"] == 0.75
    assert capture.refusals(rows[:1]) == []
    assert capture.refusals(rows) == ["beat 2 LV 0.000, RV 0.750"]
    assert capture.CAPTURE_LIMIT == 0.99


def test_ventricular_capture_splits_the_ventricles_by_the_nearer_cavity_surface():
    from types import SimpleNamespace

    from cardioforger.components.ct_mesh import ventricular_capture as capture

    # two cavities: surface 131 (left) at x = 0, surface 130 (right) at x = 10; four cells
    positions = np.array(
        [[0, 0, 0], [0, 1, 0], [0, 0, 1], [10, 0, 0], [10, 1, 0], [10, 0, 1], [1, 1, 1], [9, 1, 1]],
        float,
    )
    mesh = {
        "cells": np.array([[0, 1, 2, 6], [3, 4, 5, 7], [0, 1, 2, 6]]),
        "cell_labels": np.array([30, 31, 32]),  # the third cell is atrial
        "triangles": np.array([[0, 1, 2], [3, 4, 5]]),
        "surface_ids": np.array([131, 130]),
    }
    record = SimpleNamespace(static=SimpleNamespace(mesh=mesh))
    left, right = capture._chambers(record, positions)
    assert left.tolist() == [True, False, False] and right.tolist() == [False, True, False]
