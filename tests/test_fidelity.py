"""Fidelity presets, fast spin-up and the EP rest fork."""

import json
import math

import numpy as np
import pytest
import torch
from beat_record_support import write_run as write_saved_state

from cardioforger import cli
from cardioforger.core.checkpoint import check_electrical_rest
from cardioforger.core.fidelity import plan_fidelity, spin_up_drift
from cardioforger.core.main_simulation import (
    DEFAULT_PROFILE,
    FIDELITY_PROFILES,
    FULL_ROUNDED_V4,
    _profile,
    plan_main_simulation,
)
from cardioforger.electrical.av_node import initial_state
from tests.test_experimental_execution_profile import EXECUTION_FLAGS, EXECUTION_OPTIONS
from tests.test_main_model import write_model
from tests.test_main_simulation import coarse_companion, option


@pytest.fixture
def model(tmp_path, monkeypatch):
    data, coarse = tmp_path / "main", tmp_path / "coarse"
    write_model(data, monkeypatch)
    coarse_companion(data, coarse)
    monkeypatch.setitem(FIDELITY_PROFILES, "full", FULL_ROUNDED_V4)
    return data, coarse


def parsed(argv, monkeypatch):
    seen = {}
    monkeypatch.setattr(cli, "simulate", lambda args: seen.setdefault("args", args) and 0)
    cli.main(argv[3:])
    return seen["args"]


def test_profiles_are_valid_and_default_is_rounded_unified():
    assert DEFAULT_PROFILE.name == "main_simulation_full_stack_v1.json"
    assert FIDELITY_PROFILES["full"] == DEFAULT_PROFILE
    full, fast = (_profile(path) for path in (FULL_ROUNDED_V4, FIDELITY_PROFILES["fast"]))
    assert (full["fidelity"], full["electrical"]) == ("full", "fine")
    assert (fast["fidelity"], fast["electrical"]) == ("fast", "coarse")
    assert full["run_options"]["export-every"] == 1
    assert full["run_options"]["shell-valve-frame-every-ms"] == 1
    assert fast["run_options"]["export-every"] == 10
    assert "replay" not in fast and full["replay"]["options"]["leaflet-treatment"] == "penalty"
    # The full profile additionally selects the user-authorized diffusion policy.
    for key in ("electrical-solver", "purkinje-solver"):
        assert full["run_options"][key] == "conditional_fp32_audited"
        full["run_options"][key] = fast["run_options"][key]
    assert full["run_options"].pop("electrical-tolerance") == 1e-6
    assert full["run_options"].pop("electrical-fp32-refresh") == "operator_revision"
    full["run_flags"].remove("allow-electrical-diffusion-policy-change")
    # Native physical controls remain common; full uses the approved acceleration.
    for key, value in EXECUTION_OPTIONS.items():
        assert full["run_options"].pop(key) == value
    for flag in EXECUTION_FLAGS:
        full["run_flags"].remove(flag)
    for key in ("export-every", "shell-valve-frame-every-ms"):
        full["run_options"].pop(key), fast["run_options"].pop(key)
    full["run_options"].pop("voltage-frames-every-ms")
    assert full["run_options"] == fast["run_options"]
    assert full["run_flags"] == fast["run_flags"]


def test_every_preset_flag_exists_on_simulate(model, tmp_path, monkeypatch):
    data, coarse = model
    for fidelity in ("full", "fast"):
        plan = plan_main_simulation(
            data,
            tmp_path / fidelity,
            profile=FIDELITY_PROFILES[fidelity],
            coarse_ep=coarse if fidelity == "fast" else None,
        )
        for command in plan["commands"]:
            args = parsed(command["argv"], monkeypatch)
        assert args.shell_valve_candidate == "shell-img-ch4-root5"
        assert args.shell_valves_replace_reduced_gates and args.coarse_joint_newton
        assert args.purkinje_solver == (
            "conditional_fp32_audited" if fidelity == "full" else "conditional_fused_scalar"
        )
        assert args.purkinje_iterations == 32 and args.electrical_iterations == 32
        assert args.export_every == (1 if fidelity == "full" else 10)


def test_replay_flags_exist(model, tmp_path, monkeypatch):
    data, coarse = model
    plan = plan_fidelity(data, tmp_path / "out", spin_up_beats=2, image_beat=True, coarse_ep=coarse)
    replay = plan["stages"][-1]
    seen = {}
    monkeypatch.setattr(
        "cardioforger.flow.connected_flow_replay.run",
        lambda args: seen.setdefault("args", args) and 0,
    )
    cli.main(replay["argv"][3:])
    args = seen["args"]
    assert (args.leaflet_treatment, args.leaflet_penalty_scale) == ("penalty", 6)
    assert (args.field_dtype, args.field_interval_ms, args.spacing_mm) == ("float16", 2, 1.5)
    assert (args.leaflet_domain_policy, args.leaflet_domain_preflight_every_ms) == ("park", 20)
    assert args.heart == "both"


def test_spin_up_switches_at_the_beat_boundary_with_an_ep_rest_fork(model, tmp_path):
    data, coarse = model
    plan = plan_fidelity(data, tmp_path / "out", spin_up_beats=2, image_beat=True, coarse_ep=coarse)
    spin, image, replay = plan["stages"]
    seed, fast = spin["plan"]["commands"]
    # Seed (2 steps) + run ends exactly at 2 beats, before the sinus stimulus.
    assert int(option(seed["argv"], "steps")) + int(option(fast["argv"], "steps")) == 1600
    assert option(fast["argv"], "electrical") == str(coarse / "electrical")
    (full,) = image["plan"]["commands"]
    assert option(full["argv"], "resume") == str(tmp_path / "out/spin-up/checkpoint.pt")
    assert "--electrical-rest-fork" in full["argv"]
    assert "--initialize-coarse-flow" not in full["argv"]
    assert option(full["argv"], "steps") == "800"
    assert option(full["argv"], "electrical") == str(data / "prepared/electrical-main")
    assert option(replay["argv"], "source") == str(tmp_path / "out/image-beat")
    assert plan["switch"]["time_s"] == 1.6


def test_fast_needs_the_coarse_companion_and_full_refuses_it(model, tmp_path):
    data, coarse = model
    with pytest.raises(ValueError, match="coarse EP companion"):
        plan_fidelity(data, tmp_path / "a", fidelity="fast", steps=10)
    with pytest.raises(ValueError, match="coarse EP"):
        plan_fidelity(data, tmp_path / "b", spin_up_beats=1, image_beat=True)
    with pytest.raises(ValueError, match="runs fine EP"):
        plan_main_simulation(
            data, tmp_path / "c", profile=FIDELITY_PROFILES["full"], coarse_ep=coarse
        )
    fast = plan_fidelity(data, tmp_path / "d", fidelity="fast", steps=10, coarse_ep=coarse)
    assert [stage["stage"] for stage in fast["stages"]] == ["fast"]


def resting(voltage=-0.085, av=None, cable=-0.085):
    av = initial_state() if av is None else av
    return {
        "time_s": 1.6,
        "electrical": {
            "voltage": torch.full((5,), voltage, dtype=torch.float64),
            "conduction": {
                "voltage": torch.full((3,), cable, dtype=torch.float64),
                "av_node": {"state": torch.as_tensor(av)},
            },
        },
    }


def test_rest_check_refuses_active_tissue_cables_or_pending_his_pulse():
    report = check_electrical_rest(resting())
    assert report["tissue_max_voltage_v"] == pytest.approx(-0.085)
    with pytest.raises(ValueError, match="not at rest"):
        check_electrical_rest(resting(voltage=0.01))
    with pytest.raises(ValueError, match="not at rest"):
        check_electrical_rest(resting(cable=-0.03))
    pending = initial_state()
    pending[5] = 1.65
    with pytest.raises(ValueError, match="pending His"):
        check_electrical_rest(resting(av=pending))
    finished = initial_state()
    finished[7] = 0.97
    assert check_electrical_rest(resting(av=finished))["av_node_pulse_end_s"] == 0.97
    assert math.isinf(initial_state()[5])


def write_run(run, beats, lv_shift=0.0):
    run.mkdir()
    rows, steps = [], []
    for step in range(1, int(beats * 800) + 1):
        t = step / 1000
        phase = 2 * math.pi * (step % 800) / 800
        beat = (step - 1) // 800
        lv = 120 + 50 * math.cos(phase) + lv_shift * beat
        pressure = [60 - 50 * math.cos(phase), 5, 20, 8]
        rows.append({"time_s": t, "pressure_mmhg_lv_ra_rv_la": pressure})
        if step % 10 == 0:
            circulation = np.zeros(17)
            circulation[[0, 3, 4, 7]] = (lv, 60, 110, 70)
            steps.append({"time_s": t, "position": np.zeros((1, 3)), "circulation": circulation})
    write_saved_state(run, steps)
    (run / "metrics.json").write_text(json.dumps({"steps": rows}))


def test_periodic_spin_up_passes_and_drifting_volume_fails(tmp_path):
    write_run(tmp_path / "periodic", 2)
    drift = spin_up_drift(tmp_path / "periodic", beat_s=0.8, beats=2)
    assert drift["passed"] and drift["compared_beats"] == [1, 2]
    assert drift["max_abs"]["lv_rv_edv_esv_ml"] < 1e-9
    write_run(tmp_path / "drift", 2, lv_shift=2.0)
    drift = spin_up_drift(tmp_path / "drift", beat_s=0.8, beats=2)
    assert not drift["passed"]
    assert drift["delta"]["LV"]["max_volume_ml"] == pytest.approx(2.0)


def test_replacement_profiles_change_the_shell_candidate_and_replay_without_code(model, tmp_path):
    data, coarse = model
    full = json.loads(FIDELITY_PROFILES["full"].read_text())
    full["name"] = "fidelity-full-test"
    full["run_options"]["shell-valve-candidate"] = "shell-phys-sc"
    full["replay"]["options"]["spacing-mm"] = 2.0
    path = tmp_path / "full.json"
    path.write_text(json.dumps(full))
    plan = plan_fidelity(
        data,
        tmp_path / "out",
        spin_up_beats=1,
        image_beat=True,
        coarse_ep=coarse,
        profiles={"full": path},
    )
    spin, image, replay = plan["stages"]
    assert option(image["plan"]["commands"][0]["argv"], "shell-valve-candidate") == "shell-phys-sc"
    assert (
        option(spin["plan"]["commands"][-1]["argv"], "shell-valve-candidate")
        == "shell-img-ch4-root5"
    )
    assert option(replay["argv"], "spacing-mm") == "2.0"
    assert plan["profiles"]["full"] == str(path)
    with pytest.raises(ValueError, match="must declare fidelity fast"):
        plan_fidelity(
            data,
            tmp_path / "x",
            fidelity="fast",
            steps=10,
            coarse_ep=coarse,
            profiles={"fast": path},
        )


def test_saved_spin_up_state_replaces_the_fast_beats(model, tmp_path):
    data, coarse = model
    state = tmp_path / "standard"
    state.mkdir()
    (state / "spin-up-state.json").write_text(
        json.dumps({"schema": 1, "data": str(data), "time_s": 12.8, "beats": 16})
    )
    plan = plan_fidelity(data, tmp_path / "out", image_beat=True, spin_up_state=state)
    image, _replay = plan["stages"]
    (full,) = image["plan"]["commands"]
    assert option(full["argv"], "resume") == str(state.resolve() / "checkpoint.pt")
    assert "--electrical-rest-fork" in full["argv"] and option(full["argv"], "steps") == "800"
    assert plan["switch"]["time_s"] == 12.8
    with pytest.raises(ValueError, match="no --spin-up-beats"):
        plan_fidelity(
            data,
            tmp_path / "x",
            image_beat=True,
            spin_up_beats=2,
            coarse_ep=coarse,
            spin_up_state=state,
        )


def test_default_launch_is_heart_plus_replay_and_heart_is_explicit(model, tmp_path):
    data, _ = model
    plan = plan_fidelity(data, tmp_path / "out", steps=800)
    assert [s["stage"] for s in plan["stages"]] == ["full", "replay"]
    heart = plan_fidelity(data, tmp_path / "heart", steps=800, fidelity="heart")
    assert [s["stage"] for s in heart["stages"]] == ["full"]
    assert heart["fidelity"] == "full"
    with pytest.raises(ValueError, match="full, fast or heart"):
        plan_fidelity(data, tmp_path / "x", steps=8, fidelity="both")


def test_a_replay_shorter_than_its_start_is_refused_before_the_heart_runs(model, tmp_path):
    # The economic record's first replayed instant is its first export (2 ms): --steps 2 would run
    # the heart stage and then fail in the replay with duration 0.
    data, _ = model
    with pytest.raises(ValueError, match="--steps >= 4"):
        plan_fidelity(data, tmp_path / "a", steps=2, replay_start_ms=2.0)
    plan = plan_fidelity(data, tmp_path / "b", steps=4, replay_start_ms=2.0)
    assert option(plan["stages"][-1]["argv"], "duration-ms") == "2"
    heart = plan_fidelity(data, tmp_path / "c", steps=2, replay_start_ms=2.0, fidelity="heart")
    assert [s["stage"] for s in heart["stages"]] == ["full"]


def test_resume_with_rest_fork_continues_a_checkpoint(model, tmp_path):
    data, _ = model
    checkpoint = tmp_path / "source/checkpoint.pt"
    plan = plan_fidelity(
        data, tmp_path / "out", steps=800, resume=checkpoint, electrical_rest_fork=True
    )
    (heart,) = plan["stages"][0]["plan"]["commands"]
    assert option(heart["argv"], "resume") == str(checkpoint)
    assert "--electrical-rest-fork" in heart["argv"]
    assert plan["stages"][-1]["stage"] == "replay"
    with pytest.raises(ValueError, match="--resume"):
        plan_fidelity(data, tmp_path / "o2", steps=8, electrical_rest_fork=True)
    with pytest.raises(ValueError, match="replaces the spin-up"):
        plan_fidelity(data, tmp_path / "o3", image_beat=True, resume=checkpoint)


def test_numerical_experiment_overrides_heart_and_replay_profiles(model, tmp_path):
    data, _ = model
    config = tmp_path / "numerics.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "groups": {"electrical": {"acceptance_relative": 2e-7}, "flow": {"relative": 2e-5}},
            }
        )
    )
    baseline = plan_fidelity(data, tmp_path / "run", fidelity="full", steps=5)
    changed = plan_fidelity(
        data, tmp_path / "run", fidelity="full", steps=5, numerics_config=config
    )
    original_heart, original_replay = baseline["stages"]
    heart, replay = changed["stages"]
    assert heart["plan"]["commands"][0] == original_heart["plan"]["commands"][0]
    coupled = heart["plan"]["commands"][-1]["argv"]
    assert option(coupled, "electrical-tolerance") == "2e-07"
    assert "--allow-numerical-policy-change" in coupled
    assert option(replay["argv"], "boundary-rtol") == "2e-05"
    assert "--numerics-config" not in original_replay["argv"]
