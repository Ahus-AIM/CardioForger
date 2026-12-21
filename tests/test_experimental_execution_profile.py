"""Ionic default retains the healthy full-model controls and reference profiles."""

import copy

from cardioforger import cli
from cardioforger.core.main_simulation import (
    DEFAULT_PROFILE,
    FIDELITY_PROFILES,
    _profile,
    plan_main_simulation,
)
from tests.test_main_model import write_model

PROFILE = DEFAULT_PROFILE.with_name("main_simulation_full_rounded_v3.json")
REFERENCE_PROFILE = DEFAULT_PROFILE.with_name("main_simulation_full_rounded_v1.json")
EXPERIMENTAL_PROFILE = DEFAULT_PROFILE.with_name(
    "main_simulation_full_rounded_execution_experimental_v1.json"
)
EXECUTION_OPTIONS = {
    "shell-aortic-wall-execution": "static_closest_cached",
    "shell-aortic-force-execution": "hybrid_fast",
    "ionic-execution": "experimental_rational_fast",
    "frame-write-execution": "threaded",
    "checkpoint-hash-execution": "background",
}
EXECUTION_FLAGS = ("shell-valve-overlap-ep", "coarse-allow-converged-seed")


def test_combined_profile_retains_physics_and_frozen_execution_reference():
    assert DEFAULT_PROFILE.name == "main_simulation_full_stack_v1.json"
    assert FIDELITY_PROFILES["full"] == DEFAULT_PROFILE
    assert FIDELITY_PROFILES["fast"].name == "main_simulation_fast_rounded_v1.json"
    reference, candidate = _profile(REFERENCE_PROFILE), _profile(PROFILE)
    frozen = _profile(EXPERIMENTAL_PROFILE)
    previous = _profile(DEFAULT_PROFILE.with_name("main_simulation_full_rounded_v2.json"))
    assert previous["run_options"] == frozen["run_options"]
    assert previous["run_options"]["ionic-execution"] == "experimental_voltage_rates_masked"
    expected = copy.deepcopy(previous)
    expected["run_options"]["ionic-execution"] = "experimental_rational_fast"
    expected["name"] = candidate["name"]
    expected["description"] = candidate["description"]
    assert candidate == expected
    assert candidate["run_flags"] == frozen["run_flags"]
    assert candidate["fidelity"] == "full" and candidate["electrical"] == "fine"
    assert candidate["model"] == reference["model"] == "rounded-av-v1"
    assert candidate["seed_options"] == reference["seed_options"]
    assert candidate["replay"] == reference["replay"]
    assert candidate["run_options"]["export-every"] == 1
    assert candidate["run_options"]["shell-valve-frame-every-ms"] == 1
    assert candidate["run_options"]["voltage-frames-every-ms"] == 1
    assert "partial qualification" in candidate["description"]
    assert "pressure-equivalence gate has failed" in candidate["description"]
    assert "User-approved accelerated default" in candidate["description"]
    original_candidate = copy.deepcopy(candidate)
    for key, value in EXECUTION_OPTIONS.items():
        assert candidate["run_options"].pop(key) == value
    for flag in EXECUTION_FLAGS:
        candidate["run_flags"].remove(flag)
    for key in ("name", "description"):
        candidate[key] = reference[key]
    assert candidate == reference
    assert "shell-aortic-commissural-fusion" not in original_candidate["run_options"]
    assert "shell-aortic-commissural-fusion" not in original_candidate["run_flags"]


def test_default_parses_as_healthy_fine_ep_and_keeps_reference_selectable(tmp_path, monkeypatch):
    data = tmp_path / "main-root5"
    write_model(data, monkeypatch)
    plans = {
        "reference": plan_main_simulation(
            data, tmp_path / "reference", steps=4, profile=REFERENCE_PROFILE
        ),
        "experimental": plan_main_simulation(data, tmp_path / "default", steps=4, profile=PROFILE),
    }
    assert plans["experimental"]["model"] == plans["reference"]["model"]
    assert plans["experimental"]["prepared_model"] == plans["reference"]["prepared_model"]
    coupled = {}
    for label, plan in plans.items():
        for command in plan["commands"]:
            seen = {}
            monkeypatch.setattr(
                cli, "simulate", lambda args, seen=seen: seen.setdefault("args", args) and 0
            )
            assert cli.main(command["argv"][3:]) == 0
            args = seen["args"]
            assert args.shell_aortic_commissural_fusion is None
            assert args.electrical_timestep_us == 10
            if command["stage"] == "coupled":
                coupled[label] = args
    original, candidate = coupled["reference"], coupled["experimental"]
    assert candidate.electrical == original.electrical == data / "prepared/electrical-main"
    for key in (
        "electrical_iterations",
        "purkinje_iterations",
        "linear_iterations",
        "newton_iterations",
        "coupling_iterations",
        "shell_aortic_graph_dtype",
        "shell_aortic_steps_per_replay",
        "shell_aortic_wall_candidates",
        "export_every",
        "shell_valve_frame_every_ms",
        "voltage_frames_every_ms",
    ):
        assert getattr(candidate, key) == getattr(original, key)
    for key, value in EXECUTION_OPTIONS.items():
        assert getattr(candidate, key.replace("-", "_")) == value
    for flag in EXECUTION_FLAGS:
        assert getattr(candidate, flag.replace("-", "_")) is True
        assert getattr(original, flag.replace("-", "_")) is False
    assert original.shell_aortic_wall_execution == "reference"
    assert original.shell_aortic_force_execution == "reference"
    assert original.ionic_execution == "specialized_scheduled"
    assert original.frame_write_execution == "synchronous"
    assert original.checkpoint_hash_execution == "synchronous"
