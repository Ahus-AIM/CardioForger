"""Default stack launch profile (main-root12): one identity, checked inputs."""

import json
from pathlib import Path

import pytest

from cardioforger.core import default_stack, main_model, main_simulation

PROFILE = Path(main_simulation.__file__).with_name("configs") / "main_simulation_full_stack_v1.json"


def test_profile_is_one_named_stack_identity():
    profile = main_simulation._profile(PROFILE)
    assert profile["name"] == "main-full-default-stack-v1"
    assert profile["model"] == default_stack.STACK_MODEL
    options, flags = profile["run_options"], profile["run_flags"]
    assert options["shell-valve-candidate"] == "shell-img-ch4-root5-ec-mvr0-avr0"
    assert options["shell-right-valves"] == default_stack.TOKEN
    assert "shell-left-ring-refit" in flags
    # The ring-template MV (hinge on the ring surface) replaces the reference MV.
    assert "shell-mitral-reference" not in flags
    assert "shell-aortic-geometry" not in options and "shell-valve-placement" not in options
    # Solver policy: the built-in defaults of simulate (core.simulate_defaults), no selector
    # in the profile. v4 (schema 1) states its own settings and keeps them.
    from cardioforger.core.simulate_defaults import EXECUTION_DEFAULTS

    assert profile["schema"] == 2
    assert not set(EXECUTION_DEFAULTS) & (set(options) | set(flags))
    v4 = json.loads(main_simulation.FULL_ROUNDED_V4.read_text())
    assert v4["schema"] == 1
    export = main_simulation.RECORD_DETAIL_OPTIONS["economic"]
    assert options["checkpoint-every"] == 200  # Half the checkpoint writes of v4; no physics.
    # The record is the economic export profile (2 ms, float32).
    assert {k: options[k] for k in export} == export
    # Model parameters and checkpoint forks shared with v4 are unchanged.
    shared = (
        (set(v4["run_options"]) & set(options))
        - set(export)
        - {
            "shell-valve-candidate",
            "checkpoint-every",
        }
    )
    assert {"newmark-mode", "shell-valves", "shell-mitral-modulus-factor"} <= shared
    assert {k: options[k] for k in shared} == {k: v4["run_options"][k] for k in shared}
    assert {f for f in v4["run_flags"] if f not in EXECUTION_DEFAULTS} <= set(flags)
    assert profile["stack"][-1].startswith("contact shell-img-ch4-root5-ec-mvr0-avr0")


def test_stack_requires_the_stack_anatomies(tmp_path):
    for anatomy in (
        main_model.ROOT7_LABELS_ANATOMY,
        main_model.ROOT8_ANATOMY,
        main_model.ROOT9_ANATOMY,
        main_model.ROOT10_ANATOMY,
    ):
        record = {"anatomy": anatomy, "aortic_root_design": main_model.ROOT_DESIGN}
        with pytest.raises(ValueError, match="main-root12"):
            default_stack.resolve_stack_options(tmp_path, record, {})
    with pytest.raises(ValueError, match="main-root12"):
        default_stack.resolve_stack_options(tmp_path, None, {})
    assert default_stack.STACK_ANATOMY == main_model.ROOT12_ANATOMY
    assert default_stack.STACK_ANATOMIES == (main_model.ROOT12_ANATOMY, main_model.ROOT11_ANATOMY)
    assert main_model.ROOT12_ANATOMY == main_model.ROOT11_ANATOMY + "+hand-mesh-v1"
    assert default_stack.ROOT8_ANATOMY.endswith(
        "+pulmonary-annulus-v1+gv1-pulmonary-trunk-v1+tissue-labels-v1"
    )


def test_default_path_does_not_need_the_experimental_allowance(tmp_path, monkeypatch):
    monkeypatch.setattr(main_model, "_root6_definition_check", lambda data, record: {})
    monkeypatch.setattr(default_stack, "ring_identity", lambda data: {"directory": "ring"})
    record = {"anatomy": main_model.ROOT12_ANATOMY, "aortic_root_design": main_model.ROOT_DESIGN}
    resolved, _ = default_stack.resolve_stack_options(
        tmp_path, record, {"shell-right-valves": default_stack.TOKEN}
    )
    assert resolved == {"shell-right-valves": "ring"}
    assert default_stack.EXPERIMENTAL_CLEARANCE_ANATOMY not in default_stack.STACK_ANATOMIES
    # the experimental data of earlier rims runs must keep saying what it is
    experimental = {
        "anatomy": default_stack.EXPERIMENTAL_CLEARANCE_ANATOMY,
        "aortic_root_design": main_model.ROOT_DESIGN,
    }
    with pytest.raises(ValueError, match="unqualified"):
        default_stack.resolve_stack_options(tmp_path, experimental, {})
