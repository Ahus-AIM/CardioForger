"""Normal/full selection changes only the explicitly adopted diffusion policy."""

import copy

from cardioforger import cli
from cardioforger.core.main_simulation import (
    DEFAULT_PROFILE,
    FIDELITY_PROFILES,
    FULL_ROUNDED_V4,
    _profile,
    plan_main_simulation,
)
from tests.test_main_model import write_model


def test_default_policy_is_explicit_and_previous_profile_is_unchanged():
    previous = _profile(FULL_ROUNDED_V4.with_name("main_simulation_full_rounded_v3.json"))
    current = _profile(FULL_ROUNDED_V4)
    expected = copy.deepcopy(previous)
    expected.update(name=current["name"], description=current["description"])
    expected["run_options"].update(
        {
            "electrical-solver": "conditional_fp32_audited",
            "purkinje-solver": "conditional_fp32_audited",
            "electrical-tolerance": 1e-6,
            "electrical-fp32-refresh": "operator_revision",
        }
    )
    expected["run_flags"].append("allow-electrical-diffusion-policy-change")
    assert current == expected
    assert FIDELITY_PROFILES["full"] == DEFAULT_PROFILE
    assert previous["run_options"]["electrical-solver"] == "conditional_fused_scalar"
    assert "electrical-tolerance" not in previous["run_options"]
    assert "APD90 gates fail" in current["description"]


def test_default_and_reference_commands_parse_with_distinct_policies(tmp_path, monkeypatch):
    data = tmp_path / "main-root5"
    write_model(data, monkeypatch)
    for profile, experimental in (
        (FULL_ROUNDED_V4, True),
        (FULL_ROUNDED_V4.with_name("main_simulation_full_rounded_v3.json"), False),
    ):
        plan = plan_main_simulation(data, tmp_path / profile.stem, profile=profile)
        for command in plan["commands"]:
            seen = {}
            monkeypatch.setattr(
                cli, "simulate", lambda args, seen=seen: seen.setdefault("args", args) and 0
            )
            assert cli.main(command["argv"][3:]) == 0
            args = seen["args"]
            if command["stage"] == "seed":
                assert args.purkinje_solver == "conditional_fused_scalar"
                assert args.electrical_tolerance is None
            elif experimental:
                assert args.electrical_solver == args.purkinje_solver == "conditional_fp32_audited"
                assert args.electrical_tolerance == 1e-6
                assert args.electrical_fp32_refresh == "operator_revision"
                assert args.allow_electrical_diffusion_policy_change
                assert args.ionic_execution == "experimental_rational_fast"
                assert args.shell_aortic_commissural_fusion is None
            else:
                assert args.electrical_solver == args.purkinje_solver == "conditional_fused_scalar"
                assert args.electrical_tolerance is None
                assert not args.allow_electrical_diffusion_policy_change
