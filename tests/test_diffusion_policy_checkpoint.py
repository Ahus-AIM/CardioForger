"""Explicit arithmetic forks preserve accepted histories and reject unrelated changes."""

from types import SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.electrical.av_node import AVNode
from cardioforger.electrical.diffusion_policy import KEY, SOLVER
from cardioforger.electrical.purkinje import PurkinjeNetwork


def heart(*, fp32=False, fill=None):
    value = fake_heart(fill=fill)
    ep = value.electrical
    ep.diffusion_solver = SOLVER if fp32 else "conditional_fused_scalar"
    ep.rtol, ep.cg_iterations = 1e-10, 32
    ep._conditional_diffusion = object()
    cable = PurkinjeNetwork.__new__(PurkinjeNetwork)
    cable.device = torch.device("cpu")
    cable.metadata = {"network_sha256": "same-network"}
    cable.diffusion_solver = ep.diffusion_solver
    cable.rtol, cable.cg_iterations = 1e-12, 32
    cable._conditional_diffusion = object()
    cable.voltage = torch.full((3,), -0.08 if fill is None else fill)
    cable.population = SimpleNamespace(state=torch.full((4, 3), 0.2 if fill is None else fill))
    cable.last_activation_s = torch.tensor([0.1, 0.2, 0.3])
    cable.av_node = AVNode.__new__(AVNode)
    cable.av_node.device = torch.device("cpu")
    cable.av_node.metadata = {"sensor_sha256": "same-sensor"}
    cable.av_node.state = torch.arange(17, dtype=torch.float64)
    if fill is not None:
        cable.av_node.state.fill_(fill)
    ep.conduction = cable
    return value


def assert_histories(target, source, restored, accepted):
    for key in ("voltage", "stretch"):
        assert torch.equal(getattr(target.electrical, key), getattr(source.electrical, key))
    for (_, a), (_, b) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        assert torch.equal(a.state, b.state)
    assert torch.equal(target.electrical.conduction.voltage, source.electrical.conduction.voltage)
    assert torch.equal(
        target.electrical.conduction.population.state, source.electrical.conduction.population.state
    )
    assert torch.equal(
        target.electrical.conduction.last_activation_s,
        source.electrical.conduction.last_activation_s,
    )
    assert torch.equal(
        target.electrical.conduction.av_node.state, source.electrical.conduction.av_node.state
    )
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert target.electrical.steps == source.electrical.steps
    assert target.electrical.requested_steps == source.electrical.requested_steps
    for key in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, key), getattr(accepted.mechanics, key))
    for key in ("circulation", "pressure_mmhg"):
        assert torch.equal(getattr(restored, key), getattr(accepted, key))
    assert torch.equal(restored.activation.values, accepted.activation.values)
    assert restored.time_s == accepted.time_s


@pytest.mark.parametrize("fp32", [False, True])
def test_same_policy_roundtrip_and_refresh_cache_exclusion(tmp_path, fp32):
    source, target = heart(fp32=fp32), heart(fp32=fp32, fill=-999)
    initial = configuration_identity(source)
    assert (KEY in initial) == fp32
    source.electrical.operator_revision = 123
    source.electrical.diffusion_refresh = "operator_revision"
    target.electrical.diffusion_refresh = "every_solve"
    assert configuration_identity(source) == initial
    path = tmp_path / "source.pt"
    accepted = accepted_state()
    save_checkpoint(path, source, accepted)
    restored = load_checkpoint(path, target)
    assert_histories(target, source, restored, accepted)
    assert target.run_id == source.run_id
    assert not hasattr(target, "timestep_fork_provenance")


@pytest.mark.parametrize("source_fp32", [False, True])
def test_policy_change_requires_flag_and_preserves_all_histories(tmp_path, source_fp32):
    source, target = heart(fp32=source_fp32), heart(fp32=not source_fp32, fill=-999)
    path = tmp_path / "source.pt"
    accepted = accepted_state()
    save_checkpoint(path, source, accepted)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="diffusion policy differs"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, before)
    assert target.calcium_updates == []
    restored = load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
    assert_histories(target, source, restored, accepted)
    assert target.run_id != source.run_id and target.jacobian is None
    assert target.electrical._conditional_diffusion is None
    assert target.electrical.conduction._conditional_diffusion is None
    provenance = target.timestep_fork_provenance
    assert provenance["change_kind"] == "numerical_policy"
    assert provenance["source_electrical_diffusion_policy"] == configuration_identity(source).get(
        KEY
    )
    assert provenance["electrical_diffusion_policy"] == configuration_identity(target).get(KEY)
    assert provenance["scientific_histories_and_native_clocks_preserved"]
    assert provenance["source_configuration_sha256"] != provenance["target_configuration_sha256"]
    again = tmp_path / "fork.pt"
    save_checkpoint(again, target, restored)
    next_target = heart(fp32=not source_fp32, fill=-888)
    load_checkpoint(again, next_target)
    assert next_target.timestep_fork_provenance == provenance
    assert next_target.run_id == target.run_id


def test_flag_cannot_authorize_unrelated_settings_change(tmp_path):
    source, target = heart(), heart(fp32=True, fill=-999)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    target.runtime_settings_sha256 = "unrelated"
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="runtime settings"):
        load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
    assert torch.equal(target.electrical.voltage, before)
    assert target.calcium_updates == []


@pytest.mark.parametrize("malformed", [None, {}, "fp32", {"schema": 1, "operators": {}}])
def test_malformed_explicit_policy_rejected_even_with_fork_flag(tmp_path, malformed):
    source, target = heart(), heart(fp32=True, fill=-999)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    payload = torch.load(path, weights_only=True)
    payload["configuration"][KEY] = malformed
    torch.save(payload, path)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="diffusion"):
        load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
    assert torch.equal(target.electrical.voltage, before)


def test_residual_limit_change_is_explicit_and_preserved_in_provenance(tmp_path):
    source, target = heart(fp32=True), heart(fp32=True, fill=-999)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    payload = torch.load(path, weights_only=True)
    payload["configuration"][KEY]["operators"]["tissue"]["true_audit_rtol"] = 1e-5
    torch.save(payload, path)
    with pytest.raises(ValueError, match="diffusion policy differs"):
        load_checkpoint(path, target)
    load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
    assert (
        target.timestep_fork_provenance["source_electrical_diffusion_policy"]["operators"][
            "tissue"
        ]["true_audit_rtol"]
        == 1e-5
    )


def test_fp32_policy_identity_uses_resolved_runtime_limits(tmp_path):
    import json

    from cardioforger.core.numerical_policy import resolve_numerical_policy
    from cardioforger.electrical.diffusion_policy import diffusion_policy_identity
    from cardioforger.electrical.ep_linear_fp32 import (
        FP32_RECURSIVE_RTOL,
        FP32_TRUE_RTOL,
    )

    electrical = heart(fp32=True).electrical
    baseline = diffusion_policy_identity(electrical)
    default_policy = resolve_numerical_policy("simulate")
    electrical.numerical_policy = default_policy
    electrical.conduction.numerical_policy = default_policy
    assert diffusion_policy_identity(electrical) == baseline
    for entry in baseline["operators"].values():
        assert entry["recursive_rtol"] == FP32_RECURSIVE_RTOL
        assert entry["true_audit_rtol"] == FP32_TRUE_RTOL
    config_path = tmp_path / "numerics.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": 1,
                "groups": {
                    "electrical": {"fp32_recursive_relative": 2e-7, "fp32_true_relative": 3e-6}
                },
            }
        )
    )
    configured = resolve_numerical_policy("simulate", config_path=config_path)
    electrical.numerical_policy = configured
    electrical.conduction.numerical_policy = configured
    changed = diffusion_policy_identity(electrical)
    for entry in changed["operators"].values():
        assert entry["recursive_rtol"] == 2e-7
        assert entry["true_audit_rtol"] == 3e-6
    assert changed != baseline


def _legacy(identity):
    """Schema-1 identity of checkpoints written before the guess/audit-cadence policy."""
    from cardioforger.electrical.diffusion_policy import (
        LEGACY_POLICY,
        LEGACY_PRECISION,
    )

    legacy = {"schema": 1, "operators": {}}
    for name, entry in identity["operators"].items():
        entry = {
            k: v for k, v in entry.items() if k not in ("audit_interval", "initial_guess_order")
        }
        legacy["operators"][name] = {
            **entry,
            "policy": LEGACY_POLICY,
            "precision": LEGACY_PRECISION,
        }
    return legacy


def test_current_identity_states_guess_order_and_audit_interval():
    from cardioforger.electrical.diffusion_policy import diffusion_policy_identity
    from cardioforger.electrical.ep_linear_fp32 import (
        AUDIT_INTERVAL,
        FP32_DIFFUSION_POLICY,
        INITIAL_GUESS_ORDER,
    )

    identity = diffusion_policy_identity(heart(fp32=True).electrical)
    assert identity["schema"] == 2 and set(identity["operators"]) == {"tissue", "cable"}
    for entry in identity["operators"].values():
        assert entry["policy"] == FP32_DIFFUSION_POLICY == "fp32-pcg-fp64-audit-v2"
        assert entry["audit_interval"] == AUDIT_INTERVAL == 10
        assert entry["initial_guess_order"] == INITIAL_GUESS_ORDER == 2
        assert "every 10th native solve" in entry["precision"]


def test_legacy_every_solve_identity_validates_and_requires_an_explicit_fork(tmp_path):
    source, target = heart(fp32=True), heart(fp32=True, fill=-999)
    path = tmp_path / "legacy.pt"
    accepted = accepted_state()
    save_checkpoint(path, source, accepted)
    payload = torch.load(path, weights_only=True)
    payload["configuration"][KEY] = _legacy(payload["configuration"][KEY])
    torch.save(payload, path)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="diffusion policy differs"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, before)
    restored = load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
    assert_histories(target, source, restored, accepted)
    provenance = target.timestep_fork_provenance
    assert provenance["change_kind"] == "numerical_policy"
    assert provenance["source_electrical_diffusion_policy"]["schema"] == 1
    assert provenance["electrical_diffusion_policy"]["schema"] == 2
    assert target.run_id != source.run_id


@pytest.mark.parametrize("schema", [1, 2])
def test_mixed_schema_fields_are_rejected(tmp_path, schema):
    source, target = heart(fp32=True), heart(fp32=True, fill=-999)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    payload = torch.load(path, weights_only=True)
    identity = payload["configuration"][KEY]
    if schema == 1:
        identity = _legacy(identity)
        identity["operators"]["tissue"]["audit_interval"] = 10
    else:
        identity["operators"]["tissue"]["initial_guess_order"] = 3
    payload["configuration"][KEY] = identity
    torch.save(payload, path)
    with pytest.raises(ValueError, match="diffusion"):
        load_checkpoint(path, target, allow_electrical_diffusion_policy_change=True)
