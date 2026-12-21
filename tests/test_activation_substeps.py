"""Composed Land17 integration retains baseline parity and prescribed stretch rate."""

from types import SimpleNamespace

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart

from cardioforger.mechanics.activation import Land17, Land17State


@pytest.fixture
def settings(tmp_path):
    path = tmp_path / "land.xml"
    path.write_text(
        "<Materials><Mat_30><TensionMax>1000</TensionMax><Land17>"
        "<rateDependancy>ON</rateDependancy></Land17></Mat_30></Materials>"
    )
    return path


def history(model):
    values = model.initial_state().values
    values[:, :7] = values.new_tensor([0.05, 0.15, 0.15, 0.5, 0.2, 0.05, 0.01])
    return Land17State(values, 0.125)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_single_step_cap_is_exact_baseline_and_trials_do_not_mutate(settings, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    base = Land17([30, 34], settings, device=device)
    capped = Land17([30, 34], settings, device=device, max_activation_dt_s=0.001)
    state = history(base)
    original = state.values.clone()
    stretch = state.values.new_tensor([1.04, 1.02])
    calcium = torch.full_like(stretch, 0.0005)
    for dt in (0.0, 0.0005, 0.001):
        expected, force = base.evaluate(state, dt, stretch, calcium)
        actual, actual_force = capped.evaluate(state, dt, stretch, calcium)
        torch.testing.assert_close(actual.values, expected.values, atol=0, rtol=0)
        torch.testing.assert_close(actual_force, force, atol=0, rtol=0)
    a, _ = capped.evaluate(state, 0.004, stretch, calcium)
    b, _ = capped.evaluate(state, 0.004, stretch, calcium)
    torch.testing.assert_close(a.values, b.values, atol=0, rtol=0)
    torch.testing.assert_close(state.values, original, atol=0, rtol=0)
    assert a.time_s == state.time_s + 0.004


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_composed_update_derivative_and_constant_stretch_rate(settings, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    cpu = Land17([30], settings, device="cpu", max_activation_dt_s=0.001)
    accepted = history(cpu)
    stretch = torch.tensor([1.03], dtype=torch.float64, requires_grad=True)
    calcium = torch.full_like(stretch, 0.0005)
    expected_state, expected_force = cpu.evaluate(accepted, 0.004, stretch, calcium)
    expected_derivative = torch.autograd.grad(expected_force.sum(), stretch)[0]
    model = Land17([30], settings, device=device, max_activation_dt_s=0.001)
    state, force, derivative = model.evaluate_with_derivative(
        Land17State(accepted.values.to(device), accepted.time_s),
        0.004,
        stretch.detach().to(device),
        calcium.detach().to(device),
    )
    torch.testing.assert_close(
        state.values.cpu(), expected_state.values.detach(), atol=1e-11, rtol=1e-12
    )
    torch.testing.assert_close(force.cpu(), expected_force.detach(), atol=1e-8, rtol=1e-12)
    torch.testing.assert_close(derivative.cpu(), expected_derivative, atol=1e-5, rtol=1e-7)
    # Constant prescribed lambda rate has a closed-form discrete distortion update.
    for column, parameter in ((4, "cs"), (5, "cw")):
        factor = 1 - cpu.parameters[parameter]
        increment = cpu.parameters["A"] * (stretch.detach() - accepted.values[:, 7]) / 4
        expected = factor**4 * accepted.values[:, column] + increment * sum(
            factor**k for k in range(4)
        )
        torch.testing.assert_close(state.values[:, column].cpu(), expected, atol=1e-13, rtol=1e-12)


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_substeps_prevent_constructed_euler_population_overshoot_without_clipping(settings, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    base = Land17([30], settings, device=device)
    fine = Land17([30], settings, device=device, max_activation_dt_s=0.0005)
    state = history(base)
    values = state.values.clone()
    values[:, :4] = values.new_tensor([0.01, 0.04, 0.05, 0.9])
    state = Land17State(values)
    stretch = values.new_tensor([1.02])
    calcium = values.new_tensor([0.002])
    coarse, _ = base.evaluate(state, 0.004, stretch, calcium)
    composed, _ = fine.evaluate(state, 0.004, stretch, calcium)
    assert coarse.values[0, 2] > 1
    probabilities = composed.values[:, :4]
    xu = 1 - probabilities[:, 0] - probabilities[:, 1] - probabilities[:, 3]
    assert torch.isfinite(composed.values).all()
    assert (probabilities >= 0).all() and (probabilities <= 1).all()
    assert (xu >= 0).all()


def test_activation_policy_is_guarded_and_explicit_fork_preserves_histories(tmp_path):
    from cardioforger.core.checkpoint import (
        configuration_identity,
        load_checkpoint,
        save_checkpoint,
    )

    source, target = fake_heart(), fake_heart(fill=-99)
    assert "activation_max_dt_seconds" not in configuration_identity(source)
    target.activation = SimpleNamespace(max_activation_dt_s=0.001)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="activation integration policy"):
        load_checkpoint(path, target)
    torch.testing.assert_close(target.electrical.voltage, before, atol=0, rtol=0)
    restored = load_checkpoint(path, target, allow_activation_timestep_change=True)
    torch.testing.assert_close(
        restored.activation.values, accepted_state().activation.values, atol=0, rtol=0
    )
    assert target.jacobian is None
    assert target.timestep_fork_provenance["source_activation_max_dt_seconds"] is None
    assert target.timestep_fork_provenance["activation_max_dt_seconds"] == 0.001


@pytest.mark.parametrize("maximum", [0, -0.001, float("nan"), float("inf")])
def test_invalid_activation_interval_is_rejected(maximum):
    with pytest.raises(ValueError, match="max_activation_dt_s"):
        Land17([30], device="cpu", max_activation_dt_s=maximum)


@pytest.mark.parametrize("cap", [None, "0.5"])
def test_cli_activation_cap_is_explicit_and_defaults_to_single_euler(monkeypatch, cap):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    arguments = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        arguments.extend(("--" + flag, "/unused"))
    if cap is not None:
        arguments.extend(("--activation-max-dt-ms", cap))
    assert cli.main(arguments) == 0
    assert captured[0].activation_max_dt_ms == (None if cap is None else 0.5)
