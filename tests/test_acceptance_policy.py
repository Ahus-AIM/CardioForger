"""Tolerance forks remain explicit and never authorize unrelated physics changes."""

from types import MethodType

import pytest
import torch
from test_checkpoint import accepted_state, fake_heart
from test_coupled_retry import accepted_state as healthy_state
from test_coupled_retry import retry_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances


def test_acceptance_fork_preserves_histories_and_pressure_jacobian(tmp_path):
    source, target = fake_heart(), fake_heart(fill=-99)
    state = accepted_state()
    target.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-4)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, state)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="acceptance tolerances"):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, before)
    restored = load_checkpoint(path, target, allow_acceptance_tolerance_change=True)
    assert torch.equal(target.jacobian, source.jacobian)
    assert torch.equal(restored.mechanics.position, state.mechanics.position)
    assert torch.equal(restored.activation.values, state.activation.values)
    assert torch.equal(restored.circulation, state.circulation)
    assert target.run_id != source.run_id
    provenance = target.timestep_fork_provenance
    assert not provenance["pressure_jacobian_reset"]
    assert provenance["source_acceptance_tolerances"]["cavity_volume_ml"] == 1e-7
    assert provenance["acceptance_tolerances"]["cavity_volume_ml"] == 1e-4
    resumed = fake_heart()
    resumed.acceptance_tolerances = target.acceptance_tolerances
    fork = tmp_path / "fork.pt"
    save_checkpoint(fork, target, restored)
    load_checkpoint(fork, resumed)
    assert resumed.run_id == target.run_id
    assert resumed.timestep_fork_provenance == provenance


@pytest.mark.parametrize("mismatch", ["settings", "mapping", "ep_dt", "sr", "mechanical_dt"])
def test_acceptance_fork_cannot_authorize_other_changes(tmp_path, mismatch):
    source, target = fake_heart(), fake_heart(fill=-99)
    target.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-4)
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    if mismatch == "settings":
        target.runtime_settings_sha256 = "different"
    elif mismatch == "mapping":
        target.mapping.metadata["source"] = "different"
    elif mismatch == "ep_dt":
        target.electrical.dt_seconds = 2e-5
    elif mismatch == "sr":
        target.electrical.metadata["sr_release_mode"] = "conservative"
    else:
        target.mechanical_dt_seconds = 0.002
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError):
        load_checkpoint(path, target, allow_acceptance_tolerance_change=True)
    assert torch.equal(target.electrical.voltage, before)
    assert target.calcium_updates == []


@pytest.mark.parametrize(
    ("diagnostics", "accepted"),
    [
        ([1e-9, 1.0, 5e-5, 1e-12, 0.0], True),
        ([1e-9, 1.0, 2e-4, 1e-12, 0.0], False),
        ([1e-6, 1.0, 5e-5, 1e-12, 0.0], False),
        ([1e-9, -0.1, 5e-5, 1e-12, 0.0], False),
        ([1e-9, 1.0, 5e-5, 1e-9, 0.0], False),
        ([1e-9, 1.0, float("nan"), 1e-12, 0.0], False),
    ],
)
def test_relaxed_closure_retains_other_public_guards(diagnostics, accepted):
    heart, state = retry_heart(), healthy_state()
    heart.acceptance_tolerances = AcceptanceTolerances(cavity_volume_ml=1e-4)
    original = heart.advance

    def advance(self, state, dt):
        result, _ = original(state, dt)
        self.last_diagnostics = torch.tensor(diagnostics, dtype=torch.float64)
        return result, self.last_diagnostics

    heart.advance = MethodType(advance, heart)
    if accepted:
        assert heart.step(state).time_s == state.time_s + 0.001
    else:
        with pytest.raises(RuntimeError, match="Coupled step rejected"):
            heart.step(state)


def test_simulation_cli_exposes_independent_robustness_and_tolerance_options(monkeypatch):
    from cardioforger import cli

    captured = []
    monkeypatch.setattr(cli, "simulate", captured.append)
    arguments = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        arguments += ["--" + name, "/tmp/" + name]
    arguments += [
        "--cavity-volume-tolerance-ml",
        "0.00001",
        "--coupling-iterations",
        "2",
        "--pressure-globalization",
        "--pressure-max-increment-mmhg",
        "12",
        "--newton-globalization",
        "backtracking",
    ]
    cli.main(arguments)
    assert len(captured) == 1
    options = captured[0]
    assert options.cavity_volume_tolerance_ml == 1e-5
    assert options.mechanical_tolerance is None
    # Unset tolerances follow the diffusion solver: 1e-6 with the default audited FP32 solve.
    assert options.electrical_tolerance == 1e-6
    cli.main([*arguments, "--electrical-solver", "conditional_fused_scalar"])
    assert captured.pop().electrical_tolerance is None
    assert options.pressure_globalization
    assert options.pressure_max_increment_mmhg == 12
    assert options.newton_globalization == "backtracking"
    assert options.coupling_iterations == 2
