"""Support quadrature, actual-endpoint rejection and external-work accounting."""

import os

import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.passive_valves import PassiveValveState
from cardioforger.valves.valve_forcing import (
    complete_prescribed_forcing_report,
    hermite_midpoint,
)


def test_accepted_pressure_history_is_versioned_and_legacy_codec_is_unchanged():
    model, source = fixture()
    old = model.initial_state()
    assert set(old.state_dict()) == {"q", "velocity"}
    assert PassiveValveState.from_state_dict(old.state_dict()).accepted_local_pressure_pa is None
    pressure = source.new_tensor(-1234.5)
    new = PassiveValveState(old.q, old.velocity, pressure)
    encoded = new.state_dict()
    restored = PassiveValveState.from_state_dict(encoded)
    torch.testing.assert_close(restored.accepted_local_pressure_pa, pressure, atol=0, rtol=0)
    encoded["accepted_local_pressure_pa"].add_(10)
    torch.testing.assert_close(restored.accepted_local_pressure_pa, pressure, atol=0, rtol=0)
    pressure.add_(1)
    assert restored.accepted_local_pressure_pa != pressure
    missing_schema = {key: value for key, value in encoded.items() if key != "schema"}
    with pytest.raises(ValueError, match="identified pressure history"):
        PassiveValveState.from_state_dict(missing_schema)


@pytest.mark.parametrize(
    "value",
    [
        torch.tensor(1.0),
        torch.tensor([1.0], dtype=torch.float64),
        torch.tensor(float("nan"), dtype=torch.float64),
    ],
)
def test_pressure_history_never_casts_or_accepts_missing_scalar_data(value):
    model, _ = fixture()
    state = model.initial_state()
    with pytest.raises(ValueError, match="finite scalar FP64 Pa"):
        PassiveValveState(state.q, state.velocity, value).state_dict()
    encoded = {
        **state.state_dict(),
        "schema": "passive-valve-history-pressure-v1",
        "accepted_local_pressure_pa": value,
    }
    with pytest.raises(ValueError, match="finite scalar FP64 Pa"):
        PassiveValveState.from_state_dict(encoded)


def test_native_checkpoint_preserves_accepted_local_pressure_and_existing_histories(tmp_path):
    from dataclasses import replace

    from test_valve_integration import assert_old_histories_equal, fixture_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    source, state = fixture_heart()
    target, _ = fixture_heart()
    states = tuple(
        replace(value, accepted_local_pressure_pa=value.q.new_tensor(123.4 * (index - 1)))
        for index, value in enumerate(state.passive_valves)
    )
    state = replace(state, passive_valves=states)
    path = tmp_path / "accepted-pressure.pt"
    save_checkpoint(path, source, state)
    restored = load_checkpoint(path, target)
    assert_old_histories_equal(target, source, restored, state)
    for before, after in zip(states, restored.passive_valves, strict=True):
        torch.testing.assert_close(after.q, before.q, atol=0, rtol=0)
        torch.testing.assert_close(after.velocity, before.velocity, atol=0, rtol=0)
        torch.testing.assert_close(
            after.accepted_local_pressure_pa, before.accepted_local_pressure_pa, atol=0, rtol=0
        )


def test_hermite_midpoint_reproduces_cubic_support_motion_and_checks_layout():
    p = torch.arange(18, dtype=torch.float64).reshape(6, 3) / 100
    dt = 0.001
    velocity = p * 2
    acceleration = p * 3
    jerk = p * 4
    end = p + dt * velocity + dt**2 * acceleration / 2 + dt**3 * jerk / 6
    speed = velocity + dt * acceleration + dt**2 * jerk / 2
    expected = p + dt / 2 * velocity + dt**2 / 8 * acceleration + dt**3 / 48 * jerk
    torch.testing.assert_close(
        hermite_midpoint(p, velocity, end, speed, dt), expected, atol=1e-16, rtol=0
    )
    with pytest.raises(ValueError, match="support interval"):
        hermite_midpoint(p, velocity, end, speed, 0.002)
    with pytest.raises(ValueError, match="Matching FP64"):
        hermite_midpoint(p.float(), velocity, end, speed, dt)


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_endpoint_support_work_closes_energy_ledger_without_mutating_history_or_force_report(name):
    model, source = fixture(name, chordae=name == "mitral")
    endpoint = source.clone()
    endpoint[:, 0] *= 1.0002
    force_pose = (source + endpoint) / 2
    old = model.initial_state()
    state, force_report = model.advance(old, 0.00025, force_pose, 100.0)
    original_initial = force_report["initial_energy_j"].clone()
    report = complete_prescribed_forcing_report(
        model, old, state, source, force_pose, endpoint, force_report
    )
    assert report["finite"] and report["converged"] and report["admissible"]
    assert report["actual_endpoint_checked"]
    assert abs(report["prescribed_support_work_j"]) > 1e-15
    assert abs(report["energy_balance_error_j"]) <= 1e-10
    torch.testing.assert_close(
        report["initial_energy_j"], model.elastic_energy(old, source) + model.kinetic_energy(old)
    )
    torch.testing.assert_close(
        report["final_energy_j"],
        model.elastic_energy(state, endpoint) + model.kinetic_energy(state),
    )
    torch.testing.assert_close(force_report["initial_energy_j"], original_initial, atol=0, rtol=0)
    torch.testing.assert_close(old.q, torch.zeros_like(old.q), atol=0, rtol=0)
    torch.testing.assert_close(old.velocity, torch.zeros_like(old.velocity), atol=0, rtol=0)
    invalid_endpoint = endpoint.new_zeros(endpoint.shape)
    failed = complete_prescribed_forcing_report(
        model, old, state, source, force_pose, invalid_endpoint, force_report
    )
    assert not failed["admissible"]


@pytest.mark.skipif(
    os.environ.get("ECHO_VALVE_CUDA_TESTS") != "1",
    reason="Set ECHO_VALVE_CUDA_TESTS=1 for explicit CUDA0 forcing-work parity",
)
def test_cuda_support_work_and_endpoint_checks_match_reference():
    if not torch.cuda.is_available():
        pytest.fail("Explicit CUDA0 forcing qualification requested but unavailable")
    reports = []
    for device in ("cpu", "cuda:0"):
        model, source = fixture("mitral", chordae=True, device=device)
        endpoint = source.clone()
        endpoint[:, 0] *= 1.0002
        force = hermite_midpoint(source, source * 0, endpoint, source * 0, 0.00025)
        old = model.initial_state()
        state, report = model.advance(old, 0.00025, force, 100.0)
        reports.append(
            complete_prescribed_forcing_report(model, old, state, source, force, endpoint, report)
        )
    for key in (
        "initial_energy_j",
        "final_energy_j",
        "prescribed_support_work_j",
        "energy_balance_error_j",
        "minimum_signed_projected_jacobian",
    ):
        torch.testing.assert_close(reports[1][key].cpu(), reports[0][key], atol=1e-12, rtol=1e-10)
    assert reports[1]["finite"] and reports[1]["admissible"]
    model, _ = fixture("aortic")
    state = model.initial_state()
    state = PassiveValveState(state.q, state.velocity, state.q.new_tensor(-1234.5))
    restored = PassiveValveState.from_state_dict(state.state_dict(), device="cuda:0")
    assert restored.accepted_local_pressure_pa.device == torch.device("cuda:0")
    roundtrip = PassiveValveState.from_state_dict(restored.state_dict(), device="cpu")
    torch.testing.assert_close(
        roundtrip.accepted_local_pressure_pa, state.accepted_local_pressure_pa, atol=0, rtol=0
    )
