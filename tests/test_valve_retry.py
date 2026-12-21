"""Selective numerical retries must never advance a rejected history."""

from types import SimpleNamespace

import pytest
import torch
from test_valve_integration import small_system

from cardioforger.valves.passive_valves import PassiveValveState


def report(q, *, passed):
    return {
        "residual": q.new_tensor(0.0 if passed else 0.1),
        "finite": q.new_tensor(True, dtype=torch.bool),
        "converged": q.new_tensor(passed, dtype=torch.bool),
        "admissible": q.new_tensor(True, dtype=torch.bool),
        "minimum_triangle_area_m2": q.new_tensor(1e-6),
    }


def retry_fixture(monkeypatch):
    system, reference = small_system()
    system.retry_policy = "substep"
    system.pressure_differences = lambda *_: reference.new_tensor([10, 20, 30])
    old = system.initial_state()
    coarse_calls = []

    def coarse(index):
        def advance(previous, *_):
            assert previous is old[index]
            coarse_calls.append(index)
            return PassiveValveState(previous.q + 1, previous.velocity), report(
                previous.q, passed=index != 1
            )

        return advance

    for index, model in enumerate(system.models):
        monkeypatch.setattr(model, "advance", coarse(index))
    accepted = SimpleNamespace(mechanics=SimpleNamespace(position=reference))
    return system, old, accepted, coarse_calls


def test_only_failed_valve_retries_from_original_accepted_state(monkeypatch):
    system, old, accepted, coarse_calls = retry_fixture(monkeypatch)
    attempts = []

    def retry(index, previous, position, pressure, dt_s, internal_dt, *, graph):
        assert index == 1 and previous is old[1]
        assert position is accepted.mechanics.position and pressure == 20
        assert dt_s == 0.001 and not graph
        attempts.append(internal_dt)
        return PassiveValveState(previous.q + 2, previous.velocity), report(
            previous.q, passed=len(attempts) == 2
        )

    monkeypatch.setattr(system, "_retry_one", retry)
    result = system.advance(old, accepted, None, 0.001)
    assert coarse_calls == [0, 1, 2]
    assert attempts == [0.00025, 0.000125]
    for index, state in enumerate(old):
        assert torch.count_nonzero(state.q) == 0
        assert torch.equal(result[index].q, state.q + (2 if index == 1 else 1))
    assert [int(d["retry_attempts"]) for d in system.last_diagnostics] == [0, 2, 0]
    assert float(system.last_diagnostics[1]["accepted_internal_dt_s"]) == 0.000125
    assert len(system.last_retry_attempts) == 2


@pytest.mark.parametrize("policy, expected_attempts", [("substep", 2), ("none", 0)])
def test_exhausted_or_disabled_retry_rejects_without_publishing(
    monkeypatch, policy, expected_attempts
):
    system, old, accepted, _ = retry_fixture(monkeypatch)
    system.retry_policy = policy
    attempts = []

    def reject(index, previous, *_, **__):
        assert previous is old[1]
        attempts.append(index)
        return PassiveValveState(previous.q + 10, previous.velocity), report(
            previous.q, passed=False
        )

    monkeypatch.setattr(system, "_retry_one", reject)
    with pytest.raises(RuntimeError, match="tricuspid"):
        system.advance(old, accepted, None, 0.001)
    assert len(attempts) == expected_attempts
    assert system.last_diagnostics is None
    for state in old:
        assert torch.count_nonzero(state.q) == 0
        assert torch.count_nonzero(state.velocity) == 0
