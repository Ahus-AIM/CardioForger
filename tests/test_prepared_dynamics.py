"""Pressure-independent Newmark preparation preserves accepted-state history."""

import os
from dataclasses import replace

import pytest
import torch

from cardioforger.mechanics.fem import MechanicalState, Mechanics
from cardioforger.mechanics.newmark_options import NewmarkOptions


def test_preparation_refreshes_accepted_state_and_calcium_without_mutating_history():
    solver = Mechanics.__new__(Mechanics)
    solver.newmark_options = NewmarkOptions()
    solver.mass = torch.eye(12, dtype=torch.float64)[None] * 0.2
    solver.upstream_damping_history = True
    state = MechanicalState(
        torch.arange(12, dtype=torch.float64).reshape(4, 3) / 100,
        torch.full((4, 3), 0.3, dtype=torch.float64),
        torch.full((4, 3), -0.4, dtype=torch.float64),
        damping=solver.mass * 30,
    )
    previous_damping = state.damping.clone()
    calcium = torch.tensor(0.5, dtype=torch.float64)
    seen = []

    def tension(position):
        seen.append((position, calcium.clone()))
        return calcium * position.square().sum()

    def elements(position, active):
        tangent = torch.eye(12, dtype=position.dtype)[None] * (2 + active)
        return None, tangent, None

    solver.elements = elements
    prepared = solver.prepare_dynamics(state, 0.001, tension)
    expected_damping = (
        500 * solver.mass
        + 0.005 * elements(state.position, calcium * state.position.square().sum())[1]
        + 0.005 * previous_damping
    )
    torch.testing.assert_close(prepared.damping, expected_damping, rtol=0, atol=0)
    torch.testing.assert_close(state.damping, previous_damping, rtol=0, atol=0)
    assert seen[0][0] is state.position
    calcium.fill_(1.2)
    accepted = replace(state, position=state.position + 0.03, damping=prepared.damping)
    refreshed = solver.prepare_dynamics(accepted, 0.001, tension)
    assert seen[-1][0] is accepted.position
    assert len(seen) == 2
    assert not torch.equal(refreshed.damping, prepared.damping)
    assert not torch.equal(refreshed.predicted_position, prepared.predicted_position)
    # Retaining damping does not need the expensive initial active-tension/tangent.
    retained = solver.prepare_dynamics(accepted, 0.001, tension, update_damping=False)
    assert len(seen) == 2
    assert retained.damping is accepted.damping


def test_coupled_trials_share_preparation_but_next_step_refreshes(monkeypatch):
    from test_coupled_startup import fake_heart

    heart = fake_heart(monkeypatch)
    state, _ = heart.advance(heart.initial_state())
    assert not heart.dynamics_calls
    second, _ = heart.advance(state)
    first_prepared = heart.dynamics_calls[0]
    assert first_prepared[0] is state.mechanics
    assert all(value is first_prepared for value in heart.trial_dynamics[-3:])
    heart.electrical.calcium.fill_(0.001)
    accepted = replace(
        second, mechanics=replace(second.mechanics, position=second.mechanics.position + 0.01)
    )
    heart.advance(accepted)
    assert len(heart.dynamics_calls) == 2
    refreshed = heart.dynamics_calls[-1]
    assert refreshed is not first_prepared
    assert refreshed[0] is accepted.mechanics
    assert not torch.equal(refreshed[2], first_prepared[2])
    assert all(value is refreshed for value in heart.trial_dynamics[-3:])


def test_real_heart_pressure_trials_cached_equal_uncached():
    fixture = os.environ.get("CARDIOFORGER_PRELOAD_FIXTURE")
    if not fixture:
        pytest.skip("set CARDIOFORGER_PRELOAD_FIXTURE for actual nonlinear pressure-trial parity")
    if not torch.cuda.is_available():
        pytest.fail("explicit real-heart cached dynamics check requires CUDA")
    from cardioforger.core.case import load_case

    case = load_case(fixture)
    solver = Mechanics(case, newton_iterations=4, linear_iterations=120)
    state = solver.initial_state(settle=False)
    active = torch.full_like(case.volume, 4000)
    prepared = solver.prepare_dynamics(state, 0.001, active)
    original_damping = state.damping.clone()
    for pressure in ({131: 1000.0}, {131: 1050.0}):
        expected, expected_diagnostics = solver.advance(state, 0.001, pressure, active)
        actual, diagnostics = solver.advance(
            state, 0.001, pressure, active, prepared_dynamics=prepared
        )
        # Element scatter/linear products use GPU atomics; independent solves
        # have roundoff-level differences even with the same preparation.
        for name, tolerance in (
            ("position", 1e-10),
            ("velocity", 1e-6),
            ("acceleration", 1e-3),
            ("damping", 0.0),
        ):
            torch.testing.assert_close(
                getattr(actual, name), getattr(expected, name), rtol=1e-7, atol=tolerance
            )
        # Near convergence, roundoff changes relative residuals proportionally;
        # require both to pass the solver tolerance rather than ratio equality.
        assert diagnostics[0] < 1e-7
        assert expected_diagnostics[0] < 1e-7
        torch.testing.assert_close(diagnostics[1], expected_diagnostics[1], rtol=1e-5, atol=1e-8)
        torch.testing.assert_close(state.damping, original_damping, rtol=0, atol=0)
