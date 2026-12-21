"""Verify the source plugin startup choreography independently of PDE solves."""

from dataclasses import replace
from types import SimpleNamespace

import pytest


def fake_heart(monkeypatch, contact=True):
    torch = pytest.importorskip("torch")
    import cardioforger.coupling.coupled as module
    from cardioforger.mechanics.activation import Land17
    from cardioforger.mechanics.fem import MechanicalState

    heart = module.CoupledHeart.__new__(module.CoupledHeart)
    heart.case = SimpleNamespace(volume=torch.ones(4, dtype=torch.float64), surfaces={})
    heart.contact_alpha, heart.contact_init_steps = 1e7, 5
    heart.initialize_contact = contact
    heart.initial_damping_factor, heart.damping_decline = 0.5, 0.9
    heart.feedback, heart.jacobian = None, torch.eye(4, dtype=torch.float64)
    heart.coupling_iterations = 1
    heart.stretch = lambda position: position[:, 0]
    heart.activation = Land17([30, 31, 32, 33], device="cpu")
    heart.mechanical_calls, heart.contact_calls, heart.circulation_calls = [], [], []
    heart.dynamics_calls, heart.trial_dynamics = [], []

    def initial_state(settle):
        assert settle is False
        return MechanicalState(
            torch.ones(4, 3, dtype=torch.float64),
            torch.zeros(4, 3, dtype=torch.float64),
            torch.zeros(4, 3, dtype=torch.float64),
        )

    def prepare_dynamics(state, dt, tension):
        result = (state, dt, tension(state.position)[0].clone())
        heart.dynamics_calls.append(result)
        return result

    def advance(
        state, dt, pressure, tension, boundary, update_damping=True, prepared_dynamics=None
    ):
        heart.mechanical_calls.append(
            (state, dt, pressure, update_damping, boundary.alpha if boundary else None)
        )
        heart.trial_dynamics.append(prepared_dynamics)
        force, derivative = tension(state.position)
        assert torch.isfinite(force).all()
        assert torch.isfinite(derivative).all()
        return replace(
            state,
            velocity=torch.ones_like(state.velocity),
            acceleration=torch.full_like(state.acceleration, 2),
        ), torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics = SimpleNamespace(
        initial_state=initial_state, advance=advance, prepare_dynamics=prepare_dynamics
    )
    heart.contact = (
        SimpleNamespace(alpha=1e7, update=lambda position: heart.contact_calls.append(position))
        if contact
        else None
    )
    pressure = torch.tensor([7.5, 4.5, 3.75, 8.25], dtype=torch.float64)

    def initial_circ(volumes):
        value = torch.zeros(17, dtype=torch.float64)
        value[[0, 3, 4, 7]] = volumes
        return value

    def advance_circ(state, dt, pressure):
        heart.circulation_calls.append((state, dt, pressure))
        return state.clone()

    heart.circulation = SimpleNamespace(
        initial_state=initial_circ,
        initial_pressures_mmhg=pressure,
        cavity_volumes=lambda state: state[[0, 3, 4, 7]],
        pressure_pa_by_surface=lambda pressure: dict(
            zip((131, 132, 130, 133), pressure * 133.322, strict=True)
        ),
        advance=advance_circ,
    )
    heart.electrical_calls = []
    heart.electrical = SimpleNamespace(
        dt_seconds=0.00001,
        advance=lambda dt: heart.electrical_calls.append(dt),
        calcium=torch.full((4,), 0.0001, dtype=torch.float64),
        relative_residual=torch.tensor(0.0, dtype=torch.float64),
    )
    heart.mapping = SimpleNamespace(interpolate=lambda values: values)
    monkeypatch.setattr(
        module,
        "cavity_volumes",
        lambda position, surfaces: (
            torch.tensor([120.0, 75.0, 130.0, 65.0], dtype=torch.float64) * 1e-6
        ),
    )
    return heart


@pytest.mark.parametrize("contact", (True, False))
def test_zero_time_preparation_sequence(monkeypatch, contact):
    torch = pytest.importorskip("torch")
    heart = fake_heart(monkeypatch, contact)
    state = heart.initial_state()
    calls = heart.mechanical_calls
    assert len(calls) == (7 if contact else 2)
    assert [call[3] for call in calls] == [True] * (len(calls) - 1) + [False]
    if contact:
        assert [call[4] / 1e7 for call in calls] == pytest.approx(
            [0.4, 0.6, 0.8, 1.0, 1.0, 1.0, 1.0]
        )
        assert len(heart.contact_calls) == 7
    for previous, dt, pressure, _, _ in calls:
        assert dt == 0.001
        assert not pressure
        assert torch.equal(previous.velocity, torch.zeros_like(previous.velocity))
        assert torch.equal(previous.acceleration, torch.zeros_like(previous.acceleration))
    assert heart.electrical_calls == []
    assert heart.circulation_calls == []
    assert state.time_s == state.activation.time_s == 0.0
    assert not state.preloading_finished
    assert torch.equal(state.pressure_mmhg, torch.zeros(4, dtype=torch.float64))
    # The main-run zero pass keeps its newly computed velocity/acceleration.
    assert torch.equal(state.mechanics.velocity, torch.ones_like(state.mechanics.velocity))


def test_first_positive_step_preloads_then_second_step_couples(monkeypatch):
    torch = pytest.importorskip("torch")
    heart = fake_heart(monkeypatch)
    initial = heart.initial_state()
    first, diagnostics = heart.advance(initial)
    assert heart.electrical_calls == [0.001]
    assert heart.circulation_calls == [], (
        "upstream resets volumes at first positive time without RK4"
    )
    assert len(heart.mechanical_calls) == 8
    previous, _, pressure, _, _ = heart.mechanical_calls[-1]
    assert torch.equal(previous.velocity, torch.zeros_like(previous.velocity))
    assert torch.equal(previous.acceleration, torch.zeros_like(previous.acceleration))
    assert tuple(pressure) == (131, 132, 130, 133)
    assert first.time_s == first.activation.time_s == 0.001
    assert first.preloading_finished
    assert torch.equal(first.pressure_mmhg, heart.circulation.initial_pressures_mmhg)
    assert diagnostics[2] == 0
    second, _ = heart.advance(first)
    assert len(heart.circulation_calls) == 3  # Initial/root trials and the source damping trial.
    assert heart.electrical_calls == [0.001, 0.001]
    assert second.time_s == second.activation.time_s == 0.002
    assert second.preloading_finished
    assert second.damping_factor == pytest.approx(0.45)
    assert heart.last_coupling_residuals.shape == (2, 4)
    assert heart.postdamping_volume_mismatch.item() == pytest.approx(0.0)


def test_source_pressure_damping_accepts_final_volume_mismatch(monkeypatch):
    torch = pytest.importorskip("torch")
    heart = fake_heart(monkeypatch)
    state, _ = heart.advance(heart.initial_state())
    # Isolate the exact pressure iteration from the mechanical PDE: each chamber
    # has an independent linear volume compliance and the 0D target is fixed.
    target_pressure = torch.tensor([13.15213, 4.61791, 5.82356, 5.18634], dtype=torch.float64)
    previous_pressure = state.pressure_mmhg.clone()
    root_volumes = torch.tensor([120.0, 75.0, 130.0, 65.0], dtype=torch.float64)
    heart.jacobian = torch.eye(4, dtype=torch.float64)
    module = __import__("cardioforger.coupling.coupled", fromlist=["cavity_volumes"])
    monkeypatch.setattr(module, "cavity_volumes", lambda position, surfaces: position[:, 0] * 1e-6)

    def advance_mechanics(previous, dt, pressure, **kwargs):
        p = torch.stack(list(pressure.values())) / 133.322
        position = previous.position.clone()
        position[:, 0] = root_volumes + p - target_pressure
        return replace(previous, position=position), torch.tensor([0.0, 1.0], dtype=torch.float64)

    heart.mechanics.advance = advance_mechanics
    result, diagnostics = heart.advance(state)
    expected = 0.5 * previous_pressure + 0.5 * target_pressure
    torch.testing.assert_close(heart.last_undamped_pressure_mmhg, target_pressure)
    torch.testing.assert_close(result.pressure_mmhg, expected)
    assert result.pressure_mmhg[0].item() == pytest.approx(10.326065)
    assert diagnostics[2].item() < 1e-10, "acceptance metric retains the root convergence residual"
    assert heart.postdamping_volume_mismatch.item() == pytest.approx(
        (expected - target_pressure).abs().max().item()
    )
    assert heart.postdamping_volume_mismatch.item() > 1.0
    assert result.damping_factor == pytest.approx(0.45)


def _startup_with_misses(monkeypatch, misses, retry_on_failure=True):
    """Fake heart whose start-up solve number 2 reports a residual above the acceptance on its
    first ``misses`` attempts; returns the heart, the Newton budget of every attempt and the
    restored budgets."""
    torch = pytest.importorskip("torch")
    heart = fake_heart(monkeypatch)
    from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances

    heart.acceptance_tolerances = AcceptanceTolerances()
    heart.startup_retries = []
    budgets = {"newton": 4, "bicgstab": 240, "electrical_pcg": 32, "pressure_coupling": 4}
    heart.solver_budgets = lambda: dict(budgets)
    heart._set_solver_budgets = lambda new: budgets.update(new)
    seen = []
    ordinary = heart.mechanics.advance
    count = {"missed": 0}

    def advance(state, dt, pressure, tension, boundary, update_damping=True, **kwargs):
        result, diagnostics = ordinary(
            state, dt, pressure, tension, boundary, update_damping, **kwargs
        )
        seen.append(budgets["newton"])
        solve = len(heart.mechanical_calls) - count["missed"]
        if solve == 2 and count["missed"] < misses:
            count["missed"] += 1
            return result, torch.tensor([5.2e-7, 0.64], dtype=torch.float64)
        return result, diagnostics

    heart.mechanics.advance = advance
    heart.startup_retry_on_failure = retry_on_failure
    state = heart.initial_state()
    return heart, state, seen, budgets


def test_a_startup_solve_that_misses_the_acceptance_is_repeated_with_the_retry_budget(
    monkeypatch, capsys
):
    heart, _, seen, budgets = _startup_with_misses(monkeypatch, misses=1)
    # seven solves plus one repeat; the repeat ran with six Newton iterations, the rest with four
    assert len(seen) == 8 and seen.count(6) == 1 and seen[2] == 6
    assert budgets["newton"] == 4  # restored
    (record,) = heart.startup_retries
    assert record["solve"] == 2
    assert record["first_attempt"] == {
        "relative_residual": 5.2e-7,
        "minimum_jacobian": 0.64,
        "newton": 4,
        "bicgstab": 240,
    }
    assert record["repeat"]["newton"] == 6 and record["repeat"]["relative_residual"] == 0.0
    assert "startup_solve_repeated" in capsys.readouterr().out
    # the accepted diagnostics of the history are those of the repeat: the gate sees them
    assert (heart.startup_diagnostics[:, 0] <= 1e-7).all()


def test_without_the_retry_control_a_miss_stands_and_a_second_miss_is_refused(monkeypatch):
    from cardioforger.cli import StartupNotAcceptedError, require_accepted_startup

    heart, _, seen, _ = _startup_with_misses(monkeypatch, misses=1, retry_on_failure=False)
    assert len(seen) == 7 and not heart.startup_retries
    with pytest.raises(StartupNotAcceptedError, match=r"solves \[2\]"):
        require_accepted_startup(heart)
    # a repeat that also misses keeps the repeat's numbers and is refused by the unchanged gate
    heart, _, seen, budgets = _startup_with_misses(monkeypatch, misses=2)
    assert len(seen) == 8 and budgets["newton"] == 4
    assert heart.startup_retries[0]["repeat"]["relative_residual"] == pytest.approx(5.2e-7)
    with pytest.raises(StartupNotAcceptedError, match=r"solves \[2\]"):
        require_accepted_startup(heart)
