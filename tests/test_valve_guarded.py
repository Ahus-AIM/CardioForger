"""Short valve trials may only be accepted with original checks/history intact."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.valves.passive_valves import PassiveValveOptions, PassiveValveState
from cardioforger.valves.valve_system import PassiveValveSystem


def bare_system(models):
    system = PassiveValveSystem.__new__(PassiveValveSystem)
    system.models = models
    system.backend = "cuda_graph_guarded"
    system._iteration_graph_runner = None
    system.guard_statistics = {"attempts": 0, "fallbacks": 0}
    system.retry_policy = "none"
    return system


@pytest.mark.parametrize(
    "failure", ("finite", "converged", "admissible", "minimum_triangle_area_m2")
)
def test_rejected_short_trial_restarts_original_history_and_preserves_full_budget(
    monkeypatch, failure
):
    import cardioforger.valves.valve_graph as module

    calls = []
    reject = [True]

    class FakeGraph:
        def __init__(self, models, dt_s, **kwargs):
            self.models, self.dt_s = models, dt_s

        def advance(self, old, dt_s, position, pressures, *, newton_iterations=None):
            # One iteration-graph runner serves the short trial (2) and the full budget.
            budget = newton_iterations or self.models[0].options.newton_iterations
            calls.append((budget, tuple(value.q.clone() for value in old)))
            reports = [
                {
                    key: torch.tensor(value)
                    for key, value in {
                        "finite": True,
                        "converged": True,
                        "admissible": True,
                        "minimum_triangle_area_m2": 1.0,
                    }.items()
                }
                for _ in old
            ]
            if budget == 2 and reject[0]:
                reports[1][failure] = torch.tensor(
                    -1.0 if failure == "minimum_triangle_area_m2" else False
                )
            return tuple(
                PassiveValveState(value.q + budget, value.velocity.clone()) for value in old
            ), reports

    monkeypatch.setattr(module, "PassiveValveIterationGraphRunner", FakeGraph)
    models = [SimpleNamespace(options=PassiveValveOptions(newton_iterations=8)) for _ in range(3)]
    system = bare_system(models)
    old = tuple(PassiveValveState(torch.zeros(4), torch.zeros(4)) for _ in models)
    position, pressures = (
        torch.zeros((4, 3), dtype=torch.float64),
        torch.zeros(3, dtype=torch.float64),
    )
    result = system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert [budget for budget, _ in calls] == [2, 8]
    assert all(torch.equal(state.q, torch.full((4,), 8.0)) for state in result)
    assert all(torch.count_nonzero(q) == 0 for _, values in calls for q in values)
    assert all(torch.count_nonzero(state.q) == 0 for state in old)
    assert all(model.options.newton_iterations == 8 for model in system.models)
    assert system.guard_statistics == {"attempts": 1, "fallbacks": 1}
    reject[0] = False
    result = system.advance_with_pressures(old, position, pressures, 0.001, check=False)
    assert all(torch.equal(state.q, torch.full((4,), 2.0)) for state in result)
    assert system.guard_statistics == {"attempts": 2, "fallbacks": 1}


@pytest.mark.parametrize("kinematics", ("hinge_billow", "unilateral_columns"))
def test_guarded_cuda_matches_full_solve_for_moving_supports_and_load_reversal(kinematics):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from test_passive_valves import fixture

    from cardioforger.valves.valve_graph import PassiveValveGraphRunner

    models = [
        fixture(
            name,
            device="cuda:0",
            options=PassiveValveOptions(kinematics=kinematics, newton_iterations=12),
        )[0]
        for name in ("mitral", "tricuspid", "aortic")
    ]
    system = bare_system(models)
    source = models[0].reference_source.clone()
    # Reference: the whole-advance graph; the system replays per-iteration graphs.
    full = PassiveValveGraphRunner(models, 0.001, source_position=source)
    reference = candidate = tuple(model.initial_state() for model in models)
    for index, pressure in enumerate((100.0, -200.0, 500.0, -100.0)):
        moved = source.clone()
        moved[:, 0] *= 1 + index * 0.001
        moved[:, 2] += index * 0.00001
        loads = source.new_tensor([pressure, -pressure / 2, pressure / 3])
        reference, _ = full.advance(reference, 0.001, moved, loads)
        candidate = system.advance_with_pressures(candidate, moved, loads, 0.001)
        for actual, expected, diagnostic in zip(
            candidate, reference, system.last_diagnostics, strict=True
        ):
            assert diagnostic["finite"] and diagnostic["converged"] and diagnostic["admissible"]
            assert abs(float(diagnostic["energy_balance_error_j"])) < 1e-9
            torch.testing.assert_close(actual.q, expected.q, atol=2e-7, rtol=2e-6)
            torch.testing.assert_close(actual.velocity, expected.velocity, atol=2e-4, rtol=2e-6)
