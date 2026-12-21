"""Optional redundant-gradient reuse preserves consumed forces and all checks."""

import copy
from types import SimpleNamespace

import pytest
import torch
from test_passive_valves import fixture

from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions
from cardioforger.valves.valve_geometry import save_valve_geometry
from cardioforger.valves.valve_system import (
    VALVE_NAMES,
    PassiveValveSystem,
    prepare_valve_system,
)


@pytest.fixture
def deterministic_reference_comparison(monkeypatch):
    """Compare only gradient reuse, not CUDA atomic reduction ordering."""
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    enabled = torch.are_deterministic_algorithms_enabled()
    warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    torch.use_deterministic_algorithms(True)
    try:
        yield
    finally:
        torch.use_deterministic_algorithms(enabled, warn_only=warn_only)


@pytest.mark.parametrize("device", ("cpu", "cuda:0"))
@pytest.mark.parametrize("kinematics", ("hinge_billow", "unilateral_columns"))
def test_reuse_preserves_forces_histories_and_every_report(
    monkeypatch, device, kinematics, deterministic_reference_comparison
):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    reference, source = fixture(
        options=PassiveValveOptions(kinematics=kinematics, max_internal_dt_s=0.0005),
        device=device,
    )
    candidate = PassiveValveModel(
        reference.definition,
        device=device,
        options=reference.options,
        gradient_backend="reuse",
    )
    assert reference.gradient_backend == "reference"
    assert candidate.configuration_metadata == reference.configuration_metadata
    calls = [0]
    original_grad = torch.func.grad

    def counting_grad(function, *args, **kwargs):
        differentiated = original_grad(function, *args, **kwargs)
        if function.__name__ != "potential":
            return differentiated

        def evaluate(*values, **keywords):
            calls[0] += 1
            return differentiated(*values, **keywords)

        return evaluate

    monkeypatch.setattr(torch.func, "grad", counting_grad)
    expected = reference.initial_state()
    actual = candidate.initial_state()
    for index, pressure in enumerate((100.0, -200.0, 0.0)):
        moved = source.clone()
        moved[:, 0] *= 1 + index * 0.001
        moved[:, 2] += index * 0.00001
        old_q, old_velocity = actual.q.clone(), actual.velocity.clone()
        contexts = reference._context(moved), candidate._context(moved)
        forces = [
            original_grad(
                lambda q, model=model, context=context, pressure=pressure: (
                    model._elastic(q, context) - pressure * model._pressure_displacement(q, context)
                )
            )(expected.q)
            for model, context in zip((reference, candidate), contexts, strict=True)
        ]
        torch.testing.assert_close(forces[0], forces[1], atol=0, rtol=0)
        calls[0] = 0
        expected, expected_report = reference.advance(expected, 0.001, moved, pressure)
        reference_calls = calls[0]
        calls[0] = 0
        updated, report = candidate.advance(actual, 0.001, moved, pressure)
        # Exactly one redundant evaluation disappears per internal substep.
        assert reference_calls - calls[0] == 2
        assert torch.equal(actual.q, old_q) and torch.equal(actual.velocity, old_velocity)
        actual = updated
        torch.testing.assert_close(actual.q, expected.q, atol=0, rtol=0)
        torch.testing.assert_close(actual.velocity, expected.velocity, atol=0, rtol=0)
        assert report.keys() == expected_report.keys()
        for key in report:
            torch.testing.assert_close(report[key], expected_report[key], atol=0, rtol=0)
        assert report["finite"] and report["converged"] and report["admissible"]
        assert abs(float(report["energy_balance_error_j"])) < 1e-10


@pytest.mark.parametrize("kinematics", ("hinge_billow", "unilateral_columns"))
def test_reuse_cuda_graph_preserves_owned_outputs(kinematics):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.valves.valve_graph import PassiveValveGraphRunner

    reference, source = fixture(
        device="cuda:0", options=PassiveValveOptions(kinematics=kinematics, newton_iterations=2)
    )
    candidate = copy.copy(reference)
    candidate.gradient_backend = "reuse"
    runners = [PassiveValveGraphRunner([model], 0.001) for model in (reference, candidate)]
    histories = [(reference.initial_state(),), (candidate.initial_state(),)]
    saved = None
    for pressure in (100.0, -200.0):
        results = [
            runner.advance(old, 0.001, source, source.new_tensor([pressure]))
            for runner, old in zip(runners, histories, strict=True)
        ]
        expected, actual = results
        torch.testing.assert_close(actual[0][0].q, expected[0][0].q, atol=0, rtol=0)
        torch.testing.assert_close(actual[0][0].velocity, expected[0][0].velocity, atol=0, rtol=0)
        for key in expected[1][0]:
            torch.testing.assert_close(actual[1][0][key], expected[1][0][key], atol=0, rtol=0)
        if saved is not None:
            assert torch.equal(saved[0].q, saved[1])
        saved = actual[0][0], actual[0][0].q.clone()
        histories = [expected[0], actual[0]]


def test_system_propagates_reuse_to_guard_fallback_and_substep_models(tmp_path, monkeypatch):
    import cardioforger.valves.valve_graph as module

    supplied = {}
    for name in VALVE_NAMES:
        model, source = fixture(name)
        supplied[name] = tmp_path / f"{name}.npz"
        save_valve_geometry(supplied[name], model.definition)
    case = SimpleNamespace(
        nodes=source,
        initial_position=None,
        metadata={"fixture": "gradient-reuse"},
        cells=torch.empty((0, 4), dtype=torch.long),
        parameters=torch.empty((0, 11), dtype=torch.float64),
    )
    prepared = tmp_path / "prepared"
    prepare_valve_system(case, prepared, supplied=supplied)
    reference = PassiveValveSystem(prepared, case)
    system = PassiveValveSystem(prepared, case, gradient_backend="reuse")
    assert system.identity == reference.identity
    assert all(model.gradient_backend == "reference" for model in reference.models)
    assert all(model.gradient_backend == "reuse" for model in system.models)
    captures = []

    class FakeGraph:
        def __init__(self, models, dt_s, **kwargs):
            self.models, self.dt_s = models, dt_s
            captures.append(models)

        def advance(self, old, dt_s, position, pressures, *, newton_iterations=None):
            budget = newton_iterations or self.models[0].options.newton_iterations
            return old, [
                {
                    key: torch.tensor(value)
                    for key, value in {
                        "finite": True,
                        "converged": budget != 2,
                        "admissible": True,
                        "minimum_triangle_area_m2": 1.0,
                    }.items()
                }
                for model in self.models
            ]

    monkeypatch.setattr(module, "PassiveValveIterationGraphRunner", FakeGraph)
    old, loads = system.initial_state(), source.new_zeros(3)
    system._guarded_graph_advance(old, source, loads, 0.001)
    system._retry_one(0, old[0], source, loads[0], 0.001, 0.00025, graph=True)
    # The guarded trial and its full-budget fallback share one runner.
    assert len(captures) == 2
    assert all(model.gradient_backend == "reuse" for models in captures for model in models)
    assert system.guard_statistics == {"attempts": 1, "fallbacks": 1}
    with pytest.raises(ValueError, match="gradient backend"):
        PassiveValveSystem(prepared, case, gradient_backend="unknown")
    with pytest.raises(ValueError, match="gradient backend"):
        PassiveValveModel(model.definition, gradient_backend="unknown")
