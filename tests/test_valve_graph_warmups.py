"""Graph setup policy stays explicit and outside accepted physical identity."""

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cardioforger.coupling.coupled import CoupledHeart
from cardioforger.valves.passive_valves import PassiveValveOptions
from cardioforger.valves.valve_graph import PassiveValveGraphRunner
from cardioforger.valves.valve_system import PassiveValveSystem, prepare_valve_system


@pytest.fixture
def prepared_heart(tmp_path):
    from test_valve_integration import fixture_heart

    from cardioforger.valves.valve_geometry import save_valve_geometry

    heart, state = fixture_heart()
    heart.case.cells = torch.empty((0, 4), dtype=torch.long)
    heart.case.parameters = torch.empty((0, 11), dtype=torch.float64)
    supplied = {}
    for model in heart.passive_valves.models:
        name = model.definition.name
        supplied[name] = tmp_path / f"{name}.npz"
        save_valve_geometry(supplied[name], model.definition)
    path = tmp_path / "prepared"
    prepare_valve_system(
        heart.case, path, supplied=supplied, options=PassiveValveOptions(newton_iterations=12)
    )
    return heart, state, path


@pytest.mark.parametrize("warmups", [0, 3, -1, 1.0, 2.0, True, None, "1"])
def test_invalid_setup_count_rejected_before_loading_or_cuda(warmups):
    with pytest.raises(ValueError, match="graph warmups"):
        PassiveValveSystem("unused", None, graph_warmups=warmups)
    with pytest.raises(ValueError, match="graph warmups"):
        PassiveValveGraphRunner([], 0.001, warmups=warmups)
    with pytest.raises(ValueError, match="graph warmups"):
        CoupledHeart.enable_passive_valves(
            SimpleNamespace(case=None), "unused", graph_warmups=warmups
        )


@pytest.mark.parametrize("selected", [None, 1, 2])
def test_count_reaches_guard_full_and_retry_captures(prepared_heart, monkeypatch, selected):
    import cardioforger.valves.valve_graph as module

    heart, _, prepared = prepared_heart
    choice = {} if selected is None else {"graph_warmups": selected}
    system = CoupledHeart.enable_passive_valves(
        heart, prepared, backend="cuda_graph_guarded", trial_recovery="substep", **choice
    )
    expected = 2 if selected is None else selected
    assert system.graph_warmups == expected
    captures = []

    class FakeGraph:
        def __init__(self, models, dt_s, *, warmups, **kwargs):
            self.models, self.dt_s = models, dt_s
            captures.append(
                (warmups, models[0].options.newton_iterations, models[0].options.max_internal_dt_s)
            )

        def advance(self, old, dt_s, position, pressures, *, newton_iterations=None):
            budget = newton_iterations or self.models[0].options.newton_iterations
            return old, [
                {
                    "finite": torch.tensor(True),
                    "admissible": torch.tensor(True),
                    "converged": torch.tensor(
                        budget != 2
                        and (
                            model.definition.name != "mitral"
                            or model.options.max_internal_dt_s < 0.001
                        )
                    ),
                    "residual": torch.tensor(1e-5),
                    "minimum_triangle_area_m2": torch.tensor(1e-6),
                }
                for model in self.models
            ]

    monkeypatch.setattr(module, "PassiveValveIterationGraphRunner", FakeGraph)
    old = system.initial_state()
    source = heart.case.nodes
    result = system.advance_with_pressures(old, source, source.new_zeros(3), 0.001, check=False)
    # One per-iteration runner serves the guarded trial and the full budget; the
    # finer-step retry captures its own.
    assert captures == [(expected, 12, 0.001), (expected, 12, 0.00025)]
    assert all(system._report_checks(system.last_diagnostics))
    assert all(a is b for a, b in zip(result, old, strict=True))
    system.advance_with_pressures(old, source, source.new_zeros(3), 0.001, check=False)
    assert len(captures) == 2  # Replays reuse capture buffers regardless of selection.


@pytest.mark.parametrize("selected", [1, 2])
def test_setup_selection_preserves_checkpoint_identity_and_history(
    prepared_heart, tmp_path, selected
):
    from test_valve_integration import assert_old_histories_equal, fixture_heart

    from cardioforger.core.checkpoint import (
        configuration_identity,
        load_checkpoint,
        save_checkpoint,
    )

    source, original, prepared = prepared_heart
    CoupledHeart.enable_passive_valves(source, prepared, backend="eager")
    target, _ = fixture_heart(fill=-999)
    CoupledHeart.enable_passive_valves(target, prepared, backend="eager", graph_warmups=selected)
    assert source.passive_valves.graph_warmups == 2
    assert target.passive_valves.graph_warmups == selected
    assert configuration_identity(source) == configuration_identity(target)
    path = tmp_path / "checkpoint.pt"
    save_checkpoint(path, source, original)
    restored = load_checkpoint(path, target)
    assert_old_histories_equal(target, source, restored, original)
    for a, b in zip(restored.passive_valves, original.passive_valves, strict=True):
        assert torch.equal(a.q, b.q) and torch.equal(a.velocity, b.velocity)
    assert target.run_id == source.run_id
    assert not hasattr(target, "passive_valve_fork_provenance")


@pytest.mark.parametrize("selected", [None, "1", "2", "0", "3"])
def test_cli_defaults_and_bounded_choices(monkeypatch, selected):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(
        cli, "simulate", lambda args: captured.append(args.passive_valve_graph_warmups) or 0
    )
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(("--" + flag, "/unused"))
    if selected is not None:
        argv.extend(("--passive-valve-graph-warmups", selected))
    if selected in ("0", "3"):
        with pytest.raises(SystemExit):
            cli.main(argv)
    else:
        assert cli.main(argv) == 0
        assert captured == [2 if selected is None else int(selected)]


@pytest.mark.parametrize("warmups", [1, 2])
def test_cli_forwards_and_records_execution_policy_on_success_and_failure(
    tmp_path, monkeypatch, warmups
):
    from test_checkpoint import accepted_state, fake_heart

    import cardioforger.cli as cli
    import cardioforger.core.case as case_module
    import cardioforger.core.checkpoint as checkpoint_module
    import cardioforger.coupling.coupled as coupled_module
    import cardioforger.coupling.mapping as mapping_module
    import cardioforger.electrical.electrophysiology as ep_module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda *_: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda *_: "CPU test double")
    heart = fake_heart(feedback=False, contact=False)
    heart.case.cells = torch.zeros((2, 4), dtype=torch.int64)
    heart.mechanics = SimpleNamespace()
    heart.electrical.count = 5
    heart.last_diagnostics = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    heart.postdamping_volume_mismatch = torch.tensor(0.0)
    heart.initial_state = accepted_state
    heart.coarse_flow = SimpleNamespace(report=lambda: {})
    calls = []

    def enable(prepared, **kwargs):
        count = kwargs.get("graph_warmups", 2)
        calls.append(count)
        heart.passive_valves = SimpleNamespace(
            graph_warmups=count,
            backend="eager",
            last_diagnostics=[{"finite": torch.tensor(True)} for _ in range(3)],
        )

    heart.enable_passive_valves = enable
    steps = [0]

    def step(state, **kwargs):
        steps[0] += 1
        if steps[0] == 2:
            raise RuntimeError("test rejection")
        return replace(state, time_s=state.time_s + 0.001)

    heart.step = step

    def constructor(*args, **kwargs):
        for name in ("pressure_globalization", "pressure_stopping", "retry_policy"):
            setattr(heart, name, kwargs[name])
        return heart

    monkeypatch.setattr(case_module, "load_case", lambda *a, **k: heart.case)
    monkeypatch.setattr(
        ep_module.Electrophysiology, "from_prepared", lambda *a, **k: heart.electrical
    )
    monkeypatch.setattr(mapping_module, "load_ep_mapping", lambda *a: None)
    monkeypatch.setattr(coupled_module, "CoupledHeart", constructor)
    monkeypatch.setattr(
        checkpoint_module, "configuration_identity", lambda *a: {"physical": "unchanged"}
    )
    monkeypatch.setattr(
        checkpoint_module, "save_checkpoint", lambda path, *a: path.write_text("checkpoint")
    )
    monkeypatch.setattr(cli, "export_frame", lambda *a, **k: None)
    args = SimpleNamespace(
        case=tmp_path,
        electrical=tmp_path,
        mapping=tmp_path,
        settings=tmp_path / "settings.xml",
        output=tmp_path / "run",
        device="cpu",
        steps=2,
        coupling_iterations=8,
        linear_iterations=240,
        newton_iterations=4,
        electrical_iterations=32,
        cuda_graphs=False,
        retry_on_failure=False,
        checkpoint_every=1,
        export_every=1,
        physics_mode="corrected",
        no_contact=True,
        feedback=None,
        resume=None,
        passive_valves=tmp_path,
        passive_valve_graph_warmups=warmups,
    )
    with pytest.raises(RuntimeError, match="test rejection"):
        cli.simulate(args)
    assert calls == [warmups]
    metrics = json.loads((args.output / "metrics.json").read_text())
    assert metrics["passive_valve_graph_warmups"] == warmups
    assert metrics["steps"][0]["passive_valve_graph_warmups"] == warmups
    assert metrics["configuration"] == {"physical": "unchanged"}
    failure = json.loads((args.output / "failure.json").read_text())
    assert failure["passive_valve_graph_warmups"] == warmups
    assert failure["accepted_steps_this_segment"] == 1


@pytest.mark.parametrize("warmups", [2, 1])
def test_selected_warmups_capture_in_fresh_cuda_process(warmups):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    code = """
import sys
import torch
from test_passive_valves import fixture
from cardioforger.valves.passive_valves import PassiveValveOptions
from cardioforger.valves.valve_graph import PassiveValveGraphRunner
torch.set_num_threads(2)
model, source = fixture(
    "mitral", device="cuda:0",
    options=PassiveValveOptions(kinematics="unilateral_columns", newton_iterations=12),
)
model.gradient_backend = "reuse"
runner = PassiveValveGraphRunner([model], .001, source_position=source, warmups=int(sys.argv[1]))
assert runner.configuration_metadata["warmup_evaluations"] == int(sys.argv[1])
old = model.initial_state()
saved = None
for index, pressure in enumerate((100., -200.)):
    moved = source.clone()
    moved[:, 0] *= 1 + index * .001
    states, reports = runner.advance([old], .001, moved, source.new_tensor([pressure]))
    expected, diagnostic = model.advance(old, .001, moved, pressure)
    torch.testing.assert_close(states[0].q, expected.q, atol=0, rtol=0)
    torch.testing.assert_close(states[0].velocity, expected.velocity, atol=0, rtol=0)
    for key, value in reports[0].items():
        torch.testing.assert_close(value, diagnostic[key], atol=0, rtol=0, equal_nan=True)
    if saved is not None:
        assert torch.equal(saved[0].q, saved[1])
        assert torch.equal(saved[0].velocity, saved[2])
    saved = states[0], states[0].q.clone(), states[0].velocity.clone()
    old = states[0]
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(
        [str(Path(__file__).parent), str(Path(__file__).parents[1] / "src")]
    )
    result = subprocess.run(
        [sys.executable, "-c", code, str(warmups)],
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.fixture(autouse=True)
def current_record_writer(monkeypatch):
    from beat_record_support import stub_orchestration_writer

    stub_orchestration_writer(monkeypatch)
