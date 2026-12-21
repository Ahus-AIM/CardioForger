"""Electrical pipeline: commit/discard decisions and its small hooks.

CPU fixtures only. The CUDA execution (side stream, worker, snapshots) is checked against the
sequential control in full runs, not here.
"""

from types import MethodType, SimpleNamespace

import pytest
import torch

from cardioforger.coupling import ep_pipeline as module
from cardioforger.coupling.coarse_coupling import CoarseBloodFlow
from cardioforger.coupling.coupled import CoupledHeart
from cardioforger.electrical.electrophysiology import Electrophysiology


def test_default_tolerance_and_applicability():
    assert module.TOLERANCE == 3e-2
    cuda = SimpleNamespace(device=torch.device("cuda", 0))
    assert module.applies(SimpleNamespace(feedback=object(), electrical=cuda))
    assert not module.applies(SimpleNamespace(feedback=None, electrical=cuda))
    cpu = SimpleNamespace(device=torch.device("cpu"))
    assert not module.applies(SimpleNamespace(feedback=object(), electrical=cpu))


def test_constant_velocity_predictor():
    position = torch.tensor([[1.0, 2.0, 3.0]], dtype=torch.float64)
    velocity = torch.tensor([[0.5, -1.0, 2.0]], dtype=torch.float64)
    state = SimpleNamespace(mechanics=SimpleNamespace(position=position, velocity=velocity))
    torch.testing.assert_close(
        module.ElectricalPipeline._predict(state, 1e-3), position + 1e-3 * velocity
    )


class Stash:
    def __init__(self, log, name):
        self.log, self.name = log, name

    def restore(self):
        self.log.append(self.name)


def pipeline(*, tolerance=1e-2, observer=True):
    p = module.ElectricalPipeline.__new__(module.ElectricalPipeline)
    p.tolerance = tolerance
    p.counts = dict.fromkeys(
        (
            "launched",
            "committed",
            "recomputed_tolerance",
            "discarded_other",
            "worker_failures",
            "not_launched",
        ),
        0,
    )
    p._metric_host = torch.zeros(4, dtype=torch.float64)
    p._step_report = None
    p.replayed = []
    p.observer = (lambda buffer, time_s: p.replayed.append((buffer, time_s))) if observer else None
    return p


def accepted(time_s=0.803):
    position = torch.zeros(4, 3, dtype=torch.float64)
    return SimpleNamespace(time_s=time_s, mechanics=SimpleNamespace(position=position))


def speculation(state, metric=(1e-3, 2e-4, 1e-6), *, samples=None, sampled=True):
    log = []
    owner = SimpleNamespace(voltage=torch.zeros(3))
    spec = module._Speculation(
        time_s=state.time_s - 1e-3,
        dt=1e-3,
        position=state.mechanics.position.clone(),
        before=Stash(log, "before"),
    )
    spec.after = Stash(log, "after")
    spec.result_time_s = state.time_s
    spec.result_position = state.mechanics.position
    spec.versions = [(owner, "voltage", owner.voltage, owner.voltage._version)]
    spec.metric = torch.tensor(metric, dtype=torch.float64)
    spec.metric_ready = SimpleNamespace(synchronize=lambda: None)
    spec.samples = [] if samples is None else samples
    spec.sampled = sampled
    return spec, log, owner


def take(p, spec, state, dt=1e-3):
    p._metric_host[:3] = spec.metric
    p._pending = spec
    return p.take(None, state, dt)


def test_commit_restores_stash_and_replays_samples_in_native_order():
    p, state = pipeline(), accepted()
    first, second = torch.ones(3), torch.full((3,), 2.0)
    samples = [(0.80301, None), (0.80302, first), (0.80303, None), (0.80304, second)]
    spec, log, _ = speculation(state, samples=samples)
    assert take(p, spec, state)
    assert log == ["after"]
    assert [(time_s, buffer) for buffer, time_s in p.replayed] == samples
    assert p.counts["committed"] == 1
    assert p._step_report["committed"] is True
    assert p._step_report["feedback_metric"]["max_deformation_gradient_difference"] == 1e-3


def test_nothing_pending_runs_sequential_path():
    p, state = pipeline(), accepted()
    p._pending = None
    assert not p.take(None, state, 1e-3)
    assert p._step_report == {"speculated": False}


@pytest.mark.parametrize(
    "metric",
    ((1.1e-2, 1e-4, 1e-6), (1e-3, 1.1e-2, 1e-6)),
    ids=("deformation_gradient", "fibre_stretch"),
)
def test_tolerance_failure_recomputes(metric):
    p, state = pipeline(), accepted()
    spec, log, _ = speculation(state, metric=metric)
    assert not take(p, spec, state)
    assert log == []
    assert p._step_report["reason"] == "tolerance"
    assert p.counts["recomputed_tolerance"] == 1
    assert p.replayed == []


def test_nonfinite_metric_is_discarded():
    p, state = pipeline(tolerance=float("inf")), accepted()
    spec, log, _ = speculation(state, metric=(float("nan"), 0.0, 0.0))
    assert not take(p, spec, state)
    assert p._step_report["reason"] == "nonfinite_metric"
    assert log == []


def different_time(spec, state):
    state.time_s += 1e-3


def other_position(spec, state):
    state.mechanics.position = state.mechanics.position.clone()


def other_interval(spec, state):
    spec.dt = 2e-3


def foreign_write(spec, state):
    spec.versions[0][0].voltage.add_(1)


def rebound(spec, state):
    spec.versions[0][0].voltage = torch.zeros(3)


def worker_error(spec, state):
    spec.after = None
    spec.error = "worker_failed: RuntimeError: x"


@pytest.mark.parametrize(
    ("change", "reason"),
    (
        (different_time, "different_accepted_state"),
        (other_position, "different_accepted_state"),
        (other_interval, "different_accepted_state"),
        (foreign_write, "foreign_ep_write"),
        (rebound, "foreign_ep_write"),
        (worker_error, "worker_failed: RuntimeError: x"),
    ),
)
def test_any_other_state_discards_and_never_restores(change, reason):
    p, state = pipeline(), accepted()
    spec, log, _ = speculation(state, samples=[(0.80301, torch.ones(3))])
    change(spec, state)
    assert not take(p, spec, state)
    assert log == []
    assert p._step_report["reason"] == reason
    assert p.counts["discarded_other"] == 1
    assert p.replayed == []


def test_ecg_samples_are_never_dropped_or_invented():
    p, state = pipeline(observer=False), accepted()
    spec, log, _ = speculation(state, samples=[(0.80301, torch.ones(3))])
    assert not take(p, spec, state)
    assert p._step_report["reason"] == "no_ecg_observer"
    p, state = pipeline(), accepted()
    spec, log, _ = speculation(state, samples=[(0.80301, None)], sampled=False)
    assert not take(p, spec, state)
    assert p._step_report["reason"] == "no_ecg_samples"
    assert log == []


def test_recorder_sample_grid_matches_observed_sample_ticks():
    from cardioforger.ecg.recorder import ECGRecorder, ticks

    recorder = ECGRecorder.__new__(ECGRecorder)
    recorder.origin_tick, recorder.period_tick = ticks(0.0002), ticks(0.001)
    sampled = [n for n in range(80250, 80450) if recorder.is_sample_time(n * 1e-5)]
    assert sampled == [80320, 80420]


def test_electrophysiology_advance_update_and_after_update_hooks():
    ep = Electrophysiology.__new__(Electrophysiology)
    ep.dt_seconds = 1e-5
    ep.relative_residual = torch.tensor(0.0)
    ep.requested_steps = 100
    ep.steps = 100
    ep.clock_mode = "endpoint"
    ep.voltage = torch.zeros(2)
    calls = []

    def default_step():
        raise AssertionError("advance must use the supplied update")

    def update():
        ep.steps += 1
        ep.relative_residual = torch.tensor(float(ep.steps))
        calls.append(("update", ep.steps))

    ep.step = default_step
    ep.advance(1e-4, update=update, after_update=lambda: calls.append(("after", ep.steps)))
    assert calls == [
        item for step in range(101, 111) for item in (("update", step), ("after", step))
    ]
    assert float(ep.interval_relative_residual) == 110.0


class Chamber:
    def __init__(self, log):
        self.log = log

    def operators(self, position):
        self.log.append(position)
        return object()


def flow():
    f = CoarseBloodFlow.__new__(CoarseBloodFlow)
    f.log = []
    f.chambers = (Chamber(f.log), Chamber(f.log))
    return f


def test_prepared_operators_are_used_once_for_the_same_position():
    f, position = flow(), torch.zeros(3, 3)
    f.prepare_operators(position)
    prepared = f._prepared_operators[2]
    assert f._step_operators(position) is prepared
    assert len(f.log) == 2
    fresh = f._step_operators(position)  # a retry rebuilds them
    assert fresh is not prepared and len(f.log) == 4


@pytest.mark.parametrize("change", ("other_tensor", "in_place"))
def test_prepared_operators_never_serve_another_position(change):
    f, position = flow(), torch.zeros(3, 3)
    f.prepare_operators(position)
    prepared = f._prepared_operators[2]
    if change == "in_place":
        position.add_(1.0)
    else:
        position = position.clone()
    assert f._step_operators(position) is not prepared
    assert f._prepared_operators is None


def test_coarse_flow_operators_are_built_before_the_electrical_interval():
    order = []
    heart = CoupledHeart.__new__(CoupledHeart)
    heart.mechanical_dt_seconds = 1e-3
    heart.feedback = None
    heart.coarse_flow = SimpleNamespace(
        prepare_operators=lambda position: order.append(("operators", position))
    )
    heart.electrical = SimpleNamespace(advance=lambda dt: order.append(("ep", dt)))
    heart._pressure_stopping_options = lambda: None
    heart.validate_timestep = lambda dt: None
    heart._advance_with_current_electrical = MethodType(
        lambda self, state, dt: order.append(("mechanics", dt)) or "result", heart
    )
    state = SimpleNamespace(
        coarse_flow=object(),
        preloading_finished=True,
        mechanics=SimpleNamespace(position=torch.zeros(2, 3)),
    )
    assert heart.advance(state) == "result"
    names = [name for name, _ in order]
    assert names == ["operators", "ep", "mechanics"]


@pytest.mark.parametrize(
    ("retry_count", "serial", "closed", "reason"),
    (
        (0, False, False, None),
        (1, False, False, "retry_attempt"),
        (0, True, False, "shell_capture_interval"),
        (0, False, True, "closed"),
    ),
)
def test_no_speculation_beside_graph_capture_or_after_close(retry_count, serial, closed, reason):
    p = pipeline()
    p._closed = closed
    heart = SimpleNamespace(
        last_step_retry_count=retry_count,
        shell_overlap=SimpleNamespace(serial_interval=serial),
    )
    assert p.eligible(heart, 1e-3) == reason
