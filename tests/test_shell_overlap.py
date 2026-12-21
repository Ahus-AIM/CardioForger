"""CPU scheduling/rollback fixtures: actual CUDA equivalence remains a separate check."""

from contextlib import nullcontext
from threading import Event
from types import SimpleNamespace

import pytest
import torch

from cardioforger.coupling import shell_overlap as module


class FakeStream:
    def __init__(self, device=None):
        self.waits = []
        self.syncs = 0

    def wait_stream(self, stream):
        self.waits.append(stream)

    def synchronize(self):
        self.syncs += 1


class FakeShell:
    def __init__(self):
        self.device = torch.device("cuda:0")
        self.papillary_follow = None
        self.follows_heart_positions = False
        self.physical_configuration = {"law": "unchanged"}
        self.elapsed_s = 1.6
        self.last_time_s = None
        self.rows = []
        self.areas = torch.ones(2, dtype=torch.float64)
        self.started, self.release, self.completed = Event(), Event(), Event()
        self.calls = 0
        self.valves = {
            "aortic": {
                "x": torch.ones(1, 3, 3, dtype=torch.float64),
                "v": torch.zeros(1, 3, 3, dtype=torch.float64),
                "pressure": torch.zeros(1, dtype=torch.float64),
                "snapshot": None,
                "frames": [],
                "shell": SimpleNamespace(
                    moving_supports=False, native_wall=None, commissural_fusion=None
                ),
            }
        }

    def advance(self, pressure, dt, time_s):
        self.started.set()
        assert self.release.wait(2)
        self.calls += 1
        entry = self.valves["aortic"]
        entry["snapshot"] = (entry["x"].clone(), entry["v"].clone())
        entry["x"].add_(pressure[0])
        entry["v"].add_(2)
        entry["pressure"].fill_(pressure[0])
        entry["frames"].append(entry["x"].numpy().copy())
        self.rows.append([time_s + dt])
        self.elapsed_s += dt
        self.last_time_s = time_s
        self.snapshot_rows = len(self.rows) - 1
        self.areas.add_(pressure[0])
        self.completed.set()
        return self.areas.clone()

    def state_dict(self):
        assert self.completed.is_set()
        return {"areas": self.areas.clone()}

    def load_state_dict(self, state):
        self.areas.copy_(state["areas"])

    def finalize(self):
        return self.areas.clone()


class FakeHeart:
    def __init__(self, shell, *, ep_failure=False, suffix_failure=False, consume=True):
        self.coarse_flow = SimpleNamespace(
            area_override=shell,
            override_area_coupling="lagged",
            last_report={"leaflet_pressure_pa_mv_tv_av": torch.tensor([3.0, 0, 0])},
        )
        self.shell = shell
        self.ep_failure = ep_failure
        self.suffix_failure = suffix_failure
        self.consume = consume
        self.electrical = SimpleNamespace(advance=self.ep)

    def ep(self, dt):
        assert self.shell.started.wait(2)
        self.shell.release.set()
        if self.ep_failure:
            raise ValueError("EP failure")

    def _advance_with_current_electrical(self, state, dt):
        result = (
            self.coarse_flow.area_override.advance(
                self.coarse_flow.last_report["leaflet_pressure_pa_mv_tv_av"], dt, state.time_s
            )
            if self.consume
            else None
        )
        if self.suffix_failure:
            raise ValueError("mechanical failure")
        return result


@pytest.fixture
def scheduling(monkeypatch):
    producer = FakeStream()
    monkeypatch.setattr(module, "ShellHeartValves", FakeShell)
    monkeypatch.setattr(module.torch.cuda, "Stream", FakeStream)
    monkeypatch.setattr(module.torch.cuda, "current_stream", lambda device: producer)
    monkeypatch.setattr(module.torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(module.torch.cuda, "stream", lambda stream: nullcontext())
    return producer


def test_shell_overlaps_ep_and_result_is_consumed_exactly_once(scheduling):
    shell = FakeShell()
    heart = FakeHeart(shell)
    with module.LaggedShellOverlap(heart) as controller:
        assert (
            heart.coarse_flow.area_override.physical_configuration is shell.physical_configuration
        )
        result = controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        torch.testing.assert_close(result, torch.full((2,), 4.0, dtype=torch.float64))
        assert shell.calls == 1 and shell.completed.is_set()
        assert controller._future is None
        assert controller._stream.syncs >= 1
        assert scheduling.waits[-1] is controller._stream
    assert heart.coarse_flow.area_override is shell
    assert not hasattr(heart, "shell_overlap")


@pytest.mark.parametrize("failure", ["ep_failure", "suffix_failure"])
def test_any_advance_error_joins_worker_before_restoring_raw_shell_state(scheduling, failure):
    shell = FakeShell()
    heart = FakeHeart(shell, **{failure: True})
    entry = shell.valves["aortic"]
    before_x, before_v = entry["x"].clone(), entry["v"].clone()
    with module.LaggedShellOverlap(heart) as controller:
        with pytest.raises(ValueError, match="failure"):
            controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        assert shell.completed.is_set()
        assert controller._future is None
        torch.testing.assert_close(entry["x"], before_x)
        torch.testing.assert_close(entry["v"], before_v)
        assert shell.rows == [] and entry["frames"] == [] and entry["snapshot"] is None
        assert shell.elapsed_s == 1.6 and shell.last_time_s is None
        assert not hasattr(shell, "snapshot_rows")
        assert entry["pressure"].item() == 0
        torch.testing.assert_close(shell.areas, torch.ones(2, dtype=torch.float64))


def test_worker_exception_prevents_success_and_does_not_leave_pending_work(scheduling):
    shell = FakeShell()
    heart = FakeHeart(shell)

    def failed(*args):
        shell.started.set()
        assert shell.release.wait(2)
        shell.valves["aortic"]["x"].fill_(9)
        raise OSError("shell failed")

    shell.advance = failed
    with module.LaggedShellOverlap(heart) as controller:
        with pytest.raises(OSError, match="shell failed"):
            controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        assert controller._future is None
        assert shell.valves["aortic"]["x"].eq(1).all()


def test_missing_consumer_fails_closed_and_rolls_back(scheduling):
    shell = FakeShell()
    heart = FakeHeart(shell, consume=False)
    with module.LaggedShellOverlap(heart) as controller:
        with pytest.raises(RuntimeError, match="did not consume"):
            controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        assert shell.rows == [] and shell.valves["aortic"]["x"].eq(1).all()


def test_only_lagged_static_fixed_frame_shells_can_install(scheduling):
    shell = FakeShell()
    shell.papillary_follow = {"moving": True}
    heart = FakeHeart(shell)
    with pytest.raises(ValueError, match="papillary"):
        module.LaggedShellOverlap(heart)
    assert heart.coarse_flow.area_override is shell and not hasattr(heart, "shell_overlap")
    shell.papillary_follow = None
    heart.coarse_flow.override_area_coupling = "secant"
    with pytest.raises(ValueError, match="lagged"):
        module.LaggedShellOverlap(heart)


def test_sequential_pressure_retry_retains_original_advance_contract(scheduling):
    shell = FakeShell()
    heart = FakeHeart(shell)
    with module.LaggedShellOverlap(heart) as controller:
        controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        # No new EP interval/worker is started for pressure-only retries.
        result = controller.advance(torch.tensor([2.0, 0, 0]), 0.001, 1.6)
        assert shell.calls == 2
        torch.testing.assert_close(result, torch.full((2,), 6.0, dtype=torch.float64))


def test_lazy_graph_capture_uses_one_original_sequential_interval(scheduling):
    shell = FakeShell()
    heart = FakeHeart(shell)

    class LazyRunner:
        graph = None

        def run(self):
            self.graph = object()

    owner = LazyRunner()
    shell.valves["aortic"]["run"] = owner.run
    original = shell.advance

    def capture_then_advance(*args):
        owner.run()
        return original(*args)

    shell.advance = capture_then_advance
    shell.release.set()
    heart.electrical.advance = lambda dt: None
    with module.LaggedShellOverlap(heart) as controller:
        controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        assert owner.graph is not None and shell.calls == 1
        assert controller._producer is None  # No worker stream or speculative launch.
        heart.electrical.advance = heart.ep
        controller.advance_heart(heart, SimpleNamespace(time_s=1.601), 0.001)
        assert controller._producer is not None and shell.calls == 2


@pytest.mark.parametrize("block_steps", [3, 5, 8])
def test_only_a_tail_used_by_this_interval_requires_serial_capture(scheduling, block_steps):
    shell = FakeShell()
    heart = FakeHeart(shell)

    class Runner:
        def __init__(self, graph=None):
            self.graph = graph

        def run(self):
            self.graph = object()

    main, tail = Runner(None if block_steps == 8 else object()), Runner()
    entry = shell.valves["aortic"]
    entry["shell"].options = SimpleNamespace(dt_s=0.0002)
    entry.update(rounded=True, block_steps=block_steps, run=main.run, tail=(tail.run,))
    original = shell.advance

    def capture_needed_then_advance(pressure, dt, time_s):
        if round(dt / entry["shell"].options.dt_s) % block_steps:
            tail.run()
        return original(pressure, dt, time_s)

    shell.advance = capture_needed_then_advance
    used = 5 % block_steps != 0
    if used:
        shell.release.set()
        heart.electrical.advance = lambda dt: None
    with module.LaggedShellOverlap(heart) as controller:
        assert controller._requires_serial(0.001) is used
        controller.advance_heart(heart, SimpleNamespace(time_s=1.6), 0.001)
        assert (controller._producer is None) is used
        assert (tail.graph is not None) is used
        assert not controller._requires_serial(0.001)
        heart.electrical.advance = heart.ep
        controller.advance_heart(heart, SimpleNamespace(time_s=1.601), 0.001)
        assert controller._producer is not None and shell.calls == 2
