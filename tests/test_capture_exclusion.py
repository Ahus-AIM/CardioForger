"""First-use graph captures wait for the concurrent CUDA workers (core/capture_exclusion.py).

Regression for the from-rest launch failure: the speculative electrical
worker issued CUDA calls while the main thread captured the mechanical linear-solve graph in
global capture mode, which invalidated the capture (cudaErrorStreamCaptureInvalidated, 901).
"""

import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cardioforger.core import capture_exclusion as module
from cardioforger.coupling import ep_pipeline

SOURCE = Path(module.__file__).resolve().parents[2]


@pytest.fixture
def worker_pool():
    owner = object()
    state = SimpleNamespace(future=None)
    module.register(owner, lambda: state.future)
    with ThreadPoolExecutor(max_workers=1) as pool:
        yield pool, state
    module.unregister(owner)


def test_capture_waits_until_the_running_worker_has_finished(worker_pool, capsys):
    pool, state = worker_pool
    started, release, finished = threading.Event(), threading.Event(), threading.Event()

    def task():
        with module.worker():
            started.set()
            release.wait(10)
            finished.set()

    state.future = pool.submit(task)
    assert started.wait(10)
    threading.Timer(0.05, release.set).start()
    waited = module.quiesce("test.site")
    assert finished.is_set()
    assert waited > 0
    line = json.loads(capsys.readouterr().out)
    assert line["graph_capture_waited_for_worker"]["site"] == "test.site"
    # Nothing runs any more: no wait and no log line.
    assert module.quiesce("test.site") == 0.0
    state.future = None
    assert module.quiesce("test.site") == 0.0
    assert capsys.readouterr().out == ""


def test_a_capture_made_by_the_worker_itself_never_waits(worker_pool):
    pool, state = worker_pool
    ready = threading.Event()

    def task():
        with module.worker():
            ready.wait(10)  # until this task's own future is the registered one
            return module.quiesce("test.worker")

    state.future = pool.submit(task)
    ready.set()
    assert state.future.result(timeout=10) == 0.0


def test_a_failed_worker_does_not_raise_at_the_capture(worker_pool):
    pool, state = worker_pool

    def task():
        raise RuntimeError("stays with the owner of the worker")

    state.future = pool.submit(task)
    module.quiesce("test.failed")
    with pytest.raises(RuntimeError, match="stays with the owner"):
        state.future.result()


def test_pipeline_exposes_its_active_interval_and_reports_an_aborted_worker(capsys):
    pipeline = ep_pipeline.ElectricalPipeline.__new__(ep_pipeline.ElectricalPipeline)
    pipeline._active = None
    assert pipeline._running() is None
    with ThreadPoolExecutor(max_workers=1) as pool:

        def fail():
            raise RuntimeError("operation not permitted when stream is capturing")

        future = pool.submit(fail)
        restored = []
        pipeline._active = SimpleNamespace(
            future=future, before=SimpleNamespace(restore=lambda: restored.append(True))
        )
        assert pipeline._running() is future
        pipeline.counts = {"discarded_other": 0, "worker_failures": 0}
        pipeline._device = None
        stream = SimpleNamespace(wait_stream=lambda other: None)
        original = torch.cuda.current_stream
        torch.cuda.current_stream = lambda device=None: stream
        pipeline._stream = stream
        try:
            pipeline.abort(None)
        finally:
            torch.cuda.current_stream = original
    assert restored == [True]
    assert pipeline.counts == {"discarded_other": 1, "worker_failures": 1}
    line = json.loads(capsys.readouterr().out)
    assert "not permitted when stream is capturing" in line["ep_pipeline_worker_failure"]


# Heart-stage modules that capture CUDA graphs while a worker can run. Each must wait first.
_CAPTURE = re.compile(r"torch\.cuda\.graph\(|cudaStreamBeginCaptureToGraph\(")
_SETUP_ONLY = {
    # Equilibrium preparation of the passive valves: before any worker exists.
    "cardioforger/valves/passive_valves.py",
    # Float32KrylovLinearSolve: every capture is inside ConditionalLinearSolve.__init__.
    "cardioforger/mechanics/mechanical_krylov_fp32.py",
    # AuditedFloat32DiffusionSolve builds FusedScalarDiffusionSolve (which waits) first.
    "cardioforger/electrical/ep_linear_fp32.py",
}
_SHELL_RUNNERS = (
    "cardioforger/components/fused_shell.py",
    "cardioforger/components/leaflet_shell.py",
    "cardioforger/components/shell_rounded_device.py",
    "cardioforger/components/shell_rounded_execution.py",
    "cardioforger/components/shell_world_state.py",
)


def test_every_heart_stage_capture_site_waits_for_the_workers():
    folders = ("coupling", "electrical", "mechanics", "solvers", "valves")
    paths = [
        path
        for folder in folders
        for path in sorted((SOURCE / "cardioforger" / folder).glob("*.py"))
    ]
    paths += [SOURCE / name for name in _SHELL_RUNNERS]
    capturing = [path for path in paths if _CAPTURE.search(path.read_text())]
    assert len(capturing) >= 12
    missing = [
        str(path.relative_to(SOURCE))
        for path in capturing
        if str(path.relative_to(SOURCE)) not in _SETUP_ONLY
        and "capture_exclusion.quiesce(" not in path.read_text()
    ]
    assert missing == []


# Runs in a child process: an invalidated capture leaves the CUDA context of the process unfit
# for later captures (a later test aborts), exactly why the stage could not continue either.
_CUDA_CASE = r"""
import json, os, sys, threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from cardioforger.core import capture_exclusion as module

exclusive = sys.argv[1] == "exclusive"
device = torch.device("cuda", 0)
values = torch.ones(1 << 16, device=device, dtype=torch.float64)
side, capture_stream = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
with torch.cuda.stream(capture_stream):
    (values * 3).sum()
torch.cuda.synchronize(device)
go, attempted = threading.Event(), threading.Event()
outcome = {}


def task():
    with module.worker(), torch.cuda.stream(side):
        go.wait(10)
        try:
            # As purkinje.py in the failing launch: a new tensor and a host read.
            outcome["worker"] = float((values * 2).sum().cpu())
        except RuntimeError as error:
            outcome["worker"] = str(error).splitlines()[0]
        finally:
            attempted.set()


state = SimpleNamespace(future=None)
module.register(state, lambda: state.future)
pool = ThreadPoolExecutor(max_workers=1)
state.future = pool.submit(task)
if exclusive:
    # The worker's interval ends by itself; the capture starts after it.
    threading.Timer(0.05, go.set).start()
    outcome["waited"] = module.quiesce("test.cuda") > 0
graph = torch.cuda.CUDAGraph()
try:
    with torch.cuda.graph(graph, stream=capture_stream):
        total = (values * 3).sum()
        if not exclusive:
            go.set()
            assert attempted.wait(10)
    graph.replay()
    outcome["main"] = float(total)
except RuntimeError as error:
    outcome["main"] = str(error).splitlines()[0]
print("OUTCOME " + json.dumps(outcome), flush=True)
os._exit(0)
"""


def _capture_beside_worker(mode):
    """Main thread captures in global mode beside a registered worker that allocates."""
    done = subprocess.run(
        [sys.executable, "-c", _CUDA_CASE, mode],
        env={**os.environ, "PYTHONPATH": str(SOURCE.parent)},
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )
    lines = [line for line in done.stdout.splitlines() if line.startswith("OUTCOME ")]
    assert lines, done.stdout + done.stderr
    return json.loads(lines[-1].removeprefix("OUTCOME "))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA stream capture")
def test_global_capture_survives_a_cuda_worker_only_with_the_exclusion():
    # The cause, forced: a worker call during the open capture is refused and invalidates it.
    outcome = _capture_beside_worker("concurrent")
    assert "not permitted when stream is capturing" in outcome["worker"]
    assert "previous error during capture" in outcome["main"]
    # The fix: the capture waits for the worker's interval, and both complete.
    outcome = _capture_beside_worker("exclusive")
    assert outcome == {"waited": True, "worker": 2.0 * (1 << 16), "main": 3.0 * (1 << 16)}
