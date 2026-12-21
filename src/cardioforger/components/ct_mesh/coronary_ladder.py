"""The coronary ladder tried ahead in worker processes, taken in the serial ladder's order.

The solid field of the heart (1.5 GB map and 4.5 GB gradient on a whole-heart grid) is made once in
``out/seat/field.npz`` as before, and the workers memory-map one uncompressed copy of it
(``coronary_graph.write_shared_field``, scratch under ``out/.ladder``, removed afterwards).

Processes are spawned (no forked CUDA state) and inherit the thread settings of the caller:
``OMP_NUM_THREADS``, ``MKL_NUM_THREADS`` and ``OPENBLAS_NUM_THREADS`` are fixed in every worker
(unset ones to the cores of the job) and recorded in ``parallel.threads``. All workers share the
caller's CUDA device (``CUDA_VISIBLE_DEVICES`` is inherited); each holds its own CUDA context and
screening structures of the heart.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import json
import multiprocessing
import os
import queue
import shutil
import threading
import time
import traceback
from pathlib import Path

from . import coronary_chain, coronary_vein_match
from . import coronary_graph as G

SCRATCH = ".ladder"
THREAD_VARIABLES = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
POLL_S = 2.0
GENERATION_FILES = ("tree.json", "attachment.npz", "territories.npz", "coronaries.vtp")
"""What the generation of a seed leaves in its folder; the rest is the work of its chain."""


class CoronaryLadderError(RuntimeError):
    """A worker of the ladder died (killed, out of memory) or the parallel ladder cannot run; this
    is no outcome of a seed and is never recorded as one."""


class _Lines(io.TextIOBase):
    """Collects what a worker prints, line by line, for the log in the ladder's order."""

    def __init__(self, lines):
        self.lines, self._part = lines, ""

    def writable(self):
        return True

    def write(self, text):
        self._part += text
        *done, self._part = self._part.split("\n")
        self.lines.extend(done)
        return len(text)

    def finish(self):
        if self._part:
            self.lines.append(self._part)
            self._part = ""


def thread_settings(cores, workers):
    """Share the job's CPU allowance, respecting smaller explicit thread limits."""
    budget = max(1, cores // workers)
    limits = {}
    for key in THREAD_VARIABLES:
        value = os.environ.get(key, "").split(",")[0].strip()
        limits[key] = (
            str(min(budget, int(value))) if value.isdecimal() and int(value) else str(budget)
        )
    return limits


@contextlib.contextmanager
def _environment(values):
    saved = {k: os.environ.get(k) for k in values}
    os.environ.update(values)
    try:
        yield
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _prepare_folder(ladder, chain_out):
    """The chain folder of a worker: the cached field of ``out`` linked in (a stage that sees the
    field and its receipt reuses it, as every rung after the first of the serial ladder does)."""
    chain_out = Path(chain_out)
    (chain_out / "seat").mkdir(parents=True, exist_ok=True)
    (chain_out / "stages").mkdir(exist_ok=True)
    field = chain_out / "seat" / "field.npz"
    if not field.is_symlink() and not field.exists():
        field.symlink_to((ladder.out / "seat" / "field.npz").resolve())
    receipt = ladder.out / "stages" / "opening-field.json"
    if receipt.is_file():
        shutil.copy2(receipt, chain_out / "stages" / "opening-field.json")


def _execute(ladder, mesh, atlas, exit_windows, task, judged, vein, capture):
    """One seed in the calling process: ``("done", index, result, seconds, lines)`` or, for an
    exception the serial ladder would not catch, ``("error", index, exception, text, lines)``."""
    from . import coronary_qa

    lines = []

    def log(*message):
        lines.append(" ".join(str(part) for part in message))

    chain_out = ladder.out / SCRATCH / "work" / task.name
    started = time.time()
    stream = _Lines(lines)
    try:
        _prepare_folder(ladder, chain_out)
        with contextlib.redirect_stdout(stream) if capture else contextlib.nullcontext():
            result = coronary_qa.try_seed(
                ladder, mesh, atlas, task, chain_out, judged, vein, exit_windows, log
            )
        stream.finish()
        return ("done", task.index, result, time.time() - started, lines)
    except BaseException as error:
        stream.finish()
        text = traceback.format_exc()
        try:
            import pickle

            pickle.loads(pickle.dumps(error))
        except Exception:  # an exception that cannot travel is carried by its name and message
            error = CoronaryLadderError(f"{type(error).__name__}: {error}")
        return ("error", task.index, error, text, lines)


def _worker_main(worker, ladder, tasks, results, capture):
    from cardioforger.components.ct_mesh import coronary_atlas as atlas_module

    try:
        mesh = atlas_module.read_mesh(ladder.heart)
        atlas = json.loads(Path(ladder.atlas_path).read_text())
    except BaseException as error:
        results.put(("dead", worker, f"{type(error).__name__}: {error}"))
        return
    exit_windows = {}  # relax level -> the exit windows of the heart (the same in every process)
    while True:
        item = tasks.get()
        if item is None:
            return
        task, judged, vein = item
        results.put(("start", task.index, worker, time.time()))
        results.put(_execute(ladder, mesh, atlas, exit_windows, task, judged, vein, capture))


class _Workers:
    """``count`` workers fed from one queue in the ladder's order: spawned processes, or threads of
    this process (``kind="thread"``: for tests that replace the functions of the ladder)."""

    def __init__(self, kind, count, ladder, environment):
        self.kind, self.environment = kind, environment
        if kind == "process":
            context = multiprocessing.get_context("spawn")
            self.tasks, self.results = context.Queue(), context.Queue()
            make = context.Process
        else:
            self.tasks, self.results = queue.Queue(), queue.Queue()
            make = threading.Thread
        self.workers = [
            make(
                target=_worker_main,
                args=(i, ladder, self.tasks, self.results, kind == "process"),
                daemon=True,
                name=f"coronary-ladder-{i}",
            )
            for i in range(count)
        ]

    def start(self):
        with _environment(self.environment if self.kind == "process" else {}):
            for worker in self.workers:
                worker.start()

    def submit(self, task, judged, vein):
        self.tasks.put((task, judged, vein))

    def get(self, timeout):
        try:
            return self.results.get(timeout=timeout)
        except queue.Empty:
            return None

    def dead(self):
        """``(worker, exit code)`` of a process that ended without being stopped, else ``None``."""
        if self.kind == "process":
            for i, worker in enumerate(self.workers):
                if worker.exitcode not in (None, 0):
                    return i, worker.exitcode
        return None

    def stop(self):
        """Stop the workers this ladder started: processes are terminated (what they were trying
        is discarded), threads finish the seed they are on."""
        if self.kind == "process":
            for worker in self.workers:
                if worker.is_alive():
                    worker.terminate()
            for worker in self.workers:
                worker.join(10)
                if worker.is_alive():
                    worker.kill()
                    worker.join(10)
            self.tasks.close()
            self.results.close()
            self.tasks.cancel_join_thread()
            self.results.cancel_join_thread()
        else:
            while True:  # what no thread has taken is not tried
                try:
                    self.tasks.get_nowait()
                except queue.Empty:
                    break
            for _ in self.workers:
                self.tasks.put(None)
            for worker in self.workers:
                worker.join()


def _overlay(work, out):
    """Move the files of a worker's chain folder over ``out`` (a link is not a file of the chain),
    the path of the worker's folder written as ``out`` in the ``.json`` files."""
    work, out = Path(work), Path(out)
    if not work.is_dir():
        return
    for path in sorted(work.rglob("*")):
        target = out / path.relative_to(work)
        if path.is_symlink():
            continue
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        if path.suffix == ".json":
            text = path.read_text()
            target.write_text(text.replace(str(work), str(out)))
            path.unlink()
        else:
            os.replace(path, target)
    shutil.rmtree(work, ignore_errors=True)


def _scrub_task(out, task):
    """What a seed that is tried again leaves of its first try: the work folder is gone and every
    generator's folder holds the generated tree only."""
    shutil.rmtree(Path(out) / SCRATCH / "work" / task.name, ignore_errors=True)
    for name in task.folder_names:
        folder = Path(out) / "seeds" / name
        if not folder.is_dir():
            continue
        for path in folder.iterdir():
            if path.name in GENERATION_FILES:
                continue
            shutil.rmtree(path) if path.is_dir() else path.unlink()


def _consistent(result, judged, vein):
    """Whether a seed's result is the one the serial ladder would have made at this point: the
    trees it looked up as judged were judged (or not) as it assumed, in the order it judged its own,
    and it did not end the ladder on a venous end match that an earlier seed has found to pass."""
    state = dict(judged)
    for kind, sha, label in result.events:
        if kind == "lookup":
            if state.get(sha) != label:
                return False
        else:
            state.setdefault(sha, label)
    return not (result.vein_refused and coronary_vein_match.known(vein))


def prepare_shared_field(ladder, log):
    """``(ladder with the shared field, error)``: the field of ``out`` made as the first rung of
    the serial ladder makes it, and its shared form in the scratch folder. A configuration that
    cannot make the field here is left to the serial ladder, which records what each rung says."""
    try:
        field = coronary_chain.ensure_opening_field(ladder.heart, ladder.config, ladder.out, log)
        shared = ladder.out / SCRATCH / "field-shared"
        started = time.time()
        G.write_shared_field(field, shared)
        log(f"ladder: shared field written in {time.time() - started:.0f} s")
    except (RuntimeError, ValueError, KeyError, OSError) as error:
        return None, f"{type(error).__name__}: {error}"
    return dataclasses.replace(ladder, shared_field=shared), None


def run_parallel(ladder, tasks, workers, log, *, backend="process"):
    """Try ``tasks`` (``coronary_qa.LadderTask``, in the ladder's order) ahead in ``workers``
    workers and take them in order. Returns ``(outcomes, chosen, withheld, record)``: what the
    serial loop of ``select`` leaves, and the ``parallel`` record of the selection; or ``None``
    when the shared field cannot be prepared (the caller then runs the serial ladder)."""
    scratch = ladder.out / SCRATCH
    shutil.rmtree(scratch, ignore_errors=True)
    scratch.mkdir(parents=True)
    started = time.time()
    try:
        ladder, problem = prepare_shared_field(ladder, log)
        if ladder is None:
            log(
                f"ladder: the field cannot be prepared ahead ({problem}); trying the seeds serially"
            )
            return None
        return _run(ladder, tasks, workers, log, backend, started)
    finally:
        shutil.rmtree(scratch, ignore_errors=True)


def _run(ladder, tasks, workers, log, backend, started):
    out = ladder.out
    from cardioforger.anatomy.fixed_sac import allowed_cores

    threads = thread_settings(allowed_cores(), workers)
    pool = _Workers(backend, workers, ladder, threads)
    outcomes, chosen, withheld, judged, vein, vein_refused = [], None, None, {}, None, False
    committed, dispatched, tried_again = 0, 0, []
    pending, begun, seconds = {}, {}, {}
    existing = {name for t in tasks for name in t.folder_names if (out / "seeds" / name).exists()}
    log(
        f"ladder: {len(tasks)} seeds, {workers} workers, threads per worker "
        + ", ".join(f"{k}={v}" for k, v in threads.items())
    )
    pool.start()
    try:
        while chosen is None and not vein_refused and committed < len(tasks):
            # Feed idle workers on failures, but don't queue extra seeds behind
            # a connected pass. If an earlier result invalidates that pass,
            # the ordered retry below removes it from pending and work resumes.
            waiting_for_pass = any(
                item[0] == "done" and item[2].chosen is not None for item in pending.values()
            )
            while (
                not waiting_for_pass
                and dispatched < len(tasks)
                and dispatched - committed < 2 * workers
                and dispatched - committed - len(pending) < workers
            ):
                pool.submit(tasks[dispatched], dict(judged), vein)
                dispatched += 1
            message = pool.get(POLL_S)
            if message is None:
                if (gone := pool.dead()) is not None:
                    raise CoronaryLadderError(
                        f"ladder worker {gone[0]} ended with exit code {gone[1]} (a negative code "
                        f"is the signal; 137 is out of memory) while trying "
                        f"{sorted(tasks[i].name for i in begun if i not in pending)}"
                    )
                continue
            if message[0] == "dead":
                raise CoronaryLadderError(
                    f"ladder worker {message[1]} could not start: {message[2]}"
                )
            if message[0] == "start":
                begun[message[1]] = message[3]
                log(f"ladder: {tasks[message[1]].name} started (worker {message[2]})")
                continue
            pending[message[1]] = message
            seconds[message[1]] = message[3] if message[0] == "done" else None
            log(f"ladder: {tasks[message[1]].name} finished")
            while committed in pending and chosen is None and not vein_refused:
                message = pending.pop(committed)
                task = tasks[committed]
                if message[0] == "error":
                    for line in message[4]:
                        log(line)
                    raise message[2] from RuntimeError(
                        f"in the ladder worker for {task.name}:\n{message[3]}"
                    )
                result = message[2]
                if not _consistent(result, judged, vein):
                    # it assumed what earlier seeds have since shown otherwise: tried again from
                    # the state the serial ladder has here, which nothing can change meanwhile
                    log(f"ladder: {task.name} assumed an outdated state; tried again")
                    tried_again.append(task.name)
                    _scrub_task(out, task)
                    begun.pop(task.index, None)
                    pool.submit(task, dict(judged), vein)
                    break
                for line in message[4]:
                    log(line)
                for kind, sha, label in result.events:
                    if kind == "add":
                        judged.setdefault(sha, label)
                if not coronary_vein_match.known(vein) and result.vein_match is not None:
                    vein = result.vein_match
                _overlay(out / SCRATCH / "work" / task.name, out)
                outcomes.extend(result.outcomes)
                if result.vein_refused:
                    vein_refused = True
                if result.withheld is not None and withheld is None:
                    withheld = result.withheld
                if result.chosen is not None:
                    chosen = result.chosen
                committed += 1
        now = time.time()
        speculative = []
        for task in tasks[committed:]:
            if task.index in pending:
                speculative.append(
                    {"name": task.name, "seconds": round(seconds[task.index] or 0.0, 1),
                     "state": "finished" if pending[task.index][0] == "done" else "failed"}
                )  # fmt: skip
            elif task.index in begun:
                speculative.append(
                    {"name": task.name, "seconds": round(now - begun[task.index], 1),
                     "state": "stopped"}
                )  # fmt: skip
    finally:
        pool.stop()
        for task in tasks[committed:]:  # discarded seeds leave nothing in the layout
            for name in task.folder_names:
                if name not in existing:
                    shutil.rmtree(out / "seeds" / name, ignore_errors=True)
    record = {
        "workers": workers,
        "threads": threads,
        "shared_field": "memory-mapped",
        "ladder_s": round(time.time() - started, 1),
        "seed_seconds": {
            tasks[i].name: round(s, 1) for i, s in sorted(seconds.items()) if s and i < committed
        },
        "speculative": speculative,
        **({"tried_again": tried_again} if tried_again else {}),
    }
    return outcomes, chosen, withheld, vein, vein_refused, record
