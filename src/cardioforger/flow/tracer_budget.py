"""Bound optional tracer work with cooperative checks and subprocess supervision.

No arrays travel over pipes or queues. The worker publishes atomic files and a
manifest; supervision reserves time to stop the worker and record incompleteness.
"""

import json
import math
import os
import subprocess
import time
from contextlib import suppress
from pathlib import Path

MAX_TRACER_WALL_SECONDS = 30.0


class TracerDeadlineExceeded(RuntimeError):
    pass


class TracerDeadline:
    def __init__(self, expires_at_s, *, clock=None):
        self.expires_at_s = expires_at_s
        self.clock = time.monotonic if clock is None else clock

    def check(self):
        if self.clock() >= self.expires_at_s:
            raise TracerDeadlineExceeded("Tracer postprocessing wall budget exhausted")


def validate_wall_budget(seconds):
    seconds = float(seconds)
    if not math.isfinite(seconds) or not 0 < seconds <= MAX_TRACER_WALL_SECONDS:
        raise ValueError("Tracer wall budget must be positive and at most 30 seconds")
    return seconds


def process_started_s():
    """Linux CLI startup clock, including an immediate uv launcher when present."""
    now = time.monotonic()
    try:
        pids = [os.getpid()]
        parent = os.getppid()
        command = Path(f"/proc/{parent}/cmdline").read_bytes().split(b"\0")
        if command and Path(os.fsdecode(command[0])).name == "uv":
            pids.append(parent)
        ticks = os.sysconf("SC_CLK_TCK")
        boot_now = time.clock_gettime(time.CLOCK_BOOTTIME)
        starts = [
            float(Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[19]) / ticks
            for pid in pids
        ]
        return now - max(0.0, boot_now - min(starts))
    except (OSError, ValueError, IndexError, AttributeError):
        return now


def atomic_status(path, status):
    temporary = path.with_name(path.name + ".supervisor.tmp")
    temporary.write_text(json.dumps(status, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def record_incomplete(output, reason, *, elapsed_s, worker_returncode=None):
    output = Path(output)
    path = output / "manifest.json"
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        result = {"frames": []}
    result.update(
        complete=False,
        stop_reason=reason,
        elapsed_wall_seconds=elapsed_s,
        worker_returncode=worker_returncode,
    )
    result["last_complete_frame"] = (
        result.get("frames", [None])[-1] if result.get("frames") else None
    )
    result["uncommitted_files_preserved"] = sorted(p.name for p in output.glob("*.tmp"))
    atomic_status(path, result)
    return result


def supervise_worker(command, *, output, started_s=None, wall_budget_s=30.0):
    """Terminate then kill a blocking worker inside its hard wall budget.

    Startup counts toward the budget. Cleanup starts 0.2 s before its end
    (scaled down for tiny test budgets). The caller creates the initial manifest
    before launch; all worker output is inherited, avoiding pipe/queue deadlocks.
    """
    wall_budget_s = validate_wall_budget(wall_budget_s)
    started_s = time.monotonic() if started_s is None else started_s
    hard_end = started_s + wall_budget_s
    cleanup = min(0.2, wall_budget_s / 4)
    worker = None
    reason = None
    try:
        if time.monotonic() >= hard_end - cleanup:
            reason = "wall_budget_exceeded_before_worker_start"
        else:
            worker = subprocess.Popen(command, start_new_session=True)
            while worker.poll() is None:
                remaining = hard_end - cleanup - time.monotonic()
                if remaining <= 0:
                    reason = "wall_budget_exceeded"
                    break
                with suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=min(0.02, remaining))
    except KeyboardInterrupt:
        reason = "user_interrupted"
    except OSError:
        reason = "worker_launch_failure"
    finally:
        if worker is not None and worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=min(0.1, cleanup / 2))
            except subprocess.TimeoutExpired:
                worker.kill()
                # SIGKILL is pending; never wait indefinitely for native work.
                with suppress(subprocess.TimeoutExpired):
                    worker.wait(timeout=min(0.05, cleanup / 4))
    elapsed = time.monotonic() - started_s
    if elapsed >= wall_budget_s and reason is None:
        reason = "wall_budget_exceeded"
    returncode = None if worker is None else worker.poll()
    if reason is not None:
        return record_incomplete(output, reason, elapsed_s=elapsed, worker_returncode=returncode)
    path = Path(output) / "manifest.json"
    try:
        result = json.loads(path.read_text())
    except (OSError, ValueError):
        return record_incomplete(
            output, "worker_missing_manifest", elapsed_s=elapsed, worker_returncode=returncode
        )
    if returncode != 0:
        failure_reason = result.get("stop_reason")
        if failure_reason not in {"wall_budget_exceeded", "user_interrupted"}:
            failure_reason = "worker_failure"
        return record_incomplete(
            output,
            failure_reason,
            elapsed_s=elapsed,
            worker_returncode=returncode,
        )
    result["elapsed_wall_seconds"] = elapsed
    result["worker_returncode"] = returncode
    atomic_status(path, result)
    return result


def worker_main(config_path):
    """Reject an expired internal worker before importing array/geometry libraries."""
    config = json.loads(Path(config_path).read_text())
    if time.monotonic() >= config["deadline_monotonic_s"]:
        record_incomplete(
            config["arguments"]["output"],
            "wall_budget_exceeded",
            elapsed_s=time.monotonic() - config["started_monotonic_s"],
        )
        return 124
    from cardioforger.flow.vortical_tracer_replay import _worker_main

    return _worker_main(config_path)


if __name__ == "__main__":
    import sys

    if len(sys.argv) != 3 or sys.argv[1] != "--_worker-config":
        raise SystemExit("Internal tracer worker requires --_worker-config PATH")
    raise SystemExit(worker_main(sys.argv[2]))
