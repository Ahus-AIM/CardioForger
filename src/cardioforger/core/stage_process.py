"""Run one ``cardioforger.cli`` stage as a child that reuses the launcher's imports.

Starting a Python process costs one to two seconds of imports when every file is in memory, and
ten seconds when they must come back from a busy disk. The launcher has already imported torch,
and it has not started CUDA, so a fork gives the stage the same state without reading anything.
Anything else (another source tree or interpreter, or a launcher that has started CUDA) falls
back to the ordinary subprocess with the same arguments.

The child reports its exit code as soon as its work is flushed and then exits without tearing
down Python, which spares the next stage that teardown. The launcher still waits a bounded time for
the exit, so the next stage does not normally start while this one holds GPU memory.
"""

import os
import subprocess
import sys
import threading
import time
import traceback
from importlib import import_module
from pathlib import Path

CLI_MODULE = "cardioforger.cli"
# Modules only the replay stage imports. The launcher loads them while the heart runs and is idle.
EXIT_WAIT_SECONDS = 30.0
REPLAY_MODULES = (
    "cardioforger.flow.connected_flow_replay",
    "cardioforger.flow.combined_heart_boundary",
    "cardioforger.flow.connected_flow_boundary",
    "cardioforger.flow.connected_flow_geometry",
    "cardioforger.flow.leaflet_domain",
    "cardioforger.flow.leaflet_flow_boundary",
    "cardioforger.flow.port_extensions",
    "cardioforger.flow.replay_flux",
    "cardioforger.flow.replay_zarr",
    "cardioforger.flow.right_heart_geometry",
    "cardioforger.flow.vortical_boundary",
    # The command line imports these while it builds its parser, whichever command runs.
    "cardioforger.flow.vortical_replay",
    "cardioforger.flow.valve_domain",
    "cardioforger.flow.parametric_root",
    "cardioforger.diagnostics.connected_flow_video",
    "cardioforger.imaging.runner",
    "cardioforger.imaging.cli",
    "cardioforger.imaging.us.cli",
    "cardioforger.flow.vortical_tracer_replay",
)


FAILURE_LOG_LINES = 30


class StageFailed(subprocess.CalledProcessError):
    """A launcher stage ended with a non-zero exit code; names the stage and its log."""

    def __init__(self, stage, returncode, argv, log):
        super().__init__(returncode, argv)
        self.stage, self.log = stage, str(log)

    def __str__(self):
        return (
            f"Stage '{self.stage}' failed with exit code {self.returncode}; log: {self.log} "
            "(the command line is in the run record beside it)"
        )


def stage_failure(stage, returncode, argv, log, *, lines=FAILURE_LOG_LINES):
    """Print the stage name and the end of its log to stderr; returns the error to raise."""
    try:
        tail = Path(log).read_text(errors="replace").splitlines()[-lines:]
    except OSError as error:
        tail = [f"(log not readable: {error})"]
    print(
        f"Stage '{stage}' failed with exit code {returncode}. Last {len(tail)} lines of {log}:",
        *("  " + line for line in tail),
        sep="\n",
        file=sys.stderr,
        flush=True,
    )
    return StageFailed(stage, returncode, argv, log)


def _can_fork(argv, cwd):
    if argv[:3] != [sys.executable, "-m", CLI_MODULE]:
        return False
    if "torch" in sys.modules:  # the launcher has probed the cards: a CUDA stage cannot be forked
        return False
    package = Path(sys.modules["cardioforger"].__file__).resolve()
    return package.is_relative_to(Path(cwd).resolve() / "src")


def _child(argv, log, cwd, environment, report):
    """Never returns. Same argv, working directory, environment and log as the subprocess."""
    code = 1
    try:
        os.dup2(log.fileno(), 1)
        os.dup2(log.fileno(), 2)
        os.chdir(cwd)
        os.environ.clear()
        os.environ.update(environment)
        cli = import_module(CLI_MODULE)
        sys.argv = [cli.__file__, *argv[3:]]
        try:
            code = cli.main(argv[3:]) or 0
        except SystemExit as stop:
            code = stop.code if isinstance(stop.code, int) else (1 if stop.code else 0)
        threading._shutdown()  # Waits for any non-daemon writer, as the interpreter would.
        modules = environment.get("CARDIOFORGER_LOADED_MODULES")
        if modules:
            from cardioforger.core.setup_cache import write_loaded_modules

            write_loaded_modules(modules)
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        sys.stdout.flush()
        sys.stderr.flush()
        os.write(report, bytes([min(code, 255)]))
        os._exit(code)


def run_stage(argv, *, log, cwd, environment, preload=()):
    """Exit code of the stage. ``preload``: modules to import here while the stage runs."""
    if not _can_fork(argv, cwd):
        return subprocess.run(
            argv, cwd=cwd, env=environment, stdout=log, stderr=subprocess.STDOUT, check=False
        ).returncode
    import_module(CLI_MODULE)
    reap_stages()
    read, write = os.pipe()
    sys.stdout.flush()
    sys.stderr.flush()
    pid = os.fork()
    if not pid:
        os.close(read)
        _child(argv, log, cwd, environment, write)
    os.close(write)
    for name in preload:
        import_module(name)
    with os.fdopen(read, "rb") as stream:
        reported = stream.read(1)
    if reported:
        _await_exit(pid)
        return reported[0]
    _, status = os.waitpid(pid, 0)  # It died without reporting, for instance a signal.
    return os.waitstatus_to_exitcode(status) or 1


def _await_exit(pid, timeout_s=EXIT_WAIT_SECONDS):
    """Whether the reported child has gone, and with it its GPU memory, within ``timeout_s``.

    It leaves through ``os._exit``, normally about a second. A slower exit should not hold up the
    beat, but the next stage may then find less GPU memory, so the launcher's log says so.
    """
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if os.waitpid(pid, os.WNOHANG)[0]:
            return True
        time.sleep(0.02)
    print(
        f"Stage process {pid} still exiting after {timeout_s:g} s; "
        "the next stage starts with its GPU memory possibly still held",
        file=sys.stderr,
        flush=True,
    )
    return False


def reap_stages():
    """Collect finished stage children, so none stays a zombie for the launcher's lifetime."""
    while True:
        try:
            pid, _ = os.waitpid(-1, os.WNOHANG)
        except ChildProcessError:
            return
        if not pid:
            return
