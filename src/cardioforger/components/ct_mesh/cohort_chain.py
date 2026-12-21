"""One command from a fitted CT heart (or its front end) to "all screens passed": the chain driver.

    python -m cardioforger.components.ct_mesh.cohort_chain --output OUT \\
        --case 853=FIT_FOLDER [--case 301=FIT_FOLDER ...] [--frontend 618=FRONTEND_RUN ...] \\
        [--device cuda:0] [--build-device cuda:0|none] [--to screen]

Hearts run one after the other, each through the stages

The driver does not call the machine's memory or GPU wrappers and uses the device it is given; it
runs under whatever the caller wraps around it (launch line in ``docs/running.md``).
"""

from __future__ import annotations

import argparse
import contextlib
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256

from . import cohort_batch, cycle, variant
from . import cohort_chain_report as report
from . import cohort_registry as reg

MODULE = "cardioforger.components.ct_mesh"
SCHEMA = "cohort-chain-receipt-v1"
STAGES = ("fit", "build", "beat", "replay", "replay_screen", "screen", "imaging")

BEATS = 1
"""Beats of a run: one, the one-beat test of the CT cohort (1,050 steps of 1 ms for the 0.8 s beat
and the trailing partial window of the realism report, ``beat/whole-model-config-1050.json`` of
``r853``; the build's ``whole-model-config.json`` says 4000). ``--beats N`` runs more;
the steps are ``cycle.beat_steps``."""
SAMPLE_INTERVAL_S = 2.0
LIFT_SUCCESSORS = 2
"""Successors a heart may start after its beat was refused by ``coronary_lift_preflight`` (and by
nothing else): each builds the next tree of the coronary ladder in a new folder with the refused
seeds excluded (``--lift-successors``; 0 switches it off)."""
LIFT_PREFLIGHT = "coronary_lift_preflight"


class ChainError(RuntimeError):
    """A named failure of the driver itself (an input that cannot be pinned, a bad request)."""


class CaseLocked(ChainError):
    """Another driver holds the case folder: this one writes nothing there."""


@contextlib.contextmanager
def case_lock(case_dir):
    """One driver per case folder: an exclusive lock on ``<case>/.driver.lock`` for the life of the
    driver's work on the heart (the operating system releases it when the process ends, however it
    ends). A second driver finds the lock held and raises :class:`CaseLocked` naming the holder's
    pid; it never reads the first driver's start markers as an interrupted stage (case 298: the
    second driver wrote a false 'interrupted' receipt for a replay the first was running, and the
    first then crashed on its vanished marker)."""
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    path = case_dir / ".driver.lock"
    with open(path, "a+") as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            handle.seek(0)
            holder = handle.read().strip() or "unknown"
            raise CaseLocked(
                f"another cohort_chain driver (pid {holder}) holds {path}; this driver writes "
                "nothing to the case folder"
            ) from None
        handle.seek(0)
        handle.truncate()
        handle.write(f"{os.getpid()}\n")
        handle.flush()
        yield path


# ---------------------------------------------------------------------------- identities


def write_json(path, document):
    """``document`` as JSON at ``path``, all or nothing: written beside it and renamed over it, so
    a driver killed in the middle of a receipt leaves the earlier file or none, never a part that
    the next invocation cannot read."""
    path = Path(path)
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(json.dumps(document, indent=1, default=float) + "\n")
    os.replace(partial, path)


def file_inputs(files):
    """``{name: {"path", "sha256"}}`` of existing files; a missing one is a :class:`ChainError`."""
    inputs = {}
    for name, path in files.items():
        path = Path(path)
        if not path.is_file():
            raise ChainError(f"InputMissing: {name}: {path}")
        inputs[name] = {"path": str(path), "sha256": file_sha256(path)}
    return inputs


def source_identity():
    """Commit, dirty flag, hash of the source tree and the import path of this process."""
    import cardioforger
    from cardioforger.core.artifacts import source_root

    from .whole_model import source_tree_sha

    root = source_root()

    def git(*arguments):
        done = subprocess.run(["git", "-C", str(root), *arguments], capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else None

    package = Path(cardioforger.__file__).resolve().parent
    status = git("status", "--porcelain", "--untracked-files=no")
    return {
        "commit": git("rev-parse", "HEAD"),
        "dirty": None if status is None else bool(status),
        "tree_sha256": source_tree_sha(package.parent),
        "import_path": str(package),
    }


def receipt_matches(receipt, inputs, settings):
    """A receipt is current when its inputs have the same sha256 and its settings are equal."""
    if not receipt or receipt.get("schema") != SCHEMA:
        return False
    recorded = {k: v["sha256"] for k, v in (receipt.get("inputs") or {}).items()}
    return recorded == {k: v["sha256"] for k, v in inputs.items()} and json.loads(
        json.dumps(receipt.get("settings"))
    ) == json.loads(json.dumps(settings))


# ---------------------------------------------------------------------------- subprocess


def _family(root):
    """Pids of a process and its descendants, from ``/proc``."""
    parents = {}
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                stat = (entry / "stat").read_text()
                parents[int(entry.name)] = int(stat[stat.rindex(")") + 2 :].split()[1])
            except (OSError, ValueError):
                continue
    family, grew = {root}, True
    while grew:
        grew = False
        for pid, parent in parents.items():
            if parent in family and pid not in family:
                family.add(pid)
                grew = True
    return family


def gpu_used_mb(pids):
    """Summed GPU memory (MB) of ``pids`` from ``nvidia-smi``; ``None`` when it cannot be read."""
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=20,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if done.returncode != 0:
        return None
    total = 0
    for line in done.stdout.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) == 2 and parts[0].isdigit() and int(parts[0]) in pids:
            total += int(parts[1]) if parts[1].isdigit() else 0
    return total


class Peaks:
    """Peak summed resident set and GPU memory of a child's process tree, sampled."""

    def __init__(self, pid, gpu):
        from .stage_memory import _tree_rss_mb

        self.pid, self.gpu, self._rss = pid, gpu, _tree_rss_mb
        self.rss_mb, self.gpu_mb = 0.0, None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self):
        while not self._stop.is_set():
            self.rss_mb = max(self.rss_mb, self._rss(self.pid))
            if self.gpu:
                used = gpu_used_mb(_family(self.pid))
                if used is not None:
                    self.gpu_mb = max(self.gpu_mb or 0, used)
            self._stop.wait(SAMPLE_INTERVAL_S)

    def stop(self):
        self._stop.set()
        self._thread.join()


STOP_GRACE_S = 10.0  # a stage group gets this long to end after SIGTERM before SIGKILL


def stop_group(child, grace_s=STOP_GRACE_S):
    """Stop the process group that ``child`` leads (``run_command`` starts every stage command in a
    session of its own, so the group is the stage command and everything it started, nothing else):
    SIGTERM, a wait of up to ``grace_s`` for the whole group to end, then SIGKILL of the group and
    the same wait. Never signals the driver's own group."""
    group = child.pid
    if group == os.getpgrp():
        return
    for number in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(group, number)
        except ProcessLookupError:
            break
        end = time.time() + grace_s
        while time.time() < end:
            if child.poll() is not None and not _group_alive(group):
                return
            time.sleep(0.05)
    child.poll()


def _group_alive(group):
    """Whether a process of the group ``group`` still runs (a zombie waiting for its parent does
    not count)."""
    try:
        os.killpg(group, 0)
    except ProcessLookupError:
        return False
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            stat = (entry / "stat").read_text()
            state, _parent, pgrp = stat[stat.rindex(")") + 2 :].split()[:3]
        except (OSError, ValueError):
            continue
        if int(pgrp) == group and state != "Z":
            return True
    return False


@contextlib.contextmanager
def _terminate_as_interrupt():
    """While a stage runs, SIGTERM and SIGHUP of the driver end it as an interrupt (so the stage
    group is stopped) instead of killing the driver and leaving the group behind. Only in the main
    thread, where handlers can be set."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def interrupt(number, _frame):
        raise KeyboardInterrupt(f"driver received {signal.Signals(number).name}")

    signals = (signal.SIGTERM, signal.SIGHUP)
    saved = [signal.signal(number, interrupt) for number in signals]
    try:
        yield
    finally:
        for number, handler in zip(signals, saved, strict=True):
            signal.signal(number, handler)


def run_command(command, environment, log_path, *, gpu):
    """Run ``command`` with its output in ``log_path``; the exit status, wall time and peaks.

    The command leads a session and process group of its own. When the driver is interrupted
    (Ctrl-C, SIGTERM, SIGHUP) that group, the command and every process it started, is stopped
    (``stop_group``) before the interrupt goes on: no stage child keeps running, or keeps a card,
    after the driver ended."""
    started = time.time()
    with open(log_path, "w") as stream, _terminate_as_interrupt():
        child = subprocess.Popen(
            command,
            stdout=stream,
            stderr=subprocess.STDOUT,
            env=environment,
            start_new_session=True,
        )
        peaks = Peaks(child.pid, gpu)
        try:
            code = child.wait()
        except BaseException:  # the driver is interrupted: do not leave the stage running
            stop_group(child)
            raise
        finally:
            peaks.stop()
    return {
        "exit_code": code,
        "exit": report.exit_name(code),
        "wall_s": round(time.time() - started, 1),
        "peak_rss_mb": round(peaks.rss_mb),
        "peak_gpu_mb": peaks.gpu_mb,
    }


# ---------------------------------------------------------------------------- stage runner


def superseded(path):
    """Rename an existing output folder to ``<name>.superseded-N`` (never deleted)."""
    path = Path(path)
    if not path.exists():
        return None
    number = 1
    while path.with_name(f"{path.name}.superseded-{number}").exists():
        number += 1
    target = path.with_name(f"{path.name}.superseded-{number}")
    path.rename(target)
    return str(target)


def log_tail(path, size=20000):
    path = Path(path)
    return path.read_text(errors="replace")[-size:] if path.is_file() else ""


def refuse_changed_config_source(receipt, wanted, stage):
    """A receipt that names the rebuild configuration source (``listed pin`` or ``default set``
    and its sha256) is never continued with a different one: a named refusal, not a rerun. A
    receipt that does not name it (made before the record existed) is not compared."""
    recorded = (receipt or {}).get("config_source")
    if recorded and wanted and recorded != wanted:
        raise ChainError(
            f"ConfigSourceChanged: stage {stage} was made from {recorded['source']} "
            f"({recorded['sha256'][:12]}), the request is {wanted['source']} "
            f"({wanted['sha256'][:12]}); use a new folder"
        )


def _verified_outputs(spec):
    """Check the small authoritative files that subsequent stages consume."""
    return {
        name: file_sha256(path) if path.is_file() else None
        for name, path in spec.get("outputs", {}).items()
    }


def run_stage(case_dir, name, spec, source, *, say=print):
    """One stage of one heart: reuse its receipt, record an interrupted start, or run it.

    ``spec`` holds ``inputs`` and ``settings`` (what the receipt must match), ``command``,
    ``environment`` (additions), ``out_dir`` (superseded before a run), ``gpu``, an optional
    ``prepare()`` (glue before the command) and ``finish(result)`` returning
    ``(verdict, numbers, problem)`` from the stage's own records. Returns ``(receipt, ran)``."""
    case_dir = Path(case_dir)
    receipts = case_dir / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    receipt_path, marker = receipts / f"{name}.json", receipts / f"{name}.started.json"
    previous = json.loads(receipt_path.read_text()) if receipt_path.is_file() else None
    refuse_changed_config_source(previous, spec.get("config_source"), name)
    if receipt_matches(previous, spec["inputs"], spec["settings"]) and (
        previous.get("adopted")
        or previous["verdict"] != "complete"
        or (
            (previous.get("source") or {}).get("tree_sha256") == source.get("tree_sha256")
            and Path(spec["out_dir"]).is_dir()
            and previous.get("outputs") == _verified_outputs(spec)
        )
    ):
        say(f"{case_dir.name} {name}: receipt matches, not rerun ({previous['verdict']})")
        return previous, False
    if marker.is_file() and previous is None:
        started = json.loads(marker.read_text())
        receipt = {
            **started,
            "schema": SCHEMA,
            "verdict": "failed",
            "exit_code": None,
            "exit": "interrupted",
            "problem": {
                "name": "Interrupted",
                "message": "the stage started and left no receipt (driver or machine killed); "
                "delete the start marker to run it again",
            },
            "numbers": {},
        }
        write_json(receipt_path, receipt)
        marker.unlink()
        say(f"{case_dir.name} {name}: interrupted earlier, recorded as failed")
        return receipt, False
    if previous is not None:
        say(f"{case_dir.name} {name}: inputs or settings changed, rerun")
        superseded(receipt_path)
    out_dir = Path(spec["out_dir"])
    moved = superseded(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (case_dir / "logs").mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    log_path = case_dir / "logs" / f"{name}-{stamp}.log"
    header = {
        "case": case_dir.name,
        "stage": name,
        "inputs": spec["inputs"],
        "settings": spec["settings"],
        **({"config_source": spec["config_source"]} if spec.get("config_source") else {}),
        "source": source,
        "command": spec["command"],
        "output_dir": str(out_dir),
        "superseded": moved,
        "log": str(log_path),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        **({"lineage": spec["lineage"]} if spec.get("lineage") else {}),
        **({"variant": spec["variant"]} if spec.get("variant") else {}),
    }
    marker.write_text(json.dumps(header, indent=1, default=float) + "\n")
    say(f"{case_dir.name} {name}: start ({' '.join(map(str, spec['command']))[:200]})")
    unprepared = None
    if spec.get("prepare"):
        try:
            spec["prepare"]()
        except Exception as error:  # the command never ran: a failure with its own name
            unprepared = error
    if unprepared is not None:
        result = {
            "exit_code": None,
            "exit": "not started",
            "wall_s": 0.0,
            "peak_rss_mb": None,
            "peak_gpu_mb": None,
            "log": None,
        }
        verdict, numbers = "failed", {}
        problem = {
            "name": type(unprepared).__name__,
            "message": f"preparing the stage, the command was not started: {unprepared}",
        }
    else:
        environment = {**os.environ, **spec.get("environment", {})}
        result = run_command(spec["command"], environment, log_path, gpu=spec.get("gpu", False))
        result["log"] = str(log_path)
        try:
            verdict, numbers, problem = spec["finish"](result)
        except Exception as error:  # a record that cannot be read is a failure, never a pass
            verdict, numbers = "failed", {}
            problem = {"name": type(error).__name__, "message": f"reading the records: {error}"}
    outputs = _verified_outputs(spec) if verdict == "complete" else {}
    missing = [key for key, value in outputs.items() if value is None]
    if missing:
        verdict, problem = "failed", {"name": "MissingStageOutput", "files": missing}
    receipt = {
        **header,
        "outputs": outputs,
        "schema": SCHEMA,
        **result,
        "ended": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "verdict": verdict,
        "problem": problem,
        "numbers": numbers,
        **({"waived": numbers["waived"]} if numbers.get("waived") else {}),
    }
    write_json(receipt_path, receipt)
    marker.unlink(missing_ok=True)  # a marker another process took away must not lose the receipt
    say(
        f"{case_dir.name} {name}: {verdict} in {result['wall_s']:.0f} s"
        + (f" ({problem.get('criterion') or problem.get('name')})" if problem else "")
    )
    return receipt, True


# ---------------------------------------------------------------------------- stage specs


class Heart:
    """Paths of one heart's chain under ``OUT/<case>``."""

    def __init__(self, output, case, fit_folder, frontend, device, build_device=None, *, chest):
        self.case, self.device = str(case), device
        if not chest:
            from cardioforger.anatomy.chest_registry import ChestNotNamed

            raise ChestNotNamed("a heart is screened and imaged in a chest that is named (--chest)")
        self.chest = chest  # the registered chest the heart is screened and imaged in, named
        self.build_device = build_device  # None: the build stage runs without a card (cpu audit)
        self.exclude_coronary = []  # SEED=RECEIPT: trees that a later stage refused
        self.pack = (
            None  # the unpacked ``data/ct<N>-mesh`` the heart is taken from (no fit, no build)
        )
        self.registry = None  # the marker of the Karlsruhe reference heart (``cohort_registry``)
        self.variant = None  # a ``variant.Variant``: the solver settings that differ from default
        self.variant_file = None  # the overlay file the variant was read from
        self.beats = BEATS  # beats the run makes (``--beats``)
        self.declared = None  # the beat the replay, screens and imaging read (None: the last)
        self.scan_workers = None  # processes of the imaging scan's scene checks (None: its default)
        self.baseline = None  # the chain folder (OUT/<case>) of the earlier run it varies
        self.lineage = None  # the successor's record: predecessor folder and receipt, exclusions
        self.dir = Path(output) / self.case
        self.frontend = Path(frontend) if frontend else None
        self.fit_folder = Path(fit_folder) if fit_folder else self.dir / "fit-folder"
        self.build = self.dir / "build"
        self.rebuild = self.build / self.case / "rebuild"
        self.heart = self.rebuild / "heart" / "heart.npz"
        self.fat = self.rebuild / "fat" / "fat-best.npz"
        self.build_config = self.rebuild / "whole-model-config.json"
        self.trees = self.rebuild / "coronary" / "trees"
        self.beat = self.dir / "beat"
        self.launch = self.beat / "main"  # the launcher's output of a registry heart
        self.beat_inputs = self.beat / "inputs"
        self.run = self.beat / "run"
        self.full_beat = self.run / "full-beat"
        self.replay_dir = self.dir / "replay"
        self.replay = self.replay_dir / "replay"
        self.replay_screen_dir = self.dir / "replay_screen"
        self.screen_dir = self.dir / "screen"
        self.screen = self.screen_dir / "result"
        self.imaging = self.dir / "imaging"
        self.scratch = self.dir / "tmp"

    @property
    def cycle_s(self):
        """The sinus cycle length of the run: the overlay's, else 0.8 s."""
        return self.variant.cycle_length_s if self.variant is not None else cycle.DEFAULT_CYCLE_S

    @property
    def beat_steps(self):
        return cycle.beat_steps(self.beats, self.cycle_s)

    @property
    def beat_number(self):
        """The beat the replay, the replay screen, the coronary screen and the imaging read."""
        return cycle.declared_beat(self.declared, self.beats)

    @property
    def beat_config(self):
        return self.beat / f"whole-model-config-{self.beat_steps}.json"

    def cycle_settings(self):
        """The receipt settings that say which beats and cycle a stage ran with: nothing for one
        beat of 0.8 s (the receipts of the one-beat test are unchanged), else the values."""
        if self.beats == BEATS and self.cycle_s == cycle.DEFAULT_CYCLE_S:
            return {}
        return {"beats": self.beats, "cycle_length_s": self.cycle_s}

    def stage_settings(self):
        """As ``cycle_settings`` with the declared beat, for the stages that read one beat."""
        found = self.cycle_settings()
        return {**found, "beat": self.beat_number} if found else {}

    def reuse_runs(self):
        """Whole-model run folders of this heart that earlier pieces can be taken from: the
        baseline's beat of a variant and the beats this chain superseded (a beat that failed or was
        refused leaves its finished preparation behind)."""
        runs = [self.baseline / "beat" / "run"] if self.baseline else []
        runs += [path / "run" for path in sorted(self.dir.glob("beat.superseded-*"))]
        return [run for run in runs if (run / "preparation").is_dir()]

    def waiver_run(self):
        """The baseline run whose passed beat lets a variant skip the preflight beat, else None
        (the preparation verifies the rest: same pad key, gate, beats stage)."""
        if self.variant is None or self.baseline is None:
            return None
        receipt = self.baseline / "receipts" / "beat.json"
        if not receipt.is_file() or json.loads(receipt.read_text()).get("verdict") != "complete":
            return None
        return self.baseline / "beat" / "run"

    def python(self, module, *arguments):
        return [sys.executable, "-m", f"{MODULE}.{module}", *map(str, arguments)]

    def gpu_environment(self):
        self.scratch.mkdir(parents=True, exist_ok=True)
        return {
            "TMPDIR": str(self.scratch),
            "TORCHINDUCTOR_CACHE_DIR": str(self.scratch / "torchinductor"),
            "PYTHONUNBUFFERED": "1",
        }


def _fit_outcome(heart, check_dir, operation):
    def finish(result):
        record = report.load(check_dir / "buildable.json")
        # The fit CLI uses 3 only for a recorded buildability refusal.
        refused = result["exit_code"] == 3 and (record or {}).get("verdict") == "refused"
        if result["exit_code"] != 0 and not refused:
            error = report.last_error(log_tail(result["log"])) or {}
            return "failed", {}, {"name": error.get("name") or result["exit"], **error}
        verdict, problem = report.fit_verdict(record)
        numbers = report.fit_numbers(heart.fit_folder)
        numbers["buildability"] = record
        numbers["operation"] = operation
        return verdict, numbers, problem

    return finish


def fit_spec(heart):
    """The fit stage: the fit itself for a heart given by ``--frontend``, else the buildability
    check of the given fit folder (read only; its record goes to the heart's ``fit-check``).
    Either way the verdict is whether the fitted mesh can be built."""
    if heart.frontend is None:
        return fit_check_spec(heart)
    from . import raw_ct_heart
    from .cohort_chain_fit import FitInputError, frontend_files, template_assets

    try:
        source = config_source_of(heart.case)
    except cohort_batch.ConfigSourceError as error:
        raise ChainError(f"ConfigSourceError: {error}") from error
    if source["source"] == "listed pin":
        raise ChainError(
            f"ReservedCase: {heart.case} has a historical build pin. Assign a fresh case number."
        )
    recipe = raw_ct_heart.TEMPLATE250_PRESET
    try:
        files = frontend_files(heart.frontend)
        files.update(template_assets(json.loads(recipe.read_text())))
    except FitInputError as error:
        raise ChainError(str(error)) from error
    files["recipe"] = recipe

    return {
        "inputs": file_inputs(files),
        "settings": {"device": heart.device},
        "command": heart.python(
            "cohort_chain_fit",
            "run",
            "--case",
            heart.case,
            "--frontend",
            heart.frontend,
            "--output",
            heart.fit_folder,
            "--device",
            heart.device,
        ),
        "environment": heart.gpu_environment(),
        "outputs": {
            "mesh": heart.fit_folder / "fit/mesh.npz",
            "geometry": heart.fit_folder / "fit/geometry.json",
            "buildable": heart.fit_folder / "buildable.json",
            "final": heart.fit_folder / "final.json",
        },
        "out_dir": heart.fit_folder,
        "gpu": True,
        "finish": _fit_outcome(heart, heart.fit_folder, "fit"),
    }


def fit_check_spec(heart):
    """Buildability of a fit folder made elsewhere. A missing record is not an input error: the
    check names it as unknown and the stage refuses."""
    present = {
        name: path
        for name, path in {
            "fit_mesh": heart.fit_folder / "fit" / "mesh.npz",
            "fit_geometry": heart.fit_folder / "fit" / "geometry.json",
        }.items()
        if path.is_file()
    }
    check_dir = heart.dir / "fit-check"

    return {
        "inputs": file_inputs(present),
        "settings": {"check": "buildability"},
        "command": heart.python(
            "cohort_chain_fit",
            "check",
            "--case",
            heart.case,
            "--fit-folder",
            heart.fit_folder,
            "--output",
            check_dir,
        ),
        "environment": {"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"},
        "out_dir": check_dir,
        "gpu": False,
        "finish": _fit_outcome(heart, check_dir, "check"),
    }


def config_source_of(case):
    """The rebuild configuration source of ``case`` as the receipts name it: ``source`` (``listed
    pin`` or ``default set``) and ``sha256`` (the pinned file's, or of the canonical default set);
    :class:`cohort_batch.ConfigSourceError` for a per-case file that is not a listed pin."""
    found = cohort_batch.config_for(case)
    return {"source": found["source"], "sha256": found["sha256"]}


def rebuild_config_record(rebuild_json):
    """What the build's own ``rebuild.json`` says of the configuration it ran (empty when it has
    no record): its sha256, the file or default-set name it resolved from."""
    path = Path(rebuild_json)
    if not path.is_file():
        return {}
    record = json.loads(path.read_text())
    return {
        "rebuild_config_sha256": record.get("config_sha256"),
        "rebuild_config_resolved_from": record.get("config_resolved_from"),
        "rebuild_config": record.get("config"),
    }


def build_config_source(rebuild_json):
    """``listed pin`` or ``default set`` as a finished build's ``rebuild.json`` shows it: a
    ``config_resolved_from`` is the default set; otherwise the configuration file it ran."""
    record = json.loads(Path(rebuild_json).read_text())
    if record.get("config_resolved_from"):
        return {"source": "default set"}
    if not record.get("config"):
        return {"source": "unknown"}  # a record that names no configuration is not a pass
    return {
        "source": "per-case file",
        "file": Path(record["config"]).name if record.get("config") else None,
        "sha256": record.get("config_sha256"),
    }


def build_spec(heart):
    inputs = file_inputs(
        {
            "fit_mesh": heart.fit_folder / "fit" / "mesh.npz",
            "fit_geometry": heart.fit_folder / "fit" / "geometry.json",
        }
    )
    final = heart.fit_folder / "final.json"
    if final.is_file():
        inputs.update(file_inputs({"fit_final": final}))
    try:
        config_source = config_source_of(heart.case)
    except cohort_batch.ConfigSourceError as error:
        raise ChainError(f"ConfigSourceError: {error}") from error
    settings = {"to": "pad"}
    exclusions = []
    for item in heart.exclude_coronary:  # a tree that a later stage refused is not tried again
        seed, _, receipt = item.partition("=")
        inputs.update(file_inputs({f"excluded_seed_{seed}_receipt": Path(receipt)}))
        exclusions += ["--exclude-coronary-seed", item]
    if exclusions:
        settings["exclude_coronary_seeds"] = list(heart.exclude_coronary)

    def finish(result):
        if report.killed(result["exit_code"]):
            return "failed", {}, {"name": result["exit"]}
        verdict, problem = report.build_verdict(heart.case, heart.build)
        numbers = report.build_numbers(heart.case, heart.build)
        numbers["fit"] = report.fit_numbers(heart.fit_folder)  # as the fit folder records it
        numbers["config_source"] = {
            **config_source,
            **rebuild_config_record(heart.build / heart.case / "rebuild" / "rebuild.json"),
        }
        return verdict, numbers, problem

    return {
        "inputs": inputs,
        "settings": settings,
        "command": heart.python(
            "cohort_batch",
            "--output",
            heart.build,
            "--case",
            f"{heart.case}={heart.fit_folder}",
            *exclusions,
        ),
        "environment": (
            {"PYTHONUNBUFFERED": "1"}  # the card of the caller's slot: the coronary QA audit on it
            if heart.build_device
            else {"CUDA_VISIBLE_DEVICES": "", "PYTHONUNBUFFERED": "1"}
        ),
        "outputs": {
            "heart": heart.heart,
            "fat": heart.fat,
            "config": heart.build_config,
            "pad": heart.rebuild / "preparation" / heart.case / "pad_mesh.npz",
            "pad_record": heart.rebuild / "preparation" / heart.case / "pipeline.json",
            **tree_files(heart),
        },
        "out_dir": heart.build,
        "gpu": bool(heart.build_device),
        "config_source": config_source,
        "finish": finish,
    }


def beat_config(
    build_config,
    heart_copy,
    fat_copy,
    steps,
    pad_reuse=None,
    trees=None,
    *,
    settings=None,
    variant=None,
    reuse_runs=(),
    waiver_run=None,
    beats=BEATS,
):
    """The one-beat configuration: the build's ``whole-model-config.json`` with the heart and fat
    pointed at the pinned copies and ``beats.steps`` set to ``steps``; nothing else changes except
    ``pad.reuse``: the build's preparation folder, whose fibers, contract and pad the preparation
    takes when its recorded inputs match (``pad_reuse``; a mismatch recomputes), and
    ``coronary_lift_preflight``: the build's coronary trees (``trees``), which make the sac stage
    refuse, before the beat, a tree that the fit's lift refuses on the prepared case
    (``whole_model.check_coronary_lift_preflight``).

    A variant (``variant.Variant``) adds the derived settings file (``settings``: path and
    sha256), the overlay's aortic wall share and the overlay itself (``variant``). ``reuse_runs``
    are the whole-model run folders that pieces may be taken from (``reuse_from``) and
    ``waiver_run`` the run whose passed beat lets the preparation skip its preflight beat; neither
    changes a result, both are recorded.

    ``beats`` (the count) and the variant's cycle length enter ``beats`` (``count``,
    ``cycle_length_s``) only when they are not one beat of 0.8 s, so that the default
    configuration is the one of every one-beat test; ``steps`` follows them
    (``cycle.beat_steps``). The variant's ``electrical`` section goes to ``electrical``."""
    config = json.loads(Path(build_config).read_text())
    if settings is not None:
        config["settings"] = settings
    if variant is not None:
        variant.check_heart(config["heart"].get("sha256"))
        config["variant"] = variant.record()
        config["aortic_wall"] = {**config["aortic_wall"], **variant.aortic_wall}
        if variant.electrical:
            intervals = variant.electrical.get("sinus_intervals_ms")
            if intervals is not None and (
                len(intervals) != beats or intervals[-1] != round(1000 * variant.cycle_length_s)
            ):
                raise ChainError("Sinus train must span the requested beats at the nominal mean")
            config["electrical"] = variant.electrical
        if variant.circulation_reference_lv_ml is not None:
            config["beats"] = {
                **config["beats"],
                "circulation_reference_lv_ml": variant.circulation_reference_lv_ml,
            }
    if reuse_runs:
        config["reuse_from"] = [str(run) for run in reuse_runs]
    if waiver_run is not None:
        config["preflight_waiver_from"] = str(waiver_run)
    if trees is not None:
        config["coronary_lift_preflight"] = {"trees": str(trees)}
    if pad_reuse is not None:
        config["pad"] = {**config.get("pad", {}), "reuse": str(pad_reuse)}
    config["heart"] = {**config["heart"], "path": str(heart_copy)}
    config["fat"] = {**config["fat"], "path": str(fat_copy)}
    period = variant.cycle_length_s if variant is not None else cycle.DEFAULT_CYCLE_S
    if steps != cycle.beat_steps(beats, period):
        raise ChainError(f"BeatSteps: {steps} steps are not {beats} beats of {period:g} s")
    config["beats"] = {**config["beats"], "steps": steps}
    if beats != BEATS or period != cycle.DEFAULT_CYCLE_S:
        config["beats"]["count"] = beats
    if period != cycle.DEFAULT_CYCLE_S:
        config["beats"]["cycle_length_s"] = period
    return config


def variant_settings(heart):
    """Write the variant's derived settings file into the beat's inputs and return the config
    entry (``path``, ``sha256``) and the record of the edits. The template is the build
    configuration's settings, or the default settings of the model."""
    from cardioforger.core.artifacts import resolve_input

    from . import pipeline, variant

    base = json.loads(heart.build_config.read_text()).get("settings")
    template = resolve_input(base["path"]) if base else Path(pipeline.DEFAULT_SETTINGS)
    if base and (not template.is_file() or file_sha256(template) != base.get("sha256")):
        raise ChainError(f"InputShaMismatch: settings {template} of {heart.build_config}")
    target = heart.beat_inputs / "ultrasound_IV.xml"
    edits = variant.apply_settings(template, heart.variant, target)
    (heart.beat / "variant-settings.json").write_text(json.dumps(edits, indent=1) + "\n")
    return {"path": str(target), "sha256": file_sha256(target)}, edits


def tree_files(heart):
    return {
        "registry": heart.trees / "vessel-registry.json",
        "arterial_graph": heart.trees / "arterial-graph.npz",
        "venous_graph": heart.trees / "venous-graph.npz",
    }


def beat_spec(heart):
    files = {
        "heart": heart.heart,
        "fat": heart.fat,
        "build_whole_model_config": heart.build_config,
        **tree_files(heart),
    }
    if heart.variant is not None:
        files["variant_overlay"] = heart.variant_file
    inputs = file_inputs(files)

    def prepare():
        """Copy heart and fat to the beat's inputs (sha256 checked) and write the configuration."""
        heart.beat_inputs.mkdir(parents=True, exist_ok=True)
        for key, source in (("heart", heart.heart), ("fat", heart.fat)):
            target = heart.beat_inputs / source.name
            shutil.copy2(source, target)
            if file_sha256(target) != inputs[key]["sha256"]:
                raise ChainError(f"CopyDiffers: {target}")
        settings = None
        if heart.variant is not None:
            settings, _ = variant_settings(heart)
        config = beat_config(
            heart.build_config,
            heart.beat_inputs / heart.heart.name,
            heart.beat_inputs / heart.fat.name,
            heart.beat_steps,
            pad_reuse=heart.rebuild / "preparation",
            trees=heart.trees,
            settings=settings,
            variant=heart.variant,
            reuse_runs=heart.reuse_runs(),
            waiver_run=heart.waiver_run(),
            beats=heart.beats,
        )
        for key in ("heart", "fat"):
            if config[key]["sha256"] != inputs[key]["sha256"]:
                raise ChainError(f"ConfigShaDiffers: {key} in the build's whole-model-config.json")
        heart.beat_config.write_text(json.dumps(config, indent=1) + "\n")

    def finish(result):
        verdict, problem = report.beat_verdict(
            heart.run, result["exit_code"], log_tail(result["log"])
        )
        numbers = {}
        if verdict == "complete" or (heart.run / "stages").is_dir():
            numbers = report.beat_numbers(heart.run, heart.beat_number)
        if verdict == "complete":
            realism = heart.full_beat / "beat-realism.json"
            if realism.is_file():
                shutil.copy2(realism, heart.beat / "beat-realism-before-replay.json")
            try:
                numbers["min_det_f_cell"] = report.min_det_f_label(
                    heart.full_beat, heart.beat / "min-det-f.json"
                )
            except Exception as error:  # unknown, never a pass
                numbers["min_det_f_cell"] = {"unknown": f"{type(error).__name__}: {error}"}
        return verdict, numbers, problem

    return {
        "inputs": inputs,
        "settings": {
            "beat_steps": heart.beat_steps,
            "device": heart.device,
            "to": "beats",
            **heart.cycle_settings(),
        },
        "command": heart.python(
            "whole_model",
            "run",
            "--config",
            heart.beat_config,
            "--output",
            heart.run,
            "--device",
            heart.device,
            "--to",
            "beats",
            *(variant.sac_arguments(heart.variant) if heart.variant is not None else ()),
        ),
        "environment": heart.gpu_environment(),
        "outputs": {
            "manifest": heart.full_beat / "beat-manifest.json",
            "metrics": heart.full_beat / "metrics.json",
        },
        "out_dir": heart.beat,
        "prepare": prepare,
        "gpu": True,
        "finish": finish,
    }


def registry_beat_spec(heart):
    """The beat of the Karlsruhe reference heart: the launcher, one command for the heart stage and
    the flow replay of the default beat (``cohort_registry``). The verdict is the launcher's own
    record: both stages complete, the replay metrics complete, and the beat simulated on the
    mechanics case of the dataset (the sha256 in the beat manifest equals the file's)."""
    from cardioforger.core.main_simulation import DEFAULT_PROFILE

    data = Path(heart.registry["data"])
    mechanics = reg.mechanics_of(data) / "case.npz"
    inputs = file_inputs(
        {
            "mechanics_case": mechanics,
            "data_manifest": data / "main-prepared.json",
            "launch_profile": DEFAULT_PROFILE,
        }
    )

    def finish(result):
        if result["exit_code"] != 0:
            error = report.last_error(log_tail(result["log"])) or {}
            return "failed", {}, {"name": error.get("name") or result["exit"], **error}
        record = report.load(heart.launch / "fidelity-run.json") or {}
        metrics = report.load(heart.launch / "replay" / "metrics.json") or {}
        if record.get("status") != "complete" or metrics.get("complete") is not True:
            return (
                "failed",
                {},
                {
                    "name": "LauncherIncomplete",
                    "message": f"launcher status {record.get('status')!r}, replay complete "
                    f"{metrics.get('complete')!r}",
                },
            )
        reg.lay_out(heart.dir, heart.launch)
        recorded, recorded_path = reg.beat_case_sha256(heart.launch / "run")
        if recorded != file_sha256(mechanics) or not same_file(recorded_path, mechanics):
            return (
                "failed",
                {},
                {
                    "name": "BeatCaseDiffers",
                    "message": f"the beat was simulated on {recorded_path} ({recorded[:12]}), "
                    f"not on {mechanics}",
                },
            )
        results = {r["stage"]: r for r in record.get("results") or []}
        numbers = {
            "launcher_wall_s": {k: round(v.get("wall_s", 0), 1) for k, v in results.items()},
            "invalid_deformation": (results.get("full") or {}).get("invalid_deformation"),
            "source_commit": (results.get("full") or {}).get("source_commit"),
            "mechanics_case_sha256": recorded,
        }
        return "complete", numbers, None

    return {
        "inputs": inputs,
        "settings": {"launcher": "run_main_simulation", "steps": 800, "device": heart.device},
        "command": reg.launcher_command(heart.launch, data, heart.device),
        "environment": heart.gpu_environment(),
        "out_dir": heart.beat,
        "gpu": True,
        "finish": finish,
    }


def same_file(first, second):
    """Whether two paths are the same file, links resolved."""
    return Path(first).resolve() == Path(second).resolve()


def write_replay_receipt(heart, beat_receipt):
    """The ``replay`` receipt of a registry heart: the launcher ran the heart stage and the replay
    in one command (the ``beat`` receipt: exit, peaks, log), so the replay's own wall time is the
    launcher's record of it and its peaks are those of the ``beat`` receipt."""
    metrics = heart.replay / "metrics.json"
    record = report.load(heart.launch / "fidelity-run.json") or {}
    wall = next(
        (r.get("wall_s") for r in record.get("results") or [] if r.get("stage") == "replay"), None
    )
    receipt = {
        "schema": SCHEMA,
        "case": heart.case,
        "stage": "replay",
        "inputs": file_inputs({"replay_metrics": metrics}),
        "settings": {"launcher": "run_main_simulation"},
        "command": beat_receipt.get("command"),
        "output_dir": str(heart.replay_dir),
        "source": beat_receipt.get("source"),
        "exit_code": 0,
        "exit": "exit 0",
        "wall_s": None if wall is None else round(wall, 1),
        "peak_rss_mb": None,
        "peak_gpu_mb": None,
        "ended": beat_receipt.get("ended"),
        "verdict": "complete",
        "problem": None,
        "numbers": {
            "replay_metrics_sha256": file_sha256(metrics),
            "recorded_by": "the beat receipt: one launcher command ran heart stage and replay "
            "(wall time from fidelity-run.json; the peaks are the whole command's)",
        },
    }
    path = heart.dir / "receipts" / "replay.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, receipt)
    return receipt


def amend_beat_numbers(heart, receipts):
    """After the replay screen has written ``beat-realism.json`` into the launcher's beat record,
    the ``beat`` receipt of a registry heart gets the beat's numbers (volumes, E/A, realism flags)
    from it, as ``whole_model`` leaves them for a CT heart; the receipt names the source."""
    path = heart.dir / "receipts" / "beat.json"
    beat = json.loads(path.read_text())
    beat["numbers"] = {
        **(beat.get("numbers") or {}),
        **report.beat_numbers(heart.run, heart.beat_number),
        "numbers_from": "beat-realism.json written by the replay screen (the launcher writes none)",
    }
    write_json(path, beat)
    receipts["beat"] = beat


def replay_spec(heart):
    inputs = file_inputs(
        {
            "beat_metrics": heart.full_beat / "metrics.json",
            "beat_main_run": heart.run / "full-beat.main-run.json",
        }
    )

    start_ms, duration_ms = cycle.replay_window_ms(heart.beat_number, heart.cycle_s)

    def finish(result):
        metrics = heart.replay / "metrics.json"
        if result["exit_code"] != 0 or not metrics.is_file():
            error = report.last_error(log_tail(result["log"])) or {}
            return "failed", {}, {"name": error.get("name") or result["exit"], **error}
        return "complete", {"replay_metrics_sha256": file_sha256(metrics)}, None

    return {
        "inputs": inputs,
        "settings": {
            "start_offset_ms": start_ms,
            "duration_ms": duration_ms,
            "device": heart.device,
        },
        "command": heart.python(
            "whole_model_replay",
            heart.full_beat,
            "--output",
            heart.replay,
            "--device",
            heart.device,
            "--start-offset-ms",
            start_ms,
            "--duration-ms",
            duration_ms,
        ),
        "environment": heart.gpu_environment(),
        "outputs": {"metrics": heart.replay / "metrics.json"},
        "out_dir": heart.replay_dir,
        "gpu": True,
        "finish": finish,
    }


def own_beat_folder(heart):
    """An adopted beat is never written to. ``<case>/beat`` of a driver adoption links to the old
    folder, and ``beat_realism`` writes its ``beat-realism.json`` into the ``full-beat`` it reads
    (532's recorded beat was rewritten that way, with the paths of the new chain): the link is
    replaced by a folder of links to the old one, ``full-beat/beat-realism.json`` being a copy, so
    the replay screen writes into this chain's folder only. A beat run here and a hand beat adopted
    here (already such a folder) are left as they are; returns whether it changed anything."""
    beat = heart.beat
    if not beat.is_symlink():
        return False
    source = beat.resolve()
    beat.unlink()
    beat.mkdir()
    for entry in sorted(source.iterdir()):
        if entry.name != "run":
            (beat / entry.name).symlink_to(entry.resolve())
    _shadow_directory(source / "run", heart.run)
    full = source / "run" / "full-beat"
    if heart.full_beat.is_symlink():
        heart.full_beat.unlink()
    _shadow_directory(full, heart.full_beat, copy=("beat-realism.json",))
    return True


def replay_screen_spec(heart):
    files = {
        "replay_metrics": heart.replay / "metrics.json",
        "beat_metrics": heart.full_beat / "metrics.json",
    }
    waivers = [w for w in report.load_waivers() if w["case"] == heart.case]
    if waivers:
        files["reviewed_heart"] = heart.heart
        files["owner_waivers"] = report.WAIVERS
    inputs = file_inputs(files)
    waivers = [w for w in waivers if w["heart_sha256"] == inputs["reviewed_heart"]["sha256"]]

    def finish(result):
        path = heart.full_beat / "beat-realism.json"
        if result["exit_code"] != 0 or not path.is_file():
            return "failed", {}, {"name": result["exit"]}
        document = json.loads(path.read_text())
        shutil.copy2(path, heart.replay_screen_dir / "beat-realism-with-replay.json")
        verdict, problem, waived = report.replay_screen_outcome(document, heart.case, waivers)
        numbers = report.replay_numbers(document)
        numbers["beat_flags"] = report.flag_rows(
            report.beat_of(document, heart.beat_number).get("flags")
        )
        if waived:
            numbers["waived"] = waived
        return verdict, numbers, problem

    return {
        "inputs": inputs,
        "settings": heart.stage_settings(),
        "command": heart.python(
            "beat_realism",
            heart.full_beat,
            "--replay",
            heart.replay,
            "--period",
            repr(heart.cycle_s),
        ),
        "environment": {"CUDA_VISIBLE_DEVICES": ""},
        "outputs": {"realism": heart.replay_screen_dir / "beat-realism-with-replay.json"},
        "out_dir": heart.replay_screen_dir,
        "gpu": False,
        "prepare": lambda: own_beat_folder(heart),
        "finish": finish,
    }


def screen_spec(heart):
    files = {
        "heart": heart.beat_inputs / heart.heart.name,
        "beat_metrics": heart.full_beat / "metrics.json",
        **tree_files(heart),
    }
    inputs = file_inputs(files)

    def finish(result):
        path = heart.screen / "screen.json"
        if result["exit_code"] != 0 or not path.is_file():
            error = report.last_error(log_tail(result["log"])) or {}
            return "failed", {}, {"name": error.get("name") or result["exit"], **error}
        screen = json.loads(path.read_text())
        verdict, problem = report.screen_verdict(screen)
        numbers = report.screen_numbers(screen, heart.screen / "fit" / "model.json")
        return verdict, numbers, problem

    return {
        "inputs": inputs,
        "settings": {
            "device": heart.device,
            **heart.stage_settings(),
            "chest": heart.chest,
        },
        "command": heart.python(
            "beat_screen",
            "--case",
            heart.case,
            "--beat-run",
            heart.run,
            "--heart",
            heart.beat_inputs / heart.heart.name,
            "--replay",
            heart.replay,
            "--trees",
            heart.trees,
            "--output",
            heart.screen,
            "--device",
            heart.device,
            "--beat",
            heart.beat_number,
            "--cycle-length-s",
            repr(heart.cycle_s),
            "--chest",
            heart.chest,
        ),
        "environment": heart.gpu_environment(),
        "outputs": {"screen": heart.screen / "screen.json"},
        "out_dir": heart.screen_dir,
        "gpu": True,
        "finish": finish,
    }


def imaging_spec(heart):
    from . import cohort_imaging, cohort_imaging_qualify

    template = json.loads(cohort_imaging.TEMPLATE.read_text())
    pins = cohort_imaging.pinned_inputs(template)
    if heart.registry:  # no screen, no generated heart or tree: the beat's own case and records
        own = {"mechanics_case": Path(heart.registry["mechanics"]) / "case.npz"}
    else:
        own = {
            "screen": heart.screen / "screen.json",
            "heart": heart.beat_inputs / heart.heart.name,
        }
    inputs = file_inputs(
        {
            **own,
            "beat_manifest": heart.full_beat / "beat-manifest.json",
            "replay_metrics": heart.replay / "metrics.json",
            **({} if heart.registry else {"registry": heart.trees / "vessel-registry.json"}),
            "request_template": cohort_imaging.TEMPLATE,
            "contract": cohort_imaging_qualify.CONTRACT,
            "roles": pins["roles"],
            "materials": pins["materials"],
        }
    )
    record = heart.imaging / cohort_imaging.STAGE_RECORD

    def finish(result):
        document = json.loads(record.read_text()) if record.is_file() else {}
        numbers = {
            "qualification": document.get("qualification"),
            "coverage": document.get("coverage"),
            "planes": document.get("planes"),
            "lift": (document.get("fit") or {}).get("lift"),
            "readback": document.get("readback"),
            "arterial_layer": document.get("arterial_layer"),
            "volumes": {
                k: v
                for k, v in (document.get("volumes") or {}).items()
                if k.endswith(("_summary_20_phases", "_summary_dense_beat"))
            },
            "steps": document.get("steps"),
            "scan_workers": document.get("scan_workers"),
        }
        if document.get("refusal"):
            return "refused", numbers, document["refusal"]
        if result["exit_code"] != 0 or document.get("failure") or not document:
            failure = document.get("failure") or {"name": result["exit"]}
            return "failed", numbers, failure
        return "complete", numbers, None

    return {
        "inputs": inputs,
        "settings": {
            "device": heart.device,
            **heart.stage_settings(),
            "chest": heart.chest,
        },
        "command": heart.python(
            "cohort_imaging",
            "run",
            "--chain-dir",
            heart.dir,
            "--output",
            heart.imaging,
            "--device",
            heart.device,
            "--beat",
            heart.beat_number,
            "--beats",
            heart.beats,
            "--cycle-length-s",
            repr(heart.cycle_s),
            "--chest",
            heart.chest,
            *([] if heart.scan_workers is None else ["--scan-workers", heart.scan_workers]),
        ),
        "environment": heart.gpu_environment(),
        "outputs": {"imaging": record},
        "out_dir": heart.imaging,
        "gpu": True,
        "finish": finish,
    }


SPECS = {
    "fit": fit_spec,
    "build": build_spec,
    "beat": beat_spec,
    "replay": replay_spec,
    "replay_screen": replay_screen_spec,
    "screen": screen_spec,
    "imaging": imaging_spec,
}


# ---------------------------------------------------------------------------- chain.json, cohort


def _short(value, limit=90):
    text = value if isinstance(value, str) else json.dumps(value, default=float)
    return text if len(text) <= limit else text[: limit - 1] + "…"


def flag_text(flag):
    detail = ""
    if flag.get("value") is not None:
        detail = f" {_short(flag['value'], 70)}"
        if flag.get("threshold") is not None:
            detail += f" (limit {_short(flag['threshold'], 30)})"
    return f"{flag['name']}{detail}"


def chain_document(case, receipts, source, to):
    """The stage table of one heart, its outcome and the line of the cohort table."""
    rows, stopped = [], None
    for name in STAGES:
        receipt = receipts.get(name)
        if receipt is None:
            if stopped and name != "fit":
                rows.append({"stage": name, "verdict": "not run"})
            elif name != "fit":
                rows.append({"stage": name, "verdict": "pending"})
            continue
        row = {
            "stage": name,
            "verdict": receipt["verdict"],
            "exit": receipt.get("exit"),
            "wall_s": receipt.get("wall_s"),
            "peak_rss_mb": receipt.get("peak_rss_mb"),
            "peak_gpu_mb": receipt.get("peak_gpu_mb"),
            "problem": receipt.get("problem"),
            "source_differs": bool(
                (receipt.get("source") or {}).get("tree_sha256") != source["tree_sha256"]
            ),
            "source": receipt.get("source"),
            "receipt": str(Path(receipt["output_dir"]).parent / "receipts" / f"{name}.json")
            if not receipt.get("adopted")
            else receipt["adopted"]["new_receipt"],
            "numbers": receipt.get("numbers"),
            "waived": receipt.get("waived"),
            "adopted": receipt.get("adopted"),
        }
        rows.append(row)
        if receipt["verdict"] not in ("complete", reg.NOT_APPLICABLE_VERDICT) and stopped is None:
            stopped = row
    document = {
        "schema": "cohort-chain-v1",
        "case": str(case),
        "to": to,
        "stages": rows,
        "wall_s_recorded": round(sum(r.get("wall_s") or 0 for r in rows)),
        "source_now": source,
    }
    document["outcome"], document["line"] = outcome(case, rows, stopped, to)
    return document


def outcome(case, rows, stopped, to="screen"):
    by = {r["stage"]: r for r in rows}
    fit = (by.get("fit") or {}).get("numbers") or (
        ((by.get("build") or {}).get("numbers") or {}).get("fit")
    )
    withheld = (
        f"; fit withheld: {', '.join(sorted(fit.get('refused_gates') or {}))}"
        if (fit or {}).get("stage_status") == "withheld"
        else ""
    )
    if stopped:
        problem = stopped.get("problem") or {}
        if stopped["verdict"] == "refused":
            where = stopped["stage"] + (f" ({problem['stage']})" if problem.get("stage") else "")
            text = f"refused at {where} by {problem.get('criterion')}"
            message = problem.get("message")
            if message and problem.get("criterion") not in str(message)[:60]:
                text += f": {_short(message, 160)}"
            return "refused", f"{case}: {text}{withheld}"
        name = problem.get("name") or stopped.get("exit")
        where = stopped["stage"] + (f" ({problem['stage']})" if problem.get("stage") else "")
        return "failed", f"{case}: failed at {where}: {name}" + (
            f" ({_short(problem['message'], 120)})" if problem.get("message") else ""
        ) + withheld
    done = [r for r in rows if r["verdict"] == "complete"]
    names = {r["stage"] for r in done}
    last = [s for s in STAGES if s in names]
    beat = (by.get("beat") or {}).get("numbers") or {}
    flags = list(beat.get("realism_flags") or [])
    notes = []
    if beat.get("realism_report_found") is False:  # no flags read is not "no flags"
        notes.append("beat realism report missing: the flags of the beat are unknown")
    replay_screen = (by.get("replay_screen") or {}).get("numbers") or {}
    passage = replay_screen.get("port_passage_report")
    if passage is None and replay_screen.get("port_passage_warnings") is None:
        passage = "not recorded" if replay_screen else None  # a receipt of before the field
    if passage not in (None, "found"):  # no warning list read is not "no warnings"
        notes.append(f"port-passage report {passage}: the port warnings of the replay are unknown")
    if beat:
        e_over_a = beat.get("e_over_a") or {}
        notes.append(
            "E/A "
            + ", ".join(
                f"{name} {_g(e_over_a.get(name), '.2f')}" for name in ("mitral", "tricuspid")
            )
        )
    build = (by.get("build") or {}).get("numbers") or {}
    fit = build.get("fit") or {}
    if fit.get("stage_status") == "withheld":
        notes.append("fit withheld: " + ", ".join(sorted(fit.get("refused_gates") or {})))
    phase = fit.get("phase_signature") or {}
    if fit and phase.get("status") != "standard":
        notes.append(f"phase {phase.get('status', 'unknown')}{_phase_ratios(phase)}")
    coronary = build.get("coronary") or {}
    from .coronary_graph import DEFAULT_SEAT_RULE

    if coronary.get("seat_rule") not in (None, DEFAULT_SEAT_RULE):
        tried = ", ".join(coronary.get("seat_rules_tried") or [])
        how = f"tried {tried}" if tried else "pinned in the configuration"
        notes.append(f"coronary seat rule {coronary['seat_rule']} ({how})")
    warnings = build.get("warnings") or {}
    if warnings:
        notes.append(f"{len(warnings)} warnings: " + ", ".join(sorted(warnings)))
    halves = ((by.get("beat") or {}).get("numbers") or {}).get("beat") or {}
    if halves.get("half_step_retries"):
        times = ", ".join(f"{t:.3f}" for t in halves.get("half_step_retries_s") or [])
        notes.append(f"{halves['half_step_retries']} steps retried at half size (at {times} s)")
    differs = [r["stage"] for r in rows if r.get("source_differs")]
    if differs:
        notes.append("source differs: " + ", ".join(differs))
    notes += _provenance_notes(rows)
    notes += _reuse_notes(by.get("beat"))
    if not last or last[-1] != to or to not in ("screen", "imaging"):
        reached = last[-1] if last else "nothing"
        return "partial", "; ".join([f"{case}: ran to {reached}, all complete so far", *notes])
    head = (
        f"complete, {len(flags)} realism flag{'s' if len(flags) != 1 else ''}: "
        + "; ".join(flag_text(f) for f in flags)
        if flags
        else "complete"
    )
    return "complete" if not flags else "complete_with_flags", f"{case}: " + "; ".join(
        [head, *notes]
    )


def _provenance_notes(rows):
    """Waived checks (the stage's own flag and value, labeled with the owner's decision) and
    stages adopted from an earlier folder."""
    notes = []
    for row in rows:
        for waived in row.get("waived") or []:
            port = (waived.get("scope") or {}).get("port")
            value = waived.get("value")
            value = "; ".join(map(str, value)) if isinstance(value, list) else value
            notes.append(
                f"waived {waived['check']}{f' {port}' if port else ''} ({_short(value, 120)}; "
                f"{waived['label']})"
            )
    adopted = {}
    for row in rows:
        if row.get("adopted"):
            kind = HAND_PROVENANCE if row["adopted"].get("hand_run") else "adopted"
            adopted.setdefault((kind, Path(row["adopted"]["old_folder"]).name), []).append(
                row["stage"]
            )
    notes += [
        f"{kind} {', '.join(stages)} from {folder}" for (kind, folder), stages in adopted.items()
    ]
    return notes


def _run_label(path):
    """``OUT/case`` of the beat run folder ``OUT/case/beat/run`` that a path lies in."""
    parts = Path(path).parts
    for index in range(len(parts) - 1, 1, -1):
        if parts[index] == "run" and parts[index - 1] == "beat":
            return "/".join(parts[max(index - 3, 0) : index - 1])
    return str(path)


def _reuse_notes(beat_row):
    """One note per earlier run that the beat run took pieces or stages from: the pieces of the
    preparation, the sac, the valves, the lift conversion and the electrical geometry. The
    receipt of the beat has the paths and the keys."""
    reuse = ((beat_row or {}).get("numbers") or {}).get("reuse") or {}
    taken = {}
    entries = [
        *((n, e.get("reused_from")) for n, e in (reuse.get("pieces") or {}).items()),
        *((n, e.get("reused_from")) for n, e in (reuse.get("stages") or {}).items()),
    ]
    for name, source in entries:
        if source:
            taken.setdefault(_run_label(source), []).append(name)
    return [f"took {', '.join(names)} from {label}" for label, names in taken.items()]


def _phase_ratios(phase):
    parts = [
        f"{label} {phase[key]:.2f}"
        for key, label in (("lv_over_lv_myocardium", "LV/myo"), ("la_over_lv", "LA/LV"))
        if phase.get(key) is not None
    ]
    return f" ({', '.join(parts)})" if parts else ""


def _g(value, spec=".1f", empty="-"):
    return empty if value is None else format(value, spec)


def by_stage(document, name):
    """The key numbers of one stage of a chain document (empty when it did not run)."""
    return next((r.get("numbers") or {} for r in document["stages"] if r["stage"] == name), {})


def folder_documents(output, documents):
    """The chain documents of every case folder of ``output``: this invocation's own ``documents``
    where it ran the case, else the folder's ``chain.json`` of an earlier invocation (one that
    cannot be read is a document that says so, never a missing line). Sorted by case folder."""
    output = Path(output)
    by_case = {d["case"]: d for d in documents}
    for path in sorted(output.glob("*/chain.json")):
        case = path.parent.name
        if case in by_case:
            continue
        try:
            by_case[case] = json.loads(path.read_text())
        except (OSError, ValueError) as error:
            by_case[case] = {
                "case": case,
                "outcome": "unknown",
                "line": f"{case}: chain.json unreadable ({type(error).__name__}), state unknown",
                "stages": [],
                "wall_s_recorded": 0,
            }
    return [by_case[case] for case in sorted(by_case)]


def write_cohort(output, documents, wall_s):
    """``cohort.md`` and ``cohort.json`` of ``output``: every case folder of it, not only the
    hearts this invocation ran (``wall_s`` is this invocation's)."""
    output = Path(output)
    every = folder_documents(output, documents)
    (output / "cohort.md").write_text(cohort_markdown(every, wall_s))
    write_json(output / "cohort.json", {"hearts": every, "driver_wall_s": round(wall_s, 1)})


def cohort_markdown(documents, wall_s=None):
    """``cohort.md``: one line per heart, the stage times and the numbers of the beat tests."""
    lines = ["# Cohort chain", "", "One line per heart:", ""]
    lines += [f"- {d['line']}" for d in documents]
    lines += [
        "",
        "Stage wall times in seconds. A fit check uses an existing mesh. "
        "Stage completion records buildability. CT geometry has a separate verdict. "
        "The recorded total excludes frontend work.",
        "",
        "| case | " + " | ".join(STAGES) + " | CT geometry | recorded total |",
        "|---|" + "---|" * (len(STAGES) + 2),
    ]
    for d in documents:
        by = {r["stage"]: r for r in d["stages"]}
        cells = []
        for name in STAGES:
            row = by.get(name)
            if row is None:
                cells.append("-")
            elif row["verdict"] in ("not run", "pending"):
                cells.append(row["verdict"])
            else:
                check = name == "fit" and (row.get("numbers") or {}).get("operation") == "check"
                prefix = "check " if check else ""
                cells.append(f"{prefix}{row['verdict']} {_g(row.get('wall_s'), '.0f')}")
        fit = (by.get("fit") or {}).get("numbers") or {}
        cells.append(fit.get("stage_status") or "unknown")
        lines.append(f"| {d['case']} | " + " | ".join(cells) + f" | {d['wall_s_recorded']} |")
    lines += [
        "",
        "Beat, replay and screen (one beat from rest; numbers as the stages recorded them):",
        "",
        "| case | phase (CT LV/myo, LA/LV) | LV cavity/wall at start | LV EDV/ESV mL | LV EF % | "
        "RV EDV/ESV mL | LA peak mmHg | min det F (label) | replay >5 m/s % | replay max m/s | "
        "screen clearances mm | retries | steps retried at half size |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for d in documents:
        by = {r["stage"]: (r.get("numbers") or {}) for r in d["stages"]}
        beat, replay, screen = by.get("beat", {}), by.get("replay_screen", {}), by.get("screen", {})
        if not beat:
            continue
        volumes = beat.get("volumes_ml") or {}
        lv, rv = volumes.get("LV") or {}, volumes.get("RV") or {}
        cell = beat.get("min_det_f_cell") or {}
        share = (replay.get("frame_share_above_m_s") or {}).get("5")
        clearances = screen.get("min_clearance_beyond_ostium_mm") or {}
        ef = lv.get("ejection_fraction")
        phase = ((by_stage(d, "build").get("fit")) or {}).get("phase_signature") or {}
        lines.append(
            f"| {d['case']} | {phase.get('status', 'unknown')}{_phase_ratios(phase)} | "
            f"{_g(beat.get('reference_lv_cavity_over_wall'), '.2f')} | "
            f"{_g(lv.get('edv_ml'), '.2f')} / {_g(lv.get('esv_ml'), '.2f')} | "
            f"{_g(None if ef is None else 100 * ef)} | "
            f"{_g(rv.get('edv_ml'), '.2f')} / {_g(rv.get('esv_ml'), '.2f')} | "
            f"{_g(beat.get('left_atrial_pressure_peak_mmhg'))} | "
            f"{_g((beat.get('beat') or {}).get('min_det_f'), '.3f')} ({cell.get('label', '-')}) | "
            f"{_g(None if share is None else 100 * share, '.2f')} | "
            f"{_g(replay.get('max_speed_after_start_m_s'), '.2f')} | "
            f"{', '.join(f'{k} {v:+.3f}' for k, v in clearances.items() if v is not None) or '-'}"
            f" | {_g((beat.get('beat') or {}).get('retries'), 'd')} | {_half_steps(beat)} |"
        )
    rows = [
        (d["case"], by_stage(d, "beat"))
        for d in documents
        if len(by_stage(d, "beat").get("beats") or []) > 1
        or (by_stage(d, "beat").get("cycle_length_s") or cycle.DEFAULT_CYCLE_S)
        != cycle.DEFAULT_CYCLE_S
    ]
    if rows:
        lines += [
            "",
            "Per beat of the runs with several beats or another cycle length (periodicity step: "
            "left ventricular volume of the first frame minus the last, mL and share of the beat's "
            "stroke volume):",
            "",
            "| case | cycle s | beat | LV peak mmHg | LV EDV/ESV mL | LV SV mL | EF % | step mL | "
            "step % of SV | flags |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for case, beat in rows:
            for row in beat["beats"]:
                ef, step = row.get("lv_ejection_fraction"), row.get("periodicity") or {}
                share = step.get("lv_step_over_stroke_volume")
                lines.append(
                    f"| {case} | {_g(beat.get('cycle_length_s'), 'g')} | {row['beat']} | "
                    f"{_g(row.get('lv_peak_mmhg'))} | {_g(row.get('lv_edv_ml'))} / "
                    f"{_g(row.get('lv_esv_ml'))} | {_g(row.get('lv_stroke_volume_ml'))} | "
                    f"{_g(None if ef is None else 100 * ef)} | "
                    f"{_g(step.get('lv_step_last_to_first_ml'), '+.1f')} | "
                    f"{_g(None if share is None else 100 * share)} | "
                    f"{', '.join(row.get('flags') or []) or '-'} |"
                )
    chains = [
        d for d in documents if len(d.get("lineage") or []) > 1 or d.get("successor_not_possible")
    ]
    if chains:
        lines += [
            "",
            "Lineage of hearts that needed a successor (the last folder gives the verdict):",
            "",
        ]
        for d in chains:
            for row in d["lineage"]:
                lift = row.get("build_lift") or {}
                pre = row.get("preflight") or {}
                lines.append(
                    f"- {d['case']} {row['role']}: seed {row.get('seed')} "
                    f"(relax {row.get('relaxed_level')}, {row.get('seat_rule')}), build lift "
                    f"{lift.get('status')} {_g(lift.get('worst_clearance_mm'), '.4f')} mm, "
                    f"preflight {pre.get('status')} {_g(pre.get('worst_clearance_mm'), '.4f')} mm; "
                    f"{row['outcome']}; {row['folder']}"
                )
            if d.get("successor_not_possible"):
                lines.append(f"- {d['case']}: no successor: {d['successor_not_possible']}")
    if wall_s is not None:
        lines += ["", f"Driver wall time of this invocation: {wall_s:.0f} s."]
    return "\n".join(lines) + "\n"


def _half_steps(beat):
    """Steps of the beat that the half-step retry took, with their times; ``unknown`` for a beat
    recorded before the retry existed."""
    block = beat.get("beat") or {}
    count, times = block.get("half_step_retries"), block.get("half_step_retries_s") or []
    if count is None:
        return "unknown"
    return f"{count} ({', '.join(f'{t:.3f}' for t in times)} s)" if count else "0"


# ---------------------------------------------------------------------------- driver


PACK_STAGES = ("fit", "build")
"""The stages a packed heart does not run: its finished mesh is the pack's."""


def pack_build_folder(heart, pack, *, say=print):
    """Lay out the build folder of a heart from its unpacked mesh pack and record the two stages
    that the pack stands for.

    ``pack``: ``data/ct<N>-mesh`` (``scripts/ct_inputs.py unpack --case N --pack mesh``): the
    finished heart, fat, the seated coronary trees with their registry, the whole-model
    configuration of the beat and the two records of the build (``coronary-selection.json``,
    ``build-record.json``). ``<case>/build/<case>/rebuild`` gets symbolic links to them in the
    places the later stages read (``heart/heart.npz``, ``fat/fat-best.npz``, ``coronary/trees``,
    ``coronary/coronary-selection.json``, ``whole-model-config.json``). ``receipts/fit.json`` and
    ``build.json`` say ``complete`` by the pack, with the pack manifest's sha256; the build
    receipt's numbers are the pack's build record (the numbers the driver reads from any build and
    its fit folder), so that the stage table, the caption draft and the heart's line report the fit
    status, warnings and coronary choice as for a heart built here. A pack without the two records
    (``scripts/ct_inputs.py pack --case N --add-build-records``) is refused by name: the heart scale
    the coronaries were screened at is not guessed, and the numbers are not reported as none."""
    pack = Path(pack).resolve()
    manifest_path = pack / "manifest.json"
    if not manifest_path.is_file():
        raise ChainError(
            f"PackMissing: {manifest_path} "
            f"(uv run python scripts/ct_inputs.py unpack --case {heart.case} --pack mesh)"
        )
    manifest = json.loads(manifest_path.read_text())
    selection, record_path = pack / "coronary-selection.json", pack / "build-record.json"
    for needed in (selection, record_path):
        if not needed.is_file():
            raise ChainError(
                f"PackLacks{''.join(w.capitalize() for w in needed.stem.split('-'))}: {pack} has "
                f"no {needed.name} (scripts/ct_inputs.py pack --case {heart.case} "
                "--add-build-records); the screen, the imaging and the report need it"
            )
    record = json.loads(record_path.read_text())
    by_name = {e["name"]: e["sha256"] for e in manifest["files"]}
    if str(record.get("case")) != heart.case or record["numbers"]["identity"][
        "heart"
    ] != by_name.get("heart.npz"):
        raise ChainError(f"PackBuildRecordDiffers: {record_path} is not the build of {pack}")
    links = {
        heart.heart: pack / "heart.npz",
        heart.fat: pack / "fat-best.npz",
        heart.build_config: pack / "whole-model-config.json",
        heart.trees: pack / "trees",
        heart.trees.parent / "coronary-selection.json": selection,
    }
    for link, target in links.items():
        if not target.exists():
            raise ChainError(f"PackMissing: {target}")
        link.parent.mkdir(parents=True, exist_ok=True)
        if link.is_symlink() or link.exists():
            if link.resolve() != target.resolve():
                raise ChainError(f"PackFolderDiffers: {link} is not {target}")
            continue
        link.symlink_to(target)
    inputs = file_inputs({"pack_manifest": manifest_path, "build_record": record_path})
    receipts = heart.dir / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    for name in PACK_STAGES:
        path = receipts / f"{name}.json"
        if path.is_file():
            continue
        receipt = {
            "schema": SCHEMA,
            "case": heart.case,
            "stage": name,
            "inputs": inputs,
            "settings": {"pack": manifest.get("version")},
            "output_dir": str(pack),
            "verdict": "complete",
            "problem": None,
            "numbers": {
                **(record["numbers"] if name == "build" else {}),
                "pack": {"version": manifest.get("version"), "labels": manifest["heart"]["labels"]},
            },
            "adopted": {
                "hand_run": False,
                "provenance": "pack",
                "old_folder": str(pack),
                "new_receipt": str(path),
                "adopted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "note": "the finished mesh of this heart is the pack's; its fit and build ran in "
                "the run the pack was made from (manifest heart.source_run)",
            },
        }
        write_json(path, receipt)
    heart.pack = pack
    say(f"{heart.case}: fit and build are the pack {pack} ({manifest.get('version')})")


def registry_folder(heart, data, source, *, say=print):
    """Lay out the chain folder of the Karlsruhe reference heart (``cohort_registry``): the marker
    that names its dataset and mechanics case, and the receipts of the stages that do not exist for
    it (``fit``, ``build``, ``screen``) with the verdict ``not_applicable`` and the reason, never
    ``complete``. A dataset that is not unpacked is the named ``PackageMissing`` with the
    command."""
    from cardioforger.core.artifacts import PackageMissing

    data = Path(data).resolve()
    mechanics = reg.mechanics_of(data) / "case.npz"
    if not mechanics.is_file():
        raise ChainError(
            f"PackageMissing: {mechanics} (uv run python scripts/data_package.py unpack; "
            f"data root {data.parent})"
        ) from PackageMissing(str(mechanics))
    heart.registry = reg.write_marker(heart.dir, heart.case, data)
    receipts = heart.dir / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    for name, reason in reg.NOT_APPLICABLE_STAGES.items():
        path = receipts / f"{name}.json"
        document = {
            "schema": SCHEMA,
            "case": heart.case,
            "stage": name,
            "inputs": {},
            "settings": {"registry_heart": reg.HEARTS[heart.case]},
            "output_dir": str(heart.dir / name),
            "source": source,
            "verdict": reg.NOT_APPLICABLE_VERDICT,
            "problem": None,
            "numbers": {"not_applicable": f"{reg.NOT_APPLICABLE}: {reason}"},
        }
        if (
            not path.is_file()
            or json.loads(path.read_text()).get("settings") != document["settings"]
        ):
            write_json(path, document)
    say(
        f"{heart.case}: registry heart {reg.HEARTS[heart.case]} ({data}); "
        f"{', '.join(reg.NOT_APPLICABLE_STAGES)} are {reg.NOT_APPLICABLE}"
    )


def _stage(heart, name, source, to, receipts, say):
    """One stage of one heart with its variant and lineage records; the receipt is stored in
    ``receipts``. Returns whether the stage is complete."""
    try:
        spec = (
            registry_beat_spec(heart) if heart.registry and name == "beat" else SPECS[name](heart)
        )
    except ChainError as error:  # an input that does not exist or cannot be pinned
        receipts[name] = {
            "schema": SCHEMA,
            "case": heart.case,
            "stage": name,
            "verdict": "failed",
            "exit": None,
            "problem": {"name": "ChainError", "message": str(error)},
            "output_dir": str(heart.dir / name),
            "numbers": {},
        }
        say(f"{heart.case} {name}: failed before it started: {error}")
        return False
    if heart.lineage:  # a successor's receipts name its predecessor and the exclusions
        spec["lineage"] = heart.lineage
    if heart.variant is not None:  # every receipt names the overlay and its hash
        spec["variant"] = heart.variant.record(heart.variant_file)
        if name not in ("fit", "build"):  # those are the baseline's, adopted
            spec["settings"] = {
                **spec["settings"],
                "variant": {"name": heart.variant.name, "sha256": heart.variant.sha256},
            }
    if name == "imaging":  # the caption draft reads the chain so far
        write_json(heart.dir / "chain.json", chain_document(heart.case, receipts, source, to))
    receipt, _ = run_stage(heart.dir, name, spec, source, say=say)
    receipts[name] = receipt
    if heart.registry and receipt["verdict"] == "complete":
        if name == "beat":  # the launcher ran the replay too
            receipts["replay"] = write_replay_receipt(heart, receipt)
        elif name == "replay_screen":
            amend_beat_numbers(heart, receipts)
    return receipt["verdict"] == "complete"


def _sequence(heart, names, source, to, say, so_far=None):
    """The stages ``names`` in order, ending at the first that is not complete; their receipts
    added to those ``so_far`` (the chain document of the imaging stage reads them all)."""
    receipts = dict(so_far or {})
    for name in names:
        if not _stage(heart, name, source, to, receipts, say):
            break
    return receipts


def run_heart(heart, source, *, to="screen", overlap=False, say=print):
    """Run the stages of one heart up to ``to``; returns its chain document (also written).

    A stage that is not ``complete`` ends the heart's chain: later stages are not run.
    ``overlap``: the screen reads no replay (the heart is never scaled), so it runs beside the
    replay and its screen instead of after them; the card needs room for
    both (replay about 4 GB, screen about 11 GB). Each stage keeps its own inputs and receipt."""
    names = list(STAGES)[: list(STAGES).index(to) + 1]
    known = {}
    if heart.pack is not None:  # fit and build are the pack's, recorded by pack_build_folder
        for name in PACK_STAGES:
            known[name] = json.loads((heart.dir / "receipts" / f"{name}.json").read_text())
        names = [n for n in names if n not in PACK_STAGES]
    if heart.registry:  # not applicable stages are recorded; the replay comes with the beat
        for name in reg.NOT_APPLICABLE_STAGES:
            known[name] = json.loads((heart.dir / "receipts" / f"{name}.json").read_text())
        names = [n for n in names if n not in (*reg.NOT_APPLICABLE_STAGES, "replay")]
    if not (overlap and "replay" in names and "screen" in names):
        receipts = _sequence(heart, names, source, to, say, known)
    else:
        from concurrent.futures import ThreadPoolExecutor

        before = names[: names.index("replay")]
        beside = [n for n in names if n in ("replay", "replay_screen")]
        later = [n for n in names if n not in (*before, *beside, "screen")]
        receipts = _sequence(heart, before, source, to, say, known)
        if len(receipts) == len(before) + len(known) and all(
            r["verdict"] == "complete" for r in receipts.values()
        ):
            with ThreadPoolExecutor(max_workers=2) as pool:
                first = pool.submit(_sequence, heart, beside, source, to, say)
                second = pool.submit(_sequence, heart, ["screen"], source, to, say)
                for future in (first, second):
                    receipts.update(future.result())
            if len(receipts) == len(known) + len(before) + len(beside) + 1 and all(
                r["verdict"] == "complete" for r in receipts.values()
            ):
                receipts = _sequence(heart, later, source, to, say, receipts)
    document = chain_document(heart.case, receipts, source, to)
    if heart.variant is not None:
        document["variant"] = heart.variant.record(heart.variant_file)
    heart.dir.mkdir(parents=True, exist_ok=True)
    write_json(heart.dir / "chain.json", document)
    return document


# ---------------------------------------------------------------------------- successors


def refused_by_lift_preflight(document):
    """Whether the chain stopped at the beat stage by ``coronary_lift_preflight`` and by nothing
    else (a refusal of any other stage or criterion, a failure, a complete chain: no)."""
    stopped = next((r for r in document["stages"] if r["verdict"] not in ("complete",)), None)
    problem = (stopped or {}).get("problem") or {}
    return bool(
        stopped
        and stopped["stage"] == "beat"
        and stopped["verdict"] == "refused"
        and problem.get("criterion") == LIFT_PREFLIGHT
    )


def refused_tree(heart):
    """``(exclusion, None)`` of the tree this heart's build delivered when a successor can exclude
    it, else ``(None, why)``. ``exclusion`` is ``"SEED@RULE"`` when the seat ladder has a rung
    after the rule that seated the refused tree (the successor keeps the tree and seats it with
    the next rule: the documented fallback rung, higher by the rules' own offsets), else the bare
    seed (the successor takes the next tree). Only a seed of the primary generator's ladder can be
    excluded (the ladder of the selection record; a heart built from a fixed tree has none, and
    the fallback generator's seed of the same number is another tree)."""
    path = heart.rebuild / "coronary" / "coronary-selection.json"
    if not path.is_file():
        return None, "the build has no coronary selection record (a fixed tree, no ladder)"
    selection = json.loads(path.read_text())
    primary = selection.get("generator", "atlas-v1")
    chosen = selection.get("chosen_generator", primary)
    if chosen != primary:
        return None, (
            f"the refused tree is seed {selection.get('chosen_seed')} of the fallback generator "
            f"{chosen}, which no exclusion can name"
        )
    if selection.get("chosen_seed") is None:
        return None, "the selection record names no chosen seed"
    seed = int(selection["chosen_seed"])
    rules = list(selection.get("seat_rules") or ())
    rule = selection.get("chosen_seat_rule")
    if rule in rules[:-1]:
        return f"{seed}@{rule}", None
    return seed, None


def lineage_row(heart, document, role):
    """One folder of a heart's lineage: its seed, rule, lift verdicts, stage seconds, outcome."""
    by = {r["stage"]: r for r in document["stages"]}
    build = (by.get("build") or {}).get("numbers") or {}
    coronary = build.get("coronary") or {}
    preflight = ((by.get("beat") or {}).get("numbers") or {}).get("coronary_lift_preflight") or {}
    return {
        "role": role,
        "folder": str(heart.dir),
        "outcome": document["outcome"],
        "line": document["line"],
        "seed": coronary.get("seed"),
        "generator": coronary.get("generator"),
        "relaxed_level": coronary.get("relaxed_level"),
        "seat_rule": coronary.get("seat_rule"),
        "build_lift": coronary.get("lift"),
        "preflight": {
            k: preflight.get(k)
            for k in ("pass", "status", "worst_segment", "worst_clearance_mm", "failing_segments")
        }
        or None,
        "stage_wall_s": {
            r["stage"]: r.get("wall_s") for r in document["stages"] if r.get("wall_s")
        },
        "lineage": heart.lineage,
    }


def run_with_successors(
    heart, make_successor, source, *, to="screen", successors=0, overlap=False, say=print
):
    """``run_heart`` and, while the beat is refused by ``coronary_lift_preflight`` and by nothing
    else, a successor of the heart in a new folder beside the refused one (``successor-N``) that
    takes over the stages independent of the tree, excludes the refused seed with the refusing
    receipt as its reason and runs the chain again; at most ``successors`` of them. The refused
    folder stays as it is (receipts, nothing retried inside it); a successor refused for any other
    reason ends the heart with that refusal. The exclusions accumulate (each successor excludes
    every seed refused before it). Returns the document of the last folder, with ``lineage``: one
    row per folder."""
    document = run_heart(heart, source, to=to, overlap=overlap, say=say)
    lineage = [lineage_row(heart, document, "first")]
    excluded = list(heart.exclude_coronary)
    previous, count, stop = heart, 0, None
    while refused_by_lift_preflight(document) and count < successors:
        seed, why = refused_tree(previous)
        if seed is None:
            stop = why
            break
        count += 1
        receipt = previous.dir / "receipts" / "beat.json"
        excluded = [*excluded, f"{seed}={receipt}"]
        successor = make_successor(count, excluded)
        successor.lineage = {
            "predecessor": str(previous.dir),
            "predecessor_receipt": str(receipt),
            "predecessor_receipt_sha256": file_sha256(receipt),
            "excluded_seed": seed,
            "excluded_seeds": excluded,
            "successor": count,
        }
        say(
            f"{heart.case}: the beat of {previous.dir} was refused by {LIFT_PREFLIGHT}; "
            f"successor {count} in {successor.dir} excludes seed {seed}"
        )
        with case_lock(successor.dir):
            if not successor.build.exists():  # an earlier invocation made it: its receipts continue
                take_over_heart_stages(successor, previous.dir.parent, say=say)
            document = run_heart(successor, source, to=to, overlap=overlap, say=say)
        lineage.append(lineage_row(successor, document, f"successor-{count}"))
        previous = successor
    if stop:
        document["successor_not_possible"] = stop
        say(f"{heart.case}: no successor: {stop}")
    document["lineage"] = lineage
    if len(lineage) > 1 or stop:
        seeds = ", ".join(str(r["seed"]) for r in lineage)
        document["line"] += (
            f" [lineage of {len(lineage)} folder{'s' if len(lineage) > 1 else ''}, seeds {seeds}"
            f"{'; no successor: ' + stop if stop else ''}]"
        )
    return document


ADOPTED_DIRECTORIES = {
    "fit": ("fit-check", "fit-folder"),
    "build": ("build",),
    "beat": ("beat",),
    "replay": ("replay",),
    "replay_screen": ("replay_screen",),
    "screen": ("screen",),
    "imaging": ("imaging",),
}


def adopt_stages(heart, old_dir, through, *, say=print):
    """Adopt the finished stages of an earlier driver folder, up to ``through``, by reference.

    A refused or failed stage is never retried in its folder, and a changed default (the replay)
    needs the later stages again: a new folder takes the earlier ones instead of rebuilding them.
    For each stage with a ``complete`` receipt in ``OLD/<case>``: the stage's output folder is
    linked
    (``new/<case>/<dir>`` -> the old folder, nothing copied), the stage's inputs are recomputed
    from the linked files and must equal the receipt's inputs and settings (else
    :class:`ChainError` ``AdoptionRefused``), and the receipt is written here with ``adopted``:
    the old receipt's path and sha256 and the old folder. Later stages run as usual on the current
    source. The fit stage of a heart whose old folder has no fit receipt is not adopted: its
    buildability check is cheap and runs in this folder."""
    old = Path(old_dir) / heart.case
    receipts = heart.dir / "receipts"
    receipts.mkdir(parents=True, exist_ok=True)
    adopted = []
    for name in STAGES[: STAGES.index(through) + 1]:
        new_path = receipts / f"{name}.json"
        old_path = old / "receipts" / f"{name}.json"
        if new_path.is_file():
            continue  # adopted or run here before
        if not old_path.is_file():
            if name == "fit":
                continue
            raise ChainError(f"AdoptionRefused: {old_path} does not exist")
        receipt = json.loads(old_path.read_text())
        if receipt.get("verdict") != "complete":
            raise ChainError(f"AdoptionRefused: stage {name} of {old} is {receipt.get('verdict')}")
        for directory in ADOPTED_DIRECTORIES[name]:
            if (old / directory).exists() and not (heart.dir / directory).exists():
                (heart.dir / directory).symlink_to((old / directory).resolve())
        spec = SPECS[name](heart)
        refuse_changed_config_source(receipt, spec.get("config_source"), name)
        recorded = {k: v["sha256"] for k, v in (receipt.get("inputs") or {}).items()}
        current = {k: v["sha256"] for k, v in spec["inputs"].items()}
        accepted = [spec["settings"]]
        if heart.variant is not None and name not in ("fit", "build"):
            # a stage that the chain of this variant ran recorded its settings with the overlay
            accepted.append(
                {
                    **spec["settings"],
                    "variant": {"name": heart.variant.name, "sha256": heart.variant.sha256},
                }
            )
        if recorded != current or json.loads(json.dumps(receipt.get("settings"))) not in [
            json.loads(json.dumps(settings)) for settings in accepted
        ]:
            differing = sorted(
                k for k in set(recorded) | set(current) if recorded.get(k) != current.get(k)
            )
            raise ChainError(
                f"AdoptionRefused: the inputs or settings of stage {name} differ from the old "
                "receipt "
                f"({differing or 'settings'})"
            )
        if heart.variant is not None:  # the adopted stages belong to the heart the variant varies
            receipt["variant"] = heart.variant.record(heart.variant_file)
        receipt["adopted"] = {
            "old_folder": str(Path(old_dir).resolve()),
            "old_receipt": str(old_path),
            "old_receipt_sha256": file_sha256(old_path),
            "new_receipt": str(new_path),
            "adopted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "adopted_through": through,
        }
        write_json(new_path, receipt)
        adopted.append(name)
        digest = receipt["adopted"]["old_receipt_sha256"][:12]
        say(f"{heart.case} {name}: adopted from {old_path} (sha256 {digest})")
    return adopted


BUILD_STAGES_INDEPENDENT_OF_THE_TREE = ("unpack", "heart")


def take_over_heart_stages(heart, old_dir, *, say=print):
    """Seed this heart's build folder with the stages of an earlier build that do not depend on the
    coronary tree (``unpack`` and ``heart``): its packs and data folders, the ``heart`` output, the
    derived ``config`` and the two stage records are copied under ``build/`` (symbolic links
    kept), so that the build of a new folder, which excludes a refused tree, runs the coronary,
    fat, assembly and pad stages only. ``rebuild`` decides by its own stage keys whether each
    stage is reused; a stage whose key differs runs again, so a wrong take-over cannot pass
    silently. The record ``build/taken-over-stages.json`` names the old folder and the sha256 of
    each taken stage record. Nothing is taken when the build folder exists."""
    old = Path(old_dir) / heart.case / "build"
    source = old / heart.case / "rebuild"
    if heart.build.exists():
        raise ChainError(f"TakeOverRefused: {heart.build} exists")
    for needed in (
        source / "heart",
        source / "stages" / "heart.json",
        source / "stages" / "unpack.json",
    ):
        if not needed.exists():
            raise ChainError(f"TakeOverRefused: {needed} does not exist")
    record = {"old_folder": str(Path(old_dir).resolve()), "stages": {}}
    for name in ("packs", "data"):
        if (old / name).exists():
            shutil.copytree(old / name, heart.build / name, symlinks=True)
    target = heart.rebuild
    (target / "stages").mkdir(parents=True)
    for name in ("heart", "config"):
        if (source / name).exists():
            shutil.copytree(source / name, target / name, symlinks=True)
    for name in BUILD_STAGES_INDEPENDENT_OF_THE_TREE:
        shutil.copy2(source / "stages" / f"{name}.json", target / "stages" / f"{name}.json")
        record["stages"][name] = file_sha256(source / "stages" / f"{name}.json")
    (heart.build / "taken-over-stages.json").write_text(json.dumps(record, indent=1) + "\n")
    say(f"{heart.case} build: taken over {list(record['stages'])} from {old}")
    return list(record["stages"])


HAND_PROVENANCE = "adopted, hand run"
"""The provenance a receipt carries for a stage that no driver ran (``adopted.provenance``): a later
reader of ``chain.json`` or of a receipt cannot take such a stage for a driver run."""


def adopt_hand_build(heart, build_dir, *, say=print, explicit=False):
    """Adopt a build that ``cohort_batch`` made by hand (no driver receipt) for this fit folder.

    The receipt is made here from the build's own records: its ``batch.json`` row must name this
    heart's fit folder and end without a refusal, and the verdict and key numbers are those the
    driver reads from the records of any build (``build_verdict``, ``build_numbers``, including the
    candidate contract). The receipt carries ``adopted`` with ``hand_run`` true, the sha256 of
    ``batch.json`` and ``rebuild.json`` and the source commit the build recorded; its source-tree
    hash is unknown, so the heart's line says the source differs.

    ``explicit`` adopts a build made by a hand driver that left no ``batch.json`` (case 823's
    ``build_driver.py``): the caller names the build folder and, with ``--case``, the fit folder;
    the verdict is read from ``rebuild.json`` (no error, the pad stage reached, no failed candidate
    check) and the receipt says so."""
    build_dir = Path(build_dir).resolve()
    new_path = heart.dir / "receipts" / "build.json"
    if new_path.is_file():
        return []
    rebuild = build_dir / heart.case / "rebuild" / "rebuild.json"
    if explicit:
        if not rebuild.is_file():
            raise ChainError(f"AdoptionRefused: {rebuild} does not exist")
        row = {}
        verdict, problem = report.rebuild_record_verdict(heart.case, build_dir)
    else:
        if not (build_dir / "batch.json").is_file():
            raise ChainError(
                f"AdoptionRefused: {build_dir} has no batch.json (it was not made by cohort_batch)"
            )
        batch = json.loads((build_dir / "batch.json").read_text())
        row = next((c for c in batch["cases"] if str(c["case"]) == heart.case), None)
        if row is None or Path(row["fit"]["folder"]).resolve() != Path(heart.fit_folder).resolve():
            raise ChainError(f"AdoptionRefused: {build_dir} was not made from {heart.fit_folder}")
        verdict, problem = report.build_verdict(heart.case, build_dir)
    if verdict != "complete":
        raise ChainError(f"AdoptionRefused: the build in {build_dir} is {verdict}")
    (heart.dir / "receipts").mkdir(parents=True, exist_ok=True)
    if not (heart.dir / "build").exists():
        (heart.dir / "build").symlink_to(build_dir)
    spec = build_spec(heart)
    record = json.loads(rebuild.read_text())
    ran = build_config_source(rebuild)
    wanted = spec["config_source"]
    if ran["source"] != wanted["source"] or (
        wanted["source"] == "listed pin" and ran.get("sha256") != wanted["sha256"]
    ):
        raise ChainError(
            f"AdoptionRefused: the build in {build_dir} ran the rebuild configuration from "
            f"{ran['source']}, the chain's source for case {heart.case} is {wanted['source']}"
        )
    numbers = report.build_numbers(heart.case, build_dir)
    numbers["fit"] = report.fit_numbers(heart.fit_folder)
    numbers["config_source"] = {**wanted, **rebuild_config_record(rebuild)}
    stage_peaks = [
        s.get("peak_rss_mb") or 0
        for s in ((row.get("stages") if row else record.get("stages")) or {}).values()
        if isinstance(s, dict)
    ]
    receipt = {
        "schema": SCHEMA,
        "case": heart.case,
        "stage": "build",
        "inputs": spec["inputs"],
        "settings": spec["settings"],
        "config_source": wanted,
        "source": {
            "commit": (record.get("source") or {}).get("head"),
            "dirty": (record.get("source") or {}).get("dirty"),
            "tree_sha256": None,
            "import_path": (record.get("source") or {}).get("root"),
        },
        "command": [
            "cohort_batch (run by hand)"
            if row
            else "rebuild (run by a hand driver, no batch.json)",
            "--case",
            f"{heart.case}={heart.fit_folder}",
        ],
        "output_dir": str(build_dir),
        "exit_code": row.get("exit_code") if row else None,
        "exit": report.exit_name(row.get("exit_code")) if row else None,
        "wall_s": round((row.get("wall_s_total") if row else record.get("wall_s_total")) or 0, 1),
        "peak_rss_mb": max(stage_peaks, default=None),
        "peak_gpu_mb": None,
        "verdict": verdict,
        "problem": problem,
        "numbers": numbers,
        "adopted": {
            "hand_run": True,
            "provenance": HAND_PROVENANCE,
            "old_folder": str(build_dir),
            "old_receipt": None,
            "batch_json_sha256": file_sha256(build_dir / "batch.json") if row else None,
            "rebuild_json_sha256": file_sha256(rebuild),
            "explicit_without_batch_json": not row,
            "new_receipt": str(new_path),
            "adopted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "note": "no driver receipt: verdict and numbers read by the driver from the "
            "build's own records"
            + (
                "; the build folder and the fit folder were named by the caller (no batch.json)"
                if not row
                else ""
            ),
        },
    }
    write_json(new_path, receipt)
    say(f"{heart.case} build: adopted ({HAND_PROVENANCE}) from {build_dir}")
    return ["build"]


def _shadow_directory(source, target, *, copy=()):
    """A real directory ``target`` whose entries are symbolic links to those of ``source``, except
    the files named in ``copy``, which are copied: a later stage that writes into the folder (the
    replay screen rewrites ``beat-realism.json`` of the beat it reads) never writes into the
    recorded run."""
    target.mkdir(parents=True, exist_ok=True)
    for entry in sorted(Path(source).iterdir()):
        link = target / entry.name
        if link.exists() or link.is_symlink():
            continue
        if entry.name in copy and entry.is_file():
            shutil.copy2(entry, link)
        else:
            link.symlink_to(entry.resolve())


def _hand_receipt(heart, stage, spec, folder, verdict, numbers, problem, adopted):
    new_path = heart.dir / "receipts" / f"{stage}.json"
    return new_path, {
        "schema": SCHEMA,
        "case": heart.case,
        "stage": stage,
        "inputs": spec["inputs"],
        "settings": spec["settings"],
        "source": {"commit": None, "dirty": None, "tree_sha256": None, "import_path": None},
        "command": [f"{stage} (run by hand, not by the driver)"],
        "output_dir": str(folder),
        "exit_code": None,
        "exit": None,
        "wall_s": None,
        "peak_rss_mb": None,
        "peak_gpu_mb": None,
        "verdict": verdict,
        "problem": problem,
        "numbers": numbers,
        "adopted": {
            "hand_run": True,
            "provenance": HAND_PROVENANCE,
            "old_folder": str(folder),
            "old_receipt": None,
            "new_receipt": str(new_path),
            "adopted_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            **adopted,
        },
    }


def adopt_hand_beat(heart, beat_dir, *, say=print):
    """Adopt a one-beat run that was made by hand (``whole_model run``, no driver receipt).

    ``beat_dir`` holds ``run/full-beat`` (``metrics.json``, ``beat-manifest.json``, ``record.zarr``)
    and ``run/full-beat.main-run.json``; the heart's build must be adopted or run first. Refused
    (:class:`ChainError` ``AdoptionRefused``) unless every stage record of the run ended with exit
    code 0 and the heart and fat meshes the beat ran with are the build's: the sha256 of the
    build's ``heart.npz`` and ``fat-best.npz`` must equal those named in the beat's
    ``whole-model-config*.json`` and in the copies under ``inputs/``, and each of them must be
    named at least once. The recorded run is never written: ``<case>/beat`` is a directory of
    symbolic links to it, ``full-beat/beat-realism.json`` being a copy. The receipt names the
    folder and the sha256 of the files the later stages read, and its provenance is
    ``adopted, hand run``."""
    beat_dir = Path(beat_dir).resolve()
    new_path = heart.dir / "receipts" / "beat.json"
    if new_path.is_file():
        return []
    run, full = beat_dir / "run", beat_dir / "run" / "full-beat"
    for needed in (
        full / "metrics.json",
        full / "beat-manifest.json",
        full / "record.zarr",
        run / "full-beat.main-run.json",
    ):
        if not needed.exists():
            raise ChainError(f"AdoptionRefused: {needed} does not exist")
    if not (heart.dir / "receipts" / "build.json").is_file():
        raise ChainError("AdoptionRefused: the build of this heart is not adopted or run yet")
    records = report.stage_records(run)
    if not records or any(r.get("exit_code") for r in records.values()):
        raise ChainError(f"AdoptionRefused: the beat run in {beat_dir} did not end cleanly")
    mesh = {"heart": file_sha256(heart.heart), "fat": file_sha256(heart.fat)}
    seen = {"heart": [], "fat": []}
    for config in sorted(beat_dir.glob("whole-model-config*.json")):
        document = json.loads(config.read_text())
        for key in seen:
            named = (document.get(key) or {}).get("sha256")
            if named:
                seen[key].append((config.name, named))
    for key, name in (("heart", heart.heart.name), ("fat", heart.fat.name)):
        copy = beat_dir / "inputs" / name
        if copy.is_file():
            seen[key].append((f"inputs/{name}", file_sha256(copy)))
    for key, found in seen.items():
        if not found:
            raise ChainError(
                f"AdoptionRefused: nothing in {beat_dir} names the {key} mesh the beat ran with"
            )
        differing = [name for name, named in found if named != mesh[key]]
        if differing:
            raise ChainError(
                f"AdoptionRefused: the {key} mesh hashes differ from the build's "
                f"({differing}: not {mesh[key][:12]})"
            )
    heart.beat.mkdir(parents=True, exist_ok=True)
    for entry in sorted(beat_dir.iterdir()):
        if entry.name not in ("run", "inputs") and not (heart.beat / entry.name).exists():
            (heart.beat / entry.name).symlink_to(entry.resolve())
    heart.beat_inputs.mkdir(parents=True, exist_ok=True)
    for source in (heart.heart, heart.fat):
        if not (heart.beat_inputs / source.name).exists():
            (heart.beat_inputs / source.name).symlink_to(source.resolve())
    _shadow_directory(run, heart.run)
    if heart.full_beat.is_symlink():
        heart.full_beat.unlink()
    _shadow_directory(full, heart.full_beat, copy=("beat-realism.json",))
    spec = beat_spec(heart)
    numbers = report.beat_numbers(heart.run)
    if (heart.full_beat / "beat-realism.json").is_file():
        shutil.copy2(
            heart.full_beat / "beat-realism.json", heart.beat / "beat-realism-before-replay.json"
        )
    try:
        numbers["min_det_f_cell"] = report.min_det_f_label(
            heart.full_beat, heart.beat / "min-det-f.json"
        )
    except Exception as error:  # unknown, never a pass
        numbers["min_det_f_cell"] = {"unknown": f"{type(error).__name__}: {error}"}
    read_later = {
        "metrics.json": full / "metrics.json",
        "beat-manifest.json": full / "beat-manifest.json",
        "full-beat.main-run.json": run / "full-beat.main-run.json",
    }
    new_path, receipt = _hand_receipt(
        heart,
        "beat",
        spec,
        beat_dir,
        "complete",
        numbers,
        None,
        {
            "sha256_of_files_read_later": {k: file_sha256(v) for k, v in read_later.items()},
            "mesh_sha256": mesh,
            "mesh_named_by": {k: [n for n, _ in v] for k, v in seen.items()},
            "note": "the receipt's settings are the driver's current ones; the hand run's own "
            "configuration files are named above and were not compared with them",
        },
    )
    write_json(new_path, receipt)
    say(f"{heart.case} beat: adopted ({HAND_PROVENANCE}) from {beat_dir}")
    return ["beat"]


def adopt_hand_replay(heart, replay_dir, *, say=print):
    """Adopt a flow replay that was made by hand (``whole_model_replay``, no driver receipt).

    ``replay_dir`` holds ``replay/metrics.json``; the heart's beat must be adopted or run first.
    Refused unless the replay is complete and its recorded ``source`` is the full-beat folder of
    the beat adopted for this heart (so a replay of another beat cannot be adopted). The
    receipt names the folder and the sha256 of ``metrics.json`` and of the files the replay was made
    from, with the provenance ``adopted, hand run``; ``<case>/replay/replay`` links to the
    recorded folder."""
    replay_dir = Path(replay_dir).resolve()
    new_path = heart.dir / "receipts" / "replay.json"
    if new_path.is_file():
        return []
    metrics = replay_dir / "replay" / "metrics.json"
    if not metrics.is_file():
        raise ChainError(f"AdoptionRefused: {metrics} does not exist")
    beat_receipt = heart.dir / "receipts" / "beat.json"
    if not beat_receipt.is_file():
        raise ChainError("AdoptionRefused: the beat of this heart is not adopted or run yet")
    beat = json.loads(beat_receipt.read_text())
    recorded_beat = Path((beat.get("adopted") or {}).get("old_folder") or heart.beat) / "run"
    document = json.loads(metrics.read_text())
    if document.get("complete") is not True:
        raise ChainError(f"AdoptionRefused: the replay in {replay_dir} is not complete")
    source = Path(str(document.get("source"))).resolve()
    if source != (recorded_beat / "full-beat").resolve():
        raise ChainError(
            f"AdoptionRefused: the replay in {replay_dir} was made from {source}, not from the "
            f"adopted beat {recorded_beat / 'full-beat'}"
        )
    heart.replay_dir.mkdir(parents=True, exist_ok=True)
    if not heart.replay.exists() and not heart.replay.is_symlink():
        heart.replay.symlink_to(replay_dir / "replay")
    spec = replay_spec(heart)
    new_path, receipt = _hand_receipt(
        heart,
        "replay",
        spec,
        replay_dir,
        "complete",
        {"replay_metrics_sha256": file_sha256(metrics)},
        None,
        {
            "sha256_of_files_read_later": {"replay/metrics.json": file_sha256(metrics)},
            "replay_source": str(source),
            "note": "the receipt's settings are the driver's current ones; the hand replay's own "
            "arguments are in its metrics.json and were not compared with them",
        },
    )
    write_json(new_path, receipt)
    say(f"{heart.case} replay: adopted ({HAND_PROVENANCE}) from {replay_dir}")
    return ["replay"]


class HeartRequest(argparse.Action):
    """``--case N=FIT_FOLDER`` and ``--frontend N=FRONTEND_RUN``, kept in the order given."""

    def __call__(self, parser, namespace, values, option_string=None):
        case, _, path = values.partition("=")
        if not case.isdigit() or not path:
            parser.error(f"{option_string} wants N=PATH, not {values!r}")
        hearts = getattr(namespace, "hearts", None) or []
        if any(h[1] == case for h in hearts):
            parser.error(f"case {case} given twice")
        hearts.append((option_string, case, Path(path)))
        namespace.hearts = hearts


class PackRequest(argparse.Action):
    """``--pack N``: the heart of case N from its unpacked mesh pack ``data/ct<N>-mesh``;
    ``--pack karlsruhe`` is the Karlsruhe reference heart, taken from ``data/main-root12``
    (``cohort_registry``). The CT case 250 mesh has no pack of the chain (``reg.NO_PACK``)."""

    def __call__(self, parser, namespace, values, option_string=None):
        from cardioforger.core.artifacts import data_root

        from .ct_inputs import data_name

        if values in reg.NO_PACK:
            parser.error(f"{option_string} {values}: {reg.NO_PACK[values]}")
        if not values.isdigit() and not reg.is_registry(values):
            parser.error(
                f"{option_string} wants a case number or {reg.KARLSRUHE} (the Karlsruhe reference "
                f"heart), not {values!r}"
            )
        hearts = getattr(namespace, "hearts", None) or []
        if any(h[1] == values for h in hearts):
            parser.error(f"case {values} given twice")
        path = (
            reg.dataset(values)
            if reg.is_registry(values)
            else data_root() / data_name(values, "mesh")
        )
        hearts.append((option_string, values, path))
        namespace.hearts = hearts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", action=HeartRequest, metavar="N=FIT_FOLDER", help="a fitted heart (fit folder)"
    )
    parser.add_argument(
        "--frontend",
        action=HeartRequest,
        metavar="N=FRONTEND_RUN",
        help="a heart from its front end: the fit stage runs first",
    )
    parser.add_argument(
        "--pack",
        action=PackRequest,
        metavar="N|karlsruhe",
        help="a heart from its unpacked mesh pack data/ct<N>-mesh (scripts/ct_inputs.py unpack "
        "--case N --pack mesh): no fit and no build stage, the pack is the finished mesh with the "
        "records of its build; 'karlsruhe' is the Karlsruhe reference heart (data/main-root12, "
        "the launcher's beat, no build)",
    )
    parser.add_argument(
        "--adopt",
        action="append",
        default=[],
        metavar="N=OLD_OUT",
        help="adopt the finished stages of case N from an earlier driver folder (needs --through)",
    )
    parser.add_argument(
        "--adopt-build",
        action="append",
        default=[],
        metavar="N=BUILD_DIR",
        help="adopt a build that cohort_batch made by hand for case N (its batch.json folder)",
    )
    parser.add_argument(
        "--adopt-rebuild",
        action="append",
        default=[],
        metavar="N=BUILD_DIR",
        help="adopt a hand build that left no batch.json (the build folder holds N/rebuild/"
        "rebuild.json; the fit folder is the one of --case N=FIT_FOLDER)",
    )
    parser.add_argument(
        "--adopt-hand-beat",
        action="append",
        default=[],
        metavar="N=BEAT_DIR",
        help="adopt a one-beat run made by hand for case N (BEAT_DIR holds run/full-beat); its "
        "build must be adopted too",
    )
    parser.add_argument(
        "--adopt-hand-replay",
        action="append",
        default=[],
        metavar="N=REPLAY_DIR",
        help="adopt a flow replay made by hand for case N (REPLAY_DIR holds replay/metrics.json); "
        "its beat must be adopted too",
    )
    parser.add_argument(
        "--through", choices=STAGES, help="the last stage adopted from the folders of --adopt"
    )
    parser.add_argument(
        "--variant",
        action="append",
        default=[],
        metavar="[N=]OVERLAY.json",
        help="run the heart with the solver settings of a variant overlay (ct-variant-v1: "
        "circulation and chamber material leaves, pericardial fluid, aortic wall share). The "
        "overlay and its sha256 are in every receipt; N may be left out with one heart",
    )
    parser.add_argument(
        "--baseline",
        action="append",
        default=[],
        metavar="N=OLD_OUT",
        help="the earlier chain folder (OUT of its run) of the heart a variant varies: its fit "
        "check and build are adopted (as --adopt --through build) and its beat is where the "
        "variant takes the pieces its settings do not change from; a beat of that folder that "
        "completed also lets the variant skip the preflight beat of the preparation",
    )
    parser.add_argument(
        "--take-over-heart",
        action="append",
        default=[],
        metavar="N=OLD_OUT",
        help="start the build of case N from the unpack and heart stages of an earlier driver "
        "folder (they do not depend on the coronary tree; rebuild checks their stage keys)",
    )
    parser.add_argument(
        "--exclude-coronary-seed",
        action="append",
        default=[],
        metavar="[N:]SEED=RECEIPT",
        help="do not try this seed of the coronary ladder of heart N again: the receipt of the "
        "stage that refused its tree (record, build input and reason are kept); N may be left "
        "out with one heart",
    )
    parser.add_argument(
        "--lift-successors",
        type=int,
        default=LIFT_SUCCESSORS,
        metavar="N",
        help="when the beat of a heart is refused by coronary_lift_preflight (and only by it), "
        "start up to N successors of the heart in new folders OUT/successor-K, each with the "
        "refused seeds excluded and the heart stages taken over (default "
        f"{LIFT_SUCCESSORS}; 0 switches it off)",
    )
    parser.add_argument(
        "--screen-beside-replay",
        action="store_true",
        help="run the coronary screen beside the replay (and its screen) when the heart scale is "
        "1.0, where the screen does not read the replay; the card slot needs room for both "
        "(about 15 GB instead of 13)",
    )
    parser.add_argument(
        "--beats",
        type=int,
        default=BEATS,
        metavar="N",
        help="beats the run makes (default one: the one-beat test); the run is N beats of the "
        "cycle length (0.8 s, or the variant's cycle_length_s) and the trailing window of the "
        "realism report",
    )
    parser.add_argument(
        "--declared-beat",
        type=int,
        default=None,
        metavar="K",
        help="the beat the replay, the replay screen, the coronary screen and the imaging read, "
        "1 to N (default the last beat run); recorded in the receipts of a run that is not one "
        "beat of 0.8 s",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--chest",
        required=True,
        help="the registered chest (chest_assets.json) the hearts are screened and imaged in",
    )
    parser.add_argument(
        "--scan-workers",
        type=int,
        default=None,
        metavar="N",
        help="the imaging stage: processes that measure the scene checks of one cine in the "
        "scanner step, each with its own scene on the card (default: the stage's, "
        "cohort_imaging.SCAN_WORKERS; 1 = serial, less card memory); recorded in the stage's "
        "imaging.json and receipt numbers, not part of the receipt match (same records)",
    )
    parser.add_argument(
        "--build-device",
        default=None,
        help="the build stage's card, the caller's (the coronary QA audit runs on it; default "
        "--device; the audit's device is recorded in the build receipt as audit_device); "
        "'none' (or --device cpu) blanks CUDA_VISIBLE_DEVICES and the audit runs on the cpu",
    )
    parser.add_argument("--to", choices=STAGES, default="screen", help="last stage to run")
    args = parser.parse_args(argv)
    if args.build_device is None:
        args.build_device = args.device
    if str(args.build_device).lower() in ("none", "cpu"):
        args.build_device = None  # a host without a card: the audit runs on the cpu
    if not getattr(args, "hearts", None):
        parser.error("give at least one --case, --frontend or --pack")
    if args.lift_successors < 0:
        parser.error("--lift-successors wants 0 or more")
    if args.scan_workers is not None and args.scan_workers < 1:
        parser.error("--scan-workers wants 1 or more")
    try:
        cycle.declared_beat(args.declared_beat, args.beats)
    except cycle.CycleError as error:
        parser.error(str(error))
    started = time.time()
    source = source_identity()
    args.output = args.output.resolve()  # the stages run in other working directories
    args.hearts = [(o, c, p.resolve()) for o, c, p in args.hearts]
    exclusions = {}
    for item in args.exclude_coronary_seed:
        head, _, tail = item.partition(":")
        case, rest = (head, tail) if tail and head.isdigit() and "=" in tail else (None, item)
        if case is None:
            if len(args.hearts) != 1:
                parser.error("--exclude-coronary-seed needs N:SEED=RECEIPT with several hearts")
            case = args.hearts[0][1]
        exclusions.setdefault(case, []).append(rest)
    unknown = set(exclusions) - {c for _, c, _ in args.hearts}
    if unknown:
        parser.error(
            f"--exclude-coronary-seed names hearts that are not requested: {sorted(unknown)}"
        )
    hand_builds = {}
    for item in args.adopt_build:
        case, _, folder = item.partition("=")
        if not case.isdigit() or not folder:
            parser.error("--adopt-build wants N=BUILD_DIR")
        hand_builds[case] = Path(folder)
    hand = {"rebuild": {}, "beat": {}, "replay": {}}
    for option, key in (
        (args.adopt_rebuild, "rebuild"),
        (args.adopt_hand_beat, "beat"),
        (args.adopt_hand_replay, "replay"),
    ):
        for item in option:
            case, _, folder = item.partition("=")
            if not case.isdigit() or not folder:
                parser.error(f"--adopt-{'hand-' if key != 'rebuild' else ''}{key} wants N=DIR")
            hand[key][case] = Path(folder)
    adopt = {}
    for item in args.adopt:
        case, _, folder = item.partition("=")
        if not case.isdigit() or not folder or not args.through:
            parser.error("--adopt wants N=OLD_OUT and --through STAGE")
        adopt[case] = Path(folder)
    variants, baselines = {}, {}
    for item in args.variant:
        head, _, tail = item.partition("=")
        case, path = (head, tail) if tail and head.isdigit() else (None, item)
        if case is None:
            if len(args.hearts) != 1:
                parser.error("--variant needs N=OVERLAY.json with several hearts")
            case = args.hearts[0][1]
        try:
            variants[case] = (variant.load(path), Path(path).resolve())
        except (OSError, ValueError) as error:
            parser.error(f"--variant {item}: {error}")
    if args.declared_beat not in (None, args.beats) and any(
        "sinus_intervals_ms" in v.electrical for v, _ in variants.values()
    ):
        parser.error("Variable sinus timing supports the last screening beat only")
    for item in args.baseline:
        case, _, folder = item.partition("=")
        if not case.isdigit() or not folder:
            parser.error("--baseline wants N=OLD_OUT")
        baselines[case] = Path(folder).resolve()
    if set(baselines) - set(variants):
        parser.error("--baseline belongs to a --variant")
    for _, case, _ in args.hearts:
        if not reg.is_registry(case) and reg.read_marker(args.output / case):
            parser.error(
                f"{args.output / case} is the chain folder of the Karlsruhe reference heart "
                f"(marker {reg.MARKER}, recorded as case "
                f"{reg.read_marker(args.output / case)['case']}), "
                f"not of the CT case {case}: give another --output"
            )
        if reg.is_registry(case) and (
            case in variants
            or case in baselines
            or case in adopt
            or case in hand_builds
            or case in exclusions
            or any(case in hand[key] for key in hand)
            or args.beats != BEATS
            or args.declared_beat is not None
        ):
            parser.error(
                f"{case} is the Karlsruhe reference heart: one beat from the launcher, no "
                "variant, adoption, exclusion, extra beat or declared beat"
            )
    unknown = (set(variants) | set(baselines)) - {c for _, c, _ in args.hearts}
    if unknown:
        parser.error(
            f"--variant or --baseline names hearts that are not requested: {sorted(unknown)}"
        )
    take_over = {}
    for item in args.take_over_heart:
        case, _, folder = item.partition("=")
        if not case.isdigit() or not folder:
            parser.error("--take-over-heart wants N=OLD_OUT")
        take_over[case] = Path(folder)
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"source {source['commit']} dirty={source['dirty']} import {source['import_path']}")
    documents, locked = [], []
    for option, case, path in args.hearts:
        fitting = option == "--frontend"
        heart = Heart(
            args.output,
            case,
            None if fitting else path,
            path if fitting else None,
            args.device,
            args.build_device,
            chest=args.chest,
        )
        heart.exclude_coronary = exclusions.get(case, [])
        heart.beats, heart.declared = args.beats, args.declared_beat
        heart.scan_workers = args.scan_workers
        if case in variants:
            heart.variant, heart.variant_file = variants[case]
            heart.baseline = baselines[case] / case if case in baselines else None
        try:
            with case_lock(heart.dir):  # the stages adopted or taken over write into the folder too
                if case in take_over and not heart.build.exists():
                    try:
                        take_over_heart_stages(heart, take_over[case], say=_say)
                    except ChainError as error:
                        print(f"{case}: {error}", flush=True)
                        return 2
                if case in hand_builds:
                    try:
                        adopt_hand_build(heart, hand_builds[case], say=_say)
                    except ChainError as error:
                        print(f"{case}: {error}", flush=True)
                        return 2
                try:
                    if case in hand["rebuild"]:
                        adopt_hand_build(heart, hand["rebuild"][case], say=_say, explicit=True)
                    if case in hand["beat"]:
                        adopt_hand_beat(heart, hand["beat"][case], say=_say)
                    if case in hand["replay"]:
                        adopt_hand_replay(heart, hand["replay"][case], say=_say)
                except ChainError as error:
                    print(f"{case}: {error}", flush=True)
                    return 2
                if option == "--pack":
                    try:
                        if reg.is_registry(case):
                            registry_folder(heart, path, source, say=_say)
                        else:
                            pack_build_folder(heart, path, say=_say)
                    except ChainError as error:
                        print(f"{case}: {error}", flush=True)
                        return 2
                elif case in baselines:
                    try:
                        adopt_stages(heart, baselines[case], "build", say=_say)
                    except ChainError as error:
                        print(f"{case}: {error}", flush=True)
                        return 2
                if case in adopt:
                    try:
                        adopt_stages(heart, adopt[case], args.through, say=_say)
                    except ChainError as error:
                        print(f"{case}: {error}", flush=True)
                        return 2

                def make_successor(count, excluded, heart=heart):
                    successor = Heart(
                        args.output / f"successor-{count}",
                        heart.case,
                        heart.fit_folder,
                        None,
                        args.device,
                        args.build_device,
                        chest=args.chest,
                    )
                    successor.exclude_coronary = excluded
                    successor.variant, successor.variant_file = heart.variant, heart.variant_file
                    successor.beats, successor.declared = heart.beats, heart.declared
                    successor.scan_workers = heart.scan_workers
                    return successor

                document = run_with_successors(
                    heart,
                    make_successor,
                    source,
                    to=args.to,
                    successors=0 if option == "--pack" else args.lift_successors,
                    overlap=args.screen_beside_replay,
                    say=_say,
                )
        except CaseLocked as error:
            locked.append(case)
            print(f"{case}: refused to start: {error}", flush=True)
            continue
        documents.append(document)
        print(documents[-1]["line"], flush=True)
    if documents:  # an invocation that found every case folder held has no table of its own
        with (args.output / ".cohort.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            write_cohort(args.output, documents, time.time() - started)
            print((args.output / "cohort.md").read_text())
    if locked:
        return 3  # a case folder was held by another driver
    return (
        0
        if all(d["outcome"] in ("complete", "complete_with_flags", "partial") for d in documents)
        else 1
    )


def _say(*message):
    print(time.strftime("%H:%M:%S"), *message, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
