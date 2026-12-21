"""Fidelity presets (``--fidelity full|fast|heart``), spin-up and the imaged beat.

``full`` (the launcher default) is the heart stage followed by the detailed resolved-flow
replay; ``heart`` is the same heart stage without the replay; ``fast`` is the coarse-EP heart.
Configuration and orchestration only: every heart stage is an ordinary
``plan_main_simulation`` launch of a versioned profile, and the detailed flow is
the existing ``connected-flow-replay`` command with the profile's flags.

``--spin-up-beats N --image-beat`` runs N fast beats from rest (coarse EP
companion), then one full beat resumed from the fast run's final checkpoint.
The switch is at the beat boundary t = N * beat, the end of diastole before the
next sinus stimulus (stimulus offset 0, period = beat). EP state cannot be
transferred between the coarse and the fine EP mesh, so the full beat restarts
its EP (tissue, His-Purkinje cables, AV node) from rest at that clock
(``simulate --electrical-rest-fork``, which refuses a source that is not at
rest). Mechanics, Land17 activation, circulation, shell valves and coarse flow
carry over through the checkpoint and its shell sidecar.
"""

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

from cardioforger.core.main_simulation import (
    FIDELITY_PROFILES,
    _profile,
    _write_record,
    apply_numerics_config,
    plan_main_simulation,
    run_main_simulation,
)
from cardioforger.core.stage_process import REPLAY_MODULES, run_stage, stage_failure

SEED_STEPS = 2  # plan_main_simulation's valve seed (two 1 ms steps)
CAVITIES = ("LV", "RA", "RV", "LA")  # circulation volume order (0, 3, 4, 7) and pressures
VOLUME_INDICES = (0, 3, 4, 7)
DRIFT_LIMIT_ML = 1.0
DRIFT_LIMIT_MMHG = 1.0


def replay_command(
    data,
    source,
    output,
    spec,
    *,
    device="cuda:0",
    start_ms=0.0,
    duration_ms,
    numerics_config=None,
    field_format=None,
    field_interval_ms=None,
):
    """The existing detailed-flow replay of a saved heart run with the profile's flags."""
    replay = spec.get("replay")
    if replay is None:
        raise ValueError(f"Profile {spec['name']} has no detailed-flow replay")
    data = Path(data).resolve()
    command = [
        sys.executable,
        "-m",
        "cardioforger.cli",
        "connected-flow-replay",
        "--source",
        str(Path(source).resolve()),
        "--case",
        str(data / "prepared/mechanics/case.npz"),
        "--boundary-geometry",
        str(data / "prepared/coarse-flow.npz"),
        "--leaflet-directory",
        str(data / "prepared/valves"),
        "--output",
        str(Path(output).resolve()),
        "--device",
        device,
        "--start-offset-ms",
        f"{start_ms:g}",
        "--duration-ms",
        f"{duration_ms:g}",
    ]
    options = dict(replay["options"])
    if field_format is not None:
        options["field-format"] = field_format
    if field_interval_ms is not None:
        options["field-interval-ms"] = field_interval_ms
    for key, value in options.items():
        command.extend(("--" + key, str(value)))
    command.extend("--" + key for key in replay["flags"])
    apply_numerics_config(command, numerics_config, command_name="connected-flow-replay")
    return command


def _replay_start_ms(heart_plan, requested):
    """First replayed instant after the record's first frame: the export interval (ms).

    A profile that declares ``--record-detail`` exports every ``--export-every`` mechanical
    steps (1 ms each), so the first accepted step of the record is that many ms after its
    resumed first frame; other profiles keep 1 ms.
    """
    if requested is not None:
        return requested
    argv = heart_plan["commands"][-1]["argv"]
    if "--record-detail" not in argv or "--export-every" not in argv:
        return 1.0
    return float(argv[argv.index("--export-every") + 1])


def _replay_field_format(heart_plan):
    """``zarr`` when the heart stage writes the economic (layout 3) record, else the npz files."""
    argv = heart_plan["commands"][-1]["argv"]
    if "--record-detail" in argv and argv[argv.index("--record-detail") + 1] == "economic":
        return "zarr"
    return None


def plan_fidelity(
    data,
    output,
    *,
    fidelity="full",
    steps=None,
    spin_up_beats=0,
    image_beat=False,
    beat_ms=800,
    coarse_ep=None,
    device="cuda:0",
    replay=True,
    replay_start_ms=None,
    record_detail=None,
    record_interval_ms=None,
    profiles=None,
    spin_up_state=None,
    resume=None,
    electrical_rest_fork=False,
    numerics_config=None,
    scenario=None,
    invalid_deformation="log",
    invalid_deformation_limit=None,
):
    """Expand a fidelity run into heart stages and an optional replay stage.

    ``scenario`` (``core.scenarios``) is passed to every heart stage and recorded.

    ``record_detail`` (``economic`` or ``detailed``) selects the export profile of the full
    heart stage (``main_simulation.RECORD_DETAIL_OPTIONS``); ``None`` keeps the profile's own.
    ``replay_start_ms`` defaults to the export interval of a record-detail profile (the first
    accepted step: 2 ms economic, 1 ms detailed) and to 1 ms for the others.

    ``fidelity="heart"`` is the full-fidelity heart stage with no replay stage.
    ``resume`` (with ``electrical_rest_fork`` for a checkpoint of another EP mesh)
    continues a saved checkpoint instead of seeding from rest; not with ``image_beat``.

    ``profiles`` optionally replaces the versioned ``{"full": path, "fast": path}`` JSONs (e.g.
    another shell-valve preset or replay fluid domain) without code changes; each replacement must
    declare the same fidelity and EP kind.
    """
    if fidelity not in (*FIDELITY_PROFILES, "heart"):
        raise ValueError("Fidelity must be full, fast or heart")
    if fidelity == "heart":
        fidelity, replay = "full", False
    if resume is not None and (image_beat or spin_up_state is not None):
        raise ValueError("--resume continues a checkpoint; it replaces the spin-up and imaged beat")
    if electrical_rest_fork and resume is None:
        raise ValueError("--electrical-rest-fork resumes a checkpoint (--resume)")
    profiles = {**FIDELITY_PROFILES, **(profiles or {})}
    for name, path in profiles.items():
        spec = _profile(path)
        expected = {"full": "fine", "fast": "coarse"}[name]
        if spec.get("fidelity") != name or spec.get("electrical") != expected:
            raise ValueError(f"The {name} profile must declare fidelity {name}, EP {expected}")
    if type(spin_up_beats) is not int or spin_up_beats < 0:
        raise ValueError("Spin-up beats must be a non-negative integer")
    if spin_up_beats and not image_beat:
        raise ValueError("--spin-up-beats is used with --image-beat")
    saved = None
    if spin_up_state is not None:
        # A saved standard spin-up (directory with checkpoint.pt and spin-up-state.json)
        # replaces the fast spin-up stage; the imaged beat forks EP from rest as usual.
        if not image_beat or spin_up_beats:
            raise ValueError("--spin-up-state is used with --image-beat and no --spin-up-beats")
        saved = json.loads((Path(spin_up_state) / "spin-up-state.json").read_text())
        if saved.get("schema") != 1 or Path(saved["data"]).resolve() != Path(data).resolve():
            raise ValueError("Saved spin-up state belongs to another prepared model")
    output = Path(output).resolve()
    stages = []
    detail = {} if record_detail is None else {"record_detail": record_detail}
    if record_interval_ms is not None:
        detail["record_interval_ms"] = record_interval_ms
    policy = {
        "invalid_deformation": invalid_deformation,
        "invalid_deformation_limit": invalid_deformation_limit,
    }
    if image_beat:
        full = _profile(profiles["full"])
        if spin_up_beats:
            if coarse_ep is None:
                raise ValueError("Fast spin-up beats need the coarse EP companion (--coarse-ep)")
            spin_steps = spin_up_beats * beat_ms - SEED_STEPS
            if spin_steps < 1:
                raise ValueError("Beat is shorter than the seed")
            spin = plan_main_simulation(
                data,
                output / "spin-up",
                steps=spin_steps,
                device=device,
                profile=profiles["fast"],
                coarse_ep=coarse_ep,
                scenario=scenario,
                **policy,
            )
            stages.append({"stage": "spin-up", "kind": "heart", "plan": spin})
            image = plan_main_simulation(
                data,
                output / "image-beat",
                steps=beat_ms,
                device=device,
                profile=profiles["full"],
                **detail,
                numerics_config=numerics_config,
                resume=output / "spin-up" / "checkpoint.pt",
                electrical_rest_fork=True,
                scenario=scenario,
                **policy,
            )
        elif saved is not None:
            image = plan_main_simulation(
                data,
                output / "image-beat",
                steps=beat_ms,
                device=device,
                profile=profiles["full"],
                **detail,
                numerics_config=numerics_config,
                resume=Path(spin_up_state).resolve() / "checkpoint.pt",
                electrical_rest_fork=True,
                scenario=scenario,
                **policy,
            )
        else:
            image = plan_main_simulation(
                data,
                output / "image-beat",
                steps=beat_ms - SEED_STEPS,
                device=device,
                profile=profiles["full"],
                **detail,
                numerics_config=numerics_config,
                scenario=scenario,
                **policy,
            )
        stages.append({"stage": "image-beat", "kind": "heart", "plan": image})
        heart_output = output / "image-beat"
        replay_start_ms = _replay_start_ms(image, replay_start_ms)
        replay_ms = beat_ms - replay_start_ms
        spec = full
    else:
        if steps is None:
            raise ValueError("A fidelity run without --image-beat needs --steps")
        plan = plan_main_simulation(
            data,
            output / "run",
            steps=steps,
            device=device,
            profile=profiles[fidelity],
            **(detail if fidelity == "full" else {}),
            coarse_ep=coarse_ep if fidelity == "fast" else None,
            resume=resume,
            electrical_rest_fork=electrical_rest_fork,
            numerics_config=numerics_config,
            scenario=scenario,
            **policy,
        )
        stages.append({"stage": fidelity, "kind": "heart", "plan": plan})
        heart_output = output / "run"
        replay_start_ms = _replay_start_ms(plan, replay_start_ms)
        replay_ms = steps - replay_start_ms
        spec = _profile(profiles[fidelity])
    if replay and spec.get("replay") is not None:
        if replay_ms <= 0:
            raise ValueError(
                f"The replay starts at the record's first exported step ({replay_start_ms:g} ms) "
                f"and the heart stage ends at {steps} ms: use --steps >= "
                f"{2 * replay_start_ms:g} for a replay, or --fidelity heart"
            )
        stages.append(
            {
                "stage": "replay",
                "kind": "replay",
                "output": str(output / "replay"),
                "argv": replay_command(
                    data,
                    heart_output,
                    output / "replay",
                    spec,
                    device=device,
                    start_ms=replay_start_ms,
                    duration_ms=replay_ms,
                    numerics_config=numerics_config,
                    field_format=_replay_field_format(stages[-1]["plan"]),
                    field_interval_ms=record_interval_ms,
                ),
            }
        )
    return {
        "schema": 1,
        "fidelity": fidelity,
        "spin_up_beats": spin_up_beats,
        "image_beat": image_beat,
        "beat_ms": beat_ms,
        "output": str(output),
        "data": str(Path(data).resolve()),
        **({"model": stages[0]["plan"]["model"]} if "model" in stages[0]["plan"] else {}),
        **({"stack": stages[0]["plan"]["stack"]} if "stack" in stages[0]["plan"] else {}),
        **({"scenario": stages[0]["plan"]["scenario"]} if "scenario" in stages[0]["plan"] else {}),
        "profiles": {name: str(Path(path).resolve()) for name, path in profiles.items()},
        "switch": (
            {
                "time_s": spin_up_beats * beat_ms / 1000,
                "policy": "end of diastole before the sinus stimulus at t = N * beat; "
                "fine EP restarted from rest (simulate --electrical-rest-fork); mechanics, "
                "activation, circulation, shell valves and coarse flow carried over",
            }
            if image_beat and spin_up_beats
            else {
                "time_s": saved["time_s"],
                "policy": f"saved spin-up state {Path(spin_up_state).resolve()} "
                f"({saved['beats']} fast beats); fine EP restarted from rest",
            }
            if saved is not None
            else None
        ),
        "stages": stages,
    }


def run_fidelity(plan, *, source_tree=None, source_commit=None):
    """Run the stages in order; record wall times, the replay and spin-up drift."""
    output = Path(plan["output"])
    output.mkdir(parents=True, exist_ok=True)
    record_path = output / "fidelity-run.json"
    if record_path.exists():
        previous = json.loads(record_path.read_text())
        if previous.get("status") == "complete":
            raise FileExistsError(record_path)
        # Keep the interrupted attempt; completed heart stages are reused below.
        attempt = 1
        while (output / f"fidelity-run.attempt{attempt}.json").exists():
            attempt += 1
        record_path.replace(output / f"fidelity-run.attempt{attempt}.json")
    record = {**plan, "status": "running", "results": []}
    _write_record(record_path, record)
    for stage in plan["stages"]:
        started = time.perf_counter()
        if stage["kind"] == "heart":
            stage_output = Path(stage["plan"]["commands"][-1]["output"])
            done = stage_output.with_name(stage_output.name + ".main-run.json")
            if done.exists() and json.loads(done.read_text()).get("status") == "complete":
                result = json.loads(done.read_text())
                if result["profile_sha256"] != stage["plan"]["profile_sha256"]:
                    raise ValueError(f"Completed stage {done} used another profile")
                if result.get("invalid_deformation_policy", {"mode": "strict"}) != stage[
                    "plan"
                ].get("invalid_deformation_policy", {"mode": "strict"}):
                    raise ValueError(f"Completed stage {done} used another deformation policy")
                entry = {"stage": stage["stage"], "reused": str(done)}
            else:
                result = run_main_simulation(
                    stage["plan"],
                    source_tree=source_tree,
                    source_commit=source_commit,
                    preload_while_running=REPLAY_MODULES,
                )
                entry = {"stage": stage["stage"]}
            entry.update(
                wall_s=time.perf_counter() - started,
                children=result["results"],
                source_commit=result.get("source_commit"),
                **(
                    {"invalid_deformation": result["invalid_deformation"]}
                    if "invalid_deformation" in result
                    else {}
                ),
            )
        else:
            replay_output = Path(stage["output"])
            if replay_output.exists():
                raise FileExistsError(replay_output)
            log = replay_output.with_name(replay_output.name + ".log")
            print(f"Stage {stage['stage']} ...", flush=True)
            tree = (
                Path(__file__).resolve().parents[3]
                if source_tree is None
                else Path(source_tree).resolve()
            )
            with log.open("w") as stream:
                code = run_stage(
                    stage["argv"],
                    log=stream,
                    cwd=tree,
                    environment={**os.environ, "PYTHONPATH": str(tree / "src")},
                )
            entry = {
                "stage": stage["stage"],
                "wall_s": time.perf_counter() - started,
                "exit_code": code,
                "log": str(log),
            }
            if code:
                record["results"].append(entry)
                record["status"] = "failed"
                _write_record(record_path, record)
                raise stage_failure(stage["stage"], code, stage["argv"], log)
        record["results"].append(entry)
        _write_record(record_path, record)
        if stage["stage"] == "spin-up" and plan["spin_up_beats"] >= 2:
            drift = spin_up_drift(
                Path(stage["plan"]["commands"][-1]["output"]),
                beat_s=plan["beat_ms"] / 1000,
                beats=plan["spin_up_beats"],
            )
            (output / "spin-up-drift.json").write_text(json.dumps(drift, indent=2) + "\n")
            record["spin_up_drift"] = {
                key: drift[key] for key in ("compared_beats", "passed", "max_abs")
            }
            _write_record(record_path, record)
    record["status"] = "complete"
    _write_record(record_path, record)
    return record


def _frame_series(run):
    from cardioforger.core.beat_record import open_source_run

    record = open_source_run(run)
    try:
        circulation = record.series("circulation")
    except KeyError:
        raise ValueError(f"No frames with a circulation state in {run}") from None
    return record.times.copy(), circulation[:, list(VOLUME_INDICES)]


def beat_summary(run, beat_s, beat):
    """EDV/ESV (max/min cavity volume) and pressure extrema of beat ``beat`` (1-based).

    Volumes come from the saved frames (export cadence), pressures from every
    accepted step in ``metrics.json``.
    """
    start, end = (beat - 1) * beat_s, beat * beat_s
    times, volumes = _frame_series(run)
    rows = json.loads((Path(run) / "metrics.json").read_text())["steps"]
    p_times = np.array([row["time_s"] for row in rows])
    pressures = np.array([row["pressure_mmhg_lv_ra_rv_la"] for row in rows])
    v_mask = (times > start + 1e-9) & (times <= end + 1e-9)
    p_mask = (p_times > start + 1e-9) & (p_times <= end + 1e-9)
    if v_mask.sum() < 10 or p_mask.sum() < 10:
        raise ValueError(f"Beat {beat} is not covered by {run}")
    summary = {"beat": beat, "window_s": [start, end], "frames": int(v_mask.sum())}
    for index, name in enumerate(CAVITIES):
        v, p = volumes[v_mask, index], pressures[p_mask, index]
        summary[name] = {
            "max_volume_ml": float(v.max()),
            "min_volume_ml": float(v.min()),
            "max_pressure_mmhg": float(p.max()),
            "min_pressure_mmhg": float(p.min()),
            "end_pressure_mmhg": float(pressures[p_mask][-1, index]),
        }
    return summary


def spin_up_drift(run, *, beat_s, beats):
    """Beat-to-beat drift between the last two spin-up beats, checked at 1 ml / 1 mmHg."""
    a, b = beat_summary(run, beat_s, beats - 1), beat_summary(run, beat_s, beats)
    delta = {name: {key: b[name][key] - a[name][key] for key in a[name]} for name in CAVITIES}
    volume = max(
        abs(delta[name][key]) for name in ("LV", "RV") for key in ("max_volume_ml", "min_volume_ml")
    )
    pressure = max(
        abs(delta[name][key])
        for name in CAVITIES
        for key in ("max_pressure_mmhg", "min_pressure_mmhg")
    )
    return {
        "run": str(run),
        "compared_beats": [beats - 1, beats],
        "definition": "EDV/ESV = max/min cavity volume over the beat window (saved frames); "
        "pressures = max/min over every accepted step of the window",
        "limits": {"volume_ml": DRIFT_LIMIT_ML, "pressure_mmhg": DRIFT_LIMIT_MMHG},
        "beats": [a, b],
        "delta": delta,
        "max_abs": {"lv_rv_edv_esv_ml": volume, "cavity_pressure_extrema_mmhg": pressure},
        "passed": bool(
            math.isfinite(volume)
            and math.isfinite(pressure)
            and volume < DRIFT_LIMIT_ML
            and pressure < DRIFT_LIMIT_MMHG
        ),
    }
