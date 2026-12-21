"""One versioned launch profile for the existing full coupled simulation CLI.

This is configuration and provenance, not another solver.
"""

import hashlib
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

from cardioforger.core import setup_cache
from cardioforger.core.bootstrap import simulation_command
from cardioforger.core.simulate_defaults import pin_reference_defaults
from cardioforger.core.stage_process import run_stage, stage_failure
from cardioforger.coupling.invalid_deformation import (
    InvalidDeformationPolicy,
    read_summary,
)

THIN_IAS_PROFILE = Path(__file__).with_name("configs") / "main_simulation_v4.json"
FULL_ROUNDED_V4 = Path(__file__).with_name("configs") / "main_simulation_full_rounded_v4.json"
DEFAULT_PROFILE = Path(__file__).with_name("configs") / "main_simulation_full_stack_v1.json"
# the Karlsruhe reference heart; the launcher's --data-dir default
REFERENCE_DATA_DIR = Path("data/main-root12")
FIDELITY_PROFILES = {
    "full": DEFAULT_PROFILE,
    "fast": Path(__file__).with_name("configs") / "main_simulation_fast_rounded_v1.json",
}
RESERVED_OPTIONS = {
    "case",
    "electrical",
    "mapping",
    "feedback",
    "settings",
    "output",
    "device",
    "steps",
    "resume",
    "initialize-coarse-flow",
    "passive-valves",
    "coarse-flow",
    "ecg",
    "ecg-output",
    # One switch for the whole launch: scripts/run_main_simulation.py, never a profile.
    "invalid-deformation-policy",
    "invalid-deformation-limit",
    "allow-invalid-deformation-policy-change",
}


# Thread counts of a stage process, unless the caller's environment sets them.
STAGE_THREADS = {"OMP_NUM_THREADS": "2", "OPENBLAS_NUM_THREADS": "1", "MKL_NUM_THREADS": "2"}


def _valid_options(options, reserved=RESERVED_OPTIONS):
    return isinstance(options, dict) and all(
        key
        and not key.startswith("-")
        and key not in reserved
        and all(c.islower() or c.isdigit() or c == "-" for c in key)
        and type(value) in (str, int, float)
        and not (type(value) is float and not math.isfinite(value))
        for key, value in options.items()
    )


def _valid_flags(flags, reserved=RESERVED_OPTIONS):
    return isinstance(flags, list) and all(
        isinstance(key, str)
        and key
        and not key.startswith("-")
        and key not in reserved
        and all(c.islower() or c.isdigit() or c == "-" for c in key)
        for key in flags
    )


# Export profiles of the default beat record (docs/beat-record.md). The default launch profile
# carries the economic values; ``--record-detail detailed`` restores the 1 ms float64 record.
RECORD_DETAIL_OPTIONS = {
    "economic": {
        "record-detail": "economic",
        "export-every": 2,
        "shell-valve-frame-every-ms": 2,
        "voltage-frames-every-ms": 2,
    },
    "detailed": {
        "record-detail": "detailed",
        "export-every": 1,
        "shell-valve-frame-every-ms": 1,
        "voltage-frames-every-ms": 1,
    },
}

REPLAY_RESERVED = {"source", "case", "boundary-geometry", "leaflet-directory", "output", "device"}


def _profile(path):
    return _validate_profile(json.loads(Path(path).read_text()))


def _validate_profile(profile):
    # Schema 1 profiles were written against the reference defaults of ``simulate``: the
    # planner pins them (core.simulate_defaults). A schema 2 profile states the model, the
    # record and the checkpoint forks only; its coupled stage takes the built-in policy.
    if profile.get("schema") not in (1, 2) or not isinstance(profile.get("name"), str):
        raise ValueError("Unsupported main simulation profile")
    for group in ("seed_options", "run_options"):
        options = profile.get(group)
        if not isinstance(options, dict):
            raise ValueError(f"Main profile requires {group}")
        if not _valid_options(options):
            raise ValueError(f"Invalid main profile option in {group}")
    if not _valid_flags(profile.get("run_flags")):
        raise ValueError("Invalid main profile flags")
    # Optional fidelity fields (main_simulation_{full,fast}_v1); absent in v1-v5.
    if profile.get("fidelity", "full") not in ("full", "fast"):
        raise ValueError("Main profile fidelity must be full or fast")
    if profile.get("electrical", "fine") not in ("fine", "coarse"):
        raise ValueError("Main profile electrical must be fine or coarse")
    replay = profile.get("replay")
    if replay is not None and (
        not isinstance(replay, dict)
        or set(replay) != {"options", "flags"}
        or not _valid_options(replay["options"], REPLAY_RESERVED)
        or not _valid_flags(replay["flags"], REPLAY_RESERVED)
    ):
        raise ValueError("Invalid main profile replay options")
    return profile


def _set_option(command, key, value):
    flag = "--" + key
    if flag in command:
        index = command.index(flag)
        if index + 1 == len(command) or command[index + 1].startswith("--"):
            raise ValueError(f"Main profile option {key!r} is a flag, not a valued option")
        command[index + 1] = str(value)
    else:
        command.extend((flag, str(value)))


def apply_numerics_config(command, config_path, *, command_name):
    """Apply experiment overrides after profile expansion, preserving seed setup."""
    if config_path is None:
        return
    from cardioforger.core.numerical_policy import resolve_numerical_policy

    path = Path(config_path).resolve()
    policy = resolve_numerical_policy(command_name, config_path=path)
    for destination, value in policy.updates.items():
        _set_option(command, destination.replace("_", "-"), value)
    _set_option(command, "numerics-config", path)


def _runtime_sources(source_tree):
    """Identify actual runtime bytes, including uncommitted files and configs."""
    paths = [
        path
        for path in (source_tree / "src").rglob("*")
        if path.is_file() and path.suffix in (".py", ".cu", ".cuh", ".json")
    ]
    paths.extend(
        path for path in (source_tree / "pyproject.toml", source_tree / "uv.lock") if path.is_file()
    )
    return setup_cache.source_hashes(sorted(paths), source_tree)


def _write_record(path, record):
    """Readers see the previous complete JSON or the next, never a truncated write."""
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def _set_aside_unstarted_attempt(plan):
    """Move an earlier attempt aside when its first stage failed before any checkpoint.

    Such an attempt holds nothing a later stage or a resume could use, so the same output can be
    launched again. Nothing is deleted: the stage directory, logs, run record and source manifest
    move to ``<output>.failed-attempt<N>/``. Any other earlier state (a later stage failed, a
    checkpoint exists, a complete or still running record) is left alone and stops the launch
    as before. Returns the directory, or None when nothing was moved.
    """
    commands = plan["commands"]
    output = Path(commands[-1]["output"])
    record_path = output.with_name(output.name + ".main-run.json")
    try:
        previous = json.loads(record_path.read_text())
    except (OSError, ValueError):
        return None
    results = previous.get("results") or []
    first = Path(commands[0]["output"])
    if (
        previous.get("status") != "failed"
        or len(results) != 1
        or results[0].get("stage") != commands[0]["stage"]
        or not results[0].get("exit_code")
        or first.is_symlink()
        or (first.exists() and any(first.rglob("*.pt")))
        or any(Path(command["output"]).exists() for command in commands[1:])
    ):
        return None
    attempt = 1
    while (aside := output.with_name(f"{output.name}.failed-attempt{attempt}")).exists():
        attempt += 1
    aside.mkdir()
    leftovers = [
        first,
        first.with_name(first.name + ".log"),
        record_path,
        output.with_name(output.name + ".source-manifest.json"),
        output.with_name(output.name + ".seed-modules.json"),
    ]
    settings = (plan.get("scenario") or {}).get("settings")
    if settings is not None:
        leftovers.append(Path(settings["path"]))
    for path in leftovers:
        if path.exists():
            path.replace(aside / path.name)
    print(
        f"Earlier attempt failed in stage '{commands[0]['stage']}' before any checkpoint; "
        f"its files were moved to {aside}",
        file=sys.stderr,
        flush=True,
    )
    return aside


def _apply_invalid_deformation(command, policy):
    """Strict leaves the argv untouched: the raw simulate default is strict."""
    if policy.logging:
        _set_option(command, "invalid-deformation-policy", policy.mode)
        _set_option(command, "invalid-deformation-limit", policy.limit)


def _select_coarse(command, coarse_ep, record):
    if record is not None:
        for key in ("mapping", "feedback"):
            _set_option(command, key, coarse_ep / record[key])


def plan_main_simulation(
    data,
    output,
    *,
    steps=1600,
    device="cuda:0",
    profile=DEFAULT_PROFILE,
    electrical=None,
    resume=None,
    initialize_coarse_flow=False,
    ecg=None,
    coarse_ep=None,
    electrical_rest_fork=False,
    right_valve_fork=False,
    numerics_config=None,
    scenario=None,
    record_detail=None,
    record_interval_ms=None,
    invalid_deformation="log",
    invalid_deformation_limit=None,
):
    """Expand the profile without preparing data, starting CUDA or modifying inputs.

    ``invalid_deformation`` (``coupling.invalid_deformation``): this launcher logs an
    inverted electrical cell and continues, with a hard stop over the limit, in every
    stage; ``strict`` rejects the step. A resume may take a checkpoint of the other
    policy; the change is recorded in the run's metrics.

    ``record_detail`` (``economic`` or ``detailed``, ``RECORD_DETAIL_OPTIONS``) replaces the
    export cadence and record dtypes of a profile that declares ``record-detail``; ``None``
    keeps the profile as written (the default profile is economic).
    ``record_interval_ms`` (whole milliseconds, economic only) sets the record cadence of the
    economic layout (default 2 ms); the replay clocks follow the record.

    ``scenario`` (a resolved ``core.scenarios.Scenario`` or ``NAME[+NAME]``) overlays the
    launch: a conduction overlay selects the cached derived EP copy of the data
    (``scenarios.prepare_scenario_electrical`` must have written it before the run),
    a settings overlay a derived settings XML written beside the run at launch, and a
    profile overlay the run/seed options. ``None`` and the empty ``healthy`` overlay
    leave every command and identity unchanged.

    ``coarse_ep`` optionally selects a coarse EP companion directory written by
    ``core/coarse_ep_preparation.py`` for this main model: its electrical, mapping,
    feedback and ECG inputs replace the fine ones. The default (None) is unchanged.
    ``electrical_rest_fork`` resumes ``resume`` with ``--electrical-rest-fork``: the
    EP of this run restarts from rest at the checkpoint clock (fidelity spin-up).
    """
    if type(steps) is not int or steps < 1:
        raise ValueError("Main simulation needs positive steps")
    if electrical_rest_fork and resume is None:
        raise ValueError("An electrical rest fork resumes a checkpoint")
    if right_valve_fork and resume is None:
        raise ValueError("A right-valve shell fork resumes a checkpoint")
    invalid_policy = InvalidDeformationPolicy.from_options(
        invalid_deformation, invalid_deformation_limit
    )
    spec = _profile(profile)
    if scenario is not None:
        from cardioforger.core.scenarios import resolve_scenario

        scenario = resolve_scenario(scenario)
        if scenario.profile is not None:
            spec = _validate_profile(scenario.apply_profile(spec))
    if record_detail is not None:
        if record_detail not in RECORD_DETAIL_OPTIONS:
            raise ValueError(f"Record detail must be one of {sorted(RECORD_DETAIL_OPTIONS)}")
        if "record-detail" not in spec["run_options"]:
            raise ValueError(f"Profile {spec['name']} has no record-detail export profile")
        spec["run_options"] = {**spec["run_options"], **RECORD_DETAIL_OPTIONS[record_detail]}
    if record_interval_ms is not None:
        if spec["run_options"].get("record-detail") != "economic":
            raise ValueError("--record-interval-ms applies to the economic record only")
        if type(record_interval_ms) is not int or record_interval_ms < 1:
            raise ValueError("--record-interval-ms must be a whole number of milliseconds")
        spec["run_options"] = {
            **spec["run_options"],
            "export-every": record_interval_ms,
            "shell-valve-frame-every-ms": record_interval_ms,
            "voltage-frames-every-ms": record_interval_ms,
        }
    if spec.get("electrical", "fine") == "coarse" and coarse_ep is None:
        raise ValueError(f"Profile {spec['name']} runs the coarse EP companion; pass --coarse-ep ")
    if spec.get("electrical", "fine") == "fine" and coarse_ep is not None and "electrical" in spec:
        raise ValueError(f"Profile {spec['name']} runs fine EP; do not pass a coarse companion")
    output, data = Path(output).resolve(), Path(data).resolve()
    prepared_model = None
    manifest_path = data / "main-prepared.json"
    if manifest_path.is_file():
        from cardioforger.core.main_preparation import read_main_manifest

        prepared_model = read_main_manifest(data)
    stack = None
    if spec.get("model") == "rounded-av-v1":
        from cardioforger.core.main_model import resolve_model_options

        spec["run_options"] = resolve_model_options(data, prepared_model, spec["run_options"])
    elif spec.get("model") == "default-stack-v1":
        from cardioforger.core import default_stack

        spec["run_options"], ring = default_stack.resolve_stack_options(
            data, prepared_model, spec["run_options"]
        )
        stack = default_stack.stack_record(spec, prepared_model, ring)
    coarse_record = None
    if coarse_ep is not None:
        from cardioforger.core.coarse_ep_preparation import read_coarse_manifest

        if prepared_model is None or electrical is not None or ecg is not None:
            raise ValueError("Coarse EP selection requires a main model and no EP/ECG override")
        coarse_ep = Path(coarse_ep).resolve()
        coarse_record = read_coarse_manifest(coarse_ep, data)
        electrical = coarse_ep / coarse_record["electrical"]
        ecg = coarse_ep / coarse_record["ecg"]
    scenario_record = None
    if scenario is not None:
        scenario_record = scenario.record()
        if scenario.electrical is not None:
            if prepared_model is None or electrical is not None or ecg is not None:
                raise ValueError(
                    "A conduction scenario needs a prepared main model and no EP/ECG override"
                )
            if coarse_ep is not None:
                raise ValueError("A conduction scenario runs the fine EP, not a coarse companion")
            derived = scenario.derived_directory(data)
            electrical = derived / "electrical-main"
            ecg = data / prepared_model["ecg"]
            scenario_record["electrical"] = str(electrical)
            scenario_record["derived_directory"] = str(derived)
            manifest = derived / "scenario-prepared.json"
            if manifest.is_file():
                scenario_record["derived_manifest_sha256"] = hashlib.sha256(
                    manifest.read_bytes()
                ).hexdigest()
    if electrical is None:
        electrical = data / (
            prepared_model["electrical"] if prepared_model else "prepared/electrical"
        )
        if ecg is None and prepared_model is not None:
            ecg = data / prepared_model["ecg"]
    else:
        electrical = Path(electrical).resolve()
    commands = []
    if resume is None:
        seed = output.with_name(output.name + "-seed")
        command = simulation_command(data, seed, 2, device, valves=True)
        command.append("--no-beat-record")  # The coupled stage reads only the checkpoint.
        for key, value in spec["seed_options"].items():
            _set_option(command, key, value)
        _set_option(command, "electrical", electrical)
        _select_coarse(command, coarse_ep, coarse_record)
        _apply_invalid_deformation(command, invalid_policy)
        # The seed keeps its recorded reference recipe in every profile.
        pin_reference_defaults(command)
        commands.append({"stage": "seed", "output": str(seed), "argv": command})
    builtin = spec["schema"] == 2
    command = simulation_command(data, output, steps, device, full=True, builtin_defaults=builtin)
    if resume is not None:
        _set_option(command, "resume", Path(resume).resolve())
        if not initialize_coarse_flow:
            command.remove("--initialize-coarse-flow")
    for key, value in spec["run_options"].items():
        _set_option(command, key, value)
    for key in spec["run_flags"]:
        if "--" + key not in command:
            command.append("--" + key)
    if not builtin:
        pin_reference_defaults(command)
    if scenario_record is not None and scenario.settings is not None:
        source = Path(command[command.index("--settings") + 1])
        derived_settings = output.with_name(output.name + ".settings.json")
        _set_option(command, "settings", derived_settings)
        if commands:  # the seed shares the derived settings
            _set_option(commands[0]["argv"], "settings", derived_settings)
        scenario_record["settings"] = {
            "source": str(source),
            "overrides": dict(scenario.settings),
            "path": str(derived_settings),
        }
    _apply_invalid_deformation(command, invalid_policy)
    if resume is not None:
        command.append("--allow-invalid-deformation-policy-change")
    if electrical_rest_fork:
        command.append("--electrical-rest-fork")
    if right_valve_fork:
        if "--shell-right-valves" not in command:
            raise ValueError("A right-valve shell fork needs the prepared right-valve shells")
        command.append("--shell-right-valves-fork")
    _set_option(command, "electrical", electrical)
    _select_coarse(command, coarse_ep, coarse_record)
    if ecg is not None:
        _set_option(command, "ecg", Path(ecg).resolve())
        _set_option(command, "ecg-output", output / "ecg")
        _set_option(command, "ecg-sample-ms", 1)
    apply_numerics_config(command, numerics_config, command_name="simulate")
    if numerics_config is not None and "--allow-numerical-policy-change" not in command:
        command.append("--allow-numerical-policy-change")
    commands.append({"stage": "coupled", "output": str(output), "argv": command})
    plan = {
        "schema": 1,
        "profile": spec["name"],
        **(
            {"model": "thin-ias-v6+conduction-av-v1+aortic-root-v1+rounded-av-v1"}
            if spec.get("model") == "rounded-av-v1"
            else {}
        ),
        **(
            {"model": f"{stack['prepared_model']}+{stack['model']}", "stack": stack}
            if stack is not None
            else {}
        ),
        "profile_sha256": hashlib.sha256(Path(profile).read_bytes()).hexdigest(),
        "profile_path": str(Path(profile).resolve()),
        "data": str(data),
        "electrical": str(electrical),
        "invalid_deformation_policy": invalid_policy.record(),
        "commands": commands,
    }
    if coarse_record is not None:
        manifest = coarse_ep / "coarse-ep-prepared.json"
        plan["coarse_ep"] = {
            "model": coarse_record["model"],
            "manifest": str(manifest),
            "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        }
    if prepared_model is not None:
        from cardioforger.core.data_identity import version_identity

        identity = version_identity(data)
        plan["prepared_model"] = {
            "model": prepared_model["model"],
            "manifest": str(manifest_path),
            "manifest_sha256": hashlib.sha256(manifest_path.read_bytes()).hexdigest(),
            # portable identity (core.data_identity): equal for a byte-identical rebuild
            "data_identity": identity["identity"],
        }
    if scenario_record is not None:
        plan["scenario"] = scenario_record
    return plan


def prepare_seed(plan, source_tree):
    """Run and store the seed of ``plan`` now, unless a valid entry exists; says what happened."""
    source_tree = Path(source_tree).resolve()
    command = next(c for c in plan["commands"] if c["stage"] == "seed")
    sources = _runtime_sources(source_tree)
    entry, detail = setup_cache.lookup(command["argv"], sources)
    if entry is not None:
        return {"entry": str(entry), "already_stored": True}
    output = Path(command["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_name(output.name + ".log")
    loaded = output.with_name(output.name + ".modules.json")
    started = time.perf_counter()
    with log.open("x") as stream:
        code = run_stage(
            command["argv"],
            log=stream,
            cwd=source_tree,
            environment={
                **STAGE_THREADS,
                **os.environ,
                "PYTHONPATH": str(source_tree / "src"),
                setup_cache.LOADED_MODULES_VARIABLE: str(loaded),
            },
        )
    if code:
        raise stage_failure(command["stage"], code, command["argv"], log)
    wall_s = time.perf_counter() - started
    entry = setup_cache.publish(
        command["argv"], output, sources, source_tree, loaded, wall_s=wall_s, commit=None
    )
    return {"entry": str(entry), "already_stored": False, "miss": detail, "wall_s": wall_s}


def run_main_simulation(plan, *, source_tree=None, source_commit=None, preload_while_running=()):
    """Run the exact expanded commands; keep failed launches and timing boundaries."""
    model = plan.get("prepared_model")
    if (
        model is not None
        and hashlib.sha256(Path(model["manifest"]).read_bytes()).hexdigest()
        != model["manifest_sha256"]
    ):
        raise ValueError("Main preparation manifest changed after planning")
    coarse = plan.get("coarse_ep")
    if (
        coarse is not None
        and hashlib.sha256(Path(coarse["manifest"]).read_bytes()).hexdigest()
        != coarse["manifest_sha256"]
    ):
        raise ValueError("Coarse EP manifest changed after planning")
    electrical = Path(plan["electrical"])
    scenario = plan.get("scenario")
    if scenario is not None and "derived_directory" in scenario:
        from cardioforger.core.scenarios import read_scenario_manifest

        derived = read_scenario_manifest(scenario["derived_directory"], plan["data"])
        resolved = scenario["resolved"]
        if (derived["conduction_overlay"] or None) != resolved.get("conduction") or (
            derived.get("stimulation_overlay") or None
        ) != resolved.get("stimulation"):
            raise ValueError(
                "Scenario EP copy does not match the planned conduction/stimulation overlay"
            )
    manifest = json.loads((electrical / "manifest.json").read_text())
    if not (manifest.get("activation_sequence") or {}).get("conduction_system"):
        raise ValueError("Main profile requires a prepare-conduction electrical directory")
    set_aside = _set_aside_unstarted_attempt(plan)
    for command in plan["commands"]:
        if Path(command["output"]).exists():
            raise FileExistsError(f"Main simulation needs a fresh output: {command['output']}")
        log = Path(command["output"]).with_name(Path(command["output"]).name + ".log")
        if log.exists():
            raise FileExistsError(log)
    output = Path(plan["commands"][-1]["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    record_path = output.with_name(output.name + ".main-run.json")
    if record_path.exists():
        raise FileExistsError(record_path)
    source_tree = (
        Path(__file__).resolve().parents[3] if source_tree is None else Path(source_tree).resolve()
    )
    if not (source_tree / "src/cardioforger/cli.py").is_file():
        raise ValueError("Source tree must contain the existing cardiac simulation CLI")
    if source_commit is None and (source_tree / ".git").exists():
        source_commit = subprocess.check_output(
            ["git", "-C", str(source_tree), "rev-parse", "HEAD"], text=True
        ).strip()
    sources = _runtime_sources(source_tree)
    source_path = output.with_name(output.name + ".source-manifest.json")
    if source_path.exists():
        raise FileExistsError(source_path)
    source_path.write_text(
        json.dumps({"base_commit": source_commit, "files": sources}, indent=2) + "\n"
    )
    environment = {**STAGE_THREADS, **os.environ, "PYTHONPATH": str(source_tree / "src")}
    if scenario is not None and "settings" in scenario:
        from cardioforger.core.scenarios import write_settings

        settings = scenario["settings"]
        if Path(settings["path"]).exists():
            raise FileExistsError(settings["path"])
        plan = {**plan, "scenario": {**scenario, "settings": dict(settings)}}
        plan["scenario"]["settings"]["sha256"] = write_settings(
            settings["source"], settings["overrides"], settings["path"]
        )
    recorded_policy = plan.get("invalid_deformation_policy") or {"mode": "strict"}
    invalid_policy = InvalidDeformationPolicy.from_options(
        recorded_policy["mode"], recorded_policy.get("max_simultaneous_cells")
    )
    record = {
        **plan,
        "status": "running",
        "source_tree": str(source_tree),
        "source_commit": source_commit,
        "source_manifest": str(source_path),
        "source_manifest_sha256": hashlib.sha256(source_path.read_bytes()).hexdigest(),
        "electrical_manifest_sha256": hashlib.sha256(
            (electrical / "manifest.json").read_bytes()
        ).hexdigest(),
        "results": [],
        "timing_scope": "per child process including startup/exports/checkpoint; seed separate",
        **({} if set_aside is None else {"previous_failed_attempt": str(set_aside)}),
    }
    _write_record(record_path, record)
    resume_sha256 = None
    for command in plan["commands"]:
        started = time.perf_counter()
        log = Path(command["output"]).with_name(Path(command["output"]).name + ".log")
        argv = command["argv"]
        if resume_sha256 is not None:
            argv = [*argv, "--resume-sha256", resume_sha256]
        cache = {}
        if command["stage"] == "seed":
            entry, detail = setup_cache.lookup(argv, sources)
            if entry is not None:
                # The checkpoint is read and compared with this digest by the coupled process.
                Path(command["output"]).symlink_to(entry, target_is_directory=True)
                resume_sha256 = detail["checkpoint_sha256"]
                cache = {"reused_seed": str(entry), "checkpoint_sha256": resume_sha256}
                log.write_text(json.dumps(cache) + "\n")
                record["results"].append(
                    {
                        "stage": command["stage"],
                        "exit_code": 0,
                        "wall_s": time.perf_counter() - started,
                        "log": str(log),
                        **cache,
                    }
                )
                _write_record(record_path, record)
                continue
            cache = {"seed_cache_miss": detail}
        loaded_modules = output.with_name(output.name + ".seed-modules.json")
        print(f"Stage {command['stage']} ...", flush=True)
        with log.open("w") as stream:
            returncode = run_stage(
                argv,
                log=stream,
                cwd=source_tree,
                environment={
                    **environment,
                    setup_cache.LOADED_MODULES_VARIABLE: str(loaded_modules),
                }
                if command["stage"] == "seed"
                else environment,
                preload=preload_while_running,
            )
        wall_s = time.perf_counter() - started
        if command["stage"] == "seed" and not returncode:
            setup_cache.publish(
                argv,
                command["output"],
                sources,
                source_tree,
                loaded_modules,
                wall_s=wall_s,
                commit=source_commit,
            )
            loaded_modules.unlink(missing_ok=True)
        record["results"].append(
            {
                "stage": command["stage"],
                "exit_code": returncode,
                "wall_s": wall_s,
                "log": str(log),
                **cache,
            }
        )
        if command["stage"] == "coupled" and invalid_policy.logging:
            try:
                record["invalid_deformation"] = read_summary(command["output"], invalid_policy)
            except (OSError, ValueError) as error:  # never mask the child's own result
                record["invalid_deformation"] = {"error": repr(error)}
        record["status"] = "failed" if returncode else "running"
        _write_record(record_path, record)
        if returncode:
            raise stage_failure(command["stage"], returncode, command["argv"], log)
    final_sources = _runtime_sources(source_tree)
    if final_sources != sources:
        record["status"] = "source_changed"
        record["changed_runtime_files"] = sorted(
            key
            for key in sources.keys() | final_sources.keys()
            if sources.get(key) != final_sources.get(key)
        )
        _write_record(record_path, record)
        raise RuntimeError("Runtime sources changed during simulation; qualification withheld")
    record["status"] = "complete"
    _write_record(record_path, record)
    return record
