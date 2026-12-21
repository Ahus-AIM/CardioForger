"""Imaging as the seventh stage of the cohort chain: the A4C and A2C MR cines of a beat, qualified.

    python -m cardioforger.components.ct_mesh.cohort_imaging run \\
        --chain-dir OUT/853 [--output OUT/853/imaging] [--device cuda:0]
    python -m cardioforger.components.ct_mesh.cohort_imaging publish \\
        --imaging-dir OUT/853/imaging --viewing VIEWING_SCOPE --name case853-... (explicit, after
        review)
    python -m cardioforger.components.ct_mesh.cohort_imaging display-media \\
        --imaging-dir OUT/853/imaging --output NEW --zero-fill 2 (display movies from the stored
        k-space, ``cohort_imaging_display``; publish them with ``--imaging-dir NEW``)

or ``cohort_chain --to imaging``. ``run`` takes a heart's chain folder (``beat/run``,
``replay/replay``,
the build's coronary trees, a ``screen`` stage that passed) and follows the procedure of the
accepted
853 cines (``img853/mr``), whose scripts are ported, not rewritten
(``cohort_imaging_steps``,
``cohort_imaging_scan``, ``cohort_imaging_qualify``, ``cohort_imaging_movie``):

For the Karlsruhe reference heart (``cohort_registry``, a chain folder with the marker
``registry-heart.json``, ``cohort_chain --pack karlsruhe``) steps 1 to 3 are replaced by what
exists for it: there is no screen and no registered arterial template (its coronaries are the
model's own registry trees), the fit is the registry's own at heart scale 1.0 in the scaled
chest (always run, ``--positions ct_mr``), the readback checks the model, its network and the
beat's case, and the joint row ``fit_content_equals_screen_fit`` is ``not_applicable`` with its
reason. Everything else is this stage's code.

The stage judges no image. Judgements of the hand procedure are recorded facts in
``imaging.json``: the
lift rule that delivered the coronaries, the A2C roll the prescription chose, the chest overlay
set, the
coverage numbers, the arterial and fat pixel counts, the scanner's own preview files. Publication
is the
separate ``publish`` command.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.session import ImagingSession

from . import beat_screen, cycle
from . import cohort_fit_content as fit_content
from . import cohort_imaging_steps as steps
from . import cohort_registry as reg
from .cohort_imaging_steps import ImagingRefusal, read

CONFIGS = Path(__file__).parent / "configs"
TEMPLATE = CONFIGS / "mr-cine-request-v1.json"
VIEWS = ("a4c", "a2c")
STAGE_RECORD = "imaging.json"
SCAN_WORKERS = 1
"""Processes that measure the scene checks of one cine in the scanner step of a view (``--workers``
of ``cohort_imaging_scan``, whose own ``WORKERS`` is this value): the scan process and
``SCAN_WORKERS - 1`` workers, each holding its own prepared scene on the card. The records equal
a serial run's; the choice moves card memory and wall time only. One process is the default:
heart 879 in the default chest, alone on a card, took 694 s with one against 671 s with two
(peak 10.9 against 15.2 GiB of card memory), cine magnitudes within 5e-7, qualification rows
identical."""


def pinned_inputs(template):
    """Paths of the template's materials and roles files, each checked against its pinned
    sha256."""
    imaging = Path(__file__).resolve().parents[2] / template["materials"]["file"]
    roles = CONFIGS / template["roles"]["file"]
    for name, path in (("materials", imaging), ("roles", roles)):
        if file_sha256(path) != template[name]["sha256"]:
            raise ImagingRefusal("pinned_input_changed", f"{name} file {path} differs from its pin")
    return {"materials": imaging, "roles": roles}


def compose_request(
    template,
    *,
    case,
    view,
    pose,
    sources,
    model,
    scene,
    start_s,
    output,
    materials,
    roles,
    device="cuda:0",
    tag="one-beat",
    phase_duration_s=None,
):
    """The scanner request of one view: the pinned template with the heart's own source, anatomy,
    scene, plane, start time, name and output. Nothing else of the 375 request changes. A cycle
    other than 0.8 s adds ``timing.phase_duration_s`` (``declared_clock``): the one declared
    deviation of the cine clock."""
    job = {
        "id": view,
        **{k: template["job"][k] for k in ("modality", "scene")},
        "materials": str(materials),
        **{k: template["job"][k] for k in ("raster", "output", "seed")},
        "view": view,
        "timing": {
            "start_s": start_s,
            "phases": template["phases"],
            **({} if phase_duration_s is None else {"phase_duration_s": phase_duration_s}),
        },
        "preset": template["job"]["preset"],
    }
    return {
        "schema": template["request_schema"],
        "name": f"case-{case}-template-{tag}-{view}-matched-mr",
        "source": {
            "run": str(sources["run"]),
            "case": str(sources["case"]),
            "flow": str(sources["flow"]),
            "flow_provenance": str(Path(sources["flow"]) / "metrics.json"),
            "anatomy": str(model),
        },
        "roles": str(roles),
        "scenes": {template["scene_key"]: str(scene)},
        "views": {view: dict(pose)},
        "jobs": [job],
        "output": {"directory": str(output)},
        "execution": {"device": device, **template["execution"]},
    }


def declared_clock(period_s):
    """The cine clock of the declared cycle: ``None`` for 0.8 s (the pinned protocol's own
    0.0399 s, nothing declared), else the request's ``timing.phase_duration_s``, 20 phases over
    the replay of the beat (``cycle.cine_phase_duration_s``)."""
    if period_s == cycle.DEFAULT_CYCLE_S:
        return None
    return cycle.cine_phase_duration_s(period_s)


def run_logged(command, log, environment=None):
    """Run a sub-step command with its output in ``log``; returns ``(exit_code, wall_s)``."""
    started = time.time()
    with open(log, "w") as stream:
        done = subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, env=environment)
    return done.returncode, round(time.time() - started, 1)


def run_fit(command, output, chain_report):
    """Run the fit subprocess with its log in ``output/logs/fit.log``; returns its wall time and
    raises with the fit's own error on a non-zero exit."""
    code, wall = run_logged(command, output / "logs" / "fit.log")
    if code != 0:
        error = chain_report.last_error((output / "logs" / "fit.log").read_text()[-20000:]) or {}
        raise RuntimeError(f"fit-anatomy exit {chain_report.exit_name(code)}: {error}")
    return wall


class Recorder:
    """The stage record: sub-steps with wall time, named facts and the first refusal."""

    def __init__(self, case, output, say):
        self.say, self.document = (
            say,
            {
                "schema": "cohort-imaging-v1",
                "case": str(case),
                "output": str(output),
                "steps": [],
            },
        )

    def step(self, name, function):
        started = time.time()
        self.say(f"imaging {name}: start")
        result = function()
        self.document["steps"].append({"step": name, "wall_s": round(time.time() - started, 1)})
        return result


def fit_reuse(case, p, screen, template_path, screen_fit, route, chest):
    """Whether the imaging stage can use the screen's fit folder in place, and why not otherwise.

    Reused when the screen passed, its fit folder holds the model, the screen's fit is in the same
    named chest and the inputs key of the screen's fit equals that of this stage's (same prepared
    case, beat manifest, coronary template, fit arguments and chest asset); the record names both
    keys. A screen fit in another chest or with other inputs is a fresh fit with the reason
    recorded. A screen record that lacks what the key needs is an error (``IdentityMismatch``),
    not a reason for a fresh fit."""
    from cardioforger.anatomy import merged

    record = {"reused": False, "reason": None, "inputs_key": None, "screen_inputs_key": None}
    record["inputs_key"] = fit_content.inputs_key(case, p["beat_run"], template_path, route, chest)[
        "key"
    ]
    screen = screen or {}
    needed = ("chest", "case", "beat_run", "conversion")
    missing = [k for k in needed if not screen.get(k)]
    if missing or not (screen.get("conversion") or {}).get("template"):
        raise merged.IdentityMismatch(
            f"the screen record {p['screen']} lacks {missing or ['conversion.template']}: run the "
            "screen again"
        )
    if not (screen_fit / "model.json").is_file():
        record["reason"] = "the screen's fit folder holds no model.json"
        return record
    if screen["chest"] != chest:
        record["reason"] = (
            f"the screen's fit is in chest {screen['chest']!r}, this stage's in {chest!r}"
        )
        return record
    # Earlier screens fitted a scaled copy of the heart in an unscaled chest.
    # Their input files can have the same hashes as a current native fit.
    scale = steps.read(screen_fit / "model.json").get("native", {}).get("heart_scale")
    if isinstance(scale, dict) and scale.get("format") == "heart-scale-v1":
        record["reason"] = "legacy scaled-heart fit requires native chest registration"
        return record
    record["screen_inputs_key"] = fit_content.inputs_key(
        screen["case"], screen["beat_run"], screen["conversion"]["template"], route, screen["chest"]
    )["key"]
    if record["inputs_key"] != record["screen_inputs_key"]:
        record["reason"] = "the inputs of the screen's fit differ from this stage's"
        return record
    record["reused"] = True
    record["screen_fit"] = str(screen_fit)
    record["screen_model_identity"] = steps.identity(screen_fit / "model.json")
    return record


def inputs_of(chain_dir):
    """The chain folder's inputs of the imaging stage, from the driver's own layout."""
    chain_dir = Path(chain_dir).resolve()
    case = chain_dir.name
    paths = {
        "beat_run": chain_dir / "beat" / "run",
        "replay": chain_dir / "replay" / "replay",
        "heart": chain_dir / "beat" / "inputs" / "heart.npz",
        "screen": chain_dir / "screen" / "result" / "screen.json",
        "trees": chain_dir / "build" / case / "rebuild" / "coronary" / "trees",
        "chain": chain_dir / "chain.json",
        "registry": reg.read_marker(chain_dir),  # the Karlsruhe reference heart, else None
    }
    return case, paths


def run(
    chain_dir,
    output=None,
    device="cuda:0",
    say=print,
    beat=1,
    count=1,
    period_s=cycle.DEFAULT_CYCLE_S,
    *,
    chest,
    scan_workers=SCAN_WORKERS,
):
    """Run the imaging stage of one heart in the named ``chest`` (required); writes
    ``imaging.json`` and returns its document.

    ``beat`` of ``count`` beats at the cycle length ``period_s`` is the beat the screen's fit, the
    cines' start time and the dense volumes read (the chain's declared beat); it is recorded.

    A refusal is written into the record (``refusal``: criterion, message, numbers) and
    re-raised after the record is saved."""
    if not isinstance(scan_workers, int) or isinstance(scan_workers, bool) or scan_workers < 1:
        raise ValueError(f"scan_workers must be a whole number from 1, not {scan_workers!r}")
    case, p = inputs_of(chain_dir)
    output = Path(output or Path(chain_dir) / "imaging").resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    recorder = Recorder(case, output, say)
    document = recorder.document
    document["beat"] = {"beat": beat, "count": count, "cycle_length_s": period_s}
    document["scan_workers"] = scan_workers
    try:
        # The stage's own CPU steps (the planes and the volumes, twice) open the same beat record
        # and case: one session loads them once.
        with ImagingSession(cache_budget_bytes=0).activate():
            _run(
                case, p, output, device, recorder, beat, count, period_s,
                chest=chest, scan_workers=scan_workers,
            )  # fmt: skip
    except ImagingRefusal as refusal:
        document["refusal"] = {
            "criterion": refusal.criterion,
            "message": str(refusal),
            "numbers": refusal.numbers,
        }
        raise
    except Exception as error:  # a failure of the stage itself, named
        document["failure"] = {"name": type(error).__name__, "message": str(error)[:600]}
        raise
    finally:
        (output / STAGE_RECORD).write_text(json.dumps(document, indent=1, default=float) + "\n")
    return document


def scan_command(folder, workers):
    """The scanner step of one view: ``cohort_imaging_scan`` on the view's request with
    ``workers`` processes for the scene checks."""
    return [
        sys.executable,
        "-m",
        f"{__package__}.cohort_imaging_scan",
        str(folder / "request.json"),
        str(folder / "ground-truth"),
        "--workers",
        str(workers),
    ]


def _template_route(case, p, output, device, recorder, beat, count, period_s, chest, pins):
    """The route of a CT heart: the screen must have passed, the generated coronary registry is
    registered on the beat, the anatomy fit reuses the screen's fit when its inputs are the same,
    and the readback checks the registered network. Returns ``(prepared, sources, readback,
    fit_content)``."""
    from cardioforger.anatomy import merged

    from . import cohort_chain_report as chain_report

    document = recorder.document
    tag = cycle.beat_tag(beat, count)
    route = beat_screen.fit_route(beat, period_s)
    screen = read(p["screen"]) if p["screen"].is_file() else None
    if not screen or not screen.get("pass"):
        raise ImagingRefusal("screen_not_passed", "the coronary beat-frame screen did not pass")
    heart_sha = file_sha256(p["heart"])
    document["inputs"] = {
        "heart": heart_sha,
        "beat_manifest": file_sha256(p["beat_run"] / "full-beat" / "beat-manifest.json"),
        "replay_metrics": file_sha256(p["replay"] / "metrics.json"),
    }
    stage = output / "stage"
    recorder.step(
        "register",
        lambda: steps.register(
            case, p["beat_run"], p["heart"], p["trees"], stage, [Path(p["screen"]).parent]
        ),
    )
    screen_fit = Path(p["screen"]).parent / "fit"
    document["heart_scale"] = {
        "scale": merged.HEART_SCALE,
        "build_recorded": beat_screen.build_recorded_scale(p["trees"]),
        "rule": "heart scale is always 1.0; the chest scales (anatomy.merged)",
    }
    template_path = stage / "arterial-template" / "vascular.json"
    document["chest"] = chest
    document["chest_identity"] = merged.chest_identity(chest)
    reuse = fit_reuse(case, p, screen, template_path, screen_fit, route, chest)
    prepared = screen_fit if reuse["reused"] else output / "prepared"
    sources = steps.heart_sources(case, p["beat_run"], p["replay"])
    command = merged.fit_process(
        merged.fit_arguments(
            sources["case"],
            sources["run"],
            prepared,
            chest=chest,
            route=route,
            device=device,
            name=f"t{case}-template-{tag}",
            template=template_path,
        )
    )

    def fit():
        return run_fit(command, output, chain_report)

    if not reuse["reused"]:
        recorder.step("fit_anatomy", fit)

    document["fit"] = {
        "command": None if reuse["reused"] else command[3:],
        "reuse": reuse,
        "lift": chain_report.lift_numbers(prepared / "model.json"),
        "model": steps.identity(prepared / "model.json"),
    }
    imaging_key = fit_content.content_key(prepared)
    # the screen's own folder is read in place when its fit is reused: one folder, one key
    screen_key = imaging_key if reuse["reused"] else fit_content.content_key(screen_fit)
    document["fit"]["content_equals_screen_fit"] = fit_content.same_content(imaging_key, screen_key)
    readback = recorder.step(
        "readback",
        lambda: steps.readback(
            output,
            prepared,
            sources,
            stage / "binding.json",
            stage / "arterial-template" / "geometry-audit.json",
            chest,
        ),
    )
    return prepared, sources, readback, document["fit"]["content_equals_screen_fit"]


def _registry_route(case, p, output, device, recorder, chest):
    """The route of the Karlsruhe reference heart (``cohort_registry``): no screen, no
    registration (its coronaries are the model's own registry trees) and no screen fit to reuse;
    the fit is the registry's own at heart scale 1.0 with the chest scaled, and the readback checks
    the fitted model, its coronary network and the beat's case. What does not exist is recorded as
    not applicable. Returns what ``_template_route`` returns."""
    from cardioforger.anatomy import merged

    from . import cohort_chain_report as chain_report

    document = recorder.document
    marker = p["registry"]
    mechanics = Path(marker["mechanics"])
    document["registry_heart"] = {
        "dataset": marker["dataset"],
        "mechanics": str(mechanics),
        "not_applicable": {
            "screen": reg.NOT_APPLICABLE_STAGES["screen"],
            "register": "no arterial template of a template-route heart is registered: "
            f"{reg.NOT_APPLICABLE}",
            "fit_reuse": "there is no screen fit: the fit of this stage is the only one",
            "pre_lift_audit": "belongs to the registration: " + reg.NOT_APPLICABLE,
            "fit_content_equals_screen_fit": "no screen fit to compare with: " + reg.NOT_APPLICABLE,
        },
    }
    document["inputs"] = {
        "mechanics_case": file_sha256(mechanics / "case.npz"),
        "beat_manifest": file_sha256(p["beat_run"] / "full-beat" / "beat-manifest.json"),
        "replay_metrics": file_sha256(p["replay"] / "metrics.json"),
    }
    document["heart_scale"] = {
        "scale": merged.HEART_SCALE,
        "rule": "heart scale is always 1.0; the chest scales (anatomy.merged)",
    }
    document["chest"] = chest
    document["chest_identity"] = merged.chest_identity(chest)
    prepared = output / "prepared"
    sources = {
        "run": p["beat_run"] / "full-beat",
        "case": mechanics,
        "flow": Path(p["replay"]),
    }
    command = reg.fit_command(
        case,
        mechanics,
        sources["run"],
        prepared,
        device,
        chest,
        reg.fit_name(case),
    )

    def fit():
        return run_fit(command, output, chain_report)

    recorder.step("fit_anatomy", fit)
    document["fit"] = {
        "command": command[3:],
        "reuse": {
            "reused": False,
            "reason": document["registry_heart"]["not_applicable"]["fit_reuse"],
        },
        "lift": chain_report.lift_numbers(prepared / "model.json"),
        "model": steps.identity(prepared / "model.json"),
        "content_equals_screen_fit": {
            "equal": None,
            "not_applicable": document["registry_heart"]["not_applicable"][
                "fit_content_equals_screen_fit"
            ],
        },
    }
    readback = recorder.step(
        "readback", lambda: steps.readback(output, prepared, sources, None, None, chest)
    )
    return prepared, sources, readback, document["fit"]["content_equals_screen_fit"]


def merge(case, p, output, device, recorder, beat, count, period_s, *, chest):
    """The merge of the heart with the named chest and everything the planes need of it: the
    registration and fit (``_template_route``) or the registry fit (``_registry_route``), the
    readback of the merged scene (``anatomy.merged``) and the plane prescription. Used by the
    imaging stage and by every other consumer of the merged scene (the echo views). Returns a
    dict: ``template``, ``pins``, ``clock``, ``tag``, ``prepared``, ``sources``, ``readback``,
    ``fit_equal``, ``start_s``, ``planes``."""

    document = recorder.document
    # A cycle other than 0.8 s declares its cine clock in the request (``declared_clock``): 20
    # phases over the replay of the beat (``cycle.cine_phase_duration_s``).
    clock = declared_clock(period_s)
    tag = cycle.beat_tag(beat, count)
    template = read(TEMPLATE)
    pins = pinned_inputs(template)
    document["pinned"] = {
        "request_template": steps.identity(TEMPLATE),
        "roles": steps.identity(pins["roles"]),
        "materials": steps.identity(pins["materials"]),
    }
    if p["registry"]:
        prepared, sources, readback, fit_equal = _registry_route(
            case, p, output, device, recorder, chest
        )
    else:
        prepared, sources, readback, fit_equal = _template_route(
            case, p, output, device, recorder, beat, count, period_s, chest, pins
        )
    (output / "readback.json").write_text(json.dumps(readback, indent=2, default=float) + "\n")
    document["merge_identity"] = readback["merge_identity"]
    document["readback"] = {
        "anatomy_identity": readback["anatomy_identity"],
        "heart_scale": readback["heart_scale"],
        "chest_scale": readback["chest_scale"],
        "moving_native_tree_checks": readback["moving_native_tree_checks"],
        "post_lift_inside_native_samples": readback["post_lift_inside_native_samples"],
        "not_applicable": readback.get("not_applicable"),
    }
    metrics = read(p["replay"] / "metrics.json")
    if metrics.get("complete") is not True:
        raise ImagingRefusal("replay_incomplete", "the replay's metrics are not complete")
    start_s = metrics["steps"][0]["time_s"]
    planes = recorder.step(
        "planes",
        lambda: steps.prescribe(
            sources["case"],
            sources["run"],
            pins["roles"],
            prepared / "model.json",
            start_s,
            *(() if clock is None else (clock,)),
        ),
    )
    (output / "planes.json").write_text(json.dumps(planes, indent=2, default=float) + "\n")
    document["planes"] = {
        k: planes[k]
        for k in (
            "A4C_rotation_degrees",
            "A4C_tilt_degrees",
            "A4C_turn_reasons",
            "A4C_aortic_root_clipped",
            "A4C_retention",
            "A2C_roll_from_A4C_degrees",
            "A2C_roll_search_degrees",
            "A2C_phase_max_right_area_fraction",
            "A2C_min_relative_left_chamber_coverage_in_tested_roll_family",
            "first_source_phase_s",
        )
    }
    return {
        "template": template,
        "pins": pins,
        "clock": clock,
        "tag": tag,
        "prepared": prepared,
        "sources": sources,
        "readback": readback,
        "fit_equal": fit_equal,
        "start_s": start_s,
        "planes": planes,
    }


def merge_run(
    chain_dir, output, device="cuda:0", say=print, beat=1, count=1,
    period_s=cycle.DEFAULT_CYCLE_S, *, chest,
):  # fmt: skip
    """The merge alone, for a consumer of the merged scene that does not scan (the echo views):
    the stage's steps up to the planes in ``output`` (``merge.json`` is its record, with the
    ``merge_identity``), the same code and checks as ``run``. Returns ``merge``'s dict with the
    ``document``."""
    case, p = inputs_of(chain_dir)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    recorder = Recorder(case, output, say)
    recorder.document["beat"] = {"beat": beat, "count": count, "cycle_length_s": period_s}
    result = {}
    try:
        with ImagingSession(cache_budget_bytes=0).activate():
            result = merge(case, p, output, device, recorder, beat, count, period_s, chest=chest)
    finally:
        (output / "merge.json").write_text(
            json.dumps(recorder.document, indent=1, default=float) + "\n"
        )
    return {**result, "case": case, "document": recorder.document}


def _run(
    case,
    p,
    output,
    device,
    recorder,
    beat=1,
    count=1,
    period_s=cycle.DEFAULT_CYCLE_S,
    *,
    chest,
    scan_workers=SCAN_WORKERS,
):
    import numpy as np

    from . import cohort_chain_report as chain_report
    from . import cohort_imaging_movie as compositor
    from . import cohort_imaging_qualify as qualify

    document = recorder.document
    contract = read(qualify.CONTRACT)
    stage = merge(case, p, output, device, recorder, beat, count, period_s, chest=chest)
    template, pins, clock, tag = stage["template"], stage["pins"], stage["clock"], stage["tag"]
    prepared, sources, readback = stage["prepared"], stage["sources"], stage["readback"]
    fit_equal, start_s, planes = stage["fit_equal"], stage["start_s"], stage["planes"]
    requests, audits = {}, []
    for view in VIEWS:
        folder = output / "acquisition" / view
        folder.mkdir(parents=True)
        request = compose_request(
            template,
            case=case,
            view=view,
            pose=planes["views"][view],
            sources=sources,
            model=prepared / "model.json",
            scene=prepared / "scene-ct_mr.json",
            start_s=start_s,
            output=folder / "scanner",
            materials=pins["materials"],
            roles=pins["roles"],
            device=device,
            tag=tag,
            phase_duration_s=clock,
        )
        (folder / "request.json").write_text(json.dumps(request, indent=2) + "\n")
        requests[view] = request
    audits.extend(
        recorder.step(
            f"coverage_{view}",
            lambda v=view: steps.coverage_audit(output / "acquisition" / v / "request.json"),
        )
        for view in VIEWS
    )
    (output / "coverage-audit.json").write_text(json.dumps(audits, indent=1) + "\n")
    document["coverage"] = audits
    steps.require_coverage(audits)
    for view in VIEWS:
        folder = output / "acquisition" / view

        def scan(v=view, f=folder):
            code, _ = run_logged(scan_command(f, scan_workers), output / "logs" / f"scan-{v}.log")
            if code != 0:
                tail = (output / "logs" / f"scan-{v}.log").read_text()[-20000:]
                error = chain_report.last_error(tail) or {}
                raise RuntimeError(f"scanner {v} {chain_report.exit_name(code)}: {error}")

        recorder.step(f"scanner_{view}", scan)
    cine_times = np.load(
        output / "acquisition" / "a4c" / "scanner" / "a4c" / "cine.npz", allow_pickle=False
    )["phase_times_s"].tolist()
    volumes = recorder.step(
        "volumes",
        lambda: steps.volumes(sources, pins["roles"], cine_times, beat=beat, period_s=period_s),
    )
    (output / "volumes-4chamber.json").write_text(json.dumps(volumes, indent=1) + "\n")
    document["volumes"] = volumes
    qualification = recorder.step(
        "qualify",
        lambda: qualify.qualify(
            output,
            case,
            requests,
            contract=contract,
            readback=readback,
            start_s=start_s,
            sources=sources,
            run_dir=p["beat_run"],
            compositor=compositor,
            fit_content=fit_equal,
            beat=beat,
            count=count,
            period_s=period_s,
            chest=chest,
        ),
    )
    document["qualification"] = {
        "status": qualification["status"],
        "non_passing": qualification["non_passing"],
        "not_applicable": qualification.get("not_applicable"),
        "rows": qualification.get("rows"),
        "file": str(output / "media" / "qualification.json"),
    }
    document["arterial_layer"] = {
        view: {
            "fat_pixels_20_phases": qualification["views"][view]["evidence"].get("fat_pixels"),
            "registered_artery_pixels_20_phases": qualification["views"][view]["evidence"].get(
                "registered_artery_pixels"
            ),
            "previews": qualification["views"][view]["evidence"].get("previews"),
        }
        for view in VIEWS
    }
    chain = read(p["chain"]) if p["chain"].is_file() else {"case": case, "stages": []}
    caption = qualify.caption_draft(chain, document, output)
    (output / "caption-draft.md").write_text(caption)
    document["caption_draft"] = steps.identity(output / "caption-draft.md")
    if qualification["status"] != qualify.QUALIFIED:
        first = qualification["non_passing"][0]
        raise ImagingRefusal(
            "qualification",
            f"{first['name']} {first['status']}: {first['detail']}",
            qualification["non_passing"],
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    runner = commands.add_parser("run", help="the imaging stage of one heart")
    runner.add_argument("--chain-dir", type=Path, required=True)
    runner.add_argument("--output", type=Path)
    runner.add_argument("--device", default="cuda:0")
    runner.add_argument("--beat", type=int, default=1, help="the beat the stage reads (default 1)")
    runner.add_argument("--beats", type=int, default=1, help="beats the run made (default 1)")
    runner.add_argument(
        "--cycle-length-s", type=float, default=cycle.DEFAULT_CYCLE_S, help="default 0.8 s"
    )
    runner.add_argument(
        "--chest",
        required=True,
        help="the registered chest (chest_assets.json) the heart is fitted in",
    )
    runner.add_argument(
        "--scan-workers",
        type=int,
        default=SCAN_WORKERS,
        metavar="N",
        help="processes that measure the scene checks of one cine in the scanner step, each with "
        f"its own scene on the card (default {SCAN_WORKERS}; 1 = serial, less card memory); "
        "recorded in imaging.json",
    )
    publisher = commands.add_parser("publish", help="publish a stage (explicit, after review)")
    publisher.add_argument("--imaging-dir", type=Path, required=True)
    publisher.add_argument("--viewing", type=Path, required=True, help="the gallery scope folder")
    publisher.add_argument("--name", required=True)
    publisher.add_argument(
        "--caption", type=Path, help="reviewed caption text (default: the draft)"
    )
    display = commands.add_parser(
        "display-media",
        help="make the movies of a stage again from its stored k-space, zero filled",
    )
    display.add_argument("--imaging-dir", type=Path, required=True)
    display.add_argument("--output", type=Path, required=True, help="a new folder")
    display.add_argument("--zero-fill", type=int, default=2, help="display factor, 1 to 4")
    args = parser.parse_args(argv)
    if args.command == "display-media":
        from .cohort_imaging_display import remake

        print(remake(args.imaging_dir, args.output, args.zero_fill, say=print))
        return 0
    if args.command == "publish":
        from .cohort_imaging_qualify import publish

        print(publish(args.imaging_dir, args.viewing, args.name, caption_path=args.caption))
        return 0
    try:
        document = run(
            args.chain_dir,
            args.output,
            args.device,
            say=lambda *a: print(*a, flush=True),
            beat=cycle.declared_beat(args.beat, args.beats),
            count=args.beats,
            period_s=cycle.validate(args.cycle_length_s),
            chest=args.chest,
            scan_workers=args.scan_workers,
        )
    except ImagingRefusal as refusal:
        print(f"imaging refused: {refusal}", flush=True)
        return 3
    print(f"imaging: {document['qualification']['status']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
