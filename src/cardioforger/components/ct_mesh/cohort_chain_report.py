"""Verdicts and key numbers of the stages of ``cohort_chain``, read from the records the stages
already write.

Nothing here defines a gate, limit or tolerance: a verdict is a stage's own (its exit status, its
refusing gate, the pass flag of its record, the flags of the beat realism report) and every number
is copied with its name. A value the record does not hold is ``None`` (unknown, never a pass).
The functions take paths of finished stage outputs and return plain dictionaries, so the receipts
and ``chain.json`` carry what the hand reports of the CT hearts carried.
"""

from __future__ import annotations

import json
import re
import signal
from collections import Counter
from pathlib import Path

from cardioforger.core.hashing import file_sha256


def dig(record, *path, default=None):
    """``record[a][b]...`` or ``default`` when any step is missing."""
    for key in path:
        try:
            record = record[key]
        except (KeyError, IndexError, TypeError):
            return default
    return record


def load(path):
    path = Path(path)
    return json.loads(path.read_text()) if path.is_file() else None


# ---------------------------------------------------------------------------- exit and log


def exit_name(code):
    """Name of a child's exit status: a negative status (Popen) and 128 + n (a shell wrapper)
    are signals; 137 is SIGKILL, what the memory cap does."""
    if code is None:
        return None
    if code < 0 or code > 128:
        number = -code if code < 0 else code - 128
        try:
            return f"{signal.Signals(number).name} (exit {128 + number})"
        except ValueError:
            return f"signal {number} (exit {128 + number})"
    return f"exit {code}"


def killed(code):
    return code is not None and (code < 0 or code > 128)


ERROR_LINE = re.compile(
    r"^(?:[\w.]+\.)?(\w*(?:Error|Exception|Refusal|Warning|Missing))\b:?\s*(.*)$"
)


def last_error(log_text, limit=400):
    """The last exception of a log: ``{"name", "message"}`` from the last ``Name: message`` line
    whose name ends in Error, Exception, Refusal or Missing (a traceback's final line), else
    ``None``."""
    found = None
    for line in log_text.splitlines():
        match = ERROR_LINE.match(line.strip())
        if match and not match.group(1).endswith("Warning"):
            found = {"name": match.group(1), "message": match.group(2)[:limit]}
    return found


# ---------------------------------------------------------------------------- fit


def fit_numbers(fit_folder):
    """The fit folder as ``cohort_batch.fit_status`` reads it plus the stage's resources."""
    from .cohort_batch import fit_status

    status = fit_status(fit_folder)
    resources = load(Path(fit_folder) / "fit" / "resources.json") or {}
    final = load(Path(fit_folder) / "final.json") or {}
    signature = (load(Path(fit_folder) / "fit" / "geometry.json") or {}).get("phase_signature")
    ratios = (signature or {}).get("ratios") or {}
    return {
        "phase_signature": {
            "status": (signature or {}).get("status", "not recorded"),
            "lv_over_lv_myocardium": ratios.get("lv_over_lv_myocardium"),
            "la_over_lv": ratios.get("la_over_lv"),
            "limits": (signature or {}).get("limits"),
        },
        "stage_status": status.get("stage_status"),
        "refused_gates": status.get("refused_gates"),
        "mesh_gates": status.get("mesh_gates"),
        "forward_p95_max_mm": final.get("fwd_p95_max"),
        "fit_attempts": final.get("fit_attempts"),
        "seconds": final.get("seconds"),
        "gpu_peak_alloc_gb": resources.get("gpu_peak_alloc_gb"),
    }


BUILD_GATES = (
    "stock_mesh_contract",
    "morph_boundary_clearance",
    "boundary_self_intersections",
    "nonadjacent_tetrahedron_overlaps",
)
"""The recipe's own refused-gate names (``raw_ct_geometry.stage_candidate``) that make the fitted
mesh unbuildable: the stock mesh contract (which holds the element floor, 4 degrees and mean ratio
0.04, and inverted cells), the repair's boundary clearance, boundary crossings and overlapping
tetrahedra. The stock fit checks, attachment patency and native-lumen windows stay report only."""


def buildability(fit_folder, case=None):
    """Whether a fitted mesh can be built, from the fit folder's own records.

    Refusing (``gates``): the recipe's refused gates in :data:`BUILD_GATES` (``fit/geometry.json``),
    and the heart stage's build-side checks that the repository's own functions run on the fit's
    ``mesh.npz`` (``av_connector.check_av_connectors``, ``valve_shells.check_valve_shells``,
    ``port_geometry.check_port_geometry``; their exceptions carry the gate and numbers). A record
    that cannot be read, or a check that crashes, is ``unknown`` and also refuses, by that name.
    Nothing here holds a threshold."""
    from . import av_connector, port_geometry, valve_shells

    folder = Path(fit_folder)
    gates, unknown, checks = {}, {}, {}
    geometry = load(folder / "fit" / "geometry.json")
    if not isinstance(geometry, dict) or geometry.get("status") not in ("verified", "withheld"):
        unknown["fit/geometry.json"] = "missing or invalid geometry status"
    else:
        refused = geometry.get("refused_gates") or {}
        gates.update({name: refused[name] for name in BUILD_GATES if name in refused})
    mesh = folder / "fit" / "mesh.npz"
    if not mesh.is_file():
        unknown["fit/mesh.npz"] = "record missing"
    elif dig(geometry, "fitted_mesh", "sha256") != file_sha256(mesh):
        unknown["fit/mesh.npz"] = "mesh differs from geometry receipt or has no recorded hash"
    else:
        functions = (
            ("av_connector", lambda: av_connector.check_av_connectors(str(mesh))),
            ("valve_shells", lambda: valve_shells.check_valve_shells(str(mesh), case)),
            ("port_geometry", lambda: port_geometry.check_port_geometry(str(mesh))),
        )
        for name, function in functions:
            try:
                record = function()
                checks[name] = {"status": "pass", "warning": bool(record.get("warning"))}
            except (
                av_connector.AVConnectorError,
                valve_shells.ValveShellError,
                port_geometry.PortGeometryError,
            ) as error:
                gates[error.gate] = error.numbers
                checks[name] = {"status": "refused", "gate": error.gate}
            except Exception as error:  # a check that cannot run is unknown, never a pass
                unknown[name] = f"{type(error).__name__}: {str(error)[:200]}"
                checks[name] = {"status": "unknown"}
    geometry = geometry if isinstance(geometry, dict) else {}
    measurements = geometry.get("geometry_measurements") or {}
    return {
        "verdict": "buildable" if not gates and not unknown else "refused",
        "geometry_status": geometry.get("status"),
        "report_only": sorted(set(geometry.get("refused_gates") or {}) - set(BUILD_GATES)),
        "gates": gates,
        "unknown": unknown,
        "checks": checks,
        "crossing_boundary_triangles": measurements.get("boundary_triangles_in_self_intersections"),
        "overlap_pairs": measurements.get("nonadjacent_tetrahedron_overlap_pairs"),
    }


def fit_verdict(record):
    """``(verdict, refusal)`` of the fit stage from its buildability record (``None``: no record):
    ``complete`` when buildable (a withheld recipe status with only report-only items stays
    complete, as before), else ``refused`` naming the gates and the unknown records."""
    if not record:
        return "failed", {"name": "NoBuildabilityRecord", "message": "buildable.json missing"}
    if record["verdict"] == "buildable":
        return "complete", None
    names = sorted(record.get("gates") or {}) + [f"unknown:{n}" for n in sorted(record["unknown"])]
    counts = [
        f"{record[key]} {label}"
        for key, label in (
            ("crossing_boundary_triangles", "boundary triangles in crossings"),
            ("overlap_pairs", "overlapping tetrahedron pairs"),
        )
        if record.get(key)
    ]
    return "refused", {
        "criterion": ", ".join(names),
        "message": "; ".join(counts) or None,
        "numbers": {
            "gates": record.get("gates"),
            "unknown": record.get("unknown"),
            "crossing_boundary_triangles": record.get("crossing_boundary_triangles"),
            "overlap_pairs": record.get("overlap_pairs"),
        },
    }


# ---------------------------------------------------------------------------- build


def build_warnings(rebuild):
    """Warnings of the build's heart stage and coronary choice, by name: ``{name: detail}``."""
    heart = dig(rebuild, "stages", "heart", default={}) or {}
    warnings = {}
    connectors = heart.get("av_connectors") or {}
    if connectors.get("warning"):
        warnings["av_connector_volume"] = {
            name: dig(connectors, name, "volume_ml") for name in ("mitral", "tricuspid")
        }
    ports = heart.get("port_geometry") or {}
    for index, text in enumerate(ports.get("warnings") or []):
        warnings[f"port_geometry_{index + 1}"] = text
    shells = heart.get("valve_shells") or {}
    for key in ("margin_warning", "clearance_warning", "shape_warning"):
        if shells.get(key):
            warnings[f"valve_shell_{key.split('_')[0]}"] = True
    return warnings


def chosen_outcome(selection):
    """The delivered outcome in ``coronary-selection.json``: that of the chosen seed and generator
    and, when the seat ladder ran (the record holds ``chosen_seat_rule``), of the chosen seat rule.
    Records without the key (every run before the ladder) have one outcome per seed."""
    if not selection:
        return {}
    candidates = [
        outcome
        for outcome in selection.get("outcomes", [])
        if outcome.get("seed") == selection.get("chosen_seed")
        and outcome.get("generator") == selection.get("chosen_generator")
    ]
    rule = selection.get("chosen_seat_rule")
    if rule is not None:
        candidates = [o for o in candidates if o.get("seat_rule") == rule] or candidates
    return candidates[0] if candidates else {}


def recorded_build_scale(selection):
    """The heart scale the delivered coronary tree of a build was screened at, as the build recorded
    it (``coronary-selection.json``: ``heart_scale`` of the chosen outcome's ``lift_outcome``, else
    of its ``prescreen_lift`` or ``native_clearance`` record), or ``None`` where it recorded none.

    A fact about the pack, for the record only: builds made before 6 December 2026 were screened at
    0.90. No stage takes its scale from it; every heart is fitted and imaged at 1.0
    (``anatomy.merged.HEART_SCALE``) and the screen stage judges its trees there."""
    outcome = chosen_outcome(selection)
    qa = outcome.get("qa") or {}
    for record in (
        dig(qa, "criteria", "lift_outcome"),
        dig(qa, "criteria", "native_clearance"),
        outcome.get("prescreen_lift"),
    ):
        scale = (record or {}).get("heart_scale")
        if scale is not None:
            return float(scale)
    return None


def exit_window(outcome):
    """Per side whether the ostial exit lies outside the generator's sinus window, with the position
    the seat package records (sector, azimuth from the center, height fraction)."""
    sides = ((outcome.get("qa") or {}).get("ostia") or {}).get("sides") or {}
    return {
        side: {
            "outside": row.get("exit_outside_the_generators_sinus_window"),
            "sector": row.get("sector"),
            "azimuth_from_centre_deg": row.get("azimuth_from_centre_deg"),
            "height_fraction": row.get("height_fraction"),
        }
        for side, row in sides.items()
    }


def registry_seat_rule(registry):
    """The seat rule the arterial tree of a vessel registry was delivered with. Only a rule other
    than the default is written there (``coronary_chain``), so ``None`` means the default."""
    meshes = (registry or {}).get("meshes") or [{}]
    return dig(meshes[0], "trees", "arterial", "seat_rule")


def coronary_numbers(selection, registry=None):
    """Generator, seed, relaxed level, seat rule, lift rule and the ostial passage per stem.

    The seat rule is the selection's ``chosen_seat_rule`` when the seat ladder ran; a heart with a
    pinned rule (748) has none there, and the rule is read from the vessel ``registry`` instead
    (``seat_rule_from``)."""
    outcome = chosen_outcome(selection)
    qa = outcome.get("qa") or {}
    lift = dig(qa, "criteria", "lift_outcome", default=None) or outcome.get("prescreen_lift") or {}
    passage = qa.get("ostial_passage") or {}
    trees = {
        name: {
            "length_inside_native_beyond_ostium_mm": row.get(
                "length_inside_native_beyond_ostium_mm"
            ),
            "samples_inside_native_beyond_ostium": row.get("samples_inside_native_beyond_ostium"),
            "min_centreline_distance_beyond_ostium_mm": row.get(
                "min_centreline_distance_beyond_ostium_mm"
            ),
        }
        for name, row in (passage.get("trees") or {}).items()
    }
    fallback = lift.get("fallback") or {}
    return {
        "generator": dig(selection, "chosen_generator") or dig(selection, "generator"),
        "seed": dig(selection, "chosen_seed"),
        "donor_case": outcome.get("donor_case"),
        "relaxed_level": dig(selection, "chosen_relax"),
        "seat_rule": dig(selection, "chosen_seat_rule") or registry_seat_rule(registry),
        "seat_rules_tried": dig(selection, "seat_rules"),
        "seat_rule_from": "selection"
        if dig(selection, "chosen_seat_rule")
        else "registry"
        if registry_seat_rule(registry)
        else None,
        "exit_window": exit_window(outcome),
        "sinus_connected": dig(selection, "chosen_sinus_connected"),
        "lift": {
            "status": lift.get("status"),
            "worst_clearance_mm": lift.get("worst_clearance_mm"),
            "rule": fallback.get("used_rule"),
            "local_repair_steps": lift.get("local_repair_steps"),
        },
        "build_recorded_heart_scale": recorded_build_scale(selection),
        "qa_pass": qa.get("pass"),
        "native_clearance_warnings": dig(qa, "criteria", "native_clearance", "warnings"),
        "criteria": {
            name: row.get("pass")
            for name, row in (qa.get("criteria") or {}).items()
            if isinstance(row, dict)
        },
        "ostial_passage": {"evaluated": passage.get("evaluated"), "trees": trees},
    }


def refusal_of_coronary(numbers):
    """Per seed what refused it, from the refused stage's numbers (``coronary-selection``)."""
    seeds = []
    for outcome in (numbers or {}).get("outcomes", []):
        row = {"seed": outcome.get("seed"), "generator": outcome.get("generator")}
        if outcome.get("seat_rule") is not None:
            row["seat_rule"] = outcome["seat_rule"]
        if outcome.get("refused"):
            row["refused"] = outcome["refused"]
        else:
            qa = outcome.get("qa") or {}
            row["qa_pass"] = qa.get("pass")
            row["failed_criteria"] = sorted(
                name
                for name, value in (qa.get("criteria") or {}).items()
                if isinstance(value, dict) and value.get("pass") is False
            )
            lift = outcome.get("prescreen_lift") or {}
            row["lift_status"] = lift.get("status")
            row["lift_worst_clearance_mm"] = lift.get("worst_clearance_mm")
            passage = (qa.get("ostial_passage") or {}).get("trees") or {}
            row["ostial_inside_native_mm"] = {
                name: value.get("length_inside_native_beyond_ostium_mm")
                for name, value in passage.items()
            }
        seeds.append(row)
    return seeds


def rebuild_record_verdict(case, build_dir):
    """``(verdict, refusal_or_error)`` of a build that left no ``batch.json`` (a hand driver): from
    ``rebuild.json``. ``complete`` needs no recorded error and the pad stage (the build's last) in
    its stages, and no failed check of the candidate contract; anything else is named, never a
    pass."""
    record = load(Path(build_dir) / str(case) / "rebuild" / "rebuild.json")
    if not record:
        return "failed", {"name": "NoRebuildRecord", "message": "rebuild.json cannot be read"}
    if record.get("error"):
        detail = record.get("error_detail") or {}
        return "failed", {
            "name": detail.get("type") or "RebuildError",
            "message": str(record["error"])[:600],
        }
    if "pad" not in (record.get("stages") or {}):
        return "failed", {"name": "PadNotReached", "message": "rebuild.json has no pad stage"}
    return _candidate_verdict(case, build_dir)


def build_numbers(case, build_dir):
    """Key numbers of the build of ``case`` from ``batch.json`` and the rebuild's records."""
    build_dir = Path(build_dir)
    batch = load(build_dir / "batch.json") or {}
    row = next((c for c in batch.get("cases", []) if str(c.get("case")) == str(case)), {})
    rebuild_dir = build_dir / str(case) / "rebuild"
    rebuild = load(rebuild_dir / "rebuild.json") or {}
    selection = load(rebuild_dir / "coronary" / "coronary-selection.json")
    gates = load(rebuild_dir / "fat" / "gates" / "gates.json") or {}
    chain = load(rebuild_dir / "fat" / "fat-chain.json") or {}
    pad_stage = dig(rebuild, "stages", "pad", default={}) or {}
    pipeline = next((rebuild_dir / "preparation").glob("*/pipeline.json"), None)
    pipeline = load(pipeline) if pipeline else {}
    pad_stats = dig(pad_stage, "pad_pair_gaps", "statistic", default={}) or {}
    stages = row.get("stages", {})
    pad = stages.get("pad", {})
    warnings = build_warnings(rebuild)
    registry = load(rebuild_dir / "coronary" / "trees" / "vessel-registry.json")
    coronary = coronary_numbers(selection, registry)
    ostial = dig(coronary, "ostial_passage", "trees", default={}) or {}
    for name, detail in (coronary.get("native_clearance_warnings") or {}).items():
        warnings[f"native_clearance_{name}"] = detail
    for side, window in (coronary.get("exit_window") or {}).items():
        if window.get("outside"):
            warnings[f"exit_outside_the_generators_sinus_window_{side}"] = {
                "height_fraction": window.get("height_fraction"),
                "azimuth_from_centre_deg": window.get("azimuth_from_centre_deg"),
                "sector": window.get("sector"),
            }
    for name, tree in ostial.items():
        inside = tree.get("length_inside_native_beyond_ostium_mm")
        if inside:
            warnings[f"ostial_passage_{name}"] = {"inside_native_mm": inside}
    return {
        "stage_wall_s": {name: s.get("wall_s") for name, s in stages.items()},
        "stage_peak_rss_mb": {name: s.get("peak_rss_mb") for name, s in stages.items()},
        "stub_pose": dig(rebuild, "stages", "heart", "stub_pose", "outcome"),
        "audit_device": dig(rebuild, "stages", "coronary", "screen_device"),
        "coronary": coronary,
        "fat": {
            "delivered_ml": dig(gates, "fat", "ml"),
            "tets": dig(gates, "fat", "tets"),
            "min_dihedral_deg": dig(gates, "fat", "min_dihedral"),
            "min_ratio": dig(gates, "fat", "min_ratio"),
            "negative_tets": dig(gates, "fat", "negative"),
            "method": chain.get("method"),
        },
        "pad": {
            "rule": dig(pipeline, "pad", "rule"),
            "contact_coverage": pad.get("contact_coverage"),
            "coverage_target": pad.get("coverage_target"),
            "pairs_above_4mm": pad_stats.get("pairs_above_4mm"),
            "pair_gap_limits_exceeded": dig(pad_stage, "pad_pair_gaps", "exceeded"),
            "candidate_contract": pad.get("candidate_contract"),
            "candidate_contract_failed": pad.get("candidate_contract_failed"),
        },
        "mesh": pad.get("mesh_size_with_pad"),
        "warnings": warnings,
        "identity": {
            key: dig(rebuild, "identity", key, "built")
            for key in ("heart", "fat", "assembled_mesh", "pad_mesh")
        },
        "rebuild_source": rebuild.get("source"),
    }


def _candidate_verdict(case, build_dir):
    """A successful child must leave the candidate contract and its matching summary.

    A known refusal stays a refusal even if its detailed diagnostic is incomplete.
    The later pad and reference checks intentionally remain unknown at this stage.
    """
    folder = Path(build_dir) / str(case) / "rebuild" / "preparation" / str(case)
    path = folder / "contract_candidate.json"

    def missing(reason):
        return "failed", {"name": "InvalidCandidateContract", "stage": "pad", "message": reason}

    try:
        pipeline = load(folder / "pipeline.json")
        candidate = load(path)
        record = pipeline["contract_candidate"]
        failed = record["failed"]
        if not isinstance(failed, list):
            return missing("expected an explicit list of failed checks")
        rows = candidate["checks"] if candidate else []
        checks = {row["name"]: row for row in rows}
        if not failed:
            expected = pipeline["pieces"]["pad"]["outputs"][path.name]
            if not checks or len(checks) != len(rows) or expected != file_sha256(path):
                return missing("missing, duplicate or changed candidate checks")
            counts = Counter(row["status"] for row in rows)
            unknown = {row["name"] for row in rows if row["status"] == "unknown"}
            if (
                set(counts) - {"pass", "unknown", "info"}
                or not counts["pass"]
                or dict(counts) != {k: v for k, v in record["counts"].items() if v}
                or record["counts"] != candidate["counts"]
                or set(record["unknown"]) != unknown
                or candidate["passed"] is not True
                or record["passed"] is not True
            ):
                return missing("candidate checks disagree with the recorded pass")
            return "complete", None
    except (AttributeError, KeyError, OSError, TypeError, ValueError) as error:
        return missing(f"unreadable or incomplete candidate evidence in {folder}: {error}")
    return "refused", {
        "stage": "pad",
        "criterion": ", ".join(failed),
        "message": "; ".join(f"{n}: {(checks.get(n) or {}).get('message')}"[:400] for n in failed),
        "numbers": {
            n: {
                "message": (checks.get(n) or {}).get("message"),
                "numbers": (checks.get(n) or {}).get("numbers"),
            }
            for n in failed
        },
        "candidate_counts": record.get("counts"),
        "candidate_unknown": record.get("unknown"),
    }


def build_verdict(case, build_dir):
    """``(verdict, refusal_or_error)`` of a finished build from ``batch.json``: a stage refusal
    is named by its stage and gate with its numbers (the coronary seeds summarized); a rebuild
    killed by a signal is a failure, named."""
    batch = load(Path(build_dir) / "batch.json") or {}
    row = next((c for c in batch.get("cases", []) if str(c.get("case")) == str(case)), None)
    if row is None:
        return "failed", {"name": "NoBatchRecord", "message": "batch.json holds no row"}
    stage = row.get("refusing_stage")
    if not stage and row.get("exit_code") == 0:
        return _candidate_verdict(case, build_dir)
    if not stage:
        return "failed", {
            "name": exit_name(row.get("exit_code")),
            "message": "rebuild ended without a refusal",
        }
    detail = (row.get("stages") or {}).get(stage, {}) or row.get("refusal", {})
    if killed(row.get("exit_code")):
        return "failed", {"name": exit_name(row["exit_code"]), "stage": stage}
    error = (load(row.get("rebuild_record") or "") or {}).get("error_detail") or {}
    if error and not error.get("gate"):  # an exception of the stage, not a named gate
        return "failed", {
            "stage": stage,
            "name": error.get("type"),
            "message": str(error.get("message"))[:600],
            "log": str(Path(build_dir) / str(case) / "rebuild.log"),
        }
    numbers = detail.get("numbers")
    if stage == "coronary" and isinstance(numbers, dict):
        numbers = {
            "seed_order": numbers.get("seed_order"),
            "seeds": refusal_of_coronary(numbers),
        }
    return "refused", {
        "stage": stage,
        "criterion": row.get("refusing_gate"),
        "message": str(detail.get("message"))[:600],
        "numbers": numbers,
    }


# ---------------------------------------------------------------------------- beat


def stage_records(run_dir):
    """The whole-model stage records of a run folder, in order: ``{name: record}``."""
    records = {}
    for path in sorted((Path(run_dir) / "stages").glob("[0-9][0-9]-*.json")):
        record = json.loads(path.read_text())
        records[record["stage"]] = record
    return records


def beat_verdict(run_dir, exit_code, log_tail=""):
    """``(verdict, refusal_or_error)`` of ``whole_model run``: complete at exit 0; a stage record
    with ``failed_check`` is a refusal named by that check; a stage that exited non-zero without
    one, or a run without stage records, is a failure named by the exception of the stage log."""
    if exit_code == 0:
        return "complete", None
    if killed(exit_code):
        return "failed", {"name": exit_name(exit_code)}
    records = stage_records(run_dir)
    for name, record in reversed(list(records.items())):
        if record.get("exit_code"):
            check = record.get("failed_check")
            if check:
                criterion = check.split(":", 1)[0].strip()
                return "refused", {"stage": name, "criterion": criterion, "message": check[:600]}
            log_dir = Path(run_dir)
            logs = sorted(log_dir.glob(f"{record['index']:02d}-{name}-*.log"))
            error = last_error(logs[-1].read_text()[-20000:]) if logs else None
            return "failed", {"stage": name, **(error or {"name": exit_name(record["exit_code"])})}
    error = last_error(log_tail)
    return "failed", {"stage": None, **(error or {"name": exit_name(exit_code)})}


def flag_rows(flags):
    """Flags of the realism report as ``{name, value, threshold}`` (a bare name keeps ``None``)."""
    rows = []
    for flag in flags or []:
        if isinstance(flag, dict):
            rows.append(
                {
                    "name": flag.get("flag"),
                    "value": flag.get("value"),
                    "threshold": flag.get("threshold"),
                }
            )
        else:
            rows.append({"name": flag, "value": None, "threshold": None})
    return rows


def reuse_numbers(run_dir):
    """What the preparation of a beat run took from earlier runs and what it computed: per piece
    whether it was reused (from where, and the seconds it took when computed), the preflight
    beat's status (computed, or waived for a settings-only variant, with the earlier run) and the
    seconds of each preparation stage and of the aortic wall calibration."""
    run_dir = Path(run_dir)
    path = next((run_dir / "preparation").glob("*/pipeline.json"), None)
    record = load(path) if path else {}
    stages = (record or {}).get("stages") or {}
    pieces = (record or {}).get("pieces") or {}
    wall = next((run_dir / "stiffened").glob("*/aortic-wall.json"), None)
    wall = load(wall) if wall else {}
    return {
        "pieces": {
            name: {
                "reused_from": entry.get("reused_from"),
                "seconds_when_computed": entry.get("seconds_when_computed"),
            }
            for name, entry in pieces.items()
            if isinstance(entry, dict) and "key" in entry
        },
        "case_file": {
            k: (pieces.get("case") or {}).get(k) for k in ("canonicalized_from", "arrays_sha256")
        },
        "preparation_stage_seconds": {
            name: dig(stage, "seconds") for name, stage in stages.items() if isinstance(stage, dict)
        },
        "preflight": {
            "status": dig(stages, "preflight", "status"),
            "waiver": {
                k: dig(record, "preflight_waiver", k)
                for k in ("verified", "baseline_run", "reasons")
            },
        },
        "aortic_wall": {
            "reused_from": dig(wall, "reused_calibration", "from"),
            "calibration_seconds": wall.get("calibration_seconds"),
        },
        "stages": stage_reuse_numbers(run_dir),
    }


def stage_reuse_numbers(run_dir):
    """What the sac, the valves and the coronary lift conversion of a beat run took from an earlier
    run: per stage the key, where it was taken from (``None``: computed here), the seconds it took
    when computed and, for a stage that computed although earlier runs were named, why each was
    not taken (``stage_reuse.summary``); the conversion of the lift preflight with its own key
    record. A stage without a record is absent: unknown, never reused."""
    from . import stage_reuse

    run_dir = Path(run_dir)
    found = {}
    sac = next(iter(sorted((run_dir / "sac").glob("*/stage-piece.json"))), None)
    for name, folder in (
        ("sac", sac.parent if sac else None),
        ("valve_calibre", run_dir / "valve-calibre"),
        ("valves", run_dir / "valves"),
    ):
        summary = stage_reuse.summary(folder) if folder else None
        if summary:
            found[name] = summary
    conversion = load(run_dir / "lift-preflight" / "conversion-key.json")
    if conversion:
        found["lift_conversion"] = {
            "key": dig(conversion, "key", "key"),
            "reused_from": conversion.get("reused_from"),
        }
    return found


def beat_of(report, number):
    """The report of beat ``number`` (counted from 1) of a ``beat-realism.json`` document, else
    ``{}``: a beat that was not reported is unknown, never another beat's numbers."""
    return next((b for b in (report or {}).get("beats") or [] if b.get("beat") == number), {})


def per_beat_numbers(health, realism):
    """One row per complete beat: the solver health of the whole-model record, the volumes and
    pressures of the realism report and the periodicity step (the left ventricular volume from the
    last frame of the beat to its first, mL and share of the beat's stroke volume)."""
    rows = []
    for name in sorted(health or {}, key=lambda n: int(n[4:])):
        number = int(name[4:])
        row, found = health[name], beat_of(realism, number)
        lv = (found.get("ventricles") or {}).get("LV") or {}
        rv = (found.get("ventricles") or {}).get("RV") or {}
        pressures = found.get("pressures_mmhg") or {}
        rows.append(
            {
                "beat": number,
                "steps": row.get("steps"),
                "retries": row.get("retries"),
                "half_step_retries": row.get("half_step_retries"),
                "min_det_f": row.get("min_jacobian"),
                "sac_crossed_area_fraction_max": dig(row, "sac", "crossed_area_fraction_max"),
                "lv_edv_ml": lv.get("edv_ml"),
                "lv_esv_ml": lv.get("esv_ml"),
                "lv_stroke_volume_ml": lv.get("stroke_volume_ml"),
                "lv_ejection_fraction": lv.get("ejection_fraction"),
                "rv_stroke_volume_ml": rv.get("stroke_volume_ml"),
                "lv_peak_mmhg": pressures.get("lv_peak"),
                "rv_peak_mmhg": pressures.get("rv_peak"),
                "left_atrial_peak_mmhg": dig(found, "atria", "left_atrial_pressure_peak_mmhg"),
                "periodicity": found.get("periodicity"),
                "flags": [f.get("flag") for f in found.get("flags") or []],
            }
        )
    return rows


def beat_numbers(run_dir, beat=None):
    """Preparation checks, preflight, aortic wall, sac, valve closure, the numbers of beat
    ``beat`` (default the last beat run), one row per beat and the realism report of that beat."""
    run_dir = Path(run_dir)
    records = stage_records(run_dir)
    preparation = records.get("preparation", {})
    pipeline = next((run_dir / "preparation").glob("*/pipeline.json"), None)
    pipeline = load(pipeline) if pipeline else {}
    wall = (records.get("aortic_wall") or {}).get("checks") or {}
    sac = (records.get("sac") or {}).get("checks") or {}
    beats = (records.get("beats") or {}).get("checks") or {}
    number = beat or max((int(n[4:]) for n in beats), default=1)
    beat1 = beats.get(f"beat{number}") or {}  # the declared beat's own solver health
    closure = dig(load(run_dir / "valves" / "ct-valves.json"), "closure", default={}) or {}
    realism = load(run_dir / "full-beat" / "beat-realism.json") or {}
    last = beat_of(realism, number)
    ventricles = last.get("ventricles") or {}
    filling = last.get("filling") or {}
    lift_preflight = load(run_dir / "lift-preflight" / "preflight.json")
    return {
        "stage_wall_s": {n: r.get("wall_seconds") for n, r in records.items()},
        "coronary_lift_preflight": None
        if not lift_preflight
        else {
            k: lift_preflight.get(k)
            for k in (
                "pass",
                "status",
                "worst_segment",
                "worst_clearance_mm",
                "failing_segments",
                "local_repair_steps",
                "heart_scale",
            )
        }
        | {
            "crossings": ((lift_preflight.get("fallback") or {}).get("replaced_verdict") or {}).get(
                "crossings"
            )
        },
        "preparation": {
            "contract": dig(preparation, "checks", "contract"),
            "launch_gate_allowed": dig(preparation, "checks", "launch_gate", "allowed"),
            "launch_gate_reasons": dig(preparation, "checks", "launch_gate", "reasons"),
        },
        "preflight": {
            key: dig(pipeline, "preflight", key)
            for key in (
                "passed",
                "steps",
                "reached_target",
                "minimum_jacobian_min",
                "max_solver_retry_count",
                "half_step_retried_steps",
                "half_step_retried_steps_s",
                "invalid_deformation_cells_last",
            )
        },
        "aortic_wall": {
            "factor": wall.get("factor"),
            "target_compliance_ml_per_mmhg": wall.get("target_wall_compliance_ml_per_mmhg"),
            "measured_compliance_ml_per_mmhg": wall.get("measured_wall_compliance_ml_per_mmhg"),
        },
        "sac": {
            "checks": sac.get("checks"),
            "minimum_faced_gap_mm": sac.get("minimum_faced_gap_mm"),
        },
        "valve_closure": {
            "status": closure.get("status"),
            "valves": {
                name: {
                    "status": row.get("status"),
                    "gap_mm2_median_settled": row.get("gap_mm2_median_settled"),
                    "warn_above_mm2": row.get("warn_above_mm2"),
                    "refuse_above_mm2": row.get("refuse_above_mm2"),
                }
                for name, row in (closure.get("valves") or {}).items()
            },
        },
        "cycle_length_s": realism.get("period_s"),
        "declared_beat": number,
        "beats": per_beat_numbers(beats, realism),
        "beat": {
            "steps": beat1.get("steps"),
            "retries": beat1.get("retries"),
            "half_step_retries": beat1.get("half_step_retries"),
            "half_step_retries_s": beat1.get("half_step_retries_s"),
            "invalid_cells_max": beat1.get("invalid_cells_max"),
            "max_residual": beat1.get("max_residual"),
            "min_det_f": beat1.get("min_jacobian"),
            "sac_crossed_area_fraction_max": dig(beat1, "sac", "crossed_area_fraction_max"),
            "sac_crossed_depth_mm_max": dig(beat1, "sac", "crossed_depth_mm_max"),
            "sac_crossed_split": dig(beat1, "sac", "crossed_split"),
            "step_wall_s": beat1.get("step_wall_s"),
        },
        "volumes_ml": {
            side: {
                key: dig(ventricles, side, key)
                for key in ("edv_ml", "esv_ml", "stroke_volume_ml", "ejection_fraction")
            }
            for side in ("LV", "RV")
        },
        "stroke_volume_difference": ventricles.get("stroke_volume_difference"),
        "atria_ml": {
            side: {key: dig(last, "atria", side, key) for key in ("max_volume_ml", "min_volume_ml")}
            for side in ("LA", "RA")
        },
        "left_atrial_pressure_peak_mmhg": dig(last, "atria", "left_atrial_pressure_peak_mmhg"),
        "pressures_mmhg": last.get("pressures_mmhg"),
        "regurgitant_fraction": {
            name: dig(row, "regurgitant_fraction")
            for name, row in (last.get("valves") or {}).items()
        },
        "e_over_a": {name: dig(filling, name, "e_over_a") for name in ("mitral", "tricuspid")},
        "reference_lv_cavity_over_wall": dig(last, "reference_state", "lv_cavity_over_wall"),
        # False: no report of this beat (it failed, report only), so ``realism_flags`` is empty
        # because nothing was read, not because the beat is clean
        "realism_report_found": bool(last),
        "realism_flags": flag_rows(last.get("flags")),
        "realism_thresholds": realism.get("thresholds"),
        "reuse": reuse_numbers(run_dir),
    }


def min_det_f_label(full_beat, output=None):
    """Cell and label of the minimum of det F relative to the first exported frame, at the step
    where the solver's own minimum is reported (``metrics.json`` ``minimum_jacobian``); the label
    of the cell is what the hand reports named ("2001" and so on). Reads one frame of the record."""
    import numpy as np

    from cardioforger.core.beat_record import BeatRecord

    full_beat = Path(full_beat)
    steps = json.loads((full_beat / "metrics.json").read_text())["steps"]
    values = np.array([s["minimum_jacobian"] for s in steps])
    k = int(values.argmin())
    record = BeatRecord.open(full_beat)
    cells = np.asarray(record.static.mesh["cells"])
    labels = np.asarray(record.static.mesh["cell_labels"])

    def edges(position):
        return np.stack([position[cells[:, i]] - position[cells[:, 0]] for i in (1, 2, 3)], -1)

    reference = record.frame(0).position.astype(np.float64)
    frame = record.frame(record.step_index(float(steps[k]["time_s"]), tolerance_s=1.5e-3))
    determinant = np.linalg.det(
        edges(frame.position.astype(np.float64)) @ np.linalg.inv(edges(reference))
    )
    cell = int(determinant.argmin())
    result = {
        "reported_min_det_f": float(values[k]),
        "step": k,
        "time_s": float(steps[k]["time_s"]),
        "recomputed_min_vs_first_frame": float(determinant.min()),
        "cell": cell,
        "label": int(labels[cell]),
        "cells_below_0.5": int((determinant < 0.5).sum()),
    }
    if output:
        Path(output).write_text(json.dumps(result, indent=1) + "\n")
    return result


# ---------------------------------------------------------------------------- replay and screen


def replay_numbers(report):
    """Shares and maxima of the replay block of ``beat-realism.json`` (the replay screen)."""
    replay = (report or {}).get("replay") or {}
    blood = replay.get("blood") or {}
    return {
        "complete": replay.get("complete"),
        "frames": replay.get("frames"),
        "speed_judged_on": replay.get("speed_judged_on"),
        "max_speed_m_s": blood.get("max_speed_m_s"),
        "max_speed_time_ms": blood.get("max_speed_time_ms"),
        "max_speed_after_start_m_s": blood.get("max_speed_after_start_m_s"),
        "max_speed_after_start_time_ms": blood.get("max_speed_after_start_time_ms"),
        "frame_share_above_m_s": blood.get("frame_share_above_m_s"),
        "port_passage_warnings": replay.get("port_passage_warnings"),
        "port_passage_report": replay.get("port_passage_report"),
        "port_prescribed_peak_speed_m_s": replay.get("port_prescribed_peak_speed_m_s"),
        "largest_port_flux_error": replay.get("largest_port_flux_error"),
        "flags": flag_rows(replay.get("flags")),
    }


WAIVERS = Path(__file__).parent / "configs" / "cohort-owner-waivers.json"
# The two kinds of warning of ``port_passage_report`` (a waiver names the one it covers): the text
# of the warning is what the replay screen's flag carries.
PASSAGE_WARNING_KINDS = {
    "peak_speed": "prescribed profile peak",
    "passage": "passage narrows",
}
PASSAGE_WARNING = re.compile(
    r"^port ([\w:]+): (" + "|".join(map(re.escape, PASSAGE_WARNING_KINDS.values())) + r")\b"
)
WITHIN_DECIDED = "within_decided_value"
ABOVE_DECIDED = "waived_above_decided_value"
DECIDED_UNKNOWN = "waived_value_unknown"


def passage_warning(text):
    """``(port, kind)`` of one port-passage warning text, ``None`` when it is neither kind."""
    match = PASSAGE_WARNING.match(str(text))
    if not match:
        return None
    kind = next(k for k, phrase in PASSAGE_WARNING_KINDS.items() if phrase == match.group(2))
    return match.group(1), kind


def load_waivers(path=None):
    """The owner's waivers (``configs/cohort-owner-waivers.json``); none when the file is absent.
    A waiver of a port-passage warning must name the kind of warning it covers (``scope``
    ``warning_kind``); a waiver of a peak speed must carry the speed decided at
    (``value_at_decision.prescribed_peak_speed_m_s``): anything else is an error, not a waiver
    that covers more than was decided."""
    document = load(path or WAIVERS) or {}
    waivers = list(document.get("waivers") or [])
    for waiver in waivers:
        scope = waiver.get("scope") or {}
        if waiver["check"] != "replay_port_passage_warning":
            continue
        if scope.get("warning_kind") not in PASSAGE_WARNING_KINDS:
            raise ValueError(
                f"waiver {waiver['case']} {waiver['check']}: scope.warning_kind must be one of "
                f"{sorted(PASSAGE_WARNING_KINDS)}, not {scope.get('warning_kind')!r}"
            )
        if scope["warning_kind"] == "peak_speed" and not isinstance(
            (waiver.get("value_at_decision") or {}).get("prescribed_peak_speed_m_s"), int | float
        ):
            raise ValueError(
                f"waiver {waiver['case']} {waiver['check']}: the decided prescribed peak speed "
                "is missing"
            )
    return waivers


def waiver_for(flag, case, stage, waivers):
    """The waiver that covers ``flag`` exactly, else ``None``: same case, stage and check name and,
    when the waiver has a ``scope`` port and warning kind, every warning of the flag is of that
    kind at that port (a warning of another port or kind, or one that reads as neither, is not
    covered)."""
    name = flag["flag"] if isinstance(flag, dict) else flag
    values = flag.get("value") if isinstance(flag, dict) else None
    warnings = [passage_warning(text) for text in (values if isinstance(values, list) else [])]
    for waiver in waivers:
        if (waiver["case"], waiver["stage"], waiver["check"]) != (str(case), stage, name):
            continue
        scope = waiver.get("scope") or {}
        wanted = (scope.get("port"), scope.get("warning_kind"))
        if all(w is None for w in wanted):
            return waiver
        if warnings and all(
            w is not None and (wanted[0] in (None, w[0])) and (wanted[1] in (None, w[1]))
            for w in warnings
        ):
            return waiver
    return None


def decided_value_check(waiver, replay):
    """``(status, measured)`` of a waived port-passage peak speed against the speed the owner
    decided at: ``measured`` is this run's exact prescribed profile peak at the waiver's port
    (``None`` when the replay's report does not hold it: unknown, never within). ``status`` is
    ``within_decided_value`` (the measured speed, rounded to the figures the decision was stated in,
    is not above the decided one), ``waived_above_decided_value`` or ``waived_value_unknown``. A
    waiver without a decided speed has no check (``None``). The waiver covers the flag in every
    case; this only names what was measured."""
    scope = waiver.get("scope") or {}
    decided = (waiver.get("value_at_decision") or {}).get("prescribed_peak_speed_m_s")
    if scope.get("warning_kind") != "peak_speed" or decided is None:
        return None, None
    peaks = (replay or {}).get("port_prescribed_peak_speed_m_s") or {}
    measured = peaks.get(scope.get("port"))
    if measured is None:
        return DECIDED_UNKNOWN, None
    places = len(repr(float(decided)).partition(".")[2].rstrip("0"))
    return (ABOVE_DECIDED if round(measured, places) > decided else WITHIN_DECIDED), measured


def waived_entry(flag, waiver, replay):
    """The record of one waived flag: the stage's own flag and value, the owner's decision, the
    value decided at and the value measured in this run, with a named label when the measured value
    is above the decided one (or unknown)."""
    status, measured = decided_value_check(waiver, replay)
    label = f"accepted by the owner {waiver['decided']}"
    decided = (waiver.get("value_at_decision") or {}).get("prescribed_peak_speed_m_s")
    if status == WITHIN_DECIDED:
        label += f"; measured {measured:.3f} m/s, decided at {decided:g} m/s"
    elif status == ABOVE_DECIDED:
        label += f"; {ABOVE_DECIDED}: measured {measured:.3f} m/s, decided at {decided:g} m/s"
    elif status == DECIDED_UNKNOWN:
        label += (
            f"; {DECIDED_UNKNOWN}: no measured peak speed in the record, decided at {decided:g} m/s"
        )
    return {
        "check": flag["flag"] if isinstance(flag, dict) else flag,
        "scope": waiver.get("scope"),
        "value": flag.get("value") if isinstance(flag, dict) else None,
        "threshold": flag.get("threshold") if isinstance(flag, dict) else None,
        "decided": waiver["decided"],
        "reason": waiver["reason"],
        "value_at_decision": waiver.get("value_at_decision"),
        "measured_value": (None if status is None else {"prescribed_peak_speed_m_s": measured}),
        "decided_value_check": status,
        "label": label,
    }


def replay_screen_outcome(report, case=None, waivers=()):
    """``(verdict, problem, waived)`` of the replay screen: as :func:`replay_screen_verdict`, except
    that a refusal whose every flag is covered by a waiver is ``complete`` and lists the flags in
    ``waived`` with the waiver, the value decided at and the measured value of this run
    (:func:`waived_entry`). One uncovered flag, or any other port, kind or case, refuses exactly as
    before, with all flags."""
    replay = (report or {}).get("replay")
    if not replay or not replay.get("complete"):
        return (
            "failed",
            {"name": "ReplayIncomplete", "message": "no complete replay block"},
            [],
        )
    flags = replay.get("flags") or []
    if not flags:
        return "complete", None, []
    covering = [waiver_for(flag, case, "replay_screen", waivers) for flag in flags]
    if all(covering):
        waived = [
            waived_entry(flag, waiver, replay) for flag, waiver in zip(flags, covering, strict=True)
        ]
        return "complete", None, waived
    names = [f["flag"] if isinstance(f, dict) else f for f in flags]
    return "refused", {"criterion": ", ".join(names), "numbers": flag_rows(flags)}, []


def replay_screen_verdict(report):
    """The replay screen without waivers: the realism report's replay block must be complete and
    raise no replay flag (the limits are the report's own); a flag is a refusal named by the
    flag."""
    verdict, problem, _ = replay_screen_outcome(report)
    return verdict, problem


def lift_numbers(model_path):
    """The imaging fit's coronary lift: the rule used, the tries before it (the fallback chain
    of smoothing sigmas) and the lift distances, from the fitted model's composition summary."""
    model = load(model_path) or {}
    lift = dig(model, "pericardium", "composition_summary", "coronary_lift", default=None)
    if not lift:
        return None
    fallback = lift.get("fallback") or {}
    return {
        "rule": lift.get("rule"),
        "used_rule": fallback.get("used_rule"),
        "tries": [
            {k: t.get(k) for k in ("field_sigma_mm", "status", "worst_wall_clearance_mm")}
            for t in fallback.get("tries", [])
        ],
        "lift_mm": lift.get("lift_mm"),
        "calibre_adaptation": lift.get("calibre_adaptation"),
    }


def screen_numbers(screen, model_path=None):
    """Samples, clearances and the rule of the coronary beat-frame screen record."""
    record = (screen or {}).get("screen") or {}
    trees = record.get("tree_checks") or {}
    return {
        "pass": record.get("pass"),
        "rule": record.get("rule"),
        "fit_exit": record.get("fit_exit"),
        "samples_inside_native_beyond_ostium": {
            name: row.get("samples_inside_native_beyond_ostium") for name, row in trees.items()
        },
        "min_clearance_beyond_ostium_mm": {
            name: row.get("min_clearance_beyond_ostium_mm") for name, row in trees.items()
        },
        "clearing_iterations": record.get("clearing_iterations"),
        "clearing_final_worst_deficit_mm": record.get("clearing_final_worst_deficit_mm"),
        "takeoffs": dig(screen, "conversion", "takeoffs"),
        "lift": lift_numbers(model_path) if model_path else None,
        "fit_refusal": record.get("fit_refusal"),
    }


def screen_verdict(screen):
    if not screen or "pass" not in screen:
        return "failed", {"name": "NoScreenRecord", "message": "screen.json missing or incomplete"}
    if screen["pass"]:
        return "complete", None
    record = screen.get("screen") or {}
    refusal = record.get("fit_refusal")
    if refusal and not killed(record.get("fit_exit")):
        return "refused", {"criterion": "fit_refused", "numbers": refusal}
    if killed(record.get("fit_exit")) or not record.get("tree_checks"):
        # a fit that was killed, or that left neither a model nor a refusal of its own, is a
        # failure; a screen with no tree checked has nothing to refuse by
        was_killed = killed(record.get("fit_exit"))
        return "failed", {
            "name": exit_name(record["fit_exit"]) if was_killed else "NoTreeChecks",
            "message": "the fit of the screen was killed"
            if was_killed
            else "the fit of the screen left no model and no refusal, or no tree was checked",
            "numbers": refusal or None,
        }
    trees = record.get("tree_checks") or {}
    inside = {
        name: row.get("samples_inside_native_beyond_ostium")
        for name, row in trees.items()
        if row.get("samples_inside_native_beyond_ostium")
    }
    return "refused", {"criterion": "samples_inside_native_beyond_ostium", "numbers": inside}
