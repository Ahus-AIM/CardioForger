"""Qualification, movies, caption draft and publication of the cohort MR cines."""

from __future__ import annotations

import json
import shutil
from datetime import UTC, datetime
from html import escape
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.scene import circuits, heart_envelope

from . import cohort_registry as reg
from .cohort_imaging_steps import ImagingRefusal, identity, read, same_path

CONFIGS = Path(__file__).parent / "configs"
CONTRACT = CONFIGS / "mr-cine-contract-v1.json"
QUALIFIED = "qualified_source_bound_20_phase_realism_and_simulated_anatomy"
PROTOCOL_DIFFERENCES = {"plane", "start_time_s", "provenance", "pulmonary", "off_resonance"}
PIXEL_CENTRE_TOLERANCE_M = 5e-8
VIEWS = ("a4c", "a2c")


class Unreadable(RuntimeError):
    """An asset a check needs cannot be read: the check is ``unknown``, never a pass."""


class NotApplicable(RuntimeError):
    """A check that does not exist for this heart (a registry heart has no screen fit to compare
    with): the row says so and its reason. It is neither a pass nor a failure."""


NOT_APPLICABLE = "not_applicable"


class Checks:
    """Named checks of one view: ``run(name, function)`` records pass, fail, unknown or, for a check
    that does not exist for the heart, not applicable with its reason."""

    def __init__(self):
        self.rows = []

    def run(self, name, function):
        try:
            detail = function()
            row = {"name": name, "status": "pass", "detail": detail}
        except NotApplicable as error:
            row = {"name": name, "status": NOT_APPLICABLE, "detail": str(error)}
        except Unreadable as error:
            row = {"name": name, "status": "unknown", "detail": str(error)}
        except (FileNotFoundError, OSError) as error:
            row = {"name": name, "status": "unknown", "detail": f"{type(error).__name__}: {error}"}
        except Exception as error:  # an assertion or a mismatch of the contract
            row = {"name": name, "status": "fail", "detail": f"{type(error).__name__}: {error}"}
        self.rows.append(row)
        return row["status"] == "pass"

    def status(self):
        states = {r["status"] for r in self.rows} - {NOT_APPLICABLE}
        return "fail" if "fail" in states else "unknown" if "unknown" in states else "pass"


def same(actual, expected, what):
    if actual != expected:
        raise AssertionError(f"{what} differs from the contract")
    return None


def chest_contract(chest, view, contract):
    """What the cine of ``view`` must carry for the chest it was fitted in: the role-assignment and
    MR-material hashes and the accepted overlay identities. The registry's default chest keeps
    the pinned contract of the accepted 375 cines; any other chest compares with its own registered
    imaging contract and its registered overlay, and a chest
    without such a record fails by name (``AssertionError``, shown in the three rows needing it)."""
    from cardioforger.anatomy import chest_registry

    default = chest_registry.default_name()
    chest_registry.entry(chest)  # a named, registered chest; None is ChestNotNamed
    if chest == default:
        pinned = contract["views"][view]
        return {
            "chest": default,
            "role_assignment_sha256": pinned["role_assignment_sha256"],
            "mr_materials_sha256": pinned["mr_materials_sha256"],
            "overlays": contract["accepted_chest_overlay_sha256"],
        }
    record = chest_registry.imaging_contract(chest)
    if record is None:
        raise AssertionError(f"chest {chest} has no registered imaging contract")
    return {
        "chest": chest,
        "role_assignment_sha256": record["role_assignment_sha256"],
        "mr_materials_sha256": record["mr_materials_sha256"],
        "overlays": {f"registered_overlay_of_{chest}": chest_registry.overlay_identity(chest)},
    }


def extract_contract(metadata_paths):
    """The contract of accepted cines from their scanner ``metadata.json`` (``{view: path}``): what
    ``configs/mr-cine-contract-v1.json`` was made from (the 375 beat-5 cines)."""
    contract = {
        "schema": "mr-cine-contract-v1",
        "note": "Contract of the accepted 375 beat-5 default-settings MR cines (A4C and A2C), the "
        "acquisition and material contract that every cohort cine keeps; extracted from their "
        "scanner metadata.json by cohort_imaging_qualify.extract_contract, not hand-written.",
        "views": {},
        "source_metadata": {},
    }
    for view, path in metadata_paths.items():
        m = read(path)
        contract["source_metadata"][view] = {"path": str(path), "sha256": file_sha256(path)}
        effects = m["k_space"]["realism"]
        active = {k: x for k, x in effects.items() if k != "b0_map"}
        chest = dict(active["chest_interior"])
        overlay = chest.pop("overlay_sha256")
        chest.pop("directory", None)
        active["chest_interior"] = chest
        contract["views"][view] = {
            "renderer": m["renderer"],
            "modality": m["modality"],
            "sequence": m["sequence"],
            "role_assignment_sha256": m["config_hashes"]["role_assignment_sha256"],
            "mr_materials_sha256": m["config_hashes"]["mr_materials_sha256"],
            "protocol": {k: x for k, x in m["protocol"].items() if k not in PROTOCOL_DIFFERENCES},
            "pulmonary": {
                k: x
                for k, x in m["protocol"]["pulmonary"].items()
                if k not in {"tree_directory", "waveforms"}
            },
            "off_resonance": {
                k: x for k, x in m["protocol"]["off_resonance"].items() if k != "map_path"
            },
            "realism_effects": active,
            "b0_map": {
                "on": effects["b0_map"]["on"],
                "shim_order": effects["b0_map"]["shim_order"],
                "position": effects["b0_map"]["scene_state"]["position"],
            },
            "phases": m["protocol"]["phases"],
            "noise_seed": m["noise"]["seed"],
            "baseline_overlay_sha256": overlay,
        }
    return contract


DECLARED_CLOCK_KEYS = ("phase_duration_s", "declared_timing")
"""Protocol keys that a declared cycle length changes (with ``cine_history.lines_per_segment`` and
``rhythm.fixed_until_s``, which keeps its share of the cycle, and the realism record's
``timing.lines_per_segment`` and ``named``): the request's one declared deviation of the cine
clock (``cohort_imaging.declared_clock``). Every other key still has to equal the pinned
contract."""


def without_declared_clock(protocol):
    """``protocol`` without the keys a declared cycle length may change."""
    kept = {k: v for k, v in protocol.items() if k not in DECLARED_CLOCK_KEYS}
    history = {k: v for k, v in kept["cine_history"].items() if k != "lines_per_segment"}
    rhythm = {k: v for k, v in (kept.get("rhythm") or {}).items() if k != "fixed_until_s"}
    return {**kept, "cine_history": history, "rhythm": rhythm}


def check_view(
    view,
    root,
    request,
    *,
    contract,
    readback,
    start_s,
    sources,
    run_dir,
    compositor,
    chest,
    period_s=None,
):
    """All checks of one cine against the pinned contract; returns ``(rows, evidence, render)``
    where ``render`` holds the arrays of the movie (``None`` if the cine cannot be read).

    A ``period_s`` other than 0.8 s is the declared cycle of the cine: the protocol row then leaves
    out the clock keys (``DECLARED_CLOCK_KEYS`` and the lines per segment) and the row
    ``phase_clock_declared_cycle`` holds them to the declared cycle instead."""
    from . import cycle

    declared = period_s is not None and period_s != cycle.DEFAULT_CYCLE_S
    from cardioforger.imaging.parts import part_ids
    from cardioforger.imaging.publication import require_scanner_result

    pinned = contract["views"][view]
    directory = Path(root) / "acquisition" / view
    run_path = directory / "scanner"
    checks = Checks()
    holder = {}

    def receipt():
        holder["scanner"] = require_scanner_result(run_path, view)
        holder["run"] = read(run_path / "imaging-run.json")
        holder["metadata"] = read(holder["scanner"] / "metadata.json")
        return str(holder["scanner"])

    if not checks.run("scanner_receipt", receipt):
        return checks.rows, {}, None
    scanner, run_json, metadata = holder["scanner"], holder["run"], holder["metadata"]
    sources_run = run_json["source"]

    def bound_sources():
        assert same_path(sources_run["anatomy"], request["source"]["anatomy"])
        for key in ("run", "case", "flow"):
            assert same_path(sources_run[key], sources[key]), key
        assert readback["heart_scale"] == 1.0
        assert same_path(sources["run"], Path(run_dir) / "full-beat")

    checks.run("sources_bound_to_the_unscaled_beat", bound_sources)
    checks.run(
        "renderer_modality_sequence",
        lambda: same(
            [metadata["renderer"], metadata["modality"], metadata["sequence"]],
            [pinned["renderer"], pinned["modality"], pinned["sequence"]],
            "renderer, modality or sequence",
        ),
    )
    for key in ("role_assignment_sha256", "mr_materials_sha256"):
        checks.run(
            key,
            lambda key=key: same(
                metadata["config_hashes"][key], chest_contract(chest, view, contract)[key], key
            ),
        )
    protocol = metadata["protocol"]

    def comparable(values):
        values = {k: v for k, v in values.items() if k not in PROTOCOL_DIFFERENCES}
        return without_declared_clock(values) if declared else values

    checks.run(
        "protocol",
        lambda: same(
            comparable(protocol),
            comparable(pinned["protocol"]) if declared else pinned["protocol"],
            "protocol",
        ),
    )

    def declared_clock():
        """The phase clock against the declared cycle: 20 phases over the replay of the beat
        (``period - 2 ms``), the segment lines that fit a phase, the rhythm and every other
        protocol value as pinned."""
        duration = cycle.cine_phase_duration_s(period_s)
        pinned_protocol = pinned["protocol"]
        pinned_fixed_s = pinned_protocol["rhythm"]["fixed_until_s"]
        lines = min(
            pinned_protocol["cine_history"]["lines_per_segment"],
            int(np.floor(duration / (pinned_protocol["tr_ms"] * 1e-3) + 1e-9)),
        )
        same(protocol["phase_duration_s"], duration, "phase_duration_s of the declared cycle")
        same(protocol["phases"], pinned["phases"], "phases")
        assert abs(protocol["phases"] * duration - (period_s - cycle.REPLAY_GAP_S)) < 1e-9
        fixed = cycle.cine_fixed_until_s(period_s)
        same(
            protocol.get("declared_timing"),
            {
                "phase_duration_s": duration,
                "lines_per_segment": lines,
                "pinned_phase_duration_s": pinned_protocol["phase_duration_s"],
                "fixed_until_s": fixed,
                "pinned_fixed_until_s": pinned_fixed_s,
            },
            "declared_timing",
        )
        same(protocol["cine_history"]["lines_per_segment"], lines, "lines per segment")
        same(
            protocol["rhythm"]["fixed_until_s"], fixed, "rhythm fixed_until_s of the declared cycle"
        )
        with np.load(holder["scanner"] / "cine.npz", allow_pickle=False) as cine:
            clock = np.asarray(cine["phase_times_s"], float)
        expected = protocol["start_time_s"] + duration * (np.arange(protocol["phases"]) + 0.5)
        np.testing.assert_allclose(clock, expected, rtol=0, atol=1e-9)
        return {
            "declared_cycle_s": period_s,
            "phase_duration_s": duration,
            "pinned_phase_duration_s": pinned_protocol["phase_duration_s"],
            "lines_per_segment": lines,
            "pinned_lines_per_segment": pinned_protocol["cine_history"]["lines_per_segment"],
            "fixed_until_s": fixed,
            "pinned_fixed_until_s": pinned_fixed_s,
        }

    if declared:
        checks.run("phase_clock_declared_cycle", declared_clock)
    checks.run(
        "start_time", lambda: same(abs(protocol["start_time_s"] - start_s) < 1e-9, True, "start")
    )
    source_fields = {"tree_directory", "waveforms"}
    checks.run(
        "pulmonary_settings",
        lambda: same(
            {k: v for k, v in protocol["pulmonary"].items() if k not in source_fields},
            pinned["pulmonary"],
            "pulmonary settings",
        ),
    )
    effects = metadata["k_space"]["realism"]

    def realism():
        active = {k: v for k, v in effects.items() if k != "b0_map"}
        chest = dict(active["chest_interior"])
        chest.pop("directory", None)
        chest.pop("overlay_sha256", None)
        active["chest_interior"] = chest
        expected = pinned["realism_effects"]
        if declared:  # the lines per segment and the fixed part follow the declared clock (above)
            drop = ("lines_per_segment", "named")
            active["timing"] = {k: v for k, v in active["timing"].items() if k not in drop}
            active["rhythm"] = {k: v for k, v in active["rhythm"].items() if k != "fixed_until_s"}
            expected = {
                **expected,
                "timing": {k: v for k, v in expected["timing"].items() if k not in drop},
                "rhythm": {k: v for k, v in expected["rhythm"].items() if k != "fixed_until_s"},
            }
        same(active, expected, "realism effects")

    checks.run("realism_effects", realism)

    def overlay():
        accepted = chest_contract(chest, view, contract)["overlays"]
        actual = effects["chest_interior"]["overlay_sha256"]
        names = [k for k, v in accepted.items() if v == actual and k != "equivalence_record"]
        if not names:
            raise AssertionError(f"overlay {actual[:12]} is not an accepted chest set: {accepted}")
        return {"overlay_sha256": actual, "accepted_as": names[0]}

    checks.run("chest_overlay_accepted", overlay)
    model_identity = readback["anatomy_identity"]

    def b0():
        same(effects["b0_map"]["on"], pinned["b0_map"]["on"], "B0 map on")
        same(effects["b0_map"]["shim_order"], pinned["b0_map"]["shim_order"], "shim order")
        same(effects["b0_map"]["scene_state"]["position"], pinned["b0_map"]["position"], "position")
        same(
            effects["b0_map"]["scene_state"]["model_identity"], model_identity, "B0 model identity"
        )

    checks.run("b0_map_binding", b0)
    checks.run(
        "off_resonance_settings",
        lambda: same(
            {k: v for k, v in protocol["off_resonance"].items() if k != "map_path"},
            pinned["off_resonance"],
            "off-resonance settings",
        ),
    )

    def b0_file():
        path = Path(protocol["off_resonance"]["map_path"])
        if not path.is_file():
            raise Unreadable(f"B0 map not readable: {path}")
        same(file_sha256(path), effects["b0_map"]["sha256"], "B0 map file sha256")

    checks.run("b0_map_file", b0_file)

    def tree():
        manifest = Path(protocol["pulmonary"]["tree_directory"]) / "manifest.json"
        if not manifest.is_file():
            raise Unreadable(f"pulmonary tree manifest not readable: {manifest}")
        data = read(manifest)
        same([data["model_identity"], data["position"]], [model_identity, "ct_mr"], "tree binding")
        payload = manifest.parent / data["payload"]["file"]
        same(file_sha256(payload), data["payload"]["sha256"], "tree payload sha256")

    checks.run("pulmonary_tree_source_bound", tree)

    def waveforms():
        path = Path(protocol["pulmonary"]["waveforms"])
        if not path.is_file():
            raise Unreadable(f"waveforms not readable: {path}")
        provenance = read(path)["provenance"]
        assert same_path(provenance["run"], sources["run"])
        manifest = Path(sources["run"]) / "beat-manifest.json"
        same(provenance["manifest_sha256"], file_sha256(manifest), "waveform manifest sha256")

    checks.run("pulmonary_waveforms_source_bound", waveforms)
    checks.run(
        "phases_sequence_seed",
        lambda: same(
            [protocol["phases"], metadata["noise"]["seed"]],
            [pinned["phases"], pinned["noise_seed"]],
            "phases or noise seed",
        ),
    )
    gt_path = directory / "ground-truth" / f"{view}.npz"
    holder["gt"] = {}

    def ground_truth_receipt():
        receipt_doc = read(gt_path.with_suffix(".json"))
        holder["gt"] = receipt_doc
        for path, key in (
            (scanner / "metadata.json", "metadata_sha256"),
            (scanner / "cine.npz", "cine_sha256"),
            (gt_path, "payload_sha256"),
            (Path(sources["run"]) / "beat-manifest.json", "source_manifest_sha256"),
        ):
            same(file_sha256(path), receipt_doc[key], f"ground truth {key}")
        same(receipt_doc["mesh_identity"], metadata["mesh_identity"], "mesh identity")
        same(receipt_doc["scene_identity"], metadata["scene"]["identity"], "scene identity")

    checks.run("ground_truth_receipt", ground_truth_receipt)

    def heart_envelope_clear():
        record = holder["gt"].get("heart_envelope")
        if not record or not record.get("frames"):
            raise Unreadable("the ground truth carries no heart-envelope measure")
        return heart_envelope.verdict(record["frames"])

    checks.run("heart_envelope_clear", heart_envelope_clear)

    def circuits_separate():
        record = holder["gt"].get("circuits")
        if not record or not record.get("frames"):
            raise Unreadable("the ground truth carries no circuit measure")
        return circuits.verdict(record["frames"])

    checks.run("circuits_separate", circuits_separate)

    def plane():
        planned = request["views"][view]
        for key in ("center_m", "normal", "readout_axis"):
            np.testing.assert_allclose(planned[key], metadata["plane"][key], rtol=0, atol=1e-12)

    checks.run("plane_as_prescribed", plane)
    arrays = {}

    def pixels():
        with (
            np.load(scanner / "cine.npz", allow_pickle=False) as cine,
            np.load(gt_path, allow_pickle=False) as ground,
        ):
            mr, clock = cine["magnitude"], cine["phase_times_s"]
            ids = ground["part_id"]
            centres = compositor.scanner_centres(protocol, metadata["plane"])
            delta = float(np.max(np.abs(centres - ground["pixel_centres_native_m"])))
            np.testing.assert_array_equal(ground["phase_times_s"], clock)
            assert delta <= PIXEL_CENTRE_TOLERANCE_M and np.isfinite(mr).all()
            assert float(mr.max()) > 0
            assert mr.shape == ids.shape == (pinned["phases"], 160, 160)
        arrays.update(mr=mr, clock=clock, ids=ids, delta=delta)
        return {"pixel_centre_max_absolute_delta_m": delta}

    if not checks.run("pixels_and_clock", pixels):
        return checks.rows, {}, None
    gt = holder["gt"]
    ids = arrays["ids"]
    required = ("LV", "LA", "RV", "RA") if view == "a4c" else ("LV", "LA")

    def anatomy():
        assert any(gt["changed_pixels_from_preceding_phase"])
        assert all(min(gt["chamber_pixels_by_phase"][name]) > 0 for name in required)
        assert (ids == part_ids()["scene:epicardial_fat"]).any()

    checks.run("anatomy_moves_and_chambers_present", anatomy)
    rgb, seen, unmapped = compositor.class_reference(ids, gt)

    def every_part_has_a_class():
        if unmapped:
            raise AssertionError(f"unmapped parts: {unmapped}")

    checks.run("every_part_has_a_class", every_part_has_a_class)
    evidence = {
        "scanner": {"run_directory": str(run_path), "job_id": view},
        "scanner_result": str(scanner),
        "metadata": compositor.identity(scanner / "metadata.json"),
        "cine": compositor.identity(scanner / "cine.npz"),
        "ground_truth": compositor.identity(gt_path),
        "ground_truth_receipt": compositor.identity(gt_path.with_suffix(".json")),
        "model": compositor.identity(Path(sources_run["anatomy"])),
        "config_hashes": metadata["config_hashes"],
        "chest_overlay_sha256": effects["chest_interior"]["overlay_sha256"],
        "b0_map_sha256": effects["b0_map"]["sha256"],
        "phase_clock_s": arrays["clock"].tolist(),
        "geometry_ids": gt["geometry_ids"],
        "geometry_brackets_native_s": gt["native_endpoint_times_s"],
        "pixel_centre_max_absolute_delta_m": arrays["delta"],
        "chamber_pixels_by_phase": gt["chamber_pixels_by_phase"],
        "vessel_continuity_flags": (gt.get("vessel_continuity") or {}).get("flags_by_tube"),
        "fat_pixels": int((ids == part_ids()["scene:epicardial_fat"]).sum()),
        "registered_artery_pixels": int(np.isin(ids, [2401, 2402]).sum()),
        "previews": sorted(str(p) for p in scanner.glob("preview-phase-*.png")),
    }
    render = {
        "mr": compositor.to_uint8(arrays["mr"], *compositor.DISPLAY_WINDOW),
        "anatomy": rgb,
        "clock": arrays["clock"],
        "classes": seen,
    }
    return checks.rows, evidence, render


def fit_content_equal(record):
    """The imaging stage's fit has the content of the screen's fit (the data arrays and the scene
    records without paths, names and wall times): pass when equal (a reused fit is the same folder),
    unknown when a key could not be made, fail naming the differing members."""
    if record and record.get("not_applicable"):
        raise NotApplicable(record["not_applicable"])
    if not record or record.get("equal") is None:
        raise Unreadable("the content key of a fit could not be made (a member is missing)")
    if not record["equal"]:
        raise AssertionError(f"the fit differs from the screen's fit in {record['differing']}")
    return {"key": record["imaging"]}


def qualify(
    root,
    case,
    requests,
    *,
    contract,
    readback,
    start_s,
    sources,
    run_dir,
    compositor,
    fit_content=None,
    beat=1,
    count=1,
    period_s=None,
    chest,
):
    """Qualify both views, write the movies and ``media/qualification.json``; returns the record.

    The status is ``QUALIFIED`` only when every check of both views passed and the two views share
    one model and one geometry history; otherwise ``not_qualified: <first non-passing check>``."""
    root = Path(root)
    views, render, rows = {}, {}, {}
    for view in VIEWS:
        rows[view], evidence, drawn = check_view(
            view,
            root,
            requests[view],
            contract=contract,
            readback=readback,
            start_s=start_s,
            sources=sources,
            run_dir=run_dir,
            compositor=compositor,
            chest=chest,
            period_s=period_s,
        )
        views[view] = {"checks": rows[view], "evidence": evidence}
        if drawn is not None:
            render[view.upper()] = drawn
    joint = Checks()
    if len(render) == 2:
        joint.run(
            "views_share_clock",
            lambda: np.testing.assert_array_equal(render["A4C"]["clock"], render["A2C"]["clock"]),
        )
        joint.run(
            "views_share_model_and_geometry",
            lambda: same(
                [
                    views["a4c"]["evidence"]["model"]["sha256"],
                    views["a4c"]["evidence"]["geometry_ids"],
                ],
                [
                    views["a2c"]["evidence"]["model"]["sha256"],
                    views["a2c"]["evidence"]["geometry_ids"],
                ],
                "model or geometry history",
            ),
        )
    else:
        joint.run(
            "views_share_clock", lambda: (_ for _ in ()).throw(Unreadable("a cine was not read"))
        )
    joint.run("fit_content_equals_screen_fit", lambda: fit_content_equal(fit_content))
    every = [*rows["a4c"], *rows["a2c"], *joint.rows]
    bad = [r for r in every if r["status"] not in ("pass", NOT_APPLICABLE)]
    status = QUALIFIED if not bad else f"not_qualified: {bad[0]['name']} ({bad[0]['status']})"
    record = {
        "status": status,
        "joint_checks": joint.rows,
        "non_passing": [{k: r[k] for k in ("name", "status", "detail")} for r in bad],
        "not_applicable": [
            {k: r[k] for k in ("name", "status", "detail")}
            for r in every
            if r["status"] == NOT_APPLICABLE
        ],
        "rows": {
            "total": len(every),
            "pass": sum(r["status"] == "pass" for r in every),
            "not_applicable": sum(r["status"] == NOT_APPLICABLE for r in every),
        },
        "views": views,
        "contract": {"file": identity(CONTRACT)},
    }
    media = root / "media"
    media.mkdir(exist_ok=True)
    if not bad:
        from . import cycle

        period_s = period_s or cycle.DEFAULT_CYCLE_S
        tag = cycle.beat_tag(beat, count)
        base = f"{cycle.beat_note(beat, count, period_s)}, solver settings of case 250 (default)"
        movies = {}
        for label, names in (("a4c", ("A4C",)), ("a2c", ("A2C",)), ("overview", ("A4C", "A2C"))):
            path = media / f"case-{case}-template-{tag}-{label}.mp4"
            frames = compositor.compose({"case": case, "clip_note": base}, names, render)
            movies[label] = compositor.checked_encode(frames, path)
        record["movies"] = movies
        record["caption_note"] = base
        record["beat_tag"] = tag
    (media / "qualification.json").write_text(json.dumps(record, indent=2, default=float) + "\n")
    return record


# ---------------------------------------------------------------------------- caption draft


def _fmt(value, spec=".2f"):
    return "unknown" if value is None else format(value, spec)


def beyond_ct_sentences(imaging):
    """One sentence per view and face of the share of the field of view that lies beyond a face
    of the chest CT that the body reaches (the model has air there; the body ends at the edge in
    the image), from the coverage records of the stage."""
    from cardioforger.components.chest_fit.chest_checks import FACE_WORDS

    out = []
    for audit in imaging.get("coverage") or []:
        beyond = (audit.get("beyond_ct_box") or {}).get("beyond_body_reached_faces") or {}
        for face, share in sorted((beyond.get("fov") or {}).items()):
            out.append(
                f"{audit.get('view', '?').upper()}: {100.0 * share:.1f} % of the field lies beyond "
                "the "
                f"{FACE_WORDS[face]} edge of the chest CT, where the model has air; the body ends "
                "there in the image."
            )
    return out


def _continuity_line(imaging_dir):
    """The caption sentence of the vessel continuity records of the stage's views, ``unknown``
    when a view's ground truth carries none."""
    from cardioforger.imaging.scene import vessel_continuity

    blocks = {}
    for view in VIEWS:
        path = Path(imaging_dir) / "acquisition" / view / "ground-truth" / f"{view}.json"
        block = (read(path) if path.is_file() else {}).get("vessel_continuity")
        if not block:
            return "Vessel continuity: unknown (not measured for every view)."
        blocks[view] = block
    return vessel_continuity.caption_sentence(blocks)


def _beat_phrase(beat):
    """``one simulated beat from rest``, or the declared beat of a multi-beat run."""
    number, count = beat.get("declared_beat") or 1, len(beat.get("beats") or ()) or 1
    if (number, count) == (1, 1):
        return "one simulated beat from rest"
    return (
        f"beat {number} of {count} of a simulation from rest, cycle length "
        f"{_fmt(beat.get('cycle_length_s'), 'g')} s"
    )


def _first_or_later(beat, imaging):
    """The label of the volumes sentence: the first beat from rest is not a settled cycle; a later
    beat names its periodicity step (the left ventricular volume, last frame to first)."""
    number = (imaging.get("beat") or {}).get("beat", 1)
    if number == 1:
        return "First beat from rest (not a settled cycle)"
    row = next((r for r in beat.get("beats") or [] if r.get("beat") == number), {})
    step = (row.get("periodicity") or {}).get("lv_step_last_to_first_ml")
    return (
        f"Beat {number} (left ventricular volume step from its last frame to its first "
        f"{_fmt(step, '+.1f')} mL; not a settled cycle unless that step is small)"
    )


def _recorded(value):
    return "not recorded" if value is None else value


def _position_rule_words(rule):
    """A position rule of the coronary lift (``field_sigma_mm``, ``junction_blend_mm``) in words."""
    parts = [
        f"{label} {rule[key]:g} mm"
        for key, label in (
            ("field_sigma_mm", "field sigma"),
            ("junction_blend_mm", "junction blend"),
        )
        if isinstance(rule.get(key), (int, float))
    ]
    return ", ".join(parts)


def _lift_rule_words(lift):
    """The lift rule of the imaging fit: the recorded text of the first lift, or the fallback rule
    that passed in words (a calibre adaptation names the position rule it follows), with the
    number of rejected tries before it."""
    rule, used = lift.get("rule"), lift.get("used_rule")
    if rule is None:
        return "not recorded"
    if not str(rule).startswith("fallback"):
        return rule
    if not isinstance(used, dict):
        return "fallback (not recorded)"
    if used.get("calibre_adaptation") and isinstance(used.get("after"), dict):
        words = f"fallback (calibre adaptation after {_position_rule_words(used['after'])})"
    else:
        words = f"fallback ({_position_rule_words(used) or 'not recorded'})"
    rejected = sum(1 for t in lift.get("tries") or () if t.get("status") == "rejected")
    noun = "try" if rejected == 1 else "tries"
    return words + (f" after {rejected} rejected {noun}" if rejected else "")


def _calibre_words(lift):
    """The calibre adaptation of the lifted trees in words: the segments, how much narrower than
    nominal they were delivered (the range and the largest when they differ), the radii and the
    bound, as the clause of the caption line; an absent record reads as words."""
    record = lift.get("calibre_adaptation")
    if record is None:
        return "no calibre adaptation recorded"
    return "calibre adaptation " + _calibre_adaptation_words(record)


def _calibre_adaptation_words(record):
    segments = record.get("segments") if isinstance(record, dict) else None
    if not segments:
        return "recorded without segment detail"
    narrowing = [float(x["narrowing_mm"]) for x in segments]
    largest = max(segments, key=lambda x: float(x["narrowing_mm"]))
    bounds = ", ".join(format(b, "g") for b in sorted({float(x["bound_mm"]) for x in segments}))
    names = ", ".join(x["segment"] for x in segments)
    count = f"{len(segments)} segment{'s' if len(segments) > 1 else ''} ({names})"
    if max(narrowing) - min(narrowing) < 1e-9:
        narrower = f"{max(narrowing):.3f} mm narrower than nominal"
    else:
        narrower = (
            f"between {min(narrowing):.3f} and {max(narrowing):.3f} mm narrower than nominal "
            f"(the largest on {largest['segment']})"
        )
    words = (
        f"{count} delivered {narrower} (radius {float(largest['delivered_radius_mm']):.3f} against "
        f"{float(largest['nominal_radius_mm']):.3f} mm; bound {bounds} mm)"
    )
    before = record.get("deficit_before_mm")
    if before is not None:
        words += f", from a clearance deficit of {float(before):.3f} mm"
    after = record.get("follows_the_position_rule")
    if isinstance(after, dict) and _position_rule_words(after):
        words += f", following the position rule ({_position_rule_words(after)})"
    if record.get("adapted") is False:
        words += ", not applied"
    return words


def _tries_words(lift):
    """The tries of the lift rule as the clause of the caption line: each try, or in words that
    there were none or that their number is not in the record."""
    tries = lift.get("tries")
    if tries is None:
        return "number of tries not recorded"
    if not tries:
        return "no fallback tries recorded"
    return "tries: " + ", ".join(
        (
            "sigma not recorded"
            if t.get("field_sigma_mm") is None
            else f"sigma {t['field_sigma_mm']:g} mm"
        )
        + f" {_recorded(t.get('status'))}"
        for t in tries
    )


def caption_draft(chain, imaging, imaging_dir=None):
    """A draft caption block (Markdown text) of facts from ``chain.json`` and the imaging record
    (and, with ``imaging_dir``, the vessel continuity of its ground truth); nothing in it is a
    judgement of an image. Missing values read as ``unknown``. The Karlsruhe reference heart
    (``imaging['registry_heart']``) has no CT fit, build or screen: its lines say so instead of
    reading them as unknown."""
    stages = {s["stage"]: s.get("numbers") or {} for s in chain["stages"]}
    build, beat = stages.get("build", {}), stages.get("beat", {})
    replay, screen = stages.get("replay_screen", {}), stages.get("screen", {})
    registry = imaging.get("registry_heart")
    fit = build.get("fit") or {}
    phase = fit.get("phase_signature") or {}
    lines = [
        f"{reg.label(chain['case'])}: MR cines of {_beat_phrase(beat)} (draft caption, facts only)."
    ]
    readback = imaging.get("readback") or {}
    chest = readback.get("chest_scale") or {}
    rule = chest.get("rule") or {}
    recorded = (imaging.get("heart_scale") or {}).get("build_recorded")
    lines.append(
        f"Heart scale {_fmt(readback.get('heart_scale'), '.2f')} (the simulated heart is not "
        f"scaled); chest scale {_fmt(chest.get('scale'), '.3f')} about the CT heart's centre "
        f"(estimate {_fmt(rule.get('raw_estimate'), '.3f')}, limited to "
        f"{', '.join(format(b, 'g') for b in chest.get('bounds', [])) or 'unknown'})"
        + (
            "."
            if registry or recorded is None
            else f"; the build screened its coronaries at heart scale {_fmt(recorded, '.2f')}, "
            "judged again at 1.0 by the screen stage."
        )
    )
    if registry:
        lines.append(
            f"Heart: the Karlsruhe reference heart ({registry['dataset']}, the launcher's beat "
            "from rest), not a CT heart. Stages that do not exist for it (not applicable: "
            "registry heart): "
            "the CT template fit, the build and the coronary beat-frame screen; its coronaries "
            "are the model's own registry trees, and the joint check "
            "fit_content_equals_screen_fit is not applicable (no screen fit)."
        )
    else:
        withheld = sorted((fit.get("refused_gates") or {}).keys())
        lines.append(
            "Fit of the case 250 template to the CT: recipe status "
            f"{fit.get('stage_status', 'unknown')}"
            + (f", withheld items {', '.join(withheld)}" if withheld else "")
            + "."
        )
        p95 = fit.get("forward_p95_max_mm") or {}
        if p95:
            lines.append(
                "Forward distance of the model's surfaces to the CT, p95 and largest in mm: "
                + ", ".join(f"{k} {v[0]:g} and {v[1]:g}" for k, v in p95.items())
                + "."
            )
        gates = fit.get("mesh_gates") or {}
        if gates:
            lines.append(
                f"Mesh floors {_fmt(gates.get('worst_dihedral_deg'), '.2f')} degrees and mean "
                f"ratio {_fmt(gates.get('worst_mean_ratio'), '.3f')}."
            )
        lines.append(
            f"Phase signature of the scan: {phase.get('status', 'unknown')} (LV over myocardium "
            f"{_fmt(phase.get('lv_over_lv_myocardium'))}, LA over LV "
            f"{_fmt(phase.get('la_over_lv'))})."
        )
        warnings = build.get("warnings") or {}
        lines.append(
            "Build warnings: " + (", ".join(sorted(warnings)) if warnings else "none") + "."
        )
    lines.extend(beyond_ct_sentences(imaging))
    coronary = build.get("coronary") or {}
    lift = (imaging.get("fit") or {}).get("lift") or {}
    origin = (
        "the model's own registry trees"
        if registry
        else f"generator {_recorded(coronary.get('generator'))}, seed "
        f"{_recorded(coronary.get('seed'))}"
    )
    lines.append(
        f"Coronaries: {origin}; the imaging fit's lift rule {_lift_rule_words(lift)} "
        f"({_tries_words(lift)}), {_calibre_words(lift)}."
    )
    volumes, cine = beat.get("volumes_ml") or {}, imaging.get("volumes") or {}
    lv, rv = volumes.get("LV") or {}, volumes.get("RV") or {}
    lines.append(
        f"{_first_or_later(beat, imaging)}: LV {_fmt(lv.get('edv_ml'), '.1f')} / "
        f"{_fmt(lv.get('esv_ml'), '.1f')} mL, EF "
        f"{_fmt((lv.get('ejection_fraction') or 0) * 100, '.1f')} %; "
        f"RV {_fmt(rv.get('edv_ml'), '.1f')} / {_fmt(rv.get('esv_ml'), '.1f')} mL; mitral E/A "
        f"{_fmt((beat.get('e_over_a') or {}).get('mitral'))}; beat realism flags "
        f"{', '.join(f['name'] for f in beat.get('realism_flags', [])) or 'none'}."
    )
    for chamber in ("LV", "RV"):
        s20 = cine.get(f"{chamber}_summary_20_phases") or {}
        dense = cine.get(f"{chamber}_summary_dense_beat") or {}
        lines.append(
            f"{chamber} volumes from the 20 cine phases {_fmt(s20.get('EDV_ml'), '.1f')} / "
            f"{_fmt(s20.get('ESV_ml'), '.1f')} mL against the dense beat "
            f"{_fmt(dense.get('EDV_ml'), '.1f')} / {_fmt(dense.get('ESV_ml'), '.1f')} mL."
        )
    share = (replay.get("frame_share_above_m_s") or {}).get("5")
    lines.append(
        f"Flow replay: {_fmt(None if share is None else 100 * share, '.1f')} % of frames above "
        f"5 m/s, blood maximum {_fmt(replay.get('max_speed_after_start_m_s'), '.1f')} m/s after "
        "the first 20 ms."
    )
    clear = screen.get("min_clearance_beyond_ostium_mm") or {}
    if registry:
        lines.append("Coronary beat-frame screen: not applicable: registry heart.")
    else:
        lines.append(
            "Coronary beat-frame screen: "
            + (", ".join(f"{k} {v:+.3f} mm" for k, v in clear.items()) if clear else "unknown")
            + " least clearance beyond the ostia."
        )
    plane = imaging.get("planes") or {}
    audits = imaging.get("coverage") or []
    from .cohort_imaging_a4c import explanation

    said = explanation(
        plane.get("A4C_tilt_degrees"),
        plane.get("A4C_rotation_degrees"),
        plane.get("A4C_turn_reasons") or [],
        plane.get("A4C_aortic_root_clipped"),
    )
    lines.append(
        "Views: A4C from the chamber geometry"
        + "".join(f", {clause}" for clause in said)
        + ", A2C rolled "
        f"{_fmt(plane.get('A2C_roll_from_A4C_degrees'), '.0f')} "
        "degrees from the starting four-chamber plane; uncovered phase-wrap strip centres at the "
        "nominal window "
        + ", ".join(f"{a['view']} {a['uncovered_strip_centres_nominal']}" for a in audits)
        + ". Physiological flow, leaflet containment, periodicity and clinical realism are not "
        "established."
    )
    if imaging_dir is not None:
        lines.append(_continuity_line(imaging_dir))
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------- publication


def publish(imaging_dir, viewing_scope, name, *, caption_path=None, now=None):
    """Publish a imaging stage into a private desktop gallery page ``VIEWING/name``.

    A separate, explicit step (not part of the stage): it refuses a stage whose qualification is not
    ``QUALIFIED``, verifies the scanner receipts and the movie shas, never overwrites an existing
    page, and uses the shared gallery publisher (``artifact_gallery.publish``)."""
    from cardioforger.diagnostics.artifact_gallery import publish as gallery_publish
    from cardioforger.imaging.publication import require_scanner_result

    imaging_dir, scope = Path(imaging_dir), Path(viewing_scope)
    proof = read(imaging_dir / "media" / "qualification.json")
    tag = proof.get("beat_tag", "one-beat")  # the cines of the one-beat test have no tag
    if proof.get("status") != QUALIFIED:
        raise ImagingRefusal("not_qualified", f"qualification status is {proof.get('status')!r}")
    target = scope / name
    if target.exists():
        raise FileExistsError(f"{target} exists; move the earlier page away first")
    case = read(imaging_dir / "imaging.json")["case"]
    caption = Path(caption_path or imaging_dir / "caption-draft.md").read_text()
    display = proof.get("display")  # media made by ``cohort_imaging_display`` (zero filled)
    note = ""
    if display and display["zero_fill_factor"] != 1:
        from .cohort_imaging_display import display_sentence

        note = display_sentence(display)
        if note not in caption:
            caption = caption.rstrip("\n") + "\n" + note + "\n"
    entries = []
    sources = {}
    for view in VIEWS:
        evidence = proof["views"][view]["evidence"]
        scanner = evidence["scanner"]
        found = require_scanner_result(scanner["run_directory"], scanner["job_id"])
        if Path(evidence["scanner_result"]).resolve() != found:
            raise ImagingRefusal("scanner_receipt", f"{view}: result differs from the receipt")
        for key in ("metadata", "cine", "ground_truth", "ground_truth_receipt"):
            if file_sha256(evidence[key]["path"]) != evidence[key]["sha256"]:
                raise ImagingRefusal("evidence_sha", f"{view}: {key} changed")
        movie = proof["movies"][view]
        for key in ("mp4", "poster"):
            if file_sha256(movie[key]["path"]) != movie[key]["sha256"]:
                raise ImagingRefusal("movie_sha", f"{view}: {key} changed")
        sources[view] = scanner
        entries.append(
            {
                "id": f"t{case}-template-{tag}-{view}",
                "title": {"a4c": "Apical four-chamber", "a2c": "Apical two-chamber"}[view],
                "kind": "imaging",
                "status": "verified",
                "created_at": (now or datetime.now(UTC)).isoformat(),
                "summary": ". ".join(t for t in (proof.get("caption_note", ""), note) if t),
                **({"facts": [{"label": "MR display", "value": note}]} if note else {}),
                "scanner": [scanner],
                "media": [
                    {"type": "video", "source": movie["mp4"]["path"]},
                    {"type": "image", "source": movie["poster"]["path"]},
                ],
            }
        )
    manifest = imaging_dir / "media" / "publisher-input.json"
    with manifest.open("x") as stream:
        json.dump({"schema": 1, "entries": entries}, stream, indent=2)
    snapshots = {
        p.name: p for p in gallery_publish(manifest, imaging_dir / "media" / "published-snapshots")
    }
    scope.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".case{case}-imaging-", dir=scope) as tmp:
        out = Path(tmp) / "gallery"
        out.mkdir()
        page = [
            '<!doctype html><html lang="en"><meta charset="utf-8">'
            '<meta name="viewport" content="width=device-width, initial-scale=1">'
            f"<title>{escape(reg.page_heading(case))} ({tag})"
            "</title><style>"
            "body{font:16px system-ui;background:#101820;color:#edf3fb;margin:40px auto;"
            "max-width:1080px;padding:0 22px}video{width:100%;max-width:760px;display:block;"
            "background:#0a1018}section{margin:28px 0 42px}a{color:#9cd7ff}</style>"
            f"<h1>{escape(reg.page_heading(case))}</h1>"
        ]
        page += [f"<p>{escape(line)}</p>" for line in caption.splitlines() if line.strip()]
        for view in VIEWS:
            snapshot = snapshots[f"t{case}-template-{tag}-{view}"]
            movie = proof["movies"][view]
            for key, filename, original in (
                ("mp4", f"{view}.mp4", "media-00.mp4"),
                ("poster", f"{view}.jpg", "media-01.jpg"),
            ):
                if file_sha256(snapshot / original) != movie[key]["sha256"]:
                    raise ImagingRefusal("snapshot_sha", f"{view} {key}")
                shutil.copyfile(snapshot / original, out / filename)
            page.append(
                f"<section><h2>{view.upper()}</h2><video controls muted playsinline "
                f'preload="metadata" poster="{view}.jpg" src="{view}.mp4"></video>'
                f'<p><a href="{view}.mp4">Download MP4</a></p></section>'
            )
        (out / "index.html").write_text("\n".join(page) + "\n")
        out.rename(target)
    return target
