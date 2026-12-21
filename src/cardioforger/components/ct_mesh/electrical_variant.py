"""The electrical overlay of a cohort run: ventricular foci and conduction block on a derived copy.

The ``electrical`` section of a variant overlay (``variant.py``) names, in the vocabulary of the
composable scenarios (``scenarios/*.json``, ``docs/running.md``):

``conduction``
    the conduction overlay (``branches``, ``distal``, ``class_velocity_m_s``; for example the
    left bundle branch block of ``scenarios/lbbb.json``);
``ventricular_foci``
    periodic ectopic or paced ventricular stimuli (a disc of endocardial nodes in the Durrer site
    vocabulary with its own period, offset, duration and amplitude: ventricular tachycardia is a
    focus whose period is the tachycardia cycle length).

``sinus_intervals_ms``
    a finite train on the mapped atrial nodes. The total duration and the last interval
    preserve the nominal last-beat window for replay and screening.

``derive(prepared, section, output)`` makes ``output/electrical-main``, a derived copy of the
case's prepared ``electrical-main`` (``<case>/ep/prepared``, which it never writes to): with a
conduction overlay the three conduction steps of the electrical preparation (the His-Purkinje
network, the AV node and the cable properties, ``ep.run_chain``) run again from the case's prepared
``electrical`` folder with the overlaid configuration, the rest of the base preparation is not
recomputed; the foci are written into the copy's own ``stimulation.npy`` and ``manifest.json``
(``scenarios._apply_stimulation_overlay``). Large files are hard links of the base's (else
copies). The record names the overlay and its sha256, the base files it was made from and the
sha256 of the copy's files; ``first_beat run --electrical-overlay`` puts it into the launch record,
and the copy's manifest, stimulation and network are in the launch's input identity.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256

SECTION_KEYS = {"conduction", "ventricular_foci", "sinus_intervals_ms"}
OWN_FILES = ("stimulation.npy", "manifest.json")
COPY_NAME = "electrical-main"
ATRIAL_AV_RADII_MM = (None, 3.0, 4.0)
"""The sensor radius attempts of the AV node (``ep.run_chain``: the shipped 2 mm, then 3 and 4 mm
when the coarser EP mesh of a cohort heart has too few right-atrial candidates)."""


class ElectricalOverlayError(ValueError):
    """A named refusal of an electrical overlay."""


def canonical(section):
    return json.dumps(section, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256_of(section):
    return hashlib.sha256(canonical(section).encode()).hexdigest()


def validate(section):
    """Validate optional timing, conduction and ventricular foci."""
    from cardioforger.core import scenarios
    from cardioforger.electrical import activation

    if not isinstance(section, dict) or not section:
        raise ElectricalOverlayError("ElectricalOverlay: not a non-empty object")
    unknown = set(section) - SECTION_KEYS
    if unknown:
        raise ElectricalOverlayError(
            f"ElectricalOverlay: {sorted(unknown)}; the section takes {sorted(SECTION_KEYS)} "
            "(the sinus rate is the overlay's cycle_length_s)"
        )
    try:
        if "sinus_intervals_ms" in section:
            from . import cycle

            intervals = section["sinus_intervals_ms"]
            if (
                not isinstance(intervals, list)
                or not intervals
                or any(type(t) is not int for t in intervals)
            ):
                raise ValueError("sinus_intervals_ms needs a list of integer milliseconds")
            for t in intervals:
                cycle.validate(t / 1000)
            if sum(intervals) != len(intervals) * intervals[-1]:
                raise ValueError("The final interval must equal the mean for last-beat screening")
        if "conduction" in section:
            if not isinstance(section["conduction"], dict) or not section["conduction"]:
                raise ValueError("conduction is a non-empty object")
            scenarios.validate_conduction_overlay(section["conduction"])
        if "ventricular_foci" in section:
            foci = section["ventricular_foci"]
            if not isinstance(foci, list) or not foci:
                raise ValueError("ventricular_foci is a non-empty list of sites")
            activation.validate_stimulation_overlay({"ventricular_foci": foci})
    except (ValueError, KeyError, TypeError) as error:
        raise ElectricalOverlayError(f"ElectricalOverlay: {error}") from None
    return section


def prepared_folder(case_dir):
    """The electrical preparation's own ``prepared`` folder (``electrical``, ``mechanics``, ...) of
    a case directory: the case of a later stage (stiffened, sac) links only ``electrical-main``,
    ``feedback`` and ``mapping``, so the folder is found through the link of ``electrical-main``."""
    link = Path(case_dir).resolve() / "ep/prepared" / COPY_NAME
    folder = link.resolve().parent
    for name in ("electrical", "mechanics"):
        if not (folder / name).exists():
            raise ElectricalOverlayError(
                f"ElectricalOverlay: {folder} has no {name} folder (the preparation of {case_dir})"
            )
    return folder


def _copy_base(base, target):
    """``target``: the files of ``base``; the manifest and the stimulation are copies, the others
    hard links (else copies)."""
    target.mkdir(parents=True)
    for path in sorted(base.iterdir()):
        if path.name in OWN_FILES:
            shutil.copyfile(path, target / path.name)
            continue
        try:
            os.link(path, target / path.name)
        except OSError:
            shutil.copyfile(path, target / path.name)


def _conduction_chain(prepared, conduction, output, say):
    """The three conduction steps of ``ep.run_chain`` with the overlaid configuration."""
    from cardioforger.core import scenarios
    from cardioforger.core.main_preparation import CONFIG_NAMES, CONFIGS
    from cardioforger.electrical.av_node_prepare import prepare_av_node
    from cardioforger.electrical.conduction import prepare_conduction
    from cardioforger.electrical.conduction_parameters import (
        prepare_conduction_parameters,
    )

    from . import ep

    case_path = prepared / "mechanics/case.npz"
    base = CONFIGS / CONFIG_NAMES[0]
    config = scenarios.apply_conduction_overlay(json.loads(base.read_text()), conduction)
    config["name"] = f"{config['name']}+overlay-{sha256_of(conduction)[:16]}"
    resolved = output / "conduction-config.json"
    resolved.write_text(json.dumps(config, indent=2) + "\n")
    seconds = {}
    started = time.perf_counter()
    walks = ep.prepare_conduction_walkable(
        prepare_conduction,
        prepared / "electrical",
        case_path,
        resolved,
        output / "electrical-conduction",
        output,
        ep.EPRules(),
    )
    seconds["conduction"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    attempts = []
    for radius in ATRIAL_AV_RADII_MM:
        sensor = CONFIGS / CONFIG_NAMES[1]
        if radius is not None:
            spec = json.loads(sensor.read_text())
            spec["sensor"]["radius_mm"] = radius
            sensor = output / f"av_node_radius_{radius:g}mm.json"
            sensor.write_text(json.dumps(spec, indent=1) + "\n")
        try:
            prepare_av_node(
                output / "electrical-conduction", case_path, sensor, output / "electrical-av"
            )
            attempts.append({"radius_mm": radius or 2.0, "status": "ok"})
            break
        except ValueError as error:
            if "Too few right-atrial" not in str(error) or radius == ATRIAL_AV_RADII_MM[-1]:
                raise
            attempts.append({"radius_mm": radius or 2.0, "status": f"failed: {error}"})
            shutil.rmtree(output / "electrical-av", ignore_errors=True)
    seconds["av_node"] = round(time.perf_counter() - started, 2)
    started = time.perf_counter()
    properties = CONFIGS / CONFIG_NAMES[2]
    if conduction.get("class_velocity_m_s"):
        spec = json.loads(properties.read_text())
        spec["class_velocity_m_s"].update(conduction["class_velocity_m_s"])
        properties = output / "conduction-properties.json"
        properties.write_text(json.dumps(spec, indent=2) + "\n")
    prepare_conduction_parameters(
        output / "electrical-av", resolved, properties, output / COPY_NAME
    )
    seconds["conduction_parameters"] = round(time.perf_counter() - started, 2)
    say(f"  conduction overlay: {seconds}")
    return {
        "config": str(resolved),
        "config_sha256": file_sha256(resolved),
        "walk_attempts": walks,
        "av_sensor_attempts": attempts,
        "seconds": seconds,
    }


def _timed_sinus(directory, intervals):
    """Replace only the derived copy's sinus table after all spatial mappings."""
    import numpy as np

    from .physiology import sinus_event_rows

    table = directory / "stimulation.npy"
    before = file_sha256(table)
    source = np.load(table)
    events = sinus_event_rows(source, intervals)
    if not np.isclose(source[0, 2], intervals[-1] / 1000, rtol=0, atol=1e-7):
        raise ElectricalOverlayError("Nominal sinus period differs from the prepared heart")
    # A conduction stage can hard-link its output. Always replace the inode.
    tmp = table.with_suffix(".tmp")
    with tmp.open("xb") as f:
        np.save(f, events)
    tmp.replace(table)
    report = dict(
        schema="ct-sinus-events-v1",
        intervals_ms=intervals,
        source_sha256=before,
        stimulation_sha256=file_sha256(table),
        offsets_ms=np.cumsum([0, *intervals]).tolist(),
        cluster_nodes=len(source),
    )
    manifest = directory / "manifest.json"
    doc = json.loads(manifest.read_text())
    activation = dict(doc.get("activation_sequence") or {})
    activation["sinus_train"] = report
    doc["activation_sequence"] = activation
    tmp = manifest.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    tmp.replace(manifest)
    return report


def derive(prepared, section, output, *, say=print):
    """Make ``output/electrical-main`` from the case's ``prepared`` folder and the overlay
    ``section``; returns the record (``directory``, hashes, reports)."""
    from cardioforger.core.scenarios import _apply_stimulation_overlay

    validate(section)
    prepared, output = Path(prepared).resolve(), Path(output)
    if output.exists():
        raise FileExistsError(output)
    base = prepared / COPY_NAME
    started = time.perf_counter()
    output.mkdir(parents=True)
    record = {
        "schema": "ct-electrical-overlay-v1",
        "overlay": json.loads(canonical(section)),
        "overlay_sha256": sha256_of(section),
        "base": {
            "directory": str(base),
            **{
                name: file_sha256(base / name)
                for name in ("manifest.json", "stimulation.npy", "conduction-system.npz")
            },
        },
    }
    if "conduction" in section:
        record["conduction"] = _conduction_chain(prepared, section["conduction"], output, say)
    else:
        _copy_base(base, output / COPY_NAME)
    copy = output / COPY_NAME
    if "sinus_intervals_ms" in section:
        record["sinus_train"] = _timed_sinus(copy, section["sinus_intervals_ms"])
    if "ventricular_foci" in section:
        stimulation = {"ventricular_foci": section["ventricular_foci"]}
        record["stimulation_report"] = _apply_stimulation_overlay(
            copy, prepared / "mechanics/case.npz", stimulation
        )
    record["directory"] = str(copy)
    record["files_sha256"] = {
        name: file_sha256(copy / name)
        for name in ("manifest.json", "stimulation.npy", "conduction-system.npz", "points.npy")
    }
    record["seconds"] = round(time.perf_counter() - started, 2)
    (output / "electrical-overlay-record.json").write_text(
        json.dumps(record, indent=1, default=float) + "\n"
    )
    return record
