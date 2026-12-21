"""Aortic wall stiffening of a prepared CT case for the uniform-pressure lumen coupling.

Selection (``aortic_lumen_calibration.select_wall_cells``): the face-connected graph of
material-40 cells, seeded on the cells that carry the aortic inner surface 175, competing with the
cells that carry the inner surfaces 178 and 130-133; a cell belongs to the aorta when it is
graph-closer to 175.

    python -m cardioforger.components.ct_mesh.aortic_wall prepare CASE_DIR OUTPUT_DIR \
        --target-wall-compliance 0.8 [--factors 1,2,4,8,12,16]

``CASE_DIR`` is a pipeline case directory (``.../250``); ``OUTPUT_DIR`` becomes a case directory of
the same name whose ``case/`` and ``launch-prepared/`` hold the stiffened case and whose other
entries are links to ``CASE_DIR``'s. The record is ``case/case.json["aortic_wall_stiffening"]``
and ``OUTPUT_DIR/aortic-wall.json``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

RECORD_KEY = "aortic_wall_stiffening"
RECORD_FILE = "aortic-wall.json"
MODULI = (1, 2)  # columns of ``parameters``: shear coefficient and bulk modulus
DEFAULT_FACTORS = (1.0, 2.0, 4.0, 8.0, 12.0, 16.0)
EXTENSION_STEP = 1.5  # ladder extension: one point at a time, factor x 1.5 from the last point
MAXIMUM_EXTENSION_POINTS = 3  # at most 16 -> 24 -> 36 -> 54 on the default ladder
REPLACED_ENTRIES = ("case", "launch-prepared", "ct-launch-prepared.json", RECORD_FILE)


def circulation_reference_mmhg(settings):
    """Arterial pressure at which the circulation's initial systemic arterial volume sits."""
    from cardioforger.coupling.circulation import WholeHeartCirculation

    circulation = WholeHeartCirculation(str(settings), device="cpu")
    return float(
        (
            circulation.initial_conditions["SysArtVolume"]
            - circulation.parameters["SysArtVolumeUnstr"]
        )
        / circulation.parameters["SysArtCompli"]
    )


class AorticWallTargetError(ValueError):
    """The wall compliance target is not a positive number below the systemic arterial compliance
    of the case; ``numbers`` carries the target and the compliance."""

    def __init__(self, message, numbers):
        super().__init__(message)
        self.gate, self.numbers = "wall_target_below_SysArtCompli", numbers


def system_arterial_compliance(settings):
    """``SysArtCompli`` (mL/mmHg) of the circulation of a settings XML."""
    from cardioforger.coupling.circulation import WholeHeartCirculation

    return float(WholeHeartCirculation(str(settings), device="cpu").parameters["SysArtCompli"])


def launch_system_arterial_compliance(case_dir, circulation="unmodified", reference_lv_ml=None):
    """``SysArtCompli`` of the circulation that the beat of this case runs with, and its source.

    The beat (``first_beat run --circulation``) scales the circulation of the case's own settings
    to the candidate's cavity volumes (``periodic_circulation_settings``, ``scaled_settings``);
    this applies those same functions to the case's mechanics file and settings, so the compliance
    that the wall target is resolved against and checked against is the one the beat's aortic
    lumen check (``AorticLumen``) uses, never the unscaled 2.5 mL/mmHg of the settings file.
    ``circulation`` is the beat's ``--circulation`` (``unmodified``: the settings as they are);
    ``reference_lv_ml`` the beat's ``--circulation-reference-lv-ml`` (``periodic-lv`` only)."""
    import tempfile

    from cardioforger.components.ct_mesh import first_beat

    case_dir = Path(case_dir)
    settings = case_dir / "export/settings/ultrasound_IV.xml"
    case_file = case_dir / "case/case.npz"
    unscaled = system_arterial_compliance(settings)
    if circulation == "unmodified":
        return unscaled, {"circulation": circulation, "settings": str(settings)}
    with tempfile.TemporaryDirectory() as scratch:
        scaled = Path(scratch) / "settings.xml"
        if circulation == "scaled":
            rule = first_beat.scaled_settings(case_file, settings, scaled)
            factor = rule["scale"]
        elif circulation in first_beat.PERIODIC_BASES:
            rule = first_beat.periodic_circulation_settings(
                case_file,
                settings,
                scaled,
                basis=first_beat.PERIODIC_BASES[circulation],
                similar=circulation == "periodic-lv-similar",
                **({} if reference_lv_ml is None else {"reference_lv_ml": reference_lv_ml}),
            )
            factor = rule["sigma"]
        else:
            raise ValueError(f"unknown circulation {circulation!r} for the aortic wall target")
        compliance = system_arterial_compliance(scaled)
    function = "scaled_settings" if circulation == "scaled" else "periodic_circulation_settings"
    return compliance, {
        "circulation": circulation,
        "settings": str(settings),
        "rule": f"first_beat.{function} of the beat (same function, mechanics file and settings)",
        "scale_factor": float(factor),
        **({"reference_lv_ml": float(reference_lv_ml)} if reference_lv_ml is not None else {}),
        "unscaled_sys_art_compli_ml_per_mmhg": unscaled,
    }


class AorticWallLadderError(ValueError):
    """The factor ladder could not be extended to bracket the wall target: a point did not converge
    or the extension bound is reached. ``numbers`` has the target, the declared ladder and the rows
    measured while extending; ``gate`` names which."""

    def __init__(self, gate, message, numbers):
        super().__init__(message)
        self.gate, self.numbers = gate, numbers


def bracket_target(measure_rows, factors, target):
    """Measure the declared ladder ``factors`` as given, then, only if the target lies beyond its
    last point (every converged compliance above ``target``: the wall must be stiffer still),
    extend it upward one point at a time, factor x ``EXTENSION_STEP`` from the last point, and
    stop as soon as the target is bracketed (nothing is measured beyond the bracket). At most
    ``MAXIMUM_EXTENSION_POINTS`` points are added; a point that does not converge, or an
    unbracketed target at the bound, is refused with the numbers (``AorticWallLadderError``). A
    target that is bracketed by the declared ladder takes exactly the path of a plain
    measurement; one above the first point is left to ``choose_factor`` (not bracketed).

    ``measure_rows(factors)`` returns the calibration rows of those factors. Returns
    ``(rows, ladder)``; ``ladder`` is the record of the declared and the added factors."""
    rows = list(measure_rows(list(factors)))
    added = []

    def bracketed():
        compliances = [r["compliance_ml_per_mmhg"] for r in rows if r["measured"]]
        return not compliances or min(compliances) < target

    while not bracketed():
        last = max(r["factor"] for r in rows)
        numbers = {
            "target_wall_compliance_ml_per_mmhg": float(target),
            "declared_factors": [float(f) for f in factors],
            "added_factors": list(added),
            "last_factor": float(last),
            "last_compliance_ml_per_mmhg": min(
                r["compliance_ml_per_mmhg"] for r in rows if r["measured"]
            ),
            "maximum_extension_points": MAXIMUM_EXTENSION_POINTS,
        }
        if len(added) == MAXIMUM_EXTENSION_POINTS:
            raise AorticWallLadderError(
                "wall_ladder_not_bracketed",
                f"aortic wall target {target:.5g} mL/mmHg is not bracketed by the ladder "
                f"extended to factor {last:g} (compliance "
                f"{numbers['last_compliance_ml_per_mmhg']:.5g}); at most "
                f"{MAXIMUM_EXTENSION_POINTS} points are added",
                numbers,
            )
        factor = round(last * EXTENSION_STEP, 6)
        (row,) = measure_rows([factor])
        rows.append(row)
        added.append(factor)
        if not row["measured"]:
            raise AorticWallLadderError(
                "wall_ladder_row_not_converged",
                f"factor {factor:g} did not converge while extending the ladder to bracket "
                f"{target:.5g} mL/mmHg",
                {**numbers, "added_factors": list(added), "not_converged_factor": factor},
            )
    ladder = {
        "declared_factors": [float(f) for f in factors],
        "added_factors": added,
        "factors_measured": [float(r["factor"]) for r in rows if r["measured"]],
        "extension_rule": f"one point at a time, factor x {EXTENSION_STEP:g} from the last point, "
        f"stop when bracketed, at most {MAXIMUM_EXTENSION_POINTS} points",
    }
    return rows, ladder


def resolve_target(sys_art_compli, target=None, share=None):
    """The wall target (mL/mmHg) and the record of how it was set: an absolute ``target`` or a
    ``share`` of ``sys_art_compli``. The aortic lumen coupling needs 0 < target < SysArtCompli
    (``aortic_lumen.py``): anything else is refused here, with the numbers, before the calibration
    and not at the start of the beats."""
    if (target is None) == (share is None):
        raise ValueError("give the wall target or its share of SysArtCompli, not both or neither")
    resolved = float(target) if share is None else float(share) * float(sys_art_compli)
    numbers = {
        "target_wall_compliance_ml_per_mmhg": resolved,
        "sys_art_compli_ml_per_mmhg": float(sys_art_compli),
        "share": None if share is None else float(share),
    }
    if not (np.isfinite(resolved) and 0 < resolved < sys_art_compli):
        raise AorticWallTargetError(
            f"aortic wall target {resolved:.5g} mL/mmHg is not below SysArtCompli "
            f"{sys_art_compli:.5g} mL/mmHg of this case",
            numbers,
        )
    return resolved, {
        "sys_art_compli_ml_per_mmhg": float(sys_art_compli),
        "target_share_of_sys_art_compli": resolved / float(sys_art_compli),
        "target_rule": "absolute" if share is None else "share of SysArtCompli",
    }


def stiffen_parameters(parameters, mask, factor):
    """``parameters`` with the shear and bulk moduli of the masked cells times ``factor``."""
    out = np.array(parameters, copy=True)
    out[np.asarray(mask, bool), MODULI[0] : MODULI[1] + 1] *= factor
    return out


def write_stiffened_case(case_dir, output_dir, mask, factor, record):
    """``output_dir``: ``case/`` and ``launch-prepared/`` of the stiffened case, links otherwise."""
    from cardioforger.components.ct_mesh import first_beat

    case_dir, output_dir = Path(case_dir).resolve(), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    output_dir.mkdir(parents=True)
    for entry in case_dir.iterdir():
        if entry.name not in REPLACED_ENTRIES:
            (output_dir / entry.name).symlink_to(entry)
    (output_dir / "case").mkdir()
    with np.load(case_dir / "case/case.npz") as data:
        arrays = dict(data)
    arrays["parameters"] = stiffen_parameters(arrays["parameters"], mask, factor)
    np.savez(output_dir / "case/case.npz", **arrays)
    metadata = json.loads((case_dir / "case/case.json").read_text())
    metadata[RECORD_KEY] = record
    (output_dir / "case/case.json").write_text(json.dumps(metadata, indent=2) + "\n")
    first_beat.prepare_launch_directory(output_dir)
    return output_dir


def prepare(
    case_dir,
    output_dir,
    target=None,
    *,
    share=None,
    factors=DEFAULT_FACTORS,
    circulation="unmodified",
    device="cuda:0",
    reuse_from=(),
    log=print,
    reference_lv_ml=None,
):
    """Calibrate the factor for ``target`` mL/mmHg wall compliance (or ``share`` of the case's
    SysArtCompli) and write the stiffened case. SysArtCompli is that of the circulation the beat
    runs with (``launch_system_arterial_compliance``; ``circulation`` is the beat's
    ``--circulation``). A target not below it is refused first (``AorticWallTargetError``).

    ``reuse_from``: folders of earlier runs' stiffened cases (``<folder>/<case name>``). The
    calibration (the factor, the wall mask and the wave geometry: about 25 s of solves on a heart)
    is taken from the first whose ``aortic-wall.json`` records the same key (``wall_key``); the
    stiffened case is still written from this case and its record says where the calibration
    came from."""
    from cardioforger.components import aortic_lumen_calibration as calibration
    from cardioforger.core.case import load_case

    case_dir = Path(case_dir).resolve()
    started = time.perf_counter()
    compliance, compliance_source = launch_system_arterial_compliance(
        case_dir, circulation, reference_lv_ml
    )
    target, target_record = resolve_target(compliance, target, share)
    log(
        f"wall target {target:.5g} mL/mmHg = "
        f"{target_record['target_share_of_sys_art_compli']:.4f} x SysArtCompli {compliance:.5g}"
    )
    if reuse_from:
        key = wall_key(case_dir / "case/case.npz", target, compliance, share, factors, circulation)
        found = find_calibration(reuse_from, case_dir.name, key)
        if found is not None:
            return reuse_calibration(case_dir, output_dir, found, key, started, device, log)
    case = load_case(case_dir / "case", device=device)
    mask = calibration.select_wall_cells(case)
    mask_bytes = np.packbits(mask).tobytes()
    log(f"selected {int(mask.sum())} aortic wall cells of {len(mask)}")
    rows, ladder = bracket_target(
        lambda points: calibration.measure(case, mask, points, log=log),
        [float(f) for f in factors],
        target,
    )
    if ladder["added_factors"]:
        log(f"the ladder was extended to bracket the target: {ladder['added_factors']}")
    factor = round(calibration.choose_factor(rows, target), 2)
    from cardioforger.components.ct_mesh import aortic_wave

    wave_arrays, wave_report = aortic_wave.compute(case)
    chosen = calibration.measure(
        case,
        mask,
        [factor],
        log=log,
        segment_volumes=aortic_wave.segment_volume_function(case, wave_arrays),
    )[0]
    if not chosen["measured"]:
        raise RuntimeError(f"factor {factor} did not reach the converged residual")
    wave_report = aortic_wave.add_compliance(
        wave_arrays,
        wave_report,
        chosen["segment_compliance_ml_per_mmhg"],
        chosen["compliance_ml_per_mmhg"],
    )
    volume_ml = float(case.volume.cpu().numpy()[mask].sum() * 1e6)
    record = {
        "status": "EXPERIMENTAL",
        "rule": "face-connected material-40 graph seeded on surface 175, competing with 178 and "
        "130-133 (aortic_lumen_calibration.select_wall_cells); parameters[:, 1:3] times factor",
        "source_case": str(case_dir / "case"),
        "source_case_npz_sha256": file_sha256(case_dir / "case/case.npz"),
        "factor": factor,
        "selected_cells": int(mask.sum()),
        "selected_volume_ml": volume_ml,
        "mask_sha256": hashlib.sha256(mask_bytes).hexdigest(),
        "target_wall_compliance_ml_per_mmhg": float(target),
        **target_record,
        "sys_art_compli_source": compliance_source,
        "measured_wall_compliance_ml_per_mmhg": chosen["compliance_ml_per_mmhg"],
        "reference_lumen_ml": chosen["reference_lumen_ml"],
        "ladder": ladder,
        "calibration": [{k: v for k, v in row.items() if k != "solves"} for row in (*rows, chosen)],
        "calibration_seconds": time.perf_counter() - started,
        "device": str(device),
    }
    record["wave_geometry"] = wave_report
    write_stiffened_case(case_dir, output_dir, mask, factor, record)
    record["wave_geometry"] = aortic_wave.save(wave_arrays, wave_report, output_dir)
    np.save(Path(output_dir) / "aortic-wall-mask.npy", mask)
    record["reuse"] = {
        "key": wall_key(
            case_dir / "case/case.npz", target, compliance, share, factors, circulation
        ),
        "outputs": {name: file_sha256(Path(output_dir) / name) for name in REUSED_FILES},
    }
    (Path(output_dir) / RECORD_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return record


def reuse_calibration(case_dir, output_dir, found, key, started, device, log):
    """The stiffened case of ``case_dir`` from an earlier run's calibration (``wall_key`` equal):
    the factor, mask and wave geometry are the earlier run's, the case is written from this one."""
    import shutil

    folder, earlier = found
    output_dir = Path(output_dir)
    mask = np.load(folder / "aortic-wall-mask.npy")
    case_record = json.loads((folder / "case/case.json").read_text())[RECORD_KEY]
    provenance = {
        "source_case": str(case_dir / "case"),
        "source_case_npz_sha256": file_sha256(case_dir / "case/case.npz"),
        "device": str(device),
        "reused_calibration": {
            "from": str(folder),
            "key": key["key"],
            "calibration_seconds_when_computed": earlier["calibration_seconds"],
        },
    }
    log(f"calibration of the aortic wall taken from {folder}: factor {earlier['factor']}")
    write_stiffened_case(
        case_dir, output_dir, mask, earlier["factor"], {**case_record, **provenance}
    )
    for name in ("aortic-wave.npz", "aortic-wave.json"):
        shutil.copy2(folder / name, output_dir / name)
    np.save(output_dir / "aortic-wall-mask.npy", mask)
    record = {
        **earlier,
        **provenance,
        "calibration_seconds": time.perf_counter() - started,
        "reuse": {
            "key": key,
            "outputs": {name: file_sha256(output_dir / name) for name in REUSED_FILES},
        },
    }
    (output_dir / RECORD_FILE).write_text(json.dumps(record, indent=1) + "\n")
    return record


def wall_key(case_npz, target, compliance, share, factors, circulation):
    """The content key of the calibration: the prepared case file, the resolved target, the
    arterial compliance it was resolved against, the declared ladder, the beat's circulation basis
    and the implementation (``aortic_wall``, ``aortic_wave`` and the calibration module)."""
    from cardioforger.components.ct_mesh import piece_reuse

    implementation = piece_reuse.implementation(
        piece_reuse.running_source_root(),
        ("aortic_wall", "aortic_wave"),
        closure=False,
        files=("cardioforger/components/aortic_lumen_calibration.py",),
    )
    return piece_reuse.make_key(
        "aortic_wall",
        {
            "case_npz_sha256": file_sha256(case_npz),
            "target_wall_compliance_ml_per_mmhg": float(target),
            "sys_art_compli_ml_per_mmhg": float(compliance),
            "share": None if share is None else float(share),
            "factors": [float(f) for f in factors],
            "circulation": circulation,
            "implementation_sha256": implementation["sha256"],
        },
    )


REUSED_FILES = ("aortic-wall-mask.npy", "aortic-wave.npz", "aortic-wave.json")


def find_calibration(folders, case_name, key):
    """``(folder, record)`` of the first earlier stiffened case ``<folder>/<case_name>`` whose
    ``aortic-wall.json`` records this key with the recorded files, else ``None``."""

    for root in folders:
        folder = Path(root) / str(case_name)
        path = folder / RECORD_FILE
        if not path.is_file():
            continue
        record = json.loads(path.read_text())
        reuse = record.get("reuse") or {}
        if (reuse.get("key") or {}).get("key") != key["key"]:
            continue
        outputs = {
            name: file_sha256(folder / name) for name in REUSED_FILES if (folder / name).is_file()
        }
        if outputs == reuse.get("outputs") and set(outputs) == set(REUSED_FILES):
            return folder, record
    return None


def case_record(case_json):
    """The stiffening record of a prepared case's ``case.json``; ``None`` if it has none."""
    return json.loads(Path(case_json).read_text()).get(RECORD_KEY)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    sub = commands.add_parser("prepare")
    sub.add_argument("case_dir", type=Path)
    sub.add_argument("output_dir", type=Path)
    chosen = sub.add_mutually_exclusive_group(required=True)
    chosen.add_argument("--target-wall-compliance", type=float)
    chosen.add_argument(
        "--target-share-of-sys-art-compli",
        type=float,
        help="target as a share of the SysArtCompli of the beat's circulation "
        "(case 250: 0.80 / 1.2225 = 0.6544)",
    )
    sub.add_argument(
        "--circulation",
        default="unmodified",
        help="the beat's --circulation: SysArtCompli is that of the settings it runs with",
    )
    sub.add_argument(
        "--circulation-reference-lv-ml",
        type=float,
        default=None,
        help="the beat's --circulation-reference-lv-ml (periodic-lv only)",
    )
    sub.add_argument("--factors", default=",".join(f"{f:g}" for f in DEFAULT_FACTORS))
    sub.add_argument(
        "--reuse-from",
        type=Path,
        action="append",
        default=[],
        help="a folder of earlier stiffened cases (<folder>/<case>/aortic-wall.json), repeatable: "
        "the calibration is taken from the first whose recorded key equals this run's",
    )
    sub.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    record = prepare(
        args.case_dir,
        args.output_dir,
        args.target_wall_compliance,
        share=args.target_share_of_sys_art_compli,
        factors=[float(f) for f in args.factors.split(",")],
        circulation=args.circulation,
        device=args.device,
        reuse_from=args.reuse_from,
        reference_lv_ml=args.circulation_reference_lv_ml,
    )
    print(
        json.dumps({k: v for k, v in record.items() if k != "calibration"}, indent=1),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
