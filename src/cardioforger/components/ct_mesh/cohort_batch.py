"""Batch driver of the template route: fitted hearts in, a case-by-stage table out.

    python -m cardioforger.components.ct_mesh.cohort_batch --output OUT \\
        --case 373=FIT_FOLDER --case 395=FIT_FOLDER ... [--to pad] [--data-root DIR]

For each case, in the order given and one at a time (so one memory cap covers the batch):

1. the status of its fit is read from the fit folder (``fit/geometry.json``: the recipe's stage
   status and the named components it refused) and recorded as it is, never cleared;
2. its seed pack is made from ``FIT_FOLDER/fit/mesh.npz`` (``template_heart.pack_from_fit``, default
   settings) in ``OUT/packs``;
3. ``rebuild --case N --route template`` runs in a child process (heart with the stub pose stage and
   the opening readback, coronary trees behind the QA gate, shell fat, assembly, CPU pad); its
   record is ``OUT/<case>/rebuild/rebuild.json``, its log ``OUT/<case>/rebuild.log``.

A refusal or crash of a case is recorded and the batch goes on. Nothing is repaired or retried.
``OUT/batch.json`` and ``OUT/batch.md`` hold the table: per case and stage the outcome, wall time
and peak memory, for a refusal the stage, the named gate and its numbers, and the refusals binned by
(stage, gate). The data root (``main-root12`` and the case 250 pack) is shared by the cases of the
batch (``--data-root``, default ``OUT/data``; the reference data and the atlas of the checkout's
data root are linked into it, the packs unpack there).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256

from . import ct_inputs, template_defaults, template_heart

MODULE = "cardioforger.components.ct_mesh"
STAGES = ("unpack", "heart", "coronary", "fat", "assembly", "pad")
SHARED_DATA = ("main-root12", "raw-ct-heart-v1")  # reference data and the coronary atlas


PINS_FILE = "pinned-rebuild-configs.json"
"""``configs/``: the per-case rebuild files that are deliberate pins, each with its sha256."""


class ConfigSourceError(RuntimeError):
    """A per-case rebuild file exists that the list of deliberate pins does not vouch for."""


def config_for(case, configs_dir=None):
    """Where the rebuild configuration of ``case`` comes from, decided before anything runs.

    ``{"source": "listed pin", "file": ..., "sha256": ...}`` when ``configs/rebuild-case<N>-
    template.json`` exists and is listed in ``configs/pinned-rebuild-configs.json`` with the
    same sha256; ``{"source": "default set", "sha256": ...}`` (the sha256 of the canonical JSON of
    ``template_defaults.default_set``) when the case has no per-case file. A per-case file that is
    not listed, or whose sha256 differs from the list, is a ``ConfigSourceError`` (never a silent
    choice between the file and the default set)."""
    case = str(case)
    configs = Path(configs_dir) if configs_dir else Path(__file__).parent / "configs"
    name = f"rebuild-case{case}-template.json"
    path = configs / name
    pins = {}
    listing = configs / PINS_FILE
    if listing.is_file():
        pins = json.loads(listing.read_text()).get("pins", {})
    if path.is_file():
        entry = pins.get(case)
        if not entry or entry.get("file") != name:
            raise ConfigSourceError(
                f"per-case rebuild file exists but is not a listed pin: {path} (list: {listing})"
            )
        found = file_sha256(path)
        if found != entry["sha256"]:
            raise ConfigSourceError(
                f"per-case rebuild file exists but is not a listed pin: {path} has sha256 "
                f"{found}, the list has {entry['sha256']}"
            )
        return {"source": "listed pin", "file": str(path), "sha256": found}
    import hashlib

    identity = hashlib.sha256(
        json.dumps(template_defaults.default_set(case), sort_keys=True).encode()
    ).hexdigest()
    return {"source": "default set", "file": None, "sha256": identity}


def fit_status(fit):
    """What the fit folder says about the fit: the recipe's stage status, the named components
    it refused (``fit/geometry.json``) and the mesh gates (``final.json``). Missing files are
    unknown, not a pass."""
    fit = Path(fit)
    status = {"folder": str(fit)}
    geometry = fit / "fit" / "geometry.json"
    if geometry.is_file():
        record = json.loads(geometry.read_text())
        status.update(stage_status=record.get("status"), refused_gates=record.get("refused_gates"))
    else:
        status.update(stage_status="unknown (no fit/geometry.json)", refused_gates=None)
    final = fit / "final.json"
    if final.is_file():
        record = json.loads(final.read_text())
        status["mesh_gates"] = {
            key: record.get(key)
            for key in (
                "worst_dihedral_deg",
                "worst_mean_ratio",
                "below_4deg_0.04",
                "inverted",
                "crossing_faces",
                "overlap_pairs",
                "openings_matched",
                "unrepresented_target",
            )
        }
    return status


def _notes(case_dir, receipt):
    """Short facts per stage from the rebuild record and its stage outputs."""
    notes = {}
    stages = receipt.get("stages", {})
    heart = stages.get("heart", {})
    if heart.get("stub_pose"):
        notes["heart"] = {"stub_pose": heart["stub_pose"].get("outcome")}
        if heart["stub_pose"].get("gate"):
            notes["heart"]["stub_pose_gate"] = heart["stub_pose"]["gate"]
    shape = heart.get("tricuspid_hinge")
    if shape and shape.get("warnings"):
        notes.setdefault("heart", {})["tricuspid_hinge_warnings"] = {
            "warnings": shape["warnings"],
            "min_over_max": shape["plan_radius_mm"]["min_over_max"],
        }
    selection = case_dir / "rebuild" / "coronary" / "coronary-selection.json"
    if selection.is_file():
        record = json.loads(selection.read_text())
        notes["coronary"] = {
            "chosen_seed": record["chosen_seed"],
            "sinus_connected": record["chosen_sinus_connected"],
            "seeds_qa_pass": {
                str(o["seed"]): o.get("qa", {}).get("pass") for o in record["outcomes"]
            },
        }
    pipeline = next((case_dir / "rebuild" / "preparation").glob("*/pipeline.json"), None)
    if pipeline:
        record = json.loads(pipeline.read_text())
        ladder = record.get("pad", {}).get("floor_ladder") or [{}]
        notes["pad"] = {
            "contact_coverage": ladder[-1].get("coverage"),
            "coverage_target": 0.955,
            "candidate_contract": record.get("contract_candidate", {}).get("counts"),
            "candidate_contract_failed": record.get("contract_candidate", {}).get("failed"),
            "mesh_size_with_pad": record.get("mesh_size_with_pad"),
        }
    return notes


def case_row(case, case_dir, exit_code, fit, pack_error=None):
    """The table row of one case from its rebuild record (or the lack of one)."""
    case_dir = Path(case_dir)
    record_path = case_dir / "rebuild" / "rebuild.json"
    row = {"case": str(case), "fit": fit, "exit_code": exit_code, "stages": {}}
    if pack_error:
        row["stages"] = {name: {"outcome": "not run"} for name in STAGES}
        row["refusing_stage"], row["refusing_gate"] = "pack", "seed pack"
        row["refusal"] = {"message": pack_error}
        return row
    receipt = json.loads(record_path.read_text()) if record_path.is_file() else {}
    done = receipt.get("stages", {})
    failed = receipt.get("failed_stage") or {}
    detail = receipt.get("error_detail") or {}
    refusing = failed.get("stage")
    if receipt.get("error") and not refusing:  # outside a measured stage: the first stage not done
        refusing = next((name for name in STAGES if name not in done), None)
    if not receipt:
        refusing = "unpack"
        detail = {"type": "no record", "message": f"rebuild exited {exit_code} without a record"}
    notes = _notes(case_dir, receipt)
    for name in STAGES:
        if name in done:
            row["stages"][name] = {
                "outcome": "ok",
                "wall_s": round(done[name]["wall_s"]),
                "peak_rss_mb": done[name].get("peak_rss_mb"),
                **notes.get(name, {}),
            }
        elif name == refusing:
            row["stages"][name] = {
                "outcome": "refused",
                "wall_s": failed.get("wall_s"),
                "peak_rss_mb": failed.get("peak_rss_mb"),
                "gate": detail.get("gate") or detail.get("type"),
                "numbers": detail.get("numbers"),
                "message": detail.get("message"),
            }
        else:
            row["stages"][name] = {"outcome": "not run"}
    if refusing:
        row["refusing_stage"] = refusing
        row["refusing_gate"] = row["stages"][refusing]["gate"]
    row["wall_s_total"] = receipt.get("wall_s_total")
    row["config"] = receipt.get("config_resolved_from") or receipt.get("config")
    row["rebuild_record"] = str(record_path) if record_path.is_file() else None
    return row


def bins(rows):
    """Refusals binned by (stage, gate): {"stage / gate": [cases]}."""
    out = {}
    for row in rows:
        if row.get("refusing_stage"):
            key = f"{row['refusing_stage']} / {row['refusing_gate']}"
            out.setdefault(key, []).append(row["case"])
    return out


def _cell(stage):
    if stage["outcome"] == "ok":
        memory = stage.get("peak_rss_mb")
        return f"ok {stage['wall_s']} s" + (f" / {memory / 1000:.1f} GB" if memory else "")
    if stage["outcome"] == "refused":
        return f"REFUSED: {stage['gate']}"
    return "-"


def markdown(rows):
    """The case-by-stage table and the refusal bins."""
    lines = [
        "| case | fit status | " + " | ".join(STAGES) + " | pad contact | notes |",
        "|---|---|" + "---|" * (len(STAGES) + 2),
    ]
    for row in rows:
        status = row["fit"].get("stage_status")
        pad = row["stages"]["pad"]
        coverage = pad.get("contact_coverage")
        coronary = row["stages"]["coronary"]
        notes = []
        if coronary.get("outcome") == "ok" and "sinus_connected" in coronary:
            sinus = "connected" if coronary["sinus_connected"] else "withheld"
            notes.append(f"seed {coronary['chosen_seed']}, sinus {sinus}")
        stub = row["stages"]["heart"].get("stub_pose")
        if stub:
            notes.append(f"stub pose {stub}")
        hinge = row["stages"]["heart"].get("tricuspid_hinge_warnings")
        if hinge:
            notes.append(
                f"{', '.join(hinge['warnings'])} (tricuspid hinge min over max "
                f"{hinge['min_over_max']:.2f})"
            )
        lines.append(
            f"| {row['case']} | {status} | "
            + " | ".join(_cell(row["stages"][name]) for name in STAGES)
            + f" | {'' if coverage is None else f'{100 * coverage:.2f} %'} | {'; '.join(notes)} |"
        )
    lines += ["", "Refusals by stage and gate:", ""]
    binned = bins(rows)
    if not binned:
        lines.append("none")
    for key, cases in binned.items():
        lines.append(f"- {key}: {', '.join(cases)}")
    for row in rows:
        if row.get("refusing_stage"):
            refusal = row["stages"].get(row["refusing_stage"]) or row.get("refusal", {})
            text = str(refusal.get("message"))[:300]
            numbers = f" numbers {refusal['numbers']}" if refusal.get("numbers") else ""
            lines.append(f"- case {row['case']}, {row['refusing_stage']}: {text}{numbers}")
    lines += ["", "Fit status as recorded by the recipe (not cleared here):", ""]
    for row in rows:
        lines.append(
            f"- {row['case']}: {row['fit'].get('stage_status')}, {row['fit'].get('refused_gates')}"
        )
    return "\n".join(lines) + "\n"


def run_case(case, fit, output, *, data_root, to="pad", template=None, exclude=(), log=print):
    """One case: fit status, seed pack, rebuild in a child process. Returns its table row."""
    output = Path(output)
    case_dir = output / str(case)
    case_dir.mkdir(parents=True, exist_ok=True)
    status = fit_status(fit)
    pack_dir = output / "packs" / ct_inputs.data_name(case, "inputs")
    pack_error = None
    started = time.time()
    try:
        status["config"] = config_for(case)
    except ConfigSourceError as error:
        log(f"case {case}: refused before the pack: {error}")
        row = case_row(case, case_dir, None, status, f"ConfigSourceError: {error}")
        row["refusing_stage"], row["refusing_gate"] = "config", "config source"
        return row
    try:
        if not (pack_dir / ct_inputs.INDEX).is_file():
            manifest = template_heart.pack_from_fit(case, fit, pack_dir, template=template, log=log)
        else:
            manifest = ct_inputs.read_manifest(pack_dir, case=str(case))
        status["pack"] = {
            "dir": str(pack_dir),
            "version": manifest["version"],
            "payload_bytes": sum(e["payload"]["bytes"] for e in manifest["files"]),
        }
    except Exception as error:  # a fit that does not make a pack is a refusal of this case
        pack_error = f"{type(error).__name__}: {error}"
        log(f"case {case}: seed pack refused: {pack_error}")
    code = None
    if not pack_error:
        command = [
            sys.executable, "-m", f"{MODULE}.rebuild", "--case", str(case), "--route", "template",
            "--input-package", str(pack_dir), "--output", str(case_dir / "rebuild"), "--to", to,
        ]  # fmt: skip
        for item in exclude:  # SEED=RECEIPT: trees that a later stage refused (rebuild.py)
            command += ["--exclude-coronary-seed", item]
        environment = {**os.environ, "CARDIOFORGER_DATA": str(data_root)}
        log("$ " + " ".join(command))
        with (case_dir / "rebuild.log").open("w") as stream:
            code = subprocess.run(
                command, stdout=stream, stderr=subprocess.STDOUT, env=environment
            ).returncode
        log(f"case {case}: rebuild exited {code} in {time.time() - started:.0f} s")
    return case_row(case, case_dir, code, status, pack_error)


def run_batch(cases, output, *, data_root=None, to="pad", template=None, exclude=(), log=print):
    """The cases (a list of (case, fit folder)) in order; writes ``batch.json`` and ``batch.md``
    after every case, so an interrupted batch leaves what it has."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    from cardioforger.core.artifacts import data_root as current_data_root

    data_root = Path(data_root or output / "data")
    data_root.mkdir(parents=True, exist_ok=True)
    for shared in SHARED_DATA:  # big inputs of the checkout's data root are linked, not copied
        source = current_data_root() / shared
        if source.exists() and not (data_root / shared).exists() and source != data_root / shared:
            (data_root / shared).symlink_to(source)
    rows = []
    for case, fit in cases:
        try:
            row = run_case(
                case,
                fit,
                output,
                data_root=data_root,
                to=to,
                template=template,
                exclude=exclude,
                log=log,
            )
        except Exception as error:  # nothing stops the batch
            row = case_row(
                case,
                output / str(case),
                None,
                {"folder": str(fit)},
                f"{type(error).__name__}: {error}",
            )
        rows.append(row)
        document = {"to": to, "data_root": str(data_root), "cases": rows, "bins": bins(rows)}
        (output / "batch.json").write_text(json.dumps(document, indent=1, default=float) + "\n")
        (output / "batch.md").write_text(markdown(rows))
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--case", action="append", required=True, metavar="N=FIT_FOLDER", help="repeat per case"
    )
    parser.add_argument("--to", default="pad", choices=STAGES)
    parser.add_argument("--data-root", type=Path, help="shared data root (default OUT/data)")
    parser.add_argument("--template", type=Path)
    parser.add_argument(
        "--exclude-coronary-seed",
        action="append",
        default=[],
        metavar="SEED=RECEIPT",
        help="do not try this seed of the coronary ladder (its tree was refused by a later stage; "
        "the receipt is recorded); given to every case of this call",
    )
    args = parser.parse_args(argv)
    cases = []
    for item in args.case:
        case, _, fit = item.partition("=")
        if not case.isdigit() or not fit:
            parser.error(f"--case wants N=FIT_FOLDER, not {item!r}")
        cases.append((case, Path(fit)))
    rows = run_batch(
        cases,
        args.output,
        data_root=args.data_root,
        to=args.to,
        template=args.template,
        exclude=tuple(args.exclude_coronary_seed),
        log=lambda *a: print(*a, flush=True),
    )
    print((args.output / "batch.md").read_text())
    return 0 if all(not r.get("refusing_stage") for r in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
