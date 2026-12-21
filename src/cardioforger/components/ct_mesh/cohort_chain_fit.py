"""Fit stage of ``cohort_chain``: the case 250 template fitted to one front-end target.

    python -m cardioforger.components.ct_mesh.cohort_chain_fit run --case 853 \\
        --frontend FRONTEND_RUN --output FIT_FOLDER [--device cuda:0]
    python -m cardioforger.components.ct_mesh.cohort_chain_fit check --case 853 \\
        --fit-folder FIT_FOLDER --output CHECK_FOLDER

This is the run-folder script ``run_fit.py`` of the fit-robust work as a repository command, with
the recipe unchanged: the template kind and the ``FitConfig`` overrides are read from the
``template250`` preset (``raw_ct_heart.TEMPLATE250_PRESET``) and handed to
``raw_ct_geometry.stage_candidate`` exactly as the script did (native support required, native CT
given). It writes ``FIT_FOLDER/fit/`` (``mesh.npz``, ``geometry.json``, ``morph.json``,
``attachments.json``, ``fitted-native-lumen.json``, ``resources.json``) and, beside it,
``FIT_FOLDER/final.json``: the mesh gates of the fitted heart (dihedral, mean ratio, inversions,
crossing faces, overlap pairs, matched openings) that ``cohort_batch`` reads, and
``FIT_FOLDER/buildable.json``: whether the fitted mesh can be built
(``cohort_chain_report.buildability``: the recipe's mesh gates and the heart stage's own build-side
checks run on ``mesh.npz``). ``check`` makes that record for a fit folder made elsewhere, read only.

The accepted front-end attempt and staged CT are resolved from run.json and checked against
their recorded hashes. The template assets are pinned by the template250 recipe.
"""

from __future__ import annotations

import argparse
import json
import re
import resource
import sys
import time
from pathlib import Path

from cardioforger.core.hashing import file_sha256

TEMPLATE_TARGET = "cardiac/ct-mesh-cohort/morph3/targets/250"
"""Template 250's fit target under the artifact root (``run_fit.py``'s ``M3/250``); its two files
are pinned by the recipe's ``geometry_template_target_*`` sha256."""


class FitInputError(RuntimeError):
    """A named input of the fit is missing or is not the one the recipe pins."""


def frontend_files(frontend_run):
    """Read the exact segmentation used to make this target, including after resume."""
    from . import raw_ct_heart as raw

    run = Path(frontend_run).resolve()
    try:
        manifest = json.loads((run / "run.json").read_text())
        stage = manifest["stages"]["frontend"]
        attempt = stage["attempt"]
        if stage["status"] != "accepted" or not re.fullmatch(r"attempt-[0-9]+", attempt):
            raise FitInputError("FrontendNotAccepted: require an accepted, numbered attempt")
        if (run / "frontend" / attempt).resolve().parent != run / "frontend":
            raise FitInputError("FrontendAttemptOutsideRun")
        artifacts = raw._read_accepted(run, "frontend", stage)
        ct = manifest["inputs"]["ct"]
        path = (run / "inputs" / ct["path"]).resolve()
        if path.parent != run / "inputs":
            raise FitInputError("FrontendCTOutsideRun")
        raw._verify_user_input(path, {k: ct[k] for k in ("bytes", "sha256")}, "CT")
        return {
            **{k: artifacts[k] for k in ("target_npz", "target_json", "native_labels")},
            "native_ct": path,
        }
    except (KeyError, TypeError, AttributeError, OSError, ValueError) as error:
        raise FitInputError(f"InvalidFrontendReceipt: {error}") from error


def template_assets(recipe):
    """The template mesh and template target files, checked against the recipe's sha256."""
    from cardioforger.core.artifacts import artifact_root, data_root

    declared = recipe["assets"]
    target = artifact_root() / TEMPLATE_TARGET
    assets = {
        "geometry_template_mesh": data_root() / declared["geometry_template_mesh"]["path"],
        "geometry_template_target_npz": target / "target.npz",
        "geometry_template_target_json": target / "target.json",
    }
    for key, path in assets.items():
        if not path.is_file():
            raise FitInputError(f"TemplateAssetMissing: {key}: {path}")
        if file_sha256(path) != declared[key]["sha256"]:
            raise FitInputError(f"TemplateAssetChanged: {key}: {path} is not the recipe's file")
    return assets


def mesh_gates(run):
    """The mesh gates of a fit folder's ``fit/`` as ``final_check.py`` of the fit-robust work made
    them (same keys): element quality, inversions, crossings, overlaps, matched openings."""
    import numpy as np

    from . import contract, joint_remesh, morph_audit

    run = Path(run)
    morph = json.loads((run / "morph.json").read_text())
    geometry_path = run / "geometry.json"
    geometry = (
        json.loads(geometry_path.read_text())
        if geometry_path.exists()
        else {"status": "no geometry.json (stage exception)", "refused_gates": {}}
    )
    mesh = dict(np.load(run / "mesh.npz"))
    nodes = mesh["nodes"] * 1e3
    ratio, angle, _ = contract.element_quality(nodes, mesh["cells"])
    p = nodes[mesh["cells"]]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    topology, distances = morph["topology"], morph["distances_mm"]
    resources_path = run / "resources.json"
    resources = (
        json.loads(resources_path.read_text())
        if resources_path.exists()
        else {"wall_s": 0, "max_rss_gb": 0, "gpu_peak_alloc_gb": 0}
    )
    return {
        "run": run.name,
        "stage_status": geometry["status"],
        "refused_gates": list(geometry["refused_gates"]),
        "stock_contract_failed": geometry.get("stock_contract", {}).get("failed"),
        "morph_contract_failed": morph["contract"]["failed"],
        "worst_dihedral_deg": round(float(angle.min()), 3),
        "worst_mean_ratio": round(float(ratio.min()), 4),
        "below_4deg_0.04": int(((ratio < 0.04) | (angle < 4)).sum()),
        "inverted": int((volume <= 0).sum()),
        "crossing_faces": len(joint_remesh.boundary_self_intersections(mesh)),
        "overlap_pairs": morph_audit.self_intersections(nodes, mesh["cells"])["pairs"],
        "openings_matched": sorted(topology["matches"]),
        "unmatched_template_stubs": topology.get("unmatched_template_stubs"),
        "unrepresented_target": [
            (u["label"], u["cut"]) for u in topology.get("unrepresented_target", [])
        ],
        "boundary_clearance": {
            k: (v if not isinstance(v, list) else len(v))
            for k, v in morph.get("boundary_clearance", {}).items()
            if k
            in (
                "accepted",
                "proposed_faces",
                "remaining_faces",
                "neighbour_rings",
                "moved_nodes",
                "maximum_correction_mm",
            )
        },
        "fit_attempts": [
            (q.get("quality_norm"), q.get("contract_failed")) for q in morph.get("fit_attempts", [])
        ],
        "fwd_p95_max": {
            k: [round(v["template_to_target"]["p95"], 2), round(v["template_to_target"]["max"], 1)]
            for k, v in distances.items()
            if isinstance(v, dict) and "template_to_target" in v
        },
        "seconds": {
            "fit": round(morph["seconds"]["fit"]),
            "repair": round(morph["repair_seconds"]) if "repair_seconds" in morph else None,
            "total": round(resources["wall_s"]),
        },
        "rss_gb": round(resources["max_rss_gb"], 1),
        "gpu_gb": round(resources["gpu_peak_alloc_gb"], 1),
    }


def peak_allocated_gb(device):
    """Peak memory allocated on ``device`` (the card the fit ran on, not the current one)."""
    import torch

    return torch.cuda.max_memory_allocated(torch.device(device)) / 1e9


def run(case, frontend_run, output, device="cuda:0"):
    """Fit and repair the template to the case's target; returns the stage receipt of the recipe."""
    from . import raw_ct_geometry as geometry
    from . import raw_ct_heart as heart

    recipe_path = heart.TEMPLATE250_PRESET
    recipe = json.loads(recipe_path.read_text())
    config = recipe["stages"]["geometry"]["config"]
    files = frontend_files(frontend_run)
    assets = template_assets(recipe)
    native_ct = files.pop("native_ct")
    output = Path(output)
    fit_dir = output / "fit"
    print("recipe", recipe_path.name, json.dumps(config), flush=True)
    started = time.time()
    receipt = geometry.stage_candidate(
        files,
        assets,
        device,
        fit_dir,
        native_cuffs=False,
        template=config["template"],
        fit=dict(config["fit"]),
        require_native_support=True,
        native_ct=native_ct,
    )
    resources = {
        "wall_s": time.time() - started,
        "max_rss_gb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6,
        "gpu_peak_alloc_gb": peak_allocated_gb(device),
        "status": receipt["status"],
        "refused_gates": list(receipt.get("refused_gates", {})),
        "recipe": recipe_path.name,
        "recipe_fit": dict(config["fit"]),
    }
    (fit_dir / "resources.json").write_text(json.dumps(resources, indent=1) + "\n")
    if (fit_dir / "mesh.npz").is_file():
        (output / "final.json").write_text(json.dumps(mesh_gates(fit_dir)) + "\n")
    print(json.dumps(resources), flush=True)
    return receipt


def check(case, fit_folder, output):
    """Buildability of an existing fit folder (read only), written to ``output/buildable.json``."""
    from . import cohort_chain_report

    record = cohort_chain_report.buildability(fit_folder, case)
    Path(output).mkdir(parents=True, exist_ok=True)
    (Path(output) / "buildable.json").write_text(json.dumps(record, indent=1, default=float) + "\n")
    print(
        f"case {case}: {record['verdict']}: {sorted(record['gates'])} {sorted(record['unknown'])}"
    )
    return record


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0], allow_abbrev=False)
    commands = parser.add_subparsers(dest="command", required=True)
    fit = commands.add_parser(
        "run", allow_abbrev=False, help="fit the template to a front end, then check buildability"
    )
    fit.add_argument("--case", required=True)
    fit.add_argument("--frontend", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--device", default="cuda:0")
    checker = commands.add_parser(
        "check", allow_abbrev=False, help="buildability of an existing fit folder (read only)"
    )
    checker.add_argument("--case", required=True)
    checker.add_argument("--fit-folder", type=Path, required=True)
    checker.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.command == "run":
        run(args.case, args.frontend, args.output, args.device)
        args.fit_folder = args.output
    record = check(args.case, args.fit_folder, args.output)
    print(
        f"case {args.case}: geometry {record['geometry_status']}, "
        f"report-only findings {record['report_only']}. Anatomical review required."
    )
    return 0 if record["verdict"] == "buildable" else 3


if __name__ == "__main__":
    sys.exit(main())
