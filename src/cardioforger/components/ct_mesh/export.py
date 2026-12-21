"""Export a candidate mesh in the TetGen layout ``core/case.py:prepare_case`` reads (experimental).

Layout of an export directory, as the main-root12 source tree (``source/JPhys``)::

    settings/ultrasound_IV.xml          the settings (paths ``../tetgen/...``, Unit 1e-3 = mm)
    tetgen/heartT4.node                 ``N 3 1 0``; ``id x y z marker`` (mm; marker bits fix x/y/z)
    tetgen/heartT4.ele                  ``M 4 1``; ``id n1 n2 n3 n4 label`` (1-based)
    tetgen/heartT4.sur                  ``K 3 2``; ``id n1 n2 n3 surface surface``
    tetgen/heartT4.bases                ``M 1``; ``id`` + fiber, sheet, normal (9 numbers)
    tetgen/UnloadedState_Final.node     only with an unloaded state (LoadUnloadedState true)
    tetgen/InflatedState.node           only with an inflated state

Ids are 1-based and contiguous (``prepare_case`` asserts it, core/case.py:58-59). The writer
formats like the source files (9 decimals in mm for nodes). ``roundtrip`` exports the arrays of
a prepared case, prepares a case from the exported files and compares it with the original.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh import template_patch
from cardioforger.components.ct_mesh.contract import CandidateMesh, check_mesh
from cardioforger.core.hashing import file_sha256

STATE_FILES = {"unloaded": "UnloadedState_Final.node", "inflated": "InflatedState.node"}
SETTINGS_NAME = "ultrasound_IV.xml"
LOAD_UNLOADED = "<LoadUnloadedState>{}</LoadUnloadedState>"
# arrays of case.npz in the order core/case.py:prepare_case saves them
CASE_ARRAYS = (
    "nodes",
    "original_nodes",
    "original_basis",
    "original_gradient",
    "original_volume",
    "initial_position",
    "cells",
    "gradient",
    "volume",
    "basis",
    "parameters",
    "fixed",
    "triangles",
    "surface_ids",
)


def _node_text(x_m, markers, unit, decimals):
    x = np.asarray(x_m, dtype=np.float64) / unit
    lines = [f"{len(x)} 3 1 0"]
    lines += [
        f"{i + 1} {p[0]:.{decimals}f} {p[1]:.{decimals}f} {p[2]:.{decimals}f} {int(m)}"
        for i, (p, m) in enumerate(zip(x, markers, strict=True))
    ]
    return "\n".join(lines) + "\n"


def write_tetgen(mesh: CandidateMesh, directory, *, unit=1e-3, node_decimals=9, basis_decimals=9):
    """Write the TetGen files of ``mesh`` into a new ``directory``; returns their sha256."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    markers = np.zeros(len(mesh.nodes), np.int64) if mesh.markers is None else mesh.markers
    cells, labels = np.asarray(mesh.cells), np.asarray(mesh.labels)
    if cells.min() < 0 or cells.max() >= len(mesh.nodes):
        raise ValueError("cell indices outside the node range")
    (directory / "heartT4.node").write_text(_node_text(mesh.nodes, markers, unit, node_decimals))
    for key, name in STATE_FILES.items():
        state = getattr(mesh, key)
        if state is not None:
            if state.shape != mesh.nodes.shape:
                raise ValueError(f"{key} state must have the shape of the nodes")
            (directory / name).write_text(_node_text(state, markers, unit, node_decimals))
    lines = [f"{len(cells)} 4 1"] + [
        f"{i + 1} {' '.join(str(int(v) + 1) for v in c)} {int(lab)}"
        for i, (c, lab) in enumerate(zip(cells, labels, strict=True))
    ]
    (directory / "heartT4.ele").write_text("\n".join(lines) + "\n")
    rows = np.asarray(mesh.basis, dtype=np.float64).transpose(0, 2, 1).reshape(len(cells), 9)
    lines = [f"{len(cells)} 1"] + [
        f"{i + 1} " + " ".join(f"{v:.{basis_decimals}f}" for v in row) for i, row in enumerate(rows)
    ]
    (directory / "heartT4.bases").write_text("\n".join(lines) + "\n")
    triangles, ids = np.asarray(mesh.triangles), np.asarray(mesh.surface_ids)
    lines = [f"{len(triangles)} 3 2"] + [
        f"{i + 1} {' '.join(str(int(v) + 1) for v in t)} {int(s)} {int(s)}"
        for i, (t, s) in enumerate(zip(triangles, ids, strict=True))
    ]
    (directory / "heartT4.sur").write_text("\n".join(lines) + "\n")
    return {p.name: file_sha256(p) for p in sorted(directory.iterdir())}


def material_labels(settings):
    """Labels with a ``Mat_<label>`` block in a settings file (what prepare_case looks up)."""
    from cardioforger.core.settings_tree import read_settings

    materials = read_settings(settings).find("Materials")
    if materials is None:
        return set()
    return {int(node.tag[4:]) for node in materials if re.fullmatch(r"Mat_[0-9]+", node.tag)}


def write_settings(template, path, *, load_unloaded):
    """Copy a settings XML; switch the ``LoadUnloadedState`` plugin to ``load_unloaded``.

    The template is not changed otherwise: the paths stay ``../tetgen/...`` and the materials,
    circulation and contact blocks are the template's. A template that already carries the
    wanted value is copied byte for byte (same ``settings_fingerprint``).
    """
    text = Path(template).read_text()
    if not text.lstrip().startswith("<"):
        raise ValueError("the settings template must be the XML (a settings.json is not rewritten)")
    wanted, other = (
        LOAD_UNLOADED.format(str(load_unloaded).lower()),
        LOAD_UNLOADED.format(str(not load_unloaded).lower()),
    )
    if text.count(wanted) + text.count(other) != 1:
        raise ValueError("the template must contain exactly one <LoadUnloadedState> switch")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text.replace(other, wanted))
    return path


def export_candidate(
    mesh: CandidateMesh,
    output,
    settings_template,
    *,
    check=True,
    legacy=False,
    stage="candidate",
    vessels=None,
):
    """Write ``output/{tetgen,settings}`` for ``prepare_case``; returns the manifest.

    ``LoadUnloadedState`` follows the mesh: true when both states are present, false otherwise
    (then ``prepare_case`` starts from the mesh nodes). Refuses a mesh that fails the contract,
    or whose labels lack a ``Mat_<label>`` block in the settings template.
    """
    output = Path(output)
    have_states = mesh.unloaded is not None and mesh.inflated is not None
    if (mesh.unloaded is None) != (mesh.inflated is None):
        raise ValueError("unloaded and inflated states come as a pair")
    missing = sorted(set(np.unique(mesh.labels).tolist()) - material_labels(settings_template))
    if missing:
        raise ValueError(f"labels without a Mat_<label> block in {settings_template}: {missing}")
    cap_binding = None
    if vessels is not None:
        from cardioforger.flow.coarse_flow_geometry import (
            LA_VEIN_CAP_SURFACES,
            PULMONARY_VENOUS_CAPS,
            pulmonary_venous_cap_surfaces,
        )

        cap_binding = {
            "surface_ids": list(vessels.vein_caps(lumen=133)),
            "vessel_table_sha256": vessels.sha256(),
        }
        expected = pulmonary_venous_cap_surfaces({PULMONARY_VENOUS_CAPS: cap_binding})
        actual = set(mesh.surface_ids[np.isin(mesh.surface_ids, LA_VEIN_CAP_SURFACES)].tolist())
        if actual != set(expected):
            raise ValueError(
                f"Declared pulmonary venous caps {expected} differ from the mesh {sorted(actual)}"
            )
    report = None
    if check:
        report = check_mesh(
            mesh, legacy=legacy, stage=stage, **({"vessels": vessels} if vessels else {})
        )
        if report.failures and not report.passed_except_legacy_known:
            names = [c.name for c in report.failures if not c.legacy_known]
            raise ValueError(f"mesh contract failed: {names}")
    files = write_tetgen(mesh, output / "tetgen")
    settings = write_settings(
        settings_template, output / "settings" / SETTINGS_NAME, load_unloaded=have_states
    )
    manifest = {
        "format": "ct-mesh-export-v1",
        "source": mesh.source,
        "nodes": len(mesh.nodes),
        "cells": len(mesh.cells),
        "triangles": len(mesh.triangles),
        "load_unloaded_state": have_states,
        "settings_template": str(settings_template),
        "settings_sha256": file_sha256(settings),
        "tetgen_sha256": files,
        "contract_counts": None if report is None else report.counts(),
    }
    if mesh.pa_ancestry is not None:
        manifest["pa_ancestry"] = mesh.pa_ancestry
    if mesh.pericardial_sac is not None:
        manifest["pericardial_sac"] = mesh.pericardial_sac
    if cap_binding is not None:
        manifest[PULMONARY_VENOUS_CAPS] = cap_binding
    # mouth zones of the declared vessel openings: no pad contact pairs (opening_contact)
    from cardioforger.components.ct_mesh.opening_contact import mouth_exclusion

    manifest["contact_master_exclusion"] = mouth_exclusion(
        mesh.nodes, mesh.triangles, mesh.surface_ids
    )
    (output / "export.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def prepare_exported(output, case_output):
    """``prepare_case`` on an export directory; returns the case directory."""
    from cardioforger.core.case import prepare_case
    from cardioforger.flow.coarse_flow_geometry import PULMONARY_VENOUS_CAPS

    prepare_case(Path(output) / "settings" / SETTINGS_NAME, Path(case_output))
    # The template's pulmonary trunk patch (a material value of the template, see template_patch):
    # recorded in case.json, hence in the checkpoint configuration identity.
    manifest_path = Path(output) / "export.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.is_file() else {}
    template_patch.apply(case_output, ancestry=manifest.get("pa_ancestry"))
    carried = [
        k
        for k in ("pericardial_sac", "contact_master_exclusion", PULMONARY_VENOUS_CAPS)
        if k in manifest
    ]
    if carried:
        metadata_path = Path(case_output) / "case.json"
        metadata = json.loads(metadata_path.read_text())
        metadata.update({k: manifest[k] for k in carried})
        metadata_path.write_text(json.dumps(metadata, indent=2) + "\n")
    return Path(case_output)


def compare_cases(reference, candidate, *, ignore=(), tolerance=0.0):
    """Array-by-array comparison of two ``case.npz``; ``ignore`` names are listed but not judged.

    ``tolerance`` 0 demands exact equality; otherwise the maximum absolute difference.
    """
    result = {}
    with np.load(Path(reference) / "case.npz") as a, np.load(Path(candidate) / "case.npz") as b:
        for key in CASE_ARRAYS:
            x, y = a[key], b[key]
            entry = {"shape": list(x.shape), "dtype_equal": bool(x.dtype == y.dtype)}
            if x.shape != y.shape:
                entry.update(equal=False, max_abs_difference=None, note="shape differs")
            else:
                difference = (
                    float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
                    if x.size
                    else 0.0
                )
                entry.update(
                    exact=bool(np.array_equal(x, y)),
                    max_abs_difference=difference,
                    equal=difference <= tolerance,
                )
            entry["judged"] = key not in ignore
            result[key] = entry
    return result


def compare_columns(reference, candidate, key, columns):
    with np.load(Path(reference) / "case.npz") as a, np.load(Path(candidate) / "case.npz") as b:
        x, y = a[key][:, columns], b[key][:, columns]
    return {
        "columns": list(columns),
        "max_abs_difference": float(np.abs(x - y).max()),
        "exact": bool(np.array_equal(x, y)),
    }


def flow_geometry_summary(case_dir):
    """Coarse-flow boundary geometry of the left heart (flow/coarse_flow_geometry.py) of a case."""
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries_orifice_disks,
    )

    g = prepare_left_heart_boundaries_orifice_disks(Path(case_dir) / "case.npz")
    return {
        "triangles": len(g.triangles),
        "port_areas_mm2": {p.name: p.reference_area_m2 * 1e6 for p in g.ports},
        "boundary_group_hash": hashlib.sha256(g.boundary_group_ids.tobytes()).hexdigest(),
        "owner_hash": hashlib.sha256(g.owner_material_ids.tobytes()).hexdigest(),
        "triangle_hash": hashlib.sha256(g.triangles.tobytes()).hexdigest(),
        "source_node_hash": hashlib.sha256(g.source_node_ids.tobytes()).hexdigest(),
    }


def roundtrip(reference_case, settings_template, output, *, basis_tolerance=1e-8):
    """Export the arrays of ``reference_case`` twice and prepare a case from each export.

    ``with-states``: unloaded/inflated states exported, ``LoadUnloadedState`` true: every array
    of ``case.npz`` is compared with the original. ``without-states``: the mesh geometry only,
    ``LoadUnloadedState`` false: the case must equal the original's ``original_*`` arrays.
    """
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    reference = Path(reference_case)
    mesh = CandidateMesh.from_case(reference / "case.npz")
    report = {"reference_case": str(reference), "settings_template": str(settings_template)}
    # parameters[:, 11] is the Neo-Hooke exponent: stored as 0 by the earlier "upstream"
    # constitutive mode, -1/3 now; load_case overwrites it (core/case.py:187).
    columns = [i for i in range(12) if i != 11]
    for name, with_states in (("with-states", True), ("without-states", False)):
        sub = output / name
        candidate = CandidateMesh(**{**mesh.__dict__})
        if not with_states:
            candidate.unloaded = candidate.inflated = None
        manifest = export_candidate(
            candidate, sub / "export", settings_template, legacy=True, stage="case"
        )
        case = prepare_exported(sub / "export", sub / "case")
        entry = {"export": manifest, "case": str(case)}
        if with_states:
            entry["arrays"] = compare_cases(
                reference, case, ignore=("parameters",), tolerance=basis_tolerance
            )
            entry["parameters_without_column_11"] = compare_columns(
                reference, case, "parameters", columns
            )
            entry["parameters_column_11"] = compare_columns(reference, case, "parameters", [11])
        else:
            entry["arrays_against_original_state_arrays"] = _against_original(
                reference, case, basis_tolerance, columns
            )
        entry["coarse_flow"] = flow_geometry_summary(case)
        report[name] = entry
    report["coarse_flow_of_reference"] = flow_geometry_summary(reference)
    (output / "roundtrip.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def _against_original(reference, case, tolerance, columns):
    """Without states ``prepare_case`` gives nodes = original_nodes etc.; compare to those."""
    pairs = {
        "nodes": "original_nodes",
        "initial_position": "original_nodes",
        "basis": "original_basis",
        "gradient": "original_gradient",
        "volume": "original_volume",
        "original_nodes": "original_nodes",
        "original_basis": "original_basis",
        "original_gradient": "original_gradient",
        "original_volume": "original_volume",
        "cells": "cells",
        "triangles": "triangles",
        "surface_ids": "surface_ids",
        "fixed": "fixed",
    }
    out = {}
    with np.load(Path(reference) / "case.npz") as a, np.load(Path(case) / "case.npz") as b:
        for key, source in pairs.items():
            x, y = a[source], b[key]
            d = (
                float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max())
                if x.shape == y.shape
                else None
            )
            out[key] = {
                "against": source,
                "exact": bool(x.shape == y.shape and np.array_equal(x, y)),
                "max_abs_difference": d,
                "equal": d is not None and d <= tolerance,
            }
        d = float(np.abs(a["parameters"][:, columns] - b["parameters"][:, columns]).max())
        out["parameters_without_column_11"] = {"max_abs_difference": d, "equal": d == 0.0}
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    rt = sub.add_parser("roundtrip", help="export a prepared case, prepare it again, compare")
    rt.add_argument(
        "--case", required=True, help="directory with case.npz (e.g. prepared/mechanics)"
    )
    rt.add_argument(
        "--settings", required=True, help="settings XML (ultrasound_IV.xml) with the materials"
    )
    rt.add_argument("--output", required=True, help="new directory")
    args = parser.parse_args(argv)
    report = roundtrip(args.case, args.settings, args.output)
    json.dump(report, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
