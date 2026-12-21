"""Fit an automatic CT target with one pinned universal structural template."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from cardioforger.core.hashing import file_sha256

from . import morph, morph_audit, morph_eval, morph_target, morph_template, morph_topology
from .build import distal_vessel_end_nodes
from .joint_remesh import boundary_faces, require_boundary_checker, surface_self_intersections
from .joint_vessel import boundary_loops
from .morph_fit import FitConfig

TEMPLATE_KINDS = ("universal", "case250")
# Settings a recipe may not override: the device is pinned per run and the quality guard is part
# of the geometry contract.
FIT_LOCKED = ("device", "guard")

ASSET_KEYS = (
    "geometry_template_mesh",
    "geometry_template_target_npz",
    "geometry_template_target_json",
)
FRONTEND_KEYS = ("target_npz", "target_json")
ASSEMBLY_PENDING = {"surface_161_pad_face", "reference_states", "materials_defined"}
VESSEL_SURFACES = {**morph_template.ART_OUT, **morph_template.ALL_CAPS}
NAMED_CUTS = {
    "AO": "aorta",
    "PA": "pulmonary_artery",
    "SVC": "superior_vena_cava",
    "IVC": "inferior_vena_cava",
    **dict.fromkeys(morph_template.CAPS_LA, "pulmonary_vein"),
}


# Phase signature of the CT (report only): the pipeline takes the scan as the diastolic reference.
# LV cavity over LV myocardium is 1.00 on case 250 and 0.95 to 1.17 on every heart fitted so far
# except the two systolic scans (0.65 and 0.51); the left atrium over the left ventricle is 0.65 on
# case 250 and 0.36 to 0.85 on the standard candidates, 0.93 and above on the large-atrium hearts.
PHASE_LV_OVER_MYOCARDIUM_MIN = 0.85
PHASE_LA_OVER_LV_MAX = 0.85


def phase_signature(canonical_ml):
    """Volume ratios of the CT segmentation (``target.meta['canonical_ml']``, mL) and the status:
    ``unknown`` (a volume is missing), ``systolic_like`` (LV cavity over LV myocardium under the
    minimum), ``large_atrium`` (left atrium over left ventricle over the maximum) or ``standard``.
    Report only: nothing refuses."""
    if not canonical_ml or any(k not in canonical_ml for k in ("LV", "LV_MYO", "LA", "RA", "RV")):
        return {"status": "unknown"}  # missing data is unknown, never a pass
    lv, myo = float(canonical_ml["LV"]), float(canonical_ml["LV_MYO"])
    la, ra, rv = float(canonical_ml["LA"]), float(canonical_ml["RA"]), float(canonical_ml["RV"])
    ratios = {
        "lv_over_lv_myocardium": lv / myo if myo else None,
        "la_over_lv": la / lv if lv else None,
        "ra_over_rv": ra / rv if rv else None,
        "rv_over_lv": rv / lv if lv else None,
    }
    status = "standard"
    if ratios["lv_over_lv_myocardium"] is not None and (
        ratios["lv_over_lv_myocardium"] < PHASE_LV_OVER_MYOCARDIUM_MIN
    ):
        status = "systolic_like"
    elif ratios["la_over_lv"] is not None and ratios["la_over_lv"] > PHASE_LA_OVER_LV_MAX:
        status = "large_atrium"
    return {
        "volumes_ml": {"LV": lv, "LV_MYO": myo, "LA": la, "RA": ra, "RV": rv},
        "ratios": ratios,
        "limits": {
            "lv_over_lv_myocardium_min": PHASE_LV_OVER_MYOCARDIUM_MIN,
            "la_over_lv_max": PHASE_LA_OVER_LV_MAX,
        },
        "status": status,
    }


def fit_config(device, overrides=None):
    """The geometry stage's fit settings: the stock ones plus named ``FitConfig`` overrides."""
    overrides = dict(overrides or {})
    unknown = sorted(set(overrides) - set(FitConfig.__dataclass_fields__))
    locked = sorted(set(overrides) & set(FIT_LOCKED))
    if unknown or locked:
        raise ValueError(f"unknown fit settings {unknown}; locked fit settings {locked}")
    return FitConfig(device=device, **{"tissue_owned_epicardium": True, **overrides})


def _load_template(kind, mesh_path, template_target):
    """The pinned template of the stage: its markers and the target of its own case."""
    if kind not in TEMPLATE_KINDS:
        raise ValueError(f"unknown geometry template {kind!r}; kinds: {', '.join(TEMPLATE_KINDS)}")
    if kind == "case250":
        from .morph_t250 import Template250

        tpl = Template250.load(mesh_path, template_target)
        markers = {"archived_fixed_node_count": len(tpl.vessel_end_nodes)}
        # the file's own markers are candidates (arch-branch domes included); the current rule
        # keeps those on a terminal section
        tpl.vessel_end_nodes = distal_vessel_end_nodes(
            tpl.nodes,
            tpl.cells,
            tpl.labels,
            tpl.tris,
            tpl.ids,
            tpl.closure,
            ends=tpl.vessel_end_nodes,
            report=markers,
        )
        return tpl, markers
    tpl = morph_template.Template.load(mesh_path)
    markers = {"archived_fixed_node_count": len(tpl.vessel_end_nodes)}
    tpl.vessel_end_nodes = distal_vessel_end_nodes(
        tpl.nodes, tpl.cells, tpl.labels, tpl.tris, tpl.ids, tpl.closure, report=markers
    )
    return tpl, markers


def _identity(path: Path) -> dict:
    return {"path": str(path), "sha256": file_sha256(path)}


def _write(path: Path, payload: dict) -> None:
    path.write_text(json.dumps(morph_target._jsonable(payload), indent=2, allow_nan=False) + "\n")


def _surfaces(tpl, names, nodes_mm):
    surfaces = {}
    for name, surface_id in names.items():
        rows = np.flatnonzero(tpl.ids == surface_id)
        triangles = tpl.tris[rows]
        loops = boundary_loops(triangles)
        areas, normals = morph_template.triangle_area_normal(nodes_mm, triangles)
        total = float(areas.sum())
        area_vector = areas @ normals
        projected_net_area = float(np.linalg.norm(area_vector))
        normal = area_vector / projected_net_area if projected_net_area else None
        centre = (areas @ nodes_mm[triangles].mean(axis=1)) / total if total else None
        projected_areas = areas * (normals @ normal) if normal is not None else None
        departures = (
            (nodes_mm[np.unique(triangles)] - centre) @ normal if normal is not None else None
        )
        surfaces[name] = {
            "surface_id": surface_id,
            "triangle_rows": rows.tolist(),
            "rim_node_loops": [loop.tolist() for loop in loops],
            "area_mm2": total,  # Older consumers use the summed three-dimensional surface.
            "summed_triangle_surface_area_mm2": total,
            "net_signed_projected_area_mm2": projected_net_area if normal is not None else None,
            "summed_absolute_projected_triangle_area_mm2": (
                float(np.abs(projected_areas).sum()) if projected_areas is not None else None
            ),
            "triangles_opposed_to_projection_normal": (
                int((projected_areas < 0).sum()) if projected_areas is not None else None
            ),
            "max_absolute_distance_to_projection_plane_mm": (
                float(np.abs(departures).max()) if departures is not None else None
            ),
            "centre_lps_mm": centre,
            "normal_lps": normal,
        }
    return surfaces


def _source_support(vessels, report, target):
    matches = report["topology"]["matches"]
    available_cuts = target.meta["cuts"]
    missing = []
    for vessel, record in vessels.items():
        match_name = f"{vessel}_outlet" if vessel in morph_template.ART_OUT else vessel
        match = matches.get(match_name)
        cut_idx = match["cut_index"] if match is not None else None
        cut = available_cuts[cut_idx] if cut_idx is not None else None
        if cut is None or cut["name"] != NAMED_CUTS[vessel]:
            record.update(source_support="template_only_or_unnamed_cut", target_cut_index=cut_idx)
            missing.append(vessel)
            continue
        record.update(
            source_support="matched_named_target_cut",
            target_cut_index=int(cut_idx),
            target_cut_name=cut["name"],
        )
        if vessel in morph_template.CAPS_LA:
            record["target_cut_members"] = match["merged_cut_indices"]
            record["vein_assignment"] = match["plan"]
    return missing


def _unresolved_vein_topology(vessels, report):
    index_use = {}
    combined = []
    for name in morph_template.CAPS_LA:
        members = vessels[name].get("target_cut_members", [])
        if len(members) > 1:
            combined.append(name)
        for index in members:
            index_use.setdefault(index, []).append(name)
    return {
        "combined_openings": combined,
        "split_openings": [names for names in index_use.values() if len(names) > 1],
        "unrepresented": report["vessel_plan"]["unrepresented"],
    }


def _attachment_patency(vessels, valves, report):
    """Require observed patency on every matched named port and four target valve paths."""
    audit = report["audit"]
    openings = {opening["index"]: opening for opening in audit["openings"]}
    paths = {path["name"]: path["min_ratio"] for path in audit["patency"]}
    issues = {}

    def check(name, record, measured, limit):
        record["patency"] = {"minimum_open_fraction": measured, "limit": limit}
        if measured is None or measured < limit:
            issues[name] = record["patency"]

    for name, record in vessels.items():
        row = openings.get(record["target_cut_index"], {})
        check(
            name, record, row.get("min_ratio"), morph_audit.LIMITS["represented_vessel_min_ratio"]
        )
    for name, valve_paths, region in (
        ("mitral", ("mitral_orifice",), "patency_min_ratio"),
        ("tricuspid", ("tricuspid_orifice",), "patency_min_ratio"),
        ("aortic", ("aortic_LV_outflow", "aortic_root"), "outflow_patency_min_ratio"),
        ("pulmonary", ("pulmonary_RV_outflow", "pulmonary_root"), "outflow_patency_min_ratio"),
    ):
        readings = {path: paths.get(path) for path in valve_paths}
        valves[name]["path_open_fractions"] = readings
        measured = None if None in readings.values() else min(readings.values())
        check(name, valves[name], measured, morph_audit.LIMITS[region])
    return issues


def stage_candidate(
    files,
    assets,
    device,
    output_dir,
    *,
    native_cuffs=False,
    require_native_support=False,
    native_ct=None,
    template="universal",
    fit=None,
):
    """Fit, audit and retain evidence even when geometry is withheld.

    ``template`` selects the pinned template kind: ``universal`` (the structural template of the
    stock recipe) or ``case250`` (the finished case 250 heart with its long vessel tubes);
    ``fit`` names ``FitConfig`` overrides."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    required = (
        (*FRONTEND_KEYS, "native_labels")
        if native_cuffs or require_native_support or native_ct is not None
        else FRONTEND_KEYS
    )
    files = {key: Path(files[key]) for key in required}
    assets = {key: Path(assets[key]) for key in ASSET_KEYS}
    source = {key: _identity(path) for key, path in {**files, **assets}.items()}
    if native_ct is not None:
        source["native_ct"] = _identity(Path(native_ct))
    target = morph_target.Target.load_files(files["target_npz"], files["target_json"])
    receipt_path = out / "geometry.json"
    receipt = {
        "schema": "raw-ct-geometry-v1",
        "source_assets": source,
        "target_case": target.case,
        "target_schema": target.meta["schema"],
        "target_grid": {"origin_ras_mm": target.origin, "spacing_mm": target.h},
        "candidate_frame": "LPS metres",
        "template_kind": template,
        "fit_overrides": dict(fit or {}),
        "phase_signature": phase_signature(target.meta.get("canonical_ml")),
    }
    if target.meta["coverage"]["rejected"]:
        receipt.update(status="withheld", refused_gates={"coverage": target.meta["coverage"]})
        _write(receipt_path, receipt)
        return receipt

    if native_cuffs:
        from . import native_cuff_sections

        plan_path = out / "native-cuffs.json"
        try:
            target.meta["native_cuff_anchors"] = native_cuff_sections.preflight(
                files["native_labels"],
                files["target_json"],
                plan_path,
                target_arrays=files["target_npz"],
            )
            receipt["native_cuff_plan"] = _identity(plan_path)
        except ValueError as error:
            if plan_path.is_file():
                receipt["native_cuff_plan"] = _identity(plan_path)
            receipt.update(status="withheld", refused_gates={"native_cuff_plan": str(error)})
            _write(receipt_path, receipt)
            return receipt

    try:
        require_boundary_checker()
    except RuntimeError as error:
        receipt.update(
            status="withheld", refused_gates={"boundary_checker_unavailable": str(error)}
        )
        _write(receipt_path, receipt)
        return receipt
    template_mesh = assets["geometry_template_mesh"]
    universal_target = morph_target.Target.load_files(
        assets["geometry_template_target_npz"], assets["geometry_template_target_json"]
    )
    tpl, template_markers = _load_template(template, template_mesh, universal_target)
    morph_topology.attach_laa(tpl, universal_target)
    report = morph.run_case(
        target.case,
        out,
        fit_config(device, fit),
        template=tpl,
        template_path=template_mesh,
        target=target,
        figures=False,
        vessel_plan="lite",
    )

    mesh_path = out / "mesh.npz"
    with np.load(mesh_path, allow_pickle=False) as loaded:
        mesh = dict(loaded)
    nodes_mm = mesh["nodes"] * 1e3
    final_markers = {}
    tpl.vessel_end_nodes = distal_vessel_end_nodes(
        nodes_mm,
        tpl.cells,
        tpl.labels,
        tpl.tris,
        tpl.ids,
        tpl.closure,
        ends=tpl.vessel_end_nodes if template == "case250" else (),
        report=final_markers,
    )
    if not np.array_equal(mesh["vessel_end_nodes"], tpl.vessel_end_nodes):
        mesh["vessel_end_nodes"] = tpl.vessel_end_nodes
        np.savez_compressed(mesh_path, **mesh)
    contract = morph_eval.contract_report(tpl, nodes_mm)
    exterior, _ = boundary_faces(mesh["cells"])
    crossed = surface_self_intersections(nodes_mm, exterior).tolist()
    vessels = _surfaces(tpl, VESSEL_SURFACES, nodes_mm)
    valves = _surfaces(tpl, morph_template.DISKS, nodes_mm)
    unsupported = _source_support(vessels, report, target)
    missing_patency = _attachment_patency(vessels, valves, report)
    _write(out / "attachments.json", {"vessels": vessels, "valves": valves})
    refused = {}
    if contract["failed"]:
        refused["stock_mesh_contract"] = contract["failed"]
    geometry_unknown = sorted(set(contract["unknown"]) - ASSEMBLY_PENDING)
    if geometry_unknown:
        refused["unmeasured_geometry_contract"] = geometry_unknown
    if not report["boundary_clearance"]["accepted"]:
        refused["morph_boundary_clearance"] = "candidate repair introduced boundary crossings"
    if crossed:
        refused["boundary_self_intersections"] = crossed
    if report["audit"]["self_intersections"]["pairs"]:
        refused["nonadjacent_tetrahedron_overlaps"] = report["audit"]["self_intersections"]["pairs"]
    failed_fits = [
        key
        for key, value in report["audit"]["checks"].items()
        if value["status"] in {"fail", "unknown"}
    ]
    if failed_fits:
        refused["stock_fit_checks"] = failed_fits
    exposed = (
        morph_eval.exposed_lv_blood(
            target, native_ct=native_ct, native_labels=files["native_labels"]
        )
        if native_ct is not None
        else report["exposed_lv_blood"]
    )
    if exposed["unresolved_face_count"]:
        refused["unresolved_exposed_lv_blood"] = exposed["unresolved_area_mm2"]
    if unsupported:
        refused["missing_named_target_cuts"] = unsupported
    if missing_patency:
        refused["attachment_patency"] = missing_patency
    if require_native_support:
        from . import native_cuff_sections

        evidence = out / "fitted-native-lumen.json"
        support = native_cuff_sections.verify_fitted_outlets(
            files["native_labels"],
            vessels,
            evidence,
            junctions_lps_mm={key: nodes_mm[ring] for key, ring in tpl.rings.items()}
            if template == "case250"
            else None,
        )
        receipt["native_outlet_evidence"] = _identity(evidence)
        if native_ct is not None:
            ct = native_cuff_sections.read_nifti(Path(native_ct))
            receipt["disk_attenuation_for_review"] = {
                name: native_cuff_sections.disk_attenuation(ct, nodes_mm[tpl.tris[tpl.ids == sid]])
                for name, sid in VESSEL_SURFACES.items()
            }
        missing_support = {
            name: result["status"]
            for name, result in support["outlets"].items()
            if result["status"] != "source_supported"
        }
        if missing_support:
            refused["fitted_pressure_outlet_native_lumen"] = missing_support
    vein_topology = _unresolved_vein_topology(vessels, report)
    if any(vein_topology.values()):
        refused["unresolved_pulmonary_vein_topology"] = vein_topology
    ambiguous_rims = [
        name for name, item in (vessels | valves).items() if len(item["rim_node_loops"]) != 1
    ]
    if ambiguous_rims:
        refused["attachment_rims"] = ambiguous_rims
    receipt.update(
        status="withheld" if refused else "verified",
        refused_gates=refused,
        fitted_mesh=_identity(mesh_path),
        scope=(
            "Structural fit, indexed pressure boundaries and native outlet windows"
            if require_native_support
            else "Structural fit and indexed pressure-boundary geometry"
        ),
        stock_contract=contract,
        exposed_lv_blood=exposed,
        pending_stock_checks=sorted(set(contract["unknown"]) & ASSEMBLY_PENDING),
        pending_assembly_checks=["patient fibre field", "finite mechanical leaflet assembly"],
        distal_markers={"template": template_markers, "candidate": final_markers},
        geometry_measurements={
            "boundary_triangles_in_self_intersections": len(crossed),
            "nonadjacent_tetrahedron_overlap_pairs": report["audit"]["self_intersections"]["pairs"],
        },
    )
    _write(receipt_path, receipt)
    return receipt


def run(stage_input, output_dir):
    """Run the geometry stage of the raw CT heart orchestrator."""
    from .raw_ct_heart import StageRefusal

    out = Path(output_dir)
    native_cuffs = stage_input.config.get("native_cuffs", False)
    receipt = stage_candidate(
        stage_input.upstream["frontend"],
        stage_input.assets,
        stage_input.device,
        out,
        native_cuffs=native_cuffs,
        require_native_support=True,
        native_ct=stage_input.ct,
        template=stage_input.config.get("template", "universal"),
        fit=stage_input.config.get("fit"),
    )
    if receipt["status"] != "verified":
        raise StageRefusal("geometry_contract", json.dumps(receipt["refused_gates"]))
    artifacts = {
        "fitted_mesh": out / "mesh.npz",
        "geometry_receipt": out / "geometry.json",
        "morph_report": out / "morph.json",
        "attachment_metadata": out / "attachments.json",
        "native_outlet_evidence": out / "fitted-native-lumen.json",
    }
    if native_cuffs:
        artifacts["native_cuff_plan"] = out / "native-cuffs.json"
    return artifacts
