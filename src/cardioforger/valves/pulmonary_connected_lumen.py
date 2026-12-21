"""Opt-in PV anatomy descriptor for the shared direct-native P1 hinge generator.

The existing rounded cage remains a body-registration scaffold. Native RV/main
pulmonary faces own attachment/contact; port caps never become physical wall.
Only held case-reference preparation is supported, with no runtime default change.
"""

import json

import numpy as np

from cardioforger.flow.connected_flow_geometry import (
    _face_keys,
    _main_lumen,
    validate_closed_genus_zero,
)
from cardioforger.valves.aortic_connected_lumen import (
    redistribute_native_material_band,
    repair_aortic_native_hinge,
    snap_native_nonbasal_anchors,
)

POLICY = "pulmonary-connected-native-face-hinge-v1"
PROVENANCE_KEY = "pulmonary_connected_lumen_provenance_json"
SURFACES = {"ventricle": 130, "lateral": 178, "distal": 177, "proximal": 174, "av_port": 172}


def connected_pulmonary_support(case):
    """Use the same main-component authority as native pulmonary flow/imaging."""
    x, faces, ids = (np.asarray(case[k]) for k in ("initial_position", "triangles", "surface_ids"))
    lateral, distal, proximal = (
        faces[ids == SURFACES[k]] for k in ("lateral", "distal", "proximal")
    )
    if not all(len(part) for part in (lateral, distal, proximal)):
        raise ValueError("Connected pulmonary support needs native178,177 and174 surfaces")
    closing = np.concatenate((distal, proximal[:, ::-1]))
    main, keep, pockets = _main_lumen(lateral, closing, x)
    if not keep[: len(distal)].all() or not keep[len(distal) :].any():
        raise ValueError("Pulmonary ports must bound the same connected native main lumen")
    return main, {
        "selection": "flow.connected_flow_geometry._main_lumen; "
        "identical to native arterial imaging",
        "surface_ids": {k: SURFACES[k] for k in ("lateral", "distal", "proximal")},
        "source_lateral_faces": len(lateral),
        "main_lateral_faces": len(main),
        "pockets_excluded": pockets,
        "topology": validate_closed_genus_zero(np.concatenate((main, closing[keep]))),
    }


def native_pulmonary_cuff_support(case):
    """Exact RV130/main178 wall, preserving flow's excluded-pocket floor policy."""
    main, report = connected_pulmonary_support(case)
    x, faces, ids = case["initial_position"], case["triangles"], case["surface_ids"]
    port, disk = faces[ids == SURFACES["distal"]], faces[ids == SURFACES["proximal"]]
    _, keep, _ = _main_lumen(
        faces[ids == SURFACES["lateral"]], np.concatenate((port, disk[:, ::-1])), x
    )
    removed = set(_face_keys(disk[keep[len(port) :]]))
    removed.update(_face_keys(faces[ids == SURFACES["av_port"]]))
    rv = faces[ids == SURFACES["ventricle"]]
    wall = np.concatenate((rv[[key not in removed for key in _face_keys(rv)]], main))
    return wall, {
        **report,
        "native_RV_cuff_faces": len(wall) - len(main),
        "pocket_floor_policy": "Existing flow policy: excluded pocket disk stays RV wall; "
        "no new closure or inferred geometry",
        "excluded_caps": "MainPV174, distal177, TV172; no port cap becomes a new attachment",
    }


def build_native_pulmonary_hinge(
    case,
    legacy_arrays,
    *,
    case_identity,
    band_width_m=0.004,
    corner_snap_m=0.0001,
    anchor_snap_m=0.0001,
    redistribute=False,
):
    """Reuse AV's P1 path/material operations with explicit PV anatomy/identity.

    Nonbasal anchors may snap only to their own native face's vertices, with all
    basal anchors literal. The known PV cage already has main-root ownership;
    this wrapper never refits it or uses it as the physical contact authority.
    """
    main, selection = connected_pulmonary_support(case)
    if "wall_lumen_nodes" not in legacy_arrays or not set(
        _face_keys(legacy_arrays["wall_lumen_nodes"])
    ).issubset(set(_face_keys(main))):
        raise ValueError("PV registration cage must already use only native main178 faces")
    corrected, anchors = snap_native_nonbasal_anchors(
        case,
        legacy_arrays,
        limit_m=anchor_snap_m,
        band_width_m=band_width_m,
        snap_edges=False,
        _cuff_support=native_pulmonary_cuff_support,
    )
    out, report = repair_aortic_native_hinge(
        case,
        corrected,
        case_identity=case_identity,
        band_width_m=band_width_m,
        _direct_native_support=True,
        corner_snap_m=corner_snap_m,
        _cuff_support=native_pulmonary_cuff_support,
        _native_policy=POLICY,
        _provenance_key=PROVENANCE_KEY,
    )
    # Direct P1 reconstruction includes world/local roundtrips. Keep the original
    # basal local prescriptions bitwise; their native P1 targets still agree to
    # source-coordinate roundoff, audited independently by the strict validator.
    basal = legacy_arrays["basal_leaflet_vertex_ids"]
    basal_roundoff = 0.0
    for key in ("reference_vertices_m", "start_vertices_m", "open_vertices_m"):
        basal_roundoff = max(
            basal_roundoff,
            float(np.linalg.norm(out[key][basal] - legacy_arrays[key][basal], axis=1).max()),
        )
        if basal_roundoff > 1e-10:
            raise ValueError("Native PV P1 reconstruction moved a literal basal prescription")
        out[key][basal] = legacy_arrays[key][basal]
    report.update(
        registration_cage_main_component=selection,
        registration_cage_refit=False,
        nonbasal_anchor_snap=anchors,
        legacy_input_preserved=True,
        basal_local_roundoff_restored_m=basal_roundoff,
    )
    out[PROVENANCE_KEY] = np.asarray(json.dumps(report, sort_keys=True))
    if redistribute:
        out, _ = redistribute_native_material_band(
            out, band_width_m=band_width_m, provenance_key=PROVENANCE_KEY
        )
        report = json.loads(str(out[PROVENANCE_KEY]))
    return out, report
