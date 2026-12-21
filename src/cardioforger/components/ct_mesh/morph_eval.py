"""Metrics, contract check and overlay figures for a morphed template."""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

from . import contract as C
from .morph_target import LPS, Target
from .morph_template import (
    ART_WALL,
    CAV,
    DISKS,
    Template,
    closed_volume_centroid,
)

STRUCT = ("LV", "RV", "LA", "RA", "AO", "PA")


def dense_samples(p, tris, n=3):
    """Barycentric lattice points (n+1)(n+2)/2 per triangle."""
    pts = []
    for i in range(n + 1):
        for j in range(n + 1 - i):
            k = n - i - j
            pts.append((i / n, j / n, k / n))
    w = np.asarray(pts)
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    return (
        w[None, :, 0, None] * a[:, None]
        + w[None, :, 1, None] * b[:, None]
        + w[None, :, 2, None] * c[:, None]
    ).reshape(-1, 3)


def pct(x, q=(50, 95, 100)):
    x = np.asarray(x)
    if len(x) == 0:
        return {f"p{int(k)}": None for k in q}
    return {("max" if k == 100 else f"p{int(k)}"): float(np.percentile(x, k)) for k in q}


def face_points(a: np.ndarray, b: np.ndarray, tgt: Target) -> np.ndarray:
    """Centers (mesh frame, mm) of the voxel faces between ``a`` voxels and ``b`` voxels."""
    pts = []
    for ax in range(3):
        sl_lo = [slice(None)] * 3
        sl_hi = [slice(None)] * 3
        sl_lo[ax], sl_hi[ax] = slice(0, -1), slice(1, None)
        lo, hi = tuple(sl_lo), tuple(sl_hi)
        for m in (a[lo] & b[hi], b[lo] & a[hi]):
            idx = np.argwhere(m).astype(float)
            idx[:, ax] += 0.5
            pts.append(idx)
    idx = np.concatenate(pts)
    return tgt.voxel_to_mesh(idx) * 1e3


def target_surfaces(tgt: Target, *, tissue_owned_epicardium=False) -> dict:
    """Voxel-face point clouds of the target walls (mesh frame, mm)."""
    tissue = tgt.tissue > 0
    air = (tgt.blood == 0) & ~tissue
    out = {}
    for nme in STRUCT:
        out[nme] = face_points(tgt.mask(nme), tissue, tgt)
    epi_owner = "LV_TISSUE_OWNER" if tissue_owned_epicardium else "TISSUE_LV"
    out["EPI"] = face_points(tgt.mask(epi_owner), air, tgt)
    out["BODY"] = face_points(tgt.mask("BODY"), air, tgt)
    return out


def exposed_lv_blood(tgt: Target, *, native_ct=None, native_labels=None) -> dict:
    """Census LV blood-to-background faces separately from tissue-owned epicardium."""
    from . import labels, walls

    body = tgt.mask("BODY")
    bare = tgt.mask("LV") & (tgt.tissue == 0)
    faces = face_points(bare, ~body, tgt)
    voxels = tgt.mesh_to_voxel(faces * 1e-3)
    lo = np.floor(voxels + 1e-5).astype(np.int64)
    hi = np.ceil(voxels - 1e-5).astype(np.int64)
    outside_voxels = np.where(bare[tuple(lo.T)][:, None], hi, lo)
    outside_class = tgt.canon[tuple(outside_voxels.T)]
    classified = np.zeros(len(faces), dtype=bool)
    by_valve = {}
    for name, continuation in (("aortic", labels.Canon.AORTA), ("mitral", labels.Canon.LA)):
        opening = tgt.orifice(name)
        near = np.zeros(len(faces), dtype=bool)
        if opening and len(faces):
            delta = faces - 1e3 * opening["centre_m"]
            normal_distance = delta @ opening["normal"]
            projected = np.column_stack((delta @ opening["u"], delta @ opening["v"]))
            outside = walls.hull_signed_distance(projected, opening["hull2d_mm"])
            near = (np.abs(normal_distance) <= tgt.h) & (outside <= tgt.h)
        source_supported = near & (outside_class == continuation)
        by_valve[name] = {
            "near_plane_faces": int(near.sum()),
            "faces_with_expected_canonical_continuation": int(source_supported.sum()),
        }
        classified |= source_supported
    native_passage = {"status": "native_ct_unavailable"}
    if native_ct is not None and native_labels is not None:
        from . import native_lv_outflow

        unclassified = np.flatnonzero(~classified)
        supported, native_passage = native_lv_outflow.audit(
            tgt, faces[unclassified], native_ct, native_labels
        )
        classified[unclassified[supported]] = True
    unresolved = faces[~classified]
    nearest_mm = None
    canonical_myocardium = tgt.canon == labels.Canon.LV_MYO
    if len(unresolved) and canonical_myocardium.any():
        distances = ndi.distance_transform_edt(~canonical_myocardium, sampling=tgt.h)
        voxels = tgt.mesh_to_voxel(unresolved * 1e-3)
        samples = ndi.map_coordinates(distances, voxels.T, order=1, mode="nearest")
        nearest_mm = pct(samples)
    return {
        "face_count": len(faces),
        "area_mm2": len(faces) * tgt.h**2,
        "valve_plane_face_counts": by_valve,
        "native_aortic_passage": native_passage,
        "unresolved_face_count": len(unresolved),
        "unresolved_area_mm2": len(unresolved) * tgt.h**2,
        "unresolved_bounds_lps_mm": (
            [unresolved.min(0).tolist(), unresolved.max(0).tolist()] if len(unresolved) else None
        ),
        "unresolved_distance_to_canonical_myocardium_mm": nearest_mm,
        "scope": "Direct canonical continuation or independently measured native aortic passage.",
    }


def template_groups(tpl: Template, topology: dict) -> dict:
    """Triangle rows of each reported structure (matched stubs inside the chamber are included in
    the chamber; substituted stubs are separated out)."""
    unmatched = set(topology.get("unmatched_template_stubs", []))
    sub_nodes = np.zeros(len(tpl.nodes), bool)
    for n in unmatched:
        if n in tpl.stubs:
            sub_nodes[tpl.stubs[n].nodes] = True
    ext_n = getattr(tpl, "ext_nodes", None)  # template250
    ext_rows = ext_n[tpl.tris].any(1) if ext_n is not None else np.zeros(len(tpl.ids), bool)
    groups = {}
    sub_rows = []
    for nme, sid in CAV.items():
        rows = np.flatnonzero((tpl.ids == sid) & ~tpl.closure & ~ext_rows)
        is_sub = sub_nodes[tpl.tris[rows]].any(1)  # junction triangles carry no data term either
        groups[nme] = rows[~is_sub]
        sub_rows.append(rows[is_sub])
    for nme, sid in ART_WALL.items():
        groups[nme] = np.flatnonzero((tpl.ids == sid) & ~ext_rows)
    from . import tetmesh as T

    owner = T.boundary_face_owner(tpl.cells, tpl.tris)
    groups["EPI"] = np.flatnonzero((tpl.ids == 160) & (tpl.labels[owner] == 31))
    groups["substituted"] = np.concatenate(sub_rows) if sub_rows else np.zeros(0, int)
    groups["extension_rows"] = np.flatnonzero(ext_rows)
    return groups


def surface_distances(tpl: Template, nodes_mm, tgt: Target, topology: dict, tsurf=None):
    """Template->target (via the target SDF; KD for EPI) and target->template distances, mm."""
    tsurf = tsurf or target_surfaces(tgt)
    groups = template_groups(tpl, topology)
    res = {}
    # target points that belong to unmatched/unrepresented target vein stubs are excluded
    cylinders = topology.get("excluded_cylinders", [])
    for nme in (*STRUCT, "EPI"):
        rows = groups[nme]
        dense = dense_samples(nodes_mm, tpl.tris[rows], 3)
        tp = tsurf[nme]
        n_excluded = 0
        for cyl in cylinders:
            if cyl["pool"] == nme:
                rel = tp - np.asarray(cyl["centre_mm"])
                ax = rel @ np.asarray(cyl["normal"])
                lat = np.linalg.norm(rel - ax[:, None] * np.asarray(cyl["normal"]), axis=1)
                inside = (ax > -20.0) & (ax < 4.0) & (lat < cyl["radius_mm"] + 5.0)
                n_excluded += int(inside.sum())
                tp = tp[~inside]
        # template -> target
        if nme == "EPI" and not len(tp):
            res[nme] = {
                "template_to_target": pct([]),
                "target_to_template": pct([]),
                "n_triangles": len(rows),
                "n_target_points": 0,
                "n_target_points_excluded_unrepresented": 0,
            }
            continue
        if nme == "EPI":
            d_ft = cKDTree(tp).query(dense)[0]
        else:
            ras = dense * LPS
            idx = (ras - tgt.origin) / tgt.h
            sd = ndi.map_coordinates(tgt.sdf(nme), idx.T, order=1, mode="nearest")
            d_ft = np.abs(sd)
        d_tf = cKDTree(dense).query(tp)[0]
        res[nme] = {
            "template_to_target": pct(d_ft),
            "target_to_template": pct(d_tf),
            "n_triangles": len(rows),
            "n_target_points": len(tp),
            "n_target_points_excluded_unrepresented": n_excluded,
        }
    # substituted stubs: distance of their wall to the target pool (reported, not part of the fit)
    rows = groups["substituted"]
    if len(rows):
        dense = dense_samples(nodes_mm, tpl.tris[rows], 2)
        pool = np.where(np.isin(tpl.ids[rows], (132,)), 3, 2)  # RA / LA
        d = []
        for sid, nm in ((132, "RA"), (133, "LA")):
            r = tpl.ids[rows] == sid
            if r.any():
                dd = dense_samples(nodes_mm, tpl.tris[rows[r]], 2)
                ras = dd * LPS
                idx = (ras - tgt.origin) / tgt.h
                d.append(np.abs(ndi.map_coordinates(tgt.sdf(nm), idx.T, order=1, mode="nearest")))
        res["substituted_stub_walls"] = {
            "n_triangles": len(rows),
            "to_target_pool": pct(np.concatenate(d)) if d else None,
        }
    # regions of the atrial walls (forward distance to the target pool): body, matched stubs, LAA
    unmatched = set(topology.get("unmatched_template_stubs", []))
    region_of = np.full(len(tpl.nodes), "body", object)
    for nme, st in tpl.stubs.items():
        region_of[st.nodes] = (
            "laa" if nme == "LAA" else ("stub_substituted" if nme in unmatched else "stub_matched")
        )
    regions = {}
    for sid, pool in ((133, "LA"), (132, "RA")):
        extension = np.isin(np.arange(len(tpl.ids)), groups["extension_rows"])
        rr = np.flatnonzero((tpl.ids == sid) & ~tpl.closure & ~extension)
        reg = region_of[tpl.tris[rr]]
        same = (reg == reg[:, :1]).all(1)
        for rname in ("body", "stub_matched", "stub_substituted", "laa"):
            sel = rr[same & (reg[:, 0] == rname)]
            if len(sel) == 0:
                continue
            dd = dense_samples(nodes_mm, tpl.tris[sel], 2)
            sd = ndi.map_coordinates(
                tgt.sdf(pool), (((dd * LPS) - tgt.origin) / tgt.h).T, order=1, mode="nearest"
            )
            regions[f"{pool}_{rname}"] = {"n_triangles": len(sel), **pct(np.abs(sd))}
    res["regions"] = regions
    # outer surface of the synthesised walls against the target's body boundary
    outer_rows = np.flatnonzero(
        np.isin(tpl.ids, (160,))
        & ~np.isin(np.arange(len(tpl.ids)), groups["EPI"])
        & ~np.isin(np.arange(len(tpl.ids)), groups["substituted"])
        & ~np.isin(np.arange(len(tpl.ids)), groups["extension_rows"])
    )
    dense = dense_samples(nodes_mm, tpl.tris[outer_rows], 2)
    res["outer_synthesised"] = {
        "template_to_target_body": pct(cKDTree(tsurf["BODY"]).query(dense)[0]),
        "n_triangles": len(outer_rows),
    }
    return res


def orifice_errors(tpl: Template, nodes_mm, tgt: Target) -> dict:
    out = {}
    for nme, sid in DISKS.items():
        o = tgt.orifice(nme)
        if o is None:
            continue
        nodes = tpl.node_sets[f"disk_{nme}"]
        x = nodes_mm[nodes]
        d = (x - o["centre_m"] * 1e3) @ o["normal"]
        cen = x.mean(0)
        # flatness of the deformed disk
        s = np.linalg.svd(x - cen, compute_uv=False)
        rel = cen - o["centre_m"] * 1e3
        in_plane = rel - (rel @ o["normal"]) * o["normal"]
        out[nme] = {
            "plane_distance_median_mm": float(np.median(np.abs(d))),
            "plane_distance_max_mm": float(np.abs(d).max()),
            "centre_offset_in_plane_mm": float(np.linalg.norm(in_plane)),
            "disk_planarity_s3_over_s1": float(s[2] / s[0]),
            "equivalent_radius_mm_mesh": float(np.sqrt(_disk_area(tpl, nodes_mm, sid) / np.pi)),
            "equivalent_radius_mm_target": float(np.sqrt(o["area_mm2"] / np.pi)),
        }
    return out


def _disk_area(tpl, nodes_mm, sid):
    tr = tpl.rows(sid)
    p = nodes_mm[tr]
    return 0.5 * np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1).sum()


def cavity_volumes(tpl: Template, nodes_mm, tgt: Target) -> dict:
    out = {}
    for nme in STRUCT:
        v, _ = closed_volume_centroid(nodes_mm, tpl.cavity_closed_surface(nme))
        tv = float(tgt.mask(nme).sum() * tgt.h**3 * 1e-3)
        out[nme] = {
            "mesh_ml": v * 1e-3,
            "target_ml": tv,
            "rel_diff": (v * 1e-3 - tv) / tv if tv else None,
            "template_ml": tpl.cavity_volume_ml[nme],
        }
    return out


def tissue_in_blood(nodes_mm, cells, labels, tgt: Target, depths_mm=(1.0, 2.0)) -> dict:
    """Wall tissue inside a blood pool of the target.

    Every tetrahedron is wall tissue (cavities carry no cells). A cell whose centroid lies more
    than ``depth`` inside any target blood pool (signed distance of the pool, mm) is tissue in
    blood; the volume is that of the cells. ``depth`` of 1 mm keeps boundary voxel noise out.
    Reported per depth: total volume (ml) and cell count over all labels, the volume per label,
    the volume of the ventricular/valve labels 31, 35, 37 inside the LV, LA or aortic pool (the
    aorto-mitral region), and the pool that holds the most.
    """
    x = np.asarray(nodes_mm, float)
    q = x[cells]
    cen = q.mean(1)
    vol = (
        np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0])
        / 6.0
    )
    vox = tgt.mesh_to_voxel(cen * 1e-3)
    depth = np.full(len(cells), -np.inf)
    pool = np.full(len(cells), "", dtype=object)
    for nme in STRUCT:
        sd = ndi.map_coordinates(tgt.sdf(nme), vox.T, order=1, mode="nearest")
        better = -sd > depth
        depth[better] = -sd[better]
        pool[better] = nme
    out = {}
    labels = np.asarray(labels)
    for d in depths_mm:
        m = depth > d
        rec = {
            "cells": int(m.sum()),
            "volume_ml": float(vol[m].sum() * 1e-3),
            "by_label_ml": {
                int(lb): float(vol[m & (labels == lb)].sum() * 1e-3) for lb in np.unique(labels[m])
            },
            "by_pool_ml": {
                str(pn): float(vol[m & (pool == pn)].sum() * 1e-3) for pn in np.unique(pool[m])
            },
        }
        k = m & np.isin(labels, (31, 35, 37)) & np.isin(pool, ("LV", "LA", "AO"))
        rec["labels_31_35_37_in_LV_LA_AO"] = {
            "cells": int(k.sum()),
            "volume_ml": float(vol[k].sum() * 1e-3),
        }
        out[f"depth_{d:g}mm"] = rec
    return out


def lv_wall_thickness(tpl: Template, nodes_mm, tgt: Target) -> dict:
    """Mesh LV wall thickness (epicardial node -> LV cavity wall) against the target's.

    Target thickness at the same positions: distance to the LV blood pool (EDT of the target)
    sampled at the epicardial node position, and the target's own epicardial point cloud."""
    epi = tpl.node_sets["epi_lv"]
    groups_lv = np.flatnonzero((tpl.ids == 131) & ~tpl.closure)
    dense = dense_samples(nodes_mm, tpl.tris[groups_lv], 3)
    th_mesh = cKDTree(dense).query(nodes_mm[epi])[0]
    edt = ndi.distance_transform_edt(~tgt.mask("LV"), sampling=tgt.h)
    ras = nodes_mm[epi] * LPS
    idx = (ras - tgt.origin) / tgt.h
    th_tgt_here = ndi.map_coordinates(edt, idx.T, order=1, mode="nearest")
    # target's own epicardium (LV complex boundary facing air): thickness distribution
    air = (tgt.blood == 0) & ~(tgt.tissue > 0)
    ep_vox = np.argwhere(
        tgt.mask("TISSUE_LV")
        & ndi.binary_dilation(air, structure=ndi.generate_binary_structure(3, 1))
    )
    th_tgt = edt[tuple(ep_vox.T)]
    # CT myocardium thickness (EDT at the CT-myocardium outer boundary), the image evidence
    myo = tgt.canon == 1
    ep2 = np.argwhere(
        myo
        & ndi.binary_dilation(
            ~myo & ~tgt.mask("LV") & ~(tgt.tissue == 31),
            structure=ndi.generate_binary_structure(3, 1),
        )
    )
    th_ct = edt[tuple(ep2.T)] if len(ep2) else np.zeros(0)
    return {
        "mesh_epi_nodes": pct(th_mesh, (5, 50, 95)),
        "target_at_mesh_nodes": pct(th_tgt_here, (5, 50, 95)),
        "target_epicardium": pct(th_tgt, (5, 50, 95)),
        "target_ct_myocardium_outer": pct(th_ct, (5, 50, 95)),
        "node_difference_abs": pct(np.abs(th_mesh - th_tgt_here), (50, 95)),
    }


# ----------------------------------------------------------------------------- quality
def quality(nodes_mm, cells) -> dict:
    x = np.asarray(nodes_mm) * 1e-3
    ratio, lo, _hi = C.element_quality(x, cells)
    p = x[cells]
    vol6 = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    vol = vol6 / 6.0
    lumped = np.zeros(len(x))
    for k in range(4):
        np.add.at(lumped, cells[:, k], vol / 4.0)
    med = np.median(vol)
    used = np.zeros(len(x), bool)
    used[cells.ravel()] = True
    return {
        "inverted_cells": int((vol <= 0).sum()),
        "min_dihedral_deg": float(lo.min()),
        "dihedral_p1_deg": float(np.percentile(lo, 1)),
        "mean_ratio_min": float(ratio.min()),
        "mean_ratio_median": float(np.median(ratio)),
        "mean_ratio_min_over_median": float(ratio.min() / np.median(ratio)),
        "volume_min_over_median": float(vol.min() / med),
        "lumped_min_over_median": float(lumped[used].min() / np.median(lumped[used])),
        "volume_total_ml": float(vol.sum() * 1e6),
    }


def contract_report(tpl: Template, nodes_mm, extra: dict | None = None) -> dict:
    cm = C.CandidateMesh(
        nodes=np.asarray(nodes_mm) * 1e-3,
        cells=tpl.cells,
        labels=tpl.labels,
        triangles=tpl.tris,
        surface_ids=tpl.ids,
        basis=np.tile(np.eye(3), (len(tpl.cells), 1, 1)),
        vessel_end_nodes=tpl.vessel_end_nodes,
    )
    res = C.check_mesh(cm, stage="candidate")
    return {
        "counts": dict(res.counts()),
        "failed": [c.name for c in res.checks if c.status == "fail"],
        "failed_messages": {c.name: c.message[:300] for c in res.checks if c.status == "fail"},
        "unknown": [c.name for c in res.checks if c.status == "unknown"],
    }


def planarity(tpl: Template, nodes_mm) -> dict:
    """Best-fit plane residuals of the disks, caps and outlets (max distance mm, s3/s1)."""
    out = {}
    sets = {f"disk_{k}": v for k, v in {k: tpl.node_sets[f"disk_{k}"] for k in DISKS}.items()}
    for k in ("SVC", "IVC", "PV1", "PV2", "PV3", "PV4"):
        sets[f"cap_{k}"] = tpl.node_sets[f"cap_{k}"]
    for k in ("AO", "PA"):
        sets[f"outlet_{k}"] = tpl.node_sets[f"outlet_{k}"]
    for k, nodes in sets.items():
        x = nodes_mm[nodes]
        c = x.mean(0)
        _u, s, vt = np.linalg.svd(x - c, full_matrices=False)
        d = (x - c) @ vt[2]
        out[k] = {"max_dev_mm": float(np.abs(d).max()), "s3_over_s1": float(s[2] / s[0])}
    return out
