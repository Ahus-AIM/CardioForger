"""Gates and measures of a finished epicardial fat (the last stages of the fat chain).

Ports of the case 250 drivers ``gates/finish_heart.py``, ``gates/fat_gates.py``,
``gates/extra_gates.py``, ``measure.py`` and ``wall_above.py``: same operations and constants,
as functions that return their report. ``ids`` is the ``ids`` block of the per-case config:
``cs_group`` (the coronary-sinus stub group of the heart), ``cs_cap_surface_id`` (its cap's
surface id), ``lumen_surface_ids`` and ``exterior_surface_refs``. All lengths are millimetres.
The coverage gate report is ``fat_gate_report`` (report-only).
"""

from __future__ import annotations

import numpy as np
import pyvista as pv
import vtk
from scipy.spatial import cKDTree

from cardioforger.diagnostics.mesh_quality import signed_tet_volumes, tet_quality

from .. import fat_surface as FS
from .. import fat_volume as FV
from .. import joint_fat as F
from .. import joint_remesh as J

TREES = ("arterial", "venous")
THICK_RADIUS_MM = 0.5  # centers and tube vertices of branches thinner than this are not judged
WALL_RADIUS_MM = 3.0  # fat over passive vessel wall only within this distance of a coronary tube
ROOT_POCKET_MM = 7.0
END_RING_NEAR_MM = 8.0


def _cell_locator(cells, points):
    ug = pv.UnstructuredGrid(
        np.c_[np.full(len(cells), 4), cells].ravel(),
        np.full(len(cells), pv.CellType.TETRA),
        points,
    )
    loc = vtk.vtkStaticCellLocator()
    loc.SetDataSet(ug)
    loc.BuildLocator()
    return loc


def _envelope(P, faces):
    return pv.PolyData(P, np.c_[np.full(len(faces), 3), faces].ravel()).clean()


def _tree_surface(trees_dir, name):
    s = pv.read(f"{trees_dir}/{name}.vtp").triangulate()
    X = np.asarray(s.points)
    gz = np.load(f"{trees_dir}/{name}-graph.npz")
    return s, X, gz, cKDTree(gz["points"]).query(X)[1]


def shell_check(run_dir, heart, fat):
    """Independent pymeshlab self-intersection count on the shell of a stage run and its tet-quality
    summary (``footprint.npz`` and ``top.npz`` of ``run_dir``; ``fat`` is the file to judge)."""
    import pymeshlab

    m = heart
    x = m["nodes"] * 1e3
    ft = np.load(f"{run_dir}/footprint.npz")
    f, cov = ft["f"], ft["cov"]
    t = np.load(f"{run_dir}/top.npz")
    pts, faces, _ = FS.shell_from_top(x, f, cov, t["y"], t["fl"])
    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(pts, faces))
    ms.compute_selection_by_self_intersections_per_face()
    si = int(ms.current_mesh().face_selection_array().sum())
    d = np.load(fat)
    P, FT = d["points"], d["fat_cells"]
    q = tet_quality(P[FT])
    return {
        "pymeshlab_shell_self_intersecting_faces": si,
        "shell_faces": len(faces),
        "tets": len(FT),
        "min_dihedral_deg": float(q["min_dihedral_deg"].min()),
        "tets_under_5deg": int((q["min_dihedral_deg"] < 5).sum()),
        "tets_under_ratio_0.05": int((q["mean_ratio"] < 0.05).sum()),
        "top_readiness": FV.top_fill_readiness(t["y"], t["fl"], t["fixed"]),
    }


def fat_gates(m, fat, trees_dir, reflection_json, ids):
    """Gates and cover for heart ``m`` + labeled fat (file ``fat``)."""
    nh = len(m["nodes"])
    xh = m["nodes"] * 1e3
    d = np.load(fat)
    P = d["points"]
    FT = d["fat_cells"]
    rep = {"heart_nodes_identical": bool(np.array_equal(P[:nh], xh))}
    q = tet_quality(P[FT])
    v = signed_tet_volumes(P, FT)
    rep["fat"] = {
        "tets": len(FT),
        "ml": float(v.sum() / 1000),
        "negative": int((v <= 0).sum()),
        "below_floor": int(((q["min_dihedral_deg"] < 4) | (q["mean_ratio"] < 0.04)).sum()),
        "min_dihedral": float(q["min_dihedral_deg"].min()),
        "p1_dihedral": float(np.percentile(q["min_dihedral_deg"], 1)),
        "min_ratio": float(q["mean_ratio"].min()),
        "share": len(FT) / (len(FT) + len(m["cells"])),
    }
    cells = np.vstack([m["cells"], FT])
    labels = np.r_[m["labels"], np.full(len(FT), 2001)]
    b, _ = J.boundary_faces(cells)
    e = np.sort(np.concatenate([b[:, [0, 1]], b[:, [1, 2]], b[:, [2, 0]]]), 1)
    _, c = np.unique(e, axis=0, return_counts=True)
    rep["envelope"] = {
        "boundary_faces": len(b),
        "edges_not_shared_by_two_faces": int((c != 2).sum()),
    }
    fb, _ = J.boundary_faces(FT)
    fe = np.sort(np.concatenate([fb[:, [0, 1]], fb[:, [1, 2]], fb[:, [2, 0]]]), 1)
    _, fc = np.unique(fe, axis=0, return_counts=True)
    endd = cKDTree(xh[np.concatenate(J.vessel_end_rings(m))]).query(P[fb].mean(1))[0]
    cons = J.constraints(m)
    cellless = m["triangles"][~cons["on_face"]]
    lumen_ids = tuple(ids["lumen_surface_ids"])
    lum = np.unique(
        np.r_[cellless.ravel(), m["triangles"][np.isin(m["surface_ids"], lumen_ids)].ravel()]
    )
    touch = np.isin(FT, lum).any(1)
    # stricter definition: a fat tet face coinciding with a cap, closure or lumen triangle
    lumtri = {
        tuple(k)
        for k in np.sort(np.r_[cellless, m["triangles"][np.isin(m["surface_ids"], lumen_ids)]], 1)
    }
    ftf = np.sort(
        np.concatenate([FT[:, [0, 1, 2]], FT[:, [0, 1, 3]], FT[:, [0, 2, 3]], FT[:, [1, 2, 3]]]), 1
    )
    face_touch = int(sum(tuple(k) in lumtri for k in ftf))
    rep["vessel_ends"] = {
        "fat_faces_within_8mm_of_end_rings": int((endd < END_RING_NEAR_MM).sum()),
        "min_distance_mm": float(endd.min()),
        "fat_tets_touching_cap_closure_or_lumen_nodes": int(touch.sum()),
        "fat_tet_faces_on_cap_closure_or_lumen_faces": face_touch,
    }
    rep["roughness_mm_median_p95"] = F.roughness(P, FT, m["cells"], nh)
    rep["fat_boundary_nonmanifold_edges"] = int((fc != 2).sum())
    rep["self_intersecting_boundary_faces"] = int(F._si_mask(P[: max(P.shape[0], 1)], b).sum())
    # cover: centerline points of non-thin vessels inside tissue or fat
    loc = _cell_locator(cells, P)
    env = _envelope(P, b)
    SURF, SURF_THICK = [], []
    for nm in TREES:
        _s, X, gz, gi = _tree_surface(trees_dir, nm)
        r = gz["radius"][gi]
        big = r >= THICK_RADIUS_MM
        SURF.append(X)
        SURF_THICK.append(X[big])
        cl = gz["points"][gz["radius"] >= THICK_RADIUS_MM]
        cid = np.array([loc.FindCell(p) for p in cl])
        inside = cid >= 0
        lab = np.where(inside, labels[np.maximum(cid, 0)], -1)
        sd = np.asarray(pv.PolyData(X[big]).compute_implicit_distance(env)["implicit_distance"])
        rep[nm] = {
            "centreline_points": len(cl),
            "cover_fraction": float(inside.mean()),
            "in_fat": int((lab == 2001).sum()),
            "wall_above_envelope_mm_p50_p95_max": [
                float(np.percentile(np.maximum(sd, 0), k)) for k in (50, 95, 100)
            ],
            "fraction_wall_vertices_above_envelope": float((sd > 0).mean()),
        }
    # fat over passive vessel wall (label 40) only within the coronary radius of a centerline
    wb, _ = J.boundary_faces(
        m["cells"][(m["labels"] == 40) & ~FS.coronary_group_cells(m, (ids["cs_group"],))]
    )
    wk = {tuple(k) for k in np.sort(wb, 1)}
    fbk = np.sort(fb, 1)
    onw = np.array([tuple(k) in wk for k in fbk])
    # reference: distance to the surface of any coronary segment, all radii (as the forbid step)
    face_mid = P[fb[onw]].mean(1)
    dcl = cKDTree(np.vstack(SURF)).query(face_mid)[0] if onw.any() else np.zeros(0)
    dthick = cKDTree(np.vstack(SURF_THICK)).query(face_mid)[0] if onw.any() else np.zeros(0)
    RAD = WALL_RADIUS_MM
    bf2, own2 = J.boundary_faces(m["cells"])
    rk2 = {tuple(k): r for k, r in zip(np.sort(cons["btri"], 1), cons["bref"], strict=True)}
    ext2 = np.array(
        [rk2.get(tuple(k), 0) in tuple(ids["exterior_surface_refs"]) for k in np.sort(bf2, 1)]
    )
    roots = F.junction_points(xh, m["cells"], m["labels"], bf2[ext2], own2[ext2])["vessel_roots"][0]
    POCKET = ROOT_POCKET_MM
    droot = cKDTree(roots).query(face_mid)[0] if onw.any() else np.zeros(0)
    rep["wall_rule"] = {
        "root_pocket_mm": POCKET,
        "allowed_by_root_pocket": int(((dcl > RAD) & (droot <= POCKET)).sum()),
        "fat_faces_on_label40": int(onw.sum()),
        "radius_mm": RAD,
        "beyond_radius": int(((dcl > RAD) & (droot > POCKET)).sum()),
        "covered_only_because_of_branch_under_0p5mm": int(((dcl <= RAD) & (dthick > RAD)).sum()),
        "max_distance_mm": float(dcl.max()) if len(dcl) else 0.0,
    }
    rings = F.load_reflection(reflection_json, m)
    bn = np.concatenate([r["beyond_nodes"] for r in rings])
    fn = np.unique(FT)
    rep["reflection"] = {
        "file": str(reflection_json),
        "fat_nodes_shared_with_beyond_tissue": int(np.isin(fn, bn).sum()),
        "min_distance_fat_to_beyond_mm": float(cKDTree(xh[bn]).query(P[fn])[0].min()),
    }
    for r in rings:
        rad = (
            np.linalg.norm(xh[r["ring_nodes"]] - r["point"], axis=1).max()
            if len(r["ring_nodes"])
            else 15.0
        )
        q = P[fn] - r["point"]
        ax = q @ r["normal"]
        lat = np.linalg.norm(q - ax[:, None] * r["normal"], axis=1)
        near = lat < rad + 8.0
        rep["reflection"][f"max_station_mm_{r['name']}"] = (
            float(ax[near].max()) if near.any() else None
        )
    return rep


def extra_gates(m, fat, trees_dir):
    """Cover and wall-above-fat split into seated (non-floating) and floating vessel stretches."""
    xh = m["nodes"] * 1e3
    d = np.load(fat)
    P, FT = d["points"], d["fat_cells"]
    cells = np.vstack([m["cells"], FT])
    b, _ = J.boundary_faces(cells)
    if "void_cells" in d.files and len(d["void_cells"]):
        vk = {tuple(k) for k in np.sort(J.boundary_faces(d["void_cells"])[0], 1)}
        b = b[[tuple(k) not in vk for k in np.sort(b, 1)]]
    hb, _ = J.boundary_faces(m["cells"])
    loc = _cell_locator(cells, P)
    env = _envelope(P, b)
    rep = {}
    for nm in TREES:
        gz = np.load(f"{trees_dir}/{nm}-graph.npz")
        c, r = gz["points"], gz["radius"]
        big = r >= THICK_RADIUS_MM
        c, r = c[big], r[big]
        gap = FS.triangle_distance(c, xh, hb) - r
        fl = gap > r  # floating: center more than one radius above the wall
        cid = np.array([loc.FindCell(p) for p in c])
        inside = cid >= 0
        _, X, _, gi = _tree_surface(trees_dir, nm)
        rx = gz["radius"][gi]
        ok = rx >= THICK_RADIUS_MM
        gap_x = FS.triangle_distance(gz["points"][gi], xh, hb) - rx
        flx = gap_x > rx
        sd = np.asarray(pv.PolyData(X[ok]).compute_implicit_distance(env)["implicit_distance"])
        sd = np.maximum(sd, 0)
        fo = flx[ok]

        def pc(a):
            return [float(np.percentile(a, k)) for k in (50, 95, 100)] if len(a) else None

        rep[nm] = {
            "centreline_points": len(c),
            "floating_points": int(fl.sum()),
            "cover_fraction_all": float(inside.mean()),
            "cover_fraction_seated": float(inside[~fl].mean()),
            "cover_fraction_floating": float(inside[fl].mean()) if fl.any() else None,
            "wall_above_mm_p50_p95_max_seated": pc(sd[~fo]),
            "wall_above_mm_p50_p95_max_floating": pc(sd[fo]),
        }
    return rep


def measure(m, fat, trees_dir, ids):
    """Deliverable numbers of a fat result (read-only)."""
    xh = m["nodes"] * 1e3
    nh = len(xh)
    cells = m["cells"]
    d = np.load(fat)
    P, FT = d["points"], d["fat_cells"]
    rep = {}
    rep["nodes"] = {
        "heart": nh,
        "fat_file_points": len(P),
        "first_nh_identical": bool(np.array_equal(P[:nh], xh)),
        "max_position_difference_mm": float(np.abs(P[:nh] - xh).max()),
    }
    used = np.unique(FT)
    shared = used[used < nh]
    rep["shared_nodes_used_by_fat_tets"] = len(shared)
    rep["fat_only_nodes_used"] = int((used >= nh).sum())
    v = signed_tet_volumes(P, FT)
    rep["tets"] = len(FT)
    rep["ml"] = float(v.sum() / 1000)
    rep["share_of_solver_mesh"] = len(FT) / (len(FT) + len(cells))
    # inner faces: fat boundary faces with all nodes on heart nodes, matched against the heart's
    # exterior boundary faces
    fb, _ = J.boundary_faces(FT)
    hb, _ = J.boundary_faces(cells)
    hk = {tuple(k) for k in np.sort(hb, 1)}
    inner = (fb < nh).all(1)
    fk = np.sort(fb, 1)
    match = np.array([tuple(k) in hk for k in fk])

    def tri_area(X, f):
        return 0.5 * np.linalg.norm(
            np.cross(X[f[:, 1]] - X[f[:, 0]], X[f[:, 2]] - X[f[:, 0]]), axis=1
        )

    rep["fat_boundary_faces"] = len(fb)
    rep["fat_boundary_faces_all_heart_nodes"] = int(inner.sum())
    rep["inner_faces_shared_with_heart_exterior_faces"] = int(match.sum())
    rep["inner_faces_shared_percent_of_inner"] = float(100 * match.sum() / max(inner.sum(), 1))
    rep["inner_faces_not_matching_but_on_heart_nodes"] = int((inner & ~match).sum())
    rep["inner_shared_area_mm2"] = float(tri_area(P, fb[match]).sum())
    # interior of heart tissue
    loc = _cell_locator(cells, xh)
    fo = np.flatnonzero(np.arange(len(P)) >= nh)
    fo = np.intersect1d(fo, used)
    ins = np.array([loc.FindCell(p) >= 0 for p in P[fo]])
    cen = P[FT].mean(1)
    insc = np.array([loc.FindCell(p) >= 0 for p in cen])
    rep["fat_only_nodes_inside_heart_tets"] = int(ins.sum())
    rep["fat_tet_centroids_inside_heart_tets"] = int(insc.sum())
    # stub
    g = m["groups"]
    cs = np.flatnonzero(g == ids["cs_group"])
    csn = np.unique(cells[cs])
    csb, _ = J.boundary_faces(cells[cs])
    ext = np.array([tuple(k) in hk for k in np.sort(csb, 1)])  # stub faces on the heart exterior
    csext = csb[ext]
    fk_set = {tuple(k) for k in fk[inner]}
    cov = np.array([tuple(k) in fk_set for k in np.sort(csext, 1)])
    rep["stub"] = {
        "cells": len(cs),
        "nodes": len(csn),
        "exterior_faces": len(csext),
        "exterior_area_mm2": float(tri_area(xh, csext).sum()),
        "exterior_faces_covered_by_fat_inner_face": int(cov.sum()),
        "covered_area_mm2": float(tri_area(xh, csext[cov]).sum()),
        "covered_percent_area": float(
            100 * tri_area(xh, csext[cov]).sum() / tri_area(xh, csext).sum()
        ),
        "fat_tets_sharing_a_stub_node": int(np.isin(FT, csn).any(1).sum()),
    }
    l2 = _cell_locator(cells[cs], xh)
    rep["stub"]["fat_tet_centroids_inside_stub_tets"] = int(sum(l2.FindCell(p) >= 0 for p in cen))
    rep["stub"]["fat_only_nodes_inside_stub_tets"] = int(sum(l2.FindCell(p) >= 0 for p in P[fo]))
    cap = np.unique(m["triangles"][m["surface_ids"] == ids["cs_cap_surface_id"]])
    rep["stub"]["cap_nodes"] = len(cap)
    rep["stub"]["fat_tets_using_cap_nodes"] = int(np.isin(FT, cap).any(1).sum())
    rep["stub"]["min_distance_fat_nodes_to_cap_nodes_mm"] = float(
        cKDTree(xh[cap]).query(P[used])[0].min()
    )
    rep["stub"]["min_distance_fat_nodes_to_stub_nodes_mm"] = float(
        cKDTree(xh[csn]).query(P[used])[0].min()
    )
    # thickness: fat outer-surface vertices (not on heart nodes) to the heart surface
    top = np.setdiff1d(np.unique(fb[~inner]), np.arange(nh))
    dist = FS.triangle_distance(P[top], xh, hb)
    rep["thickness_mm_outer_vertices"] = {
        "n": len(top),
        "p5_p25_p50_p75_p95_max": [float(np.percentile(dist, q)) for q in (5, 25, 50, 75, 95)]
        + [float(dist.max())],
    }
    # tubes
    rep["tubes"] = {}
    fat_loc = _cell_locator(FT, P)
    for nm in TREES:
        s, X, gz, gi = _tree_surface(trees_dir, nm)
        r = gz["radius"][gi]
        inf = np.array([fat_loc.FindCell(p) >= 0 for p in X])
        inh = np.array([loc.FindCell(p) >= 0 for p in X])
        cl = gz["points"]
        big = gz["radius"] >= THICK_RADIUS_MM
        cinf = np.array([fat_loc.FindCell(p) >= 0 for p in cl])
        cinh = np.array([loc.FindCell(p) >= 0 for p in cl])
        f = s.faces.reshape(-1, 4)[:, 1:]
        ar = tri_area(X, f)
        rep["tubes"][nm] = {
            "surface_vertices": len(X),
            "in_fat_percent": float(100 * inf.mean()),
            "in_heart_tissue_percent": float(100 * inh.mean()),
            "in_fat_percent_radius_ge_0p5": float(100 * inf[r >= THICK_RADIUS_MM].mean()),
            "area_percent_faces_all_vertices_in_fat": float(
                100 * ar[inf[f].all(1)].sum() / ar.sum()
            ),
            "centreline_points": len(cl),
            "centreline_in_fat_percent": float(100 * cinf.mean()),
            "centreline_in_fat_or_heart_percent": float(100 * (cinf | cinh).mean()),
            "centreline_ge_0p5_in_fat_percent": float(100 * cinf[big].mean()),
        }
    return rep


def wall_above(m, fat, trees_dir, ids):
    """Where do tube vertices stand above the heart + fat envelope by more than 0.3 mm?"""
    xh = m["nodes"] * 1e3
    d = np.load(fat)
    P, FT = d["points"], d["fat_cells"]
    cells = np.vstack([m["cells"], FT])
    b, _ = J.boundary_faces(cells)
    if "void_cells" in d.files and len(d["void_cells"]):
        vk = {tuple(k) for k in np.sort(J.boundary_faces(d["void_cells"])[0], 1)}
        b = b[[tuple(k) not in vk for k in np.sort(b, 1)]]
    env = _envelope(P, b)
    csm = m["groups"] == ids["cs_group"]
    cs = np.unique(m["cells"][csm])
    cst = cKDTree(xh[cs])
    csb, _ = J.boundary_faces(m["cells"][csm])
    sloc = FV.HeartLocator(xh, m["cells"][csm])
    cap = np.unique(m["triangles"][m["surface_ids"] == ids["cs_cap_surface_id"]])
    c0 = xh[cap].mean(0)
    res = {}
    for nm in TREES:
        _, X, gz, gi = _tree_surface(trees_dir, nm)
        r = gz["radius"][gi]
        ok = r >= THICK_RADIUS_MM
        sd = np.maximum(
            np.asarray(pv.PolyData(X[ok]).compute_implicit_distance(env)["implicit_distance"]), 0
        )
        Xo = X[ok]
        bad = sd > 0.3
        ds_face = FS.triangle_distance(Xo, xh, csb)
        in_stub = ds_face < 0.5
        in_stub |= sloc.inside(Xo)
        ds = cst.query(Xo)[0]
        dc = np.linalg.norm(Xo - c0, axis=1)
        res[nm] = {
            "vertices": int(ok.sum()),
            "above_0p3": int(bad.sum()),
            "p95": float(np.percentile(sd, 95)),
            "above_0p3_within_10mm_of_stub": int((bad & (ds < 10)).sum()),
            "above_0p3_within_25mm_of_cap": int((bad & (dc < 25)).sum()),
            "p95_excluding_within_10mm_of_stub": float(np.percentile(sd[ds >= 10], 95))
            if (ds >= 10).any()
            else None,
            "p95_excluding_within_25mm_of_cap": float(np.percentile(sd[dc >= 25], 95)),
            "max_mm": float(sd.max()),
            "stub_as_vessel_excluded_vertices": int(in_stub.sum()),
            "p95_stub_as_vessel": float(np.percentile(sd[~in_stub], 95)),
            "above_0p3_not_stub_vessel": int((bad & ~in_stub).sum()),
            "bad_centroid": Xo[bad].mean(0).round(1).tolist() if bad.any() else None,
            "bad_mean_radius": float(r[ok][bad].mean()) if bad.any() else None,
        }
    return res
