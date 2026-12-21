"""Driver: CT label map -> simulation-ready four-chamber tetrahedral mesh (stage 1).

    python -m cardioforger.components.ct_mesh.build --case 1 --output DIR

Writes ``mesh.npz`` (nodes in metres, cells, labels, triangles, surface_ids and the
``closure_copy`` flag of the surface rows) and ``build.json`` (inputs, parameters, volumes,
wall-thickness and quality statistics, timings, warnings). Fibers, unloaded state,
surround tissue and EP belong to other stages.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import aorta as AO
from . import labels as L
from . import tetmesh as T
from . import vessel_table as VT
from . import walls as W

PIPELINE_VERSION = "ct-mesh-stage1-v2"
CAVITY_BLOOD = {  # surface id -> (name, canonical classes whose label volume it corresponds to)
    131: ("LV", (L.Canon.LV,)),
    130: ("RV", (L.Canon.RV,)),
    133: ("LA", (L.Canon.LA, L.Canon.LAA, L.Canon.PV)),
    132: ("RA", (L.Canon.RA, L.Canon.SVC, L.Canon.IVC)),
}
CAVITY_NAMES = ("LV", "RV", "LA", "RA")
CHAMBER_OF_SURFACE = {131: W.CH_LV, 130: W.CH_RV, 133: W.CH_LA, 132: W.CH_RA}
# acceptance bounds stated in build.json (checked, never relaxed per case)
BOUNDS = {
    "min_dihedral_deg": 5.0,  # every cell (contract failure threshold is 4.0)
    "min_mean_ratio": 0.05,  # every cell (contract failure threshold is 0.04)
    # smallest cell volume relative to the median cell: the existing mesh has 0.0135; the
    # optimizer aims at ``volume_floor_over_median`` and the bound is the existing mesh's value
    "min_volume_over_median": 0.0135,
    "volume_floor_over_median": 0.03,
    "min_wall_thickness_factor": 1.5,  # wall thickness >= factor x surface sampling (3 mm)
    "cavity_volume_vs_blood_model_rel": 0.05,  # LV/RV/LA/RA, mesh divergence volume vs blood model
    # directed edges shared by wall and closure copy (closed, but not manifold there)
    "max_manifold_defect_edges": 100,
}


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


END_CAP_IDS = VT.DEFAULT.end_cap_ids  # outlets of AO/PA, SVC, IVC, PV1-4 (the default vessel table)
END_CREASE_COS = np.cos(np.radians(45.0))
END_WALL_REACH_MM = 6.0  # the annular wall faces reach at most this far beyond the lumen rim


def complete_vessel_end_nodes(
    nodes, cells, triangles, surface_ids, closure_copy, ends=(), per_cap=None, cap_ids=END_CAP_IDS
):
    """The clamped node set of every vessel end, completed to the whole end ring.

    ``ends`` (nodes of the annular cut faces the plane test of the surface builder found) is
    united with, for every cap (``cap_ids``, default ``END_CAP_IDS``: the end caps of the vessel
    table): the nodes of the cap rows (the lumen rim) and
    all nodes of the annular wall faces of the end, i.e. the boundary faces of the cells without
    a surface row that touch the rim and are connected to it through edges that are not creases
    (normals within 45 degrees), whose normal is within 45 degrees of the cap normal, that lie
    within 2 mm of the cap's plane band and within ``END_WALL_REACH_MM`` of the lumen rim,
    laterally. The plane test missed the nodes of faces
    that the relaxed iso-surface tilts or lifts off the cut plane (0.7-2.1 mm), so a rim was
    clamped only partly (52-100 % of its nodes) and the unclamped side moved. Returns the sorted
    node ids."""
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells, np.int64)
    tris = np.asarray(triangles, np.int64)
    ids = np.asarray(surface_ids)
    clo = np.asarray(closure_copy, bool)
    n = len(nodes)
    # boundary faces of the cells that carry no surface row (annular cut faces, bare outer walls)
    fcs = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    sf = np.sort(fcs, axis=1)
    key = (sf[:, 0] * n + sf[:, 1]) * n + sf[:, 2]
    uk, first, cnt = np.unique(key, return_index=True, return_counts=True)
    bnd = fcs[first[cnt == 1]]
    bkey = uk[cnt == 1]
    st = np.sort(tris, axis=1)
    rkey = (st[:, 0] * n + st[:, 1]) * n + st[:, 2]
    free = bnd[~np.isin(bkey, rkey)]
    a, b, c = nodes[free[:, 0]], nodes[free[:, 1]], nodes[free[:, 2]]
    fnrm = np.cross(b - a, c - a)
    fnrm /= np.linalg.norm(fnrm, axis=1, keepdims=True) + 1e-300
    fcen = (a + b + c) / 3
    out = set(int(v) for v in np.asarray(ends, np.int64).ravel())
    for cap_id in cap_ids:
        cap = tris[(ids == cap_id) & ~clo]
        if not len(cap):
            continue
        ek = np.sort(np.concatenate([cap[:, [0, 1]], cap[:, [1, 2]], cap[:, [2, 0]]]), axis=1)
        eu, ec = np.unique(ek, axis=0, return_counts=True)
        rim_edges = eu[ec == 1]
        rim = np.unique(rim_edges)
        out.update(int(v) for v in rim)
        p = nodes[cap]
        cap_n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(0)
        cap_n /= np.linalg.norm(cap_n) + 1e-300
        cen = nodes[rim].mean(0)
        rel = nodes[rim] - cen
        lat_rim = np.linalg.norm(rel - np.outer(rel @ cap_n, cap_n), axis=1)
        plane = float(np.abs(rel @ cap_n).max()) + 2.0
        fr = fcen - cen
        lat = np.linalg.norm(fr - np.outer(fr @ cap_n, cap_n), axis=1)
        ok = (
            (np.abs(fnrm @ cap_n) > 0.7)
            & (np.abs(fr @ cap_n) < plane)
            & (lat < float(lat_rim.max()) + END_WALL_REACH_MM)
        )
        cand = np.flatnonzero(ok)
        if not len(cand):
            continue
        # edge-connect the candidate faces (shared edge, normals within the crease angle)
        fe = np.sort(
            np.concatenate([free[cand][:, [0, 1]], free[cand][:, [1, 2]], free[cand][:, [2, 0]]]),
            axis=1,
        )
        fid = np.tile(np.arange(len(cand)), 3)
        ekey = fe[:, 0] * n + fe[:, 1]
        order = np.argsort(ekey, kind="stable")
        ks, fs = ekey[order], fid[order]
        same = np.flatnonzero(ks[1:] == ks[:-1])
        u, v = fs[same], fs[same + 1]
        smooth = np.einsum("ij,ij->i", fnrm[cand[u]], fnrm[cand[v]]) >= END_CREASE_COS
        graph = sp.coo_matrix(
            (np.ones(smooth.sum()), (u[smooth], v[smooth])), shape=(len(cand),) * 2
        )
        _k, comp = connected_components(graph, directed=False)
        rim_keys = rim_edges[:, 0] * n + rim_edges[:, 1]
        seed = np.isin(ekey, rim_keys).reshape(3, -1).any(0)
        if not seed.any():
            continue
        keep = np.isin(comp, np.unique(comp[seed]))
        found = np.unique(free[cand[keep]])
        out.update(int(v) for v in found)
        if per_cap is not None:
            per_cap[cap_id] = np.union1d(found, rim)
    return np.array(sorted(out), np.int64)


PASSIVE_VESSEL_LABEL = 40
END_PLANE_BAND_MM = 2.0  # terminal cross-section: this far beyond the cap rim's plane band


def _cap_frames(nodes, triangles, surface_ids, closure_copy, cap_ids=END_CAP_IDS):
    """Per present cap id: (center, unit normal, plane half-band mm, lateral reach mm) of the
    terminal cross-section, from the rim of the cap rows (as ``complete_vessel_end_nodes``)."""
    tris = np.asarray(triangles, np.int64)
    ids = np.asarray(surface_ids)
    clo = np.asarray(closure_copy, bool)
    out = {}
    for cap_id in cap_ids:
        cap = tris[(ids == cap_id) & ~clo]
        if not len(cap):
            continue
        ek = np.sort(np.concatenate([cap[:, [0, 1]], cap[:, [1, 2]], cap[:, [2, 0]]]), axis=1)
        eu, ec = np.unique(ek, axis=0, return_counts=True)
        rim = np.unique(eu[ec == 1])
        p = nodes[cap]
        nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]).sum(0)
        nrm /= np.linalg.norm(nrm) + 1e-300
        cen = nodes[rim].mean(0)
        rel = nodes[rim] - cen
        lat = np.linalg.norm(rel - np.outer(rel @ nrm, nrm), axis=1)
        out[int(cap_id)] = (
            cen,
            nrm,
            float(np.abs(rel @ nrm).max()) + END_PLANE_BAND_MM,
            float(lat.max()) + END_WALL_REACH_MM,
        )
    return out


def terminal_section_cap(nodes, triangles, surface_ids, closure_copy, which, cap_ids=END_CAP_IDS):
    """For the node ids ``which`` (``nodes`` in mm): the cap id whose terminal cross-section (the
    plane band and lateral reach of ``complete_vessel_end_nodes``) contains the node, else -1."""
    nodes = np.asarray(nodes, float)
    which = np.asarray(which, np.int64)
    cap = np.full(len(which), -1, np.int64)
    frames = _cap_frames(nodes, triangles, surface_ids, closure_copy, cap_ids)
    for cap_id, (cen, nrm, band, reach) in frames.items():
        rel = nodes[which] - cen
        ax = rel @ nrm
        lat = np.linalg.norm(rel - np.outer(ax, nrm), axis=1)
        cap[(cap < 0) & (np.abs(ax) <= band) & (lat <= reach)] = cap_id
    return cap


END_EXTREMITY_RADIUS_MM = 20.0  # neighborhood of the closed-end (dome) test
END_EXTREMITY_BAND_MM = 3.5  # a dome node lies within this of the neighborhood's axial extreme


def closed_end_nodes(nodes, cells, which):
    """For the node ids ``which`` (``nodes`` in mm): True where the node is at the axial extreme
    of its neighborhood, i.e. at the closed end of a tube (a dome without cap rows). The axis is
    the principal direction of the used nodes within ``END_EXTREMITY_RADIUS_MM``; the node is
    within ``END_EXTREMITY_BAND_MM`` of the far end of their projection on it. A ring in the
    middle of a tube has mesh on both sides and fails."""
    nodes = np.asarray(nodes, float)
    which = np.asarray(which, np.int64)
    used = np.unique(np.asarray(cells, np.int64))
    tree = cKDTree(nodes[used])
    out = np.zeros(len(which), bool)
    for i, v in enumerate(which):
        nb = nodes[used[tree.query_ball_point(nodes[v], END_EXTREMITY_RADIUS_MM)]]
        if len(nb) < 8:
            continue
        c = nb - nb.mean(0)
        axis = np.linalg.svd(c, full_matrices=False)[2][0]
        t = (nb - nodes[v]) @ axis
        out[i] = t.max() <= END_EXTREMITY_BAND_MM or t.min() >= -END_EXTREMITY_BAND_MM
    return out


def vessel_only_nodes(n, cells, labels):
    """Boolean per node: at least one cell attached and every attached cell is passive vessel wall
    (label ``PASSIVE_VESSEL_LABEL``)."""
    cells = np.asarray(cells, np.int64)
    labels = np.asarray(labels)
    used = np.zeros(n, bool)
    used[cells.ravel()] = True
    other = np.zeros(n, bool)
    other[cells[labels != PASSIVE_VESSEL_LABEL].ravel()] = True
    return used & ~other


def distal_vessel_end_nodes(
    nodes,
    cells,
    labels,
    triangles,
    surface_ids,
    closure_copy,
    ends=(),
    report=None,
    cap_ids=END_CAP_IDS,
):
    """The nodes the solver fixes, by rule: the distal end ring of every passive vessel stub.

    Candidates are the completed end rings of the caps (``complete_vessel_end_nodes`` without prior
    flags) and the given ``ends``. A candidate is kept only if every cell attached to it is passive
    vessel wall (label 40) and it lies on the terminal cross-section of a cap (``cap_ids``;
    within the cap rim's plane band plus ``END_PLANE_BAND_MM``, laterally within the rim plus
    ``END_WALL_REACH_MM``) or, for a given node, at a closed tube end without cap rows (a dome of
    an arch branch, ``closed_end_nodes``). Never a myocardial, valve-ring or other non-vessel
    node, and never a stale ring inside a stub: earlier extension stages kept the old end
    rings (atrial junction rings included) when they appended a longer stub. ``nodes`` in mm.
    Returns the sorted node ids; ``report`` (dict) receives the counts given, kept, dropped and
    kept per cap."""
    nodes = np.asarray(nodes, float)
    ring = complete_vessel_end_nodes(
        nodes, cells, triangles, surface_ids, closure_copy, (), cap_ids=cap_ids
    )
    given = np.unique(np.asarray(ends, np.int64).ravel())
    cand = np.union1d(ring, given)
    vessel = vessel_only_nodes(len(nodes), cells, labels)[cand]
    cap = terminal_section_cap(nodes, triangles, surface_ids, closure_copy, cand, cap_ids)
    dome = np.zeros(len(cand), bool)
    test = vessel & (cap < 0) & np.isin(cand, given)
    dome[test] = closed_end_nodes(nodes, cells, cand[test])
    keep = vessel & ((cap >= 0) | dome)
    out = cand[keep]
    if report is not None:
        was = np.isin(cand, given)
        report.update(
            given=len(given),
            kept=len(out),
            dropped_non_vessel=int((~vessel & was).sum()),
            dropped_not_on_end=int((vessel & (cap < 0) & ~dome & was).sum()),
            kept_closed_ends=int(dome.sum()),
            added=int((keep & ~was).sum()),
            per_cap={
                int(c): int(k)
                for c, k in zip(*np.unique(cap[keep], return_counts=True), strict=True)
            },
        )
    return out


def face_adjacency_components(cells: np.ndarray) -> int:
    """Number of components of the tetrahedra connected through shared faces."""
    faces = np.concatenate(
        [cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]]
    )
    faces = np.sort(faces, axis=1)
    owner = np.tile(np.arange(len(cells)), 4)
    n = int(cells.max()) + 1
    key = faces[:, 0].astype(np.int64) * n * n + faces[:, 1].astype(np.int64) * n + faces[:, 2]
    order = np.argsort(key, kind="stable")
    ks, os_ = key[order], owner[order]
    same = np.flatnonzero(ks[1:] == ks[:-1])
    graph = sp.coo_matrix(
        (np.ones(len(same)), (os_[same], os_[same + 1])), shape=(len(cells), len(cells))
    )
    return int(connected_components(graph, directed=False)[0])


def opposing_thickness(points, tris, reach=8.0):
    """Per-vertex distance (mm) to the nearest triangle of the opposite sheet of the tissue.

    ``tris`` must be oriented out of the tissue. A triangle is an opposite sheet when it faces
    against the vertex normal and lies behind the vertex; only sheets within ``reach`` count
    (inf otherwise).
    """
    a, b, c = (points[tris[:, i]] for i in range(3))
    nt = np.cross(b - a, c - a)
    area = np.linalg.norm(nt, axis=1)
    nt /= area[:, None] + 1e-300
    vn = np.zeros_like(points)
    for i in range(3):
        np.add.at(vn, tris[:, i], nt * area[:, None])
    vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-300
    lists = cKDTree((a + b + c) / 3).query_ball_point(points, reach)
    vi = np.repeat(np.arange(len(points)), [len(x) for x in lists])
    ti = np.concatenate([np.asarray(x, np.int64) for x in lists])
    keep = ~(tris[ti] == vi[:, None]).any(1)
    vi, ti = vi[keep], ti[keep]
    facing = (nt[ti] * vn[vi]).sum(1) < -0.5
    vi, ti = vi[facing], ti[facing]
    q = T.closest_points_on_triangles(points[vi], a[ti], b[ti], c[ti])
    rel = q - points[vi]
    dist = np.linalg.norm(rel, axis=1)
    behind = (rel * vn[vi]).sum(1) < -0.3 * dist
    out = np.full(len(points), np.inf)
    np.minimum.at(out, vi[behind], dist[behind])
    return out


def boundary_check(cells, tris, ids, closure):
    """Compare the tetrahedral boundary faces with the surface rows that bound tissue."""
    n = int(max(cells.max(), tris.max())) + 1

    def keys(f):
        f = np.sort(f, axis=1).astype(np.int64)
        return f[:, 0] * n * n + f[:, 1] * n + f[:, 2]

    faces = np.concatenate(
        [cells[:, [0, 1, 2]], cells[:, [0, 1, 3]], cells[:, [0, 2, 3]], cells[:, [1, 2, 3]]]
    )
    k = keys(faces)
    uk, cnt = np.unique(k, return_counts=True)
    boundary = uk[cnt == 1]
    wall_ids = {130, 131, 132, 133, 175, 178, 160}
    rows = np.isin(ids, list(wall_ids)) & ~closure
    surface = np.unique(keys(tris[rows]))
    return {
        "tet_boundary_faces": len(boundary),
        "surface_rows_bounding_tissue": len(surface),
        "tet_boundary_faces_without_surface_row": len(np.setdiff1d(boundary, surface)),
        "surface_rows_without_tet_face": len(np.setdiff1d(surface, boundary)),
        "interior_faces_shared_by_more_than_two_cells": int((cnt > 2).sum()),
    }


def normal_roughness(nodes, triangles, radius):
    """Angle (deg) between each triangle normal and the mean normal of the triangles within
    ``radius`` (a proxy of how well the faces follow the smooth wall)."""
    p = nodes[triangles]
    n = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    area = np.linalg.norm(n, axis=1)
    n /= area[:, None] + 1e-300
    centre = p.mean(1)
    lists = cKDTree(centre).query_ball_point(centre, radius)
    out = np.empty(len(triangles))
    for i, members in enumerate(lists):
        mean = (n[members] * area[members, None]).sum(0)
        mean /= np.linalg.norm(mean) + 1e-300
        out[i] = np.degrees(np.arccos(np.clip(n[i] @ mean, -1, 1)))
    return out


def thickness_summary(d):
    if len(d) == 0:
        return None
    return {
        "n": len(d),
        "min": float(d.min()),
        "p1": float(np.percentile(d, 1)),
        "p5": float(np.percentile(d, 5)),
        "median": float(np.median(d)),
        "p95": float(np.percentile(d, 95)),
    }


def build_mesh(
    vol: L.LabelVolume,
    wall_params: W.WallParams,
    mesh_params: T.MeshParams,
    log=print,
    model: W.TissueModel | None = None,
):
    """Canonical (already resampled, cleaned) volume -> mesh dict + build report.

    ``model`` (the tissue model of ``vol``) is reused by the surface variants of ``run``."""
    report: dict = {"timing_s": {}}
    warnings: list[str] = []

    def stage(name, t0):
        report["timing_s"][name] = round(time.time() - t0, 2)

    t = time.time()
    if model is None:
        model = W.synthesize(vol, wall_params)
    stage("walls", t)
    warnings += model.warnings
    report["walls"] = model.report

    # fixed policy, not per-case tuning: relaxed iso-surface first; if TetGen rejects it as
    # self-intersecting (thin walls), the unrelaxed iso-surface of the same field is used
    r0, f0 = mesh_params.relax_iterations, mesh_params.short_edge_fraction
    attempts = [(r0, f0)] + (
        [(r0, 0.5 * f0), (max(1, r0 // 3), 0.5 * f0), (0, 0.5 * f0), (0, 0.0)] if r0 else []
    )
    for attempt, (relax, short_fraction) in enumerate(attempts):
        params_i = T.MeshParams(
            **{
                **mesh_params.as_dict(),
                "relax_iterations": relax,
                "short_edge_fraction": short_fraction,
            }
        )
        t = time.time()
        surf = T.build_surface(model, params_i)
        stage("surface", t)
        holes = T.enclosed_voids(model)
        if len(holes):
            warnings.append(f"{len(holes)} enclosed void(s) inside the tissue; hole seeds added")
        t = time.time()
        try:
            nodes_mm, cells, tinfo = T.tetrahedralize(surf.points, surf.triangles, params_i, holes)
        except RuntimeError as exc:
            if attempt + 1 == len(attempts):
                raise
            warnings.append(
                f"TetGen rejected the surface ({exc}); retried with relaxation "
                f"{attempts[attempt + 1][0]}"
                f" and short-edge merging {attempts[attempt + 1][1]:.2f}"
            )
            continue
        stage("tetgen", t)
        break
    report["tetgen"] = tinfo
    warnings += surf.warnings

    # positive orientation first (the relocation and collapse tests need it)
    vol6, _q, _dmin, _dmax = T.tet_quality(nodes_mm, cells)
    flip = vol6 < 0
    if flip.any():
        cells[flip] = cells[flip][:, [0, 2, 1, 3]]
    nodes_mm, cells, s_tris0, s_cls0, dropped, _ = T.drop_small_components(
        nodes_mm, cells, surf.triangles, surf.cls
    )
    if dropped:
        warnings.append(f"{dropped} cells of pinched-off tetrahedral fragments were removed")

    # Element quality. TetGen keeps the (noisy) surface, so flat wedge tetrahedra sit under
    # nearly planar surface pairs: 1) relocate nodes of poor cells (interior nodes towards
    # their neighbors, surface nodes may dent inward by < 1.2 mm), 2) collapse what stays
    # flat (class-boundary vertices, i.e. disk loops, are never removed), 3) relocate again.
    t = time.time()
    nbr = T.triangle_neighbours(s_tris0)
    mixed = np.zeros(len(nodes_mm), bool)
    for e in range(3):
        other = np.where(nbr[:, e] >= 0, s_cls0[np.maximum(nbr[:, e], 0)], -1)
        diff = other != s_cls0
        mixed[s_tris0[diff, e]] = True
        mixed[s_tris0[diff, (e + 1) % 3]] = True
    n_before = len(cells)
    thr = mesh_params.optimize_threshold_deg
    p0 = nodes_mm[cells]
    median_volume = float(
        np.median(
            np.abs(
                np.einsum(
                    "ij,ij->i",
                    np.cross(p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0]),
                    p0[:, 3] - p0[:, 0],
                )
            )
            / 6
        )
    )
    floor = BOUNDS["volume_floor_over_median"] * median_volume
    nodes_mm, opt1 = T.optimize_nodes(
        nodes_mm,
        cells,
        s_tris0,
        thr,
        volume_floor=floor,
        max_surface_move=mesh_params.surface_move_mm,
    )
    cells, s_tris, s_cls, gone, crep = T.collapse_slivers(
        nodes_mm, cells, s_tris0, s_cls0, mixed, mesh_params.sliver_threshold_deg
    )
    remap = np.cumsum(~gone) - 1
    nodes_mm, cells, s_tris = nodes_mm[~gone], remap[cells], remap[s_tris]
    nodes_mm, opt2 = T.optimize_nodes(
        nodes_mm,
        cells,
        s_tris,
        thr,
        volume_floor=floor,
        max_surface_move=mesh_params.surface_move_mm,
    )
    stage("quality_pass", t)
    crep["cells_before"] = n_before
    crep["relocation_moves"] = [opt1["moves"], opt2["moves"]]
    report["quality_pass"] = crep
    nodes_mm, cells, s_tris, s_cls, dropped2, _ = T.drop_small_components(
        nodes_mm, cells, s_tris, s_cls
    )
    if dropped2:
        warnings.append(
            f"{dropped2} cells of pinched-off tetrahedral fragments were removed after the collapse"
        )
    if mesh_params.cut_rim_polish_rings > 0:
        polish = []
        for mode in ("project", "ellipse"):  # into the plane first, then even and elliptical
            for _pass in range(3):  # what the cells did not allow in one pass may in the next
                nodes_mm, rep_p = T.planarize_cut_rims(
                    nodes_mm,
                    cells,
                    s_tris,
                    s_cls,
                    model.cuts,
                    rings=mesh_params.cut_rim_polish_rings,
                    mode=mode,
                )
                rep_p["mode"] = mode
                polish.append(rep_p)
        walls_by_name = {
            "aorta": wall_params.vessel_wall,
            "pulmonary_artery": wall_params.vessel_wall,
            "superior_vena_cava": wall_params.cava_wall,
            "inferior_vena_cava": wall_params.cava_wall,
            "pulmonary_vein": wall_params.pv_wall,
        }
        walls_by_name = {k: v + wall_params.stub_wall_extra_mm for k, v in walls_by_name.items()}
        nodes_mm, outer_rep = T.round_outer_edges(
            nodes_mm, cells, s_tris, s_cls, model.cuts, walls_by_name
        )
        report["cut_outer_edges"] = outer_rep
        report["cut_rim_polish"] = {
            "passes": polish,
            "rim_rms_before_after_max_after_mm": {
                k: [polish[0]["rim_rms_before_after_max_after_mm"][k][0], *v[1:]]
                for k, v in polish[-1]["rim_rms_before_after_max_after_mm"].items()
            },
        }
    surf = T.SurfaceResult(nodes_mm, s_tris, s_cls, surf.report, [])
    t = time.time()
    tris, ids, closure, srep, swarn, end_faces = T.assemble_surfaces(model, surf)
    stage("surfaces_and_disks", t)
    warnings += swarn
    report["surfaces"] = {**surf.report, **srep, "relax_iterations_used": relax}
    n_surface = len(np.unique(s_tris))

    # orientation: positive volume as in the solver mesh (det of edges > 0)
    vol6, q, dmin, dmax = T.tet_quality(nodes_mm, cells)
    flip = vol6 < 0
    if flip.any():
        if flip.all():
            cells = cells[:, [0, 2, 1, 3]]
        else:
            cells[flip] = cells[flip][:, [0, 2, 1, 3]]
        vol6, q, dmin, dmax = T.tet_quality(nodes_mm, cells)
    cell_label, miss = T.cell_labels(model, nodes_mm, cells)
    if miss:
        warnings.append(f"{miss} cell centroids fell outside the tissue image (nearest label used)")
    cell_label, label_rep = T.regularize_cell_labels(
        nodes_mm, cells, cell_label, tris, ids, closure
    )
    report["label_regularization"] = {"cells_outside_tissue_image": miss, **label_rep}
    cell_label, myo_rep = T.guard_thin_myocardium(nodes_mm, cells, cell_label, tris, ids, closure)
    report["myocardium_guard"] = myo_rep

    # boundary completeness: every tetrahedron boundary face must be a wall/epicardium/cut
    # face of the surface rows (cavity ids, 175/178 and 160, i.e. not a cell-less disk or
    # closure copy) and vice versa; the cavity surfaces are closed (checked below), so
    # nothing leaks
    boundary_report = boundary_check(cells, tris, ids, closure)
    # Surface 160 only where the owner cell is myocardium 30-33; outer faces of the root wall
    # and the rings (including the annular cut faces of the arterial roots) carry no surface id.
    # The nodes of every annular wall cut face at a vessel end (arterial, venous, caval; also
    # those venous ones that keep 160) are reported as vessel_end_nodes.
    end_rows = np.zeros(len(tris), bool)
    end_rows[: len(end_faces)] = end_faces
    owner_label = cell_label[T.boundary_face_owner(cells, tris)]
    drop = (ids == T.EPICARDIUM) & ~np.isin(owner_label, (30, 31, 32, 33))
    boundary_report["epicardium_rows_without_id"] = int(drop.sum())
    boundary_report["epicardium_rows_without_id_by_owner_label"] = {
        int(k): int(v)
        for k, v in zip(*np.unique(owner_label[drop & ~end_rows], return_counts=True), strict=True)
    }
    end_node_ids = np.unique(tris[end_rows & (ids == T.EPICARDIUM)])
    n_plane_test = len(end_node_ids)
    end_node_ids = complete_vessel_end_nodes(nodes_mm, cells, tris, ids, closure, end_node_ids)
    boundary_report["vessel_end_nodes_plane_test"] = int(n_plane_test)
    # Surface 160 does not wrap the tube part of the venous and caval stubs (cap back to the
    # ostium plus a collar onto the atrial body): the surround pad cannot follow 7-12 mm tubes
    boundary_report["stub_walls_without_id"] = stub_rows = []
    zone = getattr(model, "stub_zone", None)
    if zone is not None:
        cen_idx = np.rint(nodes_mm[tris].mean(1) / model.h).astype(int)
        cen_idx = np.clip(cen_idx, 0, np.array(zone.shape) - 1)
        in_zone = zone[tuple(cen_idx.T)]
        stub_drop = (ids == T.EPICARDIUM) & ~drop & (in_zone > 0)
        p0, p1, p2 = (nodes_mm[tris[:, i]] for i in range(3))
        area = 0.5 * np.linalg.norm(np.cross(p1 - p0, p2 - p0), axis=1)
        cap_ids = np.array(T.CAVA_CAP_IDS + T.LA_VEIN_CAP_IDS)
        cap_rows = np.isin(ids, cap_ids) & ~closure
        cap_cent = {
            int(k): nodes_mm[tris[cap_rows & (ids == k)]].mean(1).mean(0)
            for k in cap_ids
            if (cap_rows & (ids == k)).any()
        }
        for k, stub in enumerate(model.stubs, start=1):
            rows = stub_drop & (in_zone == k)
            c = np.array(stub["centre_mm"])
            cap = (
                min(cap_cent, key=lambda i: float(np.linalg.norm(cap_cent[i] - c)))
                if cap_cent
                else None
            )
            stub_rows.append(
                {
                    "kind": stub["kind"],
                    "cap_surface_id": cap,
                    "excluded_area_mm2": float(area[rows].sum()),
                    "excluded_triangles": int(rows.sum()),
                    "stub_blood_voxels": stub["blood_voxels"],
                }
            )
        drop = drop | stub_drop
    tris, ids, closure = tris[~drop], ids[~drop], closure[~drop]

    # volumes ----------------------------------------------------------------------
    # output frame LPS (x patient left, y posterior, z superior; the frame of the existing
    # mesh, checked on case.npz): the RAS world of the NIfTI rotated by 180 degrees about z
    # (a proper rotation: the cell orientation is unchanged, checked below)
    lps_flip = np.diag([-1.0, -1.0, 1.0])
    nodes_m = ((nodes_mm + vol.origin) @ lps_flip) * 1e-3
    s_m = np.diag([-1e-3, -1e-3, 1e-3, 1.0])
    working = np.eye(4)
    working[:3, :3] = np.eye(3) * model.h
    working[:3, 3] = vol.origin
    affine = np.asarray(vol.info.get("affine", np.eye(4)), float)
    p_m = nodes_m[cells]
    vol_m = np.einsum(
        "ij,ij->i", np.cross(p_m[:, 1] - p_m[:, 0], p_m[:, 2] - p_m[:, 0]), p_m[:, 3] - p_m[:, 0]
    )
    if not ((vol_m > 0) == (vol6 > 0)).all() or not (vol_m > 0).all():
        raise RuntimeError("the LPS rotation changed the cell orientation")
    report["frame"] = {
        "name": "LPS",
        "axes": "x = patient left, y = posterior, z = superior (metres); source world is RAS "
        "mm; mesh = diag(-1e-3, -1e-3, 1e-3) applied to RAS (proper rotation, det +1)",
        "input_voxel_to_mesh_m": (s_m @ affine).tolist(),
        "working_grid_voxel_to_mesh_m": (s_m @ working).tolist(),
        "working_grid_spacing_mm": model.h,
        "orientation_checked_positive_cells": int((vol_m > 0).sum()),
    }
    h = model.h
    vox_ml = h**3 * 1e-3
    cav = {}
    for sid, (name, classes) in CAVITY_BLOOD.items():
        sel = ids == sid
        v, open_edges, multi = T.closed_surface_volume(nodes_mm, tris[sel])
        label_ml = sum(float((vol.data == int(c)).sum()) for c in classes) * vox_ml
        model_ml = float((model.blood == CHAMBER_OF_SURFACE[sid]).sum()) * vox_ml
        mesh_ml = v * 1e-3
        cav[name] = {
            "surface_id": sid,
            "label_volume_ml_untruncated": label_ml,
            "model_blood_volume_ml": model_ml,
            "mesh_volume_ml": mesh_ml,
            "mesh_vs_model_rel": (mesh_ml - model_ml) / model_ml if model_ml else None,
            "mesh_vs_label_rel": (mesh_ml - label_ml) / label_ml if label_ml else None,
            "open_edges": open_edges,
            "nonmanifold_directed_edges": multi,
            "triangles": int(sel.sum()),
        }
    # arterial root lumens: wall + (reversed upstream disk) + distal disk
    for sid, name, up, far, ch in (
        (175, "AO_lumen", 173, 176, W.CH_AO),
        (178, "PA_lumen", 174, 177, W.CH_PA),
    ):
        rows = np.concatenate([tris[ids == sid], tris[ids == up][:, ::-1], tris[ids == far]])
        if len(rows):
            v, open_edges, multi = T.closed_surface_volume(nodes_mm, rows)
            model_ml = float((model.blood == ch).sum()) * vox_ml
            cav[name] = {
                "surface_id": sid,
                "model_blood_volume_ml": model_ml,
                "mesh_volume_ml": v * 1e-3,
                "mesh_vs_model_rel": (v * 1e-3 - model_ml) / model_ml if model_ml else None,
                "open_edges": open_edges,
                "nonmanifold_directed_edges": multi,
            }
    report["cavities"] = cav
    tissue_ml = float(np.abs(vol6).sum() * 1e-3)
    report["tissue_volume_ml"] = {
        "mesh": tissue_ml,
        "tissue_image": float((model.tissue > 0).sum() * vox_ml),
        "by_label": {
            int(k): float(np.abs(vol6[cell_label == k]).sum() * 1e-3) for k in np.unique(cell_label)
        },
    }

    # wall thickness ------------------------------------------------------------------
    vertex_thickness = opposing_thickness(surf.points, surf.triangles)
    nbr_t = T.triangle_neighbours(surf.triangles)
    mixed_v = np.zeros(len(surf.points), bool)
    for e in range(3):
        other = np.where(nbr_t[:, e] >= 0, surf.cls[np.maximum(nbr_t[:, e], 0)], -1)
        diff = other != surf.cls
        mixed_v[surf.triangles[diff, e]] = True
        mixed_v[surf.triangles[diff, (e + 1) % 3]] = True
    near_edge = cKDTree(surf.points[mixed_v]).query(surf.points)[0] < 4.0
    thick = {}
    for name, ch in (
        ("LV", W.CH_LV),
        ("RV", W.CH_RV),
        ("LA", W.CH_LA),
        ("RA", W.CH_RA),
        ("AO", W.CH_AO),
        ("PA", W.CH_PA),
    ):
        on_chamber = np.zeros(len(surf.points), bool)
        on_chamber[surf.triangles[surf.cls == ch].ravel()] = True
        d = vertex_thickness[on_chamber & ~near_edge]
        thick[name] = thickness_summary(d[np.isfinite(d)])
    finite = vertex_thickness[~near_edge]
    thick["all_walls"] = thickness_summary(finite[np.isfinite(finite)])
    report["wall_thickness_mm"] = {
        "definition": "per surface vertex: distance to the nearest triangle of the opposite "
        "sheet of the tissue (facing away, behind the vertex, within 8 mm); vertices of the "
        "chamber's cavity surface, excluding those within 4 mm of a class-boundary loop (valve "
        "orifices, vessel ends), where the sheets meet. 'all_walls' covers every surface vertex.",
        "minimum_target_mm": BOUNDS["min_wall_thickness_factor"] * mesh_params.surface_mm,
        **thick,
    }

    # quality -----------------------------------------------------------------------------
    n_comp = face_adjacency_components(cells)
    used = np.zeros(len(nodes_mm), bool)
    used[cells.ravel()] = True
    edge = np.linalg.norm(nodes_mm[cells[:, 0]] - nodes_mm[cells[:, 1]], axis=1)
    report["mesh"] = {
        "nodes": len(nodes_mm),
        "surface_nodes": n_surface,
        "cells": len(cells),
        "unused_nodes": int((~used).sum()),
        "face_connected_components": n_comp,
        "cell_volume_min_mm3": float(vol6.min() / 1.0),
        "edge_length_mm_p1_p50_p99": np.percentile(edge, [1, 50, 99]).tolist(),
        "label_cell_counts": {int(k): int((cell_label == k).sum()) for k in np.unique(cell_label)},
    }
    report["quality"] = {
        "min_dihedral_deg": float(dmin.min()),
        "dihedral_p0.1_p1_p5_deg": np.percentile(dmin, [0.1, 1, 5]).tolist(),
        "max_dihedral_deg": float(dmax.max()),
        "mean_ratio_min": float(q.min()),
        "mean_ratio_p1_p5_p50": np.percentile(q, [1, 5, 50]).tolist(),
        "cells_min_dihedral_below_3deg": int((dmin < 3).sum()),
        "cells_min_dihedral_below_5deg": int((dmin < 5).sum()),
        "fraction_below_5deg": float((dmin < 5).mean()),
        "bounds": BOUNDS,
    }
    manifold_defects = sum(c["nonmanifold_directed_edges"] for c in cav.values())
    problems = []
    if n_comp != 1:
        problems.append(f"{n_comp} face-connected components")
    if (vol6 <= 0).any():
        problems.append("non-positive cell volumes")
    if dmin.min() < BOUNDS["min_dihedral_deg"]:
        problems.append(
            f"min dihedral {dmin.min():.2f} deg below {BOUNDS['min_dihedral_deg']} "
            f"({int((dmin < BOUNDS['min_dihedral_deg']).sum())} cells)"
        )
    if q.min() < BOUNDS["min_mean_ratio"]:
        problems.append(
            f"min mean ratio {q.min():.3f} below {BOUNDS['min_mean_ratio']} "
            f"({int((q < BOUNDS['min_mean_ratio']).sum())} cells)"
        )
    volume_ratio = float(np.abs(vol6).min() / np.median(np.abs(vol6)))
    report["quality"]["cell_volume_min_over_median"] = volume_ratio
    report["quality"]["cell_volume_median_mm3"] = float(np.median(np.abs(vol6)) / 1.0)
    if volume_ratio < BOUNDS["min_volume_over_median"]:
        problems.append(
            f"smallest cell is {volume_ratio:.4f} of the median volume "
            f"(bound {BOUNDS['min_volume_over_median']})"
        )
    epi = tris[ids == T.EPICARDIUM]
    rough = normal_roughness(nodes_m, epi, 4.5e-3)
    report["epicardium_smoothness"] = {
        "definition": "angle between each surface-160 triangle normal and the area-weighted mean "
        "normal of the 160 triangles within 4.5 mm; the same measure gives 1.6 / 2.5 / 6.3 deg "
        "(median / p75 / p95) on the existing main-root12 mesh",
        "triangles": len(epi),
        "normal_deviation_deg_p50_p75_p95": np.percentile(rough, [50, 75, 95]).tolist(),
    }
    report["boundary"] = boundary_report
    if (
        boundary_report["tet_boundary_faces_without_surface_row"]
        or boundary_report["surface_rows_without_tet_face"]
    ):
        problems.append(f"surface rows and tetrahedral boundary differ: {boundary_report}")
    for name, c in cav.items():
        if c["open_edges"]:
            problems.append(f"{name} cavity surface not closed ({c['open_edges']} open edges)")
        rel = c.get("mesh_vs_model_rel")
        if (
            name in CAVITY_NAMES
            and rel is not None
            and abs(rel) > BOUNDS["cavity_volume_vs_blood_model_rel"]
        ):
            problems.append(f"{name} volume differs from the blood model by {100 * rel:.1f}%")
    if manifold_defects > BOUNDS["max_manifold_defect_edges"]:
        problems.append(f"{manifold_defects} non-manifold directed edges in cavity surfaces")
    if any("unexpected boundary loop" in w or "not simple" in w for w in warnings):
        problems.append("unexpected surface class boundaries (see warnings)")
    report["problems"] = problems
    report["warnings"] = warnings
    vessel_end = np.zeros(len(nodes_mm), bool)
    vessel_end[end_node_ids] = True
    report["vessel_end_nodes"] = int(vessel_end.sum())
    mesh = {
        "nodes": nodes_m,
        "cells": cells.astype(np.int64),
        "labels": cell_label.astype(np.int64),
        "triangles": tris.astype(np.int64),
        "surface_ids": ids.astype(np.int64),
        "closure_copy": closure,
        "vessel_end_nodes": np.flatnonzero(vessel_end).astype(np.int64),
        "vessel_end_mask": vessel_end,
    }
    return mesh, report, model, surf


class _Rejected(Exception):
    """The input fails the coverage rules: no mesh is built."""


# Surface variants in a fixed order. TetGen is chaotic under small surface changes, so whether
# a case exists must not depend on one lucky surface: the first variant whose mesh passes the
# candidate contract wins; every attempt is recorded.
SURFACE_VARIANTS = (
    {"name": "default", "sample_jitter_seed": 0, "cut_rim_fairing_mm": 0.0},
    {"name": "rim0.4", "sample_jitter_seed": 0, "cut_rim_fairing_mm": 0.4},
    {"name": "seed1", "sample_jitter_seed": 1, "cut_rim_fairing_mm": 0.0},
    {"name": "seed1+rim0.4", "sample_jitter_seed": 1, "cut_rim_fairing_mm": 0.4},
    {"name": "seed2+rim0.8", "sample_jitter_seed": 2, "cut_rim_fairing_mm": 0.8},
    {"name": "seed3", "sample_jitter_seed": 3, "cut_rim_fairing_mm": 0.0, "relax_iterations": 4},
    {
        "name": "seed4+rim0.4",
        "sample_jitter_seed": 4,
        "cut_rim_fairing_mm": 0.4,
        "relax_iterations": 4,
    },
)


def contract_candidate(mesh: dict) -> dict:
    """``contract.check_mesh`` at stage candidate (identity fiber basis): names of failed checks."""
    from . import contract as C

    cm = C.CandidateMesh(
        nodes=mesh["nodes"],
        cells=mesh["cells"],
        labels=mesh["labels"],
        triangles=mesh["triangles"],
        surface_ids=mesh["surface_ids"],
        basis=np.tile(np.eye(3), (len(mesh["cells"]), 1, 1)),
        vessel_end_nodes=mesh.get("vessel_end_nodes"),
    )
    res = C.check_mesh(cm, stage="candidate")
    failed = [c.name for c in res.checks if c.status == "fail"]
    unknown = [c.name for c in res.checks if c.status == "unknown"]
    counts = res.counts() if callable(res.counts) else res.counts
    return {"counts": dict(counts), "failed": failed, "unknown": unknown}


def _build_v2(vol, wall_params, mesh_params, ignore):
    """Mesher v2 (``tetmesh2``): one deterministic attempt, no surface variants."""
    from . import tetmesh2

    t0 = time.time()
    rec = {"index": 0, "variant": "v2", "params": {}}
    try:
        mesh, rep, model = tetmesh2.build_mesh2(
            vol, wall_params, tetmesh2.MeshParams2(edge_mm=mesh_params.edge_mm), want_model=True
        )
    except Exception as exc:
        rec.update(
            passed=False, error=f"{type(exc).__name__}: {exc}", seconds=round(time.time() - t0, 1)
        )
        return None, None, None, [rec], {"index": 0, "variant": None}
    check = contract_candidate(mesh)
    check["failed"] = [n for n in check["failed"] if n not in ignore]
    rec.update(
        contract_counts=check["counts"],
        contract_failed=check["failed"],
        build_problems=rep["problems"],
        min_dihedral_deg=rep["quality"]["min_dihedral_deg"],
        passed=not check["failed"] and not rep["problems"],
        seconds=round(time.time() - t0, 1),
    )
    return mesh, rep, model, [rec], {"index": 0, "variant": "v2"}


def build_with_variants(vol, wall_params, mesh_params, max_attempts=None, ignore=(), mesher="v1"):
    """Walls once, then the surface variants in order until one passes the contract.

    Returns (mesh, report, model, attempts, chosen): the passing variant, or the attempt with
    the fewest problems when all fail (``chosen['index']`` points into ``attempts``)."""
    if mesher == "v2":
        return _build_v2(vol, wall_params, mesh_params, ignore)
    attempts: list[dict] = []
    best = None
    model = None
    max_attempts = max_attempts or len(SURFACE_VARIANTS)
    for k, variant in enumerate(SURFACE_VARIANTS[:max_attempts]):
        t0 = time.time()
        params = T.MeshParams(
            **{**mesh_params.as_dict(), **{a: b for a, b in variant.items() if a != "name"}}
        )
        rec = {
            "index": k,
            "variant": variant["name"],
            "params": {a: b for a, b in variant.items() if a != "name"},
        }
        try:
            mesh, rep, model, _surf = build_mesh(vol, wall_params, params, model=model)
        except Exception as exc:  # TetGen or surface failure of this variant
            rec.update(
                passed=False,
                error=f"{type(exc).__name__}: {exc}",
                seconds=round(time.time() - t0, 1),
            )
            attempts.append(rec)
            continue
        check = contract_candidate(mesh)
        rec["contract_ignored"] = [n for n in check["failed"] if n in ignore]
        check["failed"] = [n for n in check["failed"] if n not in ignore]
        tetgen_retries = sum("TetGen rejected" in w for w in rep["warnings"])
        rec.update(
            contract_counts=check["counts"],
            contract_failed=check["failed"],
            build_problems=rep["problems"],
            tetgen_retries=tetgen_retries,
            min_dihedral_deg=rep["quality"]["min_dihedral_deg"],
            passed=not check["failed"] and not rep["problems"],
            seconds=round(time.time() - t0, 1),
        )
        attempts.append(rec)
        score = len(check["failed"]) + len(rep["problems"])
        if best is None or score < best[0]:
            best = (score, mesh, rep, model, k)
        if rec["passed"]:
            break
    if best is None:
        return None, None, model, attempts, {"index": len(attempts) - 1, "variant": None}
    _score, mesh, rep, model, k = best
    return mesh, rep, model, attempts, {"index": k, "variant": attempts[k]["variant"]}


def resolve_case(case: str, root: Path | None, schema: str = L.DEFAULT_SCHEMA):
    """Input of a case: a directory of TotalSegmentator files, or one STACOM label file."""
    if L.SCHEMAS[schema].files:
        return L.totalseg_dir(case, root)
    return L.stacom_paths(case, root)["segmentation"]


def run(args) -> dict:
    t_all = time.time()
    out = Path(args.output)
    out.mkdir(parents=True, exist_ok=True)
    wall_params = W.WallParams(h_mm=args.h)
    for name in wall_params.as_dict():
        v = getattr(args, name, None)
        if v is not None:
            setattr(wall_params, name, v)
    mesh_params = T.MeshParams(
        edge_mm=args.edge_mm,
        surface_mm=args.surface_mm,
        surface_move_mm=args.surface_move_mm,
        cut_rim_fairing_mm=args.cut_rim_fairing_mm,
        cut_snap_mm=args.cut_snap_mm,
        cut_rim_rings=args.cut_rim_rings,
        cut_rim_polish_rings=args.cut_rim_polish_rings,
        cut_footprint_mm=args.cut_footprint_mm,
        clip_cut_planes=not args.no_cut_clip,
        clip_cut_arteries=args.clip_arteries,
    )
    report: dict = {
        "pipeline": PIPELINE_VERSION,
        "case": args.case,
        "schema": args.schema,
        "success": False,
        "parameters": {"walls": wall_params.as_dict(), "mesh": mesh_params.as_dict()},
        "coordinates": "RAS world of the source affine, metres (x right, y anterior, z superior)",
        "timing_s": {},
    }
    try:
        seg = Path(args.input) if args.input else resolve_case(args.case, args.root, args.schema)
        t = time.time()
        vol, info = L.load_segmentation(seg, args.schema)
        report["inputs"] = {"segmentation": str(seg), "files": info["files"]}
        report["input_header"] = info
        report["timing_s"]["read"] = round(time.time() - t, 2)
        schema = L.SCHEMAS[args.schema]
        lacking = [c.name for c in schema.missing if c in L.REQUIRED_CLASSES]
        if lacking:
            raise ValueError(f"schema {args.schema} lacks required classes {lacking}")
        t = time.time()
        rules = L.CoverageRules()
        cov = L.input_coverage(vol, rules, missing=schema.missing)
        cov["case"] = args.case
        cov["schema"] = args.schema
        cov["status"] = "rejected_coverage" if cov["rejected"] else "covered"
        with open(out / "coverage.json", "w") as fh:
            json.dump(_jsonable(cov), fh, indent=1)
        report["coverage"] = {
            "status": cov["status"],
            "limiting_structure": cov["limiting_structure"],
            "reasons": cov["reasons"],
            "file": str(out / "coverage.json"),
        }
        report["timing_s"]["coverage"] = round(time.time() - t, 2)
        if cov["rejected"] and not args.no_coverage_check:
            report["status"] = "rejected_coverage"
            names = ", ".join(
                r["structure"]
                + (
                    " (absent)"
                    if r["short_by_mm"] is None
                    else f" ({r['short_by_mm']:.1f} mm short)"
                )
                for r in cov["reasons"]
            )
            report["error"] = f"input coverage: {names}"
            raise _Rejected(report["error"])
        t = time.time()
        report["adaptations"] = dict(cov["adaptations"])
        if "laa_clip" in cov["adaptations"]:
            vol, report["adaptations"]["laa_clip"] = L.clip_appendage_tip(vol, rules.body_margin_mm)
        keep = None
        if args.aorta_extent == "scan":
            # the ascending aorta follows the scan: a planar cut perpendicular to the axis at the
            # longest length whose whole section (lumen disc plus wall) stays inside the border
            # margin, at most ``--aorta-max-length-mm``; the crop keeps the aorta up to there
            margin = wall_params.border_margin_mm + wall_params.vessel_wall + 1.0
            measure, _ = AO.analyse_label_aorta(
                vol.data == int(L.Canon.AORTA),
                vol.data == int(L.Canon.LV),
                vol.spacing,
                vol.origin,
                vol.shape,
                h=1.0,
                margin_mm=margin,
                profile_to_mm=float(args.aorta_max_length_mm),
            )
            ext = measure.get("extent", {})
            info = {"mode": "scan", "margin_mm": margin, "max_length_mm": args.aorta_max_length_mm}
            if "length_disk_to_margin_mm" in ext:
                # cut_aorta counts geodesic length from the root blood, ~2.5 mm more than the
                # centerline from the orifice plane (stub default 40 -> 36-38 mm)
                cut = min(float(args.aorta_max_length_mm), ext["length_disk_to_margin_mm"] + 2.5)
                wall_params.cut_aorta = max(cut, 20.0)
                # the SVC runs beside the ascending aorta: its planar cut must not end beside the
                # aortic wall (the thin slab between them then pinches: RA and aortic cavity
                # surfaces meet), so the SVC stub is kept at least as long as the aorta
                wall_params.cut_cava = max(wall_params.cut_cava, min(wall_params.cut_aorta, 50.0))
                keep = L.aorta_path_mask(vol, wall_params.cut_aorta + 15.0)
                info.update(
                    cut_aorta_mm=wall_params.cut_aorta,
                    centreline_length_mm=ext["length_total_mm"],
                    length_axis_to_margin_mm=ext["length_to_margin_mm"],
                    length_disk_to_margin_mm=ext["length_disk_to_margin_mm"],
                    kept_voxels=int(keep.sum()),
                )
                report["parameters"]["walls"] = wall_params.as_dict()
            else:
                info["fallback"] = "aorta not measurable (" + str(measure.get("error")) + "); stub"
            report["adaptations"]["aorta_extent"] = info
        vol = L.crop_to_heart(vol, keep=keep)
        vol = L.resample_isotropic(vol, args.h)
        vol, removed = L.clean_canonical(vol)
        report["timing_s"]["resample_clean"] = round(time.time() - t, 2)
        report["cleaning_removed_ml"] = removed
        report["canonical_volume_ml"] = {
            c.name: vol.class_volume_ml(c) for c in L.Canon if vol.class_volume_ml(c) > 0
        }
        report["working_grid"] = {
            "spacing_mm": args.h,
            "shape": list(vol.shape),
            "origin_ras_mm": vol.origin.tolist(),
        }
        mesh, rep, model, attempts, chosen = build_with_variants(
            vol,
            wall_params,
            mesh_params,
            max_attempts=1 if args.no_retry else args.max_attempts,
            mesher=args.mesher,
            ignore=(
                ("surfaces_vein_caps_right_present",)
                if {L.Canon.SVC, L.Canon.IVC} & set(schema.missing)
                else ()
            ),
        )
        report["attempts"] = attempts
        if mesh is None:
            raise RuntimeError("no surface variant could be meshed: " + attempts[-1]["error"])
        report["variant"] = chosen
        adaptations = report.get("adaptations", {})
        report.update({k: v for k, v in rep.items() if k != "timing_s"})
        report["adaptations"] = adaptations
        if "laa_clip" in adaptations:
            c_ = adaptations["laa_clip"]
            report["warnings"].append(
                f"left atrial appendage tip clipped on the {c_['margin_mm']:.0f} mm margin planes: "
                f"{c_['removed_ml']:.2f} ml of {c_['laa_ml']:.2f} ml removed "
                f"({100 * c_['removed_fraction']:.0f} %), closed as wall"
            )
        report["timing_s"].update(rep["timing_s"])
        np.savez_compressed(out / "mesh.npz", **mesh)
        report["outputs"] = {"mesh": str(out / "mesh.npz")}
        passed = bool(attempts[chosen["index"]]["passed"])
        report["success"] = passed
        report["status"] = "built" if passed else "built_contract_failed"
        if args.figures:
            from . import figures

            report["outputs"]["figures"] = figures.render(mesh, model, vol, out, args.case)
        report["open_items"] = [
            "Coronary arteries (label 9) are ignored.",
            "Valve leaflets are not modelled: orifices are open channels with cell-less "
            "closure disks.",
            "Wall thicknesses outside the LV are synthesised offsets (documented defaults), "
            "not measurements.",
        ]
    except _Rejected:
        report["status"] = "rejected_coverage"
    except Exception as exc:  # a failed case stays in the report
        report["status"] = "failed"
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["traceback"] = traceback.format_exc()
    report["timing_s"]["total"] = round(time.time() - t_all, 2)
    with open(out / "build.json", "w") as fh:
        json.dump(_jsonable(report), fh, indent=1)
    return report


def parse(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--case", default="1", help="case id (or label for --input)")
    ap.add_argument(
        "--input", help="segmentation file (directory for totalsegmentator) instead of --case"
    )
    ap.add_argument("--schema", default=L.DEFAULT_SCHEMA, choices=sorted(L.SCHEMAS))
    ap.add_argument(
        "--root",
        type=Path,
        help="TotalSegmentator case root (CT_MESH_TOTALSEG_ROOT) or STACOM root "
        "(CT_MESH_STACOM_ROOT)",
    )
    ap.add_argument("--output", required=True)
    ap.add_argument("--h", type=float, default=0.7, help="isotropic working grid (mm)")
    ap.add_argument("--edge-mm", type=float, default=3.0, help="interior element edge (mm)")
    ap.add_argument("--surface-mm", type=float, default=2.0, help="surface sampling (mm)")
    ap.add_argument("--no-retry", action="store_true", help="first surface variant only")
    ap.add_argument(
        "--mesher", choices=("v1", "v2"), default="v1", help="surface and tetrahedral mesher"
    )
    ap.add_argument(
        "--aorta-extent",
        choices=("stub", "scan"),
        default="stub",
        help="stub: aorta cut at --cut-aorta (default 40 mm); scan: as far as the scan allows",
    )
    ap.add_argument(
        "--aorta-max-length-mm",
        type=float,
        default=110.0,
        help="aorta length cap of --aorta-extent scan (mm)",
    )
    ap.add_argument("--clip-arteries", action="store_true", help="planar clip on arterial cuts too")
    ap.add_argument("--no-cut-clip", action="store_true", help="no planar clip of the cut planes")
    ap.add_argument(
        "--max-attempts", type=int, default=len(SURFACE_VARIANTS), help="surface variants to try"
    )
    ap.add_argument(
        "--cut-rim-fairing-mm",
        type=float,
        default=T.MeshParams().cut_rim_fairing_mm,
        help="in-plane fairing (largest move) of the vessel cut rims, 0 = off",
    )
    ap.add_argument(
        "--cut-snap-mm",
        type=float,
        default=T.MeshParams().cut_snap_mm,
        help="cut-face vertices within this of a cut plane are put exactly on it, 0 = off",
    )
    ap.add_argument(
        "--cut-footprint-mm",
        type=float,
        default=T.MeshParams().cut_footprint_mm,
        help="tissue beyond the plane of an arterial/caval stub is removed within the lumen "
        "radius plus this (the wall), 0 = off",
    )
    ap.add_argument(
        "--cut-rim-polish-rings",
        type=int,
        default=T.MeshParams().cut_rim_polish_rings,
        help="after the quality pass the lumen rim of each cut is moved into its plane, the "
        "cells around it (this many rings) following as far as quality allows, 0 = off",
    )
    ap.add_argument(
        "--cut-rim-rings",
        type=int,
        default=T.MeshParams().cut_rim_rings,
        help="lumen rim loops of the vessel cuts are projected onto their plane, the move decaying "
        "over this many vertex rings (needs --cut-snap-mm), 0 = off",
    )
    ap.add_argument(
        "--surface-move-mm",
        type=float,
        default=T.MeshParams().surface_move_mm,
        help="largest normal displacement of a surface node in the quality pass (mm)",
    )
    for name, default in W.WallParams().as_dict().items():
        if name not in ("h_mm", "closing_mm", "min_vein_radius"):
            ap.add_argument(
                "--" + name.replace("_", "-"),
                dest=name,
                type=float,
                default=None,
                help=f"mm (default {default})",
            )
    ap.add_argument("--figures", action="store_true", help="render review PNGs")
    ap.add_argument(
        "--no-coverage-check",
        action="store_true",
        help="mesh a case that fails the input coverage rules anyway (study use only)",
    )
    return ap.parse_args(argv)


def main(argv=None):
    args = parse(argv)
    rep = run(args)
    print(
        json.dumps(
            _jsonable(
                {
                    k: rep.get(k)
                    for k in ("case", "success", "problems", "error", "mesh", "timing_s")
                }
            ),
            indent=1,
        )
    )
    return 0 if rep["success"] else 1


if __name__ == "__main__":
    sys.exit(main())
