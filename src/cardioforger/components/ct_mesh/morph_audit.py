"""Patency and tissue audit of a morphed template against its target labels.

* ``openings``: every cut of the wall model (aorta, pulmonary artery and its second cut,
  each pulmonary vein, SVC, IVC, scan-margin cuts) and the appendage ostium: represented by a
  mesh cap/outlet or not, and the blood volume and mouth area covered by mesh wall (with the wall
  label that covers it) in a tube behind the cut;
* ``patency``: tubes along the outflow tracts (LV outflow tract 15 mm below the aortic disk, root
  and ascending aorta; the same for the pulmonary trunk), across the mitral and tricuspid
  orifices, behind every cut and along the appendage neck. Per station the fraction of target blood
  voxels that the mesh leaves open (a lumen cross-section ratio, never above 1), minimum and
  position;
* ``tissue_in_blood``: see ``morph_eval.tissue_in_blood`` (cells deeper than 1 and 2 mm in a pool);
* ``lv_wall``: mesh label 31 volume against the labeled LV myocardium, the fraction of the
  labeled myocardium covered by label-31 cells and the fraction of the mesh wall inside it.

``checks`` states the limits (``LIMITS``); they are proposals from the distribution of the
validation cases, not contract thresholds.
"""

from __future__ import annotations

import json

import numpy as np
import scipy.ndimage as ndi
from scipy.spatial import cKDTree

from . import labels as L
from . import walls as W
from .morph_target import Target

STATION_MM = 3.0

# proposed limits (see the report): a station ratio below PATENCY_MIN is a narrowing
LIMITS = {
    "patency_min_ratio": 0.8,
    "outflow_patency_min_ratio": 0.8,
    "represented_vessel_min_ratio": 0.5,  # calibre mismatch below 0.8 is reported, below 0.5 fails
    "laa_neck_min_ratio": 0.5,
    "laa_covered_fraction_max": 0.3,
    "tissue_in_blood_lv_la_ao_ml_depth2": 0.5,
    "tissue_in_blood_any_ml_depth2": 1.5,
    "unrepresented_blocked_ml": 2.0,
    "lv_wall_volume_ratio": (0.9, 1.1),
    "lv_myo_coverage_min": 0.9,
    "self_intersecting_pairs_max": 0,
    "ventricular_folded_pairs_max": 0,  # the conduction setup walks along these surfaces
    "atrial_folded_pairs_max": 2,
    # per chamber surface distance (mm): forward = template wall to the target boundary, reverse =
    # target boundary to the template wall; p95 and maximum
    "surface_p95_mm": {
        "LV": (2.5, 2.5),
        "RV": (2.5, 2.5),
        "LA": (6.0, 4.0),
        "RA": (6.0, 4.0),
        "AO": (3.0, 3.0),
        "PA": (3.0, 3.0),
        "EPI": (2.5, 2.5),
    },
    "surface_max_mm": {
        "LV": (10.0, 8.0),
        "RV": (10.0, 8.0),
        "LA": (18.0, 12.0),
        "RA": (18.0, 12.0),
        "AO": (10.0, 8.0),
        "PA": (10.0, 8.0),
        "EPI": (10.0, 20.0),
    },
}


class TetIndex:
    """Containing-tetrahedron lookup: nearest centroids, then a barycentric test."""

    def __init__(self, nodes_mm, cells, labels):
        x = np.asarray(nodes_mm, float)
        c = np.asarray(cells)
        self.v0 = x[c[:, 0]]
        edges = np.stack([x[c[:, 1]] - self.v0, x[c[:, 2]] - self.v0, x[c[:, 3]] - self.v0], axis=2)
        det = np.linalg.det(edges)
        ok = np.abs(det) > 1e-14
        self.inv = np.zeros_like(edges)
        self.inv[ok] = np.linalg.inv(edges[ok])
        self.labels = np.asarray(labels)
        self.tree = cKDTree(x[c].mean(1))
        self.k = 12

    def label_at(self, pts, chunk=150_000):
        """Label of the tetrahedron containing each point (0 where none)."""
        pts = np.asarray(pts, float)
        out = np.zeros(len(pts), np.int64)
        for a in range(0, len(pts), chunk):
            p = pts[a : a + chunk]
            _d, nn = self.tree.query(p, self.k)
            res = np.zeros(len(p), np.int64)
            for j in range(self.k):
                cand = nn[:, j]
                b = np.einsum("nij,nj->ni", self.inv[cand], p - self.v0[cand])
                inside = (b >= -1e-9).all(1) & (b.sum(1) <= 1 + 1e-9) & (res == 0)
                res[inside] = self.labels[cand[inside]]
            out[a : a + chunk] = res
        return out


def _grid_points(tgt: Target, lo_mm, hi_mm):
    """Voxel indices and mesh-frame mm positions inside an axis-aligned box (mesh frame, mm)."""
    corners = np.array(
        [
            [x, y, z]
            for x in (lo_mm[0], hi_mm[0])
            for y in (lo_mm[1], hi_mm[1])
            for z in (lo_mm[2], hi_mm[2])
        ]
    )
    v = tgt.mesh_to_voxel(corners * 1e-3)
    lo = np.maximum(np.floor(v.min(0)).astype(int), 0)
    hi = np.minimum(np.ceil(v.max(0)).astype(int) + 1, np.array(tgt.blood.shape))
    ii = np.stack(
        np.meshgrid(*[np.arange(a, b) for a, b in zip(lo, hi, strict=True)], indexing="ij"), -1
    ).reshape(-1, 3)
    return ii, tgt.voxel_to_mesh(ii) * 1e3


def _tube(tgt, pool_mask, tet: TetIndex, centre, axis, s0, s1, radius, name, station=STATION_MM):
    """Stations of a tube along ``axis`` from ``s0`` to ``s1`` mm (signed from ``centre``)."""
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    far = max(abs(s0), abs(s1)) + radius + 2 * tgt.h
    ii, pm = _grid_points(tgt, centre - far, centre + far)
    sel = pool_mask[tuple(ii.T)]
    ii, pm = ii[sel], pm[sel]
    rel = pm - centre
    s = rel @ axis
    lat = np.linalg.norm(rel - s[:, None] * axis, axis=1)
    keep = (lat <= radius) & (s >= s0 - station / 2) & (s <= s1 + station / 2)
    pm, s = pm[keep], s[keep]
    lab = tet.label_at(pm)
    stations = []
    for sc in np.arange(s0, s1 + 1e-9, station):
        m = np.abs(s - sc) <= station / 2
        n = int(m.sum())
        if n < 20:
            continue
        cov = int((lab[m] > 0).sum())
        stations.append(
            {"s_mm": float(sc), "target_voxels": n, "covered_voxels": cov, "ratio": 1.0 - cov / n}
        )
    covered = lab > 0
    labs = {int(k): int((lab == k).sum()) for k in np.unique(lab[covered])}
    rec = {
        "name": name,
        "radius_mm": float(radius),
        "stations": stations,
        "min_ratio": min((x["ratio"] for x in stations), default=None),
        "min_at_mm": (min(stations, key=lambda x: x["ratio"])["s_mm"] if stations else None),
        "covered_ml": float(covered.sum() * tgt.h**3 * 1e-3),
        "tube_blood_ml": float(len(pm) * tgt.h**3 * 1e-3),
        "covering_labels": labs,
    }
    return rec


def _inward(tgt, pool_mask, centre, normal, radius):
    """Sign of ``normal`` so that it points to the side of the cut that holds blood."""
    ii, pm = _grid_points(tgt, centre - 12, centre + 12)
    sel = pool_mask[tuple(ii.T)]
    rel = pm[sel] - centre
    s = rel @ normal
    lat = np.linalg.norm(rel - s[:, None] * normal, axis=1)
    near = lat <= max(radius, 4.0)
    return 1.0 if ((s > 0) & near).sum() >= ((s < 0) & near).sum() else -1.0


def orifice_frame(tgt, key, downstream):
    """Valve center in LPS mm, downstream axis and patency test radius."""
    o = tgt.orifice(key)
    if o is None:
        return None
    c = o["centre_m"] * 1e3
    n = np.asarray(o["normal"], float)
    r_eq = float(np.sqrt(o["area_mm2"] / np.pi))
    sign = _inward(tgt, downstream, c, n, max(r_eq, 5.0))
    return c, sign * n, max(0.7 * r_eq, 5.0)


def root_tube(tgt, mask, tet, frame, label):
    c, axis, rad = frame
    return _tube(tgt, mask, tet, c, axis, 0.0, 30.0, rad, f"{label}_root") | {"kind": "outflow"}


def _pool_masks(tgt: Target) -> dict:
    return {n: tgt.mask(n) for n in ("LV", "RV", "LA", "RA", "AO", "PA")}


def tissue_depths(nodes_mm, cells, labels, tgt: Target) -> dict:
    """Worst intrusion depth (mm) of wall cells into any pool, per wall label and per pool."""
    from .morph_eval import STRUCT

    x = np.asarray(nodes_mm, float)
    cen = x[cells].mean(1)
    vox = tgt.mesh_to_voxel(cen * 1e-3)
    depth = np.full(len(cells), -np.inf)
    pool = np.full(len(cells), "", dtype=object)
    for nme in STRUCT:
        sd = ndi.map_coordinates(tgt.sdf(nme), vox.T, order=1, mode="nearest")
        better = -sd > depth
        depth[better], pool[better] = -sd[better], nme
    out = {"by_label_max_mm": {}, "by_pool_max_mm": {}}
    for lb in np.unique(labels):
        out["by_label_max_mm"][int(lb)] = float(max(depth[labels == lb].max(), 0.0))
    for pn in STRUCT:
        m = pool == pn
        out["by_pool_max_mm"][pn] = float(max(depth[m].max(), 0.0)) if m.any() else 0.0
    return out


def openings_and_patency(tpl, nodes_mm, tgt: Target, cells, labels, topology: dict) -> dict:
    from .morph_topology import target_cuts

    tet = TetIndex(nodes_mm, cells, labels)
    pools = _pool_masks(tgt)
    pool_for = {
        "aorta": ("AO", "LV"),
        "pulmonary_artery": ("PA", "RV"),
        "pulmonary_vein": ("LA",),
        "superior_vena_cava": ("RA",),
        "inferior_vena_cava": ("RA",),
    }
    matched = {
        int(m["cut_index"]) for m in topology.get("matches", {}).values() if "cut_index" in m
    }
    meta_cuts = tgt.meta["cuts"]
    openings, patency = [], []
    for cut in target_cuts(tgt):
        meta = meta_cuts[cut["index"]]
        r = float(meta.get("equivalent_radius_mm", meta.get("lumen_radius_mm", cut["radius_mm"])))
        names = pool_for.get(cut["name"], (cut["pool"],) if cut["pool"] in pools else ("LA",))
        mask = np.zeros_like(pools["LV"])
        for n in names:
            mask |= pools[n]
        n_in = _inward(tgt, mask, cut["centre_mm"], cut["normal"], r)
        axis = n_in * np.asarray(cut["normal"], float)
        tube = _tube(
            tgt,
            mask,
            tet,
            cut["centre_mm"],
            axis,
            0.0,
            15.0,
            0.8 * r,
            f"cut{cut['index']}_{cut['name']}",
        )
        # the axis points into the vessel from the cut: s runs from the cut towards the chamber
        rep = cut["index"] in matched
        rec = {
            "index": cut["index"],
            "name": cut["name"],
            "pool": cut["pool"],
            "radius_mm": r,
            "mouth_area_mm2": float(np.pi * r * r),
            "represented": bool(rep),
            "scan_margin": cut["name"].startswith("border"),
            "covered_ml": tube["covered_ml"],
            "tube_blood_ml": tube["tube_blood_ml"],
            "covering_labels_voxels": tube["covering_labels"],
            "min_ratio": tube["min_ratio"],
        }
        openings.append(rec)
        tube["kind"] = "cut"
        patency.append(tube)
    # the appendage ostium
    canon = tgt.canon
    laa = canon == int(L.Canon.LAA)
    if laa.sum() * tgt.h**3 * 1e-3 > 1.0:
        la = canon == int(L.Canon.LA)
        iface = laa & ndi.binary_dilation(la, structure=ndi.generate_binary_structure(3, 1))
        if iface.any():
            ii = np.argwhere(iface)
            centre = tgt.voxel_to_mesh(ii.mean(0)) * 1e3
            lc = tgt.voxel_to_mesh(np.argwhere(laa).mean(0)) * 1e3
            axis = lc - centre
            axis /= np.linalg.norm(axis)
            area = len(ii) * tgt.h**2
            r = float(np.sqrt(area / np.pi))
            mask = laa | la
            tube = _tube(tgt, mask, tet, centre, axis, -6.0, 15.0, 0.6 * r, "LAA_neck")
            # the appendage as a whole: how much of its labeled blood is covered by mesh wall
            idx = np.argwhere(laa)
            lab = tet.label_at(tgt.voxel_to_mesh(idx) * 1e3)
            tube["kind"] = "laa"
            patency.append(tube)
            openings.append(
                {
                    "index": -1,
                    "name": "left_atrial_appendage",
                    "pool": "LA",
                    "radius_mm": r,
                    "mouth_area_mm2": float(area),
                    "represented": bool(
                        (topology.get("target_laa_ml") or 0.0) >= 1.0
                        and "LAA" not in topology.get("unmatched_template_stubs", [])
                    ),
                    "scan_margin": False,
                    "covered_ml": float((lab > 0).sum() * tgt.h**3 * 1e-3),
                    "tube_blood_ml": float(len(idx) * tgt.h**3 * 1e-3),
                    "covering_labels_voxels": {
                        int(k): int((lab == k).sum()) for k in np.unique(lab[lab > 0])
                    },
                    "min_ratio": tube["min_ratio"],
                    "laa_blood_covered_fraction": float((lab > 0).mean()),
                }
            )

    # outflow tracts and the atrioventricular orifices
    def orifice_tubes(key, pool_a, pool_b, label):
        frame = orifice_frame(tgt, key, pools[pool_b])
        if frame is None:
            return
        c, axis, rad = frame
        mask = pools[pool_a] | pools[pool_b]
        if key in ("aortic", "pulmonary"):
            patency.append(
                _tube(
                    tgt,
                    mask,
                    tet,
                    c,
                    axis,
                    -15.0,
                    0.0,
                    rad,
                    f"{label}_LV_outflow" if key == "aortic" else f"{label}_RV_outflow",
                )
                | {"kind": "outflow"}
            )
            patency.append(root_tube(tgt, mask, tet, frame, label))
        else:
            patency.append(
                _tube(tgt, mask, tet, c, axis, -12.0, 12.0, rad, f"{label}_orifice")
                | {"kind": "valve"}
            )

    orifice_tubes("aortic", "LV", "AO", "aortic")
    orifice_tubes("pulmonary", "RV", "PA", "pulmonary")
    orifice_tubes("mitral", "LA", "LV", "mitral")
    orifice_tubes("tricuspid", "RA", "RV", "tricuspid")
    return {"openings": openings, "patency": patency}


def lv_wall(nodes_mm, cells, labels, tgt: Target, n_samples=200_000, seed=0) -> dict:
    x = np.asarray(nodes_mm, float)
    q = x[cells]
    vol = (
        np.einsum("ij,ij->i", np.cross(q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]), q[:, 3] - q[:, 0])
        / 6.0
    )
    labels = np.asarray(labels)
    myo = tgt.canon == int(L.Canon.LV_MYO)
    v31 = float(vol[labels == 31].sum() * 1e-3)
    v_lab = float(myo.sum() * tgt.h**3 * 1e-3)
    tet = TetIndex(x, cells, labels)
    idx = np.argwhere(myo)
    covered = tet.label_at(tgt.voxel_to_mesh(idx) * 1e3) == 31
    # precision: random points of label-31 cells (volume weighted) against the labeled myocardium
    rng = np.random.default_rng(seed)
    c31 = np.flatnonzero(labels == 31)
    pick = rng.choice(c31, n_samples, p=vol[c31] / vol[c31].sum())
    w = rng.dirichlet(np.ones(4), n_samples)
    pts = np.einsum("nk,nkj->nj", w, q[pick])
    vox = np.rint(tgt.mesh_to_voxel(pts * 1e-3)).astype(int)
    shape = np.array(tgt.canon.shape)
    inb = ((vox >= 0) & (vox < shape)).all(1)
    cl = np.clip(vox, 0, shape - 1)
    in_myo = myo[tuple(cl.T)] & inb
    in_lv = (tgt.blood[tuple(cl.T)] == W.CH_LV) & inb
    in_rv = (tgt.blood[tuple(cl.T)] == W.CH_RV) & inb
    return {
        "mesh_label31_ml": v31,
        "labelled_lv_myo_ml": v_lab,
        "volume_ratio": v31 / v_lab,
        "myo_coverage": float(covered.mean()),
        "uncovered_myo_ml": float((~covered).sum() * tgt.h**3 * 1e-3),
        "mesh_wall_in_myo_fraction": float(in_myo.mean()),
        "mesh_wall_in_lv_blood_fraction": float(in_lv.mean()),
        "mesh_wall_in_rv_blood_fraction": float(in_rv.mean()),
    }


_BOX_BLOCK = 2_000
_EDGES = np.array([[0, 1], [0, 2], [0, 3], [1, 2], [1, 3], [2, 3]])
_FACES = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])


def _face_axes(p):
    v = p[:, _FACES]
    return np.cross(v[:, :, 1] - v[:, :, 0], v[:, :, 2] - v[:, :, 0])


def _unit_axes(axes):
    norm = np.linalg.norm(axes, axis=2, keepdims=True)
    return axes / np.maximum(norm, 1e-30), norm[..., 0] < 1e-12


def _bounds(unit, p):
    projection = np.einsum("nkj,nvj->vnk", unit, p, order="C")
    return projection.min(0), projection.max(0)


def _axis_overlap(axes, pa, pb):
    """Overlap length of the projections of ``pa`` and ``pb`` on each axis (n, k, 3) -> (n, k) and
    the mask of axes of zero length (a parallel edge pair gives no axis)."""
    unit, degenerate = _unit_axes(axes)
    lo_a, hi_a = _bounds(unit, pa)
    lo_b, hi_b = _bounds(unit, pb)
    return np.minimum(hi_a, hi_b) - np.maximum(lo_a, lo_b), degenerate, unit


def _edge_overlap(pa, pb):
    ea = pa[:, _EDGES[:, 1]] - pa[:, _EDGES[:, 0]]
    eb = pb[:, _EDGES[:, 1]] - pb[:, _EDGES[:, 0]]
    cross = np.cross(ea[:, :, None, :], eb[:, None, :, :]).reshape(len(pa), 36, 3)
    return _axis_overlap(cross, pa, pb)


def _tet_overlap(pa, pb, eps, penetration=False):
    """Separating-axis test for pairs of tetrahedra ``pa``, ``pb`` (n, 4, 3): True where the
    interiors overlap by more than ``eps`` along every candidate axis (4+4 face normals and the 36
    edge-edge cross products). Pairs that touch (a shared vertex, edge or face) overlap by rounding
    only and do not count. The face normals alone separate most pairs, so the 36 edge axes are
    evaluated for the rest only. With ``penetration`` all axes are kept and the smallest overlap
    length (depth) and its axis are returned too, oriented from ``pa`` towards ``pb`` (the
    direction that separates them)."""
    face_axes = np.concatenate([_face_axes(pa), _face_axes(pb)], axis=1)
    gap, degenerate, unit = _axis_overlap(face_axes, pa, pb)
    if not penetration:
        hit = ((gap > eps) | degenerate).all(1)
        keep = np.flatnonzero(hit)
        if len(keep):
            gap2, degenerate2, _ = _edge_overlap(pa[keep], pb[keep])
            hit[keep] = ((gap2 > eps) | degenerate2).all(1)
        return hit
    gap2, degenerate2, unit2 = _edge_overlap(pa, pb)
    gap = np.concatenate([gap, gap2], axis=1)
    degenerate = np.concatenate([degenerate, degenerate2], axis=1)
    unit = np.concatenate([unit, unit2], axis=1)
    hit = ((gap > eps) | degenerate).all(1)
    g = np.where(degenerate, np.inf, gap)
    k = g.argmin(1)
    rows = np.arange(len(pa))
    axis = unit[rows, k]
    sign = np.sign(((pb.mean(1) - pa.mean(1)) * axis).sum(1))
    sign[sign == 0] = 1.0
    return hit, g[rows, k], axis * sign[:, None]


def overlap_pairs(nodes_mm, cells, eps_mm=1e-3, chunk=8_000):
    """(pairs, n_cells, n_candidates) of tetrahedra whose interiors overlap by more than ``eps_mm``
    (every cell has a positive volume, so this is invisible to the usual checks). Every pair of
    cells is a candidate, also pairs that share a vertex, an edge or a face (an edge fan that wraps
    past a full turn, or a cell folded onto its neighbor, overlaps a cell it shares nodes with)
    and cells inside the mesh. Candidates are the pairs of bounding boxes that overlap, then the
    exact separating-axis test."""
    x = np.asarray(nodes_mm, float)
    c = np.asarray(cells)
    pairs, n_cand = _scan_overlaps(x[c], eps_mm, chunk)
    return pairs, len(c), n_cand


def _scan_overlaps(p, eps_mm=1e-3, chunk=8_000, *, changed=None, retained=None):
    """Stream the bounding-box candidates through the separating-axis test.

    A box queries its own size bin and all smaller bins. When updating only
    changed cells, each changed box queries *all* bins. For a pair with two
    queries keep only the lower index as owner. Blocks share read-only trees.
    """
    from concurrent.futures import ThreadPoolExecutor
    from multiprocessing import parent_process
    from threading import current_thread, main_thread

    low, high = p.min(1), p.max(1)
    centre, half = 0.5 * (low + high), 0.5 * (high - low)
    width = half.max(1)
    grade = np.floor(np.log(np.maximum(width, 1e-12) / max(width.min(), 1e-12)) / np.log(1.5))
    bins = []
    for g in np.unique(grade):
        ids = np.flatnonzero(grade == g)
        bins.append((ids, cKDTree(centre[ids]), float(width[ids].max())))

    # Gather one coordinate at a time instead of building (pair, 3) arrays.
    coordinates, radii = centre.T.copy(), half.T.copy()

    # Each cell's four normals and its own projection bounds are independent
    # of the opposing cell. Only project the other four corners for each pair.
    unit, degenerate = _unit_axes(_face_axes(p))
    lower, upper = _bounds(unit, p)

    def faces(i, j):
        lo, hi = _bounds(unit[i], p[j])
        gap = np.minimum(upper[i], hi) - np.maximum(lower[i], lo)
        return (degenerate[i] | (gap > eps_mm)).all(1)

    def scan(job):
        k, part = job
        tree = cKDTree(centre[part])
        reach = bins[k][2]
        count = 0
        hits = []
        for m, (ids, other, radius) in enumerate(bins if changed is not None else bins[: k + 1]):
            found = tree.sparse_distance_matrix(
                other, reach + radius, p=np.inf, output_type="ndarray"
            )
            i, j = part[found["i"]], ids[found["j"]]
            if changed is not None or m == k:
                keep = j > i if changed is None else ~changed[j] | (j > i)
                i, j = i[keep], j[keep]
            keep = np.ones(len(i), bool)
            for c, h in zip(coordinates, radii, strict=True):
                keep &= np.abs(c[i] - c[j]) < h[i] + h[j] - eps_mm
            i, j = i[keep], j[keep]
            count += len(i)
            for a in range(0, len(i), chunk):
                left, right = i[a : a + chunk], j[a : a + chunk]
                keep = faces(left, right)
                left, right = left[keep], right[keep]
                keep = faces(right, left)
                left, right = left[keep], right[keep]
                if len(left):
                    gap, skip, _ = _edge_overlap(p[left], p[right])
                    hit = ((gap > eps_mm) | skip).all(1)
                    if hit.any():
                        hits.append(np.stack([left[hit], right[hit]], 1))
        return count, hits

    jobs = []
    # Adjacent leaves share much of their search region.
    for k, (ids, tree, _) in enumerate(bins):
        ordered = ids[tree.indices]
        if changed is not None:
            ordered = ordered[changed[ordered]]
        jobs.extend((k, ordered[a : a + _BOX_BLOCK]) for a in range(0, len(ordered), _BOX_BLOCK))

    workers = 1
    if len(jobs) > 1 and parent_process() is None and current_thread() is main_thread():
        from cardioforger.anatomy.fixed_sac import allowed_cores

        workers = min(4, allowed_cores(), len(jobs))
    if workers > 1:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(scan, jobs))
    else:
        results = list(map(scan, jobs))
    hits = [] if retained is None else [retained]
    for _, rows in results:
        hits.extend(rows)
    pairs = (
        np.unique(np.sort(np.concatenate(hits), axis=1), axis=0)
        if hits
        else np.zeros((0, 2), np.int64)
    )
    return pairs, sum(count for count, _ in results)


class OverlapTracker:
    """Exact pair sets for successive positions of one fixed-connectivity mesh.

    A pair of unchanged cells keeps its previous verdict. Either sign of a change
    (new or resolved overlap) is possible for every other pair. Rebuild the spatial
    index at the new positions, including cells outside the moved region.
    """

    def __init__(self, cells):
        self.cells = np.array(cells, np.int64)
        self._nodes = None
        self._pairs = None

    def pairs(self, nodes_mm):
        nodes = np.array(nodes_mm, float)
        if self._nodes is None:
            pairs, _, _ = overlap_pairs(nodes, self.cells)
        else:
            moved = np.any(nodes != self._nodes, axis=1)
            changed = moved[self.cells].any(axis=1)
            if not changed.any():
                return self._pairs
            retained = self._pairs[~changed[self._pairs].any(axis=1)]
            pairs, _ = _scan_overlaps(nodes[self.cells], changed=changed, retained=retained)
        pairs.flags.writeable = False
        self._nodes = nodes
        self._pairs = pairs
        return pairs


def self_intersections(nodes_mm, cells, eps_mm=1e-3, chunk=8_000) -> dict:
    """Count and location of overlapping tetrahedra (see ``overlap_pairs``)."""
    x = np.asarray(nodes_mm, float)
    c = np.asarray(cells)
    pairs, n_tested, n_cand = overlap_pairs(x, c, eps_mm, chunk)
    cells_in = np.unique(pairs.ravel())
    cen_all = x[c].mean(1)
    out = {
        "pairs": len(pairs),
        "cells": len(cells_in),
        "cells_tested": n_tested,
        "candidates": n_cand,
    }
    if len(cells_in):
        out["bbox_mm"] = [
            cen_all[cells_in].min(0).round(1).tolist(),
            cen_all[cells_in].max(0).round(1).tolist(),
        ]
        out["first_pairs"] = pairs[:10].tolist()
        out["cell_indices"] = cells_in[:300].tolist()
    return out


def fold_report(nodes_mm, tris, ids, closure) -> dict:
    """Folded adjacent triangle pairs (normal cosine < 0) per surface id (template-cleanup
    definition); the cavity surfaces are 130-133."""
    from . import morph_clean as MC

    x = np.asarray(nodes_mm, float)
    out = {"by_surface": {}}
    vent = atr = 0
    for sid in MC.FOLD_SURFACES:
        pairs = MC.surface_pairs(tris, ids, closure, sids=(sid,))
        cos = MC.fold_cosines(x, tris, pairs)
        n = int((cos < 0.0).sum())
        out["by_surface"][int(sid)] = {
            "pairs": len(pairs),
            "folded": n,
            "min_cosine": float(cos.min()) if len(cos) else None,
        }
        if sid in (130, 131):
            vent += n
        elif sid in (132, 133):
            atr += n
    out["ventricular_folded_pairs"] = vent
    out["atrial_folded_pairs"] = atr
    out["cavity_folded_pairs"] = vent + atr
    return out


def surface_checks(distances_mm: dict | None) -> dict:
    """Per-chamber surface distance acceptance (the ``distances_mm`` record of ``morph.json``)."""
    out = {}
    for ch, (f95, r95) in LIMITS["surface_p95_mm"].items():
        fmax, rmax = LIMITS["surface_max_mm"][ch]
        d = (distances_mm or {}).get(ch)
        if not d or d.get("template_to_target", {}).get("p95") is None:
            out[f"surface_{ch}"] = {
                "value": None,
                "limit": f"fwd/rev p95 <= {f95}/{r95}, max <= {fmax}/{rmax}",
                "status": "unknown",
            }
            continue
        v = {
            "fwd_p95": d["template_to_target"]["p95"],
            "fwd_max": d["template_to_target"]["max"],
            "rev_p95": d["target_to_template"]["p95"],
            "rev_max": d["target_to_template"]["max"],
        }
        ok = (
            v["fwd_p95"] <= f95
            and v["rev_p95"] <= r95
            and v["fwd_max"] <= fmax
            and v["rev_max"] <= rmax
        )
        out[f"surface_{ch}"] = {
            "value": v,
            "limit": f"fwd/rev p95 <= {f95}/{r95}, max <= {fmax}/{rmax}",
            "status": "pass" if ok else "fail",
        }
    return out


def checks(rec: dict) -> dict:
    """Pass/fail by the proposed limits; a measurement that is missing is ``unknown``."""
    out = {}

    def put(name, value, ok_fn, limit):
        out[name] = {
            "value": value,
            "limit": limit,
            "status": "unknown" if value is None else ("pass" if ok_fn(value) else "fail"),
        }

    out_flow = [
        p["min_ratio"]
        for p in rec["patency"]
        if p["kind"] == "outflow" and p["min_ratio"] is not None
    ]
    put(
        "outflow_patency",
        min(out_flow) if out_flow else None,
        lambda v: v >= LIMITS["outflow_patency_min_ratio"],
        f">= {LIMITS['outflow_patency_min_ratio']}",
    )
    valve = [
        p["min_ratio"]
        for p in rec["patency"]
        if p["kind"] == "valve" and p["min_ratio"] is not None
    ]
    put(
        "av_orifice_patency",
        min(valve) if valve else None,
        lambda v: v >= LIMITS["patency_min_ratio"],
        f">= {LIMITS['patency_min_ratio']}",
    )
    repr_cuts = [
        o["min_ratio"]
        for o in rec["openings"]
        if o["represented"] and not o["scan_margin"] and o["min_ratio"] is not None
    ]
    put(
        "represented_vessel_patency",
        min(repr_cuts) if repr_cuts else None,
        lambda v: v >= LIMITS["represented_vessel_min_ratio"],
        f">= {LIMITS['represented_vessel_min_ratio']}",
    )
    out["represented_vessels_below_0p8"] = {
        "value": int(sum(r < 0.8 for r in repr_cuts)),
        "limit": "reported",
        "status": "info",
    }
    laa = [o for o in rec["openings"] if o["name"] == "left_atrial_appendage"]
    neck = [
        p["min_ratio"]
        for p in rec["patency"]
        if p["name"] == "LAA_neck" and p["min_ratio"] is not None
    ]
    put(
        "laa_neck_patency",
        min(neck) if neck else None,
        lambda v: v >= LIMITS["laa_neck_min_ratio"],
        f">= {LIMITS['laa_neck_min_ratio']}",
    )
    put(
        "laa_blood_covered_fraction",
        laa[0]["laa_blood_covered_fraction"] if laa else None,
        lambda v: v <= LIMITS["laa_covered_fraction_max"],
        f"<= {LIMITS['laa_covered_fraction_max']}",
    )
    unrep = [o for o in rec["openings"] if not o["represented"] and not o["scan_margin"]]
    put(
        "unrepresented_openings_blocked_ml",
        float(sum(o["covered_ml"] for o in unrep)),
        lambda v: v <= LIMITS["unrepresented_blocked_ml"],
        f"<= {LIMITS['unrepresented_blocked_ml']} ml",
    )
    out["unrepresented_openings"] = {"value": len(unrep), "limit": "reported", "status": "info"}
    tb = rec["tissue_in_blood"]["depth_2mm"]
    put(
        "tissue_in_lv_la_ao_blood_ml",
        tb["labels_31_35_37_in_LV_LA_AO"]["volume_ml"],
        lambda v: v <= LIMITS["tissue_in_blood_lv_la_ao_ml_depth2"],
        f"<= {LIMITS['tissue_in_blood_lv_la_ao_ml_depth2']} ml at 2 mm depth",
    )
    put(
        "tissue_in_any_blood_ml",
        tb["volume_ml"],
        lambda v: v <= LIMITS["tissue_in_blood_any_ml_depth2"],
        f"<= {LIMITS['tissue_in_blood_any_ml_depth2']} ml at 2 mm depth",
    )
    si = rec.get("self_intersections")
    put(
        "self_intersections",
        si["pairs"] if si else None,
        lambda v: v <= LIMITS["self_intersecting_pairs_max"],
        f"<= {LIMITS['self_intersecting_pairs_max']} pairs",
    )
    fo = rec.get("folds")
    put(
        "ventricular_folded_pairs",
        fo["ventricular_folded_pairs"] if fo else None,
        lambda v: v <= LIMITS["ventricular_folded_pairs_max"],
        f"<= {LIMITS['ventricular_folded_pairs_max']}",
    )
    put(
        "atrial_folded_pairs",
        fo["atrial_folded_pairs"] if fo else None,
        lambda v: v <= LIMITS["atrial_folded_pairs_max"],
        f"<= {LIMITS['atrial_folded_pairs_max']}",
    )
    w = rec["lv_wall"]
    lo, hi = LIMITS["lv_wall_volume_ratio"]
    put("lv_wall_volume_ratio", w["volume_ratio"], lambda v: lo <= v <= hi, f"{lo}..{hi}")
    put(
        "lv_myo_coverage",
        w["myo_coverage"],
        lambda v: v >= LIMITS["lv_myo_coverage_min"],
        f">= {LIMITS['lv_myo_coverage_min']}",
    )
    return out


def audit(
    tpl, nodes_mm, cells, labels, tgt: Target, topology: dict, distances_mm: dict | None = None
) -> dict:
    from .morph_eval import tissue_in_blood

    rec = openings_and_patency(tpl, nodes_mm, tgt, cells, labels, topology)
    rec["tissue_in_blood"] = tissue_in_blood(nodes_mm, cells, labels, tgt)
    rec["tissue_depths"] = tissue_depths(nodes_mm, cells, labels, tgt)
    rec["lv_wall"] = lv_wall(nodes_mm, cells, labels, tgt)
    rec["self_intersections"] = self_intersections(nodes_mm, cells)
    rec["folds"] = fold_report(nodes_mm, tpl.tris, tpl.ids, tpl.closure)
    rec["limits"] = json.loads(json.dumps(LIMITS))
    rec["checks"] = checks(rec)
    rec["checks"].update(surface_checks(distances_mm))
    return rec
