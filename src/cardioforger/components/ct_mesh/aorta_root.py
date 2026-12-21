"""Aortic root of a mesh: annulus, ring, wall attachments, neighbors, sinus lobes (experimental).

``root_record(mesh)`` measures a mesh dict (``mesh.npz`` arrays, nodes in metres) around its
aortic orifice disk (surface 173): the annulus plane and size, the fibrous ring (label 35), where
the arterial wall (label 40, aortic part) starts and what it touches, the tissue that fills the
space between the root and the neighboring cavities, the distance to those cavities, the
three-lobed shape of the sinus sections and the position of the LV myocardium relative to the
annulus plane. Lengths in mm; ``z`` is the coordinate along the root axis from the annulus plane.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from . import aorta as A

FACES = ([1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1])
CAVITIES = {"RV": 130, "LV": 131, "RA": 132, "LA": 133, "PA": 178}


def _tet_volumes(nodes, cells):
    p = nodes[cells]
    return (
        np.abs(
            np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        )
        / 6.0
    )


def surface_points(nodes, tri, ids, surface, per_edge=True):
    t = tri[ids == surface]
    if len(t) == 0:
        return np.zeros((0, 3))
    a, b, c = nodes[t[:, 0]], nodes[t[:, 1]], nodes[t[:, 2]]
    pts = [a, b, c, (a + b + c) / 3]
    if per_edge:
        pts += [(a + b) / 2, (b + c) / 2, (a + c) / 2]
    return np.vstack(pts)


def root_frame(mesh: dict) -> dict:
    """Annulus (disk 173) center, normal (into the aorta), size and planarity."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    d = tri[ids == 173]
    n_d = np.unique(d)
    c = nodes[n_d].mean(0)
    w, vec = np.linalg.eigh(np.cov((nodes[n_d] - c).T))
    n = vec[:, 0]
    body = nodes[np.unique(tri[ids == 175])].mean(0)
    if (body - c) @ n < 0:
        n = -n
    u, v = vec[:, 2], vec[:, 1]
    xy = np.stack([(nodes[n_d] - c) @ u, (nodes[n_d] - c) @ v], 1)
    ang = np.linspace(0, np.pi, 90, endpoint=False)
    proj = xy @ np.stack([np.cos(ang), np.sin(ang)])
    width = proj.max(0) - proj.min(0)
    a, b, cc = (nodes[d[:, i]] for i in range(3))
    area = 0.5 * np.linalg.norm(np.cross(b - a, cc - a), axis=1).sum()
    return {
        "centre": c,
        "normal": n,
        "planarity_rms_mm": float(np.sqrt(w[0])),
        "area_mm2": float(area),
        "d_eq_mm": float(2 * np.sqrt(area / np.pi)),
        "feret_max_mm": float(width.max()),
        "feret_min_mm": float(width.min()),
        "n_rim_nodes": len(n_d),
    }


def aortic_wall_cells(mesh: dict) -> np.ndarray:
    """Label-40 cells of the aorta (nearer its lumen than the pulmonary one)."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    idx = np.flatnonzero(labels == 40)
    cen = nodes[cells[idx]].mean(1)
    ao = cKDTree(surface_points(nodes, tri, ids, 175)).query(cen)[0]
    pa = cKDTree(surface_points(nodes, tri, ids, 178)).query(cen)[0]
    return idx[ao <= pa]


def attachment_areas(mesh: dict, frame: dict, z_range=(-8.0, 32.0)) -> dict:
    """Area (mm2) of the faces of the aortic wall cells by what is on the other side.

    Keys are neighbor cell labels, ``free`` (no neighbor: the outer surface, or the lumen and
    the disks where a cavity surface lies) split by surface id when the face carries one."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    base = len(nodes)
    wall = aortic_wall_cells(mesh)
    f_all = np.concatenate([cells[:, f] for f in FACES])
    cell_of = np.tile(np.arange(len(cells)), 4)
    key = np.sort(f_all, axis=1).astype(np.int64)
    k = (key[:, 0] * base + key[:, 1]) * base + key[:, 2]
    order = np.argsort(k, kind="stable")
    ks, cs = k[order], cell_of[order]
    first = np.r_[True, ks[1:] != ks[:-1]]
    group = np.cumsum(first) - 1
    n_group = group[-1] + 1
    # for every face: the two cells sharing it (second = -1 on the boundary)
    a = np.full(n_group, -1)
    b = np.full(n_group, -1)
    a[group[first]] = cs[first]
    second = np.zeros(len(ks), bool)
    second[1:] = (ks[1:] == ks[:-1]) & first[:-1]
    b[group[second]] = cs[second]
    rows = np.flatnonzero(np.isin(a, wall) | np.isin(b, wall))
    tri_k = np.sort(tri, axis=1).astype(np.int64)
    tri_key = (tri_k[:, 0] * base + tri_k[:, 1]) * base + tri_k[:, 2]
    tri_id = dict(zip(tri_key.tolist(), ids.tolist(), strict=True))
    face_nodes = np.zeros((n_group, 3), np.int64)
    face_nodes[group[first]] = key[order][first]
    out: dict[str, float] = {}
    wall_set = set(wall.tolist())
    for g in rows:
        i, j = int(a[g]), int(b[g])
        # face of an aortic wall cell; the other side
        if i in wall_set and j in wall_set:
            continue
        other = j if i in wall_set else i
        fn = face_nodes[g]
        p = nodes[fn]
        zc = (p.mean(0) - frame["centre"]) @ frame["normal"]
        if not (z_range[0] <= zc <= z_range[1]):
            continue
        ar = 0.5 * np.linalg.norm(np.cross(p[1] - p[0], p[2] - p[0]))
        if other >= 0:
            name = f"label {int(labels[other])}"
        else:
            sid = tri_id.get(int(ks[first][g]), 0)
            name = f"surface {sid}" if sid else "free (no surface id)"
        out[name] = out.get(name, 0.0) + float(ar)
    return {k_: round(v, 1) for k_, v in sorted(out.items(), key=lambda kv: -kv[1])}


def composition_around_root(mesh: dict, frame: dict, z_range=(0.0, 30.0)) -> dict:
    """Tissue volume (ml) by label in distance bands from the aortic lumen (surface 175)."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    lum = surface_points(nodes, tri, ids, 175)
    z = (lum - frame["centre"]) @ frame["normal"]
    lum = lum[(z >= z_range[0] - 3) & (z <= z_range[1] + 3)]
    cen = nodes[cells].mean(1)
    zc = (cen - frame["centre"]) @ frame["normal"]
    d = cKDTree(lum).query(cen)[0]
    vol = _tet_volumes(nodes, cells) * 1e-3  # ml
    use = (zc >= z_range[0]) & (zc <= z_range[1])
    out = {}
    for lo, hi in ((0, 4), (4, 8), (8, 14), (14, 22)):
        m = use & (d >= lo) & (d < hi) & (labels < 60)
        by = {
            int(lab): round(float(vol[m & (labels == lab)].sum()), 2)
            for lab in np.unique(labels[m])
        }
        out[f"{lo}-{hi} mm"] = {"total_ml": round(float(vol[m].sum()), 2), "by_label_ml": by}
    return out


def neighbour_gaps(mesh: dict, frame: dict, z_range=(3.0, 28.0)) -> dict:
    """Distance (mm) from the aortic lumen (z within the range) to the other cavity surfaces."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    tri = np.asarray(mesh["triangles"])
    ids = np.asarray(mesh["surface_ids"])
    lum = surface_points(nodes, tri, ids, 175, per_edge=False)
    z = (lum - frame["centre"]) @ frame["normal"]
    lum = lum[(z >= z_range[0]) & (z <= z_range[1])]
    out = {}
    for name, sid in CAVITIES.items():
        pts = surface_points(nodes, tri, ids, sid)
        if len(pts) == 0:
            continue
        dd = cKDTree(pts).query(lum)[0]
        out[name] = {
            "min_mm": round(float(dd.min()), 2),
            "p5_mm": round(float(np.percentile(dd, 5)), 2),
            "p50_mm": round(float(np.percentile(dd, 50)), 2),
            "share_within_6mm": round(float((dd < 6).mean()), 3),
        }
    return out


def ring_and_wall_extent(mesh: dict, frame: dict) -> dict:
    """Axial position (mm from the annulus plane) of ring 35 and where the aortic wall starts."""
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    cells = np.asarray(mesh["cells"])
    labels = np.asarray(mesh["labels"])
    c, n = frame["centre"], frame["normal"]
    out = {}
    wall = aortic_wall_cells(mesh)
    for name, idx in (("ring_35", np.flatnonzero(labels == 35)), ("aortic_wall_40", wall)):
        if len(idx) == 0:
            out[name] = None
            continue
        nd = np.unique(cells[idx])
        z = (nodes[nd] - c) @ n
        lat = np.linalg.norm((nodes[nd] - c) - z[:, None] * n, axis=1)
        out[name] = {
            "cells": len(idx),
            "volume_ml": round(float(_tet_volumes(nodes, cells[idx]).sum() * 1e-3), 2),
            "z_min_mm": round(float(z.min()), 1),
            "z_p5_p50_p95_mm": [round(float(v), 1) for v in np.percentile(z, [5, 50, 95])],
            "z_max_mm": round(float(z.max()), 1),
            "lateral_max_mm": round(float(lat.max()), 1),
        }
    # LV myocardium next to the root: its highest point within 25 mm of the axis
    lv = np.flatnonzero(labels == 31)
    nd = np.unique(cells[lv])
    z = (nodes[nd] - c) @ n
    lat = np.linalg.norm((nodes[nd] - c) - z[:, None] * n, axis=1)
    near = lat < 25.0
    out["lv_myocardium_within_25mm_of_axis_z_p50_p95_max_mm"] = [
        round(float(v), 1)
        for v in (np.percentile(z[near], 50), np.percentile(z[near], 95), z[near].max())
    ]
    # other labels around the axis at the sinus level (a measure of what wedges the root)
    z_all = (nodes[cells].mean(1) - c) @ n
    lat_all = np.linalg.norm((nodes[cells].mean(1) - c) - z_all[:, None] * n, axis=1)
    sel = (z_all > 5) & (z_all < 25) & (lat_all < 40)
    out["labels_within_40mm_of_axis_z5_25"] = {
        int(lab): int((labels[sel] == lab).sum()) for lab in np.unique(labels[sel])
    }
    return out


def lobedness(points, tris, cl: A.Centreline, s_range=(6.0, 22.0), step=2.0, n_theta=120) -> dict:
    """Fourier content of the polar radius of the lumen sections (percent of the mean radius).

    The sinuses of Valsalva make the sections three-lobed (harmonic 3); harmonic 2 is ovality."""
    rows = []
    for s in np.arange(s_range[0], s_range[1] + 1e-9, step):
        i = round(s / cl.step)
        if i >= len(cl.points):
            continue
        loop = A.section_polygon(points, tris, cl.points[i], cl.tangents[i], reach=45.0)
        if loop is None:
            continue
        c = loop.mean(0)
        t = cl.tangents[i]
        u = np.cross(t, [0.0, 0.0, 1.0])
        u /= np.linalg.norm(u)
        v = np.cross(t, u)
        x, y = (loop - c) @ u, (loop - c) @ v
        th, r = np.arctan2(y, x), np.hypot(x, y)
        o = np.argsort(th)
        grid = np.linspace(-np.pi, np.pi, n_theta, endpoint=False)
        rr = np.interp(
            grid, np.r_[th[o] - 2 * np.pi, th[o], th[o] + 2 * np.pi], np.r_[r[o], r[o], r[o]]
        )
        spec = np.abs(np.fft.rfft(rr)) / n_theta * 2
        rows.append([100.0 * spec[m] / rr.mean() for m in (1, 2, 3, 4)] + [float(rr.mean())])
    if not rows:
        return {}
    a = np.array(rows)
    return {
        "s_range_mm": list(s_range),
        "n_sections": len(a),
        "harmonic_pct_of_radius": {
            f"m{m}": round(float(a[:, k].mean()), 2) for k, m in enumerate((1, 2, 3, 4))
        },
        "harmonic3_max_pct": round(float(a[:, 2].max()), 2),
        "mean_radius_mm": round(float(a[:, 4].mean()), 2),
    }


def root_record(mesh: dict) -> dict:
    frame = root_frame(mesh)
    lumen = A.mesh_lumen(mesh)
    cl, _ = A.lumen_centreline(lumen, h=0.8)
    nodes = np.asarray(mesh["nodes"]) * 1000.0
    # angle between the annulus normal and the ascending axis 30 mm above
    i30 = min(int(30.0 / cl.step), len(cl.points) - 1)
    asc = cl.points[i30] - cl.points[min(15, len(cl.points) - 1)]
    asc /= np.linalg.norm(asc)
    rec = {
        "annulus": {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in frame.items()},
        "annulus_normal_to_ascending_axis_deg": round(
            float(np.degrees(np.arccos(np.clip(frame["normal"] @ asc, -1, 1)))), 1
        ),
        "ring_and_wall": ring_and_wall_extent(mesh, frame),
        "wall_attachments_area_mm2": attachment_areas(mesh, frame),
        "tissue_around_root": composition_around_root(mesh, frame),
        "neighbour_cavity_gaps": neighbour_gaps(mesh, frame),
        "lobedness": lobedness(lumen["points"], lumen["wall"], cl),
        "label_42_cells": int((np.asarray(mesh["labels"]) == 42).sum()),
        "labels_38_39_cells": int(np.isin(np.asarray(mesh["labels"]), (38, 39)).sum()),
    }
    lab = np.asarray(mesh["labels"])
    if (lab == 42).any():
        cells = np.asarray(mesh["cells"])
        c42 = nodes[np.unique(cells[lab == 42])]
        z = (c42 - frame["centre"]) @ frame["normal"]
        rec["label_42_z_p5_p50_p95_mm"] = [
            round(float(v), 1) for v in np.percentile(z, [5, 50, 95])
        ]
        rec["label_42_distance_to_annulus_centre_mm"] = round(
            float(np.linalg.norm(c42.mean(0) - frame["centre"])), 1
        )
    return rec
