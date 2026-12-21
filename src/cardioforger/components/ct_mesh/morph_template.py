"""Template side of the morphing route: node roles of a from-scratch mesh (``mesh.npz``).

The template keeps its cells, labels and surface rows; only node positions change. This module
classifies the nodes (cavity walls per chamber, arterial lumens, valve disks, vein/cava caps and
their stub tubes, the LV epicardium, the outer boundary of the synthesised walls), pairs outer
nodes with the cavity surface behind them (the wall thickness to preserve) and provides the
quantities the registration and the report need.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from . import tetmesh as T

CAV = {"RV": 130, "LV": 131, "RA": 132, "LA": 133}
DISKS = {"mitral": 171, "tricuspid": 172, "aortic": 173, "pulmonary": 174}
ART_WALL = {"AO": 175, "PA": 178}
ART_OUT = {"AO": 176, "PA": 177}
CAPS_RA = {"SVC": 181, "IVC": 182}
CAPS_LA = {"PV1": 183, "PV2": 184, "PV3": 185, "PV4": 186}
ALL_CAPS = {**CAPS_RA, **CAPS_LA}
EPI = 160
M = 1e3  # metres -> millimetres (the fit works in millimetres)
GROOVE_MM = 10.0  # outer nodes within this distance of a valve-ring cell follow the target body


def triangle_area_normal(p, tris):
    a, b, c = p[tris[:, 0]], p[tris[:, 1]], p[tris[:, 2]]
    n = np.cross(b - a, c - a)
    area = 0.5 * np.linalg.norm(n, axis=1)
    return area, n / np.maximum(2 * area, 1e-30)[:, None]


def closed_volume_centroid(p, tris):
    """Volume and centroid of a closed triangle surface (divergence theorem, origin shifted)."""
    o = p[np.unique(tris)].mean(0)
    a, b, c = p[tris[:, 0]] - o, p[tris[:, 1]] - o, p[tris[:, 2]] - o
    v6 = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = v6.sum() / 6.0
    cen = ((a + b + c) / 4.0 * v6[:, None]).sum(0) / max(v6.sum(), 1e-30) + o
    return float(vol), cen


@dataclass
class Stub:
    name: str
    cap_id: int
    chamber: str
    centre: np.ndarray  # mm
    normal: np.ndarray  # outward from the chamber
    radius: float  # mm
    nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, int))  # all stub-tube nodes
    cap_nodes: np.ndarray = field(default_factory=lambda: np.zeros(0, int))


# the distal part of a vein or cava stub (millimetres from its cap plane) that is venous wall: the
# atrial myocardium continues onto the veins only as a sleeve of 1-2 cm (pulmonary), 2-4 cm (SVC)
# and little or none (IVC); beyond it the wall is passive and does not conduct
VENOUS_DISTAL_MM = {"PV": 8.0, "SVC": 10.0, "IVC": 1e3}
VENOUS_LABEL = 43


def venous_wall_labels(tpl, label: int = VENOUS_LABEL, distal_mm: dict | None = None):
    """Cell labels with the distal part of every vein/cava stub relabeled ``label`` (the part
    within ``distal_mm[class]`` of the cap plane; the atrial labels 32/33 stay on the sleeve).
    Returns ``(labels, record)``; the template's labels are not modified."""
    dist = {**VENOUS_DISTAL_MM, **(distal_mm or {})}
    labels = tpl.labels.copy()
    centroid = tpl.nodes[tpl.cells].mean(1)
    rec = {}
    for name, stub in tpl.stubs.items():
        cls = "PV" if name.startswith("PV") else name
        in_tube = np.zeros(len(tpl.nodes), bool)
        in_tube[stub.nodes] = True
        s = -((centroid - stub.centre) @ stub.normal)  # inward from the cap plane
        pick = in_tube[tpl.cells].all(1) & np.isin(tpl.labels, (32, 33)) & (s <= dist[cls])
        pick &= labels == tpl.labels  # a cell nearer another stub keeps the first assignment
        labels[pick] = label
        rec[name] = {"cells": int(pick.sum()), "distal_mm": float(min(dist[cls], 1e3))}
    return labels, rec


@dataclass
class Template:
    path: str
    nodes: np.ndarray  # (N, 3) mm
    cells: np.ndarray
    labels: np.ndarray
    tris: np.ndarray
    ids: np.ndarray
    closure: np.ndarray
    vessel_end_nodes: np.ndarray
    used: np.ndarray  # node used by a cell
    node_sets: dict = field(default_factory=dict)
    stubs: dict = field(default_factory=dict)
    cavity_volume_ml: dict = field(default_factory=dict)
    centroid: dict = field(default_factory=dict)
    pairs: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path, stub_length_mm: float = 14.0) -> Template:
        z = np.load(path)
        nodes = z["nodes"] * M
        t = cls(
            str(path),
            nodes,
            z["cells"].astype(np.int64),
            z["labels"].astype(np.int64),
            z["triangles"].astype(np.int64),
            z["surface_ids"].astype(np.int64),
            z["closure_copy"].astype(bool),
            z["vessel_end_nodes"].astype(np.int64),
            np.zeros(len(nodes), bool),
        )
        t.used[t.cells.ravel()] = True
        t._classify(stub_length_mm)
        return t

    # ---- helpers ------------------------------------------------------------------
    def rows(self, sid: int, closure: bool | None = None) -> np.ndarray:
        m = self.ids == sid
        if closure is not None:
            m &= self.closure == closure
        return self.tris[m]

    def cavity_closed_surface(self, name: str) -> np.ndarray:
        """All triangles of the pool (walls, disk and cap copies), as listed in the cavity id."""
        if name in CAV:
            return self.rows(CAV[name])
        sid, up, far = {"AO": (175, 173, 176), "PA": (178, 174, 177)}[name]
        return np.concatenate([self.rows(sid), self.rows(up)[:, ::-1], self.rows(far)])

    def _classify(self, stub_length_mm: float):
        n = len(self.nodes)
        ns: dict[str, np.ndarray] = {}

        def nodes_of(tr):
            return np.unique(tr)

        for name, sid in CAV.items():
            ns[f"wall_{name}"] = nodes_of(self.rows(sid, closure=False))
        for name, sid in ART_WALL.items():
            ns[f"wall_{name}"] = nodes_of(self.rows(sid))
        for name, sid in DISKS.items():
            ns[f"disk_{name}"] = nodes_of(self.rows(sid))
        for name, sid in ART_OUT.items():
            ns[f"outlet_{name}"] = nodes_of(self.rows(sid))
        for name, sid in ALL_CAPS.items():
            ns[f"cap_{name}"] = nodes_of(self.rows(sid))
        # volumes and centroids of the closed pools
        for name in ("LV", "RV", "LA", "RA", "AO", "PA"):
            v, c = closed_volume_centroid(self.nodes, self.cavity_closed_surface(name))
            self.cavity_volume_ml[name] = v * 1e-3
            self.centroid[name] = c
        # LV epicardium: surface-160 faces owned by an LV cell
        owner = T.boundary_face_owner(self.cells, self.tris)
        epi_rows = self.ids == EPI
        lv_epi = epi_rows & (self.labels[owner] == 31)
        ns["epi_lv"] = nodes_of(self.tris[lv_epi])
        ns["epi_other"] = np.setdiff1d(nodes_of(self.tris[epi_rows & ~lv_epi]), ns["epi_lv"])
        # outer boundary nodes of the synthesised walls: boundary nodes of the tet mesh that are
        # on no cavity, lumen, disk or cap row
        faces = np.concatenate(
            [
                self.cells[:, [0, 1, 2]],
                self.cells[:, [0, 1, 3]],
                self.cells[:, [0, 2, 3]],
                self.cells[:, [1, 2, 3]],
            ]
        )
        key = np.sort(faces, axis=1)
        kk = key[:, 0] * n * n + key[:, 1] * n + key[:, 2]
        _u, inv, cnt = np.unique(kk, return_inverse=True, return_counts=True)
        bnd = cnt[inv] == 1
        bnd_nodes = np.unique(faces[bnd])
        inner = np.unique(np.concatenate([ns[f"wall_{k}"] for k in list(CAV) + list(ART_WALL)]))
        ns["boundary"] = bnd_nodes
        ns["outer"] = np.setdiff1d(bnd_nodes, inner)
        # outer nodes around the valve rings (AV groove, arterial roots) follow the target body
        ring_nodes = np.unique(self.cells[np.isin(self.labels, (34, 35, 36, 37))])
        d_ring = cKDTree(self.nodes[ring_nodes]).query(self.nodes[ns["outer"]])[0]
        ns["groove"] = ns["outer"][d_ring <= GROOVE_MM]
        ns["inner"] = inner
        self.node_sets = ns
        self._stubs(stub_length_mm)
        self._pairs()

    def _stubs(self, length_mm: float):
        """Stub tubes of the six vein/cava caps: plane, radius and the nodes of the tube."""
        stubs = {}
        for name, sid in ALL_CAPS.items():
            tr = self.rows(sid)
            if not len(tr):
                continue
            area, nrm = triangle_area_normal(self.nodes, tr)
            c = self.nodes[tr].mean(1)
            centre = (c * area[:, None]).sum(0) / area.sum()
            normal = (nrm * area[:, None]).sum(0)
            normal /= np.linalg.norm(normal)
            chamber = "RA" if sid in CAPS_RA.values() else "LA"
            # outward from the chamber: away from the chamber centroid
            if (centre - self.centroid[chamber]) @ normal < 0:
                normal = -normal
            stubs[name] = Stub(
                name, sid, chamber, centre, normal, float(np.sqrt(area.sum() / np.pi))
            )
            stubs[name].cap_nodes = np.unique(tr)
        # tube nodes: s along the axis in [-length, +1.5], lateral below the wall-inclusive radius,
        # nearest axis (normalized lateral distance) wins
        pts = self.nodes
        best = np.full(len(pts), np.inf)
        owner = np.full(len(pts), "", object)
        for name, s in stubs.items():
            rel = pts - s.centre
            ax = rel @ s.normal
            lat = np.linalg.norm(rel - ax[:, None] * s.normal, axis=1)
            ok = (ax >= -length_mm) & (ax <= 1.5) & (lat <= 1.0 * s.radius + 5.5)
            score = lat / s.radius
            take = ok & (score < best)
            best[take] = score[take]
            owner[take] = name
        for name, s in stubs.items():
            s.nodes = np.flatnonzero(owner == name)
        self.stubs = stubs

    def _pairs(self):
        """Wall thickness to preserve: each outer node and its closest point on the inner surface.

        Returns (node, triangle (in self.tris), barycentric weights, thickness mm); outer nodes
        whose distance to the inner surface exceeds 12 mm (annular cut faces) are left out.
        """
        inner_rows = np.flatnonzero(
            ((self.ids >= 130) & (self.ids <= 133) & ~self.closure) | np.isin(self.ids, (175, 178))
        )
        tri = self.tris[inner_rows]
        p = self.nodes
        cent = p[tri].mean(1)
        tree = cKDTree(cent)
        outer = self.node_sets["outer"]
        # candidate triangles: the 12 nearest centroids; exact closest point on each
        _, cand = tree.query(p[outer], k=12)
        best_d = np.full(len(outer), np.inf)
        best_t = np.zeros(len(outer), int)
        best_w = np.zeros((len(outer), 3))
        for j in range(cand.shape[1]):
            tt = tri[cand[:, j]]
            q, w = closest_point_on_triangles(p[outer], p[tt[:, 0]], p[tt[:, 1]], p[tt[:, 2]])
            d = np.linalg.norm(q - p[outer], axis=1)
            take = d < best_d
            best_d[take] = d[take]
            best_t[take] = inner_rows[cand[take, j]]
            best_w[take] = w[take]
        keep = best_d < 12.0
        self.pairs = {
            "node": outer[keep],
            "tri": best_t[keep],
            "w": best_w[keep],
            "thickness": best_d[keep],
        }


def closest_point_on_triangles(p, a, b, c):
    """Closest point of triangles (a, b, c) to points p (Ericson), with barycentric weights."""
    ab, ac, ap = b - a, c - a, p - a
    d1 = (ab * ap).sum(1)
    d2 = (ac * ap).sum(1)
    bp = p - b
    d3 = (ab * bp).sum(1)
    d4 = (ac * bp).sum(1)
    cp = p - c
    d5 = (ab * cp).sum(1)
    d6 = (ac * cp).sum(1)
    vc = d1 * d4 - d3 * d2
    vb = d5 * d2 - d1 * d6
    va = d3 * d6 - d5 * d4
    n = len(p)
    w = np.zeros((n, 3))
    # default: interior
    denom = va + vb + vc
    with np.errstate(divide="ignore", invalid="ignore"):
        v_ = vb / denom
        w_ = vc / denom
    w[:, 0] = 1 - v_ - w_
    w[:, 1] = v_
    w[:, 2] = w_
    done = np.zeros(n, bool)

    def setw(mask, w0, w1, w2):
        nonlocal done
        m = mask & ~done
        w[m, 0], w[m, 1], w[m, 2] = (
            np.broadcast_to(w0, n)[m],
            np.broadcast_to(w1, n)[m],
            np.broadcast_to(w2, n)[m],
        )
        done |= m

    one = np.ones(n)
    zero = np.zeros(n)
    setw((d1 <= 0) & (d2 <= 0), one, zero, zero)
    setw((d3 >= 0) & (d4 <= d3), zero, one, zero)
    setw((d6 >= 0) & (d5 <= d6), zero, zero, one)
    with np.errstate(divide="ignore", invalid="ignore"):
        t_ab = d1 / (d1 - d3)
        t_ac = d2 / (d2 - d6)
        t_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6))
    setw((vc <= 0) & (d1 >= 0) & (d3 <= 0), 1 - t_ab, t_ab, zero)
    setw((vb <= 0) & (d2 >= 0) & (d6 <= 0), 1 - t_ac, zero, t_ac)
    setw((va <= 0) & ((d4 - d3) >= 0) & ((d5 - d6) >= 0), zero, 1 - t_bc, t_bc)
    w = np.nan_to_num(w, nan=1 / 3)
    q = w[:, 0:1] * a + w[:, 1:2] * b + w[:, 2:3] * c
    return q, w
