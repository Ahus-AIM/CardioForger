"""The finished case 250 heart as a morph template (adapter, template kind ``case250``).

``Template250`` loads ``joint-vessels-v5-cs.npz`` (free vessel tubes, bores, CS stub) in the
format of ``morph_template.Template`` and adds what the registration cannot get from that file:

* ``ext_cells`` / ``ext_nodes``: the part of every vessel tube that lies beyond the cut plane of
  the template's own target (case 250's wall model): the arch and descending aorta with its
  branches, the free PV / SVC / IVC / PA tubes. The target does not describe them, so they carry
  no data term in the fit (they are stiff and follow the tube root);
* virtual caps: the lumen ring where the tube meets the heart (core/extension interface), used
  in place of the far end caps 181-186 / 176 / 177 as the template's cap nodes and planes;
* pool centroids / volumes / closed surfaces for the core only (the pools of the file include the
  extensions).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import breadth_first_order

from . import morph_template as MT

LUMEN = {
    "AO": 175,
    "PA": 178,
    "SVC": 132,
    "IVC": 132,
    "PV1": 133,
    "PV2": 133,
    "PV3": 133,
    "PV4": 133,
}
TUBE_GROUPS = ("PA", "SVC", "IVC", "PV1", "PV2", "PV3", "PV4")
AO_GROUPS = ("AO", "LCCA", "LSA", "RCCA", "RSA")
# case 250 wall model cut that bounds the aorta (index 0, 'aorta')
AO_CUT_INDEX = 0


def _fill_open(tris: np.ndarray):
    """Triangles closing every boundary loop of ``tris`` by a fan (orientation consistent)."""
    e = np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    key = {(int(a), int(b)) for a, b in e}
    bnd = [(a, b) for (a, b) in key if (b, a) not in key]
    nxt: dict[int, list[int]] = {}
    for a, b in bnd:  # reversed edges chain the missing triangles
        nxt.setdefault(b, []).append(a)
    seen = set()
    fills = []
    for start in list(nxt):
        if start in seen:
            continue
        loop = [start]
        seen.add(start)
        cur = start
        while True:
            cand = [n for n in nxt.get(cur, []) if n not in seen or n == start]
            if not cand:
                break
            cur = cand[0]
            if cur == start:
                break
            loop.append(cur)
            seen.add(cur)
        fills.extend((loop[0], loop[i], loop[i + 1]) for i in range(1, len(loop) - 1))
    return np.asarray(fills, np.int64).reshape(-1, 3)


@dataclass
class Template250(MT.Template):
    groups: np.ndarray = None
    ext_cells: np.ndarray = None
    ext_nodes: np.ndarray = None  # bool per node: every incident cell is an extension cell
    ext_of: dict = field(default_factory=dict)  # vessel name -> bool node mask of its extension
    rings: dict = field(default_factory=dict)  # vessel name -> lumen ring nodes (virtual cap)
    cut_of: dict = field(default_factory=dict)
    _core_cache: dict = field(default_factory=dict)
    ext_report: dict = field(default_factory=dict)

    @classmethod
    def load(cls, path, tgt_own, stub_length_mm: float = 14.0):  # type: ignore[override]
        z = np.load(path, allow_pickle=True)
        nodes = z["nodes"] * MT.M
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
        t.groups = z["groups"].astype(str)
        t._extensions(tgt_own)
        t._classify(stub_length_mm)
        # virtual caps / outlets replace the far end caps
        for name, ring in t.rings.items():
            key = f"outlet_{name}" if name in ("AO", "PA") else f"cap_{name}"
            t.node_sets[key] = ring
        return t

    # ------------------------------------------------------------------ extensions
    def _extensions(self, tgt):
        from . import morph_topology as TP

        n = len(self.nodes)
        cells = self.cells
        grp = self.groups
        ext = np.isin(grp, (*AO_GROUPS, *TUBE_GROUPS))
        # tube groups beyond the cut: the group starts at the cut (checked in ext_report)
        cuts = TP.target_cuts(tgt)
        ao = cuts[AO_CUT_INDEX]
        assert ao["name"] == "aorta"
        c, nrm = ao["centre_mm"], ao["normal"] / np.linalg.norm(ao["normal"])
        r_cut = ao["radius_mm"]
        # AO: lumen nodes of 175 above the cut plane, grown over the lumen surface, never back
        # into the root cylinder; then the wall cells (label 40) around them
        rows = self.tris[self.ids == 175]
        ln = np.unique(rows)
        s = (self.nodes - c) @ nrm
        lat = np.linalg.norm((self.nodes - c) - np.outer(s, nrm), axis=1)
        core_cyl = (s <= 0.5) & (lat <= r_cut + 8.0)
        ee = np.concatenate([rows[:, [0, 1]], rows[:, [1, 2]], rows[:, [2, 0]]])
        keep = ~core_cyl[ee].any(1)
        ee = ee[keep]
        g = sp.coo_matrix((np.ones(len(ee)), (ee[:, 0], ee[:, 1])), shape=(n, n)).tocsr()
        g = g + g.T
        seeds = ln[(s[ln] > 0.5) & (lat[ln] <= r_cut + 4.0) & ~core_cyl[ln]]
        ao_lumen = np.zeros(n, bool)
        # BFS from the seeds (virtual root node linked to every seed)
        root = sp.csr_matrix(
            (np.ones(len(seeds)), (np.full(len(seeds), n), seeds)), shape=(n + 1, n + 1)
        )
        g2 = sp.vstack([sp.hstack([g, sp.csr_matrix((n, 1))]), sp.csr_matrix((1, n + 1))]).tocsr()
        order = breadth_first_order(
            g2 + root + root.T, n, directed=False, return_predecessors=False
        )
        ao_lumen[order[order < n]] = True
        # wall cells: label 40 of the aortic groups, grown 3 cell layers from the ext lumen
        elig = (self.labels == 40) & np.isin(grp, ("heart", *AO_GROUPS))
        has_core = core_cyl[cells].any(1)
        front = ao_lumen.copy()
        ao_cells = np.isin(grp, AO_GROUPS)
        for _ in range(3):
            touch = front[cells].any(1) & elig & ~has_core
            ao_cells |= touch
            front[np.unique(cells[touch])] = True
            front &= ~core_cyl
        ext |= ao_cells
        self.ext_cells = ext
        # nodes with no incident core cell
        core_node = np.zeros(n, bool)
        core_node[cells[~ext].ravel()] = True
        self.ext_nodes = self.used & ~core_node
        # per vessel extension node masks, rings and report
        rep = {}
        ao_nodes = np.zeros(n, bool)
        ao_nodes[cells[ao_cells].ravel()] = True
        self.ext_of["AO"] = ao_nodes & ~core_node
        for v in TUBE_GROUPS:
            m = np.zeros(n, bool)
            m[cells[grp == v].ravel()] = True
            self.ext_of[v] = m & ~core_node
        lumen_nodes = {
            v: np.unique(self.tris[(self.ids == sid) & ~self.closure]) for v, sid in LUMEN.items()
        }
        for v in ("AO", *TUBE_GROUPS):
            in_ext = np.zeros(n, bool)
            in_ext[cells[(ao_cells if v == "AO" else grp == v)].ravel()] = True
            ring = np.intersect1d(np.flatnonzero(in_ext & core_node), lumen_nodes[v])
            self.rings[v] = ring
            p = self.nodes[ring]
            cen = p.mean(0)
            sv = np.linalg.svd(p - cen, compute_uv=False)
            rep[v] = {
                "ring_nodes": len(ring),
                "ext_nodes": int(self.ext_of[v].sum()),
                "ext_cells": int((ao_cells if v == "AO" else grp == v).sum()),
                "ring_centre": np.round(cen, 1).tolist(),
                "ring_planarity_s3_s1": float(sv[2] / sv[0]),
                "ring_radius_mm": float(np.linalg.norm(p - cen, axis=1).mean()),
            }
        rep["AO"]["cut_plane"] = {
            "centre": np.round(c, 1).tolist(),
            "normal": np.round(nrm, 3).tolist(),
        }
        rep["total"] = {
            "ext_cells": int(ext.sum()),
            "ext_nodes": int(self.ext_nodes.sum()),
            "core_cells": int((~ext).sum()),
        }
        self.ext_report = rep

    # ------------------------------------------------------------------ functional features
    def feature_axes(self):
        """The template's coronary features as axis segments with a radius each: the venous bore
        walls (``bores.find_bores``) and the coronary sinus stub (its end ring to its proximal
        ring). Returns a list of dicts (kind, a, b, radius_mm), coordinates in mm."""
        if "features" in self._core_cache:
            return self._core_cache["features"]
        from . import bores, cap_rims

        mesh = {
            "nodes": self.nodes * 1e-3, "cells": self.cells, "labels": self.labels,
            "triangles": self.tris, "surface_ids": self.ids, "closure_copy": self.closure,
            "vessel_end_nodes": self.vessel_end_nodes,
        }  # fmt: skip
        prm = bores.BoreParameters()
        out = []
        for b in bores.find_bores(mesh, prm):
            nodes = np.unique(b["wall_faces"])
            d = self.nodes[nodes] - b["c_in"]
            radial = np.linalg.norm(d - np.outer(d @ b["axis"], b["axis"]), axis=1)
            out.append(dict(kind="bore", a=b["c_in"], b=b["c_out"], radius_mm=float(radial.max())))
        native = {tuple(sorted(b["inner"])) for b in bores.find_bores(mesh, prm)}
        ends = [
            c for c in cap_rims.caps(mesh)
            if c["surface_id"] == prm.cap_id and tuple(sorted(np.unique(c["rim"]))) not in native
        ]  # fmt: skip
        stub = np.flatnonzero(self.groups == "CS")
        if len(ends) == 1 and len(stub):
            (loop,) = cap_rims._loops(ends[0]["rim"])
            c_end = cap_rims._loop_centre(self.nodes, loop)
            nodes = np.unique(self.cells[stub])
            other = np.zeros(len(self.nodes), bool)
            other[self.cells[self.groups != "CS"].ravel()] = True
            proximal = nodes[other[nodes]]
            c_prox = (
                cap_rims._loop_centre(self.nodes, proximal)
                if len(proximal) > 2
                else self.nodes[proximal].mean(0)
            )
            ring = self.nodes[loop] - c_end
            axis = (c_end - c_prox) / np.linalg.norm(c_end - c_prox)
            ring_radius = np.linalg.norm(ring - np.outer(ring @ axis, axis), axis=1).mean()
            out.append(dict(kind="sinus_stub", a=c_prox, b=c_end, radius_mm=float(ring_radius)))
        self._core_cache["features"] = out
        return out

    @property
    def protected_nodes(self):
        """Nodes of the bore walls: the post-fit repair keeps them where the fit put them."""
        from . import bores

        return np.unique(self.tris[self.ids == bores.BoreParameters().wall_id])

    def feature_cell_groups(self, margin_mm):
        """One bool mask over the cells per feature: every cell with its four nodes within the
        feature's radius plus ``margin_mm`` of its axis segment (the sinus stub also takes its
        own cells)."""
        groups = []
        for f in self.feature_axes():
            seg = f["b"] - f["a"]
            t = np.clip(((self.nodes - f["a"]) @ seg) / (seg @ seg), 0, 1)
            axis_distance = np.linalg.norm(self.nodes - (f["a"] + np.outer(t, seg)), axis=1)
            mask = (axis_distance <= f["radius_mm"] + margin_mm)[self.cells].all(1)
            groups.append(mask | (self.groups == "CS") if f["kind"] == "sinus_stub" else mask)
        return groups

    def stub_pose_cells(self, name, depth_mm, margin_mm):
        """Cells of a free vein tube and of the chamber behind its mouth: every cell with its four
        nodes within the tube's radius plus ``margin_mm`` of the axis from the far cap to the
        point ``depth_mm`` past the ring (the tube's axis continued into the chamber). A vessel
        opening the target does not
        describe keeps this group rigid, so the passage behind its mouth stays the template's."""
        stub = self.stubs[name]
        cap = self.nodes[np.unique(self.tris[self.ids == MT.ALL_CAPS[name]])].mean(0)
        direction = (stub.centre - cap) / np.linalg.norm(stub.centre - cap)
        a, b = cap, stub.centre + depth_mm * direction
        seg = b - a
        t = np.clip(((self.nodes - a) @ seg) / (seg @ seg), 0, 1)
        distance = np.linalg.norm(self.nodes - (a + np.outer(t, seg)), axis=1)
        return (distance <= stub.radius + margin_mm)[self.cells].all(1)

    def ring_cell_groups(self, outlet_length_mm=0.0, pulmonary_trunk_mm=0.0):
        """Cell masks of the parts that keep their template shape up to a uniform scale: the mitral
        ring (label 37; the hollow ring whose lumen the flow replay closes into a connector between
        the orifice disk and the ventricular rim) and, with ``outlet_length_mm`` > 0, the pulmonary
        and aortic outlet tubes: the extension cells within that distance of the ring where the
        tube meets the heart, so the cap at the tube's end stays as round and plane as the
        template's, whatever the root's pool surface asked of the ring."""
        groups = [self.labels == 37]
        if outlet_length_mm > 0:
            for name in ("AO", "PA"):
                ring = self.rings[name]
                node = self.ext_of[name].copy()
                node[ring] = True
                near = (
                    np.linalg.norm(self.nodes - self.nodes[ring].mean(0), axis=1)
                    <= outlet_length_mm
                )
                mask = (node & near)[self.cells].all(1)
                if name == "PA" and pulmonary_trunk_mm > 0:
                    mask |= self.pulmonary_root_cells(pulmonary_trunk_mm)
                groups.append(mask)
        return groups

    def pulmonary_root_cells(self, margin_mm):
        """Wall cells (label 40) of the pulmonary root between the valve disk and the ring: every
        cell whose four nodes lie within ``margin_mm`` of the root lumen (surface 178) and between
        the disk and the far cap along the trunk axis. With the extension tube they make the
        pulmonary trunk one similarity group: a target surface that bulges into the root cannot
        crush the valve's design cusps."""
        from scipy.spatial import cKDTree

        lumen = np.unique(self.tris[self.ids == 178])
        disk = np.unique(self.tris[self.ids == MT.DISKS["pulmonary"]])
        cap = np.unique(self.tris[self.ids == MT.ART_OUT["PA"]])
        c0, c1 = self.nodes[disk].mean(0), self.nodes[cap].mean(0)
        axis = (c1 - c0) / np.linalg.norm(c1 - c0)
        along = (self.nodes - c0) @ axis
        near = cKDTree(self.nodes[lumen]).query(self.nodes)[0] <= margin_mm
        ok = near & (along >= -2.0) & (along <= np.linalg.norm(c1 - c0) + 1.0)
        return ok[self.cells].all(1) & (self.labels == 40)

    def feature_cells(self, margin_mm):
        """Cells of all functional features (union of ``feature_cell_groups``)."""
        return np.any(self.feature_cell_groups(margin_mm), axis=0)

    # ------------------------------------------------------------------ pools of the core
    def cavity_closed_surface(self, name: str) -> np.ndarray:
        if name in ("LV", "RV"):
            return super().cavity_closed_surface(name)
        if name in self._core_cache:
            return self._core_cache[name]
        if name in ("RA", "LA"):
            rows = self.rows(MT.CAV[name])
        else:
            sid, up = {"AO": (175, 173), "PA": (178, 174)}[name]
            rows = np.concatenate([self.rows(sid), self.rows(up)[:, ::-1]])
        rows = rows[~self.ext_nodes[rows].any(1)]
        out = np.concatenate([rows, _fill_open(rows)])
        e = np.concatenate([out[:, [0, 1]], out[:, [1, 2]], out[:, [2, 0]]])
        key = {(int(a), int(b)) for a, b in e}
        assert all((b, a) in key for a, b in key), f"core pool {name} not closed"
        self._core_cache[name] = out
        return out

    # ------------------------------------------------------------------ stubs
    def _stubs(self, length_mm: float):
        stubs = {}
        for name in ("SVC", "IVC", "PV1", "PV2", "PV3", "PV4"):
            ring = self.rings[name]
            p = self.nodes[ring]
            centre = p.mean(0)
            _u, _s, vt = np.linalg.svd(p - centre, full_matrices=False)
            normal = vt[2]
            chamber = "RA" if name in ("SVC", "IVC") else "LA"
            if (centre - self.centroid[chamber]) @ normal < 0:
                normal = -normal
            radius = float(
                np.linalg.norm(p - centre - np.outer((p - centre) @ normal, normal), axis=1).mean()
            )
            stubs[name] = MT.Stub(
                name, MT.ALL_CAPS[name], chamber, centre, normal, radius, np.zeros(0, int), ring
            )
        pts = self.nodes
        best = np.full(len(pts), np.inf)
        owner = np.full(len(pts), "", object)
        for name, s in stubs.items():
            rel = pts - s.centre
            ax = rel @ s.normal
            lat = np.linalg.norm(rel - ax[:, None] * s.normal, axis=1)
            # core nodes just behind the ring (the mouth of the tube) and the whole extension
            ok = (
                (ax >= -2.0) & (ax <= 1.5) & (lat <= s.radius + 5.5) & ~self.ext_nodes
            ) | self.ext_of[name]
            score = lat / s.radius
            take = ok & (score < best)
            best[take] = score[take]
            owner[take] = name
        for name, s in stubs.items():
            s.nodes = np.flatnonzero(owner == name)
        self.stubs = stubs
