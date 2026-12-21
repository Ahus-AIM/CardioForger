"""Local clean-up of the template tetrahedral mesh (experimental, deterministic).

The template (a from-scratch builder mesh) carries two kinds of defects into every morphed mesh:

* weak nodes: a node with at most ``MAX_WEAK_CELLS`` supporting cells or a lumped volume below
  ``WEAK_VOLUME_FRACTION`` of the median lumped volume (they make a small, ill-conditioned
  diagonal entry of the lumped mass and stall the solver);
* folded surface creases: adjacent triangles of one cavity/lumen/epicardial surface whose normals
  differ by more than 90 degrees (cosine below zero), where the surface turns back on itself.

Both are removed with local operations that keep every cell label, surface id, closing disk, cap
and the vessel-end set: edge collapses that satisfy the link condition of the simplicial complex
formed by the tetrahedra, their boundary faces (coned to a virtual vertex) and the cell-less disk
and cap triangles, and bounded node moves. Cells never invert and the worst dihedral angle never
drops below the floor. Nothing here changes the contract thresholds.
"""

from __future__ import annotations

import contextlib
from collections import defaultdict

import numpy as np

from cardioforger.diagnostics.mesh_quality import repair_measures

from . import tetmesh as T

MAX_WEAK_CELLS = 3
WEAK_VOLUME_FRACTION = 0.05
MEAN_RATIO_FLOOR = (
    0.1  # a collapse may not create a cell below this mean ratio (or the start mesh's)
)
FOLD_SURFACES = (130, 131, 132, 133, 160, 175, 178)
INF = -1  # virtual vertex of the coned boundary


# --------------------------------------------------------------------------------------
# measures
# --------------------------------------------------------------------------------------
def lumped_volume(nodes, cells):
    p = nodes[cells]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    vol = vol / 6.0
    lump = np.zeros(len(nodes))
    cnt = np.zeros(len(nodes), int)
    for k in range(4):
        np.add.at(lump, cells[:, k], vol / 4.0)
        np.add.at(cnt, cells[:, k], 1)
    return lump, cnt


def weak_nodes(nodes, cells):
    """Boolean mask of weak nodes (definition in the module docstring) among the used nodes."""
    lump, cnt = lumped_volume(nodes, cells)
    used = cnt > 0
    med = np.median(lump[used])
    weak = used & ((cnt <= MAX_WEAK_CELLS) | (lump < WEAK_VOLUME_FRACTION * med))
    return weak, {"median_lumped_mm3": float(med), "n_weak": int(weak.sum())}


def _tri_normals(nodes, tri):
    x = nodes[tri]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-30)


def surface_pairs(tris, ids, closure, sids=FOLD_SURFACES):
    """Adjacent triangle pairs (row indices into ``tris``) of one surface id (closure copies and
    duplicates excluded). A pair needs exactly two rows on the edge."""
    out = []
    for sid in sids:
        rows = np.flatnonzero((ids == sid) & ~closure)
        if not len(rows):
            continue
        t = tris[rows]
        e = defaultdict(list)
        for k, tt in enumerate(t):
            for a, b in ((0, 1), (1, 2), (2, 0)):
                e[(min(tt[a], tt[b]), max(tt[a], tt[b]))].append(k)
        out.extend((rows[v[0]], rows[v[1]]) for v in e.values() if len(v) == 2)
    return np.asarray(out, int).reshape(-1, 2)


def fold_cosines(nodes, tris, pairs):
    if len(pairs) == 0:
        return np.zeros(0)
    na = _tri_normals(nodes, tris[pairs[:, 0]])
    nb = _tri_normals(nodes, tris[pairs[:, 1]])
    return (na * nb).sum(1)


# --------------------------------------------------------------------------------------
# complex with link-condition edge collapse
# --------------------------------------------------------------------------------------
def _fkey(a, b, c):
    return tuple(sorted((a, b, c)))


def _cellless_rows(cells, tris):
    """Identify cap and disk rows without constructing the mutable mesh and its links."""

    # Compare three sorted int64 vertex IDs as one key, independent of winding.
    def keys(rows):
        ordered = np.sort(np.asarray(rows, np.int64), axis=1)
        width = ordered.shape[1] * ordered.itemsize
        return np.ascontiguousarray(ordered).view(np.dtype((np.void, width))).ravel()

    faces = np.concatenate(
        [cells[:, cols] for cols in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3))]
    )
    return np.flatnonzero(~np.isin(keys(tris), keys(faces)))


def repair_fixed_mask(n, cells, tris, ends):
    fixed = np.zeros(n, bool)
    fixed[np.asarray(ends, np.int64)] = True
    fixed[tris[_cellless_rows(cells, tris)]] = True
    return fixed


class Mesh:
    """Tetrahedra + surface rows with incidence sets, collapsible by the link condition."""

    def __init__(self, nodes, cells, labels, tris, ids, closure, ends):
        self.x = np.array(nodes, float)
        self.cells = np.array(cells, np.int64)
        self.labels = np.asarray(labels)
        self.tris = np.array(tris, np.int64)
        self.ids = np.asarray(ids)
        self.closure = np.asarray(closure, bool)
        self.n = len(self.x)
        self.ends = np.zeros(self.n, bool)
        self.ends[np.asarray(ends, np.int64)] = True
        self.alive_c = np.ones(len(self.cells), bool)
        self.alive_t = np.ones(len(self.tris), bool)
        self.inc = [set() for _ in range(self.n)]
        for i, c in enumerate(self.cells):
            for v in c:
                self.inc[v].add(i)
        self.sinc = [set() for _ in range(self.n)]
        for i, t in enumerate(self.tris):
            for v in t:
                self.sinc[v].add(i)
        self.removed = np.zeros(self.n, bool)
        self._ratio_floor = float(T.tet_quality(self.x, self.cells)[1].min())
        # cell-less rows: not a face of any cell (disk, cap, outlet membranes)
        self.cellless_rows = set(_cellless_rows(self.cells, self.tris).tolist())

    # ---- local topology ----
    def _star_faces(self, u):
        """Faces of the cells around u with their multiplicity within the star (a face containing u
        has all its cells in the star)."""
        cnt = defaultdict(int)
        for ci in self.inc[u]:
            c = self.cells[ci]
            for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
                k = _fkey(c[f[0]], c[f[1]], c[f[2]])
                if u in k:
                    cnt[k] += 1
        return cnt

    def link(self, u, cellless=True):
        """(V, E, F) of the link of u in the coned complex (INF = virtual vertex)."""
        V, E, F = set(), set(), set()
        faces = self._star_faces(u)
        for ci in self.inc[u]:
            F.add(tuple(sorted(int(w) for w in self.cells[ci] if w != u)))
        for f, k in faces.items():
            a, b = [w for w in f if w != u]
            E.add((min(a, b), max(a, b)))
            V.update((a, b))
            if k == 1:  # boundary face: cone triangle (u, a, b, INF)
                F.add(tuple(sorted((a, b, INF))))
                E.add((INF, a))
                E.add((INF, b))
                V.add(INF)
        for ri in self.sinc[u]:
            if cellless and self.alive_t[ri] and ri in self.cellless_rows:
                a, b = [int(w) for w in self.tris[ri] if w != u]
                E.add((min(a, b), max(a, b)))
                V.update((a, b))
        return V, E, F

    def link_edge(self, u, v, cellless=True):
        V, E = set(), set()
        for ci in self.inc[u] & self.inc[v]:
            a, b = [int(w) for w in self.cells[ci] if w not in (u, v)]
            E.add((min(a, b), max(a, b)))
            V.update((a, b))
        fu = self._star_faces(u)
        for f, k in fu.items():
            if v in f and k == 1:
                (w,) = [q for q in f if q not in (u, v)]
                V.add(w)
                V.add(INF)
                E.add((INF, w))
        for ri in self.sinc[u] & self.sinc[v]:
            if cellless and self.alive_t[ri] and ri in self.cellless_rows:
                (w,) = [int(q) for q in self.tris[ri] if q not in (u, v)]
                V.add(w)
        return V, E

    def edge_exists(self, u, v):
        if self.inc[u] & self.inc[v]:
            return True
        return any(self.alive_t[r] and r in self.cellless_rows for r in self.sinc[u] & self.sinc[v])

    def _cellless_nbrs(self, u):
        nb, tri = set(), set()
        for r in self.sinc[u]:
            if self.alive_t[r] and r in self.cellless_rows:
                a, b = [int(w) for w in self.tris[r] if w != u]
                nb.update((a, b))
                tri.add(_fkey(*self.tris[r]))
        return nb, tri

    def link_ok(self, u, v):
        """Link condition of the coned tetrahedral complex with the cell-less triangles in it; if
        that fails only through the disk/cap triangles, the tetrahedral complex plus the same
        condition in the 2-D complex of cell-less triangles alone (their own link)."""
        if not self.edge_exists(u, v):
            return False
        Vu, Eu, Fu = self.link(u)
        Vv, Ev, Fv = self.link(v)
        Vuv, Euv = self.link_edge(u, v)
        if (Vu & Vv) == Vuv and (Eu & Ev) == Euv and not (Fu & Fv):
            return True
        Vu, Eu, Fu = self.link(u, False)
        Vv, Ev, Fv = self.link(v, False)
        Vuv, Euv = self.link_edge(u, v, False)
        if not ((Vu & Vv) == Vuv and (Eu & Ev) == Euv and not (Fu & Fv)):
            return False
        nu, tu = self._cellless_nbrs(u)
        nv, tv = self._cellless_nbrs(v)
        third = {w for k in tu & tv for w in k if w not in (u, v)}
        return (nu & nv) - {u, v} == third

    # ---- attributes ----
    def node_labels(self, v):
        return set(self.labels[list(self.inc[v])].tolist())

    def node_sids(self, v):
        return {int(self.ids[r]) for r in self.sinc[v] if self.alive_t[r]}

    def neighbours(self, u):
        s = set()
        for ci in self.inc[u]:
            s.update(int(w) for w in self.cells[ci])
        for r in self.sinc[u]:
            if self.alive_t[r]:
                s.update(int(w) for w in self.tris[r])
        s.discard(u)
        return s

    # ---- geometry of a candidate ----
    def collapse_report(self, u, v, dihedral_floor, t=0.0, normal_cos=0.5):
        """Return (ok, reason, new_min_dihedral). u is merged into v; the merged node sits at
        ``x_v + t (x_u - x_v)`` (t = 0: v keeps its position)."""
        pos_old = self.x[v].copy()
        new_pos = pos_old + t * (self.x[u] - pos_old)
        pts = self.x
        try:
            pts[v] = new_pos
            keep = [ci for ci in self.inc[u] if v not in self.cells[ci]]
            keep_v = [ci for ci in self.inc[v] if u not in self.cells[ci]]
            allc = []
            if keep:
                new = self.cells[keep].copy()
                new[new == u] = v
                allc.append(new)
            if keep_v and t > 0:
                allc.append(self.cells[keep_v])
            nm = 90.0
            if allc:
                cat = np.concatenate(allc)
                vol, _q, dmin, _ = T.tet_quality(pts, cat)
                if (vol <= 1e-9).any():
                    return False, "inverts", 0.0
                nm = float(dmin.min())
                if nm < dihedral_floor:
                    return False, "dihedral", nm
                if _q.min() < min(MEAN_RATIO_FLOOR, self._ratio_floor):
                    return False, "ratio", nm
            rows = {r for r in self.sinc[u] | self.sinc[v] if self.alive_t[r]}
            rows = [r for r in rows if not (u in self.tris[r] and v in self.tris[r])]
            existing = {_fkey(*self.tris[r]) for r in self.sinc[v] if self.alive_t[r]}
            seen = set()
            for r in rows:
                old = self.tris[r]
                k = _fkey(*old)
                if k in seen:
                    continue
                seen.add(k)
                new_t = np.where(old == u, v, old)
                pts[v] = pos_old
                a = np.cross(pts[old[1]] - pts[old[0]], pts[old[2]] - pts[old[0]])
                pts[v] = new_pos
                b = np.cross(pts[new_t[1]] - pts[new_t[0]], pts[new_t[2]] - pts[new_t[0]])
                na, nb = np.linalg.norm(a), np.linalg.norm(b)
                if nb < 1e-12 or a @ b / (na * nb) < normal_cos:
                    return False, "surface_turn", nm
                if u in old and _fkey(*new_t) in existing:
                    return False, "row_collision", nm
            if not self._surface_edges_ok(u, v, rows):
                return False, "surface_edge", nm
        finally:
            pts[v] = pos_old
        return True, "ok", nm

    def _surface_edges_ok(self, u, v, rows):
        """No edge of the merged triangles is shared by more than two triangles of one surface id
        (a collapse that pinches two sheets of a surface together makes such an edge)."""
        moved = {r for r in self.sinc[u] | self.sinc[v] if self.alive_t[r]}
        count: dict = {}
        for r in rows:
            sid = int(self.ids[r])
            tri = np.where(self.tris[r] == u, v, self.tris[r])
            if len(set(int(w) for w in tri)) < 3:
                continue
            for a, b in ((tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])):
                key = (sid, min(int(a), int(b)), max(int(a), int(b)))
                count[key] = count.get(key, 0) + 1
        for (sid, a, b), n in list(count.items()):
            for r in self.sinc[a] & self.sinc[b]:
                if r not in moved and self.alive_t[r] and int(self.ids[r]) == sid:
                    n += 1
            if n > 2:
                return False
        return True

    def collapse(self, u, v, t=0.0):
        self.x[v] = self.x[v] + t * (self.x[u] - self.x[v])
        for ci in list(self.inc[u]):
            c = self.cells[ci]
            if v in c:
                self.alive_c[ci] = False
                for w in c:
                    self.inc[w].discard(ci)
            else:
                c[c == u] = v
                self.inc[v].add(ci)
        self.inc[u] = set()
        for r in list(self.sinc[u]):
            if not self.alive_t[r]:
                continue
            if v in self.tris[r]:
                self.alive_t[r] = False
                for w in self.tris[r]:
                    self.sinc[w].discard(r)
            else:
                self.tris[r][self.tris[r] == u] = v
                self.sinc[v].add(r)
        self.sinc[u] = set()
        self.removed[u] = True
        if self.ends[u]:
            self.ends[u] = False
            self.ends[v] = True  # (v is an end node by the admissibility rule)

    def candidates(self, u):
        """Admissible partners v for removing u: same or larger label and surface-id sets (the
        survivor takes over the end-node membership of u)."""
        lu, su = self.node_labels(u), self.node_sids(u)
        out = []
        for v in sorted(self.neighbours(u)):
            if self.removed[v]:
                continue
            if not lu <= self.node_labels(v) or not su <= self.node_sids(v):
                continue
            out.append(v)
        return out

    # ---- export ----
    def compact(self):
        cells = self.cells[self.alive_c]
        labels = self.labels[self.alive_c]
        keep_t = self.alive_t.copy()
        tris, ids, clo = self.tris[keep_t], self.ids[keep_t], self.closure[keep_t]
        used = np.zeros(self.n, bool)
        used[cells.ravel()] = True
        used[tris.ravel()] = True
        remap = np.full(self.n, -1, np.int64)
        remap[used] = np.arange(used.sum())
        ends = np.flatnonzero(self.ends & used)
        return {
            "nodes": self.x[used],
            "cells": remap[cells],
            "labels": labels,
            "triangles": remap[tris],
            "surface_ids": ids,
            "closure_copy": clo,
            "vessel_end_nodes": remap[ends],
            "vessel_end_mask": (self.ends & used)[used],
            "old_index": np.flatnonzero(used),
        }


def remove_weak_nodes(m: Mesh, dihedral_floor: float, max_passes: int = 6, log=print) -> dict:
    """Collapse every weak node into its best admissible neighbor (largest worst dihedral)."""
    stats = {"collapsed": 0, "failed": {}, "passes": 0}
    for _ in range(max_passes):
        x = m.x
        cells = m.cells[m.alive_c]
        w, _info = weak_nodes(x, cells)
        w &= ~m.removed
        todo = np.flatnonzero(w)
        if not len(todo):
            break
        stats["passes"] += 1
        done = 0
        # process the weakest first (fewest cells, then smallest lumped volume)
        lump, cnt = lumped_volume(x, cells)
        order = todo[np.lexsort((lump[todo], cnt[todo]))]
        for u in order:
            if m.removed[u] or not m.inc[u]:
                continue
            best = None
            reasons = defaultdict(int)
            for v in m.candidates(u):
                if not m.link_ok(u, v):
                    reasons["link"] += 1
                    continue
                for t in (0.0, 0.5, 1.0):
                    # a vessel-end node slides only along an edge inside its own cap/lumen
                    # surfaces (same surface ids on both nodes), never off them
                    if (
                        t > 0
                        and (m.ends[v] or m.ends[u])
                        and not (m.ends[u] and m.node_sids(u) == m.node_sids(v))
                    ):
                        continue
                    ok, why, nm = m.collapse_report(u, v, dihedral_floor, t)
                    if not ok:
                        reasons[why] += 1
                        continue
                    # prefer the stationary merge unless a move gives a clearly better worst angle
                    if best is None or nm > best[0] + (0.5 if t > 0 else 0.0):
                        best = (nm, v, t)
            if best is None:
                stats["failed"][int(u)] = dict(reasons)
                continue
            m.collapse(u, best[1], best[2])
            stats["failed"].pop(int(u), None)
            stats["collapsed"] += 1
            done += 1
        log(f"weak-node pass {stats['passes']}: {len(todo)} weak, collapsed {done}")
        if done == 0:
            break
    return stats


# --------------------------------------------------------------------------------------
# fold smoothing (bounded node moves)
# --------------------------------------------------------------------------------------
def _star_scores(m: Mesh, v, pairs, positions):
    """Evaluate a node's candidate positions together, keeping the mesh unchanged."""
    count = len(positions)

    def moved_points(indices):
        points = m.x[indices]
        batch = np.broadcast_to(points, (count, *points.shape)).copy()
        batch[:, indices == v] = np.asarray(positions)[:, None, :]
        return batch.reshape(-1, 3)

    cells = m.cells[list(m.inc[v])]
    dm = np.full(count, 90.0)
    positive = np.ones(count, bool)
    if len(cells):
        packed = np.arange(count * cells.size).reshape(-1, 4)
        vol, _, dmin, _ = T.tet_quality(moved_points(cells), packed)
        dm = dmin.reshape(count, -1).min(1)
        positive = (vol.reshape(count, -1) > 1e-9).all(1)
    faces = m.tris[np.asarray(pairs)]
    packed = np.arange(count * faces.size).reshape(-1, 3)
    normals = _tri_normals(moved_points(faces), packed).reshape(count, -1, 2, 3)
    cosines = (normals[:, :, 0] * normals[:, :, 1]).sum(-1).min(1)
    return cosines, dm, positive


def smooth_folds(
    m: Mesh,
    cos_target: float = 0.2,
    dihedral_floor: float = 6.0,
    max_move_mm: float = 1.0,
    passes: int = 25,
    log=print,
) -> dict:
    """Move the nodes of folded surface pairs (cosine < ``cos_target``) so the worst adjacent
    cosine of their star rises without a cell inverting or the worst dihedral dropping below the
    floor (or below its own value, if that was lower). Node displacement from the start is
    capped."""
    x0 = m.x.copy()
    stats = {"moves": 0, "passes": 0}
    # Coordinates move, but the surface connectivity stays fixed for all passes.
    rows = np.flatnonzero(m.alive_t)
    pairs = rows[surface_pairs(m.tris[rows], m.ids[rows], m.closure[rows])]
    pon = defaultdict(list)
    for _ in range(passes):
        cs = fold_cosines(m.x, m.tris, pairs)
        bad = np.flatnonzero(cs < cos_target)
        if not len(bad):
            break
        stats["passes"] += 1
        if not pon:
            for a, b in pairs:
                for v in set(m.tris[a].tolist()) | set(m.tris[b].tolist()):
                    pon[v].append((a, b))
        nodes = np.unique(m.tris[pairs[bad].ravel()])
        moved = 0
        for v in nodes:
            if m.ends[v]:
                continue
            # surface neighbors through the rows containing v
            nb = set()
            for r in m.sinc[v]:
                if m.alive_t[r] and m.ids[r] in FOLD_SURFACES:
                    nb.update(int(w) for w in m.tris[r])
            nb.discard(v)
            if not nb:
                continue
            cen = m.x[sorted(nb)].mean(0)
            x_old = m.x[v].copy()
            nrm = _tri_normals(m.x, m.tris[[r for r in m.sinc[v] if m.alive_t[r]]]).mean(0)
            nrm /= np.linalg.norm(nrm) + 1e-30
            cands = [x_old + lam * (cen - x_old) for lam in (0.25, 0.5, 0.75, 1.0)]
            for d in (-0.6, -0.3, 0.3, 0.6):
                cands.append(x_old + d * nrm)
                cands.append(x_old + 0.5 * (cen - x_old) + d * nrm)
            valid = [xc for xc in cands if np.linalg.norm(xc - x0[v]) <= max_move_mm]
            if not valid:
                continue
            cosines, angles, positive = _star_scores(m, v, pon[v], [x_old, *valid])
            floor_dm = min(dihedral_floor, angles[0])
            best = 0
            # Keep the original greedy order and the 0.02 gain over the last accepted move.
            for i in range(1, len(cosines)):
                if (
                    positive[i]
                    and angles[i] >= floor_dm - 1e-9
                    and cosines[i] > cosines[best] + 0.02
                ):
                    best = i
            if best:
                m.x[v] = valid[best - 1]
                moved += 1
        stats["moves"] += moved
        if moved == 0:
            break
    log(f"fold smoothing: {stats['moves']} moves in {stats['passes']} passes")
    return stats


# --------------------------------------------------------------------------------------
# patch optimization of what the local operations leave
# --------------------------------------------------------------------------------------
def _defects(m: Mesh, cos_target):
    """Nodes of folded pairs (cosine < target) and of weak nodes."""
    rows = np.flatnonzero(m.alive_t)
    pairs = rows[surface_pairs(m.tris[rows], m.ids[rows], m.closure[rows])]
    cs = fold_cosines(m.x, m.tris, pairs)
    bad = pairs[cs < cos_target]
    fold_nodes = set(np.unique(m.tris[bad.ravel()]).tolist()) if len(bad) else set()
    cells = m.cells[m.alive_c]
    w, _ = weak_nodes(m.x, cells)
    return fold_nodes, set(np.flatnonzero(w & ~m.removed).tolist()), pairs


def _patch_objective(flat, m, free_idx, cells_p, prs, floor, cos_target, med, x0):
    """Smooth penalty of a free patch: dihedral margin, inversion, folded cosines, a lumped-volume
    floor on the free nodes and a small displacement term."""
    m.x[free_idx] = flat.reshape(-1, 3)
    vol, _q, dmin, _ = T.tet_quality(m.x, cells_p)
    pen = 4.0 * (np.maximum(floor + 2.0 - dmin, 0.0) ** 2).sum()
    pen += 1e6 * (np.maximum(1e-3 - vol, 0.0) ** 2).sum()
    if len(prs):
        cs = fold_cosines(m.x, m.tris, prs)
        pen += 100.0 * (np.maximum(cos_target + 0.1 - cs, 0.0) ** 2).sum()
    lump = np.zeros(len(m.x))
    for k in range(4):
        np.add.at(lump, cells_p[:, k], vol / 4.0)
    pen += 100.0 * (np.maximum(0.12 - lump[free_idx] / med, 0.0) ** 2).sum()
    pen += 0.05 * ((flat.reshape(-1, 3) - x0) ** 2).sum()
    return pen


def optimise_patches(
    m: Mesh,
    cos_target: float = 0.25,
    dihedral_floor: float = 6.0,
    max_move_mm: float = 1.5,
    rings: int = 1,
    log=print,
) -> dict:
    """Free the nodes around each remaining defect cluster (vessel-end nodes stay) and minimize a
    smooth penalty: folded cosines, dihedral margin, lumped-volume margin and displacement."""
    from scipy.optimize import minimize

    fold_nodes, weak_set, pairs = _defects(m, cos_target)
    seeds = fold_nodes | weak_set
    stats = {"clusters": 0, "improved": 0}
    if not seeds:
        return stats
    # clusters by 1-ring adjacency of the seeds
    nbr = {v: m.neighbours(v) for v in seeds}
    parent = {v: v for v in seeds}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for v in seeds:
        for w in nbr[v]:
            if w in parent:
                parent[find(v)] = find(w)
    groups = defaultdict(list)
    for v in seeds:
        groups[find(v)].append(v)
    x_start = m.x.copy()
    med = np.median(lumped_volume(m.x, m.cells[m.alive_c])[0][~m.removed])
    for g in groups.values():
        stats["clusters"] += 1
        free = set(g)
        for _ in range(rings):
            for v in list(free):
                free.update(m.neighbours(v))
        free = sorted(v for v in free if not m.removed[v])
        if not free:
            continue
        cset = sorted({ci for v in free for ci in m.inc[v]})
        cells_p = m.cells[cset]
        rows_p = sorted({r for v in free for r in m.sinc[v] if m.alive_t[r]})
        prs = np.asarray(
            [
                (a, b)
                for a, b in pairs
                if m.alive_t[a] and (a in rows_p or b in rows_p) and m.alive_t[b]
            ],
            int,
        ).reshape(-1, 2)
        free_idx = np.asarray(free)
        x0 = m.x[free_idx].copy()
        floor = min(dihedral_floor, 90.0)

        args = (m, free_idx, cells_p, prs, floor, cos_target, med, x0)
        before = _patch_objective(x0.ravel(), *args)
        lo = (x_start[free_idx] - max_move_mm).ravel()
        hi = (x_start[free_idx] + max_move_mm).ravel()
        res = minimize(
            _patch_objective,
            x0.ravel(),
            args=args,
            method="L-BFGS-B",
            bounds=list(zip(lo, hi, strict=True)),
            options={"maxiter": 60, "eps": 2e-3},
        )
        m.x[free_idx] = res.x.reshape(-1, 3)
        vol, _q, dmin, _ = T.tet_quality(m.x, cells_p)
        if res.fun < before - 1e-9 and (vol > 1e-9).all() and dmin.min() >= min(floor, 1e9) - 1e-9:
            stats["improved"] += 1
        else:
            m.x[free_idx] = x0
    log(f"patch optimisation: {stats['improved']}/{stats['clusters']} clusters improved")
    return stats


def clean(mesh: dict, dihedral_floor: float | None = None, log=print):
    """Clean a builder mesh dict (metres in ``nodes``). Returns (cleaned dict, report dict)."""
    x = mesh["nodes"] * 1e3
    cells = mesh["cells"].astype(np.int64)
    _v, _q, dmin, _ = T.tet_quality(x, cells)
    floor = float(dmin.min()) if dihedral_floor is None else dihedral_floor
    w0, info0 = weak_nodes(x, cells)
    tris, ids, clo = mesh["triangles"], mesh["surface_ids"], mesh["closure_copy"]
    pr0 = surface_pairs(tris, ids, clo)
    c0 = fold_cosines(x, tris, pr0)
    m = Mesh(x, cells, mesh["labels"], tris, ids, clo, mesh["vessel_end_nodes"])
    rec = {
        "dihedral_floor_deg": floor,
        "before": {
            **info0,
            "weak_le3_cells": int(((lumped_volume(x, cells)[1] <= 3) & w0).sum()),
            "fold_pairs_cos_lt_0": int((c0 < 0).sum()),
            "fold_pairs_cos_lt_0p2": int((c0 < 0.2).sum()),
            "fold_min_cos": float(c0.min()),
            "min_dihedral_deg": float(dmin.min()),
            "cells": len(cells),
            "nodes": len(x),
        },
    }
    rec["rounds"] = []
    for _rnd in range(4):
        r = {
            "weak": remove_weak_nodes(m, floor, log=log),
            "folds": smooth_folds(m, dihedral_floor=floor, log=log),
            "patches": optimise_patches(m, dihedral_floor=floor, log=log),
        }
        wk, _ = weak_nodes(m.x, m.cells[m.alive_c])
        wk &= ~m.removed
        fn, _ws, _pairs = _defects(m, 0.25)
        r["weak_left"], r["fold_nodes_left"] = int(wk.sum()), len(fn)
        rec["rounds"].append(r)
        if not wk.any() and not fn:
            break
    out = m.compact()
    x1 = out["nodes"]
    _v, _q, d1, _ = T.tet_quality(x1, out["cells"])
    _w1, info1 = weak_nodes(x1, out["cells"])
    pr1 = surface_pairs(out["triangles"], out["surface_ids"], out["closure_copy"])
    c1 = fold_cosines(x1, out["triangles"], pr1)
    rec["after"] = {
        **info1,
        "fold_pairs_cos_lt_0": int((c1 < 0).sum()),
        "fold_pairs_cos_lt_0p2": int((c1 < 0.2).sum()),
        "fold_min_cos": float(c1.min()),
        "min_dihedral_deg": float(d1.min()),
        "cells": len(out["cells"]),
        "nodes": len(x1),
        "removed_nodes": int(m.removed.sum()),
    }
    out["nodes"] = x1 * 1e-3
    return out, rec


# --------------------------------------------------------------------------------------
# quality guard of a morphed mesh
# --------------------------------------------------------------------------------------
def _clusters(seeds, neighbours):
    """Groups of ``seeds`` joined through ``neighbours(v)`` (union-find)."""
    parent = {v: v for v in seeds}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for v in seeds:
        for w in neighbours(v) & seeds:
            parent[find(v)] = find(w)
    groups = defaultdict(list)
    for v in seeds:
        groups[find(v)].append(v)
    return groups


class _PatchLumpedVolume:
    """Reusable free-node volume reduction in original corner and cell order."""

    def __init__(self, cells, free):
        local = np.searchsorted(free, cells)
        present = free[np.minimum(local, len(free) - 1)] == cells
        self.rows = [np.flatnonzero(present[:, corner]) for corner in range(4)]
        self.vertices = [local[rows, corner] for corner, rows in enumerate(self.rows)]
        self.quarter = np.empty(len(cells))
        self.values = np.empty(max(map(len, self.rows)))
        self.lump = np.empty(len(free))

    def deficit(self, volume, median, floor):
        self.lump.fill(0.0)
        np.divide(volume, 4.0, out=self.quarter)
        for rows, vertices in zip(self.rows, self.vertices, strict=True):
            values = self.values[: len(rows)]
            np.take(self.quarter, rows, out=values, mode="clip")
            np.add.at(self.lump, vertices, values)
        np.divide(self.lump, median, out=self.lump)
        np.subtract(floor, self.lump, out=self.lump)
        np.maximum(self.lump, 0.0, out=self.lump)
        np.square(self.lump, out=self.lump)
        return self.lump.sum()


GUARD_FINITE_DIFFERENCES = ("stars", "full", "batched")
"""How ``guard_quality`` evaluates the finite differences of its L-BFGS-B steps: ``stars`` (the
default; ``_guard_star``: only the tetrahedra incident to the perturbed node, SciPy 1.16 or later)
or ``full`` (SciPy's own serial differences of the full objective). The two are not bit-identical
(``_guard_star``); a recipe that reproduces hashes made by the full evaluation names ``full``.
``batched`` is the ``full`` evaluation computed in batches (bit for bit the same values; L-BFGS-B
gets the forward differences of all stars of a gradient from one vectorised evaluation,
``_guard_star.minimise_batched``) and also differentiates the clearance re-penalisation on stars,
which the other modes difference on the whole patch."""
_guard_mode = "stars"


def check_guard_finite_differences(mode):
    if mode not in GUARD_FINITE_DIFFERENCES:
        raise ValueError(
            f"guard_finite_differences {mode!r} is not one of {GUARD_FINITE_DIFFERENCES}"
        )
    return mode


@contextlib.contextmanager
def guard_finite_differences(mode):
    """Run the ``guard_quality`` calls inside in the finite-difference mode ``mode``."""
    global _guard_mode
    previous, _guard_mode = _guard_mode, check_guard_finite_differences(mode)
    try:
        yield
    finally:
        _guard_mode = previous


class _GuardPatch:
    """A private copy of just the cells read by one optimization."""

    def __init__(self, x, cells, free, origin, move, floors, median, lump_floor, mode):
        from . import _guard_star

        self.x, self.cells, self.free = x, cells, free
        self.reference = x[free]
        self.lo = (origin - move).ravel()
        self.hi = (origin + move).ravel()
        self.floors, self.median, self.lump_floor = floors, median, lump_floor
        self.lumping = _PatchLumpedVolume(cells, free)
        self.batched = mode == "batched"
        self.stars = None
        if self.batched or (mode == "stars" and _guard_star.supports_workers()):
            self.stars = _guard_star.GuardStar(
                x, cells, free, self.reference, *floors, median, lump_floor
            )

    def objective(self, flat):
        from . import _guard_star

        self.x[self.free] = flat.reshape(-1, 3)
        vol, q, d = repair_measures(self.x[self.cells])
        penalties = _guard_star.cell_penalties(q, d, vol, *self.floors)
        deficit = self.lumping.deficit(vol, self.median, self.lump_floor)
        displacement = (flat.reshape(-1, 3) - self.reference) ** 2
        value = _guard_star.objective(*penalties, deficit, displacement)
        if self.stars is not None:
            self.stars.cache(flat, penalties, self.lumping, displacement, value, q, d)
        return value

    def solve(self, wall=None):
        from functools import partial

        from scipy.optimize import minimize

        from . import _guard_star

        fun = self.objective
        if wall is not None:
            rows, point, normal, limit = wall

            def fun(flat):
                at = flat.reshape(-1, 3)[rows]
                gap = np.einsum("ij,ij->i", at - point, normal)
                return self.objective(flat) + 1e3 * (np.maximum(limit - gap, 0.0) ** 2).sum()

        start = self.reference.ravel()
        before = self.objective(start)
        if self.batched:
            res = _guard_star.minimise_batched(
                fun, start, self.lo, self.hi, self.stars, eps=2e-3, maxiter=60, clearance=wall
            )
        else:
            options = {"maxiter": 60, "eps": 2e-3}
            if self.stars is not None and wall is None:
                options["workers"] = partial(self.stars.evaluate, restore=fun)
            res = minimize(
                fun,
                start,
                method="L-BFGS-B",
                bounds=list(zip(self.lo, self.hi, strict=True)),
                options=options,
            )
        return before, res.fun, res.x.reshape(-1, 3)


def _proposals(patches, x, cells, x0, settings, pool):
    """Solve independent patches ahead, committing strictly in the original order.

    Each trial reads all four vertices of its cells and can move only free
    vertices. Snapshot its inputs after the last possible earlier writer.
    The caller checks crossings on the live mesh before advancing the iterator.
    """
    ready = defaultdict(list)
    last_write = np.full(len(x), -1, int)
    for i, (free, cs) in enumerate(patches):
        used, inverse = np.unique(cells[cs], return_inverse=True)
        first = max(i - 8, int(last_write[used].max()) + 1) if pool else i
        ready[first].append((i, used, inverse.reshape(-1, 4)))
        last_write[free] = i

    pending = {}
    for i, (free, cs) in enumerate(patches):
        for j, used, local_cells in ready.pop(i, ()):
            nodes = patches[j][0]
            patch = _GuardPatch(
                x[used], local_cells, np.searchsorted(used, nodes), x0[nodes], *settings
            )
            pending[j] = patch, pool.submit(patch.solve) if pool else None
        patch, future = pending.pop(i)
        yield free, cs, patch, future.result() if future else patch.solve()


def guard_quality(
    nodes_mm,
    cells,
    tris,
    ids,
    closure,
    ends,
    ratio_floor: float = 0.06,
    dihedral_floor: float = 7.0,
    max_move_mm: float = 1.5,
    rounds: int = 4,
    lump_floor: float = 0.07,
    log=print,
    keep_apart=None,
    pool=None,
):
    """Raise the worst cells of a morphed mesh (mean ratio below ``ratio_floor`` or minimum
    dihedral below ``dihedral_floor`` degrees) and the nodes whose lumped volume fell below
    ``lump_floor`` of the median (the weak-node limit is 0.05; the margin keeps the solver's
    node support) by moving the nodes of those cells and their
    neighbors within ``max_move_mm`` (L-BFGS-B on a smooth penalty with a small displacement
    term). Nodes of cell-less disks/caps and the vessel ends stay. Only improvements are kept; the
    result never has an inverted cell. With ``keep_apart`` (``morph_apart.BoundaryCrossings``) a
    patch move that makes the boundary surface cross itself is shortened (to 1/2, 1/4 of the
    step) until it adds no crossing, and dropped when even that does. Returns (nodes_mm, report)."""
    x0 = np.array(nodes_mm, float)
    x = x0.copy()
    n = len(x)
    fixed = repair_fixed_mask(n, cells, tris, ends)
    inc_order = np.argsort(cells.ravel(), kind="stable")
    ptr = np.searchsorted(cells.ravel()[inc_order], np.arange(n + 1))

    def star(v):
        return inc_order[ptr[v] : ptr[v + 1]] // 4

    def measures(xx, cc=cells):
        return repair_measures(xx[cc])

    _vol, q, dmin = measures(x)
    lump0, cnt0 = lumped_volume(x, cells)
    med = float(np.median(lump0[cnt0 > 0]))

    def weak_seeds(lump):
        return np.flatnonzero((cnt0 > 0) & ((lump < lump_floor * med) | (cnt0 <= 3)))

    weak = weak_seeds(lump0)

    rep = {
        "before": {
            "min_ratio": float(q.min()),
            "min_dihedral_deg": float(dmin.min()),
            "cells_below": int(((q < ratio_floor) | (dmin < dihedral_floor)).sum()),
            "nodes_below_lump_floor": len(weak),
        },
        "rounds": [],
    }

    def nbrs(v):
        return set(cells[star(v)].ravel().tolist()) - {v}

    for _ in range(rounds):
        bad = np.flatnonzero((q < ratio_floor) | (dmin < dihedral_floor))
        movable = weak[~fixed[weak]]
        if not len(bad) and not len(movable):
            break
        if keep_apart is not None:
            keep_apart.prepare(x)
        seeds = {int(v) for v in np.unique(np.concatenate([cells[bad].ravel(), movable]))}
        # clusters of seeds joined through shared edges; each is optimized on its own small patch
        groups = _clusters(seeds, nbrs)
        patches = []
        for g in groups.values():
            free = set(g)
            for v in g:
                free |= nbrs(v)
            free = np.asarray(sorted(v for v in free if not fixed[v]))
            if not len(free):
                continue
            cs = np.unique(np.concatenate([star(v) for v in free]))
            patches.append((free, cs))
        settings = max_move_mm, (ratio_floor, dihedral_floor), med, lump_floor, _guard_mode
        n_ok = 0
        for free, cs, patch, (before, value, moved) in _proposals(
            patches, x, cells, x0, settings, pool
        ):
            cp = cells[cs]
            x_ref = patch.reference
            q_old, d_old = q[cs], dmin[cs]
            if keep_apart is None:
                x[free] = moved
                vol2, q2, d2 = measures(x, cp)
                worse = (
                    (vol2 <= 0).any()
                    or q2.min() < min(q_old.min(), ratio_floor) - 1e-12
                    or d2.min() < min(d_old.min(), dihedral_floor) - 1e-9
                )
            else:
                x[free] = x_ref
                crossings_before = keep_apart.count(x, free)

                def settle(
                    moved,
                    cp=cp,
                    free=free,
                    x_ref=x_ref,
                    q_old=q_old,
                    d_old=d_old,
                    limit=crossings_before,
                ):
                    """First of the full, half and quarter step that adds no crossing."""
                    for scale in (1.0, 0.5, 0.25):
                        x[free] = moved if scale == 1.0 else x_ref + scale * (moved - x_ref)
                        if keep_apart.count(x, free) <= limit:
                            vol2, q2, d2 = measures(x, cp)
                            worse = (
                                (vol2 <= 0).any()
                                or q2.min() < min(q_old.min(), ratio_floor) - 1e-12
                                or d2.min() < min(d_old.min(), dihedral_floor) - 1e-9
                            )
                            return scale, worse, q2, d2, x[free].copy()
                    return None

                kept = settle(moved)
                if kept is None or kept[0] < 1.0:
                    rep["move_shortened"] = rep.get("move_shortened", 0) + 1
                    # the cells need more than the clear step: optimize again with the
                    # clearance of the surface nodes to the opposing faces as a penalty
                    x[free] = x_ref
                    wall = keep_apart.clearances(x, free)
                    if wall is not None:
                        _, _, retry = patch.solve(wall)
                        second = settle(retry)
                        if second is not None and (
                            kept is None
                            or kept[1]
                            or second[0] > kept[0]
                            or (second[0] == kept[0] and second[2].min() > kept[2].min())
                        ):
                            kept = second
                            rep["move_repenalised"] = rep.get("move_repenalised", 0) + 1
                    if kept is not None:
                        x[free] = kept[4]
                        value = patch.objective(kept[4].ravel())
                if kept is None:
                    worse = True
                    rep["move_dropped_for_crossing"] = rep.get("move_dropped_for_crossing", 0) + 1
                else:
                    _scale, worse, q2, d2, _pos = kept
            if value < before and not worse:
                q[cs], dmin[cs] = q2, d2
                n_ok += 1
            else:
                x[free] = x_ref
        rep["rounds"].append({"seeds": len(seeds), "clusters": len(patches), "improved": n_ok})
        if not n_ok:
            break
        weak = weak_seeds(lumped_volume(x, cells)[0])
    rep["after"] = {
        "min_ratio": float(q.min()),
        "min_dihedral_deg": float(dmin.min()),
        "cells_below": int(((q < ratio_floor) | (dmin < dihedral_floor)).sum()),
        "nodes_below_lump_floor": len(weak),
        "max_node_move_mm": float(np.linalg.norm(x - x0, axis=1).max()),
    }
    n0, n1 = rep["before"]["cells_below"], rep["after"]["cells_below"]
    w0, w1 = rep["before"]["nodes_below_lump_floor"], rep["after"]["nodes_below_lump_floor"]
    log(
        f"quality guard: {n0} -> {n1} cells below; {w0} -> {w1} nodes below the lumped-volume floor"
    )
    return x, rep


def restore_boundary_clearance(
    reference_mm, mesh, *, max_correction_mm=1.5, resolve_inherited=False
):
    """Undo newly introduced surface crossings with the contract-guarded local untangler.

    ``resolve_inherited``: the crossings the fit itself left (``reference_mm``) are untangled too
    (a crossing is a refusal of the geometry stage whoever made it), keeping the crossing-free
    result with the most crossings removed; the repair accepts it when it adds none."""
    from . import joint_remesh as J

    boundary, _ = J.boundary_faces(mesh["cells"])
    inherited = J.surface_self_intersections(reference_mm, boundary)
    before = J.surface_self_intersections(mesh["nodes"] * 1e3, boundary)
    new = np.setdiff1d(before, inherited)
    report = {
        "inherited_faces": inherited.tolist(),
        "proposed_faces": before.tolist(),
        "new_faces": new.tolist(),
        "remaining_faces": before.tolist(),
        "accepted": not len(new),
    }
    if not len(before if resolve_inherited else new):
        return mesh["nodes"], report

    # the crossing faces' own vertices first; when a crossing stays pinned, their neighbors too
    best = None
    for rings in (0, 1, 2) if resolve_inherited else (0, 1):
        trial, _ = J.untangle_boundary(
            mesh, max_displacement_mm=max_correction_mm, neighbour_rings=rings
        )
        remaining = J.surface_self_intersections(trial["nodes"] * 1e3, boundary)
        report["trial_faces"] = remaining.tolist()
        report["neighbour_rings"] = rings
        if len(np.setdiff1d(remaining, inherited)):
            continue
        if best is None or len(remaining) < len(best[1]):
            best = (trial, remaining, rings)
        if not resolve_inherited or not len(remaining):
            break
    if best is None or (resolve_inherited and len(best[1]) >= len(before)):
        return mesh["nodes"], report
    trial, remaining, report["neighbour_rings"] = best
    correction_mm = 1e3 * np.linalg.norm(trial["nodes"] - mesh["nodes"], axis=1)
    report.update(
        accepted=True,
        remaining_faces=remaining.tolist(),
        moved_nodes=int(np.count_nonzero(correction_mm)),
        maximum_correction_mm=float(correction_mm.max()),
    )
    return trial["nodes"], report


def resolve_overlaps(
    nodes_mm,
    cells,
    tris,
    ids,
    closure,
    ends,
    dihedral_floor: float = 7.0,
    max_move_mm: float = 2.0,
    iterations: int = 40,
    margin_mm: float = 0.05,
    log=print,
    *,
    tracker=None,
):
    """Push apart tetrahedra that interpenetrate without sharing a vertex.

    Each overlapping pair is separated along its axis of least penetration (half of the depth plus
    a margin on each side, spread over the cell's nodes); the nodes of the vessel ends and of the
    cell-less disks and caps stay. A node whose move would push an incident cell below the
    dihedral floor (or below its own earlier minimum) or invert it is put back. Total displacement
    is capped at ``max_move_mm``. Returns (nodes_mm, report)."""
    from . import morph_audit as AU
    from . import tetmesh as T

    x0 = np.array(nodes_mm, float)
    x = x0.copy()
    cells = np.asarray(cells, np.int64)
    fixed = np.zeros(len(x), bool)
    fixed[np.asarray(ends, np.int64)] = True
    incident = None
    floor_cell = None
    first = None
    if tracker is None:
        tracker = AU.OverlapTracker(cells)
    elif not np.array_equal(tracker.cells, cells):
        raise ValueError("Overlap tracker requires the same cells")
    it = 0
    for _it in range(iterations):
        it = _it
        pairs = tracker.pairs(x)
        if first is None:
            first = len(pairs)
        if not len(pairs):
            break
        if incident is None:  # built only when there is something to resolve
            probe = Mesh(x, cells, np.zeros(len(cells), int), tris, ids, closure, ends)
            for r in probe.cellless_rows:
                fixed[tris[r]] = True
            incident = [[] for _ in range(len(x))]
            for k in range(4):
                for ci, n in enumerate(cells[:, k]):
                    incident[n].append(ci)
            _v, _q, d_start, _ = T.tet_quality(x, cells)
            floor_cell = np.minimum(d_start, dihedral_floor)
        pa, pb = x[cells[pairs[:, 0]]], x[cells[pairs[:, 1]]]
        _hit, depth, axis = AU._tet_overlap(pa, pb, 1e-3, penetration=True)
        push = (0.5 * depth + margin_mm)[:, None] * axis  # displacement of B; A gets the negative
        disp = np.zeros_like(x)
        cnt = np.zeros(len(x))
        for side, sgn in ((0, -1.0), (1, 1.0)):
            for k in range(4):
                np.add.at(disp, cells[pairs[:, side], k], sgn * push)
                np.add.at(cnt, cells[pairs[:, side], k], 1.0)
        move = np.flatnonzero((cnt > 0) & ~fixed)
        disp[move] /= cnt[move, None]
        trial = x.copy()
        trial[move] += 0.7 * disp[move]
        over = np.linalg.norm(trial - x0, axis=1) > max_move_mm
        trial[over] = x[over]
        # put back nodes that would degrade a cell
        changed = np.flatnonzero(np.linalg.norm(trial - x, axis=1) > 0)
        for _ in range(3):
            cs = np.unique(np.concatenate([incident[n] for n in changed])) if len(changed) else []
            if not len(cs):
                break
            vol, _q, dmin, _ = T.tet_quality(trial, cells[cs])
            bad = cs[(vol <= 0) | (dmin < floor_cell[cs])]
            if not len(bad):
                break
            badn = np.unique(cells[bad])
            badn = badn[np.isin(badn, changed)]
            trial[badn] = x[badn]
            changed = np.setdiff1d(changed, badn)
        x = trial
    else:
        # A final move (or zero iterations) still needs a measurement.
        pairs = tracker.pairs(x)
    rep = {
        "pairs_before": int(first or 0),
        "pairs_after": len(pairs),
        "iterations": it + 1,
        "max_node_move_mm": float(np.linalg.norm(x - x0, axis=1).max()),
    }
    log(f"resolve_overlaps: {rep}")
    return x, rep
