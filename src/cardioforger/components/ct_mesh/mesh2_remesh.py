"""Isotropic remeshing of a closed triangle surface with feature loops (helper of ``surface2``).

Botsch-Kobbelt remeshing (split long, collapse short, flip towards valence 6, tangential
relaxation) on an oriented closed triangle mesh whose vertices are reprojected onto a smooth
constraint after every change. Three vertex kinds:

* ``FREE``   - on the implicit surface ``f = 0``;
* ``LOOP``   - on a feature loop: ``f = 0`` and a plane (the vertex slides along the loop);
* ``PLANAR`` - interior vertex of a planar face (stays in its plane).

Edges of a feature loop are constrained: they are never flipped, only split or collapsed
along the loop. Nothing here is random; the order of every operation is fixed by the input.
"""

from __future__ import annotations

import numpy as np
import scipy.ndimage as ndi

FREE, LOOP, PLANAR = 0, 1, 2


class GridField:
    """Cubic-spline value and linearly interpolated gradient of a gridded field (mm)."""

    def __init__(self, field, h: float, pad: int = 0, origin_index=(0, 0, 0)):
        self.h = h
        self.pad = pad
        self.off = np.asarray(origin_index, float)  # index of the first sample in the padded grid
        self.coef = ndi.spline_filter(field.astype(np.float64), order=3)
        self.grad = [g.astype(np.float32) for g in np.gradient(field, h)]
        self.shape = np.asarray(field.shape)

    def _idx(self, x):
        return (np.asarray(x) / self.h + self.pad - self.off).T

    def inside(self, x, margin=2.0):
        i = self._idx(x).T
        return np.all((i >= margin) & (i <= self.shape - 1 - margin), axis=1)

    def value(self, x):
        return ndi.map_coordinates(
            self.coef, self._idx(x), order=3, prefilter=False, mode="nearest"
        )

    def gradient(self, x):
        idx = self._idx(x)
        return np.stack(
            [ndi.map_coordinates(c, idx, order=1, mode="nearest") for c in self.grad], 1
        ).astype(np.float64)


class Projector:
    """Closest-point style projection onto ``f = 0``, ``f = 0`` and a plane, or a plane.

    ``field`` has ``value(x)`` and ``gradient(x)`` (mm)."""

    def __init__(self, field, planes: np.ndarray):
        self.field = field
        self.planes = np.asarray(planes, float).reshape(-1, 4)  # n (unit), d: n.x = d
        self.clamps: list = []  # (center, unit normal, radius): free vertices stay behind the plane
        self.clamp_eps = 0.1

    def value(self, x):
        return self.field.value(x)

    def gradient(self, x):
        return self.field.gradient(x)

    def normal(self, x):
        g = self.gradient(x)
        return g / (np.linalg.norm(g, axis=1, keepdims=True) + 1e-12)

    max_step = 0.3
    # a projected vertex never moves farther than this (thin sheets: no hop to the far side)
    max_total = 0.7

    def _limit(self, step):
        """Newton steps are capped (flat or kinked field: the raw step is unreliable)."""
        n = np.linalg.norm(step, axis=1, keepdims=True)
        return step * np.minimum(1.0, self.max_step / np.maximum(n, 1e-12))

    def project(self, x, kind, plane, iterations=4):
        """Project points of the given kinds (and plane ids) onto their constraints."""
        x = np.array(x, float, copy=True)
        x0 = x.copy()
        kind = np.asarray(kind)
        plane = np.asarray(plane)
        # planar vertices: orthogonal projection into the plane
        sel = np.flatnonzero(kind == PLANAR)
        if len(sel):
            pl = self.planes[plane[sel]]
            x[sel] -= ((x[sel] * pl[:, :3]).sum(1) - pl[:, 3])[:, None] * pl[:, :3]
        free = np.flatnonzero(kind == FREE)
        loop = np.flatnonzero(kind == LOOP)
        for _ in range(iterations):
            if len(free):
                f = self.value(x[free])
                g = self.gradient(x[free])
                x[free] -= self._limit((f / (np.einsum("ij,ij->i", g, g) + 1e-12))[:, None] * g)
            if len(loop):
                pl = self.planes[plane[loop]]
                n = pl[:, :3]
                x[loop] -= ((x[loop] * n).sum(1) - pl[:, 3])[:, None] * n
                f = self.value(x[loop])
                g = self.gradient(x[loop])
                g = g - (g * n).sum(1)[:, None] * n  # in-plane gradient
                x[loop] -= self._limit((f / (np.einsum("ij,ij->i", g, g) + 1e-12))[:, None] * g)
        if len(free) or len(loop):
            mv = np.linalg.norm(x - x0, axis=1)
            far = np.flatnonzero((mv > self.max_total) & (kind != PLANAR))
            if len(far):
                x[far] = x0[far] + (x[far] - x0[far]) * (self.max_total / mv[far])[:, None]
        if len(loop):  # last: loop vertices stay exactly on their plane
            pl = self.planes[plane[loop]]
            x[loop] -= ((x[loop] * pl[:, :3]).sum(1) - pl[:, 3])[:, None] * pl[:, :3]
        for c, n, r in self.clamps:
            rel = x[free] - c
            s_ = rel @ n
            lat = np.linalg.norm(rel - s_[:, None] * n, axis=1)
            over = (lat < r) & (s_ > -self.clamp_eps)
            x[free[over]] -= ((s_[over] + self.clamp_eps)[:, None]) * n
        return x


class Remesher:
    def __init__(self, X, T, kind, plane, cedges, projector: Projector, L: float):
        X = np.asarray(X, float)
        self.X = np.vstack([X, np.zeros((max(1000, len(X)), 3))])
        self.nv = len(X)
        self.kind = np.concatenate(
            [np.asarray(kind, np.int8), np.zeros(len(self.X) - len(X), np.int8)]
        )
        self.plane = np.concatenate(
            [np.asarray(plane, np.int32), np.full(len(self.X) - len(X), -1, np.int32)]
        )
        self.alive = np.zeros(len(self.X), bool)
        self.alive[: self.nv] = True
        self.T = [list(map(int, t)) for t in np.asarray(T)]
        self.vt = [set() for _ in range(self.nv)]
        for i, t in enumerate(self.T):
            for v in t:
                self.vt[v].add(i)
        self.cadj: dict[int, set] = {}
        for a, b in cedges:
            self.cadj.setdefault(int(a), set()).add(int(b))
            self.cadj.setdefault(int(b), set()).add(int(a))
        self.proj = projector
        self.L = L
        self.stats = {"split": 0, "collapse": 0, "flip": 0}
        self.why = {}

    # ------------------------------------------------------------------ helpers
    def _grow(self):
        n = len(self.X)
        self.X = np.vstack([self.X, np.zeros((n, 3))])
        self.kind = np.concatenate([self.kind, np.zeros(n, np.int8)])
        self.plane = np.concatenate([self.plane, np.full(n, -1, np.int32)])
        self.alive = np.concatenate([self.alive, np.zeros(n, bool)])

    def _new_vertex(self, pos, kind, plane):
        if self.nv >= len(self.X):
            self._grow()
        v = self.nv
        self.nv += 1
        self.X[v] = pos
        self.kind[v] = kind
        self.plane[v] = plane
        self.alive[v] = True
        self.vt.append(set())
        return v

    def _nbrs(self, v):
        s = set()
        for t in self.vt[v]:
            s.update(self.T[t])
        s.discard(v)
        return s

    def _third(self, t, a, b):
        for v in self.T[t]:
            if v != a and v != b:
                return v
        return -1

    def _rot(self, t, a, b):
        """Cyclic rotation of triangle t as (u, v, w) with (u, v) the directed edge {a, b}."""
        tri = self.T[t]
        for k in range(3):
            u, v, w = tri[k], tri[(k + 1) % 3], tri[(k + 2) % 3]
            if (u == a and v == b) or (u == b and v == a):
                return u, v, w
        raise KeyError

    def _normal(self, i, j, k):
        X = self.X
        n = np.cross(X[j] - X[i], X[k] - X[i])
        return n

    # ------------------------------------------------------------------ operations
    def split(self, a, b):
        tt = list(self.vt[a] & self.vt[b])
        if not tt:
            return False
        loop = b in self.cadj.get(a, ())
        if loop:
            pos = self.proj.project((0.5 * (self.X[a] + self.X[b]))[None], [LOOP], [self.plane[a]])[
                0
            ]
            kind, pl = LOOP, self.plane[a]
        elif self.kind[a] == PLANAR and self.kind[b] == PLANAR:
            pos = 0.5 * (self.X[a] + self.X[b])
            kind, pl = PLANAR, self.plane[a]
        else:
            mid = 0.5 * (self.X[a] + self.X[b])
            if self.kind[a] == PLANAR or self.kind[b] == PLANAR:
                # chord between a loop vertex and a planar vertex or two loop vertices of a
                # planar face: stays in the plane
                pl = self.plane[a] if self.kind[a] != FREE else self.plane[b]
                if self.kind[a] == LOOP and self.kind[b] == LOOP:
                    pl = self.plane[a]
                pos = self.proj.project(mid[None], [PLANAR], [pl])[0]
                kind = PLANAR
            elif self.kind[a] == LOOP and self.kind[b] == LOOP and self._planar_chord(a, b, tt):
                pl = self.plane[a]
                pos = self.proj.project(mid[None], [PLANAR], [pl])[0]
                kind = PLANAR
            else:
                pos = self.proj.project(mid[None], [FREE], [-1])[0]
                kind, pl = FREE, -1
        m = self._new_vertex(pos, kind, pl)
        for t in tt:
            u, v, w = self._rot(t, a, b)
            self.T[t] = [u, m, w]
            self.vt[v].discard(t)
            self.vt[m].add(t)
            n = len(self.T)
            self.T.append([m, v, w])
            self.vt[m].add(n)
            self.vt[v].add(n)
            self.vt[w].add(n)
        if loop:
            self.cadj[a].discard(b)
            self.cadj[b].discard(a)
            for o in (a, b):
                self.cadj[o].add(m)
            self.cadj[m] = {a, b}
        self.stats["split"] += 1
        return True

    def _planar_chord(self, a, b, tt):
        """A chord of a planar face: both triangles lie in the plane of the loop vertices."""
        if self.plane[a] != self.plane[b] or self.plane[a] < 0:
            return False
        n = self.proj.planes[self.plane[a], :3]
        for t in tt:
            tri = self.T[t]
            nn = np.cross(self.X[tri[1]] - self.X[tri[0]], self.X[tri[2]] - self.X[tri[0]])
            nn = nn / (np.linalg.norm(nn) + 1e-300)
            if abs(nn @ n) < 0.999:
                return False
        return True

    def collapse(self, a, b, lmax, force=False):
        """Merge a into b (a disappears). Returns True when done."""
        tt = self.vt[a] & self.vt[b]
        if len(tt) != 2:
            return self._why("tt")
        ka, kb = self.kind[a], self.kind[b]
        constrained = b in self.cadj.get(a, ())
        # the survivor must carry the stronger constraint
        if ka == LOOP and kb != LOOP:
            return self._why("loopsurv")
        if ka == LOOP and kb == LOOP and not constrained:
            return self._why("chord")
        if ka == PLANAR and kb == FREE:
            return self._why("kind")
        if constrained and self.loop_len.get(self.loop_of.get(a, -1), 99) <= 6:
            return self._why("looplen")
        # link condition
        opp = {self._third(t, a, b) for t in tt}
        if (self._nbrs(a) & self._nbrs(b)) != opp:
            return self._why("link")
        if kb == LOOP and ka == LOOP:
            pos = self.proj.project((0.5 * (self.X[a] + self.X[b]))[None], [LOOP], [self.plane[b]])[
                0
            ]
        elif kb == FREE:
            pos = self.proj.project((0.5 * (self.X[a] + self.X[b]))[None], [FREE], [-1])[0]
        else:
            pos = self.X[b].copy()
        # geometric validity of every triangle around a and b after the move
        olds, news, cens = [], [], []
        for t in (self.vt[a] | self.vt[b]) - tt:
            tri = self.T[t]
            old = self._normal(*tri)
            new_tri = [b if v == a else v for v in tri]
            pts = [pos if v == b else self.X[v] for v in new_tri]
            olds.append(old)
            news.append(np.cross(pts[1] - pts[0], pts[2] - pts[0]))
            cens.append((pts[0] + pts[1] + pts[2]) / 3.0)
            for v in new_tri:
                if v != b and np.linalg.norm(self.X[v] - pos) > lmax:
                    return self._why("lmax")
        if olds and not force:
            olds, news, cens = np.array(olds), np.array(news), np.array(cens)
            no, nn = np.linalg.norm(olds, axis=1), np.linalg.norm(news, axis=1)
            solid = no > 2e-3  # a degenerate triangle has no usable normal
            if (nn[solid] < 1e-9).any():
                return self._why("degen")
            if ((olds[solid] * news[solid]).sum(1) / (no[solid] * nn[solid]) < 0.4).any():
                return self._why("flipnormal")
            good = nn > 2e-3
            if (((news[good] * self.proj.normal(cens[good])).sum(1) / nn[good]) < 0.2).any():
                return self._why("surfnormal")
        # apply
        self.X[b] = pos
        for t in list(tt):
            for v in self.T[t]:
                self.vt[v].discard(t)
            self.T[t] = None
        for t in list(self.vt[a]):
            self.T[t] = [b if v == a else v for v in self.T[t]]
            self.vt[b].add(t)
        self.vt[a] = set()
        self.alive[a] = False
        if constrained:
            lid = self.loop_of.get(a, -1)
            if lid >= 0:
                self.loop_len[lid] -= 1
            self.cadj[a].discard(b)
            self.cadj[b].discard(a)
        for o in self.cadj.pop(a, set()):
            self.cadj[o].discard(a)
            self.cadj[o].add(b)
            self.cadj.setdefault(b, set()).add(o)
        self.stats["collapse"] += 1
        return True

    def _why(self, reason):
        self.why[reason] = self.why.get(reason, 0) + 1
        return False

    def valence(self, v):
        return len(self._nbrs(v))

    def flip(self, a, b, force=False):
        tt = list(self.vt[a] & self.vt[b])
        if len(tt) != 2:
            return False
        if b in self.cadj.get(a, ()):
            return False
        c = self._third(tt[0], a, b)
        d = self._third(tt[1], a, b)
        if c == d or d in self._nbrs(c):
            return False
        # flipping must not unlink a loop vertex from its constraint: skip loop-loop chords
        va, vb, vc, vd = (len(self.vt[v]) for v in (a, b, c, d))
        tgt = {v: 6 for v in (a, b, c, d)}
        for v in (a, b, c, d):
            if self.kind[v] == LOOP:
                tgt[v] = 6
        before = (va - tgt[a]) ** 2 + (vb - tgt[b]) ** 2 + (vc - tgt[c]) ** 2 + (vd - tgt[d]) ** 2
        after = (
            (va - 1 - tgt[a]) ** 2
            + (vb - 1 - tgt[b]) ** 2
            + (vc + 1 - tgt[c]) ** 2
            + (vd + 1 - tgt[d]) ** 2
        )
        if not force and after >= before:
            return False
        if min(va, vb) <= 3:
            return False
        # tt[0] = (u, v, w) holds the directed edge {a, b}; tt[1] = (v, u, d) holds it reversed
        u, v, w = self._rot(tt[0], a, b)
        n0 = self._normal(u, v, w)
        n1 = self._normal(v, u, d)
        nn0 = self._normal(w, u, d)
        nn1 = self._normal(w, d, v)
        if np.linalg.norm(nn0) < 1e-9 or np.linalg.norm(nn1) < 1e-9:
            return False
        if not force:
            for nn, no in ((nn0, n0), (nn1, n0), (nn0, n1), (nn1, n1)):
                ln, lo = np.linalg.norm(nn), np.linalg.norm(no)
                if (nn @ no) / (ln * lo + 1e-300) < 0.5:
                    return False
        if (nn0 @ nn1) / (np.linalg.norm(nn0) * np.linalg.norm(nn1)) < (0.5 if force else 0.8):
            return False
        cens = np.array(
            [(self.X[w] + self.X[u] + self.X[d]) / 3, (self.X[w] + self.X[d] + self.X[v]) / 3]
        )
        sn = self.proj.normal(cens)
        if (nn0 @ sn[0]) < 0.3 * np.linalg.norm(nn0) or (nn1 @ sn[1]) < 0.3 * np.linalg.norm(nn1):
            return False
        self.T[tt[0]] = [w, u, d]
        self.T[tt[1]] = [w, d, v]
        self.vt[v].discard(tt[0])
        self.vt[u].discard(tt[1])
        self.vt[d].add(tt[0])
        self.vt[w].add(tt[1])
        self.stats["flip"] += 1
        return True

    # ------------------------------------------------------------------ passes
    def _edges(self):
        edges = set()
        for t in self.T:
            if t is None:
                continue
            for k in range(3):
                a, b = t[k], t[(k + 1) % 3]
                edges.add((a, b) if a < b else (b, a))
        return edges

    def _compute_loops(self):
        """Loop ids of the loop vertices (connected components of the constrained edges)."""
        self.loop_of = {}
        self.loop_len = {}
        adj = {a: list(bs) for a, bs in self.cadj.items() if bs}
        lid = 0
        for s in adj:
            if s in self.loop_of:
                continue
            stack = [s]
            self.loop_of[s] = lid
            n = 0
            while stack:
                v = stack.pop()
                n += 1
                for w in adj[v]:
                    if w not in self.loop_of:
                        self.loop_of[w] = lid
                        stack.append(w)
            self.loop_len[lid] = n
            lid += 1

    def split_long(self, lmax):
        edges = self._edges()
        order = sorted(edges, key=lambda e: -np.linalg.norm(self.X[e[0]] - self.X[e[1]]))
        n = 0
        for a, b in order:
            if not (self.alive[a] and self.alive[b]) or not (self.vt[a] & self.vt[b]):
                continue
            if np.linalg.norm(self.X[a] - self.X[b]) <= lmax:
                continue
            if self.split(a, b):
                n += 1
        return n

    def collapse_short(self, lmin, lmax):
        edges = self._edges()
        order = sorted(edges, key=lambda e: np.linalg.norm(self.X[e[0]] - self.X[e[1]]))
        n = 0
        for a, b in order:
            if not (self.alive[a] and self.alive[b]) or not (self.vt[a] & self.vt[b]):
                continue
            if np.linalg.norm(self.X[a] - self.X[b]) >= lmin:
                continue
            if self.collapse(a, b, lmax) or self.collapse(b, a, lmax):
                n += 1
        return n

    def fix_degenerate(self, max_angle=160.0):
        """Flip the long edge of needle/cap triangles (or collapse the short one) until none."""
        fixed = 0
        for _ in range(4):
            bad = []
            for ti, t in enumerate(self.T):
                if t is None:
                    continue
                p = self.X[list(t)]
                for k in range(3):
                    o, q, r = p[k], p[(k + 1) % 3], p[(k + 2) % 3]
                    u, v = q - o, r - o
                    c = (u @ v) / (np.linalg.norm(u) * np.linalg.norm(v) + 1e-300)
                    if c < np.cos(np.radians(max_angle)):
                        bad.append((ti, t[(k + 1) % 3], t[(k + 2) % 3], t[k]))
                        break
            if not bad:
                break
            n = 0
            for ti, a, b, apex in bad:
                t = self.T[ti]
                if t is None or not (a in t and b in t and apex in t):
                    continue
                if self.flip(a, b, force=True):
                    n += 1
                    continue
                # collapse the shorter side edge onto the apex
                for x, y in sorted(
                    ((apex, a), (apex, b)),
                    key=lambda e: np.linalg.norm(self.X[e[0]] - self.X[e[1]]),
                ):
                    if not (self.alive[x] and self.alive[y] and (self.vt[x] & self.vt[y])):
                        continue
                    if self.collapse(x, y, 1e9, force=True) or self.collapse(y, x, 1e9, force=True):
                        n += 1
                        break
            fixed += n
            if not n:
                break
        return fixed

    def weld(self, thr):
        """Collapse the edges shorter than ``thr`` regardless of the shape of their triangles."""
        n = 0
        edges = self._edges()
        order = sorted(edges, key=lambda e: np.linalg.norm(self.X[e[0]] - self.X[e[1]]))
        for a, b in order:
            if not (self.alive[a] and self.alive[b]) or not (self.vt[a] & self.vt[b]):
                continue
            if np.linalg.norm(self.X[a] - self.X[b]) >= thr:
                break
            if self.collapse(a, b, 1e9, force=True) or self.collapse(b, a, 1e9, force=True):
                n += 1
        return n

    def flip_pass(self):
        n = 0
        for a, b in sorted(self._edges()):
            if self.alive[a] and self.alive[b] and (self.vt[a] & self.vt[b]) and self.flip(a, b):
                n += 1
        return n

    def compact(self):
        """(X, T, kind, plane, cedges) with dead vertices and triangles removed."""
        tris = [t for t in self.T if t is not None]
        used = np.zeros(self.nv, bool)
        T = np.asarray(tris, np.int64)
        used[T.ravel()] = True
        remap = np.cumsum(used) - 1
        ce = [(remap[a], remap[b]) for a, bs in self.cadj.items() for b in bs if a < b and used[a]]
        return (
            self.X[: self.nv][used].copy(),
            remap[T],
            self.kind[: self.nv][used].copy(),
            self.plane[: self.nv][used].copy(),
            ce,
        )

    def relax(self, iterations=3, lam=0.7):
        """Tangential relaxation of every vertex towards the centroid of its neighbors."""
        X, T, kind, plane, ce = self.compact()
        n = len(X)
        for _ in range(iterations):
            nbr_sum = np.zeros((n, 3))
            cnt = np.zeros(n)
            e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
            e = np.concatenate([e, e[:, ::-1]])
            e = np.unique(e, axis=0)
            np.add.at(nbr_sum, e[:, 0], X[e[:, 1]])
            np.add.at(cnt, e[:, 0], 1.0)
            q = nbr_sum / np.maximum(cnt, 1)[:, None]
            # loop vertices move along the loop: centroid of the two loop neighbors
            if ce:
                ce_arr = np.asarray(ce)
                ls = np.zeros((n, 3))
                lc = np.zeros(n)
                for i, j in ((0, 1), (1, 0)):
                    np.add.at(ls, ce_arr[:, i], X[ce_arr[:, j]])
                    np.add.at(lc, ce_arr[:, i], 1.0)
                has = lc > 0
                q[has] = ls[has] / lc[has, None]
            # surface normals at the vertices (area weighted)
            fn = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
            vn = np.zeros((n, 3))
            for k in range(3):
                np.add.at(vn, T[:, k], fn)
            vn /= np.linalg.norm(vn, axis=1, keepdims=True) + 1e-300
            d = q - X
            free = kind == FREE
            d[free] -= (d[free] * vn[free]).sum(1)[:, None] * vn[free]
            Xn = X + lam * d
            Xn = self.proj.project(Xn, kind, plane)
            # reject moves that flip a triangle
            fn2 = np.cross(Xn[T[:, 1]] - Xn[T[:, 0]], Xn[T[:, 2]] - Xn[T[:, 0]])
            bad_t = (fn2 * fn).sum(1) <= 0.1 * (fn * fn).sum(1)
            if bad_t.any():
                bad_v = np.unique(T[bad_t].ravel())
                Xn[bad_v] = X[bad_v]
            X = Xn
        # write back
        # rebuild internal structures from the compacted arrays
        why, stats = self.why, self.stats
        self.__init__(X, T, kind, plane, ce, self.proj, self.L)
        self.why, self.stats = why, stats
        self._compute_loops()


def remesh(X, T, kind, plane, cedges, projector, L, iterations=8, log=None, relax_final=8):
    rm = Remesher(X, T, kind, plane, cedges, projector, L)
    rm._compute_loops()
    nw = rm.weld(0.06 * L)
    if log:
        log(f"welded {nw} edges shorter than {0.06 * L:.2f} mm {rm.why}")
    rm.why = {}
    lo, hi = 0.8 * L, 4.0 / 3.0 * L
    for it in range(iterations):
        ns = rm.split_long(hi)
        nc = rm.collapse_short(lo, hi)
        nf = rm.flip_pass()
        nd = rm.fix_degenerate(165.0)
        rm.relax(2)
        if log:
            log(f"{rm.why}")
            rm.why = {}
            log(
                f"remesh it {it}: split {ns} collapse {nc} flip {nf} degenerate {nd}"
                f" verts {int(rm.alive.sum())}"
            )
        if ns + nc < 20 and it >= 2:
            break
    for _ in range(3):
        nf = rm.flip_pass()
        rm.relax(max(2, relax_final // 3))
        if nf == 0:
            break
    nd = rm.fix_degenerate(150.0)
    nw = rm.weld(0.3 * L)
    rm.relax(2)
    nd += rm.fix_degenerate(150.0)
    if log:
        log(f"final: degenerate fixes {nd}, welds {nw}")
    return rm.compact()
