"""Second surface builder: smooth implicit tissue field -> feature-preserving isotropic surface.

Replaces the voxel iso-surface of ``tetmesh.py``. The tissue image of ``walls.TissueModel`` is
turned into a smooth signed distance field (thin flanges and slits removed first), vessel cuts
are made as exact planes of regularized round tubes (the cross-section two millimetres before
the cut is swept to the plane), valve orifices are cut by their fitted planes, and the closed
surface is remeshed to a uniform edge length with the cut rims and orifice rims as constrained
curves (``mesh2_remesh``). Nothing is random.

Coordinates are the working-grid millimetres of the tissue model (``index * h``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import scipy.ndimage as ndi
import scipy.sparse.csgraph  # noqa: F401
from scipy import sparse

from . import walls as W
from .mesh2_remesh import FREE, LOOP, GridField, Projector, remesh
from .tetmesh import contour, signed_distance


@dataclass
class SurfaceParams2:
    edge_mm: float = 2.4  # surface edge length
    lattice_mm: float = 0.9  # sampling of the starting iso-surface
    sigma_voxels: float = 1.2  # smoothing of the signed distance (band limit)
    open_mm: float = 0.9  # tissue features thinner than 2x this are removed
    close_mm: float = 0.9  # gaps narrower than 2x this are filled
    stub_wall_mm: float = 2.5  # wall thickness of the synthetic tube at a cut
    stub_wall_min_mm: float = 2.5  # thinnest stub wall where two vessels leave little room
    stub_gap_mm: float = 2.5  # neighboring tissue is cleared this far around a stub
    stub_depth_mm: float = 3.0  # the tube starts this far before the plane (blends into the wall)
    stub_beyond_mm: float = 1.5  # the tube runs this far beyond the plane; the plane slices it off
    orifice_window_mm: float = 2.0  # half width (about the channel wall) of the orifice slice
    remesh_iterations: int = 8
    pad_voxels: int = 8

    def as_dict(self):
        return asdict(self)


class SurfaceFailure(RuntimeError):
    """A named failure of the surface construction (``code``), with the evidence in ``info``."""

    def __init__(self, code: str, message: str, info: dict | None = None):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.info = info or {}


# --------------------------------------------------------------------------------------
# field
# --------------------------------------------------------------------------------------


def _ball_open_close(mask: np.ndarray, h: float, open_mm: float, close_mm: float):
    """Opening then closing of ``mask`` with balls (distance-transform implementation)."""
    out = mask
    if open_mm > 0:
        core = ndi.distance_transform_edt(out, sampling=h) > open_mm
        out = ndi.distance_transform_edt(~core, sampling=h) <= open_mm
        out &= mask
    if close_mm > 0:
        grown = ndi.distance_transform_edt(~out, sampling=h) <= close_mm
        back = ndi.distance_transform_edt(grown, sampling=h) > close_mm
        out = out | (grown & back)
    return out


# --------------------------------------------------------------------------------------
# cut planes
# --------------------------------------------------------------------------------------


@dataclass
class Cut:
    index: int
    name: str
    chamber: int  # blood chamber of the lumen (W.CH_*), 0 if unknown
    centre: np.ndarray  # lumen center on the cut plane (mm)
    normal: np.ndarray  # outward (the part beyond the plane is removed)
    radius: float  # area-equivalent lumen radius at the section
    plane: int  # index into the plane table
    dl: np.ndarray | None = None  # 2D signed distance to the lumen section (outside positive)
    reach: float = 0.0
    step: float = 0.35
    wall: float = 2.5  # wall thickness of the stub tube of this cut


def _frame(n):
    n = n / np.linalg.norm(n)
    e = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    u = np.cross(n, e)
    u /= np.linalg.norm(u)
    return u, np.cross(n, u), n


def cut_chamber(model: W.TissueModel, c, n):
    """Blood chamber on the lumen side of a cut (mode of the blood labels just before it)."""
    h = model.h
    votes = []
    for s in (-1.0, -2.0, -3.0, -4.0):
        idx = np.rint((np.asarray(c) + s * np.asarray(n)) / h).astype(int)
        if np.all(idx >= 0) and np.all(idx < model.blood.shape):
            b = int(model.blood[tuple(idx)])
            if b:
                votes.append(b)
    return int(np.bincount(votes).argmax()) if votes else 0


def cut_conflicts(cuts):
    """Pairs of wall-model cuts whose planes clip each other's lumen end.

    Cut ``j`` clips the end disk of cut ``i`` when a point of that disk lies beyond plane ``j``
    inside its lateral window; one lumen opening then has two planes (a wedge) that the
    single-plane construction of this step cannot represent."""
    out = []
    for i, ci in enumerate(cuts):
        c_i = np.asarray(ci["centre_mm"], float)
        u, v, n = _frame(np.asarray(ci["normal"], float))
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        disk = np.vstack(
            [c_i - 1.0 * n]
            + [
                c_i - 1.0 * n + r * (np.cos(th)[:, None] * u + np.sin(th)[:, None] * v)
                for r in (0.4 * ci["lumen_radius_mm"],)
            ]
        )
        for j, cj in enumerate(cuts):
            if i == j:
                continue
            c_j = np.asarray(cj["centre_mm"], float)
            nj = np.asarray(cj["normal"], float)
            nj = nj / np.linalg.norm(nj)
            rel = disk - c_j
            sj = rel @ nj
            lat = np.linalg.norm(rel - sj[:, None] * nj, axis=1)
            if ((sj > 0.5) & (lat < cj["lumen_radius_mm"])).mean() > 0.5:
                out.append((i, j))
    return out


def _edt_in(mask, h):
    return ndi.distance_transform_edt(mask, sampling=h)


class StubTerm:
    """Analytic field of the synthetic tube at one cut and of the clearing around it."""

    def __init__(self, cut: Cut, p: SurfaceParams2):
        self.cut = cut
        self.u, self.v, self.n = _frame(cut.normal)
        self.c0 = cut.centre
        self.t, self.gap = cut.wall, p.stub_gap_mm
        self.depth, self.beyond = p.stub_depth_mm, p.stub_beyond_mm
        self.reach = cut.reach - 1.0
        gu, gv = np.gradient(cut.dl.astype(np.float64), cut.step)
        self.g = (gu.astype(np.float32), gv.astype(np.float32))
        self.s_lo = -self.depth - 3.0
        self.s_hi = self.beyond + 3.0

    def select(self, x):
        rel = x - self.c0
        s = rel @ self.n
        return (
            (np.abs(rel @ self.u) < self.reach)
            & (np.abs(rel @ self.v) < self.reach)
            & (s > self.s_lo)
            & (s < self.s_hi)
        )

    def _d2(self, rel):
        c = self.cut
        co = np.stack([(rel @ self.u + c.reach) / c.step, (rel @ self.v + c.reach) / c.step])
        d2 = ndi.map_coordinates(c.dl, co, order=1, mode="nearest")
        gu = ndi.map_coordinates(self.g[0], co, order=1, mode="nearest")
        gv = ndi.map_coordinates(self.g[1], co, order=1, mode="nearest")
        return d2, gu[:, None] * self.u + gv[:, None] * self.v

    def clearing(self, x):
        """``g_R``: negative inside the cleared region (value, gradient)."""
        rel = x - self.c0
        s = rel @ self.n
        d2, gd = self._d2(rel)
        a = d2 - (self.t + self.gap)
        b = -(s + self.depth)
        pick_a = a >= b
        return np.where(pick_a, a, b), np.where(pick_a[:, None], gd, -self.n[None, :])

    def tube(self, x):
        """Signed field of the tube annulus (negative inside): value, gradient."""
        rel = x - self.c0
        s = rel @ self.n
        d2, gd = self._d2(rel)
        vals = np.stack([d2 - self.t, -d2, s - self.beyond, -(s + self.depth + 0.5)])
        k = vals.argmax(0)
        grads = np.stack(
            [gd, -gd, np.broadcast_to(self.n, gd.shape), np.broadcast_to(-self.n, gd.shape)]
        )
        return vals.max(0), grads[k, np.arange(len(x))]


class CompositeField:
    """Base tissue field, minus the cleared regions, plus the stub tubes."""

    def __init__(self, base: GridField, terms: list):
        self.base = base
        self.terms = terms

    def _eval(self, x, want_grad):
        x = np.asarray(x, float)
        val = self.base.value(x).astype(np.float64)
        grad = self.base.gradient(x) if want_grad else None
        sel = [np.flatnonzero(t.select(x)) for t in self.terms]
        for t, ix in zip(self.terms, sel, strict=True):
            if len(ix):
                g, gg = t.clearing(x[ix])
                worse = -g > val[ix]
                val[ix[worse]] = -g[worse]
                if want_grad:
                    grad[ix[worse]] = -gg[worse]
        for t, ix in zip(self.terms, sel, strict=True):
            if len(ix):
                f, gf = t.tube(x[ix])
                better = f < val[ix]
                val[ix[better]] = f[better]
                if want_grad:
                    grad[ix[better]] = gf[better]
        return val, grad

    def value(self, x):
        return self._eval(x, False)[0]

    def gradient(self, x):
        return self._eval(x, True)[1]


def lumen_section(model: W.TissueModel, c0, u, v, n, chamber, radius, step=0.35):
    """Lumen cross-section at a cut: connected blood of the chamber (union of three planes).

    Returns (signed distance grid (outside positive), reach, hole mask) or a reason string."""
    reach = radius * 2.0 + 10.0
    xs = np.arange(-reach, reach + 1e-9, step)
    U, V = np.meshgrid(xs, xs, indexing="ij")
    blood = np.zeros(U.shape, bool)
    for depth in (1.0, 2.0, 3.0):
        pts = c0 + U[..., None] * u + V[..., None] * v - depth * n
        idx = np.rint(pts / model.h).astype(int)
        ok = np.all((idx >= 0) & (idx < np.array(model.blood.shape)), axis=-1)
        bl = np.zeros(U.shape, bool)
        bl[ok] = model.blood[tuple(idx[ok].T)] == chamber
        blood |= bl
    # the blood of a merged chamber body is limited to the neighborhood of the nominal lumen
    blood &= (1.25 * radius) ** 2 >= (U**2 + V**2)
    blood = ndi.binary_opening(blood, iterations=2)
    # closing with a ball (no slits or notches in the lumen section), then the largest part
    rc = 2.5
    dil = _edt_in(~blood, step) <= rc
    blood = _edt_in(dil, step) > rc
    lab, nl = ndi.label(blood)
    if nl == 0:
        return "no blood of the chamber in the section"
    # the component overlapping most of the disk of the nominal lumen
    disk = radius**2 >= (U**2 + V**2)
    counts = np.bincount(lab[disk], minlength=nl + 1)
    counts[0] = 0
    if counts.max() == 0:
        return "no blood in the nominal lumen disk"
    hole = ndi.binary_fill_holes(lab == int(counts.argmax()))
    if hole.sum() * step * step < 0.4 * np.pi * radius**2:
        return "the lumen section is smaller than 40% of the nominal lumen disk"
    border = np.zeros_like(hole)
    border[0], border[-1], border[:, 0], border[:, -1] = True, True, True, True
    if (hole & border).any():
        return f"lumen section reaches the window ({reach:.0f} mm): merged vessels or wrong centre"
    dl = _edt_in(~hole, step) - _edt_in(hole, step)  # outside positive
    return dl, reach, hole


def lumen_gaps(cuts, limit=12.0):
    """Smallest 3D distance between the lumen sections of every pair of cuts closer than ``limit``.

    The sections are sampled on the cut plane and on parallel planes down to the stub depth.
    This is the room a clean tube stub of any wall thickness has between two vessels."""
    from scipy.spatial import cKDTree

    pts = []
    for c in cuts:
        u, v, n = _frame(c.normal)
        ii = np.argwhere(c.dl <= 0)[::4]
        uu = ii[:, 0] * c.step - c.reach
        vv = ii[:, 1] * c.step - c.reach
        base = c.centre + uu[:, None] * u + vv[:, None] * v
        pts.append(np.vstack([base - z * n for z in (0.0, 1.5, 3.0)]))
    out = []
    for i in range(len(cuts)):
        tree = cKDTree(pts[i])
        for j in range(i + 1, len(cuts)):
            d, _ = tree.query(pts[j][::3])
            if d.min() < limit:
                out.append(
                    {
                        "a": cuts[i].name,
                        "i": cuts[i].index,
                        "b": cuts[j].name,
                        "j": cuts[j].index,
                        "gap_mm": float(d.min()),
                    }
                )
    return out


def build_field(model: W.TissueModel, p: SurfaceParams2, warnings: list, skipped: list):
    """Tissue field with a clean synthetic tube at every cut; returns (field, cuts, report).

    The tissue of the label map is opened/closed, then at each cut the tissue and the blood near
    the lumen section are replaced by a tube of constant wall thickness (the lumen section
    offset by ``stub_wall_mm``) that runs from ``stub_depth_mm`` before the plane to
    ``stub_beyond_mm`` after it; the neighboring tissue is cleared around the stub. The plane
    then cuts a tube with exactly two clean loops."""
    h, pad = model.h, p.pad_voxels
    tissue = _ball_open_close(np.pad(model.tissue > 0, pad), h, p.open_mm, p.close_mm)
    live = []
    for k, c in enumerate(model.cuts):
        c0 = np.asarray(c["centre_mm"], float)
        n = np.asarray(c["normal"], float)
        if cut_chamber(model, c0, n / np.linalg.norm(n)) == 0:
            skipped.append(
                {"cut": k, "name": c["name"], "reason": "no blood before the plane", "dead": True}
            )
            warnings.append(f"cut {k} ({c['name']}): no blood before the plane; ignored")
        else:
            live.append(k)
    conflicts = [(live[i], live[j]) for i, j in cut_conflicts([model.cuts[k] for k in live])]
    dropped = set()
    for i, j in conflicts:
        # a border plane in front of a vessel cut removes that cut's end: the vessel cut is dead
        if model.cuts[j]["name"].startswith("border") and not model.cuts[i]["name"].startswith(
            "border"
        ):
            dropped.add(i)
            skipped.append(
                {
                    "cut": i,
                    "name": model.cuts[i]["name"],
                    "reason": f"beyond border plane {j}",
                    "dead": True,
                }
            )
            warnings.append(
                f"cut {i} ({model.cuts[i]['name']}): lies beyond border plane {j}; ignored"
            )
    hard = [(i, j) for i, j in conflicts if i not in dropped]
    if hard:
        raise SurfaceFailure(
            "cut_planes_conflict",
            "the wall model cuts one lumen end with more than one plane: "
            + ", ".join(
                f"{model.cuts[i]['name']}[{i}] / {model.cuts[j]['name']}[{j}]" for i, j in hard
            ),
            {"conflicts": hard},
        )
    live = [k for k in live if k not in dropped]
    cuts: list[Cut] = []
    for k in live:
        c = model.cuts[k]
        c0 = np.asarray(c["centre_mm"], float)
        u, v, n = _frame(np.asarray(c["normal"], float))
        chamber = cut_chamber(model, c0, n)
        radius = float(c["lumen_radius_mm"])
        sec = lumen_section(model, c0, u, v, n, chamber, radius)
        if isinstance(sec, str):
            skipped.append({"cut": k, "name": c["name"], "reason": sec, "dead": False})
            warnings.append(f"cut {k} ({c['name']}): {sec}; ignored")
            continue
        dl, reach, hole = sec
        step = 0.35
        radius_eq = float(np.sqrt(hole.sum() * step * step / np.pi))
        cuts.append(Cut(k, c["name"], chamber, c0, n, radius_eq, len(cuts), dl, reach, step))
    f0 = signed_distance(tissue, h, p.sigma_voxels)
    f0[f0 == 0] = 1e-6
    base = GridField(f0, h, pad)
    # the wall of a stub never reaches the lumen of a neighboring stub: where two vessels leave
    # less room than two walls and the clearing, both walls are thinned (but not below the floor)
    gaps = lumen_gaps(cuts, limit=2 * (p.stub_wall_mm + p.stub_gap_mm) + 1.0)
    for c in cuts:
        room = [g["gap_mm"] for g in gaps if c.index in (g["i"], g["j"])]
        c.wall = p.stub_wall_mm
        if room:
            c.wall = float(
                np.clip((min(room) - p.stub_gap_mm - 0.4) / 2.0, p.stub_wall_min_mm, p.stub_wall_mm)
            )
    return (
        CompositeField(base, [StubTerm(c, p) for c in cuts]),
        cuts,
        {
            "cut_tubes": len(cuts),
            "lumen_gaps": gaps,
            "stub_walls": {c.name + f"[{c.index}]": c.wall for c in cuts},
        },
    )


# --------------------------------------------------------------------------------------
# iso-surface, orifice slicing, constraints
# --------------------------------------------------------------------------------------


def _components(tris: np.ndarray, n: int):
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    graph = sp.coo_matrix(
        (np.ones(3 * len(tris)), (tris.ravel(), np.roll(tris, -1, axis=1).ravel())), shape=(n, n)
    )
    return connected_components(graph, directed=False)


def tidy(pts, tris):
    """Drop degenerate triangles, keep the largest connected piece; returns (pts, tris, pieces)."""
    keep = (tris[:, 0] != tris[:, 1]) & (tris[:, 1] != tris[:, 2]) & (tris[:, 2] != tris[:, 0])
    tris = tris[keep]
    ncomp, comp = _components(tris, len(pts))
    used = np.zeros(len(pts), bool)
    used[tris.ravel()] = True
    sizes = np.bincount(comp[used], minlength=ncomp)
    main = sizes.argmax()
    tris = tris[comp[tris[:, 0]] == main]
    used = np.zeros(len(pts), bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    return pts[used], remap[tris], int((sizes > 0).sum())


def split_triangles(T, edge_vertex):
    """Split triangles along cut edges (``edge_vertex``: sorted edge -> new vertex).

    Returns (T_new, constrained_edges); the constrained edges join the two new vertices of a
    triangle with two cut edges (the trace of the plane in that triangle).
    """
    out, ce = [], []
    for tri in T:
        a, b, c = int(tri[0]), int(tri[1]), int(tri[2])
        m_ab = edge_vertex.get((min(a, b), max(a, b)), -1)
        m_bc = edge_vertex.get((min(b, c), max(b, c)), -1)
        m_ca = edge_vertex.get((min(c, a), max(c, a)), -1)
        n = (m_ab >= 0) + (m_bc >= 0) + (m_ca >= 0)
        if n == 0:
            out.append((a, b, c))
            continue
        # rotate so that the cut edges come first: (a, b, c) with m_ab (and m_bc) cut
        if n == 1:
            if m_ab < 0:
                if m_bc >= 0:
                    a, b, c, m_ab = b, c, a, m_bc
                else:
                    a, b, c, m_ab = c, a, b, m_ca
            out += [(a, m_ab, c), (m_ab, b, c)]
            continue
        if m_ab < 0:  # cut edges bc, ca: apex c
            a, b, c, m_ab, m_bc = b, c, a, m_bc, m_ca
        elif m_bc < 0:  # cut edges ab, ca: apex a
            a, b, c, m_ab, m_bc = c, a, b, m_ca, m_ab
        # apex b between the cut edges ab (m_ab) and bc (m_bc)
        out += [(m_ab, b, m_bc), (a, m_ab, m_bc), (a, m_bc, c)]
        ce.append((m_ab, m_bc))
    return np.asarray(out, np.int64), ce


def slice_plane(X, T, centre, normal, accept):
    """Cut the mesh along a plane where ``accept(points)`` holds for the crossing point.

    Returns (X, T, new_vertex_ids, constrained_edges).
    """
    d = (X - centre) @ normal
    d = np.where(np.abs(d) < 1e-9, 1e-9, d)
    e = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), axis=1)
    e = np.unique(e, axis=0)
    cross = d[e[:, 0]] * d[e[:, 1]] < 0
    e = e[cross]
    t = d[e[:, 0]] / (d[e[:, 0]] - d[e[:, 1]])
    q = X[e[:, 0]] + t[:, None] * (X[e[:, 1]] - X[e[:, 0]])
    ok = accept(q)
    e, q = e[ok], q[ok]
    ids = np.arange(len(X), len(X) + len(e))
    edge_vertex = {(int(a), int(b)): int(i) for (a, b), i in zip(e, ids, strict=True)}
    X2 = np.vstack([X, q])
    T2, ce = split_triangles(T, edge_vertex)
    return X2, T2, ids, ce


def loops_from_edges(edges):
    """Closed polylines (vertex lists) from undirected edges; also the non-closed remainder."""
    adj: dict[int, list[int]] = {}
    for a, b in edges:
        adj.setdefault(a, []).append(b)
        adj.setdefault(b, []).append(a)
    seen: set[int] = set()
    loops, bad = [], []
    for s in adj:
        if s in seen:
            continue
        comp, stack = [], [s]
        seen.add(s)
        while stack:
            v = stack.pop()
            comp.append(v)
            for w in adj[v]:
                if w not in seen:
                    seen.add(w)
                    stack.append(w)
        if all(len(adj[v]) == 2 for v in comp):
            loop = [comp[0]]
            prev, cur = -1, comp[0]
            while True:
                nxt = [w for w in adj[cur] if w != prev]
                nxt = nxt[0] if nxt else adj[cur][0]
                if nxt == loop[0]:
                    break
                loop.append(nxt)
                prev, cur = cur, nxt
                if len(loop) > len(comp):
                    break
            loops.append(loop)
        else:
            bad.append(comp)
    return loops, bad


# --------------------------------------------------------------------------------------
# surface
# --------------------------------------------------------------------------------------

END_FACE = 7  # class of the planar annular end faces of the cuts


@dataclass
class SurfaceResult2:
    points: np.ndarray  # working-grid mm
    triangles: np.ndarray  # outward of the tissue
    cls: np.ndarray  # 0 outer, 1..6 blood chamber of the cavity wall, END_FACE
    kind: np.ndarray
    cedges: list
    cuts: list
    planes: np.ndarray
    orifice_planes: dict  # orifice name -> plane index
    field: np.ndarray
    pad: int
    report: dict
    warnings: list


def _polygon_area(uv):
    x, y = uv[:, 0], uv[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def annulus_strip(X, outer, inner, frame):
    """Planar strip between two loops that wind around a common center (vertex lists).

    Greedy advance along both loops with the shorter new diagonal; triangles face ``+n``."""
    u, v, n = frame
    c = X[inner].mean(0)

    def to2d(loop):
        q = X[loop] - c
        uv = np.stack([q @ u, q @ v], 1)
        if _polygon_area(uv) < 0:
            loop = loop[::-1]
            uv = uv[::-1]
        return list(loop), uv

    a, uva = to2d(list(inner))
    b, uvb = to2d(list(outer))
    # start: the outer vertex nearest to the first inner vertex
    j0 = int(np.argmin(np.linalg.norm(uvb - uva[0], axis=1)))
    b = b[j0:] + b[:j0]
    uvb = np.roll(uvb, -j0, axis=0)
    na, nb = len(a), len(b)
    i = j = 0
    tris = []
    while i < na or j < nb:
        if i == na:
            adv_a = False
        elif j == nb:
            adv_a = True
        else:
            da = np.linalg.norm(uva[(i + 1) % na] - uvb[j % nb])
            db = np.linalg.norm(uva[i % na] - uvb[(j + 1) % nb])
            adv_a = da <= db
        if adv_a:
            tris.append((a[i % na], a[(i + 1) % na], b[j % nb]))
            i += 1
        else:
            tris.append((a[i % na], b[(j + 1) % nb], b[j % nb]))
            j += 1
    tris = np.asarray(tris, np.int64)
    nrm = np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]])
    flip = nrm @ n < 0
    tris[flip] = tris[flip][:, [0, 2, 1]]
    area = (
        0.5
        * np.linalg.norm(
            np.cross(X[tris[:, 1]] - X[tris[:, 0]], X[tris[:, 2]] - X[tris[:, 0]]), axis=1
        ).sum()
    )
    expect = abs(_polygon_area(uvb)) - abs(_polygon_area(uva))
    return tris, float(area), float(expect)


def cut_and_cap(pts, tris, kind, plane_of, cuts, field, p: SurfaceParams2, report: dict):
    """Slice the surface exactly on every cut plane, drop the stub beyond it and cap the hole.

    The stub is the part of the own tissue between the exact plane and the clip of the field.
    Returns (pts, tris, kind, plane_of, constrained_edges, cap_triangle_mask)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    ce_all: list[tuple[int, int]] = []
    cap_rows: list[np.ndarray] = []
    info = report.setdefault("cuts", {})
    for k, c in enumerate(cuts):
        u_, v_, _n = _frame(np.asarray(c.normal, float))

        def accept(q, c=c, u_=u_, v_=v_):
            # crossing points on the synthetic tube (its wall is within the stub wall of the lumen)
            rel = q - c.centre
            co = np.stack([(rel @ u_ + c.reach) / c.step, (rel @ v_ + c.reach) / c.step])
            d2 = ndi.map_coordinates(c.dl, co, order=1, mode="nearest")
            inside = (np.abs(rel @ u_) < c.reach - 1.0) & (np.abs(rel @ v_) < c.reach - 1.0)
            return inside & (d2 < c.wall + 0.5 * p.stub_gap_mm)

        n0 = len(pts)
        pts, tris, ids, ce = slice_plane(pts, tris, c.centre, c.normal, accept)
        # the cap rows already present refer to old triangle indices of earlier cuts: rebuild below
        kind = np.concatenate([kind, np.full(len(pts) - n0, LOOP, np.int8)])
        plane_of = np.concatenate([plane_of, np.full(len(pts) - n0, k, np.int32)])
        pts[ids] -= ((pts[ids] - c.centre) @ c.normal)[:, None] * c.normal  # exactly on the plane
        loops, bad = loops_from_edges(ce)
        rec = {
            "name": c.name,
            "slice_loops": [len(x) for x in loops],
            "open_chains": [len(x) for x in bad],
        }
        info[str(k)] = rec
        # stub: components of the triangles beyond the plane that are bounded by slice edges only
        d = (pts - c.centre) @ c.normal
        beyond = np.flatnonzero(d[tris].mean(1) > 1e-6)
        nv = len(pts)
        ek = np.sort(
            np.concatenate(
                [tris[beyond][:, [0, 1]], tris[beyond][:, [1, 2]], tris[beyond][:, [2, 0]]]
            ),
            1,
        )
        keys = ek[:, 0].astype(np.int64) * nv + ek[:, 1]
        tri_of = np.tile(np.arange(len(beyond)), 3)
        order = np.argsort(keys, kind="stable")
        ks, ts = keys[order], tri_of[order]
        same = np.flatnonzero(ks[1:] == ks[:-1])
        g = coo_matrix(
            (np.ones(len(same)), (ts[same], ts[same + 1])), shape=(len(beyond), len(beyond))
        )
        ncomp, comp = connected_components(g, directed=False)
        first = np.r_[True, ks[1:] != ks[:-1]]
        cnt = np.diff(np.r_[np.flatnonzero(first), len(ks)])
        bkeys = ks[first][cnt == 1]
        bcomp = comp[ts[first][cnt == 1]]
        cekeys = {int(min(a, b)) * nv + int(max(a, b)) for a, b in ce}
        bad_comp = np.zeros(ncomp, bool)
        for kk, cc in zip(bkeys.tolist(), bcomp.tolist(), strict=True):
            if kk not in cekeys:
                bad_comp[cc] = True
        touches = np.zeros(ncomp, bool)
        for kk, cc in zip(bkeys.tolist(), bcomp.tolist(), strict=True):
            if kk in cekeys:
                touches[cc] = True
        drop = touches & ~bad_comp
        rec["stub_components"] = int(drop.sum())
        rec["stub_unbounded_components"] = int((touches & bad_comp).sum())
        keep = np.ones(len(tris), bool)
        keep[beyond[drop[comp]]] = False
        tris = tris[keep]
        # drop earlier caps' bookkeeping: caps are appended at the end, tracked by a mask later
        # hole boundary edges: slice edges used by exactly one remaining triangle
        e = np.sort(np.concatenate([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]]), 1)
        ekey = e[:, 0].astype(np.int64) * nv + e[:, 1]
        uniq, counts = np.unique(ekey, return_counts=True)
        once = set(uniq[counts == 1].tolist())
        hole_edges = [(a, b) for a, b in ce if (min(a, b) * nv + max(a, b)) in once]
        hloops, hbad = loops_from_edges(hole_edges)
        rec["hole_loops"] = [len(x) for x in hloops]
        rec["hole_open_chains"] = [len(x) for x in hbad]
        frame = _frame(np.asarray(c.normal, float))
        if len(hloops) == 2 and not hbad:
            la, lb = hloops
            ra = np.linalg.norm(pts[la] - pts[la].mean(0), axis=1).mean()
            rb = np.linalg.norm(pts[lb] - pts[lb].mean(0), axis=1).mean()
            inner, outer = (la, lb) if ra < rb else (lb, la)
            cap, area, expect = annulus_strip(pts, outer, inner, frame)
            rec["cap"] = {"triangles": len(cap), "area": area, "expected_area": expect}
            tris = np.vstack([tris, cap])
            cap_rows.append(cap)
        elif len(hloops) == 1 and not hbad:
            from .tetmesh2 import triangulate_cap

            cap, _m = triangulate_cap(pts, hloops[0], c.normal)
            rec["cap"] = {"triangles": len(cap), "disk": True}
            tris = np.vstack([tris, cap])
            cap_rows.append(cap)
        else:
            rec["cap"] = None
        for lp in hloops:
            for a, b in zip(lp, lp[1:] + lp[:1], strict=True):
                ce_all.append((a, b))
        # loop vertices that are not on a hole loop are ordinary surface vertices
        on_hole = np.zeros(len(pts), bool)
        for lp in hloops:
            on_hole[lp] = True
        stray = np.setdiff1d(ids, np.flatnonzero(on_hole))
        kind[stray] = FREE
        plane_of[stray] = -1
    return pts, tris, kind, plane_of, ce_all, cap_rows


def _tri_normals(X, T):
    n = np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]])
    return n / (np.linalg.norm(n, axis=1, keepdims=True) + 1e-300)


def build_surface2(
    model: W.TissueModel, wall_params: W.WallParams, p: SurfaceParams2, log=lambda *_: None
) -> SurfaceResult2:
    h = model.h
    warnings: list[str] = []
    report: dict = {}
    skipped: list[dict] = []
    field, cuts, frep = build_field(model, p, warnings, skipped)
    pad = p.pad_voxels
    report.update(frep)
    report["cuts_regularized"] = len(cuts)
    report["cuts_in_wall_model"] = len(model.cuts)
    report["cuts_skipped"] = skipped
    # starting iso-surface on a lattice
    ext = (np.asarray(model.tissue.shape) + 2 * pad - 1) * h
    n_c = np.floor(ext / p.lattice_mm).astype(int) + 1
    origin = -pad * h * np.ones(3)
    axes = [origin[i] + np.arange(n) * p.lattice_mm for i, n in enumerate(n_c)]
    gx = np.stack(np.meshgrid(*axes, indexing="ij"), -1)
    vals = field.value(gx.reshape(-1, 3)).reshape(n_c)
    vals[vals == 0] = 1e-6
    pts, tris = contour(vals, p.lattice_mm, origin)
    pts, tris, pieces = tidy(pts, tris)
    report["iso_surface_pieces"] = pieces
    if pieces > 1:
        warnings.append(f"iso-surface had {pieces} pieces; the largest is kept")
    log(f"iso-surface {len(pts)} vertices {len(tris)} triangles")
    # planes: cuts first, then orifices
    planes = [np.append(c.normal, c.normal @ c.centre) for c in cuts]
    nrm = _tri_normals(pts, tris)
    cen = pts[tris].mean(1)
    if (np.einsum("ij,ij->i", nrm, field.gradient(cen)) < 0).mean() > 0.5:
        tris = tris[:, ::-1].copy()
    # orifice slices
    cedges: list[tuple[int, int]] = []
    kind = np.zeros(len(pts), np.int8)
    plane_of = np.full(len(pts), -1, np.int32)
    orifice_planes: dict[str, int] = {}
    orifice_loops: dict[str, list] = {}
    for name, o in model.orifices.items():
        pl = len(planes)
        planes.append(np.append(o.normal, o.normal @ o.centre))
        orifice_planes[name] = pl
        margin = wall_params.orifice_margin

        def accept(q, o=o, margin=margin):
            u_ = (q - o.centre) @ o.u
            v_ = (q - o.centre) @ o.v
            sd = W.hull_signed_distance(np.stack([u_, v_], 1), o.hull2d)
            return np.abs(sd - margin) <= p.orifice_window_mm

        n0 = len(pts)
        pts, tris, _ids, ce = slice_plane(pts, tris, o.centre, o.normal, accept)
        kind = np.concatenate([kind, np.full(len(pts) - n0, LOOP, np.int8)])
        plane_of = np.concatenate([plane_of, np.full(len(pts) - n0, pl, np.int32)])
        loops, bad = loops_from_edges(ce)
        orifice_loops[name] = loops
        report.setdefault("orifice_loops", {})[name] = {
            "closed_loops": [len(x) for x in loops],
            "open_chains": [len(x) for x in bad],
        }
        cedges += ce
    # exact cut planes: slice, remove the stub beyond the plane, cap with a planar strip
    pts, tris, kind, plane_of, ce_cut, _caps = cut_and_cap(
        pts, tris, kind, plane_of, cuts, field, p, report
    )
    cedges += ce_cut
    bad_cuts = []
    for k, c in enumerate(cuts):
        rec = report["cuts"][str(k)]
        cap = rec.get("cap")
        annular = (
            len(rec["hole_loops"]) == 2
            and not rec["hole_open_chains"]
            and cap is not None
            and abs(cap["area"] - cap["expected_area"]) <= 0.02 * max(cap["expected_area"], 1.0)
        )
        if not annular:
            bad_cuts.append({"cut": c.index, "name": c.name, **rec})
    bad_cuts.extend(sk for sk in skipped if not sk["dead"])
    if bad_cuts:
        names = ", ".join(f"{b['name']}[{b['cut']}]" for b in bad_cuts)
        raise SurfaceFailure(
            "cut_not_representable",
            "the wall model's cut planes do not give a clean tube with two closed section loops "
            f"(touching vessels or an unenclosed lumen): {names}",
            {"cuts": bad_cuts, "report": report},
        )
    used = np.zeros(len(pts), bool)
    used[tris.ravel()] = True
    remap = np.cumsum(used) - 1
    pts, kind, plane_of, tris = pts[used], kind[used], plane_of[used], remap[tris]
    cedges = [(int(remap[a]), int(remap[b])) for a, b in cedges if used[a] and used[b]]
    # first projection of the free vertices onto the smooth surface
    proj = Projector(field, np.array(planes))
    proj.clamps = [
        (c.centre, c.normal, c.radius + p.stub_wall_mm + p.stub_gap_mm + 2.0) for c in cuts
    ]
    pts = proj.project(pts, kind, plane_of)
    log("remeshing")
    X, T, kind, plane_of, ce = remesh(
        pts, tris, kind, plane_of, cedges, proj, p.edge_mm, p.remesh_iterations, log=log
    )
    return SurfaceResult2(
        X,
        T,
        np.zeros(len(T), np.int8),
        kind,
        ce,
        cuts,
        np.array(planes),
        orifice_planes,
        field,
        pad,
        report,
        warnings,
    )


def classify_triangles(res: SurfaceResult2, model: W.TissueModel, wall_params: W.WallParams):
    """Class per triangle: blood chamber of the cavity wall, 0 outer, END_FACE planar cut faces.

    The blood chamber comes from the nearest blood voxel of the wall model; within the window
    of an orifice the side of its plane decides (the exact plane of the slice), which makes the
    class border the slice loop.
    """
    h = model.h
    X, T = res.points, res.triangles
    cen = X[T].mean(1)
    # smooth blood occupancy per chamber, probed a little outside the tissue along the normal:
    # smoothing makes the class border independent of the voxel noise of the label map
    nrm = _tri_normals(X, T)
    chambers = [c for c in np.unique(model.blood) if c > 0]
    occ = np.zeros((len(chambers), len(T)))
    for k, c in enumerate(chambers):
        g = ndi.gaussian_filter((model.blood == c).astype(np.float32), 1.0)
        for off in (0.8, 1.6):
            q = (cen + off * nrm) / h
            occ[k] += ndi.map_coordinates(g, q.T, order=1, mode="nearest") / 2
    tot = occ.sum(0)
    cls = np.where(tot > 0.3, np.asarray(chambers)[occ.argmax(0)], 0).astype(np.int8)
    # planar end faces
    end = np.zeros(len(T), bool)
    for c in res.cuts:
        dist = np.abs(X @ c.normal - c.normal @ c.centre)
        end |= (dist < 1e-4)[T].all(1)
    # The surface minus the end faces and cut along the constrained loops (orifice rims) falls
    # into patches; one blood-chamber class per patch (area-weighted vote of the probes), so a
    # class border is always an exact loop and never voxel noise.
    area = 0.5 * np.linalg.norm(np.cross(X[T[:, 1]] - X[T[:, 0]], X[T[:, 2]] - X[T[:, 0]]), axis=1)
    nv = len(X)
    e = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    es = np.sort(e, axis=1)
    keys = es[:, 0].astype(np.int64) * nv + es[:, 1]
    tri_of = np.tile(np.arange(len(T)), 3)
    ce = np.sort(np.asarray(res.cedges, np.int64).reshape(-1, 2), axis=1)
    ckeys = ce[:, 0] * nv + ce[:, 1]
    order = np.argsort(keys, kind="stable")
    ks, ts = keys[order], tri_of[order]
    pair = np.flatnonzero(ks[1:] == ks[:-1])
    a, b = ts[pair], ts[pair + 1]
    ok = ~np.isin(ks[pair], ckeys) & ~end[a] & ~end[b]
    g = sparse.coo_matrix((np.ones(ok.sum()), (a[ok], b[ok])), shape=(len(T), len(T)))
    ncomp, comp = sparse.csgraph.connected_components(g, directed=False)
    classes = np.unique(cls[~end]) if (~end).any() else np.array([0])
    comps = []
    out = cls.copy()
    for k in range(ncomp):
        m = (comp == k) & ~end
        if not m.any():
            continue
        w = np.array([area[m & (cls == c)].sum() for c in classes])
        win = int(classes[w.argmax()])
        out[m] = win
        comps.append(
            {
                "area_mm2": float(area[m].sum()),
                "class": win,
                "purity": float(w.max() / max(w.sum(), 1e-12)),
            }
        )
    out[end] = END_FACE
    res.report["class_components"] = sorted(comps, key=lambda c: -c["area_mm2"])
    return out
