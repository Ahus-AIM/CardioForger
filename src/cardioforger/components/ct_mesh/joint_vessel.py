"""Structured thin-shell rebuild of a great vessel of a labeled heart mesh (experimental).

A vessel is described by a centerline tree (``VesselTree``): every segment has centerline
points (mm), a lumen section per point as a Fourier radius ``r(theta)`` in a rotation-minimizing
frame, a wall thickness per point, a parent and the kind of each end. ``start``/``end`` kinds:

* ``"plane"``: the lumen is cut by the plane through the end point normal to the centerline; the
  cut ring is an open boundary (a shared collar or a capped outlet, ``capped`` decides).
* ``"inside"``: the segment starts inside its parent lumen (a branch take-off).
* ``"round"``: a rounded end absorbed by child segments (a bifurcation).

``lumen_surface`` turns the tree into one manifold lumen surface: the smooth union (fillet
``fillet_mm``) of the swept sections as a signed distance on a grid, its iso-surface, cut by
the end planes and remeshed by ``mmgs`` with a graded size (``size_field``). ``extrude_wall``
offsets it along smoothed normals by the thickness and splits each prism into three
tetrahedra with a node-rank rule (``hull_sac.prism_tetrahedra``), so the wall is one layer.
Lengths in mm unless stated.
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree

from . import hull_sac, seated_sac


# ----------------------------------------------------------------------------- description
def rmf_frames(points):
    """Unit tangents and a rotation-minimizing frame (double reflection) along a polyline."""
    p = np.asarray(points, float)
    t = np.gradient(p, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    a = np.array([1.0, 0, 0]) if abs(t[0, 0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.zeros_like(p)
    e1[0] = a - (a @ t[0]) * t[0]
    e1[0] /= np.linalg.norm(e1[0])
    for i in range(len(p) - 1):
        v1 = p[i + 1] - p[i]
        c1 = v1 @ v1
        r = e1[i] - 2 / c1 * (v1 @ e1[i]) * v1
        tl = t[i] - 2 / c1 * (v1 @ t[i]) * v1
        v2 = t[i + 1] - tl
        c2 = v2 @ v2
        e1[i + 1] = r - (2 / c2 * (v2 @ r) * v2 if c2 > 1e-20 else 0)
        e1[i + 1] -= (e1[i + 1] @ t[i + 1]) * t[i + 1]
        e1[i + 1] /= np.linalg.norm(e1[i + 1])
    return t, e1, np.cross(t, e1)


def fourier_radius(coeffs, theta):
    """``coeffs`` (n, 2K+1) = a0, a1, b1, ..., aK, bK; ``theta`` (n, m) -> radius (n, m)."""
    c = np.asarray(coeffs)
    r = np.repeat(c[:, :1], theta.shape[1], 1).astype(float)
    for k in range(1, (c.shape[1] - 1) // 2 + 1):
        r += c[:, 2 * k - 1, None] * np.cos(k * theta) + c[:, 2 * k, None] * np.sin(k * theta)
    return r


@dataclass
class Segment:
    name: str
    points: np.ndarray  # (n, 3) mm
    sections: np.ndarray  # (n, 2K+1) Fourier radius in the segment's RMF frame
    thickness: np.ndarray  # (n,) mm
    parent: str | None = None
    start: str = "plane"  # plane | inside | round
    end: str = "plane"
    capped_start: bool = False
    capped_end: bool = True
    edge_mm: float = 3.0  # target triangle size on this segment

    def frames(self):
        return rmf_frames(self.points)

    def radius(self, i, theta):
        return fourier_radius(self.sections[np.atleast_1d(i)], np.atleast_2d(theta))


@dataclass
class VesselTree:
    name: str
    segments: list[Segment]
    fillet_mm: float = 3.0
    lumen_surface_id: int = 175
    cap_surface_id: int = 176
    label: int = 40
    notes: dict = field(default_factory=dict)

    def segment(self, name):
        return next(s for s in self.segments if s.name == name)

    def to_json(self, path):
        out = asdict(self)
        for s in out["segments"]:
            for k in ("points", "sections", "thickness"):
                s[k] = np.round(np.asarray(s[k]), 4).tolist()
        Path(path).write_text(json.dumps(out, indent=1))

    @classmethod
    def from_json(cls, path):
        raw = json.loads(Path(path).read_text())
        segs = [
            Segment(
                **{**s, **{k: np.asarray(s[k], float) for k in ("points", "sections", "thickness")}}
            )
            for s in raw.pop("segments")
        ]
        return cls(segments=segs, **raw)

    def end_planes(self):
        """(segment, which, center, outward normal, radius, capped) of every plane end."""
        out = []
        for s in self.segments:
            t, _, _ = s.frames()
            r = s.sections[:, 0]
            if s.start == "plane":
                out.append((s.name, "start", s.points[0], -t[0], r[0], s.capped_start))
            if s.end == "plane":
                out.append((s.name, "end", s.points[-1], t[-1], r[-1], s.capped_end))
        return out


# ----------------------------------------------------------------------------- fitting
def _ray_hits(origin, dirs, tri_pts):
    """Nearest positive hit distance of rays (m, 3) from ``origin`` with triangles (k, 3, 3)."""
    a, b, c = tri_pts[:, 0], tri_pts[:, 1], tri_pts[:, 2]
    e1, e2 = b - a, c - a
    out = np.full(len(dirs), np.inf)
    for j, dv in enumerate(dirs):
        pv_ = np.cross(dv, e2)
        det = np.einsum("ij,ij->i", e1, pv_)
        ok = np.abs(det) > 1e-12
        inv = np.where(ok, 1 / np.where(ok, det, 1), 0)
        tv = origin - a
        u = np.einsum("ij,ij->i", tv, pv_) * inv
        q = np.cross(tv, e1)
        v = (q @ dv) * inv
        dist = np.einsum("ij,ij->i", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (dist > 1e-6)
        if hit.any():
            out[j] = dist[hit].min()
    return out


def fit_sections(
    centreline, surf_pts, surf_tris, harmonics=4, rays=72, outlier=1.3, smooth_pts=3.0, rounds=2
):
    """Fourier lumen sections along ``centreline`` from in-plane ray casts against a surface.

    Rays that run into side openings (no hit, or a hit beyond ``outlier`` x the section median)
    are rejected. Each round re-centers the centerline on the fitted section center (first
    harmonic), smooths it and refits. Returns (points, sections (n, 2K+1))."""
    pts = np.asarray(centreline, float).copy()
    tri_pts = surf_pts[surf_tris]
    tc = cKDTree(tri_pts.mean(1))
    theta = np.linspace(0, 2 * np.pi, rays, endpoint=False)
    K = harmonics
    basis = np.column_stack(
        [np.ones(rays)] + [f(k * theta) for k in range(1, K + 1) for f in (np.cos, np.sin)]
    )
    for _ in range(rounds):
        _, e1, e2 = rmf_frames(pts)
        coef = np.zeros((len(pts), 2 * K + 1))
        good = np.zeros(len(pts), bool)
        for i, p in enumerate(pts):
            near = tc.query_ball_point(p, 45.0)
            if not near:
                continue
            dirs = np.cos(theta)[:, None] * e1[i] + np.sin(theta)[:, None] * e2[i]
            h = _ray_hits(p, dirs, tri_pts[near])
            fin = np.isfinite(h)
            if fin.sum() < rays // 3:
                continue
            keep = fin & (h < outlier * np.median(h[fin]))
            c, *_ = np.linalg.lstsq(basis[keep], h[keep], rcond=None)
            res = h - basis @ c
            keep &= np.abs(res) < 3 * max(np.std(res[keep]), 0.2)
            coef[i], *_ = np.linalg.lstsq(basis[keep], h[keep], rcond=None)
            good[i] = True
        idx = np.arange(len(pts))
        for k in range(coef.shape[1]):
            coef[:, k] = np.interp(idx, idx[good], coef[good, k])
        shift = coef[:, 1, None] * e1 + coef[:, 2, None] * e2
        pts = gaussian_filter1d(pts + shift, smooth_pts, axis=0, mode="nearest")
    return pts, gaussian_filter1d(_refit(pts, coef, tri_pts, tc, theta, basis), smooth_pts, axis=0)


def _refit(pts, coef, tri_pts, tc, theta, basis):
    _, e1, e2 = rmf_frames(pts)
    out = coef.copy()
    for i, p in enumerate(pts):
        near = tc.query_ball_point(p, 45.0)
        if not near:
            continue
        dirs = np.cos(theta)[:, None] * e1[i] + np.sin(theta)[:, None] * e2[i]
        h = _ray_hits(p, dirs, tri_pts[near])
        fin = np.isfinite(h)
        if fin.sum() < len(theta) // 3:
            continue
        keep = fin & (h < 1.3 * np.median(h[fin]))
        out[i], *_ = np.linalg.lstsq(basis[keep], h[keep], rcond=None)
    return out


def resample(points, step):
    seg = np.linalg.norm(np.diff(points, axis=0), axis=1)
    arc = np.r_[0, np.cumsum(seg)]
    s = np.linspace(0, arc[-1], max(round(arc[-1] / step) + 1, 2))
    return np.column_stack([np.interp(s, arc, points[:, k]) for k in range(3)]), arc[-1]


# ----------------------------------------------------------------------------- lumen SDF
def _segment_sdf(seg: Segment, q, extend_mm):
    """Signed distance-like field of one swept segment at query points (negative inside)."""
    pts = seg.points
    t, e1, e2 = rmf_frames(pts)
    # extend plane ends so that the cut planes lie inside a straight piece
    ext_pts, ext_sec, ext_t, ext_e1, ext_e2 = [pts], [seg.sections], [t], [e1], [e2]
    n_ext = int(np.ceil(extend_mm / 0.5))
    if seg.start == "plane" and n_ext:
        k = np.arange(n_ext, 0, -1)[:, None] * 0.5
        ext_pts.insert(0, pts[0] - k * t[0])
        for lst, v in ((ext_sec, seg.sections[0]), (ext_t, t[0]), (ext_e1, e1[0]), (ext_e2, e2[0])):
            lst.insert(0, np.repeat(v[None], n_ext, 0))
    if seg.end == "plane" and n_ext:
        k = np.arange(1, n_ext + 1)[:, None] * 0.5
        ext_pts.append(pts[-1] + k * t[-1])
        for lst, v in (
            (ext_sec, seg.sections[-1]),
            (ext_t, t[-1]),
            (ext_e1, e1[-1]),
            (ext_e2, e2[-1]),
        ):
            lst.append(np.repeat(v[None], n_ext, 0))
    P, SEC, Tn, E1, E2 = (np.concatenate(x) for x in (ext_pts, ext_sec, ext_t, ext_e1, ext_e2))
    # densify for the nearest-point query
    sub = 4
    w = np.linspace(0, 1, sub, endpoint=False)
    Pd = (P[:-1, None] * (1 - w[None, :, None]) + P[1:, None] * w[None, :, None]).reshape(-1, 3)
    Pd = np.vstack([Pd, P[-1:]])
    idx = np.r_[np.repeat(np.arange(len(P) - 1), sub), len(P) - 1]
    _, j = cKDTree(Pd).query(q)
    i = idx[j]
    v = q - Pd[j]
    a = np.einsum("ij,ij->i", v, Tn[i])
    radial = v - a[:, None] * Tn[i]
    rho = np.linalg.norm(radial, axis=1)
    th = np.arctan2(np.einsum("ij,ij->i", radial, E2[i]), np.einsum("ij,ij->i", radial, E1[i]))
    r = fourier_radius(SEC[i], th[:, None])[:, 0]
    phi = rho - r
    at_end = (j == len(Pd) - 1) & (a > 0) | (j == 0) & (a < 0)
    phi[at_end] = np.sqrt(rho[at_end] ** 2 + a[at_end] ** 2) - r[at_end]  # spherical dome
    return phi


def _smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def lumen_sdf(tree: VesselTree, spacing=0.6, extend_mm=6.0, pad_mm=4.0):
    """Grid (origin, spacing, values) of the smooth-union lumen field of the tree."""
    allp = np.vstack([s.points for s in tree.segments])
    rmax = max(
        s.sections[:, 0].max() + np.abs(s.sections[:, 1:]).sum(1).max() for s in tree.segments
    )
    lo = allp.min(0) - rmax - extend_mm - pad_mm
    hi = allp.max(0) + rmax + extend_mm + pad_mm
    shape = np.ceil((hi - lo) / spacing).astype(int) + 1
    grid = np.full(shape, 50.0, np.float32)
    k = tree.fillet_mm
    for seg in tree.segments:
        r = seg.sections[:, 0].max() + np.abs(seg.sections[:, 1:]).sum(1).max()
        slo = np.maximum(
            ((seg.points.min(0) - r - extend_mm - pad_mm - k - lo) / spacing).astype(int), 0
        )
        shi = np.minimum(
            ((seg.points.max(0) + r + extend_mm + pad_mm + k - lo) / spacing).astype(int) + 1, shape
        )
        ax = [np.arange(slo[d], shi[d]) for d in range(3)]
        ii, jj, kk = np.meshgrid(*ax, indexing="ij")
        q = lo + spacing * np.c_[ii.ravel(), jj.ravel(), kk.ravel()]
        # narrow band: only points within reach of the segment matter
        dd, _ = cKDTree(seg.points).query(q, distance_upper_bound=r + extend_mm + k + 2)
        band = np.isfinite(dd)
        phi = np.full(len(q), 50.0)
        phi[band] = _segment_sdf(seg, q[band], extend_mm)
        sl = tuple(slice(slo[d], shi[d]) for d in range(3))
        cur = grid[sl].ravel().astype(float)
        grid[sl] = _smin(cur, phi, k).reshape(ii.shape).astype(np.float32)
    return lo, spacing, grid


def iso_surface(lo, spacing, grid):
    import pyvista as pv

    img = pv.ImageData(dimensions=grid.shape, spacing=(spacing,) * 3, origin=lo)
    img.point_data["phi"] = grid.ravel(order="F")
    s = img.contour([0.0], scalars="phi", method="flying_edges").triangulate().clean()
    s = s.connectivity("largest")
    f = s.faces.reshape(-1, 4)[:, 1:]
    return np.asarray(s.points, float), np.asarray(f, np.int64)


# ----------------------------------------------------------------------------- mmgs
def _write_surface(path, x, tri, ref=None, req_v=(), req_e=(), edges=()):
    ref = np.ones(len(tri), int) if ref is None else ref
    edges = np.asarray(edges, np.int64).reshape(-1, 2)
    with open(path, "w") as f:
        f.write(f"MeshVersionFormatted 2\nDimension 3\nVertices\n{len(x)}\n")
        np.savetxt(f, np.c_[x, np.zeros(len(x))], fmt="%.12g %.12g %.12g %d")
        f.write(f"Triangles\n{len(tri)}\n")
        np.savetxt(f, np.c_[tri + 1, ref], fmt="%d")
        if len(edges):
            f.write(f"Edges\n{len(edges)}\n")
            np.savetxt(f, np.c_[edges + 1, np.zeros(len(edges))], fmt="%d")
            if len(req_e):
                f.write(f"RequiredEdges\n{len(req_e)}\n")
                np.savetxt(f, np.asarray(req_e) + 1, fmt="%d")
        if len(req_v):
            f.write(f"RequiredVertices\n{len(req_v)}\n")
            np.savetxt(f, np.asarray(req_v) + 1, fmt="%d")
        f.write("End\n")


def _write_sol(path, values):
    with open(path, "w") as f:
        f.write(f"MeshVersionFormatted 2\nDimension 3\nSolAtVertices\n{len(values)}\n1 1\n")
        np.savetxt(f, values, fmt="%.9g")
        f.write("End\n")


def run_mmgs(
    x,
    tri,
    *,
    size=None,
    ls=None,
    hausd=0.1,
    hgrad=1.3,
    hmin=0.5,
    hmax=8.0,
    ref=None,
    req_v=(),
    edges=(),
    req_e=(),
    extra=(),
    local=(),
):
    """One ``mmgs`` pass; returns (points, triangles, refs). ``ls``: level-set values (cut at 0).
    ``local``: (triangle ref, hmin, hmax, hausd) rows of local parameters."""
    from .joint_remesh import mmgs_executable, read_medit

    exe = mmgs_executable()
    with tempfile.TemporaryDirectory() as tmp:
        inp, out = Path(tmp) / "in.mesh", Path(tmp) / "out.mesh"
        _write_surface(inp, x, tri, ref, req_v, req_e, edges)
        if len(local):
            with open(Path(tmp) / "in.mmgs", "w") as f:
                f.write(f"Parameters\n{len(local)}\n")
                for r_, a_, b_, c_ in local:
                    f.write(f"{int(r_)} Triangle {a_} {b_} {c_}\n")
        cmd = [
            exe,
            "-in",
            str(inp),
            "-out",
            str(out),
            "-hausd",
            str(hausd),
            "-hgrad",
            str(hgrad),
            "-hmin",
            str(hmin),
            "-hmax",
            str(hmax),
            "-v",
            "0",
        ]
        if ls is not None:
            _write_sol(Path(tmp) / "ls.sol", ls)
            cmd += ["-ls", "0", "-sol", str(Path(tmp) / "ls.sol")]
            if size is not None:
                _write_sol(Path(tmp) / "met.sol", size)
                cmd += ["-met", str(Path(tmp) / "met.sol")]
        elif size is not None:
            _write_sol(Path(tmp) / "met.sol", size)
            cmd += ["-sol", str(Path(tmp) / "met.sol")]
        cmd += list(extra)
        done = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if done.returncode != 0 or not out.is_file():
            raise RuntimeError(f"mmgs failed: {done.stdout[-1500:]} {done.stderr[-1500:]}")
        m = read_medit(out)
    return (
        m["Vertices"][:, :3],
        m["Triangles"][:, :3].astype(np.int64) - 1,
        m["Triangles"][:, 3].astype(np.int64),
    )


def compact(x, tri):
    used, inv = np.unique(tri, return_inverse=True)
    return x[used], inv.reshape(-1, 3)


def boundary_loops(tri):
    """Ordered boundary loops (node id arrays) of an open triangle surface."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    b = e[cnt[inv.ravel()] == 1]
    out = {}
    for a, c in b.tolist():
        out.setdefault(a, []).append(c)
    loops = []
    for start in list(out):
        while out.get(start):
            loop, v = [start], out[start].pop()
            while v != start:
                loop.append(v)
                v = out[v].pop()
            loops.append(np.array(loop))
    return loops


# ----------------------------------------------------------------------------- size and cut
def nearest_segment(tree: VesselTree, q):
    """Per query point: segment index, centerline index, distance."""
    best = np.full(len(q), np.inf)
    seg_i = np.zeros(len(q), int)
    pt_i = np.zeros(len(q), int)
    for k, s in enumerate(tree.segments):
        d, j = cKDTree(s.points).query(q)
        r = s.sections[j, 0]
        score = d - r
        better = score < best
        best[better], seg_i[better], pt_i[better] = score[better], k, j[better]
    return seg_i, pt_i, best


def size_field(tree: VesselTree, q, grade=None, takeoff_mm=2.5, takeoff_reach=6.0):
    """Target edge length at points: per segment ``edge_mm``, a ``grade`` callable
    (segment, index) -> size overriding it, and a refinement near take-offs."""
    seg_i, pt_i, _ = nearest_segment(tree, q)
    h = np.array([tree.segments[k].edge_mm for k in seg_i], float)
    if grade is not None:
        for k, s in enumerate(tree.segments):
            m = seg_i == k
            if m.any():
                h[m] = grade(s, pt_i[m])
    # near take-offs: points close to two segment surfaces
    for s in tree.segments:
        if s.start != "inside":
            continue
        d, j = cKDTree(s.points).query(q)
        near = d - s.sections[j, 0] < takeoff_reach
        par = tree.segment(s.parent)
        dp, jp = cKDTree(par.points).query(q)
        nearp = dp - par.sections[jp, 0] < takeoff_reach
        h[near & nearp] = np.minimum(h[near & nearp], takeoff_mm)
    return h


def end_level_set(tree: VesselTree, x):
    """Level set on surface points: positive beyond a plane end (inside that end's ball)."""
    ls = np.full(len(x), -10.0)
    for _, _, c, n, r, _ in tree.end_planes():
        near = np.linalg.norm(x - c, axis=1) < 2.0 * r + 8.0
        val = (x - c) @ n
        ls[near] = np.maximum(ls[near], val[near])
    return ls


def lumen_surface(
    tree: VesselTree, spacing=0.6, grade=None, hausd=0.08, hgrad=1.3, log=print, branch_hausd=None
):
    """Open, oriented (normals out of the lumen) lumen surface with planar end rings.

    Returns dict(points, triangles, rings: list of (segment, which, node ids ordered, center,
    normal, capped))."""
    lo, sp, grid = lumen_sdf(tree, spacing)
    x, t = iso_surface(lo, sp, grid)
    log(f"iso-surface {len(t)} triangles")
    # first pass: clean, fine
    x, t, _ = run_mmgs(x, t, hausd=hausd, hgrad=hgrad, hmin=0.3, hmax=2.0, extra=("-nr",))
    # cut the plane ends
    x, t, ref = run_mmgs(x, t, ls=end_level_set(tree, x), hausd=hausd, hmin=0.3, hmax=2.0)
    keep = ref == 3  # MMG level set: negative side ref 3, positive side ref 2
    x, t = compact(x, t[keep])
    # graded remesh of the open surface; its boundary loops are kept by mmgs as ridges
    h = size_field(tree, x, grade)
    loops = boundary_loops(t)
    edges = np.concatenate([np.c_[lp, np.roll(lp, -1)] for lp in loops])
    seg_i, _, _ = nearest_segment(tree, x[t].mean(1))
    ref = np.where(seg_i == 0, 1, 2)
    local = (
        ()
        if branch_hausd is None
        else ((1, 0.5, max(h.max(), 1), hausd), (2, 0.5, max(h.max(), 1), branch_hausd))
    )
    x, t, _ = run_mmgs(
        x,
        t,
        size=h,
        hausd=hausd,
        hgrad=hgrad,
        hmin=0.5,
        hmax=max(h.max(), 1),
        edges=edges,
        extra=("-nr",),
        ref=ref,
        local=local,
    )
    x, t = compact(x, t)
    loops = boundary_loops(t)
    rings = []
    planes = tree.end_planes()
    for lp in loops:
        c = x[lp].mean(0)
        k = int(np.argmin([np.linalg.norm(c - p[2]) for p in planes]))
        name, which, pc, n, _, capped = planes[k]
        x[lp] -= ((x[lp] - pc) @ n)[:, None] * n  # exactly planar
        rings.append(dict(segment=name, which=which, nodes=lp, centre=pc, normal=n, capped=capped))
    # orientation: normals out of the lumen
    nrm = seated_sac.vertex_normals(x, t)
    seg_i, pt_i, _ = nearest_segment(tree, x)
    cen = np.array([tree.segments[k].points[j] for k, j in zip(seg_i, pt_i, strict=True)])
    if np.mean(np.einsum("ij,ij->i", nrm, x - cen)) < 0:
        t = t[:, [0, 2, 1]]
    return dict(points=x, triangles=t, rings=rings)


# ----------------------------------------------------------------------------- wall
def thickness_at(tree: VesselTree, x):
    seg_i, pt_i, _ = nearest_segment(tree, x)
    return np.array([tree.segments[k].thickness[j] for k, j in zip(seg_i, pt_i, strict=True)])


def extrude_wall(points, triangles, thickness, rings, normal_smoothing=6, rank_offset=0):
    """One-layer prism wall outward of an oriented lumen surface.

    Ring nodes are offset within their end plane. Returns dict(nodes (2n, 3): inner then
    outer, cells, inner_faces (lumen, oriented into the wall), outer_faces, end_faces per ring,
    pairs (inner id -> outer id))."""
    x = np.asarray(points, float)
    t = np.asarray(triangles, np.int64)
    n = len(x)
    nrm = seated_sac.vertex_normals(x, t, smoothing=normal_smoothing)
    for r in rings:
        pn = r["normal"]
        v = nrm[r["nodes"]] - (nrm[r["nodes"]] @ pn)[:, None] * pn
        nrm[r["nodes"]] = v / np.linalg.norm(v, axis=1, keepdims=True)
    outer = x + np.asarray(thickness)[:, None] * nrm
    nodes = np.vstack([x, outer])
    top = t + n
    cells = hull_sac.prism_tetrahedra(nodes, t, top, rank=np.arange(2 * n) + rank_offset)
    end_faces = []
    for r in rings:
        lp = r["nodes"]
        a, b = lp, np.roll(lp, -1)
        end_faces.append(np.vstack([np.c_[a, b, b + n], np.c_[a, b + n, a + n]]))
    return dict(
        nodes=nodes,
        cells=cells,
        inner_faces=t,
        outer_faces=top[:, [0, 2, 1]],
        end_faces=end_faces,
        pairs=np.c_[np.arange(n), np.arange(n) + n],
        normals=nrm,
    )


def cap_triangles(loop):
    """Fan-free polygon triangulation of an ordered planar ring (no interior node)."""
    lp = list(loop)
    out = []
    # zig-zag strip triangulation: well shaped for near-convex rings
    i, j = 0, len(lp) - 1
    left = True
    while j - i >= 2:
        if left:
            out.append((lp[i], lp[i + 1], lp[j]))
            i += 1
        else:
            out.append((lp[i], lp[j - 1], lp[j]))
            j -= 1
        left = not left
    return np.array(out, np.int64)


# ----------------------------------------------------------------------------- root fairing
def section_coordinates(seg: Segment, x):
    """Station index, angle and radial distance of points relative to a segment."""
    t, e1, e2 = seg.frames()
    _, j = cKDTree(seg.points).query(x)
    v = x - seg.points[j]
    v -= np.einsum("ij,ij->i", v, t[j])[:, None] * t[j]
    th = np.arctan2(np.einsum("ij,ij->i", v, e2[j]), np.einsum("ij,ij->i", v, e1[j]))
    return j, th, np.linalg.norm(v, axis=1), v


def section_target(seg: Segment, x, offset=None, max_harmonic=None):
    """Points moved radially (in their station plane) onto the section surface (+ ``offset``);
    ``max_harmonic`` drops the higher harmonics (a rounder target, e.g. for an outer wall)."""
    j, th, rho, v = section_coordinates(seg, x)
    sec = seg.sections[j]
    if max_harmonic is not None:
        sec = sec.copy()
        sec[:, 2 * max_harmonic + 1 :] = 0
    r = fourier_radius(sec, th[:, None])[:, 0]
    if offset is not None:
        r = r + offset[j]
    u = v / np.maximum(rho, 1e-9)[:, None]
    return x + (r - rho)[:, None] * u


def faired_positions(x, triangles, target, fixed, ramp_mm=6.0, max_move_mm=3.0):
    """Blend from ``x`` to ``target`` with a smooth ramp from the fixed nodes, bounded move."""
    used = np.unique(triangles)
    fixed = np.intersect1d(np.asarray(fixed, np.int64), used)
    if len(fixed):
        dist = hull_sac.geodesic_distance(x, triangles, fixed, ramp_mm)
        w = np.clip(np.nan_to_num(dist, posinf=ramp_mm) / ramp_mm, 0, 1)
    else:
        w = np.ones(len(x))
    w = w * w * (3 - 2 * w)
    move = (target - x) * w[:, None]
    n = np.linalg.norm(move, axis=1)
    move *= np.minimum(1, max_move_mm / np.maximum(n, 1e-12))[:, None]
    out = x.copy()
    out[used] = x[used] + move[used]
    out[fixed] = x[fixed]
    return out, w


def zip_loops(xa, loop_a, xb, loop_b):
    """Strip triangles between two closed loops of similar shape (ids into one point array).

    ``xa``/``xb`` are the coordinates of the loop nodes in order. Loops are aligned to the same
    direction and start; the strip advances on the shorter diagonal."""
    a, b = list(loop_a), list(loop_b)
    pa, pb = np.asarray(xa), np.asarray(xb)
    # same orientation: compare the signed areas around the common centroid / normal
    c = np.vstack([pa, pb]).mean(0)
    n = np.cross(pa[1] - pa[0], pa[len(pa) // 4] - pa[0])
    nn = np.zeros(3)
    for P in (pa,):
        for i in range(len(P)):
            nn += np.cross(P[i] - c, P[(i + 1) % len(P)] - c)
    mm = np.zeros(3)
    for i in range(len(pb)):
        mm += np.cross(pb[i] - c, pb[(i + 1) % len(pb)] - c)
    del n
    if nn @ mm < 0:
        b, pb = b[::-1], pb[::-1]
    k = int(np.argmin(np.linalg.norm(pb - pa[0], axis=1)))
    b, pb = b[k:] + b[:k], np.roll(pb, -k, axis=0)
    i = j = 0
    na, nb = len(a), len(b)
    out = []
    while i < na or j < nb:
        ai, aj = i % na, (i + 1) % na
        bi, bj = j % nb, (j + 1) % nb
        if i >= na:
            take_a = False
        elif j >= nb:
            take_a = True
        else:
            take_a = np.linalg.norm(pa[aj] - pb[bi]) <= np.linalg.norm(pb[bj] - pa[ai])
        if take_a:
            out.append((a[ai], a[aj], b[bi]))
            i += 1
        else:
            out.append((a[ai], b[bj], b[bi]))
            j += 1
    return np.array(out, np.int64)


def section_area(seg: Segment):
    """Analytic lumen area of each station of a Fourier section."""
    c = seg.sections
    return np.pi * c[:, 0] ** 2 + 0.5 * np.pi * (c[:, 1:] ** 2).sum(1)


def inflate_to_sections(points, triangles, tree: VesselTree, rounds=2, every=2, max_factor=1.2):
    """Scale lumen vertices radially (in their station plane) so that each planar section's
    area is at least the description's (polygon chords cut inside a curved lumen). Factors
    are never below 1 and are smoothed along the centerline. Returns new points and factors."""
    from .aorta import polygon_metrics, section_polygon

    x = np.asarray(points, float).copy()
    seg_i, pt_i, _ = nearest_segment(tree, x)
    applied = {}
    for _ in range(rounds):
        for k, s in enumerate(tree.segments):
            tg, _, _ = s.frames()
            target = section_area(s)
            idx, fac = [], []
            r0 = s.sections[:, 0]
            lo_i = int(np.ceil(r0[0] * 1.5)) if s.start != "plane" else 1
            hi_i = len(s.points) - (int(np.ceil(r0[-1] * 1.5)) if s.end == "round" else 1)
            for i in range(lo_i, hi_i, every):
                loop = section_polygon(
                    x, triangles, s.points[i], tg[i], reach=2.2 * s.sections[i, 0]
                )
                if loop is None:
                    continue
                m = polygon_metrics(loop, tg[i])
                if np.linalg.norm(np.asarray(m["centre"]) - s.points[i]) > 0.5 * s.sections[i, 0]:
                    continue
                idx.append(i)
                fac.append(np.sqrt(target[i] / m["area_mm2"]))
            if not idx:
                continue
            f = np.interp(np.arange(len(s.points)), idx, fac)  # constant beyond the measured ends
            f = np.clip(gaussian_filter1d(f, 3.0), 1.0, max_factor)
            applied[s.name] = applied.get(s.name, np.ones(len(s.points))) * f
            m = seg_i == k
            j = pt_i[m]
            v = x[m] - s.points[j]
            ax = np.einsum("ij,ij->i", v, tg[j])[:, None] * tg[j]
            x[m] = s.points[j] + ax + (v - ax) * f[j][:, None]
    return x, applied


# ----------------------------------------------------------------------------- local flips
def _quality_ok(x, cells, min_dihedral_deg, min_ratio):
    from cardioforger.diagnostics.mesh_quality import tet_quality

    p = x[cells]
    vol = np.einsum("ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0])
    q = tet_quality(p)
    return (vol > 0) & (q["min_dihedral_deg"] >= min_dihedral_deg) & (
        q["mean_ratio"] >= min_ratio
    ), q


def _bad_editable(x, cells, editable, min_dihedral_deg, min_ratio):
    """Indices of the editable cells under the floor (``_quality_ok`` of the editable cells only:
    the quality is per cell, so the indices are those of the whole mesh)."""
    candidates = np.flatnonzero(editable)
    if not len(candidates):
        return candidates
    ok, _ = _quality_ok(x, cells[candidates], min_dihedral_deg, min_ratio)
    return candidates[~ok]


class _NodeCells:
    """``node -> ascending list of the cells that have the node``: the lists a loop over every cell
    builds, taken from one sort of the cell array for the nodes asked."""

    def __init__(self, cells):
        flat = np.asarray(cells).ravel()
        order = np.argsort(flat, kind="stable")
        self._cell = order // np.asarray(cells).shape[1]
        self._node = flat[order]
        self._lists = {}

    def __getitem__(self, node):
        found = self._lists.get(node)
        if found is None:
            lo = np.searchsorted(self._node, node, "left")
            hi = np.searchsorted(self._node, node, "right")
            found = self._lists[node] = self._cell[lo:hi].tolist()
        return found


def flip_improve(x, cells, editable, min_dihedral_deg=4.0, min_ratio=0.04, rounds=4):
    """2-3 face flips and 3-2 edge flips that remove under-floor tetrahedra.

    Only cells with ``editable`` True take part; boundary faces of the editable set are never
    flipped (a flip only uses an interior face or an edge whose ring is all editable), so the
    surfaces and every other cell stay. Returns (cells, editable, number of flips)."""
    cells = np.array(cells)
    editable = np.array(editable, bool)
    flips = 0
    for _ in range(rounds):
        # only editable cells can be flipped: their quality is all that is looked at
        bad = _bad_editable(x, cells, editable, min_dihedral_deg, min_ratio)
        if not len(bad):
            break
        alive = np.ones(len(cells), bool)
        new_cells = []
        node_cells = _NodeCells(cells)  # all cells: a flip must see every neighbor
        for b in bad:
            if not alive[b]:
                continue
            done = False
            # 2-3 flips through each face
            for k in range(4):
                face = np.delete(cells[b], k)
                apex = cells[b][k]
                nb = (
                    set(node_cells[int(face[0])])
                    & set(node_cells[int(face[1])])
                    & set(node_cells[int(face[2])])
                )
                nb = [c for c in nb if c != b]
                if len(nb) != 1 or not editable[nb[0]] or not alive[nb[0]]:
                    continue
                o = nb[0]
                other = next(v for v in cells[o] if v not in face)
                trial = np.array(
                    [
                        [apex, other, face[0], face[1]],
                        [apex, other, face[1], face[2]],
                        [apex, other, face[2], face[0]],
                    ]
                )
                p = x[trial]
                vol = np.einsum(
                    "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
                )
                trial[vol < 0] = trial[vol < 0][:, [1, 0, 2, 3]]
                good, _ = _quality_ok(x, trial, min_dihedral_deg, min_ratio)
                v_old = sum(abs(np.linalg.det(x[cells[c]][1:] - x[cells[c]][0])) for c in (b, o))
                v_new = sum(abs(np.linalg.det(x[t][1:] - x[t][0])) for t in trial)
                if good.all() and abs(v_new - v_old) < 1e-9 * v_old + 1e-12:
                    alive[b] = alive[o] = False
                    new_cells.append(trial)
                    done = True
                    break
            if done:
                flips += 1
                continue
            # 3-2 flips around each edge of the bad cell
            for a_, b_ in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                ea, eb = int(cells[b][a_]), int(cells[b][b_])
                ring = list(set(node_cells[ea]) & set(node_cells[eb]))
                if len(ring) != 3 or not all(editable[c] and alive[c] for c in ring):
                    continue
                allv = np.concatenate([cells[c] for c in ring])
                others, count = np.unique(allv[(allv != ea) & (allv != eb)], return_counts=True)
                if len(others) != 3 or (count != 2).any():  # closed ring: an interior edge
                    continue
                others = others.tolist()
                trial = np.array([[ea, *others], [eb, *others]])
                p = x[trial]
                vol = np.einsum(
                    "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
                )
                trial[vol < 0] = trial[vol < 0][:, [1, 0, 2, 3]]
                good, _ = _quality_ok(x, trial, min_dihedral_deg, min_ratio)
                # the edge must be interior to the ring: total volume preserved
                vol_ring = sum(
                    abs(np.linalg.det(np.c_[x[cells[c]][1:] - x[cells[c]][0]])) for c in ring
                )
                vol_new = sum(abs(np.linalg.det(np.c_[x[t][1:] - x[t][0]])) for t in trial)
                if good.all() and abs(vol_new - vol_ring) < 1e-9 * max(vol_ring, 1e-30) + 1e-12:
                    for c in ring:
                        alive[c] = False
                    new_cells.append(trial)
                    flips += 1
                    break
        if not new_cells:
            break
        add = np.vstack(new_cells)
        cells = np.vstack([cells[alive], add])
        editable = np.r_[editable[alive], np.ones(len(add), bool)]
    return cells, editable, flips


def obstacle_clearance(points, directions, obs_pts, obs_tris, reach=15.0):
    """Distance along ``directions`` from each point to the first obstacle triangle (inf if none
    within ``reach``)."""
    tri_pts = obs_pts[obs_tris]
    tc = cKDTree(tri_pts.mean(1))
    out = np.full(len(points), np.inf)
    for i, (p, dv) in enumerate(zip(points, directions, strict=True)):
        near = tc.query_ball_point(p + 0.5 * reach * dv, 0.5 * reach + 6.0)
        if near:
            out[i] = _ray_hits(p, dv[None], tri_pts[near])[0]
    return out


def limit_thickness(
    points, normals, thickness, triangles, obs_pts, obs_tris, margin=0.4, t_min=1.2, smoothing=3
):
    """Wall thickness reduced where the outer surface would reach other tissue; where even
    ``t_min`` does not fit, the inner surface moves inward by the shortfall. Returns
    (thickness, inner shift along -normal, clearance)."""
    clear = obstacle_clearance(points, normals, obs_pts, obs_tris)
    room = clear - margin
    t = np.minimum(thickness, np.maximum(room, t_min))
    t = np.minimum(t, hull_sac.smooth_field(t, triangles, smoothing))
    shift = np.clip(t_min - room, 0, None)
    shift[~np.isfinite(shift)] = 0
    shift = np.maximum(shift, hull_sac.smooth_field(shift, triangles, smoothing))
    return t, shift, clear


def local_retet(x, cells, region, switches="pYq1.3Q"):
    """Re-tetrahedralise a set of cells with TetGen, keeping its boundary faces (Steiner points
    only inside). Returns (new node coordinates appended to ``x``, new cells) or None."""
    import tetgen

    from .joint_remesh import _FACES

    sub = cells[region]
    f = np.concatenate([sub[:, list(k)] for k in _FACES])
    key = np.sort(f, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    bnd = f[cnt[inv.ravel()] == 1]
    used, loc = np.unique(bnd, return_inverse=True)
    if np.setdiff1d(np.unique(sub), used).size:
        return None  # an interior node of the region would be lost
    try:
        nodes, elems = tetgen.TetGen(x[used], loc.reshape(-1, 3)).tetrahedralize(switches=switches)[
            :2
        ]
    except RuntimeError:
        return None
    nodes, elems = np.asarray(nodes), np.asarray(elems, np.int64)
    gid = np.r_[used, len(x) + np.arange(len(nodes) - len(used))]
    xn = np.vstack([x, nodes[len(used) :]])
    return xn, gid[elems]


def retet_bad(x, cells, editable, min_dihedral_deg=4.0, min_ratio=0.04, grow=3):
    """Replace the star of each under-floor editable cell by a local TetGen mesh when that
    removes it; the star grows by node rings until it works (``grow`` rings at most)."""
    cells = np.array(cells)
    editable = np.array(editable, bool)
    fixed = 0
    for _ in range(12):
        bad = _bad_editable(x, cells, editable, min_dihedral_deg, min_ratio)
        if not len(bad):
            break
        for b in bad:
            if b >= len(cells):
                continue
            region = np.zeros(len(cells), bool)
            region[b] = True
            for _ in range(grow):
                # grow by face neighbors: every node of the region stays on its boundary
                fk = {
                    tuple(sorted(f))
                    for c in cells[region]
                    for f in (c[[1, 2, 3]], c[[0, 2, 3]], c[[0, 1, 3]], c[[0, 1, 2]])
                }
                cand = np.flatnonzero(np.isin(cells, np.unique(cells[region])).sum(1) >= 3)
                for c in cand:
                    if any(
                        tuple(sorted(f)) in fk
                        for f in (
                            cells[c][[1, 2, 3]],
                            cells[c][[0, 2, 3]],
                            cells[c][[0, 1, 3]],
                            cells[c][[0, 1, 2]],
                        )
                    ):
                        region[c] = True
                region &= editable
                res = local_retet(x, cells, region)
                if res is not None:
                    xn, new = res
                    p = xn[new]
                    vol = np.einsum(
                        "ij,ij->i",
                        np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]),
                        p[:, 3] - p[:, 0],
                    )
                    new[vol < 0] = new[vol < 0][:, [1, 0, 2, 3]]
                    good, _ = _quality_ok(xn, new, min_dihedral_deg, min_ratio)
                    if good.all():
                        x = xn
                        cells = np.vstack([cells[~region], new])
                        editable = np.r_[editable[~region], np.ones(len(new), bool)]
                        fixed += 1
                        break
            break  # indices changed; recompute the bad list
    return x, cells, editable, fixed


# ----------------------------------------------------------------------------- surface bumps
def _boundary_rings(x, cells):
    from .joint_remesh import boundary_faces

    b, _ = boundary_faces(cells)
    fn = np.cross(x[b[:, 1]] - x[b[:, 0]], x[b[:, 2]] - x[b[:, 0]])
    vn = np.zeros_like(x)
    np.add.at(vn, b.ravel(), np.repeat(fn, 3, 0))
    nb = {}
    for f in b.tolist():
        for i in range(3):
            nb.setdefault(f[i], set()).update((f[(i + 1) % 3], f[(i + 2) % 3]))
    return b, vn, nb


def _ring_heights(x, vn, nb, nodes):
    h, e = {}, {}
    for v in nodes:
        k = np.array(sorted(nb[v]))
        n = vn[v] / max(np.linalg.norm(vn[v]), 1e-30)
        h[v] = float(np.dot(x[v] - x[k].mean(0), n))
        e[v] = float(np.linalg.norm(x[k] - x[v], axis=1).mean())
    return h, e


def surface_bumps(x, cells, nodes=None, rel=0.3, rel_height=0.25):
    """One-element pits and spikes on the boundary.

    A node's height is its distance from the mean of its surface ring along its normal; on a
    smoothly curved surface the neighbors share that height, so the feature measure is the
    *excess* height over the mean height of the neighbors. A node is listed when that excess
    exceeds ``rel`` x its mean incident surface edge and its own height exceeds ``rel_height``
    x that edge (an isolated node standing out of a locally smooth surface). Returns dicts
    (node, valence, height_mm,
    excess_mm, edge_mm), restricted to ``nodes``."""
    _, vn, nb = _boundary_rings(x, cells)
    pick = sorted(nb) if nodes is None else [int(v) for v in nodes if int(v) in nb]
    ring = set(pick)
    for v in pick:
        ring.update(nb[v])
    h, e = _ring_heights(x, vn, nb, ring)
    out = []
    for v in pick:
        ex = h[v] - float(np.mean([h[k] for k in nb[v]]))
        if abs(ex) > rel * e[v] and abs(h[v]) > rel_height * e[v]:
            out.append(dict(node=v, valence=len(nb[v]), height_mm=h[v], excess_mm=ex, edge_mm=e[v]))
    return out


def flatten_bumps(x, cells, nodes, frozen, target_rel=0.1, min_dihedral_deg=4.0, min_ratio=0.04):
    """Move each bump node along its normal towards its ring until its height is at most
    ``target_rel`` x its edge, keeping every incident cell above the floor (bisection on the
    step). ``frozen`` nodes are skipped. Returns (x, list of (node, move_mm))."""
    x = np.array(x, float)
    _, vn, nb = _boundary_rings(x, cells)
    moved = []
    for v in nodes:
        if frozen[v] or v not in nb:
            continue
        k = np.array(sorted(nb[v]))
        e = np.linalg.norm(x[k] - x[v], axis=1).mean()
        n = vn[v] / max(np.linalg.norm(vn[v]), 1e-30)
        hh, _ = _ring_heights(x, vn, nb, set(nb[v]) | {v})
        h = hh[v] - float(np.mean([hh[j] for j in nb[v]]))
        need = h - np.sign(h) * target_rel * e
        star = np.flatnonzero((cells == v).any(1))
        p0 = x[v].copy()
        for frac in (1.0, 0.75, 0.5, 0.3):
            x[v] = p0 - frac * need * n
            ok, _ = _quality_ok(x, cells[star], min_dihedral_deg, min_ratio)
            if ok.all():
                moved.append((int(v), float(abs(frac * need))))
                break
        else:
            x[v] = p0
    return x, moved


def fair_bump_patches(
    x, cells, nodes, frozen, rings=2, rounds=20, step=0.5, min_dihedral_deg=4.0, min_ratio=0.04
):
    """Fair the surface patch around each bump node instead of the node alone.

    A one-element notch whose ring is itself uneven cannot be flattened node by node (the ring
    then becomes the bump). Every non-frozen boundary node within ``rings`` surface rings of a
    bump moves along its normal by ``step`` x its excess height over its ring's mean height
    (normal-only umbrella smoothing of the height, so the tangential spacing is kept), for
    ``rounds`` sweeps; each move is halved until its cells stay above the floor or dropped.
    Returns (x, report)."""
    x = np.array(x, float)
    x0 = x.copy()
    _, vn, nb = _boundary_rings(x, cells)
    patch = set()
    for v in nodes:
        if v not in nb:
            continue
        front = {int(v)}
        patch |= front
        for _ in range(rings):
            front = set().union(*(nb[k] for k in front)) - patch
            patch |= front
    patch = sorted(k for k in patch if not frozen[k])
    if not patch:
        return x, dict(patch_nodes=0, max_move_mm=0.0)
    star = {k: np.flatnonzero((cells == k).any(1)) for k in patch}
    for _ in range(rounds):
        _, vn, _ = _boundary_rings(x, cells)
        ring = set(patch).union(*(nb[k] for k in patch))
        h, _ = _ring_heights(x, vn, nb, ring)
        for k in patch:
            ex = h[k] - float(np.mean([h[j] for j in nb[k]]))
            n = vn[k] / max(np.linalg.norm(vn[k]), 1e-30)
            p0 = x[k].copy()
            for frac in (1.0, 0.5, 0.25):
                x[k] = p0 - frac * step * ex * n
                ok, _ = _quality_ok(x, cells[star[k]], min_dihedral_deg, min_ratio)
                if ok.all():
                    break
            else:
                x[k] = p0
    mv = np.linalg.norm(x - x0, axis=1)
    return x, dict(patch_nodes=len(patch), max_move_mm=float(mv.max()))


def repair_bumps(x, cells, nodes, frozen, rings=2, passes=3, force_rel=0.9):
    """Bump gate repair on the rebuilt surfaces ``nodes``: fair the patch around each bump
    (:func:`fair_bump_patches`); a bump the floor still pins (its interior cells, not its
    surface, block the move) is moved by ``force_rel`` x its excess towards its ring and its
    cells are repaired by flips and a local re-tet, which keeps every boundary face. Returns
    (x, cells, report); new Steiner nodes are appended to ``x``."""
    x = np.array(x, float)
    nodes = np.asarray(nodes)
    rep = dict(
        before=[(b["node"], round(b["excess_mm"], 3)) for b in surface_bumps(x, cells, nodes)]
    )
    for it in range(passes):
        bl = surface_bumps(x, cells, nodes)
        if not bl:
            break
        x, rep[f"fair{it}"] = fair_bump_patches(
            x, cells, [b["node"] for b in bl], frozen, rings=rings
        )
    bl = [b for b in surface_bumps(x, cells, nodes) if not frozen[b["node"]]]
    rep["forced"] = [b["node"] for b in bl]
    if bl:
        _, vn, _ = _boundary_rings(x, cells)
        for b in bl:
            v = b["node"]
            x[v] -= force_rel * b["excess_mm"] * vn[v] / np.linalg.norm(vn[v])
        editc = np.isin(cells, rep["forced"]).any(1) | (~frozen[cells]).all(1)
        cells, editc, rep["flips"] = flip_improve(x, cells, editc)
        x, cells, editc, rep["retet"] = retet_bad(x, cells, editc, grow=3)
    rep["after"] = [(b["node"], round(b["excess_mm"], 3)) for b in surface_bumps(x, cells, nodes)]
    return x, cells, rep


def relax_slivers(
    x,
    cells,
    frozen,
    is_heart,
    target_dihedral_deg=6.0,
    target_ratio=0.06,
    cap_heart_mm=0.2,
    cap_new_mm=0.5,
    normal_cap_rel=0.05,
    centre=None,
    radius_mm=None,
    rounds=6,
    samples=3000,
    seed=1,
):
    """Random-search node relaxation for cells below a target margin.

    Free nodes of those cells move inside a ball (``cap_heart_mm`` for nodes of the original
    heart, ``cap_new_mm`` for new nodes) around their start; boundary nodes move only within
    their tangent plane, up to ``normal_cap_rel`` x their mean surface edge along the normal,
    so the relaxation cannot raise a one-element bump. Optional ``centre``/``radius_mm`` limits
    the zone. Returns (x, report)."""
    from cardioforger.diagnostics.mesh_quality import tet_quality

    x = np.array(x, float)
    x0 = x.copy()
    _, vn, nb = _boundary_rings(x, cells)
    rng = np.random.default_rng(seed)
    for _ in range(rounds):
        ok, _ = _quality_ok(x, cells, target_dihedral_deg, target_ratio)
        bad = ~ok
        if centre is not None:
            bad &= np.linalg.norm(x[cells].mean(1) - centre, axis=1) < radius_mm
        bad = np.flatnonzero(bad)
        if not len(bad):
            break
        for v in np.unique(cells[bad]):
            if frozen[v]:
                continue
            cap = cap_heart_mm if is_heart[v] else cap_new_mm
            star = np.flatnonzero((cells == v).any(1))
            onb = v in nb
            if onb:
                n = vn[v] / max(np.linalg.norm(vn[v]), 1e-30)
                ncap = normal_cap_rel * np.linalg.norm(x[list(nb[v])] - x0[v], axis=1).mean()

            def score(p, v=v, star=star):
                x[v] = p
                pp = x[cells[star]]
                vol = np.einsum(
                    "ij,ij->i",
                    np.cross(pp[:, 1] - pp[:, 0], pp[:, 2] - pp[:, 0]),
                    pp[:, 3] - pp[:, 0],
                )
                if (vol <= 0).any():
                    return -1.0
                q = tet_quality(pp)
                return min(
                    q["min_dihedral_deg"].min() / target_dihedral_deg,
                    q["mean_ratio"].min() / target_ratio,
                )

            cur = x[v].copy()
            best = (score(cur), cur)
            for _ in range(samples):
                d = rng.normal(size=3)
                if onb:
                    dn = np.dot(d, n)
                    d -= dn * n
                    d *= cap * rng.random() ** 0.5 / max(np.linalg.norm(d), 1e-30)
                    d += n * ncap * (2 * rng.random() - 1)
                else:
                    d *= cap * rng.random() ** (1 / 3) / np.linalg.norm(d)
                p = x0[v] + d
                s = score(p)
                if s > best[0]:
                    best = (s, p)
            x[v] = best[1]
    mv = np.linalg.norm(x - x0, axis=1)
    moved = np.flatnonzero(mv > 1e-12)
    ok, q = _quality_ok(x, cells, target_dihedral_deg, target_ratio)
    rep = dict(
        moved_nodes=moved.tolist(),
        moved_heart_nodes=int(is_heart[moved].sum()),
        max_move_mm=float(mv.max()),
        below_target=int((~ok).sum()),
        min_dihedral_deg=float(q["min_dihedral_deg"].min()),
        min_ratio=float(q["mean_ratio"].min()),
    )
    return x, rep


def blunt_domes(
    x, cells, tree: VesselTree, movable, keep=0.35, min_dihedral_deg=4.0, min_ratio=0.04
):
    """Flatten the spherical blind ends of leaf ``round`` segments into low rounded caps.

    Every ``movable`` node beyond the end plane of such a segment moves back along the axis by
    ``(1 - keep) * sqrt(R^2 - rho^2)`` (R the end radius, rho the distance from the axis), so
    lumen and outer dome shift by the same amount and the wall keeps its axial thickness; the
    cap height becomes ``keep`` x the radius. ``keep`` grows in steps when a cell would fall
    below the floor. Returns (x, {segment: keep used})."""
    x = np.array(x, float)
    out = {}
    parents = {s.parent for s in tree.segments}
    for s in tree.segments:
        if s.end != "round" or s.name in parents:
            continue
        t_, _, _ = s.frames()
        pe, te, r = s.points[-1], t_[-1], float(s.sections[-1, 0])
        a = (x - pe) @ te
        rho = np.linalg.norm((x - pe) - a[:, None] * te, axis=1)
        sel = np.flatnonzero(
            movable & (a > 0) & (rho < r + 4.0) & (np.linalg.norm(x - pe, axis=1) < r + 6)
        )
        if not len(sel):
            continue
        aff = np.flatnonzero(np.isin(cells, sel).any(1))
        x0 = x[sel].copy()
        h = np.sqrt(np.clip(r * r - np.minimum(rho[sel], r) ** 2, 0, None))
        for k in (keep, keep + 0.15, keep + 0.3, 0.8, 1.0):
            shift = np.minimum((1 - k) * h, a[sel])
            x[sel] = x0 - shift[:, None] * te
            ok, _ = _quality_ok(x, cells[aff], min_dihedral_deg, min_ratio)
            if ok.all():
                out[s.name] = k
                break
        else:
            x[sel] = x0
    return x, out


def widen_limiter(f, triangles, dilate_rings=3, smooth_rounds=12):
    """A smooth, wide version of a move limiter ``f`` (1 = full move, 0 = none) on a surface:
    the restriction ``1 - f`` is dilated by ``dilate_rings`` neighbor maxima and smoothed by
    ``smooth_rounds`` neighbor averages, never below the original restriction. A neighbor
    that forces the wall back then gives a wide, smooth indentation instead of a node-scale
    wave."""
    from scipy.sparse import coo_matrix

    g = 1.0 - np.asarray(f, float)
    n = len(g)
    e = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    a = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    a = ((a + a.T) > 0).tocsr()
    for _ in range(dilate_rings):
        nb = a.multiply(g[None, :]).max(axis=1).toarray().ravel()
        g = np.maximum(g, nb)
    gs = hull_sac.smooth_field(g, triangles, smooth_rounds)
    return 1.0 - np.maximum(gs, 1.0 - np.asarray(f, float))


# ----------------------------------------------------------------------------- epicardium tags
CLOSED_SURFACES = ((130,), (131,), (132,), (133,), (175, 173, 176), (178, 174, 177))


def retag_epicardium(mesh, probe_mm=0.3, sac_path=True):
    """Tag-only epicardium repair (nodes, cells, labels and every other tag unchanged).

    (a) 160 triangles owned by a non-myocardial cell lose the tag (a passive vessel wall is
    id-less outside, as on the stubs). (b) Every boundary face owned by myocardium that the
    contract counts as uncovered (in no cavity surface or 160, not a vein-stub wall; in the sac
    path the bore walls 2401 count as covered) becomes 160 when a point ``probe_mm`` outside it
    lies outside every closed cavity and arterial lumen surface. Uncovered faces whose outside
    is inside a closed surface (voids enclosed by a lumen) are left and reported. Returns (mesh,
    report)."""
    import pyvista as pv

    from . import contract as K

    m = dict(mesh)
    x = m["nodes"] * 1e3

    def cand(mm):
        return K.CandidateMesh(
            **{
                k: mm[k]
                for k in (
                    "nodes",
                    "cells",
                    "labels",
                    "triangles",
                    "surface_ids",
                    "vessel_end_nodes",
                )
            },
            basis=None,
            source="retag",
        )

    labels = np.asarray(m["labels"])
    idx = K._Index(cand(m))
    t160 = m["surface_ids"] == K.EPICARDIUM
    f, fi = idx.find(m["triangles"][t160])
    bad = np.zeros(len(m["triangles"]), bool)
    own_lab = np.full(int(t160.sum()), -1)
    own_lab[f == 1] = labels[idx.owner[fi[f == 1]]]
    bad[np.flatnonzero(t160)[~np.isin(own_lab, K.MYOCARDIUM)]] = True
    removed = m["triangles"][bad]
    for k in ("triangles", "surface_ids", "closure_copy"):
        m[k] = m[k][~bad]
    covered = np.zeros(len(idx.faces), bool)
    for sid in (*K.CAVITY_SURFACES, K.EPICARDIUM) + ((193, 2401) if sac_path else ()):
        t = m["triangles"][m["surface_ids"] == sid]
        if len(t):
            ff, fa = idx.find(t)
            covered[fa[ff == 1]] = True
    outer = idx.boundary & np.isin(labels[idx.owner], K.MYOCARDIUM)
    free = outer & ~covered
    marked = np.zeros(len(idx.faces), bool)
    ff, fa = idx.find(m["triangles"])
    marked[fa[ff == 1]] = True
    passive = idx.boundary & (labels[idx.owner] == 40) & ~marked
    stub = K._stub_wall_faces(cand(m), idx, free | passive)
    o = np.flatnonzero(free & ~stub)
    faces = idx.faces[o].copy()
    p = x[faces]
    c = p.mean(1)
    nrm = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    nrm /= np.linalg.norm(nrm, axis=1)[:, None]
    own_c = x[m["cells"][idx.owner[o]]].mean(1)
    flip = np.einsum("ij,ij->i", c - own_c, nrm) < 0
    faces[flip] = faces[flip][:, [0, 2, 1]]  # outward, as 160 (the contact master) must be
    nrm[flip] *= -1
    probe = pv.PolyData(c + probe_mm * nrm)
    enclosed = np.zeros(len(o), bool)
    for sids in CLOSED_SURFACES:
        t = m["triangles"][np.isin(m["surface_ids"], sids)]
        if not len(t):
            continue
        _, first = np.unique(np.sort(t, 1), axis=0, return_index=True)
        t = t[np.sort(first)]
        surf = pv.PolyData(x, np.c_[np.full(len(t), 3), t].ravel())
        sel = probe.select_enclosed_points(surf, tolerance=0.0, check_surface=False)
        enclosed |= sel["SelectedPoints"].astype(bool)
    add = faces[~enclosed]
    m["triangles"] = np.vstack([m["triangles"], add])
    m["surface_ids"] = np.r_[m["surface_ids"], np.full(len(add), K.EPICARDIUM)]
    m["closure_copy"] = np.r_[m["closure_copy"], np.zeros(len(add), bool)]
    rep = dict(
        removed_160_on_non_myocardium=len(removed),
        removed_at_mm=[np.round(x[r].mean(0), 1).tolist() for r in removed],
        uncovered_before=len(o),
        tagged_160=len(add),
        left_enclosed_by_lumen_or_cavity=int(enclosed.sum()),
        enclosed_by_label={
            int(a): int(b)
            for a, b in zip(
                *np.unique(labels[idx.owner[o[enclosed]]], return_counts=True), strict=True
            )
        },
    )
    return m, rep
