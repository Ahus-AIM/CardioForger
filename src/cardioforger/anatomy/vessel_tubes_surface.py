"""An artery tube against the heart, on the tube's actual surface.

A tube is a cylinder of lumen radius ``r`` and wall ``w`` about its centerline (not a chain of
spheres: a sphere reaches sideways and backwards past the ring where the tube starts). Rings of
``RING_POINTS`` points at ``r`` (the lumen surface) and at ``r + w`` (the outer surface) normal to
the centerline, at every node of every frame, are tested against the neighbors.

**What is painted.** The scanner layer writes a vessel only into background voxels: native heart
tissue (wall, valve block) and chamber blood always win over a vessel, and where two tubes
overlap the wall of each is written after both lumens, so a wall always separates their bloods.
Where a tube overlaps the heart by a millimetre the result is intact native wall beside a
flattened artery, which is the anatomy of an artery lying on an atrium: that is not a fault.

* ``blood_lumen``: the lumen surface inside the blood of another chamber or of the other root
  (closed cavity surfaces, ray parity); ``blood_outer_beyond_native``: the outer surface deeper
  in such blood than the native root's own outer wall (the same rings on its lumen sections);
* ``separation``: the distance of every lumen point from each other blood, against the required
  one (the native root's own minimum over the part the tube replaces, at most the tube's wall,
  less ``TOLERANCE_MM``, never under ``MIN_SEPARATION_MM``; the root's own distance where that is
  nearer than the floor);
* ``tissue_lumen`` (``tube_lumen_in_tissue``): the lumen inside the cells of another structure's
  wall or valve block (point in tetrahedron); ``wall_tissue`` (``tube_wall_in_tissue``): the
  outer surface deeper in them than the native root's own outer wall.

Depth is the distance to the boundary of the structure (the cavity surface; the boundary faces
of the structure's tetrahedra).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy.device_constants import module_table

PROVISIONAL = (
    "provisional figures of 6 December 2026, set on five models (cases 532, 748, 853, the 29 "
    "November model and the default), to be revisited"
)
"""``PINCH_LIMIT``, ``TOLERANCE_MM`` and ``MIN_SEPARATION_MM`` are not measured limits of a
population: they were set on five models and are recorded as such (``figures``)."""
RING_POINTS = 32
"""Points per ring: the sagitta of a 12-gon of radius 10 mm is 0.34 mm, more than the 0.25 mm
tolerance; at 32 it is 0.05 mm."""
TOLERANCE_MM = 0.25
PINCH_LIMIT = 1.0 / 3.0
"""The largest share of a section that is not painted as the tube's blood, at any ring."""
OTHER_STEP_MM = 0.5
"""Spacing of the samples of the centreline of another tube."""
DISC_ANNULI = 6
DISC_POINTS = 24
MIN_SEPARATION_MM = 0.75
"""Half a 1.5 mm voxel: a wall thinner than this between a lumen and another blood cannot be
resolved in the scene and the bloods read as joined."""


def figures():
    """The gate's provisional figures, as the record of a build carries them."""
    return {
        "pinch_limit": PINCH_LIMIT,
        "tolerance_mm": TOLERANCE_MM,
        "min_separation_mm": MIN_SEPARATION_MM,
        "status": PROVISIONAL,
    }


def ring_points(x, radius, k=RING_POINTS):
    """Points [F,N,k,3] on circles of ``radius`` [F,N] about the centerline nodes ``x`` [F,N,3], in
    the planes normal to the centerline."""
    t = np.gradient(x, axis=1)
    t = t / np.maximum(np.linalg.norm(t, axis=-1, keepdims=True), 1e-12)
    helper = np.where(np.abs(t[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    u = np.cross(t, helper)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = np.cross(t, u)
    a = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    around = (
        np.cos(a)[None, None, :, None] * u[:, :, None]
        + np.sin(a)[None, None, :, None] * v[:, :, None]
    )
    return x[:, :, None] + np.asarray(radius)[:, :, None, None] * around


_CORNERS = {}
_CORNERS_KEPT = 256


def _on_device(corners, device, resident):
    """``corners`` [T,3,3] as a float64 tensor on ``device``. ``resident``: uploaded once per array
    (the gate asks about the same few cavity meshes thousands of times, and every upload from host
    memory waits for the device); the array is kept, so its id stays its own, and has to stay
    unchanged."""
    if not resident:
        return torch.as_tensor(np.asarray(corners), dtype=torch.float64, device=device)
    key = (id(corners), str(device))
    hit = _CORNERS.get(key)
    if hit is None or hit[0] is not corners:
        if len(_CORNERS) >= _CORNERS_KEPT:
            _CORNERS.clear()
        hit = _CORNERS[key] = (
            corners,
            torch.as_tensor(np.asarray(corners), dtype=torch.float64, device=device),
        )
    return hit[1]


EPS = 1e-30
SLIVER = 1e-12
"""A triangle whose squared sine of the angle at its first corner is below this (a collapsed sliver,
a line or a point) has no face: its distance is that to its edges. The barycentric test of such a
triangle is round-off and put the nearest point at its first corner."""


def distance_to_mesh(points, corners, device="cpu", chunk=256, resident=False):
    """Smallest distance [P] of ``points`` [P,3] to the triangles ``corners`` [T,3,3] (closest
    point on each triangle, Ericson's regions, on ``device``)."""
    p = torch.as_tensor(np.asarray(points), dtype=torch.float64, device=device)
    c = _on_device(corners, device, resident)
    a, b, cc = c[:, 0], c[:, 1], c[:, 2]
    ab, ac = b - a, cc - a
    edge2 = (ab * ab).sum(1) * (ac * ac).sum(1)
    out = []
    for start in range(0, len(p), chunk):
        q = p[start : start + chunk, None, :]
        ap = q - a[None]
        d1, d2 = (ab[None] * ap).sum(2), (ac[None] * ap).sum(2)
        bp = q - b[None]
        d3, d4 = (ab[None] * bp).sum(2), (ac[None] * bp).sum(2)
        cp = q - cc[None]
        d5, d6 = (ab[None] * cp).sum(2), (ac[None] * cp).sum(2)
        va, vb, vc = d3 * d6 - d5 * d4, d5 * d2 - d1 * d6, d1 * d4 - d3 * d2
        # the projection onto the plane of the face, inside it or not
        area2 = va + vb + vc  # squared twice the area
        denom = area2.clamp(min=EPS)
        v, w = vb / denom, vc / denom
        u = 1.0 - v - w
        inside = (u >= 0) & (v >= 0) & (w >= 0) & (area2 > SLIVER * edge2[None])

        # outside the face: the closest of the three clamped edges
        def edge(p0, e, t_num, t_den):
            t = (t_num / t_den.clamp(min=EPS)).clamp(0.0, 1.0)
            return p0[None] + t[..., None] * e[None]

        e_ab = edge(a, ab, d1, d1 - d3)
        e_ac = edge(a, ac, d2, d2 - d6)
        bc = cc - b
        e_bc = edge(b, bc, (d4 - d3), (d4 - d3) + (d5 - d6))
        face = a[None] + v[..., None] * ab[None] + w[..., None] * ac[None]
        best = torch.full(inside.shape, float("inf"), dtype=torch.float64, device=p.device)
        for cand in (e_ab, e_ac, e_bc):
            best = torch.minimum(best, (q - cand).norm(dim=2))
        dist = torch.where(inside, (q - face).norm(dim=2), best)
        out.append(dist.min(1).values)
    return torch.cat(out).cpu().numpy()


RAY = (1.0, 1.23e-4, 2.71e-4)
"""Direction of the parity ray: along +x, tilted by amounts no mesh has an edge or vertex on, so
that a ray through a shared edge of two triangles is not counted twice."""


def in_closed_mesh(points, corners, device="cpu", chunk=4096, resident=False):
    """Whether each of ``points`` [P,3] lies inside the closed triangle mesh of ``corners`` [T,3,3]
    (ray parity, Moeller-Trumbore); a bool array [P]."""
    p = torch.as_tensor(np.asarray(points), dtype=torch.float64, device=device)
    c = _on_device(corners, device, resident)
    d = module_table("vessel_tubes_surface.ray", RAY, device, torch.float64)
    a, e1, e2 = c[:, 0], c[:, 1] - c[:, 0], c[:, 2] - c[:, 0]
    h = torch.cross(d.expand_as(e2), e2, dim=1)
    det = (e1 * h).sum(1)
    ok = det.abs() > 1e-14
    inv = torch.where(ok, 1.0 / torch.where(ok, det, torch.ones_like(det)), torch.zeros_like(det))
    out = []
    for start in range(0, len(p), chunk):
        s = p[start : start + chunk, None, :] - a[None]  # [P,T,3]
        u = (s * h[None]).sum(2) * inv[None]
        q = torch.cross(s, e1[None].expand_as(s), dim=2)
        v = (q * d).sum(2) * inv[None]
        t = (e2[None] * q).sum(2) * inv[None]
        hit = ok[None] & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 0)
        out.append((hit.sum(1) % 2) == 1)
    return torch.cat(out).cpu().numpy()


class TissueIndex:
    """Point-in-tetrahedron containment in the cells of each structure, per frame, with the depth
    of a contained point below the structure's boundary (distance to the boundary faces)."""

    CANDIDATES = 10

    def __init__(self, cells, group_cells, positions_mm):
        self.cells = np.asarray(cells)
        self.positions = positions_mm
        self.group = {n: np.asarray(ids) for n, ids in group_cells.items() if len(ids)}
        self.boundary = {}
        for name, ids in self.group.items():
            tet = self.cells[ids]
            faces = tet[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
            faces = np.sort(faces, axis=1)
            unique, count = np.unique(faces, axis=0, return_counts=True)
            self.boundary[name] = unique[count == 1]
        self._frame = {}

    def _prepare(self, name, f):
        key = (name, f)
        if key not in self._frame:
            x = self.positions[f]
            tet = x[self.cells[self.group[name]]]
            tri = x[self.boundary[name]]
            samples = np.concatenate([tri.mean(1), tri.reshape(-1, 3)])
            self._frame[key] = (cKDTree(tet.mean(1)), tet, cKDTree(samples))
        return self._frame[key]

    def _contained(self, name, f, points):
        """``(inside [P], candidate cells [P,k], boundary tree)`` of ``points`` in the cells of
        structure ``name`` at frame ``f``."""
        points = np.asarray(points)
        tree, tet, boundary = self._prepare(name, f)
        k = min(self.CANDIDATES, len(tet))
        _, near = tree.query(points, k=k)
        near = near.reshape(len(points), k)
        v = tet[near]  # [P,k,4,3]
        edges = np.stack(
            [v[:, :, 1] - v[:, :, 0], v[:, :, 2] - v[:, :, 0], v[:, :, 3] - v[:, :, 0]], axis=-1
        )
        det = np.linalg.det(edges)
        ok = np.abs(det) > 1e-12
        rhs = (points[:, None, :] - v[:, :, 0])[..., None]
        lam = np.linalg.solve(np.where(ok[..., None, None], edges, np.eye(3)), rhs)[..., 0]
        inside = ok & (lam >= -1e-9).all(-1) & (lam.sum(-1) <= 1 + 1e-9)
        return inside, near, boundary

    def contains(self, name, f, points):
        """Bool [P]: ``points`` inside a cell of structure ``name`` at frame ``f``."""
        return self._contained(name, f, points)[0].any(1)

    def depth(self, name, f, points, with_cell=False):
        """Depth [P] (mm) of ``points`` below the boundary of structure ``name`` at frame ``f``
        (0 where a point is not inside one of its cells); with ``with_cell`` also the id of the
        cell [P] (-1 outside)."""
        points = np.asarray(points)
        inside, near, boundary = self._contained(name, f, points)
        hit = inside.any(1)
        out = np.zeros(len(points))
        if hit.any():
            out[hit] = boundary.query(points[hit])[0]
        if not with_cell:
            return out
        cell = np.full(len(points), -1)
        first = np.argmax(inside, axis=1)
        cell[hit] = self.group[name][near[np.arange(len(points)), first]][hit]
        return out, cell


def native_surface_points(centre_mm, radius_mm, axis_mm, k=RING_POINTS):
    """Points [F,S*k,3] on circles of ``radius_mm`` [S,F] about ``centre_mm`` [S,F,3] normal to
    ``axis_mm`` [S,F,3]: the native root's sections at S stations, frame by frame."""
    c = np.asarray(centre_mm)
    n = np.asarray(axis_mm)
    s, f = c.shape[:2]
    n = n / np.linalg.norm(n, axis=-1, keepdims=True)
    helper = np.where(np.abs(n[..., :1]) < 0.9, np.array([1.0, 0, 0]), np.array([0.0, 1, 0]))
    u = np.cross(n, helper)
    u /= np.linalg.norm(u, axis=-1, keepdims=True)
    v = np.cross(n, u)
    a = np.linspace(0.0, 2.0 * np.pi, k, endpoint=False)
    r = np.asarray(radius_mm)
    pts = c[:, :, None] + r[:, :, None, None] * (
        np.cos(a)[None, None, :, None] * u[:, :, None]
        + np.sin(a)[None, None, :, None] * v[:, :, None]
    )  # [S,F,k,3]
    return pts.transpose(1, 0, 2, 3).reshape(f, s * k, 3)


class SurfaceGate:
    """The two tiers for one artery. ``tissue``: a ``TissueIndex`` of the neighbors' walls and
    valve blocks; ``cavities``: ``{name: [per frame corners [T,3,3]]}`` of the closed blood
    surfaces (``samples``: ``{name: points}`` for the depth, ``retained``: ``{name: f(points, f)}``
    where only part of a cavity counts); ``native_blood`` / ``native_tissue``: the deepest the
    native root's outer wall reaches into each cavity / structure over the part its tube
    replaces."""

    def __init__(
        self,
        tissue,
        cavities,
        samples,
        native_blood,
        native_tissue,
        device,
        retained=None,
        triangles=None,
    ):
        self.tissue = tissue
        self.cavities = cavities
        self.triangles = triangles if triangles is not None else cavities
        self.native_separation = {}
        self.depth_trees = {n: cKDTree(p) for n, p in samples.items()}
        self.native_blood, self.native_tissue = native_blood, native_tissue
        self.device = device
        self.retained = retained or {}

    def blood_depth(self, points_by_frame):
        """``{cavity: deepest point (mm)}`` of per-frame points [F][P,3] inside each cavity."""
        out = {}
        for name, frames in self.cavities.items():
            deepest = 0.0
            for f, corners in enumerate(frames):
                pts = points_by_frame[f]
                inside = in_closed_mesh(pts, corners, self.device, resident=True)
                if name in self.retained and inside.any():
                    inside &= self.retained[name](pts, f)
                if inside.any():
                    deepest = max(
                        deepest, float(self.depth_trees[name].query(pts[inside])[0].max())
                    )
            out[name] = deepest
        return out

    def separation(self, points_by_frame):
        """``{cavity: (smallest distance (mm) of the points to the surface of that blood, frame,
        point)}``: the surface of the other root's blood only where it stays (``triangles``)."""
        out = {}
        for name, frames in self.triangles.items():
            best = (np.inf, 0, 0)
            for f, corners in enumerate(frames):
                if len(corners) == 0:
                    continue
                d = distance_to_mesh(points_by_frame[f], corners, self.device, resident=True)
                k = int(np.argmin(d))
                if d[k] < best[0]:
                    best = (float(d[k]), f, k)
            out[name] = best
        return out

    def tissue_depth(self, points_by_frame, detail=None):
        """``{structure: deepest point (mm)}`` of per-frame points inside each structure's cells;
        the frame, point index and cell of each deepest point go to ``detail`` when it is a dict."""
        out = {}
        for name in self.tissue.group:
            best = 0.0
            for f, p in enumerate(points_by_frame):
                d, cell = self.tissue.depth(name, f, p, with_cell=True)
                k = int(np.argmax(d))
                if d[k] > best:
                    best = float(d[k])
                    if detail is not None:
                        detail[name] = {
                            "frame": f,
                            "point": k,
                            "cell": int(cell[k]),
                            "depth_mm": best,
                        }
            out[name] = best
        return out

    def required_separation(self, names, wall_mm):
        """``{blood: required distance (mm)}`` of the lumen from each blood: the native root's own
        minimum, at most the tube's wall, less the tolerance, and not under ``MIN_SEPARATION_MM``;
        where the heart's own lumen is nearer than that floor (the two roots touch) the root's own
        distance: the tube cannot be asked for more than the heart has."""
        required = {}
        for n in names:
            native = self.native_separation.get(n, (0.0,))[0]
            required[n] = (
                native
                if native < MIN_SEPARATION_MM
                else max(min(native, wall_mm) - TOLERANCE_MM, MIN_SEPARATION_MM)
            )
        return required

    def profile(self, x, radius, wall):
        """Per node of a static or moving centerline (nodes ``x`` [F,N,3]) the worst of the tier A
        measures over the beat, in mm, as arrays [N]: ``blood_lumen`` (lumen surface in another
        blood), ``outer_beyond_native``, ``separation_short`` (as ``evaluate``'s violation, 0 where
        met) and ``tier_a`` (their maximum), ``tissue_lumen`` (tier B). Where along a vessel the
        measures fail, not only that they do."""
        lumen, outer = ring_points(x, radius), ring_points(x, radius + wall)
        frames, n, k = lumen.shape[:3]
        by_node = lambda a: np.asarray(a).reshape(n, k).max(1)  # noqa: E731
        blood = np.zeros(n)
        beyond = np.zeros(n)
        tissue = np.zeros(n)
        nearest = {name: np.full(n, np.inf) for name in self.triangles}
        for f in range(frames):
            lp, op = lumen[f].reshape(-1, 3), outer[f].reshape(-1, 3)
            for name, corners in self.cavities.items():
                for pts, target, base in (
                    (lp, blood, 0.0),
                    (op, beyond, self.native_blood.get(name, 0.0)),
                ):
                    inside = in_closed_mesh(pts, corners[f], self.device, resident=True)
                    if name in self.retained and inside.any():
                        inside &= self.retained[name](pts, f)
                    depth = np.zeros(len(pts))
                    if inside.any():
                        depth[inside] = self.depth_trees[name].query(pts[inside])[0]
                    np.maximum(target, by_node(np.maximum(depth - base, 0.0)), out=target)
            for name, frames_corners in self.triangles.items():
                if len(frames_corners[f]):
                    d = (
                        distance_to_mesh(lp, frames_corners[f], self.device, resident=True)
                        .reshape(n, k)
                        .min(1)
                    )
                    nearest[name] = np.minimum(nearest[name], d)
            for name in self.tissue.group:
                np.maximum(tissue, by_node(self.tissue.depth(name, f, lp)), out=tissue)
        required = self.required_separation(nearest, float(np.mean(wall)))
        short = np.zeros(n)
        for name, d in nearest.items():
            short = np.maximum(
                short, np.where(d >= required[name], 0.0, required[name] - d + TOLERANCE_MM)
            )
        return {
            "blood_lumen": blood,
            "outer_beyond_native": beyond,
            "separation_short": short,
            "tissue_lumen": tissue,
            "tier_a": np.maximum.reduce([blood, beyond, short]),
        }

    def set_other_tubes(self, tubes):
        """The tubes already chosen, as ``[(x [F,M,3], outer radius [F,M]), ...]`` (chest mm):
        where a lumen lies inside one of them (its lumen or wall) it is not painted as this
        tube's blood."""
        self._others = []
        for x, outer in tubes:
            frames = []
            for f in range(len(x)):
                steps = np.maximum(
                    np.ceil(np.linalg.norm(np.diff(x[f], axis=0), axis=1) / OTHER_STEP_MM), 1
                ).astype(int)
                pts, rad = [x[f][:1]], [outer[f][:1]]
                for i, k in enumerate(steps):
                    t = (np.arange(1, k + 1) / k)[:, None]
                    pts.append(x[f][i] + t * (x[f][i + 1] - x[f][i]))
                    rad.append(outer[f][i] + t[:, 0] * (outer[f][i + 1] - outer[f][i]))
                frames.append((cKDTree(np.concatenate(pts)), np.concatenate(rad)))
            self._others.append(frames)

    def painted_elsewhere(self, f, points):
        """Bool [P]: the points of frame ``f`` that are not painted as this tube's blood: inside
        the cells of a neighbor's wall or valve block, inside the blood of another chamber (or of
        the other root where it stays), inside another tube (its lumen or wall). The scanner layer
        writes only into background voxels, so native heart tissue and chamber blood win over a
        vessel, and the tubes of earlier precedence over a later one."""
        inside = np.zeros(len(points), bool)
        for name in self.tissue.group:
            inside |= self.tissue.contains(name, f, points)
        for name, frames in self.cavities.items():
            hit = in_closed_mesh(points, frames[f], self.device, resident=True)
            if name in self.retained and hit.any():
                hit &= self.retained[name](points, f)
            inside |= hit
        for frames in getattr(self, "_others", []):
            tree, rad = frames[f]
            d, j = tree.query(points)
            inside |= d < rad[j]
        return inside

    def lost_fraction(self, x, radius, nodes=None):
        """``(worst fraction, frame, node)`` of the lumen section that is not painted as this
        tube's blood (``painted_elsewhere``), over all frames and the first ``nodes`` nodes. Rings
        whose lumen circle touches no such place are not sampled; the others by ``DISC_ANNULI``
        equal-area annuli of ``DISC_POINTS`` points."""
        worst = (0.0, 0, 0)
        n = x.shape[1] if nodes is None else min(nodes, x.shape[1])
        ring = ring_points(x, radius)[:, :n]
        k = ring.shape[2]
        for f in range(x.shape[0]):
            flagged = self.painted_elsewhere(f, ring[f].reshape(-1, 3))
            rows = np.nonzero(flagged.reshape(n, k).any(1))[0]
            if not len(rows):
                continue
            hit = np.zeros((len(rows), DISC_ANNULI * DISC_POINTS), bool)
            for i in range(DISC_ANNULI):
                share = np.sqrt((i + 0.5) / DISC_ANNULI)
                disc = ring_points(x[f : f + 1], radius[f : f + 1] * share, DISC_POINTS)[0][rows]
                inside = self.painted_elsewhere(f, disc.reshape(-1, 3))
                hit[:, i * DISC_POINTS : (i + 1) * DISC_POINTS] = inside.reshape(len(rows), -1)
            frac = hit.mean(1)
            j = int(np.argmax(frac))
            if frac[j] > worst[0]:
                worst = (float(frac[j]), f, int(rows[j]))
        return worst

    def evaluate(self, x, radius, wall, pinch_nodes=None):
        """The depths of a tube (nodes ``x`` [F,N,3], lumen radius and wall [F,N]) and the two tiers
        in mm: ``blood_lumen``, ``blood_outer`` and ``tissue_lumen``, ``tissue_outer`` per
        structure, ``tier_a`` and ``tier_b``."""
        lumen = ring_points(x, radius)
        outer = ring_points(x, radius + wall)
        by_frame = lambda a: [a[f].reshape(-1, 3) for f in range(len(a))]  # noqa: E731
        blood_lumen = self.blood_depth(by_frame(lumen))
        blood_outer = self.blood_depth(by_frame(outer))
        sep = self.separation(by_frame(lumen))
        detail = {}
        tissue_lumen = self.tissue_depth(by_frame(lumen), detail)
        tissue_outer = self.tissue_depth(by_frame(outer))
        outer_over_native = {
            n: max(0.0, d - self.native_blood.get(n, 0.0)) for n, d in blood_outer.items()
        }
        wall_over_native = {
            n: max(0.0, d - self.native_tissue.get(n, 0.0)) for n, d in tissue_outer.items()
        }
        required = self.required_separation(sep, float(np.mean(wall)))
        short = {
            n: 0.0 if sep[n][0] >= required[n] else required[n] - sep[n][0] + TOLERANCE_MM
            for n in sep
        }
        lost, lost_f, lost_n = self.lost_fraction(x, radius, pinch_nodes)
        # a section pinched by more than a third no longer reads as a patent artery: the width
        # of the lumen lost beyond the third (a diameter fraction), plus the tolerance, is the
        # violation
        pinch = (
            TOLERANCE_MM + (lost - PINCH_LIMIT) * 2.0 * float(radius[lost_f, lost_n])
            if lost > PINCH_LIMIT
            else 0.0
        )
        tier_a = max(
            [*blood_lumen.values(), *outer_over_native.values(), *short.values(), pinch],
            default=0.0,
        )
        tier_b = max([*wall_over_native.values(), *tissue_lumen.values()], default=0.0)
        return {
            "blood_lumen": blood_lumen,
            "blood_outer": blood_outer,
            "blood_outer_beyond_native": outer_over_native,
            "separation_mm": {n: round(v[0], 3) for n, v in sep.items()},
            "separation_required_mm": required,
            "separation_short_mm": short,
            "separation_at": {n: {"frame": v[1], "point": v[2]} for n, v in sep.items()},
            "separation_native_mm": {
                n: round(self.native_separation.get(n, (float("nan"),))[0], 3) for n in sep
            },
            "lost_lumen_fraction": {"fraction": lost, "frame": lost_f, "node": lost_n},
            "pinch_violation_mm": pinch,
            "refusal_mm": pinch,
            "tissue_lumen": tissue_lumen,
            "tissue_outer": tissue_outer,
            "wall_tissue": wall_over_native,
            "tier_a": tier_a,
            "tier_b": tier_b,
            "tissue_lumen_deepest": detail,
        }
