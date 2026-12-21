"""Independent, bounded geometry screens for optional vascular templates.

These screens detect gross routing errors. Passing them is not validation of a
patient's coronary anatomy, a watertight fluid domain or a clinical supply map.
"""

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy.vascular_geometry import stations
from cardioforger.imaging.scene.paint import closest_point_barycentric

TIE_M = 1e-12
"""Tolerance (metres) of the tie rule of the screen: among values within ``TIE_M`` of an extreme the
choice is the lowest index, on the CPU and on CUDA alike. The same exhaustive FP64 search on the two
devices differs by about 1e-17 m (the clearances of heart 853: 3e-17 to 5e-17) and the recorded
agreement of the lift on both is 1e-13 mm = 1e-16 m (``03597c27a``); 1e-12 m is 1e4 times that and
1e-6 of the 1 mm screen margins, far below any distance that differs in the model (samples are
0.5 mm apart), so it joins the samples that one device can order either way and no others."""


def lowest_near_minimum(values, tolerance=TIE_M):
    """Index of the first value within ``tolerance`` of the minimum (device-independent argmin)."""
    values = np.asarray(values)
    return int(np.flatnonzero(values <= values.min() + tolerance)[0])


def first_near_minimum(items, key, tolerance=TIE_M):
    """The first of ``items`` whose ``key`` is within ``tolerance`` of the least (``min`` that two
    devices agree on when two items tie to rounding)."""
    items = list(items)
    keys = [key(item) for item in items]
    return items[lowest_near_minimum(keys, tolerance)]


class SurfaceDistance:
    """Exact closest triangles with a conservative centroid-radius candidate bound."""

    def __init__(self, vertices, triangles):
        self.triangles = np.asarray(triangles)
        self.corners = np.asarray(vertices)[self.triangles]
        self.centres = self.corners.mean(1)
        self.tree = cKDTree(self.centres)
        self.bound = np.linalg.norm(self.corners - self.centres[:, None], axis=2).max()
        normal = np.cross(
            self.corners[:, 1] - self.corners[:, 0], self.corners[:, 2] - self.corners[:, 0]
        )
        norm = np.linalg.norm(normal, axis=1)
        if (norm <= 1e-18).any():
            raise ValueError("Degenerate triangle in vascular reference surface")
        self.normals = normal / norm[:, None]

    def query(self, points, *, feature_normals=False):
        points = np.asarray(points)
        _, first = self.tree.query(points)

        def closest(query, corners):
            q = torch.as_tensor(query, dtype=torch.float64)
            a, b, c = (torch.as_tensor(corners[:, i], dtype=torch.float64) for i in range(3))
            bary = closest_point_barycentric(q, a, b, c).numpy()
            return (corners * bary[..., None]).sum(1)

        upper = np.linalg.norm(points - closest(points, self.corners[first]), axis=1)
        # If a triangle could beat upper, its centroid is at most upper + its
        # bounding radius away. The global maximum radius is conservative.
        candidates = self.tree.query_ball_point(points, upper + self.bound + 1e-12)
        counts = np.asarray([len(row) for row in candidates])
        ids = np.concatenate(candidates).astype(np.int64)
        rows = np.repeat(np.arange(len(points)), counts)
        projected = closest(points[rows], self.corners[ids])
        d2 = ((projected - points[rows]) ** 2).sum(1)
        best = np.empty(len(points), dtype=np.int64)
        offset = 0
        for i, count in enumerate(counts):
            best[i] = offset + np.argmin(d2[offset : offset + count])
            offset += count
        normal = self.normals[ids[best]].copy()
        if feature_normals:
            # At an edge the nearest face is not unique. Its normal alone can
            # give the wrong sign outside a convex crease. Use the sum of the
            # adjacent face normals; vertices use angle-weighted pseudonormals.
            if not hasattr(self, "_edge_normals"):
                edges = {}
                vertices = {}
                for face, triangle in enumerate(self.triangles):
                    for k in range(3):
                        edge = tuple(sorted((triangle[k], triangle[(k + 1) % 3])))
                        edges.setdefault(edge, []).append(self.normals[face])
                        a = self.corners[face, (k + 1) % 3] - self.corners[face, k]
                        b = self.corners[face, (k + 2) % 3] - self.corners[face, k]
                        angle = np.arccos(
                            np.clip(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)), -1, 1)
                        )
                        vertices.setdefault(triangle[k], []).append(angle * self.normals[face])
                self._edge_normals = {k: np.sum(v, axis=0) for k, v in edges.items()}
                self._vertex_normals = {k: np.sum(v, axis=0) for k, v in vertices.items()}
            corners = self.corners[ids[best]]
            bary = closest_point_barycentric(
                torch.as_tensor(points), *[torch.as_tensor(corners[:, k]) for k in range(3)]
            ).numpy()
            for row in np.flatnonzero((bary < 1e-9).any(1)):
                tri = self.triangles[ids[best[row]]]
                active = np.flatnonzero(bary[row] >= 1e-9)
                if len(active) == 2:
                    normal[row] = self._edge_normals[tuple(sorted(tri[active]))]
                elif len(active) == 1:
                    normal[row] = self._vertex_normals[tri[active[0]]]
            normal /= np.linalg.norm(normal, axis=1, keepdims=True).clip(min=1e-30)
        return projected[best], normal, np.sqrt(d2[best])


class ClosedSurface:
    """CPU ray parity against one closed triangulated surface: the per-triangle quantities that
    do not depend on the points (duplicated faces removed, edges, ray cross products) are made
    once, ``inside`` answers any number of point sets."""

    DIRECTION = np.array([1.0, 0.17320508075688773, 0.09721359549995794])

    def __init__(self, vertices, triangles):
        tri = np.asarray(vertices)[np.asarray(triangles)]
        # Remove duplicated source faces without changing the geometric surface.
        _, first = np.unique(np.sort(triangles, axis=1), axis=0, return_index=True)
        tri = tri[first]
        a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
        e1, e2 = b - a, c - a
        h = np.cross(self.DIRECTION, e2)
        determinant = (e1 * h).sum(1)
        active = abs(determinant) > 1e-18
        self.a, self.e1, self.e2, self.h, self.determinant = (
            x[active] for x in (a, e1, e2, h, determinant)
        )

    def inside(self, points):
        points = np.asarray(points)
        a, e1, e2, h, determinant = self.a, self.e1, self.e2, self.h, self.determinant
        direction = self.DIRECTION
        out = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 32):
            delta = points[start : start + 32, None] - a[None]
            u = (delta * h).sum(2) / determinant
            q = np.cross(delta, e1)
            v = (q * direction).sum(2) / determinant
            distance = (q * e2).sum(2) / determinant
            hit = (u >= 0) & (v >= 0) & (u + v <= 1) & (distance > 1e-10)
            out[start : start + 32] = (hit.sum(1) % 2).astype(bool)
        return out


def inside_closed_surface(points, vertices, triangles):
    """CPU ray parity at explicit points; no voxel grid or cavity centroid shortcut."""
    return ClosedSurface(vertices, triangles).inside(points)


def sample_segment(edge, step_m=0.0005):
    s = stations(edge.points_m)
    target = np.linspace(0, s[-1], max(2, int(np.ceil(s[-1] / step_m)) + 1))
    return np.column_stack([np.interp(target, s, edge.points_m[:, j]) for j in range(3)])


class CellMembership:
    """Cached exact barycentric membership with conservative geometric pruning."""

    def __init__(self, vertices, cells):
        self.xyz = np.asarray(vertices)[np.asarray(cells)]
        centre = self.xyz.mean(1)
        self.radius = np.linalg.norm(self.xyz - centre[:, None], axis=2).max()
        self.tree = cKDTree(centre)
        self.lo, self.hi = self.xyz.min(1), self.xyz.max(1)
        self.inverse = np.linalg.inv((self.xyz[:, :3] - self.xyz[:, 3, None]).transpose(0, 2, 1))

    def contains(self, points):
        out = np.zeros(len(points), dtype=bool)
        for i, point in enumerate(points):
            candidate = np.asarray(
                self.tree.query_ball_point(point, self.radius + 1e-12), dtype=np.int64
            )
            candidate = candidate[
                ((point >= self.lo[candidate] - 1e-12) & (point <= self.hi[candidate] + 1e-12)).all(
                    1
                )
            ]
            if len(candidate):
                coordinates = np.einsum(
                    "nij,nj->ni", self.inverse[candidate], point - self.xyz[candidate, 3]
                )
                out[i] = ((coordinates >= -1e-9).all(1) & (coordinates.sum(1) <= 1 + 1e-9)).any()
        return out


def inside_tetrahedra(points, vertices, cells):
    """Exact native-cell membership, independent of an epicardial face's sign."""
    return CellMembership(vertices, cells).contains(points)


CAVITIES = ("LV", "RV", "LA", "RA")
_SCREENS = {}  # content key -> HeartScreen of the last hearts audited (insertion order)
SCREENS_KEPT = 2


class HeartScreen:
    """The objects of ``audit_network`` that depend on the heart alone (the context of the
    template: node positions, epicardial triangles, myocardial cells and the four cavity
    surfaces): the epicardial ``SurfaceDistance`` (with its feature normals once asked for),
    the myocardial ``CellMembership`` and a ``ClosedSurface`` per cavity, each made on first use."""

    def __init__(self, context):
        self.positions = np.asarray(context["positions_m"])
        self.epicardial = np.asarray(context["epicardial_triangles"])
        self.cells = context["myocardium_cells"]
        self.cavity_triangles = {name: context[f"cavity_{name}"] for name in CAVITIES}
        self._objects = {}

    def _made(self, key, make):
        if key not in self._objects:
            self._objects[key] = make()
        return self._objects[key]

    @property
    def surface(self):
        return self._made("surface", lambda: SurfaceDistance(self.positions, self.epicardial))

    @property
    def myocardium(self):
        return self._made("myocardium", lambda: CellMembership(self.positions, self.cells))

    def cavity(self, name):
        return self._made(name, lambda: ClosedSurface(self.positions, self.cavity_triangles[name]))


def _content_key(context):
    import hashlib

    digest = hashlib.sha256()
    for key in ("positions_m", "epicardial_triangles", "myocardium_cells"):
        array = np.ascontiguousarray(context[key])
        digest.update(f"{key}{array.dtype}{array.shape}".encode())
        digest.update(array.data)
    for name in CAVITIES:
        array = np.ascontiguousarray(context[f"cavity_{name}"])
        digest.update(f"{name}{array.dtype}{array.shape}".encode())
        digest.update(array.data)
    return digest.hexdigest()


def heart_screen(context):
    """The ``HeartScreen`` of ``context``, made once per heart in this process (the screens of
    the last ``SCREENS_KEPT`` hearts are kept; the key is the content of the arrays, so equal
    contexts share one and a changed array makes a new one)."""
    key = _content_key(context)
    if key not in _SCREENS:
        _SCREENS[key] = HeartScreen(context)
        while len(_SCREENS) > SCREENS_KEPT:
            del _SCREENS[next(iter(_SCREENS))]
    else:
        _SCREENS[key] = _SCREENS.pop(key)  # most recently used last
    return _SCREENS[key]


def audit_network(network, context):
    network.validate()
    screen = heart_screen(context)
    selected = [
        e
        for e in network.segments.values()
        if e.kind == "coronary_artery" and "takeoff" not in e.id
    ]
    samples = {e.id: sample_segment(e) for e in selected}
    all_points = np.concatenate(list(samples.values()))
    myo_hits = int(screen.myocardium.contains(all_points).sum())
    cavity_hits = {}
    for name in CAVITIES:
        cavity_hits[name] = int(screen.cavity(name).inside(all_points).sum())
    # Face normals provide an independent sign check; the preparation lifts with
    # area-weighted vertex normals. This can expose shortcuts at coarse concavities.
    base, normal, distance = screen.surface.query(all_points, feature_normals=True)
    gap = ((all_points - base) * normal).sum(1)
    radii, walls = [], []
    for edge in selected:
        s = stations(edge.points_m)
        target = np.linspace(0, s[-1], len(samples[edge.id]))
        radii.append(np.interp(target, s, edge.radius_m))
        walls.append(np.full(len(target), edge.wall_m))
    wall_clearance = distance - np.concatenate(radii) - np.concatenate(walls)
    wall_minima = {}
    offset = 0
    for edge in selected:
        count = len(samples[edge.id])
        local = wall_clearance[offset : offset + count]
        index = lowest_near_minimum(local)
        wall_minima[edge.id] = {
            "clearance_m": float(local.min()),
            "point_m": samples[edge.id][index].tolist(),
        }
        offset += count
    intersections = []
    for i, first in enumerate(selected):
        a = samples[first.id]
        for second in selected[i + 1 :]:
            if first.vessel == second.vessel:
                continue
            b = samples[second.id]
            tree = cKDTree(b)
            distance, nearest = tree.query(a)
            close = distance < 0.0003
            for k in np.flatnonzero(close):  # a tie in the nearest sample: the lowest index
                nearest[k] = min(tree.query_ball_point(a[k], distance[k] + TIE_M))
            shared = {first.upstream, first.downstream} & {second.upstream, second.downstream}
            for junction in shared:
                location = network.junctions[junction].position_m
                close &= np.linalg.norm(a - location, axis=1) > 0.008
                close &= np.linalg.norm(b[nearest] - location, axis=1) > 0.008
            if close.any():
                intersections.append(
                    {
                        "segments": [first.id, second.id],
                        "min_centreline_distance_m": float(distance[close].min()),
                        "near_samples": int(close.sum()),
                    }
                )
    report = {
        "status": "verified_limited"
        if not any(cavity_hits.values())
        and myo_hits == 0
        and gap.min() >= -0.0002
        and wall_clearance.min() >= -1e-6
        and not intersections
        else "rejected",
        "sample_step_m": 0.0005,
        "signed_distance_policy": (
            "closest-feature pseudonormal; edge sums and angle-weighted vertices"
        ),
        "coronary_centreline_samples": len(all_points),
        "inside_chamber_samples": cavity_hits,
        "inside_native_myocardium_samples": myo_hits,
        "minimum_signed_epicardial_face_gap_m": float(gap.min()),
        "minimum_epicardial_wall_clearance_m": float(wall_clearance.min()),
        "wall_clearance_minima": wall_minima,
        "samples_more_than_0_2mm_inside_epicardium": int((gap < -0.0002).sum()),
        "nonjunction_near_centreline_crossings": intersections,
        "junction_max_gap_m": max(
            float(np.linalg.norm(e.points_m[0] - network.junctions[e.upstream].position_m))
            for e in network.segments.values()
        ),
        "scope": (
            "0.5 mm centreline samples, native myocardial cells, exact cavity triangles and "
            "local epicardial face signs and sampled wall clearance; gross routing screen only. "
            "Continuous wall intersections, clinical course and fluid-ready lumen unions "
            "remain unqualified."
        ),
    }
    return report
