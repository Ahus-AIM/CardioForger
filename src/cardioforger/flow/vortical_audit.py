"""CPU geometry checks for saved resolved-flow fields and tracer exports.

These helpers are preparation/reporting work, never part of the CUDA fluid step.
Containment uses the actual closed faceted surface, including virtual port caps;
it does not assume a convex or star-shaped ventricular cavity.
"""

from itertools import product

import numpy as np


class SurfaceLocator:
    """Binned +z ray intersections with a closed, coherently oriented surface."""

    def __init__(self, vertices_m, triangles, group_ids=None, *, bin_width_m=0.003):
        vertices = np.asarray(vertices_m, dtype=float)
        triangles = np.asarray(triangles, dtype=np.int64)
        if (
            vertices.ndim != 2
            or vertices.shape[1] != 3
            or triangles.ndim != 2
            or triangles.shape[1] != 3
            or not np.isfinite(vertices).all()
            or not np.isfinite(bin_width_m)
            or bin_width_m <= 0
        ):
            raise ValueError("Finite vertices, triangular topology and positive bins required")
        self.points = vertices[triangles]
        self.groups = (
            np.zeros(len(triangles), dtype=np.int64)
            if group_ids is None
            else np.asarray(group_ids, dtype=np.int64)
        )
        if self.groups.shape != (len(triangles),):
            raise ValueError("One boundary group per source triangle required")
        self.bin_width = float(bin_width_m)
        self.minimum = vertices.min(0)
        self.maximum = vertices.max(0)
        self.bins = {}
        lower = np.floor((self.points[:, :, :2].min(1) - self.minimum[:2]) / self.bin_width)
        upper = np.floor((self.points[:, :, :2].max(1) - self.minimum[:2]) / self.bin_width)
        for index, (lo, hi) in enumerate(zip(lower.astype(int), upper.astype(int), strict=True)):
            for key in product(range(lo[0], hi[0] + 1), range(lo[1], hi[1] + 1)):
                self.bins.setdefault(key, []).append(index)
        self.bins = {key: np.array(value, dtype=np.int64) for key, value in self.bins.items()}

    def _heights(self, xy, candidates):
        tri = self.points[candidates]
        a = tri[:, 1] - tri[:, 0]
        b = tri[:, 2] - tri[:, 0]
        determinant = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        valid = np.abs(determinant) > 1e-18
        tri, a, b, determinant = tri[valid], a[valid], b[valid], determinant[valid]
        if not len(tri):
            return np.empty(0), False
        offset = xy - tri[:, 0, :2]
        u = (offset[:, 0] * b[:, 1] - offset[:, 1] * b[:, 0]) / determinant
        v = (a[:, 0] * offset[:, 1] - a[:, 1] * offset[:, 0]) / determinant
        hit = (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10)
        ambiguous = bool(
            np.any(hit & (np.minimum.reduce((np.abs(u), np.abs(v), np.abs(1 - u - v))) < 1e-9))
        )
        heights = np.sort((tri[:, 0, 2] + u * a[:, 2] + v * b[:, 2])[hit])
        # A ray hitting a shared edge/vertex must count its geometric crossing once.
        unique = heights[np.r_[True, np.diff(heights) > 1e-11]] if len(heights) else heights
        return unique, ambiguous

    def _winding_inside(self, points):
        """Exact closed-facet solid angle for ambiguous edge/tangent rays.

        Height deduplication alone cannot distinguish a true crossing from a
        ray that only touches a vertex. Winding avoids perturbing the query or
        accepting a tangent as a crossing. General non-star cavities are valid.
        """
        result = np.zeros(len(points), dtype=bool)
        for start in range(0, len(points), 32):
            relative = self.points[None] - points[start : start + 32, None, None]
            a, b, c = relative[:, :, 0], relative[:, :, 1], relative[:, :, 2]
            la, lb, lc = (np.linalg.norm(value, axis=-1) for value in (a, b, c))
            determinant = np.einsum("nfi,nfi->nf", a, np.cross(b, c))
            denominator = (
                la * lb * lc
                + np.einsum("nfi,nfi->nf", a, b) * lc
                + np.einsum("nfi,nfi->nf", b, c) * la
                + np.einsum("nfi,nfi->nf", c, a) * lb
            )
            angle = np.sum(2 * np.arctan2(determinant, denominator), axis=1)
            edge0, edge1 = b - a, c - a
            cross = np.cross(edge0, edge1)
            plane_distance = np.abs(np.einsum("nfi,nfi->nf", a, cross)) / np.linalg.norm(
                cross, axis=-1
            )
            d00 = np.einsum("nfi,nfi->nf", edge0, edge0)
            d01 = np.einsum("nfi,nfi->nf", edge0, edge1)
            d11 = np.einsum("nfi,nfi->nf", edge1, edge1)
            d20 = -np.einsum("nfi,nfi->nf", a, edge0)
            d21 = -np.einsum("nfi,nfi->nf", a, edge1)
            divisor = d00 * d11 - d01 * d01
            u = (d11 * d20 - d01 * d21) / divisor
            v = (d00 * d21 - d01 * d20) / divisor
            on_surface = np.any(
                (plane_distance <= 1e-11) & (u >= -1e-10) & (v >= -1e-10) & (u + v <= 1 + 1e-10),
                axis=1,
            )
            result[start : start + 32] = (np.abs(angle) > 2 * np.pi + 1e-8) & ~on_surface
        return result

    def contains(self, points_m):
        points = np.asarray(points_m, dtype=float)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Finite (N,3) query points required")
        result = np.zeros(len(points), dtype=bool)
        valid = np.flatnonzero(np.all((points >= self.minimum) & (points <= self.maximum), axis=1))
        keys = np.floor((points[:, :2] - self.minimum[:2]) / self.bin_width).astype(int)
        for index in valid:
            candidates = self.bins.get(tuple(keys[index]))
            if candidates is not None:
                heights, ambiguous = self._heights(points[index, :2], candidates)
                result[index] = (
                    self._winding_inside(points[index : index + 1])[0]
                    if ambiguous
                    else np.count_nonzero(heights > points[index, 2]) % 2 == 1
                )
                if np.any(np.abs(heights - points[index, 2]) <= 1e-11):
                    result[index] = False
        return result

    def grid_mask(self, shape, origin_m, spacing_m):
        """Exact faceted-ray classification of Cartesian cell centers."""
        origin = np.asarray(origin_m, dtype=float)
        coordinates = [origin[i] + np.arange(shape[i]) * spacing_m for i in range(3)]
        result = np.zeros(shape, dtype=bool)
        for i, x in enumerate(coordinates[0]):
            for j, y in enumerate(coordinates[1]):
                key = tuple(
                    np.floor((np.array([x, y]) - self.minimum[:2]) / self.bin_width).astype(int)
                )
                candidates = self.bins.get(key)
                if candidates is None:
                    continue
                heights, ambiguous = self._heights(np.array([x, y]), candidates)
                # Strictly interior; geometric boundary centers are measure-zero.
                if ambiguous:
                    points = np.column_stack(
                        (np.full(shape[2], x), np.full(shape[2], y), coordinates[2])
                    )
                    result[i, j] = self._winding_inside(points)
                else:
                    result[i, j] = np.sum(heights[:, None] > coordinates[2], axis=0) % 2 == 1
                    result[i, j] &= ~np.any(
                        np.abs(heights[:, None] - coordinates[2]) <= 1e-11, axis=0
                    )
        return result

    def crossing_groups(self, first_m, last_m):
        """First intersected source group; -1 means no certified segment crossing."""
        first, last = np.asarray(first_m, float), np.asarray(last_m, float)
        if first.shape != last.shape or first.ndim != 2 or first.shape[1] != 3:
            raise ValueError("Matched (N,3) segment endpoints required")
        result = np.full(len(first), -1, dtype=np.int64)
        for index, (start, end) in enumerate(zip(first, last, strict=True)):
            lower = np.floor((np.minimum(start, end)[:2] - self.minimum[:2]) / self.bin_width)
            upper = np.floor((np.maximum(start, end)[:2] - self.minimum[:2]) / self.bin_width)
            candidates = set()
            for key in product(
                range(int(lower[0]), int(upper[0]) + 1),
                range(int(lower[1]), int(upper[1]) + 1),
            ):
                candidates.update(self.bins.get(key, ()))
            if not candidates:
                continue
            ids = np.array(sorted(candidates), dtype=int)
            tri = self.points[ids]
            edge1, edge2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
            direction = end - start
            p = np.cross(direction, edge2)
            determinant = np.einsum("ij,ij->i", edge1, p)
            usable = np.abs(determinant) > 1e-24
            inverse = np.divide(1.0, determinant, out=np.zeros_like(determinant), where=usable)
            delta = start - tri[:, 0]
            u = np.einsum("ij,ij->i", delta, p) * inverse
            q = np.cross(delta, edge1)
            v = (q @ direction) * inverse
            fraction = np.einsum("ij,ij->i", edge2, q) * inverse
            hit = (
                usable
                & (u >= -1e-8)
                & (v >= -1e-8)
                & (u + v <= 1 + 1e-8)
                & (fraction >= -1e-8)
                & (fraction <= 1 + 1e-8)
            )
            if np.any(hit):
                chosen = np.flatnonzero(hit)[np.argmin(fraction[hit])]
                result[index] = self.groups[ids[chosen]]
        return result


def surface_flux_audit(vertices_m, triangles, group_ids, sampled_velocity_m_s, wall_velocity_m_s):
    """Independent all-source-triangle centroid quadrature, never marker-only QC."""
    points = np.asarray(vertices_m, dtype=float)[np.asarray(triangles)]
    vectors = np.cross(points[:, 1] - points[:, 0], points[:, 2] - points[:, 0]) / 2
    areas = np.linalg.norm(vectors, axis=1)
    normals = vectors / areas[:, None]
    relative = np.asarray(sampled_velocity_m_s) - np.asarray(wall_velocity_m_s)
    normal = np.einsum("ij,ij->i", relative, normals)
    groups = np.asarray(group_ids)
    wall = groups == 0
    return {
        "wall_normal_rms_m_s": float(
            np.sqrt(np.sum(areas[wall] * normal[wall] ** 2) / areas[wall].sum())
        ),
        "wall_net_leak_ml_s": float(np.sum(areas[wall] * normal[wall]) * 1e6),
        "wall_absolute_leak_ml_s": float(np.sum(areas[wall] * np.abs(normal[wall])) * 1e6),
        "relative_port_flux_ml_s": {
            str(group): float(np.sum(areas[groups == group] * normal[groups == group]) * 1e6)
            for group in np.unique(groups)
            if group
        },
    }
