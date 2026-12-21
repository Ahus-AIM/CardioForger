"""Conservative actual-sheet containment audit; never clips physical geometry."""

import numpy as np

from cardioforger.flow.vortical_audit import SurfaceLocator


def surface_distance(points, vertices, faces):
    """Exact minimum Euclidean point-to-triangle distance, bounded host chunks."""
    triangles = np.asarray(vertices)[np.asarray(faces)]
    a, b, c = triangles[:, 0], triangles[:, 1], triangles[:, 2]
    ab, ac = b - a, c - a
    normal = np.cross(ab, ac)
    n2 = (normal * normal).sum(1)
    result = []
    for start in range(0, len(points), 32):
        p = np.asarray(points)[start : start + 32, None]
        ap = p - a
        height = (ap * normal).sum(-1) / n2
        projected = ap - height[..., None] * normal
        d00, d01, d11 = (ab * ab).sum(1), (ab * ac).sum(1), (ac * ac).sum(1)
        d20, d21 = (projected * ab).sum(-1), (projected * ac).sum(-1)
        denominator = d00 * d11 - d01 * d01
        u = (d11 * d20 - d01 * d21) / denominator
        v = (d00 * d21 - d01 * d20) / denominator
        dist2 = np.where((u >= 0) & (v >= 0) & (u + v <= 1), height**2 * n2, np.inf)
        for first, second in ((a, b), (b, c), (c, a)):
            edge = second - first
            fraction = np.clip(((p - first) * edge).sum(-1) / (edge * edge).sum(1), 0, 1)
            delta = p - first - fraction[..., None] * edge
            dist2 = np.minimum(dist2, (delta * delta).sum(-1))
        result.extend(np.sqrt(dist2.min(1)))
    return np.asarray(result)


def leaflet_domain_report(
    vertices,
    triangles,
    leaflet_vertices,
    leaflet_triangles,
    *,
    fixed_vertex_ids=(),
    triangle_thickness_m=None,
):
    """Allow outside centroids only on explicitly fixed faces within half thickness.

    A mixed fixed/free triangle is free. No automatic boundary-edge assumption is
    made: a free leaflet edge is not an attachment. Numerical tolerance is 1 nm.
    """
    faces = np.asarray(leaflet_triangles)
    centers = np.asarray(leaflet_vertices)[faces].mean(1)
    inside = SurfaceLocator(vertices, triangles).contains(centers)
    fixed_vertices = np.isin(faces, np.asarray(fixed_vertex_ids, dtype=int))
    fixed = fixed_vertices.all(1)
    rim_adjacent = fixed_vertices.any(1)
    distance = np.zeros(len(faces))
    distance[~inside] = surface_distance(centers[~inside], vertices, triangles)
    thickness = (
        np.zeros(len(faces)) if triangle_thickness_m is None else np.asarray(triangle_thickness_m)
    )
    if (
        thickness.shape != (len(faces),)
        or not np.isfinite(thickness).all()
        or (thickness < 0).any()
    ):
        raise ValueError("One nonnegative finite physical thickness per leaflet triangle required")
    allowed = (~inside) & fixed & (distance <= thickness / 2 + 1e-9)
    rejected = (~inside) & ~allowed & (distance > 1e-9)
    return {
        "triangles": len(faces),
        "inside_centroids": int(inside.sum()),
        "outside_rim_adjacent_triangles": int(((~inside) & rim_adjacent).sum()),
        "outside_no_fixed_vertex_triangles": int(((~inside) & ~rim_adjacent).sum()),
        "outside_fixed_triangles": int(((~inside) & fixed).sum()),
        "outside_free_triangles": int(((~inside) & ~fixed).sum()),
        "allowed_fixed_half_thickness": int(allowed.sum()),
        "rejected_triangles": int(rejected.sum()),
        "outside_max_distance_mm": float(distance.max(initial=0) * 1000),
        "shared_domain_supported": not bool(rejected.any()),
        "scope": "Triangle-centroid containment only; not complete surface/contact certificate",
    }
