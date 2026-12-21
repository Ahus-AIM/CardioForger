"""Bounded device-side point queries for imaging-only moving solids.

Containment uses +x ray parity on the closed cavity, with a half-open edge rule
in its yz projection. Surface points are handled separately by the caller.
This changes image contributions, never the saved velocity field or mechanics.
"""

import torch

PAIR_BUDGET = 262144


def cavity_contains(points_m, triangles_m, *, backend="auto"):
    """Boolean (N,) containment, on the input device, with bounded pair storage.

    Triangles must form a closed non-self-intersecting cavity. Degenerate
    projections parallel to the ray contribute no crossings. The half-open
    projected-edge convention counts shared edges once (also for cap faces).
    Exact surface points have no interior guarantee; callers exclude them.
    """
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("backend must be auto, torch or fused")
    if backend == "fused" and not points_m.is_cuda:
        raise ValueError("fused cavity queries require CUDA")
    if backend != "torch" and points_m.is_cuda:
        from cardioforger.imaging.scene.query_fused import cavity_contains as fused

        return fused(points_m, triangles_m)
    result = torch.zeros(len(points_m), dtype=torch.bool, device=points_m.device)
    if not len(points_m) or not len(triangles_m):
        return result
    tri = triangles_m.to(device=points_m.device, dtype=torch.float64)
    delta1, delta2 = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
    det = delta1[:, 1] * delta2[:, 2] - delta1[:, 2] * delta2[:, 1]
    tri = torch.where((det < 0)[:, None, None], tri[:, [0, 2, 1]], tri)
    # A triangle with zero projected area cannot cross a +x ray.
    live = det != 0
    tri = tri[live]
    if not len(tri):
        return result
    point_chunk = min(1024, max(1, PAIR_BUDGET // min(len(tri), 1024)))
    triangle_chunk = max(1, PAIR_BUDGET // point_chunk)
    for start in range(0, len(points_m), point_chunk):
        points = points_m[start : start + point_chunk].double()
        crossings = torch.zeros(len(points), dtype=torch.int64, device=points.device)
        for faces in tri.split(triangle_chunk):
            a, b, c = faces.unbind(1)
            inside = torch.ones((len(points), len(faces)), dtype=torch.bool, device=points.device)
            for first, second in ((a, b), (b, c), (c, a)):
                edge = second - first
                # Relative endpoints make reversal exactly antisymmetric in
                # floating point, so adjacent faces cannot both miss/hit an
                # edge merely because their subtraction order differs.
                first_relative = first - points[:, None]
                second_relative = second - points[:, None]
                cross = (
                    first_relative[..., 1] * second_relative[..., 2]
                    - first_relative[..., 2] * second_relative[..., 1]
                )
                closed = (edge[:, 2] > 0) | ((edge[:, 2] == 0) & (edge[:, 1] < 0))
                inside &= (cross > 0) | ((cross == 0) & closed[None])
            u, v = b - a, c - a
            relative = points[:, None] - a
            denom = u[:, 1] * v[:, 2] - u[:, 2] * v[:, 1]
            wb = (relative[..., 1] * v[:, 2] - relative[..., 2] * v[:, 1]) / denom
            wc = (u[:, 1] * relative[..., 2] - u[:, 2] * relative[..., 1]) / denom
            hit_x = a[:, 0] + wb * u[:, 0] + wc * v[:, 0]
            crossings += (inside & (hit_x > points[:, None, 0])).sum(1)
        result[start : start + len(points)] = crossings.remainder(2).bool()
    return result
