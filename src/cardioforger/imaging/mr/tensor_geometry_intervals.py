"""Exact ray intervals of physical-thickness triangle occupancy.

The current shell law is the union of Euclidean distance-to-triangle <= h/2.
For each triangle its Minkowski sum with that ball is exactly the union of a
finite normal prism, three finite edge cylinders and three vertex balls. Seven
UNMERGED intervals are returned per face, in that order. Consumers must union
all intervals before measuring occupancy or applying scene priority: adding
primitive lengths would count overlapping physical material multiple times.

Rays mean the full oriented line x=o+t*d, including negative t. Unit directions
make t metres; arbitrary nonzero directions preserve their original parameter.
The caller clips to its actual slab/ray segment. There is no smoothing, physical
thickness inflation, reference-position cache or detached fitted geometry.

Endpoints are differentiable within fixed intersection/closest-feature branches.
At tangencies a zero-width interval is retained with finite branch derivatives;
its classical shape derivative need not exist. Degenerate triangles are exactly
covered by their segment/point capsules; a unique triangle-normal derivative at
degeneracy is not claimed. Nonfinite inputs, zero directions and negative
thickness invalidate their pair, with finite zero outputs and zero input VJPs.
Every invalid primitive has finite zero endpoint placeholders.
"""

import torch

from cardioforger.imaging.mr.tensor_geometry import _GeometryInputGuard

PRIMITIVES_PER_FACE = 7
PRIMITIVE_NAMES = (
    "face_prism",
    "edge_ab",
    "edge_bc",
    "edge_ca",
    "vertex_a",
    "vertex_b",
    "vertex_c",
)


def _linear_interval(offset, slope):
    """Intersection of offset+t*slope>=0 over the final inequality axis."""
    nonparallel = slope != 0
    denominator = torch.where(nonparallel, slope, torch.ones_like(slope))
    root = -offset / denominator
    low = torch.where(slope > 0, root, -float("inf")).amax(-1)
    high = torch.where(slope < 0, root, float("inf")).amin(-1)
    valid = (nonparallel | (offset >= 0)).all(-1) & (low <= high)
    return low, high, valid


def _radial_interval(displacement, direction, radius):
    """Solve |displacement+t*direction|<=radius by closest approach.

    Keeping radius squared separate from the closest-approach norm avoids the
    cancellation in b*b-a*c for a distant ray origin. Parallel radial directions
    yield the entire line if inside, otherwise an invalid interval. Square roots
    at missed/tangent branches use finite inactive arguments, avoiding0*inf VJPs.
    """
    squared_speed = direction.square().sum(-1)
    moving = squared_speed > 0
    safe_speed = torch.where(moving, squared_speed, torch.ones_like(squared_speed))
    center = -(displacement * direction).sum(-1) / safe_speed
    nearest = displacement + center[..., None] * direction
    height2 = radius.square() - nearest.square().sum(-1)
    positive = height2 > 0
    safe_height = torch.where(positive, height2, torch.ones_like(height2))
    half_width = torch.where(positive, (safe_height / safe_speed).sqrt(), torch.zeros_like(height2))
    low = torch.where(moving, center - half_width, -float("inf"))
    high = torch.where(moving, center + half_width, float("inf"))
    return low, high, height2 >= 0


def _prism_interval(origin, unit_direction, triangle, radius):
    a, b, c = triangle.unbind(-2)
    edges = torch.stack((b - a, c - b, a - c), -2)
    normal = torch.linalg.cross(b - a, c - a)
    normal_length = torch.linalg.vector_norm(normal, dim=-1)
    normal = normal / torch.where(normal_length > 0, normal_length, 1)[..., None]
    lengths = torch.linalg.vector_norm(edges, dim=-1)
    inward = torch.linalg.cross(normal[..., None, :], edges)
    inward = inward / torch.where(lengths > 0, lengths, 1)[..., None]
    offsets = ((origin[..., None, :] - triangle) * inward).sum(-1)
    slopes = (unit_direction[..., None, :] * inward).sum(-1)
    height = ((origin - a) * normal).sum(-1)
    along = (unit_direction * normal).sum(-1)
    offsets = torch.cat((offsets, (radius - height)[..., None], (radius + height)[..., None]), -1)
    slopes = torch.cat((slopes, -along[..., None], along[..., None]), -1)
    low, high, valid = _linear_interval(offsets, slopes)
    return low, high, valid & (normal_length > 0)


def _edge_intervals(origin, direction, speed, triangle, radius):
    first = triangle
    edges = triangle.roll(-1, dims=-2) - first
    lengths = torch.linalg.vector_norm(edges, dim=-1)
    safe_length = torch.where(lengths > 0, lengths, 1)
    difference = origin[..., None, :] - first
    # Cross raw directions BEFORE normalizing: an exactly edge-parallel source
    # vector then has exactly zero radial direction instead of cancellation noise
    # from subtracting two projected unit vectors.
    radial_position = torch.linalg.cross(difference, edges) / safe_length[..., None]
    radial_direction = torch.linalg.cross(direction[..., None, :], edges)
    radial_direction = radial_direction / (safe_length * speed[..., None])[..., None]
    low, high, valid = _radial_interval(radial_position, radial_direction, radius[..., None])
    axis_position = (difference * edges).sum(-1) / safe_length.square()
    axis_direction = (direction[..., None, :] * edges).sum(-1) / (
        safe_length.square() * speed[..., None]
    )
    axial_low, axial_high, axial_valid = _linear_interval(
        torch.stack((axis_position, 1 - axis_position), -1),
        torch.stack((axis_direction, -axis_direction), -1),
    )
    low, high = torch.maximum(low, axial_low), torch.minimum(high, axial_high)
    return low, high, valid & axial_valid & (lengths > 0) & (low <= high)


def triangle_ray_intervals_paired(origins, directions, triangle_vertices, thickness_m):
    """Matched ray/face pairs ->(enter,exit,valid), each(P,7).

    Primitive order is face prism, cylindersAB/BC/CA, ballsA/B/C. Pair-to-source
    ownership is supplied by the caller and never inferred from moving anatomy.
    This is also the sole numerical kernel of the dense wrapper. A certified
    broadphase may call it on packed live pairs, retaining every possible hit.
    All inputs except discrete pair identity remain in the fresh Torch graph.
    """
    if origins.ndim != 2 or origins.shape[-1] != 3 or directions.shape != origins.shape:
        raise ValueError("Ray origins and directions must be matching(P,3) tensors")
    if triangle_vertices.shape != (len(origins), 3, 3):
        raise ValueError("One live(3,3) triangle per matched ray required")
    values = (origins, directions, triangle_vertices)
    if origins.dtype not in (torch.float32, torch.float64) or any(
        value.dtype != origins.dtype or value.device != origins.device for value in values
    ):
        raise ValueError("All live geometry must share floating precision/device")
    thickness = torch.as_tensor(thickness_m, dtype=origins.dtype, device=origins.device)
    if thickness.ndim > 1 or (thickness.ndim and thickness.shape != (len(origins),)):
        raise ValueError("Matched physical thickness must be scalar or(P,)")
    thickness = _GeometryInputGuard.apply(thickness).expand(len(origins))
    origins, directions, triangle = (_GeometryInputGuard.apply(value) for value in values)
    # Sanitize the ENTIRE invalid pair before norms/cross products/divisions.
    # Merely zeroing returned endpoints leaves0*NaN terms in inactive VJPs.
    input_valid = (
        torch.isfinite(origins).all(-1)
        & torch.isfinite(directions).all(-1)
        & torch.isfinite(triangle).all(dim=(-2, -1))
        & torch.isfinite(thickness)
        & (thickness >= 0)
        & (directions != 0).any(-1)
    )
    origins = torch.where(input_valid[:, None], origins, 0)
    directions = torch.where(input_valid[:, None], directions, 0)
    triangle = torch.where(input_valid[:, None, None], triangle, 0)
    thickness = torch.where(input_valid, thickness, 0)
    # Scale before the norm, so any representable nonzero direction does not
    # disappear/overflow merely because its squared components do. Keep the
    # final parameter conversion factored for the same reason.
    component_scale = directions.abs().amax(-1)
    safe_component_scale = torch.where(component_scale > 0, component_scale, 1)
    scaled_direction = directions / safe_component_scale[:, None]
    scaled_speed = torch.linalg.vector_norm(scaled_direction, dim=-1)
    safe_speed = torch.where(scaled_speed > 0, scaled_speed, 1)
    unit = scaled_direction / safe_speed[:, None]
    radius = thickness / 2
    prism = _prism_interval(origins, unit, triangle, radius)
    edges = _edge_intervals(origins, scaled_direction, safe_speed, triangle, radius)
    spheres = _radial_interval(origins[:, None] - triangle, unit[:, None], radius[:, None])
    enter = torch.cat((prism[0][:, None], edges[0], spheres[0]), -1)
    exit = torch.cat((prism[1][:, None], edges[1], spheres[1]), -1)
    valid = torch.cat((prism[2][:, None], edges[2], spheres[2]), -1)
    valid = (
        valid
        & input_valid[:, None]
        & (component_scale > 0)[:, None]
        & (thickness >= 0)[:, None]
        & torch.isfinite(enter)
        & torch.isfinite(exit)
        & (enter <= exit)
    )
    # Invalid intervals are zeroed BEFORE direction rescaling. No infinities
    # reach the returned graph or cause0*inf in scale/direction derivatives.
    enter = torch.where(valid, enter, 0) / safe_speed[:, None] / safe_component_scale[:, None]
    exit = torch.where(valid, exit, 0) / safe_speed[:, None] / safe_component_scale[:, None]
    valid = valid & torch.isfinite(enter) & torch.isfinite(exit)
    return torch.where(valid, enter, 0), torch.where(valid, exit, 0), valid


def triangle_ray_intervals(
    origins, directions, vertices, faces, thickness_m, *, pair_budget=262144
):
    """Dense all-ray/all-face reference ->(N,7F) unmerged interval tensors.

    Face f owns columns7*f through7*f+6, with PRIMITIVE_NAMES order. Work is
    chunked by a positive pair budget, but final dense outputs still require
    O(N*F) memory. Use the paired API for certified sparse support. Empty rays or
    faces produce their exact empty shapes. There is no automatic culling/cache.
    """
    if origins.ndim != 2 or origins.shape[-1] != 3 or directions.shape != origins.shape:
        raise ValueError("Ray origins/directions must be matching(N,3) tensors")
    if vertices.ndim != 2 or vertices.shape[-1] != 3 or faces.ndim != 2 or faces.shape[-1] != 3:
        raise ValueError("Vertices(V,3) and source faces(F,3) required")
    if faces.dtype not in (torch.int32, torch.int64) or faces.device != vertices.device:
        raise ValueError("Source faces must be integer IDs on the geometry device")
    if pair_budget < 1:
        raise ValueError("pair_budget must be positive")
    thickness = torch.as_tensor(thickness_m, dtype=origins.dtype, device=origins.device)
    if thickness.ndim > 1 or (thickness.ndim and thickness.shape != (len(faces),)):
        raise ValueError("Physical thickness must be scalar or one value per face")
    if not len(origins) or not len(faces):
        shape = (len(origins), PRIMITIVES_PER_FACE * len(faces))
        return (
            origins.new_zeros(shape),
            origins.new_zeros(shape),
            torch.zeros(shape, dtype=torch.bool, device=origins.device),
        )
    origins, directions, vertices = (
        _GeometryInputGuard.apply(value) for value in (origins, directions, vertices)
    )
    thickness = _GeometryInputGuard.apply(thickness).expand(len(faces))
    output = []
    ray_chunk = max(1, pair_budget // len(faces))
    for start in range(0, len(origins), ray_chunk):
        o, d = origins[start : start + ray_chunk], directions[start : start + ray_chunk]
        face_chunk = max(1, pair_budget // len(o))
        blocks = []
        for first in range(0, len(faces), face_chunk):
            triangle = vertices[faces[first : first + face_chunk]]
            count = len(triangle)
            intervals = triangle_ray_intervals_paired(
                o[:, None].expand(-1, count, -1).reshape(-1, 3),
                d[:, None].expand(-1, count, -1).reshape(-1, 3),
                triangle[None].expand(len(o), -1, -1, -1).reshape(-1, 3, 3),
                thickness[first : first + face_chunk][None].expand(len(o), -1).reshape(-1),
            )
            blocks.append(
                tuple(value.reshape(len(o), count * PRIMITIVES_PER_FACE) for value in intervals)
            )
        output.append(tuple(torch.cat([block[i] for block in blocks], -1) for i in range(3)))
    return tuple(torch.cat([block[i] for block in output], 0) for i in range(3))


def _distance_squared_reference(points, triangle):
    """Independent point distance: projected face or closest of three segments."""
    a, b, c = triangle.unbind(-2)
    ab, ac = b - a, c - a
    q = points - a
    normal = torch.linalg.cross(ab, ac)
    norm2 = normal.square().sum(-1)
    safe_norm2 = torch.where(norm2 > 0, norm2, 1)
    height_dot = (q * normal).sum(-1)
    projected = q - height_dot[..., None] * normal / safe_norm2[..., None]
    aa, bb, cc = ab.square().sum(-1), (ab * ac).sum(-1), ac.square().sum(-1)
    first, second = (projected * ab).sum(-1), (projected * ac).sum(-1)
    determinant = aa * cc - bb.square()
    safe_det = torch.where(determinant > 0, determinant, 1)
    u, v = (cc * first - bb * second) / safe_det, (aa * second - bb * first) / safe_det
    face_valid = (norm2 > 0) & (u >= 0) & (v >= 0) & (u + v <= 1)
    best = torch.where(face_valid, height_dot.square() / safe_norm2, float("inf"))
    for start, stop in ((a, b), (b, c), (c, a)):
        edge = stop - start
        length2 = edge.square().sum(-1)
        fraction = ((points - start) * edge).sum(-1) / torch.where(length2 > 0, length2, 1)
        nearest = start + fraction.clamp(0, 1)[..., None] * edge
        best = torch.minimum(best, (points - nearest).square().sum(-1))
    return best


def triangle_ray_membership_reference(
    origins, directions, vertices, faces, thickness_m, parameters, *, pair_budget=262144
):
    """Independent dense sampled distance predicate, not an interval/VJP shortcut.

    ``parameters`` is(T,) or(N,T); result(N,T) is the physical union membership.
    This uses projected-face/segment distances, independent of ray primitives.
    It supports degenerate triangle hulls. It is a numerical value oracle only;
    finite sample spacing does not certify exact endpoints or shape derivatives.
    """
    t = torch.as_tensor(parameters, dtype=origins.dtype, device=origins.device)
    if t.ndim == 1:
        t = t[None].expand(len(origins), -1)
    if t.ndim != 2 or t.shape[0] != len(origins) or pair_budget < 1:
        raise ValueError("Ray parameters must be(T,) or(N,T), with positive pair budget")
    positions = origins[:, None] + t[..., None] * directions[:, None]
    flat = positions.reshape(-1, 3)
    result = torch.zeros(len(flat), dtype=torch.bool, device=origins.device)
    thickness = torch.as_tensor(thickness_m, dtype=origins.dtype, device=origins.device).expand(
        len(faces)
    )
    if not len(faces):
        return result.reshape(t.shape)
    query_chunk = max(1, pair_budget // len(faces))
    for first in range(0, len(flat), query_chunk):
        points = flat[first : first + query_chunk]
        hit = torch.zeros(len(points), dtype=torch.bool, device=origins.device)
        face_chunk = max(1, pair_budget // len(points))
        for start in range(0, len(faces), face_chunk):
            tri = vertices[faces[start : start + face_chunk]][None]
            distance2 = _distance_squared_reference(points[:, None], tri)
            hit = hit | (
                (distance2 <= (thickness[None, start : start + face_chunk] / 2).square())
                & (thickness[None, start : start + face_chunk] >= 0)
            ).any(-1)
        result[first : first + len(points)] = hit
    return result.reshape(t.shape)
