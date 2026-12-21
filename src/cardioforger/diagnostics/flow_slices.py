"""Actual Cartesian voxel/plane intersections for saved MAC velocity displays."""

import numpy as np

_CORNERS = np.array([[a, b, c] for a in (-0.5, 0.5) for b in (-0.5, 0.5) for c in (-0.5, 0.5)])
_EDGES = np.array(
    [
        (a, b)
        for a in range(8)
        for b in range(a + 1, 8)
        if np.count_nonzero(_CORNERS[a] != _CORNERS[b]) == 1
    ]
)


def voxel_plane_sections(shape, origin_m, spacing_m, plane, limits_mm):
    """Return cell indices and true projected cube sections, without resampling.

    Origin denotes mask cell centers. Face-coincident cuts use the negative
    half-space cell, avoiding duplicate colored faces. Repeated polygon vertices
    are harmless padding; no triangles are invented across absent fluid cells.
    """
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=float), (3,))
    normal = np.asarray(plane["normal"], dtype=float)
    u, v = np.asarray(plane["u"]), np.asarray(plane["v"])
    if not np.allclose(
        np.stack((u, v, normal)) @ np.stack((u, v, normal)).T, np.eye(3), rtol=0, atol=1e-8
    ):
        raise ValueError("An orthonormal physical viewing plane is required")
    if np.any(spacing <= 0):
        raise ValueError("Positive native voxel spacing required")
    plane_origin = np.asarray(plane["origin"]) / 1000
    ids = np.indices(shape).reshape(3, -1).T
    centers = np.asarray(origin_m) + ids * spacing
    delta = centers - plane_origin
    distance = delta @ normal
    radius = np.abs(normal) @ spacing / 2
    lo, hi = np.asarray(limits_mm) / 1000
    xy = np.column_stack((delta @ u, delta @ v))
    margin = np.linalg.norm(spacing)
    keep = (
        (distance >= -radius)
        & (distance < radius)
        & np.all((xy >= lo - margin) & (xy <= hi + margin), axis=1)
        & np.all(ids < np.asarray(shape) - 1, axis=1)
    )
    ids, centers, distance = ids[keep], centers[keep], distance[keep]
    vertices = centers[:, None, :] + _CORNERS[None] * spacing
    signed = distance[:, None] + (_CORNERS * spacing) @ normal
    first, last = signed[:, _EDGES[:, 0]], signed[:, _EDGES[:, 1]]
    epsilon = 1e-12 * np.max(spacing)
    crossing = ((first <= epsilon) & (last >= -epsilon)) | ((last <= epsilon) & (first >= -epsilon))
    fraction = np.divide(
        first, first - last, out=np.zeros_like(first), where=np.abs(first - last) > epsilon
    )
    ends = vertices[:, _EDGES]
    intersections = ends[:, :, 0] + fraction[..., None] * (ends[:, :, 1] - ends[:, :, 0])
    projected = (
        np.stack(((intersections - plane_origin) @ u, (intersections - plane_origin) @ v), axis=-1)
        * 1000
    )
    count = crossing.sum(axis=1)
    center = (
        np.sum(np.where(crossing[..., None], projected, 0), axis=1) / np.maximum(count, 1)[:, None]
    )
    angle = np.arctan2(
        projected[..., 1] - center[:, None, 1], projected[..., 0] - center[:, None, 0]
    )
    order = np.argsort(np.where(crossing, angle, np.inf), axis=1, kind="stable")
    polygon = np.take_along_axis(projected, order[..., None], axis=1)
    polygon = np.where((np.arange(12)[None] < count[:, None])[..., None], polygon, polygon[:, :1])
    area = 0.5 * np.abs(
        np.sum(
            polygon[..., 0] * np.roll(polygon[..., 1], -1, axis=1)
            - polygon[..., 1] * np.roll(polygon[..., 0], -1, axis=1),
            axis=1,
        )
    )
    nonempty = (count >= 3) & (area > 1e-12)
    return ids[nonempty], polygon[nonempty]


def native_cell_values(field, indices, polygons):
    """Average opposing native MAC faces for a cell-centered display vector.

    This changes no saved samples or solver state. The producer's Boolean fluid
    mask gates cells; no wrapping or velocity interpolation is applied.
    """
    if field.layout != "mac-lower-faces":
        raise ValueError("Native voxel colors require saved MAC lower-face velocities")
    selected = field.fluid_mask[tuple(indices.T)]
    ids, polygons = indices[selected], polygons[selected]
    velocity = np.empty((len(ids), 3))
    for component in range(3):
        upper = ids.copy()
        upper[:, component] += 1
        velocity[:, component] = 0.5 * (
            field.velocity_m_s[component][tuple(ids.T)]
            + field.velocity_m_s[component][tuple(upper.T)]
        )
    if not np.isfinite(velocity).all():
        raise ValueError("Nonfinite native MAC cell velocity prevents rendering")
    return ids, polygons, velocity
