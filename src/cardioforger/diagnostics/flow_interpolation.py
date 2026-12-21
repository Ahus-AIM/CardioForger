"""Optional smooth flow display: velocity interpolated at the slice pixel centers.

The default native display colors each 1.5 mm voxel/plane section with one value
(``flow_slices.native_cell_values``). With ``--interpolate-flow`` the cut is instead a regular
grid of small square pixels in the fixed plane. Each pixel center samples the cell-centered
velocity vector field (opposing MAC faces averaged, as in the voxel display) by trilinear
interpolation in space, weighting only fluid cells (normalized interpolation), so values never
bleed across walls or leaflet-blocked cells. A pixel is drawn only where its center lies in a
fluid cell. When the display time lies between two saved flow clocks, the two clocks' sampled
vectors are blended linearly in time. Colors are always computed afterwards from the
interpolated vector (house wheel and speed brightness); colors are never interpolated.

Display only: no saved sample, solver state or physics changes.
"""

import numpy as np

DEFAULT_PIXEL_MM = 0.5
_OFFSETS = np.array([[a, b, c] for a in (0, 1) for b in (0, 1) for c in (0, 1)])


def cell_centred_velocity(field):
    """Cell-centered vector field and its usable-cell mask from a saved MAC lower-face field.

    A cell is usable when it is fluid and its upper faces exist (no wrapping at the last
    index) and every averaged value is finite.
    """
    if field.layout != "mac-lower-faces":
        raise ValueError("Interpolated flow display requires saved MAC lower-face velocities")
    mask = np.asarray(field.fluid_mask, dtype=bool)
    velocity = np.zeros((*mask.shape, 3))
    usable = mask.copy()
    for component in range(3):
        faces = np.asarray(field.velocity_m_s[component], dtype=float)
        upper = [slice(None)] * 3
        lower = [slice(None)] * 3
        upper[component] = slice(1, None)
        lower[component] = slice(None, -1)
        average = np.zeros(mask.shape)
        average[tuple(lower)] = 0.5 * (faces[tuple(lower)] + faces[tuple(upper)])
        velocity[..., component] = average
        edge = [slice(None)] * 3
        edge[component] = slice(-1, None)
        usable[tuple(edge)] = False
    usable &= np.isfinite(velocity).all(axis=-1)
    return np.where(usable[..., None], velocity, 0.0), usable


def sample_normalised(velocity, usable, origin_m, spacing_m, points_m):
    """Trilinear velocity at ``points_m`` using only usable cells; ``(vectors, inside)``.

    The value is ``sum(w_c v_c) / sum(w_c)`` over the eight surrounding cell centers with
    trilinear weights ``w_c`` that are zero for unusable cells. A point is ``inside`` when its
    nearest cell center is usable (so the displayed fluid footprint is the voxel footprint).
    """
    spacing = np.broadcast_to(np.asarray(spacing_m, dtype=float), (3,))
    grid = (np.asarray(points_m, dtype=float) - np.asarray(origin_m, dtype=float)) / spacing
    shape = np.array(usable.shape)
    lower = np.floor(grid).astype(np.int64)
    fraction = grid - lower
    nearest = np.rint(grid).astype(np.int64)
    in_range = np.all((nearest >= 0) & (nearest < shape), axis=1)
    inside = np.zeros(len(grid), dtype=bool)
    inside[in_range] = usable[tuple(nearest[in_range].T)]
    total = np.zeros(len(grid))
    value = np.zeros((len(grid), 3))
    for offset in _OFFSETS:
        corner = lower + offset
        valid = np.all((corner >= 0) & (corner < shape), axis=1)
        weight = np.prod(np.where(offset, fraction, 1 - fraction), axis=1)
        index = tuple(np.clip(corner, 0, shape - 1).T)
        weight = np.where(valid & usable[index], weight, 0.0)
        total += weight
        value += weight[:, None] * velocity[index]
    inside &= total > 0
    result = np.zeros_like(value)
    result[inside] = value[inside] / total[inside, None]
    return result, inside


def pixel_template(plane, limits_mm, pixel_mm=DEFAULT_PIXEL_MM):
    """Pixel centers (m, 3) and square outlines (n, 4, 2) in plane millimetres.

    The grid is anchored at the plane origin, so it is the same for every frame.
    """
    if not np.isfinite(pixel_mm) or pixel_mm <= 0:
        raise ValueError("A positive interpolation pixel size is required")
    lo, hi = np.asarray(limits_mm, dtype=float)
    lo_index, hi_index = np.ceil(lo / pixel_mm - 0.5), np.floor(hi / pixel_mm - 0.5)
    u_axis = (np.arange(lo_index[0], hi_index[0] + 1) + 0.5) * pixel_mm
    v_axis = (np.arange(lo_index[1], hi_index[1] + 1) + 0.5) * pixel_mm
    uu, vv = np.meshgrid(u_axis, v_axis, indexing="ij")
    uv = np.column_stack((uu.ravel(), vv.ravel()))
    origin = np.asarray(plane["origin"], dtype=float)
    points = (
        origin + uv[:, :1] * np.asarray(plane["u"]) + uv[:, 1:] * np.asarray(plane["v"])
    ) / 1000.0
    half = pixel_mm / 2
    corners = np.array([[-half, -half], [half, -half], [half, half], [-half, half]])
    return points, uv[:, None, :] + corners[None]


def blend_samples(first, second, weight):
    """Linear blend in time of two ``(vectors, inside)`` samples; ``weight`` is the second's.

    Where only one clock has fluid at the pixel, that clock's vector is used unchanged.
    """
    (va, ma), (vb, mb) = first, second
    if not 0.0 <= weight <= 1.0:
        raise ValueError("Time interpolation weight must lie in [0, 1]")
    wa = np.where(ma, 1.0 - weight, 0.0)
    wb = np.where(mb, weight, 0.0)
    total = wa + wb
    inside = total > 0
    result = np.zeros_like(va)
    result[inside] = (wa[inside, None] * va[inside] + wb[inside, None] * vb[inside]) / total[
        inside, None
    ]
    return result, inside


class CentredField:
    """A saved field reduced once to its cell-centered vectors (shared by all views)."""

    def __init__(self, field):
        self.velocity, self.usable = cell_centred_velocity(field)
        self.origin_m = np.asarray(field.origin_m, dtype=float)
        self.spacing_m = np.broadcast_to(np.asarray(field.spacing_m, dtype=float), (3,))

    def sample(self, points_m):
        return sample_normalised(
            self.velocity, self.usable, self.origin_m, self.spacing_m, points_m
        )


def interpolated_cut(centred, plane, limits_mm, pixel_mm=DEFAULT_PIXEL_MM, templates=None):
    """Display cut of one view in the layout of ``connected_flow_video.native_cuts``.

    ``centred`` is a :class:`CentredField` or ``(centred_a, centred_b, weight)`` for a display
    time between two saved clocks. Returns ``(velocity (n, 3), centers (n, 2),
    polygons (n, 4, 2), ids (n, 3))`` for the pixels drawn; ``ids`` are the nearest cell
    indices of the nearer field.
    """
    key = ("pixels", tuple(np.ravel(plane["origin"])), tuple(np.ravel(limits_mm)), pixel_mm)
    if templates is not None and key in templates:
        points, polygons = templates[key]
    else:
        points, polygons = pixel_template(plane, limits_mm, pixel_mm)
        if templates is not None:
            templates[key] = (points, polygons)
    first, second, weight = centred if isinstance(centred, tuple) else (centred, centred, 0.0)
    if weight == 0.0:
        vectors, inside = first.sample(points)
    elif weight == 1.0:
        vectors, inside = second.sample(points)
    else:
        vectors, inside = blend_samples(first.sample(points), second.sample(points), weight)
    nearer = first if weight < 0.5 else second
    ids = np.rint((points[inside] - nearer.origin_m) / nearer.spacing_m).astype(np.int64)
    return vectors[inside], polygons[inside].mean(axis=1), polygons[inside], ids
