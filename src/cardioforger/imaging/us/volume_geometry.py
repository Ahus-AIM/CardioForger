"""Physical rectangular-pyramid coordinates and fixed LV multiplanar geometry."""

from dataclasses import asdict, dataclass
from itertools import product

import numpy as np


def _points(points):
    p = np.asarray(points, dtype=float)
    if p.ndim < 1 or p.shape[-1] != 3 or not np.isfinite(p).all():
        raise ValueError("Finite world points with last dimension 3 required")
    return p


def world_points(spec, probe):
    """Grid [range, azimuth, elevation, xyz]; USProbe basis vectors are rows."""
    r, a, e = np.meshgrid(*spec.coordinates(), indexing="ij")
    if spec.geometry == "sector_stack":
        d = np.stack((np.sin(a), np.cos(a) * np.sin(e), np.cos(a) * np.cos(e)), -1)
    else:
        d = np.stack((np.tan(a), np.tan(e), np.ones_like(a)), -1)
        d /= np.linalg.norm(d, axis=-1, keepdims=True)
    return (r[..., None] * d) @ probe.rotation() + np.asarray(probe.origin_m)


def polar_coordinates(points_world, probe, *, geometry="sector_stack"):
    q = (_points(points_world) - np.asarray(probe.origin_m)) @ probe.rotation().T
    return np.stack(
        (
            np.linalg.norm(q, axis=-1),
            np.arctan2(
                q[..., 0],
                np.linalg.norm(q[..., 1:], axis=-1) if geometry == "sector_stack" else q[..., 2],
            ),
            np.arctan2(q[..., 1], q[..., 2]),
        ),
        -1,
    ), q[..., 2]


def normalized_coordinates(points_world, spec, probe):
    """Return [range, azimuth, elevation] in [-1,1] and an explicit valid mask."""
    p, z = polar_coordinates(points_world, probe, geometry=spec.geometry)
    lo = np.array(
        [
            spec.near_m,
            -np.deg2rad(spec.azimuth_span_deg) / 2,
            -np.deg2rad(spec.elevation_span_deg) / 2,
        ]
    )
    hi = np.array([spec.far_m, -lo[1], -lo[2]])
    n = 2 * (p - lo) / (hi - lo) - 1
    # Permit floating round-off at faces; never project truly outside points onto them.
    valid = (z > 0) & (np.abs(n) <= 1 + 1e-12).all(axis=-1)
    return n, valid


def coverage(points_world, spec, probe):
    p, z = polar_coordinates(points_world, probe, geometry=spec.geometry)
    _, valid = normalized_coordinates(points_world, spec, probe)
    if not valid.size:
        raise ValueError("Coverage requires nonempty anatomical support")
    return {
        "points": int(valid.size),
        "covered": int(valid.sum()),
        "complete": bool(valid.all()),
        "radial_clearance_m": float(
            np.minimum(p[..., 0] - spec.near_m, spec.far_m - p[..., 0]).min()
        ),
        "azimuth_clearance_deg": float(
            spec.azimuth_span_deg / 2 - np.rad2deg(abs(p[..., 1])).max()
        ),
        "elevation_clearance_deg": float(
            spec.elevation_span_deg / 2 - np.rad2deg(abs(p[..., 2])).max()
        ),
        "behind_probe": int((z <= 0).sum()),
        "outside_indices": np.flatnonzero(~valid).tolist(),
    }


@dataclass(frozen=True)
class MPRPlane:
    label: str
    center_m: tuple
    horizontal: tuple
    vertical: tuple
    extent_m: tuple
    pixels: tuple = (256, 256)

    def __post_init__(self):
        c, h, v = (_points(getattr(self, k)) for k in ("center_m", "horizontal", "vertical"))
        if any(a.shape != (3,) for a in (c, h, v)):
            raise ValueError("Plane vectors must have three entries")
        if (
            not np.isclose(h @ h, 1, rtol=0, atol=1e-9)
            or not np.isclose(v @ v, 1, rtol=0, atol=1e-9)
            or abs(h @ v) > 1e-9
        ):
            raise ValueError("Plane axes must be orthonormal")
        if len(self.extent_m) != 2 or any(not np.isfinite(x) or x <= 0 for x in self.extent_m):
            raise ValueError("Plane extent requires two positive metres")
        if len(self.pixels) != 2 or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 2 for n in self.pixels
        ):
            raise ValueError("Plane pixels require two integer counts >=2")
        for k in ("center_m", "horizontal", "vertical", "extent_m", "pixels"):
            object.__setattr__(self, k, tuple(getattr(self, k)))

    @property
    def normal(self):
        return np.cross(self.horizontal, self.vertical)

    def points(self):
        rows, cols = self.pixels
        x = np.linspace(-0.5, 0.5, cols) * self.extent_m[0]
        y = np.linspace(-0.5, 0.5, rows) * self.extent_m[1]
        return (
            np.asarray(self.center_m)
            + x[None, :, None] * np.asarray(self.horizontal)
            + y[:, None, None] * np.asarray(self.vertical)
        )

    def to_dict(self):
        return asdict(self)


def lv_planes(
    base_m, apex_m, septal_direction, *, width_m, margin_m=0.005, pixels=(256, 256), sax_count=9
):
    """Frozen LV-axis reformats; screen normal looks from apex toward base.

    Angles are right-hand rotations about the apex-to-base axis, hence the
    triplane order is 0, -60, -120 in this basis. Angles alone do not
    establish clinical view identities for an arbitrary starting plane.
    The earlier helper orders centers base to apex; sector_planes supplies
    the requested shallow-to-deep stack independently of viewing direction.
    """
    if type(sax_count) is not int or sax_count < 1:
        raise ValueError("Positive SAX plane count required")
    base, apex, septal = map(_points, (base_m, apex_m, septal_direction))
    if any(x.shape != (3,) for x in (base, apex, septal)):
        raise ValueError("LV landmarks must be three-vectors")
    u = apex - base
    length = np.linalg.norm(u)
    if length <= 1e-9 or not np.isfinite(margin_m) or margin_m < 0:
        raise ValueError("Distinct LV landmarks and nonnegative margin required")
    u /= length
    v = septal - (septal @ u) * u
    if np.linalg.norm(v) <= 1e-9:
        raise ValueError("Septal direction must define a transverse orientation")
    v /= np.linalg.norm(v)
    # u points base -> apex. With horizontal to image right and vertical down,
    # cross(horizontal, vertical) must point apex -> base in both SAX modes.
    w = np.cross(v, u)
    planes = []
    for angle in (0, -60, -120):
        phi = np.deg2rad(angle)
        h = np.cos(phi) * v + np.sin(phi) * w
        planes.append(
            MPRPlane(
                f"LAX {angle} deg",
                tuple((base + apex) / 2),
                tuple(h),
                tuple(-u),
                (width_m, length + 2 * margin_m),
                pixels,
            )
        )
    for j in range(sax_count):
        center = base + ((j + 0.5) / sax_count) * length * u
        planes.append(
            MPRPlane(
                f"SAX {j + 1:02d}", tuple(center), tuple(v), tuple(w), (width_m, width_m), pixels
            )
        )
    return tuple(planes)


def sector_planes(
    base_m,
    apex_m,
    septal_direction,
    probe,
    spec,
    *,
    sax_width_m,
    pixels=(256, 256),
    sax_start_depth_m=None,
    sax_orientation="lv",
):
    """Probe/LV triplanes and shallow-to-deep SAX, viewed apex toward base.

    Apical 0/-60/-120 angles are right-hand rotations about the probe depth
    axis in probe mode. In LV mode all twelve planes share the apex-to-mitral
    centerline: apical vertical axes and SAX normals follow it. This changes
    reformats, never the physical acquisition. Bounds retain the acquired top;
    unacquired intersections remain masked rather than inventing a new sector.
    """
    if sax_orientation not in ("lv", "probe"):
        raise ValueError("SAX orientation must be lv or probe")
    axis = np.asarray(probe.axis)
    origin = np.asarray(probe.origin_m)
    base, apex = _points(base_m), _points(apex_m)
    view_axis = axis
    anchor = origin
    if sax_orientation == "lv":
        view_axis = base - apex
        length = np.linalg.norm(view_axis)
        if length <= 1e-9 or view_axis @ axis <= 1e-9:
            raise ValueError("LV axis must advance into the probe beam")
        view_axis /= length
        # Closest point on the anatomical line to the probe. It is a reformat
        # origin, not a translated probe or a new physical acquisition apex.
        anchor = apex + ((origin - apex) @ view_axis) * view_axis
    across = _points(septal_direction) - np.dot(septal_direction, view_axis) * view_axis
    if np.linalg.norm(across) < 1e-9:
        across = np.asarray(probe.lateral_axis) - np.dot(probe.lateral_axis, view_axis) * view_axis
    across /= np.linalg.norm(across)
    around = np.cross(view_axis, across)
    # A bounding square includes diagonal intersections as well as principal fans.
    a, e = np.deg2rad([spec.azimuth_span_deg, spec.elevation_span_deg]) / 2
    half_width = spec.far_m * np.sqrt(1 - (np.cos(a) * np.cos(e)) ** 2)
    low, high = 0.0, spec.far_m
    if sax_orientation == "lv" and (
        not np.allclose(view_axis, axis, atol=1e-12, rtol=0)
        or not np.allclose(anchor, origin, atol=1e-12, rtol=0)
    ):
        # Conservative acquisition box contains every beam, including the
        # near-field top and curved range boundary, under either geometry.
        corners = (
            np.array(
                list(
                    product(
                        (-spec.far_m * np.sin(a), spec.far_m * np.sin(a)),
                        (-spec.far_m * np.sin(e), spec.far_m * np.sin(e)),
                        (spec.near_m * np.cos(a) * np.cos(e), spec.far_m),
                    )
                )
            )
            @ probe.rotation()
            + origin
        )
        relative = corners - anchor
        low = min(low, float((relative @ view_axis).min()))
        high = max(high, float((relative @ view_axis).max()))
        for angle in (0, -60, -120):
            phi = np.deg2rad(angle)
            horizontal = np.cos(phi) * across + np.sin(phi) * around
            half_width = max(half_width, float(np.abs(relative @ horizontal).max()))
    center = anchor + 0.5 * (low + high) * view_axis
    apical = []
    for angle in (0, -60, -120):
        phi = np.deg2rad(angle)
        horizontal = np.cos(phi) * across + np.sin(phi) * around
        apical.append(
            MPRPlane(
                f"{'LV apical' if sax_orientation == 'lv' else 'Apical'} {angle} deg",
                tuple(center),
                tuple(horizontal),
                tuple(view_axis),
                (2 * half_width, high - low),
                pixels,
            )
        )
    sax = lv_planes(
        base_m, apex_m, septal_direction, width_m=sax_width_m, pixels=pixels, sax_count=9
    )[3:]
    if sax_start_depth_m is not None:
        # The mitral center can lie at or beyond the spherical range cap. A
        # plane there has a point-like acquired footprint even if its label is
        # a reasonable anatomical depth. Keep a substantial range chord: its
        # radius is at least R*sin(the wider sector half-angle). Apply the same
        # bound to both orientations so toggling them preserves slice depths.
        lv_axis = base - apex
        lv_axis /= np.linalg.norm(lv_axis)
        projected = float(lv_axis @ axis)
        if projected <= 1e-9:
            raise ValueError("LV axis must advance into the probe beam")
        range_offset = spec.far_m * np.cos(max(a, e))
        lv_limit = (
            float((apex - origin) @ axis)
            + (range_offset - float((apex - origin) @ lv_axis)) * projected
        )
        end_depth = min(float((base - origin) @ axis), range_offset, lv_limit)
        if not np.isfinite(sax_start_depth_m) or not 0 <= sax_start_depth_m < end_depth:
            raise ValueError("SAX start depth must precede the usable LV acquisition")
        depths = np.linspace(sax_start_depth_m, end_depth, 9)
        if sax_orientation == "lv":
            projected_length = float((base - apex) @ axis)
            if projected_length <= 1e-9:
                raise ValueError("LV axis must advance into the probe beam")
            fractions = (depths - (apex - origin) @ axis) / projected_length
            centres = apex + fractions[:, None] * (base - apex)
            horizontal, vertical = sax[0].horizontal, sax[0].vertical
        else:
            centres = origin + depths[:, None] * axis
            horizontal, vertical = probe.lateral_axis, probe.elevation_axis
        sax = tuple(
            MPRPlane(
                f"SAX {j + 1:02d} | {depth * 100:.1f} cm",
                tuple(centre),
                horizontal,
                vertical,
                (sax_width_m, sax_width_m),
                pixels,
            )
            for j, (depth, centre) in enumerate(zip(depths, centres, strict=True))
        )
    return tuple(apical) + sax
