"""Where each carried patient artery ends at its root: clip and elbow.

(The veins: ``accommodation_entry``.)

The accommodation map carries the CT vessels onto the simulated heart, but a CT artery leaves its
root at its own angle to the opening of the native stub. Each arterial port (``aortic``,
``pulmonary``) is therefore finished locally and in closed form:

* ``elbow``: per port, in the rim frame (center ``c``, outward normal ``a``, the lumen polygon),
  a short straight lead-out along ``a`` followed by a circular arc of radius ``rho`` in the plane of
  ``a`` and ``d`` (the direction in which the patient's vessel leaves, from a first map), tangent
  to ``a`` at its start and to ``d`` at its end, sweeping the elbow angle between them.
  ``rho`` is at least ``rho_factor`` times the outer radius (lumen plus wall) of the sections and
  follows from the arc length cap; the bound wins over the cap. The map is then aimed at the far
  end: the vessel's cut section is carried to the end of the arc, normal along ``d``.
* ``loft``: the section along the elbow goes from the rim's lumen polygon to the warped vessel's
  section with the area changing monotonically (a smoothstep of the arc fraction); the wall goes
  from the rim's declared band to the vessel's. A collar is a signed distance and wall thickness
  per system, smooth-united with the vessel's: the rim face is sealed by construction.
* ``clip``: the part of the vessel upstream of the cut section is removed at query time, in the
  patient's frame, on the vessel's own centerline path (a tube around the path cut by the plane
  normal to the vessel, as the bridge package's ``BodyClip``). Other vessels of the same system
  outside the tube are untouched; the stored bodies are never edited.
* ``set-back``: a lumen keeps a wall of its own thickness against the swept heart. The elbow's own
  mouth (the part of its collar inside the swept heart's closed rim) is exempt by construction.

``plan_joins`` is the static part (once per map); ``JoinedPorts`` the per-frame part: the elbow
of each frame follows that frame's rim, its far end is carried by the frame field; with
``plan.entries`` it also carries the venous entries of the frame (``accommodation_entry``).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS, WALL_CODE

VERSION = "accommodation-join-v3"
ARTERIAL_PORTS = ("aortic", "pulmonary")


@dataclass(frozen=True)
class JoinSettings:
    arc_cap_artery_mm: float = 30.0  # length cap of the elbow (lead-out plus arc)
    lead_factor: float = 0.3  # straight lead-out along the rim normal, in rim radii
    rho_factor: float = 1.2  # the bend radius is at least this times the outer section radius
    rho_max_mm: float = 60.0
    max_slope: float = 0.5  # reported limit of the radius slope along the elbow
    tail_mm: float = 4.0  # the elbow continues this far along the vessel beyond the cut plane
    overlap_mm: float = 1.0  # the elbow starts this far behind the rim face (inside the stub)
    clip_blend_mm: float = 1.0
    union_blend_mm: float = 2.0
    union_blend_trunk_mm: float = 3.0  # at a bifurcation (the pulmonary trunk)
    tube_factor: float = 1.15  # clip tube radius: largest outer radius times this plus margin
    tube_margin_mm: float = 1.0
    back_mm: float = 40.0  # the clip tube reaches this far upstream of the port station
    direction_window_mm: tuple = (8.0, 28.0)  # stations after the matched one that give ``d``
    aim_max_shift_mm: float = 12.0  # the map is aimed at most this far from where it lands
    samples: int = 64  # centerline samples of the elbow
    mouth_mm: float = 4.0  # the elbow's mouth: its collar within this arc length of the rim face
    # the veins' entries (``accommodation_entry``)
    aim_station_mm: float = 2.0  # the station of a vein that the map carries to the base ring
    entry_depth_mm: float = 3.0  # the entry point lies this far inside the cavity
    entry_flare: float = 1.1  # radius at the entry point over the vein's radius (1.0 to 1.2)
    entry_blend: float = 0.5  # weight of -m in the entry direction at the entry point
    entry_handle: float = 1.0 / 3.0  # Bezier handle length, in chords
    entry_lead_mm: float = 4.0  # the straight leg through b starts this far outside the wall
    entry_samples: int = 48
    entry_blend_mm: float = 2.0  # smooth union of the vein and the entry tube
    entry_clearance_mm: float = 1.0  # the cut lies this far outside the swept heart (lumen radius)
    entry_patch_margin_mm: float = (
        3.0  # carved wall patch: scaled tube footprint plus this around b
    )
    entry_patch_scale: float = 1.5  # the footprint on the wall, in tube radii over the cosine
    clip_extent_mm: float = 24.0  # half width of the sections that size the clip tube
    end_extent_mm: float = 16.0  # half width of the sections that measure the cut's radius

    def to_dict(self):
        return dict(self.__dict__)


# ------------------------------------------------------------------------------- geometry
def _lerp(v, k, tk):
    t = tk.reshape(-1, *([1] * (v.dim() - 1)))
    return v[k] * (1 - t) + v[k + 1] * t


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def unit(v):
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def basis(axis):
    axis = unit(axis)
    e1 = unit(np.cross(axis, [0, 1, 0] if abs(axis[1]) < 0.9 else [1, 0, 0]))
    return e1, np.cross(axis, e1)


def polyline_distance(points, path, radius, wall=None, chunk=100_000):
    """Distance of ``points`` (M, 3) to the round-cone tube along ``path`` (K, 3) with ``radius``
    (K,) (negative inside); also the wall thickness (interpolated like the radius) at the nearest
    point and the arc length parameter (K-fractional) of it."""
    dev = points.device
    a = torch.as_tensor(path[:-1], dtype=torch.float32, device=dev)
    b = torch.as_tensor(path[1:], dtype=torch.float32, device=dev)
    r = torch.as_tensor(radius, dtype=torch.float32, device=dev)
    w = (
        torch.zeros_like(r)
        if wall is None
        else torch.as_tensor(wall, dtype=torch.float32, device=dev)
    )
    ab = b - a
    inv = 1.0 / (ab * ab).sum(-1).clamp_min(1e-12)
    dist = torch.empty(len(points), dtype=torch.float32, device=dev)
    wall_out = torch.empty_like(dist)
    for s in range(0, len(points), chunk):
        p = points[s : s + chunk, None, :]
        t = (((p - a) * ab).sum(-1) * inv).clamp(0.0, 1.0)
        near = a + t[..., None] * ab
        rr = r[:-1] + t * (r[1:] - r[:-1])
        d = (p - near).norm(dim=-1) - rr
        best, k = d.min(1)
        tk = t.gather(1, k[:, None])[:, 0]
        dist[s : s + chunk] = best
        wall_out[s : s + chunk] = w[:-1][k] + tk * (w[1:][k] - w[:-1][k])
    return dist, wall_out


def polygon_distance_batch(uv, polygons, chunk=100_000):
    """Signed distance (negative inside) of 2D points ``uv`` (M, 2) to one polygon each,
    ``polygons`` (M, K, 2)."""
    out = torch.empty(len(uv), dtype=torch.float32, device=uv.device)
    for s in range(0, len(uv), chunk):
        p, a = uv[s : s + chunk, None, :], polygons[s : s + chunk]
        b = torch.roll(a, -1, 1)
        ab = b - a
        inv = 1.0 / (ab * ab).sum(-1).clamp_min(1e-12)
        t = (((p - a) * ab).sum(-1) * inv).clamp(0, 1)
        d = (p - (a + t[..., None] * ab)).norm(dim=-1).min(1)[0]
        pu, pv = p[..., 0], p[..., 1]
        cond = (a[..., 1] > pv) != (b[..., 1] > pv)
        dy = b[..., 1] - a[..., 1]
        dy = torch.where(dy.abs() < 1e-12, torch.full_like(dy, 1e-12), dy)
        x_at = a[..., 0] + (pv - a[..., 1]) * (b[..., 0] - a[..., 0]) / dy
        inside = ((cond & (pu < x_at)).sum(1) % 2) == 1
        out[s : s + chunk] = torch.where(inside, -d, d)
    return out


def union(da, wa, db, wb, k, reach):
    """Smooth union of two (distance, wall) pairs; ``db`` at or beyond ``reach`` is absent."""
    present = db < reach - 1e-3
    h = (0.5 + 0.5 * (da - db) / k).clamp(0.0, 1.0)
    d = da * (1 - h) + db * h - k * h * (1 - h)
    w = wa * (1 - h) + wb * h
    return torch.where(present, d, da), torch.where(present, w, wa)


# ------------------------------------------------------------------------------------ rims
@dataclass(frozen=True)
class RimFrame:
    """The opening of a native stub in one frame (chest mm): lumen polygon, outward axis."""

    centre: np.ndarray
    axis: np.ndarray
    polygon: np.ndarray
    wall_mm: float

    def uv(self, points):
        e1, e2 = basis(self.axis)
        rel = np.asarray(points, np.float64) - self.centre
        return np.stack([rel @ e1, rel @ e2], -1)

    @property
    def radius_mm(self):
        uv = self.uv(self.polygon)
        x, y = uv[:, 0], uv[:, 1]
        area = 0.5 * abs(float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum()))
        return math.sqrt(area / math.pi)

    def support_mm(self, direction):
        """Largest extent of the polygon from the center along ``direction`` (in the rim plane)."""
        d = np.asarray(direction, float) - float(direction @ self.axis) * self.axis
        return float(((self.polygon - self.centre) @ unit(d)).max())

    def long_axis(self):
        """Unit vector in the rim plane along the polygon's longest direction (principal axis)."""
        uv = self.uv(self.polygon)
        uv = uv - uv.mean(0)
        _, vec = np.linalg.eigh(uv.T @ uv)
        e1, e2 = basis(self.axis)
        return unit(vec[0, 1] * e1 + vec[1, 1] * e2)

    @property
    def circumradius_mm(self):
        return float(np.linalg.norm(self.uv(self.polygon), axis=1).max())


class RimProvider:
    """Rim frames of the arterial ports from the native node positions of a frame (``PortSet``
    sections): the native stubs of the veins are not part of a layered model v2."""

    def __init__(self, ports, transform, walls_mm, bands_mm, source_positions_m, device="cuda:0"):
        self.ports, self.transform, self.device = ports, transform, torch.device(device)
        self.walls, self.bands = dict(walls_mm), dict(bands_mm)
        self.source = np.asarray(source_positions_m, np.float64)
        self._cache = {}

    def at(self, positions_m=None):
        pos = self.source if positions_m is None else np.asarray(positions_m, np.float64)
        key = ae.frame_key(positions_m, pos)
        if key in self._cache:
            return self._cache[key]
        out = {}
        for s in self.ports.sections:
            if s.name not in ARTERIAL_PORTS:
                continue
            edges = np.asarray(s.rim_edges)
            nxt = {int(a): int(b) for a, b in edges}
            start = int(edges[0][0])
            loop, cur = [start], nxt[start]
            while cur != start:
                if cur not in nxt or len(loop) > len(edges):
                    raise ValueError(f"the rim of port {s.name} is not one closed loop of edges")
                loop.append(cur)
                cur = nxt[cur]
            poly = (
                self.transform.to_chest(
                    torch.as_tensor(pos[np.array(loop)], device=self.device).float(), self.device
                )
                .cpu()
                .numpy()
                .astype(np.float64)
            )
            c = poly.mean(0)
            area = 0.5 * np.cross(poly - c, np.roll(poly, -1, 0) - c).sum(0)
            axis = unit(area)
            band = self.bands[s.name]
            if band > 0:
                rel = poly - c
                rel = rel - (rel @ axis)[:, None] * axis
                poly = poly - band * rel / np.maximum(
                    np.linalg.norm(rel, axis=1, keepdims=True), 1e-9
                )
            out[s.name] = RimFrame(c, axis, poly, float(self.walls[s.name]))
        self._cache = {key: out}
        return out


# ------------------------------------------------------------------------------ sections
def section_radii(classify, system, centre, tangent, extent=16.0, step=0.4):
    """Lumen and outer (lumen plus wall) radii of the vessel section of ``system`` normal to
    ``tangent`` at ``centre``, from the connected cells nearest the center: equivalent radii and
    the largest distance of the outer section's cells to the center."""
    from scipy import ndimage as ndi

    e1, e2 = basis(tangent)
    g = np.arange(-extent, extent + step, step)
    u, v = np.meshgrid(g, g, indexing="ij")
    pts = np.asarray(centre) + u[..., None] * e1 + v[..., None] * e2
    code = classify(torch.as_tensor(pts.reshape(-1, 3), dtype=torch.float32)).cpu().numpy()
    code = code.reshape(u.shape)
    lumen = code == int(LUMEN_CODE[SYSTEMS.index(system)])
    outer = lumen | (code == int(WALL_CODE[SYSTEMS.index(system)]))
    mid = len(g) // 2

    def component(mask):
        lab, _ = ndi.label(mask)
        k = lab[mid, mid]
        if k == 0 and mask.any():
            idx = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
            k = lab[idx[0][mid, mid], idx[1][mid, mid]]
        return lab == k if k else np.zeros_like(mask)

    cl, co = component(lumen), component(outer)
    if not cl.any():
        return None
    r = lambda m: math.sqrt(m.sum() * step * step / math.pi)  # noqa: E731
    reach = float(np.sqrt(u[co] ** 2 + v[co] ** 2).max()) if co.any() else 0.0
    return {"lumen": r(cl), "outer": r(co) if co.any() else r(cl), "reach": reach}


# ------------------------------------------------------------------------------------ elbow
@dataclass
class Elbow:
    """The closed-form elbow of one port in one frame (chest mm)."""

    centre: np.ndarray
    axis: np.ndarray  # outward normal of the rim, ``a``
    direction: np.ndarray  # the vessel's direction at the far end, ``d``
    bend: np.ndarray  # unit vector in the rim plane towards ``d`` (the bend plane is (a, bend))
    lead_mm: float
    rho_mm: float  # inf for a straight elbow
    theta: float  # elbow angle between ``a`` and ``d`` (rad)
    arc_mm: float
    rho_min_mm: float
    cap_mm: float
    limited: str | None = None

    @property
    def length_mm(self):
        return self.lead_mm + self.arc_mm

    @property
    def theta_deg(self):
        return math.degrees(self.theta)

    def arc_points(self, n):
        """Points, unit tangents and the arc fraction of the lead-out start, its end and ``n``
        samples of the arc (the first arc sample is the lead-out's end)."""
        a, m, c = self.axis, self.bend, self.centre
        p0 = c + self.lead_mm * a
        if not math.isfinite(self.rho_mm) or self.theta < 1e-6:
            u = np.linspace(0.0, 1.0, n)[:, None]
            pts = p0 + u * self.arc_mm * a
            return pts, np.tile(a, (n, 1)), u[:, 0]
        phi = np.linspace(0.0, self.theta, n)[:, None]
        origin = p0 + self.rho_mm * m
        pts = origin - self.rho_mm * np.cos(phi) * m + self.rho_mm * np.sin(phi) * a
        tan = np.sin(phi) * m + np.cos(phi) * a
        return pts, tan, phi[:, 0] / self.theta

    def rotate(self, vectors, phi):
        """``vectors`` carried along the arc by the angle ``phi`` (rotation about a x bend)."""
        k = unit(np.cross(self.axis, self.bend))
        v = np.asarray(vectors, float)
        return (
            v * math.cos(phi) + np.cross(k, v) * math.sin(phi) + k * (v @ k)[..., None]
            * (1 - math.cos(phi))
        )  # fmt: skip


def make_elbow(rim, direction, r_far, w_far, cap_mm, cfg, end=None):
    """The elbow of ``rim`` towards the vessel leaving in ``direction``: lead-out
    ``lead_factor`` rim radii, then the arc of radius ``rho`` tangent to the rim normal.

    Without ``end`` the arc ends tangent to ``direction``: the arc length cap sets ``rho``
    (``(cap - lead) / theta``). With ``end`` (where the carried vessel's cut section is) the arc
    is the circle in the plane of the rim normal and ``end`` through ``end``: ``theta`` and ``rho``
    follow from the lead-out and ``end``, and ``direction`` is met by a small correction of the
    last part (reported as ``mismatch``). In both cases ``rho_min`` is ``rho_factor`` times the
    largest outer radius of the sections in the bend plane (the rim's half-width towards the
    center of the bend and the far radius, plus the wall); ``limited`` says when ``rho`` falls
    short of it (without ``end`` the bound wins over the cap)."""
    a, d = rim.axis, unit(direction)
    lead = cfg.lead_factor * rim.radius_mm
    c = rim.centre
    if end is not None:
        v = np.asarray(end, float) - c
        x, perp = float(v @ a), v - float(v @ a) * a
        y = float(np.linalg.norm(perp))
        if y > 1e-3 and x - lead > 1e-3:
            m = perp / y
            theta = 2.0 * math.atan2(y, x - lead)
            rho = (x - lead) / max(math.sin(theta), 1e-6) if theta < math.pi - 1e-3 else y / 2
            rho_min = cfg.rho_factor * (max(rim.support_mm(m), r_far) + max(rim.wall_mm, w_far))
            arc = rho * theta
            limited = None
            if rho < rho_min:
                limited = f"bend radius {rho:.1f} mm below the bound {rho_min:.1f} mm"
            return Elbow(c, a, unit(math.cos(theta) * a + math.sin(theta) * m), m, lead, rho,
                         theta, arc, rho_min, cap_mm, limited)  # fmt: skip
        length = max(float(np.linalg.norm(v)), 2.0)
        return Elbow(c, a, a, unit(basis(a)[0]), lead, math.inf, 0.0, max(length - lead, 1.0),
                     0.0, cap_mm, "no bend: the end lies on the rim normal")  # fmt: skip
    theta = math.acos(float(np.clip(a @ d, -1.0, 1.0)))
    perp = d - (d @ a) * a
    if theta < 0.03 or np.linalg.norm(perp) < 1e-6:
        length = min(cap_mm, 15.0)
        return Elbow(c, a, a, unit(basis(a)[0]), lead, math.inf, 0.0, max(length - lead, 1.0),
                     0.0, cap_mm)  # fmt: skip
    m = unit(perp)
    rho_min = cfg.rho_factor * (max(rim.support_mm(m), r_far) + max(rim.wall_mm, w_far))
    rho = (cap_mm - lead) / theta
    limited = None
    if rho < rho_min:
        rho = rho_min
        limited = f"bend radius bound {rho_min:.1f} mm wins over the {cap_mm:.0f} mm cap"
    rho = min(rho, cfg.rho_max_mm)
    return Elbow(c, a, d, m, lead, rho, theta, rho * theta, rho_min, cap_mm, limited)


def _area(v):
    """Area of polygons ``v`` (..., K, 2) (shoelace, absolute)."""
    x, y = v[..., 0], v[..., 1]
    return 0.5 * np.abs((x * np.roll(y, -1, -1) - np.roll(x, -1, -1) * y).sum(-1))


def morph_sections(polygon_uv, r_far, g):
    """Section polygons (N, K, 2) whose area goes monotonically from the rim polygon's
    (``polygon_uv``, K vertices) to a circle of radius ``r_far`` with the fraction ``g`` (N,):
    the vertices blend from the polygon's to the circle's (the same K points, spread by arc
    length), then the section is scaled about the center to the area ``pi r^2`` with ``r``
    changing linearly with ``g``. Also returns that equivalent radius (N,)."""
    poly = np.asarray(polygon_uv, float)
    r_rim = math.sqrt(float(_area(poly)) / math.pi)
    seg = np.linalg.norm(np.roll(poly, -1, 0) - poly, axis=1)
    frac = np.concatenate([[0.0], np.cumsum(seg)[:-1]]) / seg.sum()
    sign = 1.0 if _signed(poly) >= 0 else -1.0
    phi = math.atan2(poly[0, 1], poly[0, 0]) + sign * 2 * math.pi * frac
    circle = np.stack([np.cos(phi), np.sin(phi)], -1)
    g = np.asarray(g, float)[:, None, None]
    shape = (1 - g) * poly[None] / r_rim + g * circle[None]
    r = r_rim + (r_far - r_rim) * g[:, 0, 0]
    return shape * (r / np.sqrt(_area(shape) / math.pi))[:, None, None], r


def _signed(v):
    x, y = v[:, 0], v[:, 1]
    return 0.5 * float((x * np.roll(y, -1) - np.roll(x, -1) * y).sum())


# ---------------------------------------------------------------------------------- planning
@dataclass
class PortPath:
    """Centerline of a port's vessel from the port node outward: patient frame and its image."""

    name: str
    system: str
    station_mm: np.ndarray
    position: np.ndarray
    tangent: np.ndarray
    radius_mm: np.ndarray  # graph radius (patient frame)
    image: np.ndarray  # static map image of ``position``
    image_radius_mm: np.ndarray  # graph radius pushed forward
    match_station_mm: float  # the station the landmarks carry onto the rim


@dataclass
class ElbowTarget:
    """Where the first map says the vessel leaves and where the elbow ends."""

    name: str
    cut_station_mm: float  # the CT station the elbow ends at (the clip plane)
    match_station_mm: float  # the CT station the rim is matched to (an artery: shifted back so
    # that the cut station lies within the CT vessel, at the bifurcation of the trunk)
    end: np.ndarray  # far end of the arc (model frame, source frame)
    direction: np.ndarray  # ``d``
    elbow: Elbow
    r_far_mm: float
    w_far_mm: float
    cap_mm: float
    aimed: bool  # the second map is aimed at ``end`` (otherwise the first map's landing is kept)
    landing: np.ndarray  # where the first map carries the cut section
    record: dict = field(default_factory=dict)


def _interp(station, values, s):
    return np.array([np.interp(s, station, values[:, k]) for k in range(values.shape[1])])


def _cap(name, cfg):
    return cfg.arc_cap_artery_mm


def _far_section(ct_classify, path, s):
    """Lumen radius and wall thickness of the patient's section of ``path`` at station ``s``."""
    st = np.asarray(path.station_mm, float)
    sec = section_radii(
        ct_classify, path.system, _interp(st, path.position, s),
        unit(_interp(st, path.tangent, s)), step=0.5,
    )  # fmt: skip
    r = sec["lumen"] if sec else float(np.interp(s, st, path.radius_mm))
    return r, max((sec["outer"] - sec["lumen"]) if sec else 1.0, 0.3)


def _landing(path, s):
    """Where the map carries the centerline of ``path`` at station ``s`` and its direction there."""
    st = np.asarray(path.station_mm, float)
    p = _interp(st, path.image, s)
    t = unit(
        _interp(st, path.image, min(s + 2.0, st[-1])) - _interp(st, path.image, max(s - 2.0, st[0]))
    )
    return p, t


def elbow_targets(paths, rims, ct_classify, settings=None):
    """Elbow of every port from the first map: the arc through the map's own landing of the cut
    section (``end``) when its bend radius meets the bound; otherwise (``aimed``) the nominal
    elbow of the direction ``d`` (the chord of the warped centerline between the stations
    ``direction_window_mm`` past the matched one) and the cap, which the second map is aimed at
    (an artery's matched station moves back so that the cut station lies within the CT vessel).
    The far radius is measured on the patient's section at the cut station."""
    cfg = settings or JoinSettings()
    out = {}
    for name, path in paths.items():
        rim, st = rims[name], np.asarray(path.station_mm, float)
        s0 = float(path.match_station_mm)
        w0, w1 = cfg.direction_window_mm
        cap = _cap(name, cfg)
        top = float(st[-1]) - 1.0
        measured, _w = _far_section(ct_classify, path, min(s0 + cap, top))
        scale = measured / max(float(np.interp(min(s0 + cap, top), st, path.radius_mm)), 1e-6)

        # the cut station moves downstream until the arc through the map's landing meets the
        # bend radius bound with a tangent close to the vessel's
        best, s_cut = None, min(s0 + cap, top)
        for s_ in np.arange(s0 + 0.5 * cap, min(s0 + 2.2 * cap, top) + 1e-6, 1.5):
            land, tan = _landing(path, s_)
            cand = make_elbow(
                rim, tan, scale * float(np.interp(s_, st, path.radius_mm)), 1.0, cap, cfg, end=land
            )
            mism = math.degrees(math.acos(float(np.clip(cand.direction @ tan, -1, 1))))
            violation = max(
                cand.rho_min_mm / max(cand.rho_mm, 1e-6) / 1.1
                if math.isfinite(cand.rho_mm)
                else 9.0,
                mism / 40.0,
                cand.length_mm / (1.5 * cap),
            )
            if best is None or violation < best[0]:
                best = (violation, s_)
            if violation <= 1.0 and cand.theta > 0.03:
                s_cut = s_
                break
        else:
            s_cut = best[1] if best else s_cut
        r_far, w_far = _far_section(ct_classify, path, s_cut)
        landing, tan_img = _landing(path, s_cut)
        elbow = make_elbow(rim, tan_img, r_far, w_far, cap, cfg, end=landing)
        mismatch = math.degrees(math.acos(float(np.clip(elbow.direction @ tan_img, -1, 1))))
        aimed = elbow.rho_mm < elbow.rho_min_mm / 1.1 or mismatch > 40.0 or elbow.theta < 0.03
        s_match = s0
        if aimed:
            d = unit(
                _interp(st, path.image, min(s0 + w1, st[-1]))
                - _interp(st, path.image, min(s0 + w0, st[-1]))
            )
            elbow = make_elbow(rim, d, r_far, w_far, cap, cfg)
            s_cut = min(s0 + elbow.length_mm, top)
            s_match = max(s_cut - elbow.length_mm, 0.0)  # moves back: the cut lies within the CT
            r_far, w_far = _far_section(ct_classify, path, s_cut)
            landing, tan_img = _landing(path, s_cut)
        pts, _, _ = elbow.arc_points(cfg.samples)
        end, direction, fraction = pts[-1], elbow.direction, 1.0
        if aimed:  # aim only as far as the regularity of the map can follow
            shift = pts[-1] - landing
            fraction = min(1.0, cfg.aim_max_shift_mm / max(float(np.linalg.norm(shift)), 1e-9))
            end = landing + fraction * shift
            direction = unit((1 - fraction) * tan_img + fraction * elbow.direction)
        out[name] = ElbowTarget(
            name, s_cut, s_match, end, direction, elbow, r_far, w_far, cap, aimed, landing,
            {
                "aimed": aimed,
                "aim_fraction": fraction,
                "nominal_end_distance_mm": float(np.linalg.norm(pts[-1] - landing)),
                "theta_deg": elbow.theta_deg,
                "rho_mm": elbow.rho_mm,
                "lead_mm": elbow.lead_mm,
                "arc_mm": elbow.arc_mm,
                "length_mm": elbow.length_mm,
                "rho_min_mm": elbow.rho_min_mm,
                "cap_mm": cap,
                "cut_station_mm": s_cut,
                "match_station_mm": s_match,
                "far_radius_mm": r_far,
                **({"limit": elbow.limited} if elbow.limited else {}),
            },
        )  # fmt: skip
    return out


@dataclass
class PortJoin:
    """Static plan of one port (see the module docstring); positions in the map's frames."""

    name: str
    system: int
    kind: str
    clip_path: np.ndarray
    clip_radius: np.ndarray
    clip_point: np.ndarray
    clip_normal: np.ndarray
    far_point: np.ndarray  # image of the cut section (static map frame)
    far_tangent: np.ndarray
    far_radius: float
    far_wall: float
    cap_mm: float
    blend_mm: float
    record: dict = field(default_factory=dict)


@dataclass
class JoinPlan:
    """Static plan of the joins of one map: ``ports`` (``PortJoin``, the arteries), ``entries``
    (``accommodation_entry.EntryPlan``, the veins) and the swept heart (``obstacle``)."""

    ports: dict
    settings: JoinSettings
    obstacle: object = None  # swept heart (``accommodation.GridField``, positive outside)
    entries: dict = field(default_factory=dict)

    def metadata(self):
        return {
            "version": VERSION,
            "settings": self.settings.to_dict(),
            "ports": {k: p.record for k, p in self.ports.items()},
            "entries": {k: p.record for k, p in self.entries.items()},
        }


def plan_joins(paths, rims, targets, ct_classify, image_classify, settings=None, obstacle=None):
    """Static plan of every arterial port from the second map.

    ``paths``: ``PortPath`` (with the second map's image) by port; ``rims``: ``RimFrame`` by port
    in the map's target frame at the source frame; ``targets``: ``ElbowTarget`` of the first
    map; ``ct_classify`` / ``image_classify``: class-code queries (CPU or CUDA float points
    (M, 3) -> class codes) of the unclipped vessels in the patient frame and in the map's target
    frame."""
    cfg = settings or JoinSettings()
    plans = {}
    for name, path in paths.items():
        tgt, rim, sys_i = targets[name], rims[name], SYSTEMS.index(path.system)
        st = np.asarray(path.station_mm, float)
        sc = tgt.cut_station_mm
        tan_img = np.gradient(path.image, axis=0)
        tan_img /= np.maximum(np.linalg.norm(tan_img, axis=1, keepdims=True), 1e-9)
        p_far, t_far = _interp(st, path.image, sc), unit(_interp(st, tan_img, sc))
        measured = section_radii(image_classify, path.system, p_far, t_far, step=0.5)
        r_far = measured["lumen"] if measured else tgt.r_far_mm
        w_far = max((measured["outer"] - measured["lumen"]) if measured else tgt.w_far_mm, 0.3)
        # clip: tube around the patient's centerline up to the cut station, the plane at it
        before = st < sc
        pts = np.concatenate([path.position[before], [_interp(st, path.position, sc)]])
        back = pts[0] - cfg.back_mm * unit(path.tangent[0])
        pts = np.concatenate([back[None], pts])
        stations = np.concatenate([[st[0] - cfg.back_mm], st[before], [sc]])
        keep = np.unique(np.concatenate([np.arange(0, len(stations), 4), [len(stations) - 1]]))
        meas = []
        for k_ in keep:  # every fourth station is measured, the others take the larger neighbor
            sq = section_radii(
                ct_classify, path.system, pts[k_], unit(_interp(st, path.tangent, stations[k_])),
                extent=24.0, step=0.6,
            )  # fmt: skip
            meas.append(sq["reach"] if sq else 0.0)
        meas = np.asarray(meas)
        meas[meas <= 0] = float(np.median(meas[meas > 0])) if (meas > 0).any() else 6.0
        upper = np.maximum(meas[:-1], meas[1:])
        radii = np.empty(len(stations))
        for i_, k_ in enumerate(keep):
            radii[k_] = meas[i_]
        for i_ in range(len(keep) - 1):
            radii[keep[i_] + 1 : keep[i_ + 1]] = upper[i_]
        radii = radii * cfg.tube_factor + cfg.tube_margin_mm
        trunk = name == "pulmonary"
        plans[name] = PortJoin(
            name=name,
            system=sys_i,
            kind="artery",
            clip_path=pts,
            clip_radius=radii,
            clip_point=_interp(st, path.position, sc),
            clip_normal=-unit(_interp(st, path.tangent, sc)),
            far_point=p_far,
            far_tangent=t_far,
            far_radius=r_far,
            far_wall=w_far,
            cap_mm=tgt.cap_mm,
            blend_mm=cfg.union_blend_trunk_mm if trunk else cfg.union_blend_mm,
            record={
                **tgt.record,
                "far_radius_mm": r_far,
                "far_wall_mm": w_far,
                "rim_radius_mm": rim.radius_mm,
                "rim_wall_mm": rim.wall_mm,
                "clip_tube_points": len(pts),
                "landing_error_mm": float(np.linalg.norm(p_far - tgt.end)),
                "landing_direction_error_deg": float(
                    math.degrees(math.acos(np.clip(t_far @ tgt.direction, -1, 1)))
                ),
            },
        )  # fmt: skip
    return JoinPlan(plans, cfg, obstacle)


# --------------------------------------------------------------------------------- per frame
class JoinedPorts:
    """Clip and elbows of one frame, and the venous entries of the frame.

    ``rims``: ``RimFrame`` by arterial port in the current frame; ``forward``: callable carrying
    points of the static map's target frame to the current frame (None for the source frame);
    ``entry_frames``: ``accommodation_entry.EntryProvider.at`` of the frame (``plan.entries``)."""

    def __init__(self, plan, rims, forward=None, device="cuda:0", entry_frames=None):
        self.plan, self.rims, self.device = plan, rims, torch.device(device)
        self.cfg = plan.settings
        self.collars = {}
        self.info = {}
        for name, port in plan.ports.items():
            self.collars[name] = self._collar(port, rims[name], forward)
        self.entries = None
        if plan.entries:
            self.entries = ae.EntryTubes(plan.entries, entry_frames, forward, self.cfg, device)
            self.info.update(self.entries.metadata())

    # ---------------------------------------------------------------------- construction
    def _collar(self, port, rim, forward):
        cfg = self.cfg

        def move(p):
            p = np.atleast_2d(p)
            if forward is None:
                return p
            return (
                forward(torch.as_tensor(p, dtype=torch.float32, device=self.device))
                .cpu()
                .numpy()
                .astype(np.float64)
            )

        far = move(port.far_point)[0]
        eps = 0.5
        t_far = unit(
            move(port.far_point + eps * port.far_tangent)[0]
            - move(port.far_point - eps * port.far_tangent)[0]
        )
        elbow = make_elbow(rim, t_far, port.far_radius, port.far_wall, port.cap_mm, cfg, end=far)
        n = cfg.samples
        pts, tan, frac = elbow.arc_points(n)
        # reach the carried far end with its direction: a Hermite correction of the arc that
        # vanishes at its start (position and slope)
        u = frac[:, None]
        delta = far - pts[-1]
        dslope = elbow.arc_mm * (t_far - tan[-1])
        pts = pts + delta * (3 * u**2 - 2 * u**3) + dslope * (u**3 - u**2)
        tan = np.gradient(pts, axis=0)
        tan /= np.maximum(np.linalg.norm(tan, axis=1, keepdims=True), 1e-9)
        tail = far + t_far * np.linspace(0.0, cfg.tail_mm, 3)[1:, None]
        e1_0, e2_0 = basis(rim.axis)
        phis = np.linspace(0.0, elbow.theta, n) if math.isfinite(elbow.rho_mm) else np.zeros(n)
        frames = np.stack(
            [np.stack([elbow.rotate(e1_0, f), elbow.rotate(e2_0, f)]) for f in phis]
        )  # (n, 2, 3)
        start = [rim.centre - cfg.overlap_mm * rim.axis, rim.centre]
        path = np.concatenate([start, pts, tail])
        tangents = np.concatenate([[rim.axis, rim.axis], tan, np.tile(t_far, (len(tail), 1))])
        fr = np.concatenate(
            [np.tile(frames[0], (2, 1, 1)), frames, np.tile(frames[-1], (len(tail), 1, 1))]
        )
        e1 = fr[:, 0] - (fr[:, 0] * tangents).sum(1, keepdims=True) * tangents
        e1 = e1 / np.maximum(np.linalg.norm(e1, axis=1, keepdims=True), 1e-9)
        e2 = np.cross(tangents, e1)
        g = np.concatenate(
            [[0.0, 0.0], smoothstep(torch.as_tensor(frac)).numpy(), np.ones(len(tail))]
        )
        verts, req = morph_sections(rim.uv(rim.polygon), port.far_radius, g)
        wall = rim.wall_mm + (port.far_wall - rim.wall_mm) * g
        arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
        slope = np.abs(np.diff(req) / np.maximum(np.diff(arc), 1e-9))
        elbow_len = float(np.linalg.norm(np.diff(path[1 : 2 + n], axis=0), axis=1).sum())
        self.info[port.name] = {
            "elbow_angle_deg": elbow.theta_deg,
            "rho_mm": elbow.rho_mm,
            "rho_min_mm": elbow.rho_min_mm,
            "collar_length_mm": elbow_len,
            "lead_mm": elbow.lead_mm,
            "slope_max": float(slope.max()),
            "radius_rim_mm": float(req[0]),
            "radius_far_mm": port.far_radius,
            "area_monotone": bool(np.all(np.diff(req * np.sign(req[-1] - req[0])) >= -1e-9)),
            "landing_shift_mm": float(np.linalg.norm(delta)),
            **({"limit": elbow.limited} if elbow.limited else {}),
        }
        r_bound = float(np.abs(verts).max() + wall.max() + port.blend_mm + 1.0)
        lo, hi = path.min(0) - r_bound, path.max(0) + r_bound
        t = lambda a: torch.as_tensor(a, dtype=torch.float32, device=self.device)  # noqa: E731
        return {
            "path": path,
            "radius": req,
            "wall": wall,
            "box": (lo, hi),
            "rim": rim,
            "port": port,
            "elbow": elbow,
            "arc": t(arc),
            "t_path": t(path),
            "t_tan": t(tangents),
            "t_e1": t(e1),
            "t_e2": t(e2),
            "t_verts": t(verts),
            "t_wall": t(wall),
        }

    # ---------------------------------------------------------------------------- clip
    def _clip_weight(self, port, y):
        """Removal weight (M,) in [0, 1] of the vessel of ``port`` at patient-frame points ``y``."""
        tube, _ = polyline_distance(y, port.clip_path, port.clip_radius)
        c = torch.as_tensor(port.clip_point, dtype=torch.float32, device=y.device)
        n = torch.as_tensor(port.clip_normal, dtype=torch.float32, device=y.device)
        region = torch.maximum(tube, -((y - c) * n).sum(-1))
        return smoothstep(0.5 - region / self.cfg.clip_blend_mm)

    # --------------------------------------------------------------------------- collar
    def _collar_distance(self, collar, x, chunk=60_000):
        """Signed distance (negative inside the lumen), wall thickness, the mask of the opening's
        own column (lumen and wall ring above the rim, where the collar replaces any vessel) and
        the arc length (mm from the rim face) of the nearest point of the collar's centerline."""
        path, tan, e1 = collar["t_path"], collar["t_tan"], collar["t_e1"]
        verts, wall = collar["t_verts"], collar["t_wall"]
        a, b = path[:-1], path[1:]
        ab = b - a
        inv = 1.0 / (ab * ab).sum(-1).clamp_min(1e-12)
        dist = torch.empty(len(x), dtype=torch.float32, device=x.device)
        wout = torch.empty_like(dist)
        owned = torch.empty(len(x), dtype=torch.bool, device=x.device)
        for s in range(0, len(x), chunk):
            p = x[s : s + chunk]
            t = (((p[:, None] - a) * ab).sum(-1) * inv).clamp(0.0, 1.0)
            near = a + t[..., None] * ab
            gap = (p[:, None] - near).norm(dim=-1)
            # the nearest segments by centerline distance and the opening's own: a point over the
            # wide opening may be nearer to the bend than to the start, but belongs to the start
            cand = torch.cat(
                [
                    gap.topk(min(3, gap.shape[1]), dim=1, largest=False).indices,
                    torch.zeros_like(gap[:, :2]).long()
                    + torch.arange(min(2, gap.shape[1]), device=p.device),
                ],
                dim=1,
            )
            best, wbest, sbest, swbest, own = None, None, None, None, None
            for j in range(cand.shape[1]):
                k = cand[:, j]
                tk = t.gather(1, k[:, None])
                foot = a[k] + tk * ab[k]
                blend = functools.partial(_lerp, k=k, tk=tk)
                tg = blend(tan)
                tg = tg / tg.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                f1 = blend(e1)
                f1 = f1 - (f1 * tg).sum(-1, keepdim=True) * tg
                f1 = f1 / f1.norm(dim=-1, keepdim=True).clamp_min(1e-9)
                f2 = torch.cross(tg, f1, dim=-1)
                rel = p - foot
                uv = torch.stack([(rel * f1).sum(-1), (rel * f2).sum(-1)], -1)
                poly = blend(verts)
                d2 = polygon_distance_batch(uv, poly)
                ax = (rel * tg).sum(-1)
                # flat caps at both ends of every segment: its prism does not reach past them
                behind = torch.where((k == 0) & (tk[:, 0] <= 0.0), -ax, torch.full_like(ax, -1e9))
                raw = ((p - a[k]) * ab[k]).sum(-1) * inv[k]
                seg_len = ab[k].norm(dim=-1)
                pad_lo = torch.where(k == 0, 0.0, 0.5)
                pad_hi = torch.where(k == a.shape[0] - 1, 0.0, 0.5)
                cap = torch.where(
                    seg_len > 1e-6,
                    # neighboring prisms overlap by half a segment (no crack outside a bend)
                    torch.maximum(-raw - pad_lo, raw - 1.0 - pad_hi) * seg_len,
                    torch.full_like(ax, 1e9),
                )
                outside = torch.sqrt(d2.clamp_min(0) ** 2 + cap.clamp_min(0) ** 2)
                d = outside + torch.minimum(torch.maximum(d2, cap), torch.zeros_like(d2))
                w = blend(wall[:, None])[:, 0]
                w = torch.where(behind > 0, torch.zeros_like(w), w)
                if best is None:
                    best, wbest = d, w
                else:
                    # the union of the sections: the smaller signed distance
                    take = d < best
                    best, wbest = torch.where(take, d, best), torch.where(take, w, wbest)
                if j >= cand.shape[1] - 2:  # the lead-out segments: the opening's own
                    mine = (cap <= 0) & (d2 < w + 1.0)
                    if sbest is None:
                        sbest, swbest, own = d, w, mine
                    else:
                        take = d < sbest
                        sbest, swbest = torch.where(take, d, sbest), torch.where(take, w, swbest)
                        own = own | mine
            # the column above the opening (its lumen and wall ring) belongs to the lead-out:
            # a later section swung over it by a bend tighter than its width must not fill it
            best, wbest = torch.where(own, sbest, best), torch.where(own, swbest, wbest)
            dist[s : s + chunk] = best
            owned[s : s + chunk] = own
            wout[s : s + chunk] = wbest
        return dist, wout, owned

    def _mouth(self, collar, x):
        """Mask (M,) of the points of the elbow's own mouth: within ``mouth_mm`` of arc length of
        its rim face along the collar's centerline and inside its section (lumen and wall). The
        part of the collar the swept heart's closed rim covers is the join's own, so it is exempt
        from the set-back by construction."""
        path, arc = collar["t_path"], collar["arc"]
        a, b = path[:-1], path[1:]
        ab = b - a
        inv = 1.0 / (ab * ab).sum(-1).clamp_min(1e-12)
        out = torch.empty(len(x), dtype=torch.bool, device=x.device)
        radius = float(collar["radius"].max() + collar["wall"].max()) + 1.0
        for s in range(0, len(x), 60_000):
            p = x[s : s + 60_000]
            t = (((p[:, None] - a) * ab).sum(-1) * inv).clamp(0.0, 1.0)
            gap = (p[:, None] - (a + t[..., None] * ab)).norm(dim=-1)
            k = gap.argmin(1)
            along = arc[k] + t.gather(1, k[:, None])[:, 0] * (arc[k + 1] - arc[k])
            out[s : s + 60_000] = (along - arc[1] <= self.cfg.mouth_mm) & (
                gap.gather(1, k[:, None])[:, 0] <= radius
            )
        return out

    def _set_back(self, x, dist, wall, stats, protect=None):
        """The lumen of a vessel keeps a wall of its own thickness against the swept heart: where
        the swept heart is nearer than the wall's thickness the lumen becomes wall, inside it
        nothing remains (the native heart has priority there). ``protect`` (bool per point) marks
        an elbow's own mouth, which is not set back."""
        obstacle = self.plan.obstacle
        if obstacle is None:
            return dist
        near = torch.nonzero((dist < wall + 0.5).any(1))[:, 0]
        if not len(near):
            return dist
        e = obstacle.sample(x[near])[:, None]
        before = dist[near]
        after = torch.maximum(before, wall[near] - e)
        if protect is not None:
            after = torch.where(protect[near][:, None], before, after)
        if stats is not None:
            for s_ in range(dist.shape[1]):
                stats[s_] = stats.get(s_, 0) + int(
                    ((before[:, s_] < 0) & (after[:, s_] >= 0)).sum()
                )
        dist[near] = after
        return dist

    def apply(self, x, y, dist, wall, reach, stats=None):
        """Clip the vessels, unite the elbows, keep the vessels off the swept heart and unite the
        venous entries into per-system ``dist`` and ``wall`` (M, S). ``stats`` (a dict) collects
        the lumen cells set back."""
        dist, wall = dist.clone(), wall.clone()
        for port in self.plan.ports.values():
            col = port.system
            rad = port.clip_radius
            lo = torch.as_tensor(
                port.clip_path.min(0) - rad.max() - 2, dtype=torch.float32, device=x.device
            )
            hi = torch.as_tensor(
                port.clip_path.max(0) + rad.max() + 2, dtype=torch.float32, device=x.device
            )
            near = torch.nonzero(((y >= lo) & (y <= hi)).all(1))[:, 0]
            if not len(near):
                continue
            lam = self._clip_weight(port, y[near])
            hit = lam > 0
            if bool(hit.any()):
                idx = near[hit]
                d_ = dist[idx, col]
                dist[idx, col] = d_ + lam[hit] * (reach - d_)
        if self.entries is not None:
            dist = self.entries.clip(y, dist, reach)
        protect = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        for name, port in self.plan.ports.items():
            collar, col = self.collars[name], port.system
            lo = torch.as_tensor(collar["box"][0], dtype=torch.float32, device=x.device)
            hi = torch.as_tensor(collar["box"][1], dtype=torch.float32, device=x.device)
            near = torch.nonzero(((x >= lo) & (x <= hi)).all(1))[:, 0]
            if not len(near):
                continue
            db, wb, own = self._collar_distance(collar, x[near])
            d_, w_ = union(
                dist[near, col], wall[near, col], db.clamp(max=reach), wb, port.blend_mm, reach
            )
            # the column above the opening is the collar's: no patient vessel of the system there
            d_, w_ = torch.where(own, db.clamp(max=reach), d_), torch.where(own, wb, w_)
            dist[near, col], wall[near, col] = d_, w_
            protect[near] |= self._mouth(collar, x[near]) & (db < wb)
        dist = self._set_back(x, dist, wall, stats, protect)  # vessels and collars alike
        if self.entries is not None:
            dist = self.entries.union(x, dist, reach)  # the entries are the join's own
        return dist, wall

    def patch_mask(self, x):
        """Points of ``x`` where a venous entry carves atrial wall (``EntryTubes.patch_mask``)."""
        if self.entries is None:
            return torch.zeros(len(x), dtype=torch.bool, device=x.device)
        return self.entries.patch_mask(x)

    def carve(self, x, native_codes):
        """The native codes with the atrial wall the venous entries pass through replaced by 0
        (``accommodation_entry.EntryTubes.carve``) and the carved cells (bool)."""
        if self.entries is None:
            return native_codes, torch.zeros(len(x), dtype=torch.bool, device=x.device)
        return self.entries.carve(x, native_codes)

    def boxes(self):
        """The boxes ``(lo, hi)`` that hold material not on a node of the graph."""
        out = [c["box"] for c in self.collars.values()]
        if self.entries is not None:
            out += list(zip(self.entries.box[0], self.entries.box[1], strict=True))
        return out

    def bounds_mm(self):
        boxes = self.boxes()
        lo = np.min([b[0] for b in boxes], axis=0)
        hi = np.max([b[1] for b in boxes], axis=0)
        return lo, hi
