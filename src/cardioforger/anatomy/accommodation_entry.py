"""The patient's veins enter the simulated atria directly: one swept tube per vein.

The native venous stubs are left out of a layered model v2 (``native_exclusion``). Each of the six
veins (``svc``, ``ivc``, ``pv_rs``, ``pv_ri``, ``pv_ls``, ``pv_li``) is brought by the accommodation
map so that its ostial station arrives at the base ring of the stub on the atrial wall, and then
finished in closed form, per frame:

* the base ring follows the atrium: its center ``b`` is the mean of the ring's nodes, the outward
  wall normal ``m`` and the wall thickness ``w`` come from the nearest point of the atrium's cavity
  surface (the distance field of the cavity), the entry point ``t`` lies ``w + depth`` inside the
  wall's outer face on the line through ``b`` (``EntryProvider``);
* the vein is cut at the last station ``e`` of its carried centerline that lies outside the swept
  heart (by its lumen radius and ``entry_clearance_mm``); the cut is planar, on the vein's own
  path (the clip of ``accommodation_join``);
* the entry is one tube from ``e`` to ``t``: a cubic Bezier curve with the vein's own tangent at
  ``e`` and a straight leg that passes through ``b`` in a blend of the chord direction and ``-m``
  (``entry_path``). The radius goes smoothly from the vein's radius at ``e`` to ``entry_flare``
  times it at ``t`` (never below it). There is no ostium axis, channel, dome or gate: the vein may
  arrive obliquely;
* the lumen is the smooth union of the clipped vein and the tube. The wall is not a volume: the
  lumen's boundary is the wall (``accommodation.SURFACE_WALL_SYSTEMS``);
* where the tube passes through atrial wall (codes 1032 and 1033) within the patch around ``b``
  (radius: ``entry_patch_scale`` times the tube's radius over the cosine of its angle to the wall
  normal, at most 70 degrees, plus ``entry_patch_margin_mm``), that wall becomes lumen (``carve``):
  the lumen opens into the atrial blood. No other native tissue is ever carved; a tube that would
  touch it is a fault the audit reports (``contact``).

``plan_entries`` is the static part (once per map); ``EntryTubes`` the per-frame part. Every
quantity is a closed-form function of the frame's node positions and frame field.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.anatomy.native_exclusion import (
    ATRIAL_WALL_CODES,
    ATRIUM,
    PROTECTED_CODES,
    VEIN_PORTS,
)
from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS, WALL_CODE

VERSION = "vein-entry-v1"


# ------------------------------------------------------------------------------- geometry
def unit(v):
    v = np.asarray(v, np.float64)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def frame_key(positions_m, positions):
    """Cache key of the frame whose node positions are ``positions`` (float64 array): its content
    (``None``: the source frame). The identity of an array object is no key: a freed array's
    address is reused by the next frame, and a buffer filled in place keeps its identity."""
    if positions_m is None:
        return 0
    return hashlib.blake2b(np.ascontiguousarray(positions).tobytes(), digest_size=16).digest()


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def closest_points(points, triangles):
    """Nearest points of a triangle soup: ``points`` (B, 3), ``triangles`` (T, 3, 3) (any float
    tensors on one device); returns the nearest points (B, 3) and their distances (B,)."""
    a, b, c = triangles[:, 0][None], triangles[:, 1][None], triangles[:, 2][None]
    p = points[:, None]
    ab, ac = b - a, c - a
    dot = lambda u, v: (u * v).sum(-1)  # noqa: E731
    d1, d2 = dot(ab, p - a), dot(ac, p - a)
    d3, d4 = dot(ab, p - b), dot(ac, p - b)
    d5, d6 = dot(ab, p - c), dot(ac, p - c)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    total = (va + vb + vc).clamp_min(1e-30)
    q = a + ab * (vb / total)[..., None] + ac * (vc / total)[..., None]  # interior
    t = (d4 - d3) / ((d4 - d3) + (d5 - d6)).clamp_min(1e-30)
    q = torch.where(
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None], b + (c - b) * t[..., None], q
    )
    t = d2 / (d2 - d6).clamp_min(1e-30)
    q = torch.where(((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], a + ac * t[..., None], q)
    q = torch.where(((d6 >= 0) & (d5 <= d6))[..., None], c.expand_as(q), q)
    t = d1 / (d1 - d3).clamp_min(1e-30)
    q = torch.where(((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], a + ab * t[..., None], q)
    q = torch.where(((d3 >= 0) & (d4 <= d3))[..., None], b.expand_as(q), q)
    q = torch.where(((d1 <= 0) & (d2 <= 0))[..., None], a.expand_as(q), q)
    dist = (q - p).norm(dim=-1)
    best, k = dist.min(1)
    return q[torch.arange(len(points), device=points.device), k], best


def bezier(p0, p1, p2, p3, n):
    """Points (n, 3) of the cubic Bezier curve through the four control points."""
    t = np.linspace(0.0, 1.0, n)[:, None]
    return (1 - t) ** 3 * p0 + 3 * t * (1 - t) ** 2 * p1 + 3 * t**2 * (1 - t) * p2 + t**3 * p3


def bend_radius_mm(path, stride_mm=2.0):
    """Smallest radius of curvature along a sampled polyline (mm; inf for a straight line): the
    circumradius of point triples about ``stride_mm`` apart, whatever the sampling density."""
    path = np.asarray(path, np.float64)
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    s = np.arange(0.0, arc[-1] + 1e-9, stride_mm)
    pts = np.stack([np.interp(s, arc, path[:, k]) for k in range(3)], 1)
    if len(pts) < 3:
        return float("inf")
    a, b, c = pts[:-2], pts[1:-1], pts[2:]
    ab, bc, ca = (np.linalg.norm(x, axis=1) for x in (b - a, c - b, a - c))
    area2 = np.linalg.norm(np.cross(b - a, c - a), axis=1)  # twice the triangle area
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = ab * bc * ca / np.maximum(2.0 * area2, 1e-12)
    return float(radius.min())


def entry_path(end, tangent, base, wall_normal, wall_mm, radius_mm, cfg):
    """The entry tube of one vein in one frame: ``(path (n, 3), radius (n,), end direction)``.

    ``end``: the vein's cut point ``e``; ``tangent``: its unit direction at ``e`` towards the heart;
    ``base``: the base ring center ``b``; ``wall_normal``: the outward wall normal ``m``;
    ``wall_mm``: the wall thickness at ``b``; ``radius_mm``: the vein's radius at ``e``.

    The tube is a cubic Bezier curve from ``e`` to a point ``q`` outside the wall, followed by a
    straight leg along ``d = unit((1 - entry_blend) chord - entry_blend m)`` (a blend of the chord
    from ``e`` to ``b`` and the inward normal) that passes exactly through ``b`` and ends at the
    entry point ``t`` where it is ``wall + entry_depth`` below the wall's outer face (measured
    along ``m``). The Bezier has the vein's own tangent at ``e``, ``d`` at ``q`` and handles of a
    third of its chord. The radius grows from ``radius_mm`` to ``entry_flare`` times it with a
    smoothstep of the arc fraction."""
    end, base = np.asarray(end, np.float64), np.asarray(base, np.float64)
    m = unit(wall_normal)
    chord = base - end
    d = unit((1.0 - cfg.entry_blend) * unit(chord) - cfg.entry_blend * m)
    cos_in = max(float(-(d @ m)), 0.2)
    depth = wall_mm + cfg.entry_depth_mm
    target = base + (depth / cos_in) * d
    q = base - (cfg.entry_lead_mm / cos_in) * d
    length = max(float(np.linalg.norm(q - end)), 1e-6)
    handle = length * cfg.entry_handle
    curve = bezier(end, end + handle * unit(tangent), q - handle * d, q, cfg.entry_samples)
    leg = q + np.linspace(0.0, 1.0, max(cfg.entry_samples // 4, 6))[1:, None] * (target - q)
    path = np.concatenate([curve, leg])
    arc = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
    radius = radius_mm * (1.0 + (cfg.entry_flare - 1.0) * smoothstep(arc / max(arc[-1], 1e-9)))
    return path, radius, d


def capsule_distance(points, start, stop, r_start, r_stop, chunk=40_000):
    """Distance (negative inside) of ``points`` (M, 3) to chains of round cones, one chain per row:
    ``start`` / ``stop`` (P, K, 3) segment ends, ``r_start`` / ``r_stop`` (P, K) their radii.
    Returns (M, P)."""
    ab = stop - start
    inv = 1.0 / (ab * ab).sum(-1).clamp_min(1e-12)
    out = torch.empty((len(points), start.shape[0]), dtype=torch.float32, device=points.device)
    for s in range(0, len(points), chunk):
        p = points[s : s + chunk, None, None, :]
        t = (((p - start) * ab).sum(-1) * inv).clamp(0.0, 1.0)
        near = start + t[..., None] * ab
        r = r_start + t * (r_stop - r_start)
        out[s : s + chunk] = ((p - near).norm(dim=-1) - r).min(-1)[0]
    return out


# ------------------------------------------------------------------------------- the frames
@dataclass
class EntryFrame:
    """Where a vein enters the atrium in one frame (chest mm)."""

    base: np.ndarray  # b: center of the stub's base ring on the atrial wall
    normal: np.ndarray  # m: outward wall normal
    wall_mm: float  # distance of b to the cavity surface
    target: np.ndarray  # t = b - (wall + depth) m, inside the cavity


class EntryProvider:
    """``EntryFrame`` of every vein from the native node positions of a frame.

    ``ring_nodes``: the node ids of the base ring of each vein's stub
    (``native_exclusion.StubSet.ring_nodes``); ``cavities``: the triangles (node ids) of the cavity
    surfaces by atrium, ``{"RA": (T, 3), "LA": (T, 3)}``; ``transform``: the position's
    ``Transform``; ``source_positions_m``: the pinned source frame (native metres)."""

    def __init__(self, ring_nodes, cavities, transform, source_positions_m, depth_mm,
                 device="cuda:0"):  # fmt: skip
        self.ring_nodes, self.transform, self.depth = ring_nodes, transform, float(depth_mm)
        self.device = torch.device(device)
        self.source = np.asarray(source_positions_m, np.float64)
        self.cavities = {k: np.asarray(v, np.int64) for k, v in cavities.items()}
        self._cache = {}

    def at(self, positions_m=None):
        pos = self.source if positions_m is None else np.asarray(positions_m, np.float64)
        key = frame_key(positions_m, pos)
        if key in self._cache:
            return self._cache[key]
        dev = self.device
        chest = lambda ids: self.transform.to_chest(  # noqa: E731
            torch.as_tensor(pos[ids], device=dev).float(), dev
        )
        base = {n: chest(ring).double().mean(0) for n, ring in self.ring_nodes.items()}
        out = {}
        for atrium in ("RA", "LA"):
            names = [n for n in VEIN_PORTS if ATRIUM[n] == atrium]
            tri = chest(self.cavities[atrium].ravel()).reshape(-1, 3, 3)
            points = torch.stack([base[n] for n in names]).float()
            nearest, dist = closest_points(points, tri)
            for k, name in enumerate(names):
                b = base[name].cpu().numpy()
                m = unit(b - nearest[k].double().cpu().numpy())
                w = float(dist[k])
                out[name] = EntryFrame(b, m, w, b - (w + self.depth) * m)
        self._cache = {key: out}
        return out


# ------------------------------------------------------------------------------ the plan
@dataclass
class EntryPlan:
    """Static plan of one vein (the map's static frame; see the module docstring)."""

    name: str
    system: int
    clip_path: np.ndarray  # patient frame: back extension and the centerline up to the cut
    clip_radius: np.ndarray
    clip_point: np.ndarray  # the vein's centerline point at the cut station (patient frame)
    clip_normal: np.ndarray  # pointing at the heart
    end_point: np.ndarray  # e in the static map's target frame
    end_tangent: np.ndarray  # the vein's direction at e, away from the heart (station increasing)
    end_radius: float
    record: dict = field(default_factory=dict)


def sections_batch(classify, centres, tangents, lumen_codes, outer_codes, extent=16.0, step=0.5):
    """Lumen radius, outer radius and the lumen's largest in-section distance of the vessel
    sections normal to ``tangents`` at ``centres`` (N, 3), all N sections in one ``classify`` call.

    ``classify``: points (M, 3) float tensor -> class codes; ``lumen_codes`` / ``outer_codes``: per
    section the lumen code and the codes (lumen and wall) of its system. The section is the
    connected component of its lumen (outer) cells nearest the center; radii are the equivalent
    radii of their areas. Returns a list of dicts (None where the section holds no lumen)."""
    from scipy import ndimage as ndi

    n = len(centres)
    g = np.arange(-extent, extent + step, step)
    u, v = np.meshgrid(g, g, indexing="ij")
    frames = []
    for t in np.asarray(tangents, np.float64):
        t = unit(t)
        e1 = unit(np.cross(t, [0, 1, 0] if abs(t[1]) < 0.9 else [1, 0, 0]))
        frames.append((e1, np.cross(t, e1)))
    pts = np.stack(
        [
            np.asarray(c, np.float64) + u[..., None] * e1 + v[..., None] * e2
            for c, (e1, e2) in zip(centres, frames, strict=True)
        ]
    ).reshape(-1, 3)
    codes = classify(torch.as_tensor(pts, dtype=torch.float32)).cpu().numpy().reshape(n, *u.shape)
    mid = len(g) // 2
    out = []
    for k in range(n):
        lumen = codes[k] == int(lumen_codes[k])
        outer = lumen | (codes[k] == int(outer_codes[k]))

        def component(mask):
            lab, _ = ndi.label(mask)
            index = lab[mid, mid]
            if index == 0 and mask.any():
                near = ndi.distance_transform_edt(lab == 0, return_indices=True)[1]
                index = lab[near[0][mid, mid], near[1][mid, mid]]
            return lab == index if index else np.zeros_like(mask)

        cl, co = component(lumen), component(outer)
        if not cl.any():
            out.append(None)
            continue
        area = lambda m: math.sqrt(m.sum() * step * step / math.pi)  # noqa: E731
        out.append(
            {
                "lumen": area(cl),
                "outer": area(co) if co.any() else area(cl),
                "reach": float(np.sqrt(u[cl] ** 2 + v[cl] ** 2).max()),
            }
        )
    return out


def _interp(station, values, s):
    return np.array([np.interp(s, station, values[:, k]) for k in range(values.shape[1])])


def cut_stations(paths, obstacle, cfg):
    """The cut station ``e`` of every vein: the first station of its carried centerline beyond which
    the vein's lumen (graph radius pushed forward) stays ``entry_clearance_mm`` clear of the swept
    heart (``obstacle``: ``GridField``, positive outside). One field evaluation for all veins."""
    grids = {}
    for name, path in paths.items():
        st = np.asarray(path.station_mm, float)
        top = float(st[-1]) - cfg.tail_mm
        grids[name] = np.arange(cfg.aim_station_mm, max(top, cfg.aim_station_mm + 1.0), 1.0)
    points = np.concatenate(
        [
            np.stack(
                [np.interp(grids[n], paths[n].station_mm, paths[n].image[:, k]) for k in range(3)],
                1,
            )
            for n in paths
        ]
    )
    heart = obstacle.sample(torch.as_tensor(points, dtype=torch.float32, device=obstacle.device))
    heart, out, first = heart.cpu().numpy(), {}, 0
    for name, path in paths.items():
        s = grids[name]
        h = heart[first : first + len(s)]
        first += len(s)
        radius = np.interp(s, path.station_mm, path.image_radius_mm)
        bad = np.nonzero(h - radius < cfg.entry_clearance_mm)[0]
        index = int(bad.max()) + 1 if len(bad) else 0
        found = index < len(s)
        out[name] = {
            "station_mm": float(s[min(index, len(s) - 1)]),
            "found": bool(found),
            "clearance_mm": float((h - radius)[min(index, len(s) - 1)]),
        }
    return out


def plan_entries(paths, frames0, ct_classify, image_classify, obstacle, cfg):
    """Static plan of the veins in ``paths`` (``PortPath`` with the final map's image).

    ``frames0``: ``EntryFrame`` of the source frame by port; ``ct_classify`` / ``image_classify``:
    class codes of the unclipped vessels in the patient frame and in the map's target frame."""
    names = [n for n in paths if n in VEIN_PORTS]
    cuts = cut_stations({n: paths[n] for n in names}, obstacle, cfg)
    requests = []  # every section needed, measured in one call per frame
    for name in names:
        path, st = paths[name], np.asarray(paths[name].station_mm, float)
        sc = cuts[name]["station_mm"]
        before = st < sc
        stations = np.concatenate([[st[0] - cfg.back_mm], st[before], [sc]])
        keep = np.unique(np.concatenate([np.arange(0, len(stations), 4), [len(stations) - 1]]))
        pts = np.concatenate(
            [[path.position[0] - cfg.back_mm * unit(path.tangent[0])], path.position[before],
             [_interp(st, path.position, sc)]]
        )  # fmt: skip
        tang = [unit(_interp(st, path.tangent, stations[k])) for k in keep]
        requests.append((name, stations, pts, keep, tang, sc))
    sys_of = {n: SYSTEMS.index(paths[n].system) for n in names}
    clip_centres = [pts[k] for _, _, pts, keep, _, _ in requests for k in keep]
    clip_tangents = [t for *_, tang, _ in requests for t in tang]
    clip_sys = [sys_of[r[0]] for r in requests for _ in r[3]]
    ct_sections = sections_batch(
        ct_classify, clip_centres, clip_tangents,
        [LUMEN_CODE[s] for s in clip_sys], [WALL_CODE[s] for s in clip_sys],
        extent=cfg.clip_extent_mm, step=0.6,
    )  # fmt: skip
    ends = [
        (_interp(paths[n].station_mm, paths[n].image, cuts[n]["station_mm"] + k) , n)
        for n in names for k in (-1.0, 0.0, 1.0)
    ]  # fmt: skip
    end_tangent = {}
    for n in names:
        st = np.asarray(paths[n].station_mm, float)
        sc = cuts[n]["station_mm"]
        end_tangent[n] = unit(
            _interp(st, paths[n].image, min(sc + 2.0, st[-1]))
            - _interp(st, paths[n].image, max(sc - 2.0, st[0]))
        )  # fmt: skip
    e_tangents = [end_tangent[n] for _, n in ends]
    image_sections = sections_batch(
        image_classify, [p for p, _ in ends], e_tangents,
        [LUMEN_CODE[sys_of[n]] for _, n in ends], [WALL_CODE[sys_of[n]] for _, n in ends],
        extent=cfg.end_extent_mm, step=0.5,
    )  # fmt: skip
    plans, cursor = {}, 0
    for index, (name, stations, pts, keep, _tang, sc) in enumerate(requests):
        path, st = paths[name], np.asarray(paths[name].station_mm, float)
        meas = np.array(
            [(s_["reach"] if s_ else 0.0) for s_ in ct_sections[cursor : cursor + len(keep)]]
        )
        cursor += len(keep)
        meas[meas <= 0] = float(np.median(meas[meas > 0])) if (meas > 0).any() else 6.0
        upper = np.maximum(meas[:-1], meas[1:])
        radii = np.empty(len(stations))
        for i, k in enumerate(keep):
            radii[k] = meas[i]
        for i in range(len(keep) - 1):
            radii[keep[i] + 1 : keep[i + 1]] = upper[i]
        radii = radii * cfg.tube_factor + cfg.tube_margin_mm
        got = [s_ for s_ in image_sections[3 * index : 3 * index + 3] if s_]
        r_end = (
            float(np.median([s_["lumen"] for s_ in got]))
            if got
            else float(np.interp(sc, st, path.image_radius_mm))
        )
        e = _interp(st, path.image, sc)
        plans[name] = EntryPlan(
            name=name,
            system=sys_of[name],
            clip_path=pts,
            clip_radius=radii,
            clip_point=_interp(st, path.position, sc),
            clip_normal=-unit(_interp(st, path.tangent, sc)),
            end_point=e,
            end_tangent=end_tangent[name],
            end_radius=r_end,
            record={
                "cut_station_mm": sc,
                "cut_found_outside_swept_heart": cuts[name]["found"],
                "cut_clearance_mm": cuts[name]["clearance_mm"],
                "end_radius_mm": r_end,
                "end_to_base_mm": float(np.linalg.norm(e - frames0[name].base)),
                "end_to_target_mm": float(np.linalg.norm(e - frames0[name].target)),
                "wall_mm": frames0[name].wall_mm,
                "clip_tube_points": len(pts),
            },
        )
    return plans


# ------------------------------------------------------------------------------- per frame
class EntryTubes:
    """The entries of one frame: tubes, clip planes and the carve, all ports in batched tensors.

    ``plans``: ``EntryPlan`` by port; ``frames``: ``EntryProvider.at`` of the frame; ``forward``:
    callable carrying points of the static map's target frame to the frame (None for the source
    frame); ``cfg``: ``JoinSettings``."""

    def __init__(self, plans, frames, forward, cfg, device="cuda:0"):
        self.names = list(plans)
        self.cfg, self.device = cfg, torch.device(device)
        dev = self.device
        t32 = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)  # noqa: E731
        ends = np.stack([plans[n].end_point for n in self.names])
        eps = 0.5
        tans = np.stack([plans[n].end_tangent for n in self.names])
        if forward is not None:
            move = lambda p: forward(t32(p)).cpu().numpy().astype(np.float64)  # noqa: E731
            tans = np.stack([unit(a) for a in move(ends + eps * tans) - move(ends - eps * tans)])
            ends = move(ends)
        self.paths, self.radii, self.info = [], [], {}
        for k, name in enumerate(self.names):
            plan, fr = plans[name], frames[name]
            toward = -tans[k]  # the vein's own direction at e, towards the heart
            path, radius, d_in = entry_path(
                ends[k], toward, fr.base, fr.normal, fr.wall_mm, plan.end_radius, cfg
            )
            self.paths.append(path)
            self.radii.append(radius)
            nearest = int(np.linalg.norm(path - fr.base, axis=1).argmin())
            self.info[name] = {
                "end_mm": ends[k].tolist(),
                "end_to_target_mm": float(np.linalg.norm(path[-1] - ends[k])),
                "end_to_base_mm": float(np.linalg.norm(fr.base - ends[k])),
                "base_miss_mm": float(np.linalg.norm(path[nearest] - fr.base)),
                "bend_radius_mm": bend_radius_mm(path),
                "radius_end_mm": float(radius[0]),
                "radius_target_mm": float(radius[-1]),
                "entry_angle_to_normal_deg": float(
                    math.degrees(math.acos(float(np.clip(-(d_in @ fr.normal), -1.0, 1.0))))
                ),
                "patch_radius_mm": cfg.entry_patch_scale
                * float(radius[nearest])
                / max(float(-(d_in @ fr.normal)), 0.35)
                + cfg.entry_patch_margin_mm,
                "wall_mm": fr.wall_mm,
            }
        self.start = t32(np.stack([p[:-1] for p in self.paths]))
        self.stop = t32(np.stack([p[1:] for p in self.paths]))
        self.r_start = t32(np.stack([r[:-1] for r in self.radii]))
        self.r_stop = t32(np.stack([r[1:] for r in self.radii]))
        self.base = t32(np.stack([frames[n].base for n in self.names]))
        self.patch = t32([self.info[n]["patch_radius_mm"] for n in self.names])
        pad = 1.0
        lo = np.stack(
            [(p - r[:, None]).min(0) for p, r in zip(self.paths, self.radii, strict=True)]
        )
        hi = np.stack(
            [(p + r[:, None]).max(0) for p, r in zip(self.paths, self.radii, strict=True)]
        )
        self.box = (lo - cfg.entry_blend_mm - pad, hi + cfg.entry_blend_mm + pad)
        # clip tubes (patient frame), padded to a common length by repeating the last point
        k_max = max(len(plans[n].clip_path) for n in self.names)
        clip, rad = [], []
        for n in self.names:
            c, r = plans[n].clip_path, plans[n].clip_radius
            fill = k_max - len(c)
            clip.append(np.concatenate([c, np.repeat(c[-1:], fill, 0)]))
            rad.append(np.concatenate([r, np.repeat(r[-1:], fill)]))
        clip, rad = np.stack(clip), np.stack(rad)
        self.clip_start, self.clip_stop = t32(clip[:, :-1]), t32(clip[:, 1:])
        self.clip_r0, self.clip_r1 = t32(rad[:, :-1]), t32(rad[:, 1:])
        self.clip_lo = t32(clip.min((0, 1)) - rad.max() - 2.0)
        self.clip_hi = t32(clip.max((0, 1)) + rad.max() + 2.0)
        self.clip_point = t32(np.stack([plans[n].clip_point for n in self.names]))
        self.clip_normal = t32(np.stack([plans[n].clip_normal for n in self.names]))
        self.system = [plans[n].system for n in self.names]

    # -------------------------------------------------------------------------- queries
    def clip(self, y, dist, reach):
        """The veins' clip (patient-frame points ``y``): each vein is removed upstream of its cut
        plane inside its own clip tube; ``dist`` (M, S) is changed in place."""
        near = torch.nonzero(((y >= self.clip_lo) & (y <= self.clip_hi)).all(1))[:, 0]
        if not len(near):
            return dist
        tube = capsule_distance(
            y[near], self.clip_start, self.clip_stop, self.clip_r0, self.clip_r1
        )
        plane = -((y[near, None, :] - self.clip_point) * self.clip_normal).sum(-1)
        lam = _smoothstep_t(0.5 - torch.maximum(tube, plane) / self.cfg.clip_blend_mm)
        for k, col in enumerate(self.system):
            hit = lam[:, k] > 0
            if bool(hit.any()):
                idx = near[hit]
                d = dist[idx, col]
                dist[idx, col] = d + lam[hit, k] * (reach - d)
        return dist

    def tube_distance(self, x):
        """Signed distance (M, P) of chest points to every entry tube."""
        return capsule_distance(x, self.start, self.stop, self.r_start, self.r_stop)

    def union(self, x, dist, reach):
        """Unite the tubes with the lumen fields ``dist`` (M, S) of their systems, in place."""
        lo = torch.as_tensor(self.box[0], dtype=torch.float32, device=x.device)
        hi = torch.as_tensor(self.box[1], dtype=torch.float32, device=x.device)
        near = torch.nonzero(((x[:, None, :] >= lo) & (x[:, None, :] <= hi)).all(-1).any(1))[:, 0]
        if not len(near):
            return dist
        d_tube = self.tube_distance(x[near]).clamp(max=reach)
        k = self.cfg.entry_blend_mm
        for p, col in enumerate(self.system):
            d = dist[near, col]
            h = (0.5 + 0.5 * (d - d_tube[:, p]) / k).clamp(0.0, 1.0)
            united = d * (1 - h) + d_tube[:, p] * h - k * h * (1 - h)
            dist[near, col] = torch.where(d_tube[:, p] < reach - 1e-3, united, d)
        return dist

    def patch_mask(self, x):
        """Points of ``x`` (M, 3) inside an entry tube and within the radius of its patch around
        the base ring center: where atrial wall is carved (whatever the native code is)."""
        out = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        near = torch.nonzero(((x[:, None, :] - self.base).norm(dim=-1) <= self.patch).any(1))[:, 0]
        if not len(near):
            return out
        xs = x[near]
        inside = self.tube_distance(xs) < 0.0
        patch = (xs[:, None, :] - self.base).norm(dim=-1) <= self.patch
        out[near] = (inside & patch).any(1)
        return out

    def carve(self, x, native_codes):
        """``native_codes`` (M,) with the atrial wall of the patches replaced by 0 where an entry
        tube passes through it, and the mask of the cells carved (M,) bool."""
        wall = torch.isin(
            native_codes,
            torch.as_tensor(ATRIAL_WALL_CODES, device=x.device, dtype=native_codes.dtype),
        )
        carved = torch.zeros(len(x), dtype=torch.bool, device=x.device)
        index = torch.nonzero(wall)[:, 0]
        if not len(index):
            return native_codes, carved
        carved[index] = self.patch_mask(x[index])
        return torch.where(carved, torch.zeros_like(native_codes), native_codes), carved

    def contact(self, x, native_codes):
        """Points of ``x`` (M, 3) inside an entry tube whose native code is protected tissue
        (``native_exclusion.PROTECTED_CODES``): the per-port count (P,) of a fault the construction
        reports instead of carving (the tube touches ventricle, septum, valve, root wall or a
        leaflet)."""
        bad = torch.isin(
            native_codes,
            torch.as_tensor(PROTECTED_CODES, device=x.device, dtype=native_codes.dtype),
        )
        index = torch.nonzero(bad)[:, 0]
        if not len(index):
            return torch.zeros(len(self.names), dtype=torch.long, device=x.device)
        return (self.tube_distance(x[index]) < 0.0).sum(0)

    def metadata(self):
        return {n: dict(i) for n, i in self.info.items()}


def _smoothstep_t(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)
