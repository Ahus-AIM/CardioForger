"""The layered continuous scene of one position: class code at arbitrary points, by priority.

``LayeredScene.classify(points_mm)`` answers, for the saved source frame, what is at a point of
the position's chest frame (CT millimetres):

1. the native heart (``native_layer``: cavities, roots, tissue, leaflets) through the position's
   rigid heart pose;
2. the vessels of one ``VesselLayer`` state (graph plus smooth bodies, ``vessel_layer``: lumen,
   then wall; no rasterized volume);
3. the pericardial layers (2001 fat, 2002 fluid film, 2003 sac) from the continuous level field,
   where the chest class below is one the sac may displace (``PERICARDIAL_ELIGIBLE``);
4. the chest: the smooth field (``ct_mr``) or its analytic ``us`` map, with the probe-window
   override on lung (``WindowOverride``).

Every layer is queried continuously, so a place a layer vacates is defined by the layer below it.
A later package passes a per-frame graph (``vessels``) and native layer to the same class; only
the source frame is built here. ``bake`` writes the compatibility volume: native and chest per
voxel center, vessels by the voxel coverage fraction (at least half), native stub blood stays
the passage proxy 1038/1039, 65535 where the chest field has no coverage.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy.vessel_graph import LUMEN_CODE, WALL_CODE

UNKNOWN = label_codes.UNKNOWN
PERICARDIAL_ELIGIBLE_NAMES = (
    "Mediastinum",
    "Subcutaneous tissue",
    "Visceral fat",
    "Muscle (other)",
    "Diaphragm",
)
WINDOW_MARGIN_MM = 5.0
WINDOW_REPLACEMENT_NAME = "Muscle (other)"
CHUNK = 1 << 22


@dataclass
class Transform:
    """Chest millimetres <-> native metres of one position (rigid pose over the nominal one)."""

    matrix: np.ndarray
    offset: np.ndarray
    pivot: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray

    @classmethod
    def from_placement(cls, p):
        return cls(p.matrix, p.offset, p.pivot, p.rotation, p.translation)

    def tensors(self, device, dtype=torch.float32):
        """The pose as device tensors (read only). A point query asks for them on every call, a
        scanner raster many thousands of times, so they are made once for the same device, dtype
        and the same pose (the cache key holds the bytes of the five arrays: a pose that is
        changed in place gets new tensors)."""
        arrays = (self.matrix, self.offset, self.pivot, self.rotation, self.translation)
        pose = tuple(np.asarray(a, np.float64).tobytes() for a in arrays)
        cache = self.__dict__.setdefault("_tensor_cache", {})
        slot = (str(torch.device(device)), dtype)
        held = cache.get(slot)
        if held is not None and held[0] == pose:
            return held[1]
        t = lambda a: torch.as_tensor(np.asarray(a, np.float64), dtype=dtype, device=device)  # noqa: E731
        out = {
            "m": t(self.matrix),
            "o": t(self.offset),
            "pivot": t(self.pivot),
            "rot": t(self.rotation),
            "tr": t(self.translation),
            "minv": t(np.linalg.inv(self.matrix)),
        }
        cache[slot] = (pose, out)
        return out

    def to_chest(self, x_m, device):
        k = self.tensors(device, torch.float64)
        y = x_m.double() @ k["m"].T + k["o"]
        return ((y - k["pivot"]) @ k["rot"].T + k["pivot"] + k["tr"]).float()

    def to_native(self, p_mm, device):
        k = self.tensors(device, torch.float64)
        y = (p_mm.double() - k["pivot"] - k["tr"]) @ k["rot"] + k["pivot"]
        return ((y - k["o"]) @ k["minv"].T).float()


class WindowOverride:
    """Probe windows as a query-time region: lung inside it becomes chest wall.

    Per recorded pose (origin, axis, lateral, sector, depth in the model grid frame), the in-plane
    rays from the probe up to their first heart contact (``stop_mm``, -1 where a ray meets no heart)
    grown by ``WINDOW_MARGIN_MM`` (the v1 ``probe_windows`` region, as distances to the ray segments
    instead of a voxel mask)."""

    def __init__(self, poses, stops, margin_mm=WINDOW_MARGIN_MM):
        self.margin = margin_mm
        self.poses = poses
        self.stops = stops  # name -> array [n_rays]

    def metadata(self):
        return {
            "margin_mm": self.margin,
            "poses": self.poses,
            "first_contact_mm": {k: [float(x) for x in v] for k, v in self.stops.items()},
            "replacement": WINDOW_REPLACEMENT_NAME,
            "rule": "lung inside the region becomes the chest-wall class (v1 rule 7); the v1 fat "
            "alternative (where fat is the nearest non-lung class) is not reproduced",
        }

    def inside(self, points, device):
        """Boolean per CUDA point: within the margin of any ray segment of any pose."""
        out = torch.zeros(len(points), dtype=torch.bool, device=device)
        for name, pose in self.poses.items():
            if not hasattr(self, "_aabb"):
                self._aabb = {}
            if name not in self._aabb:
                o = np.asarray(pose["origin"], float)
                reach = max(float(np.max(self.stops[name])), 0.0) + self.margin + 1.0
                self._aabb[name] = (o - reach, o + reach)
            lo_b, hi_b = (
                torch.as_tensor(x, dtype=torch.float32, device=device) for x in self._aabb[name]
            )
            keep = torch.nonzero(((points >= lo_b) & (points <= hi_b)).all(1))[:, 0]
            if not len(keep):
                continue
            sub = points[keep]
            res = self._inside_pose(sub, name, pose, device)
            out[keep[res]] = True
        return out

    def _inside_pose(self, points, name, pose, device):
        out = torch.zeros(len(points), dtype=torch.bool, device=device)
        if True:
            stop = torch.as_tensor(self.stops[name], dtype=torch.float32, device=device)
            n_rays = len(stop)
            o, ax, la = (
                torch.as_tensor(np.asarray(pose[k], np.float32), device=device)
                for k in ("origin", "axis", "lateral")
            )
            half = float(np.radians(pose["sector_deg"]) / 2)
            v = points - o
            a, l_ = v @ ax, v @ la
            theta = torch.atan2(l_, a)
            frac = (theta + half) / (2 * half) * (n_rays - 1)
            centre = torch.round(frac).long()
            for k in range(-2, 3):
                idx = (centre + k).clamp(0, n_rays - 1)
                ang = idx.float() / (n_rays - 1) * 2 * half - half
                d = torch.cos(ang)[:, None] * ax + torch.sin(ang)[:, None] * la
                s = stop[idx]
                t = (v * d).sum(1).clamp_min(0)
                t = torch.minimum(t, s.clamp_min(0))
                dist = (v - t[:, None] * d).norm(dim=1)
                out |= (s >= 0) & (dist <= self.margin)
        return out


class PericardialLayer:
    """Continuous 2001/2002/2003 from a level field in the reference frame of its envelope."""

    def __init__(self, level_mm, fluid_weight, origin_mm, spacing_mm, fluid_scale_mm, sac_mm,
                 device, rigid=None, fixed=False):  # fmt: skip
        d = torch.device(device)
        self.level = torch.as_tensor(np.ascontiguousarray(level_mm), dtype=torch.float32, device=d)
        self.weight = torch.as_tensor(
            np.ascontiguousarray(fluid_weight), dtype=torch.float32, device=d
        )
        self.origin = torch.as_tensor(np.asarray(origin_mm, np.float32), device=d)
        self.spacing = float(spacing_mm)
        self.fluid_scale, self.sac = float(fluid_scale_mm), float(sac_mm)
        self.rigid = rigid  # (rotation, pivot, translation): chest frame -> level field frame
        self.fixed = bool(fixed)  # a simulation's fixed sac: the complex does not follow the heart
        self.shape = torch.tensor(self.level.shape, dtype=torch.float32, device=d)

    def _sample(self, p):
        g = (2 * (p - self.origin) / self.spacing / (self.shape - 1) - 1)[:, [2, 1, 0]]
        g = g.reshape(1, 1, 1, -1, 3)
        inside = ((g.abs() <= 1).all(-1)).reshape(-1)
        out = [
            torch.nn.functional.grid_sample(
                field[None, None], g, mode="bilinear", padding_mode="border", align_corners=True
            ).reshape(-1)
            for field in (self.level, self.weight)
        ]
        return out[0], out[1], inside

    def classify(self, points):
        """2001/2002/2003 or 0 per CUDA point (before the eligibility test)."""
        p = points
        if self.rigid is not None:
            rot, pivot, tr = (
                torch.as_tensor(np.asarray(x, np.float32), device=p.device) for x in self.rigid
            )
            p = (p - pivot - tr) @ rot + pivot
        top = self.origin + (self.shape - 1) * self.spacing
        near = torch.nonzero(((p >= self.origin) & (p <= top)).all(1))[:, 0]
        code = torch.zeros(len(p), dtype=torch.int32, device=p.device)
        if not len(near):
            return code
        level, weight, _ = self._sample(p[near])
        fluid = self.fluid_scale * weight
        c = torch.zeros(len(near), dtype=torch.int32, device=p.device)
        c = torch.where(level < 0, 2001, c)
        c = torch.where((level >= 0) & (level < fluid), 2002, c)
        c = torch.where((level >= fluid) & (level < fluid + self.sac), 2003, c)
        code[near] = c
        return code


class LayeredScene:
    """Layers 1 to 4 of one position for one frame (see the module docstring)."""

    accommodation = None
    """The ``AccommodationFrames`` that carried ``vessels`` and ``chest`` (set by the model loader
    for an accommodated model); the vessels of a moving frame come from it."""

    def __init__(self, *, chest, native, transform, vessels=None, pericardium=None, windows=None,
                 eligible=(), device="cuda:0", classes=None):  # fmt: skip
        self.chest, self.native, self.transform = chest, native, transform
        self.vessels, self.pericardium, self.windows = vessels, pericardium, windows
        self.device = torch.device(device)
        self.eligible = torch.tensor(sorted(eligible), dtype=torch.int32, device=self.device)
        self.classes = classes or {}
        self.window_code = next(
            (int(k) for k, v in self.classes.items() if v["name"] == WINDOW_REPLACEMENT_NAME), None
        )
        self.lung = torch.tensor(
            [int(k) for k, v in self.classes.items() if v.get("category") == "lung"],
            dtype=torch.int32,
            device=self.device,
        )

    # ---------------------------------------------------------------- the layers
    def chest_codes(self, points):
        c = self.chest
        out = c.classify(points)
        return (
            out
            if isinstance(out, torch.Tensor)
            else torch.as_tensor(out.astype(np.int32), device=self.device)
        )

    def classify(self, points_mm, *, chest=None, return_layers=False):
        """Class code (int32 CUDA tensor) at points of this position; ``chest`` may pass the chest
        codes already computed for the same points."""
        p = torch.as_tensor(points_mm).to(device=self.device, dtype=torch.float32).reshape(-1, 3)
        with torch.no_grad():
            out = [
                self._chunk(p[s : s + CHUNK], None if chest is None else chest[s : s + CHUNK])
                for s in range(0, len(p), CHUNK)
            ]
        return torch.cat(out)

    def _chunk(self, p, chest_codes=None):
        # the window and the pericardial layers write into ``code``: never into the caller's array
        code = self.chest_codes(p) if chest_codes is None else chest_codes.clone()
        if self.windows is not None and self.window_code is not None and len(self.lung):
            lung = torch.nonzero(torch.isin(code, self.lung))[:, 0]
            if len(lung):
                inside = self.windows.inside(p[lung], self.device)
                code[lung[inside]] = self.window_code
        if self.pericardium is not None:
            peri = self.pericardium.classify(p)
            ok = (peri > 0) & torch.isin(code, self.eligible)
            code = torch.where(ok, peri, code)
        if self.vessels is not None:
            lo, hi = self._vessel_box()
            near = torch.nonzero(((p >= lo) & (p <= hi)).all(1))[:, 0]
            if len(near):
                v, _ = self.vessels.classify(p[near])
                code[near] = torch.where(v > 0, v, code[near])
        if self.native is not None:
            nat = self.native.classify(self.transform.to_native(p, self.device))
            carve = getattr(self.vessels, "carve", None)
            if carve is not None:  # the atrial wall that a venous entry passes through is lumen
                nat, _ = carve(p, nat)
            code = torch.where(nat > 0, nat, code)
        return code

    def _vessel_box(self):
        if not hasattr(self, "_vbox"):
            self._vbox = self.vessels.bounds()
        return self._vbox

    def classify_native(self, points_m):
        """The same query for points in native metres (source frame)."""
        pts = torch.as_tensor(points_m).to(device=self.device, dtype=torch.float32).reshape(-1, 3)
        return self.classify(self.transform.to_chest(pts, self.device))


def eligible_codes(classes):
    """Class codes the pericardial layers may displace."""
    return [int(k) for k, v in classes.items() if v["name"] in PERICARDIAL_ELIGIBLE_NAMES
            or v.get("category") == "lung"]  # fmt: skip


class _StateSDF:
    """The ``GraphSDF`` interface of ``VesselCoverage`` for one ``VesselLayer`` state."""

    def __init__(self, layer, state):
        self.layer, self.state = layer, state
        self.device, self.graph = layer.device, layer.graph

    def distance(self, points):
        return self.layer.distance(points, self.state)

    def classify(self, points):
        return self.layer.classify(points, self.state)

    def voxel_coverage(self, centres, spacing_mm, subsamples=4):
        return self.layer.voxel_coverage(centres, spacing_mm, self.state, subsamples)


class VesselScene:
    """The one interface of every vessel query (fit, layered query, compatibility bake).

    Built from a ``VesselLayer`` (graph plus bodies) and one layer state: the state is how a
    position, and later a frame, selects its vessels (the join to the stubs is part of the state).
    Contract: ``classify`` gives the lumen/wall class (int32, 0 outside) and system of CUDA
    points; ``bounds`` a CUDA AABB (lo, hi) outside which ``classify`` is 0; ``voxel_codes`` the
    class of the voxels near the vessels by covered fraction (at least half) as ``(voxel indices,
    codes)``; ``graph`` the reference centerlines (ports, reports)."""

    BODY_MARGIN_MM = 6.0  # bodies follow the CT masks: the support exceeds the graph radius

    def __init__(self, layer, state, spacing_mm, clip_mm=None):
        self.layer, self.state = layer, state
        self.graph, self.device = layer.graph, layer.device
        self.clip_mm = (
            None
            if clip_mm is None
            else tuple(
                torch.as_tensor(np.asarray(x, np.float64), dtype=torch.float32, device=self.device)
                for x in clip_mm
            )
        )
        self._coverage = VesselCoverage(
            _StateSDF(layer, state), spacing_mm, margin_mm=self.BODY_MARGIN_MM
        )

    def classify(self, points):
        codes, system = self.layer.classify(points, self.state)
        if self.clip_mm is not None:
            lo, hi = self.clip_mm
            inside = ((points >= lo) & (points <= hi)).all(-1)
            codes = torch.where(inside, codes, torch.zeros_like(codes))
        return codes, system

    def distance(self, points):
        return self.layer.distance(points, self.state)

    def bounds(self):
        g = self.graph
        r = float((g.radius_mm + g.wall_mm).max()) + self.BODY_MARGIN_MM
        lo = torch.as_tensor(g.position_mm.min(0) - r, dtype=torch.float32, device=self.device)
        hi = torch.as_tensor(g.position_mm.max(0) + r, dtype=torch.float32, device=self.device)
        if self.clip_mm is not None:
            lo, hi = torch.maximum(lo, self.clip_mm[0]), torch.minimum(hi, self.clip_mm[1])
        return lo, hi

    def voxel_codes(self, origin_mm, shape, spacing_mm):
        key = (tuple(np.asarray(origin_mm, float)), tuple(shape), float(spacing_mm))
        if getattr(self, "_voxels", (None,))[0] != key:
            self._voxels = (key, self._voxel_codes(origin_mm, shape, spacing_mm))
        return self._voxels[1]

    extra_boxes = ()
    """Boxes ``(lo, hi)`` (mm) whose voxels are candidates besides the support of the graph nodes:
    vessel material that does not lie on a node of the graph (the joins of an accommodation)."""

    def _box_candidates(self, origin_mm, shape):
        """Flat indices of the voxels whose centers lie in ``extra_boxes``."""
        origin, h = np.asarray(origin_mm, np.float64), float(self._coverage.spacing)
        out = []
        for lo, hi in self.extra_boxes:
            i0 = np.maximum(np.ceil((np.asarray(lo) - origin) / h).astype(int), 0)
            i1 = np.minimum(
                np.floor((np.asarray(hi) - origin) / h).astype(int), np.asarray(shape) - 1
            )
            if (i1 < i0).any():
                continue
            axes = [torch.arange(a, b + 1, device=self.device) for a, b in zip(i0, i1, strict=True)]
            i, j, k = torch.meshgrid(*axes, indexing="ij")
            out.append(((i * shape[1] + j) * shape[2] + k).reshape(-1))
        return torch.cat(out) if out else torch.zeros(0, dtype=torch.int64, device=self.device)

    def _voxel_codes(self, origin_mm, shape, spacing_mm):
        flat = self._coverage.candidates(origin_mm, shape, self.device)
        if len(self.extra_boxes):
            flat = torch.unique(torch.cat([flat, self._box_candidates(origin_mm, shape)]))
        idx = torch.stack(
            [flat // (shape[1] * shape[2]), (flat // shape[2]) % shape[1], flat % shape[2]], 1
        )
        origin = torch.as_tensor(np.asarray(origin_mm, np.float64), device=self.device)
        centres = (origin + idx.double() * spacing_mm).float()
        codes = self._coverage.codes(centres)
        if self.clip_mm is not None:  # a voxel center inside the grid is inside the data box
            lo, hi = self.clip_mm
            codes = torch.where(((centres >= lo) & (centres <= hi)).all(-1), codes, 0)
        return idx, codes


VESSEL_CLIP_INSET_MM = 9.0
"""A vessel ends this far inside the CT crop where air padding lies beyond the face: the field is
smoothed with that air over about two voxels (3 mm) and the ``us`` push moves the chest by up to
5 mm at the crop faces; a lumen end must not touch air in either position."""


def grid_clip_box(grid):
    """Where real chest data exists (mm): the CT crop when the grid records it, else the box of the
    faces of the voxels of the grid. On a face of the crop with inherited air padding beyond it the
    box is moved in by ``VESSEL_CLIP_INSET_MM``: a vessel ends in tissue, never against air."""
    if grid.get("ct_crop_box_mm"):
        lo, hi = (np.asarray(b, np.float64) for b in grid["ct_crop_box_mm"])
        pad = grid.get("inherited_air_padding_box_mm")
        if pad:
            pad_lo, pad_hi = (np.asarray(b, np.float64) for b in pad)
            h = float(grid["spacing_mm"])
            lo = lo + np.where(pad_lo < lo - h, VESSEL_CLIP_INSET_MM, 0.0)
            hi = hi - np.where(pad_hi > hi + h, VESSEL_CLIP_INSET_MM, 0.0)
        return lo, hi
    h = float(grid["spacing_mm"])
    lo = np.asarray(grid["origin_mm"], np.float64) - 0.5 * h
    return lo, lo + np.asarray(grid["shape"], np.float64) * h


def make_vessel_scene(layer, state, spacing_mm, clip_mm=None):
    """The vessel scene of one layer state (the single place to swap the representation)."""
    return VesselScene(layer, state, spacing_mm, clip_mm)


class VesselCoverage:
    """Vessel codes of voxels by the covered fraction of the voxel (at least half)."""

    def __init__(self, sdf, spacing_mm, subsamples=4, margin_mm=2.0):
        self.sdf, self.spacing, self.subsamples = sdf, float(spacing_mm), subsamples
        self.margin_mm = float(margin_mm)

    def candidates(self, origin_mm, shape, device):
        """Flat indices (int64) of voxels within the support of any vessel node."""
        g = self.sdf.graph
        r = torch.as_tensor(g.radius_mm + g.wall_mm + self.margin_mm + self.spacing, device=device)
        pos = torch.as_tensor(g.position_mm, device=device).double()
        o = torch.as_tensor(np.asarray(origin_mm, np.float64), device=device)
        ci = (pos - o) / self.spacing
        reach = torch.ceil(r / self.spacing).long()
        base = torch.round(ci).long()
        shp = torch.tensor(shape, device=device)
        flat = []
        # nodes of one reach share one cube of offsets: thin vessels (reach of a voxel or two)
        # must not be tested against the cube of the aorta
        for m in torch.unique(reach).tolist():
            members = torch.nonzero(reach == m)[:, 0]
            off = torch.stack(
                torch.meshgrid(*[torch.arange(-m, m + 1, device=device)] * 3, indexing="ij"), -1
            ).reshape(-1, 3)
            block = max(1, (1 << 22) // len(off))
            for lo in range(0, len(members), block):
                b = base[members[lo : lo + block], None] + off[None]
                ok = ((b >= 0) & (b < shp)).all(-1)
                f = (b[..., 0] * shp[1] + b[..., 1]) * shp[2] + b[..., 2]
                flat.append(torch.unique(f[ok]))
        return torch.unique(torch.cat(flat))

    def codes(self, centres):
        """Class per voxel center [M,3]: lumen if its fraction is at least half, else wall if lumen
        plus wall is at least half (the larger of the two), else 0."""
        dev = self.sdf.device
        c = torch.as_tensor(centres, dtype=torch.float32, device=dev)
        h = self.spacing
        near = self.sdf.distance(c)
        d = near.distance  # [M,S]
        wall = near.wall_mm
        half_diag = 0.5 * h * 3**0.5
        s = d.argmin(1)
        ds = d.gather(1, s[:, None])[:, 0]
        ws = wall.gather(1, s[:, None])[:, 0]
        lumen_all = ds < -half_diag
        wall_all = (ds > half_diag) & (ds + half_diag < ws)
        sure = lumen_all | wall_all
        out = torch.zeros(len(c), dtype=torch.int32, device=dev)
        lc = torch.as_tensor(LUMEN_CODE, device=dev)
        wc = torch.as_tensor(WALL_CODE, device=dev)
        out[lumen_all] = lc[s[lumen_all]]
        out[wall_all] = wc[s[wall_all]]
        rest = torch.nonzero(~sure & (ds < ws + half_diag))[:, 0]
        if len(rest):
            lumen, wal = self.sdf.voxel_coverage(c[rest], h, self.subsamples)
            tot_l, tot_w = lumen.sum(1), wal.sum(1)
            sl, sw = lumen.argmax(1), wal.argmax(1)
            is_lumen = tot_l >= 0.5
            is_wall = ~is_lumen & (tot_l + tot_w >= 0.5)
            code = torch.zeros(len(rest), dtype=torch.int32, device=dev)
            code = torch.where(is_lumen, lc[sl], code)
            # the wall class of the system with most lumen+wall volume in the voxel
            system = (lumen + wal).argmax(1)
            code = torch.where(is_wall, wc[system], code)
            del sw
            out[rest] = code
        return out
