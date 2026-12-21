"""Generic tube machinery for imaging-only vessels (centerlines, capsule painting, surfaces).

A tube is a Catmull-Rom centerline through control points with a lumen radius at each control
point (linear in the curve parameter) and a constant wall thickness. Everything here is geometry
in world metres; the layers (``vessels``, ``coronaries``) decide where the control points come
from in every frame.

- ``build_path`` makes control points from an anchor point, a direction and a list of declared
  straight and circular-arc segments (the aortic arch is one arc).
- ``Tube.sample`` evaluates the Catmull-Rom curve on a fixed dense sampling (``Dense``: the
  segment and parameter of every sample are fixed by the reference lengths, so the topology is
  the same in every frame).
- The *margin* of a point is its distance to the polyline minus the lumen radius interpolated
  at the closest point of its closest segment (a capsule with linearly varying radius per
  segment). A voxel is lumen where the margin is negative and wall where it is in
  ``[0, wall_m)``. ``tube_margin`` computes it per segment in the voxel box of that segment on the
  device and takes the minimum (the same arithmetic as the brute force ``margin_bruteforce``
  that the tests compare with, in float32 relative to the box origin).
- ``paint_tubes`` writes plaque (optional), then every lumen, then every wall, each only into
  voxels whose current id is in a declared writable set, so protected parts are never touched.
- ``tube_surface`` triangulates a tube (rings on rotation-minimizing frames), for specular
  interfaces; ``tube_scatterers`` samples persistent points attached to the centerline.

Declared simplifications: centerline frames of a deformed tube come from the minimal rotation of
the reference tangent to the deformed tangent per sample (exact for translations; a rigid
rotation twists rings about the axis, which is invisible for a circular section); end caps are
round (capsule) and the radius varies linearly between dense samples.
"""

import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts

MM3 = 1e-9  # m^3 per mm^3


def unit(v):
    return v / v.norm(dim=-1, keepdim=True).clamp(min=1e-300)


def orthogonal_unit(vector, axis):
    """Unit vector along the component of ``vector`` orthogonal to the unit ``axis`` (numpy)."""
    v = np.asarray(vector, dtype=float)
    a = np.asarray(axis, dtype=float)
    out = v - (v @ a) * a
    norm = np.linalg.norm(out)
    if norm < 1e-12:
        raise ValueError("bend direction is parallel to the tube direction")
    return out / norm


def build_path(origin, direction, bend, segments, control_step_m, overlap_m=0.0):
    """Control points ``(K, 3)`` and arclength ``(K,)`` of a declared path (numpy, float64).

    ``segments`` is a list of ``{"kind": "straight", "length_m": L}`` and ``{"kind": "arc",
    "radius_m": R, "angle_deg": a}``; an arc turns the direction toward the current bend
    direction (initially ``bend`` made orthogonal to ``direction``), keeping the bend plane. A
    segment may carry ``"bend_vec"`` (a 3-vector already resolved by the caller) to start a new
    bend plane. With ``overlap_m`` the path starts that far *behind* ``origin`` (arclength ``s``
    is zero at ``origin``, negative before it) so a tube overlaps its mesh stub.
    """
    t = np.asarray(direction, dtype=float)
    t = t / np.linalg.norm(t)
    b = orthogonal_unit(bend, t)
    pos = np.asarray(origin, dtype=float) - t * overlap_m
    points, s = [pos.copy()], [-float(overlap_m)]
    plan = ([{"kind": "straight", "length_m": overlap_m}] if overlap_m > 0 else []) + list(segments)
    for segment in plan:
        if "bend_vec" in segment:
            b = orthogonal_unit(segment["bend_vec"], t)
        if segment["kind"] == "straight":
            length = float(segment["length_m"])
            n = max(1, math.ceil(length / control_step_m))
            for k in range(1, n + 1):
                points.append(pos + t * length * k / n)
                s.append(s[0] + _length(points))
            pos = pos + t * length
        elif segment["kind"] == "arc":
            radius, theta = float(segment["radius_m"]), math.radians(float(segment["angle_deg"]))
            n = max(2, math.ceil(radius * abs(theta) / control_step_m))
            for k in range(1, n + 1):
                phi = theta * k / n
                points.append(pos + radius * (math.sin(phi) * t + (1 - math.cos(phi)) * b))
                s.append(s[0] + _length(points))
            end_t = math.cos(theta) * t + math.sin(theta) * b
            end_b = -math.sin(theta) * t + math.cos(theta) * b
            pos = points[-1]
            t, b = end_t / np.linalg.norm(end_t), end_b / np.linalg.norm(end_b)
        else:
            raise ValueError(f"unknown path segment kind {segment['kind']!r}")
    return np.array(points), np.array(s)


def _length(points):
    return float(np.linalg.norm(np.diff(np.array(points), axis=0), axis=1).sum())


def radius_at(station_s, profile):
    """Linear interpolation of a ``[[s, r], ...]`` profile at arclengths ``station_s`` (flat
    extrapolation); ``s`` values must increase."""
    s = np.array([p[0] for p in profile], dtype=float)
    r = np.array([p[1] for p in profile], dtype=float)
    if len(s) == 0 or (np.diff(s) <= 0).any():
        raise ValueError("radius profile needs increasing arclengths")
    return np.interp(station_s, s, r)


@dataclass
class Dense:
    """Fixed dense sampling of a tube: Catmull-Rom segment and parameter of every sample."""

    segment: torch.Tensor  # (M,) int64
    u: torch.Tensor  # (M,) float64
    s: torch.Tensor  # (M,) float64 arclength at the sample (reference, from the control s)
    step_m: float

    def __len__(self):
        return len(self.segment)


@dataclass
class Tube:
    name: str
    lumen_part: str
    wall_part: str
    control_ref: torch.Tensor  # (K, 3) float64 reference control points
    s: torch.Tensor  # (K,) float64 arclength from the anchor (negative in the stub overlap)
    radius: torch.Tensor  # (K,) float64 lumen radius
    wall_m: float
    inner_roles: tuple = ("blood", "vessel_wall")  # roles inside and outside the lumen face
    outer_roles: tuple = ("vessel_wall", "fat")
    live_from_s: float = 0.0  # samples before this arclength overlap a stub or a parent tube
    _dense: dict = field(default_factory=dict, repr=False)

    def __post_init__(self):
        k = len(self.control_ref)
        if k < 2 or self.s.shape != (k,) or self.radius.shape != (k,):
            raise ValueError("a tube needs at least two control points with s and radius")
        if not bool((self.radius > 0).all()) or not self.wall_m > 0:
            raise ValueError("radius and wall thickness must be positive")

    @property
    def device(self):
        return self.control_ref.device

    def dense(self, step_m):
        """``Dense`` sampling with about ``step_m`` between samples (cached by step)."""
        if step_m not in self._dense:
            seg_len = (self.control_ref[1:] - self.control_ref[:-1]).norm(dim=1)
            count = torch.ceil(seg_len / step_m).clamp(min=1).long()
            segment = torch.repeat_interleave(torch.arange(len(count), device=self.device), count)
            first = torch.cumsum(count, 0) - count
            within = torch.arange(len(segment), device=self.device) - first[segment]
            u = within.double() / count[segment].double()
            last = len(count) - 1
            segment = torch.cat([segment, segment.new_tensor([last])])
            u = torch.cat([u, u.new_tensor([1.0])])
            s = self.s[segment] * (1 - u) + self.s[segment + 1] * u
            self._dense[step_m] = Dense(segment, u, s, float(step_m))
        return self._dense[step_m]

    def sample(self, control, dense):
        """Dense centerline ``(M, 3)`` and lumen radius ``(M,)`` for control points ``control``."""
        return catmull_rom(control, dense), (
            self.radius[dense.segment] * (1 - dense.u) + self.radius[dense.segment + 1] * dense.u
        )


def catmull_rom(control, dense):
    """Uniform Catmull-Rom curve through ``control`` (K, 3) at the dense sampling; the end
    tangents come from linear extrapolation of the first and last segments."""
    ext = torch.cat([2 * control[:1] - control[1:2], control, 2 * control[-1:] - control[-2:-1]])
    k, u = dense.segment, dense.u[:, None]
    p0, p1, p2, p3 = ext[k], ext[k + 1], ext[k + 2], ext[k + 3]
    return 0.5 * (
        2 * p1
        + (p2 - p0) * u
        + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u**2
        + (3 * p1 - p0 - 3 * p2 + p3) * u**3
    )


def transmitted_displacement(anchor_displacement, s, length_m):
    """``d * exp(-max(s, 0) / L)`` per control point: ``d`` exactly at the anchor (s <= 0)."""
    return anchor_displacement[None, :] * torch.exp(-s.clamp(min=0) / length_m)[:, None]


# ---------------------------------------------------------------- margin and painting


def margin_bruteforce(points, polyline, radius, chunk=1 << 20):
    """Distance to the polyline minus the radius at the closest point of the closest segment,
    for ``points`` (P, 3), exhaustively over all segments (float64 reference)."""
    a, b = polyline[:-1], polyline[1:]
    ab = b - a
    denom = (ab * ab).sum(1).clamp(min=1e-300)
    out = torch.empty(len(points), dtype=torch.float64, device=points.device)
    step = max(1, chunk // max(len(a), 1))
    for start in range(0, len(points), step):
        p = points[start : start + step, None]  # (P, 1, 3)
        t = (((p - a) * ab).sum(2) / denom).clamp(0, 1)
        q = a + t[..., None] * ab
        d = (p - q).norm(dim=2)
        r = radius[:-1] + t * (radius[1:] - radius[:-1])
        out[start : start + step] = (d - r).min(dim=1).values
    return out


PAIR_BUDGET = 1 << 24  # (segment, voxel) pairs per batch of ``tube_margin``


def tube_margin(
    polyline, radius, spacing, shape, reach_m, *, pair_budget=PAIR_BUDGET, backend="auto"
):
    """Tube margin with streamed CUDA pairs and the original Torch reference.

    CUDA retains the original prepared FP32 terms and three-column reduction
    order. Guarded arithmetic domains repeat the original Torch implementation.
    ``backend="torch"`` keeps the reference and autograd execution explicitly.
    """
    if backend not in ("auto", "fused", "torch"):
        raise ValueError("tube margin backend must be auto, fused or torch")
    eligible = (
        polyline.is_cuda
        and radius.device == polyline.device
        and not polyline.requires_grad
        and not radius.requires_grad
        and not torch.is_inference(polyline)
        and not torch.is_inference(radius)
        and not torch.is_inference_mode_enabled()
        and len(polyline) > 1
        and isinstance(pair_budget, int)
        and pair_budget > 0
    )
    if backend == "fused" and not eligible:
        raise ValueError("fused tube margin needs CUDA geometry without autograd/inference")
    if backend != "torch" and eligible:
        from cardioforger.imaging.scene.tube_cuda import fill_margin

        prepared = _margin_setup(polyline, radius, spacing, shape, reach_m)
        if prepared is None:
            return None
        if fill_margin(prepared, spacing):
            return prepared[:2]
    return tube_margin_torch(polyline, radius, spacing, shape, reach_m, pair_budget=pair_budget)


def tube_margin_torch(polyline, radius, spacing, shape, reach_m, *, pair_budget=PAIR_BUDGET):
    """Margin field of a polyline in a voxel box.

    ``polyline`` (M, 3) is in grid coordinates (metres, voxel ``i`` centered at ``(i + 0.5) h``).
    Returns ``(lo, field)``: the integer corner ``lo`` of the smallest box containing every voxel
    that can have margin below ``reach_m`` and the float32 ``(nx, ny, nz)`` margin there (``inf``
    where no segment is near), or ``None`` for an empty box.

    Every segment covers the voxels of its own padded box; all (segment, voxel) pairs are
    evaluated in batches of about ``pair_budget`` and reduced per voxel by an exact minimum
    (``tube_margin_by_segment`` keeps the per-segment loop as the reference).
    """
    prepared = _margin_setup(polyline, radius, spacing, shape, reach_m)
    if prepared is None:
        return None
    lo, margin, (a, ab, denom, r0, r1), (first, last) = prepared
    flat = margin.view(-1)
    size = margin.shape
    extent = (last - first).clamp(min=0)
    count = extent.prod(1)
    cum = torch.cumsum(count, 0)
    total = int(cum[-1]) if len(cum) else 0  # explicit host read: number of pairs
    targets = torch.arange(pair_budget, total + pair_budget, pair_budget, device=cum.device)
    cuts = torch.searchsorted(cum, targets, right=True).clamp(max=len(count)).tolist()
    bounds = [0, *[c for c in cuts if c > 0]]
    if bounds[-1] != len(count):
        bounds.append(len(count))
    for k0, k1 in itertools.pairwise(bounds):
        if k1 <= k0:
            continue
        cnt = count[k0:k1]
        segment = torch.repeat_interleave(torch.arange(k0, k1, device=cnt.device), cnt)
        if len(segment) == 0:
            continue
        within = torch.arange(len(segment), device=cnt.device) - torch.repeat_interleave(
            torch.cumsum(cnt, 0) - cnt, cnt
        )
        ey, ez = extent[segment, 1], extent[segment, 2]
        index = (
            torch.stack([within // (ey * ez), (within // ez) % ey, within % ez], 1) + first[segment]
        )
        p = (index.float() + 0.5) * spacing
        ap = p - a[segment]
        t = ((ap * ab[segment]).sum(-1) / denom[segment]).clamp(0, 1)
        q = a[segment] + t[..., None] * ab[segment]
        m = (p - q).norm(dim=-1) - (r0[segment] + t * (r1[segment] - r0[segment]))
        linear = (index[:, 0] * size[1] + index[:, 1]) * size[2] + index[:, 2]
        flat.scatter_reduce_(0, linear, m, "amin", include_self=True)
    return lo, margin


def _margin_setup(polyline, radius, spacing, shape, reach_m):
    """Box corner, inf-filled margin, float32 segment terms and per-segment voxel boxes."""
    device = polyline.device
    pad = float(radius.max()) + reach_m + spacing
    low = torch.floor((polyline.amin(0) - pad) / spacing).long().clamp(min=0)
    high = torch.ceil((polyline.amax(0) + pad) / spacing).long()
    high = torch.minimum(high, torch.tensor(shape, device=device))
    if bool((high <= low).any()):
        return None
    lo = tuple(int(v) for v in low)
    size = tuple(int(v) for v in (high - low))
    margin = torch.full(size, float("inf"), dtype=torch.float32, device=device)
    local = (polyline - low.double() * spacing).float()
    a, b = local[:-1], local[1:]
    ab = b - a
    denom = (ab * ab).sum(1).clamp(min=1e-30)
    r0, r1 = radius[:-1].float(), radius[1:].float()
    seg_pad = torch.maximum(r0, r1) + reach_m + spacing
    first = torch.floor((torch.minimum(a, b) - seg_pad[:, None]) / spacing).long().clamp(min=0)
    last = torch.ceil((torch.maximum(a, b) + seg_pad[:, None]) / spacing).long()
    last = torch.minimum(last, torch.tensor(size, device=device))
    return lo, margin, (a, ab, denom, r0, r1), (first, last)


def tube_margin_by_segment(polyline, radius, spacing, shape, reach_m):
    """Reference of ``tube_margin``: one Torch pass per segment over its voxel box."""
    prepared = _margin_setup(polyline, radius, spacing, shape, reach_m)
    if prepared is None:
        return None
    lo, margin, (a, ab, denom, r0, r1), (first, last) = prepared
    device = polyline.device
    bounds = torch.cat([first, last], dim=1).tolist()  # explicit host read: box bounds per segment
    for k, (x0, y0, z0, x1, y1, z1) in enumerate(bounds):
        if x1 <= x0 or y1 <= y0 or z1 <= z0:
            continue
        cx = (torch.arange(x0, x1, device=device, dtype=torch.float32) + 0.5) * spacing
        cy = (torch.arange(y0, y1, device=device, dtype=torch.float32) + 0.5) * spacing
        cz = (torch.arange(z0, z1, device=device, dtype=torch.float32) + 0.5) * spacing
        p = torch.stack(torch.meshgrid(cx, cy, cz, indexing="ij"), -1)
        ap = p - a[k]
        t = ((ap * ab[k]).sum(-1) / denom[k]).clamp(0, 1)
        q = a[k] + t[..., None] * ab[k]
        m = (p - q).norm(dim=-1) - (r0[k] + t * (r1[k] - r0[k]))
        view = margin[x0:x1, y0:y1, z0:z1]
        torch.minimum(view, m, out=view)
    return lo, margin


@dataclass
class PaintItem:
    """One tube to paint: world dense polyline and lumen radius, wall thickness and part ids."""

    polyline: torch.Tensor  # (M, 3) float64 world metres
    radius: torch.Tensor  # (M,) float64
    wall_m: float
    lumen_id: int  # 0: this item paints no lumen
    wall_id: int  # 0: this item paints no wall
    plaque_id: int = 0
    plaque_thickness_m: float = 0.0  # inner shell of the lumen turned to plaque


def paint_tubes(
    part_id, grid, items, writable_lumen, writable_wall, device, *, margin_backend="auto"
):
    """New id volume with the tubes painted and ``{part id: voxels written}``.

    Order: plaque of every item, then every lumen, then every wall. Lumen and plaque voxels are
    written only where the current id is in ``writable_lumen`` and wall voxels only where it is
    in ``writable_wall`` (tensors of ids), so protected parts and earlier writes win.
    """
    out = part_id.to(device).clone()
    counts = {}
    writable = [
        torch.as_tensor(ids, dtype=out.dtype, device=device)
        for ids in (writable_lumen, writable_wall)
    ]
    fields = []
    for item in items:
        poly = grid.to_grid(item.polyline.to(device))
        reach = item.wall_m + 1e-12
        fields.append(
            tube_margin(
                poly,
                item.radius.to(device),
                grid.spacing_m,
                grid.shape,
                reach,
                backend=margin_backend,
            )
        )

    def write(lo, mask, ident, allowed):
        sl = tuple(slice(lo[i], lo[i] + mask.shape[i]) for i in range(3))
        current = out[sl]
        select = mask & torch.isin(current, allowed)
        current[select] = ident
        counts[ident] = counts.get(ident, 0) + int(select.sum())  # export read: counts

    for item, boxed in zip(items, fields, strict=True):
        if boxed is not None and item.plaque_id and item.plaque_thickness_m > 0:
            lo, margin = boxed
            write(
                lo,
                (margin < 0) & (margin >= -item.plaque_thickness_m),
                item.plaque_id,
                writable[0],
            )
    for item, boxed in zip(items, fields, strict=True):
        if boxed is not None and item.lumen_id:
            lo, margin = boxed
            write(lo, margin < 0, item.lumen_id, writable[0])
    for item, boxed in zip(items, fields, strict=True):
        if boxed is not None and item.wall_id:
            lo, margin = boxed
            write(lo, (margin >= 0) & (margin < item.wall_m), item.wall_id, writable[1])
    return out, counts


# ---------------------------------------------------------------- frames, surfaces, scatterers


def tangents(points):
    """Unit tangents (M, 3) by central differences (one-sided at the ends)."""
    d = torch.empty_like(points)
    d[1:-1] = points[2:] - points[:-2]
    d[0] = points[1] - points[0]
    d[-1] = points[-1] - points[-2]
    return unit(d)


def parallel_frames(points):
    """Rotation-minimizing normals ``e1``, ``e2 = t x e1`` (M, 3) by parallel transport."""
    t = tangents(points)
    seed = torch.zeros(3, dtype=points.dtype, device=points.device)
    seed[int(t[0].abs().argmin())] = 1.0
    e1 = unit(seed - (seed @ t[0]) * t[0])
    rows = [e1]
    for i in range(1, len(t)):  # build-time loop over reference samples
        e1 = unit(e1 - (e1 @ t[i]) * t[i])
        rows.append(e1)
    e1 = torch.stack(rows)
    return t, e1, torch.cross(t, e1, dim=1)


def rotate_minimal(t_ref, t_new, w):
    """Apply to ``w`` (M, 3) the minimal rotation taking ``t_ref`` to ``t_new`` (unit, (M, 3))."""
    v = torch.cross(t_ref, t_new, dim=1)
    c = (t_ref * t_new).sum(1, keepdim=True)
    k = 1.0 / (1.0 + c).clamp(min=1e-9)
    vw = torch.cross(v, w, dim=1)
    return w + vw + torch.cross(v, vw, dim=1) * k


def tube_surface(centres, e1, e2, radius, ring_points):
    """Vertices ``(M * n, 3)`` and outward triangles ``(2 (M - 1) n, 3)`` of a tube of
    ``radius`` (M,) on the given frames; vertex ``i * n + j`` is ring ``i``, angle ``j``."""
    n = ring_points
    theta = torch.arange(n, device=centres.device, dtype=centres.dtype) * (2 * math.pi / n)
    ring = (
        torch.cos(theta)[None, :, None] * e1[:, None]
        + torch.sin(theta)[None, :, None] * e2[:, None]
    )
    vertices = (centres[:, None] + radius[:, None, None] * ring).reshape(-1, 3)
    i = torch.arange(len(centres) - 1, device=centres.device)[:, None]
    j = torch.arange(n, device=centres.device)[None]
    a = i * n + j
    b = i * n + (j + 1) % n
    c = (i + 1) * n + j
    d = (i + 1) * n + (j + 1) % n
    triangles = torch.cat(
        [torch.stack([a, b, c], -1).reshape(-1, 3), torch.stack([b, d, c], -1).reshape(-1, 3)]
    )
    return vertices, triangles


@dataclass
class TubeScatterers:
    """Persistent points attached to dense samples of tubes (reference offsets, frame-rotated)."""

    tube: torch.Tensor  # (N,) int64 tube index
    sample: torch.Tensor  # (N,) int64 dense sample (segment start)
    fraction: torch.Tensor  # (N,) float64 position between the sample and the next
    offset: torch.Tensor  # (N, 3) float64 reference offset from the interpolated centerline
    part: torch.Tensor  # (N,) int32 part id
    counts: dict

    def positions(self, polylines, references):
        """``polylines[k]`` and ``references[k]`` are ``(centers, tangents)`` of tube ``k`` in the
        frame and in the reference; returns (N, 3) float64 positions."""
        out = torch.empty(len(self.tube), 3, dtype=torch.float64, device=self.tube.device)
        for k, (centres, tan_new) in enumerate(polylines):
            pick = torch.nonzero(self.tube == k).squeeze(1)
            if len(pick) == 0:
                continue
            i, f = self.sample[pick], self.fraction[pick][:, None]
            centre = centres[i] * (1 - f) + centres[i + 1] * f
            near = i + (f[:, 0] > 0.5).long()
            moved = rotate_minimal(references[k][near], tan_new[near], self.offset[pick])
            out[pick] = centre + moved
        return out


def sample_tube_scatterers(tubes, densities, seed, step_m, lumen_ids, wall_ids, wall_density=True):
    """Persistent scatterers in lumen (and wall) of every tube.

    ``densities`` is the number per mm^3. Counts per dense segment are Poisson with the mean of
    ``density x volume`` (volume of the frustum of the segment, lumen: pi r^2 l, wall:
    pi ((r + w)^2 - r^2) l), positions are uniform in the cross-section; samples with ``s < 0``
    (the overlap with the mesh stub) are not sampled. The generator lives on the tube device.
    """
    device = tubes[0].device
    generator = torch.Generator(device=device)
    generator.manual_seed(int(seed) * 1000 + 11)
    tube_ids, samples, fractions, offsets, part_ids = [], [], [], [], []
    counts = {}
    references = []
    for index, tube in enumerate(tubes):
        dense = tube.dense(step_m)
        centres, radius = tube.sample(tube.control_ref, dense)
        tan, e1, e2 = parallel_frames(centres)
        references.append(tan)
        length = (centres[1:] - centres[:-1]).norm(dim=1)
        r_mean = 0.5 * (radius[1:] + radius[:-1])
        live = dense.s[:-1] >= tube.live_from_s
        wall = tube.wall_m
        for kind, inner, outer, ident in (
            ("lumen", torch.zeros_like(r_mean), r_mean, lumen_ids[index]),
            ("wall", r_mean, r_mean + wall, wall_ids[index]),
        ):
            if kind == "wall" and not wall_density:
                continue
            volume = math.pi * (outer**2 - inner**2) * length
            mean = torch.where(live, densities * volume / MM3, torch.zeros_like(volume))
            n = torch.poisson(mean.float(), generator=generator).long()
            seg = torch.repeat_interleave(torch.arange(len(n), device=device), n)
            total = len(seg)
            if total == 0:
                continue
            u = torch.rand(total, 3, generator=generator, device=device, dtype=torch.float64)
            r_in, r_out = inner[seg], outer[seg]
            rho = torch.sqrt(r_in**2 + u[:, 0] * (r_out**2 - r_in**2))
            angle = 2 * math.pi * u[:, 1]
            offset = rho[:, None] * (
                torch.cos(angle)[:, None] * e1[seg] + torch.sin(angle)[:, None] * e2[seg]
            )
            tube_ids.append(torch.full((total,), index, dtype=torch.long, device=device))
            samples.append(seg)
            fractions.append(u[:, 2])
            offsets.append(offset)
            part_ids.append(torch.full((total,), ident, dtype=torch.int32, device=device))
            counts[ident] = counts.get(ident, 0) + total
    if not samples:
        empty = torch.zeros(0, dtype=torch.long, device=device)
        return TubeScatterers(
            empty,
            empty,
            empty.double(),
            torch.zeros(0, 3, dtype=torch.float64, device=device),
            empty.int(),
            counts,
        ), references
    result = TubeScatterers(
        torch.cat(tube_ids),
        torch.cat(samples),
        torch.cat(fractions),
        torch.cat(offsets),
        torch.cat(part_ids),
        counts,
    )
    return result, references


# ---------------------------------------------------------------- shared layer behavior


def digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


class TubeSceneLayer:
    """Common ``SceneLayer`` behavior of a set of tubes whose control points per frame come from
    ``controls(frame)`` (list of (K, 3) float64 tensors, one per tube, on the tube device).

    Subclasses set ``name``, ``part_names``, ``tubes``, ``spec`` (a JSON-able dict), ``node_count``
    (the mesh node count, which sizes the interface vertex arrays), ``plaque`` (tube name -> list
    of ``(s0, s1, thickness)``) and ``writable_lumen`` / ``writable_wall`` (tuples of part names
    whose voxels may be overwritten; ``"background"`` is id 0, ``"60"`` and ``"61"`` the surround).
    """

    epicardial_outside_role = None
    paint_step_m = 0.001
    interface_step_m = 0.0025
    ring_points = 12
    plaque: dict = {}  # noqa: RUF012 - read-only default, subclasses assign their own
    writable_lumen = ()
    writable_wall = ()

    def _ids(self, names):
        table = mesh_parts.part_ids()
        table["background"] = mesh_parts.BACKGROUND_ID
        return torch.tensor([table[n] for n in names], dtype=torch.int32, device=self.device)

    @property
    def device(self):
        return self.tubes[0].device

    def controls(self, frame):  # pragma: no cover - interface
        raise NotImplementedError

    def reference_controls(self):
        return [tube.control_ref for tube in self.tubes]

    margin_backend = "auto"

    def contains_material(self, points, frame, *, include_wall=False):
        """Exact bounded reference for the same sampled capsule union as painting.

        Broad boxes cull each tube before device-batched segment queries. This
        is a preparation/ownership query, not a differentiable visibility rule.
        """
        inside = torch.zeros(len(points), dtype=torch.bool, device=points.device)
        for tube, control in zip(self.tubes, self.controls(frame), strict=True):
            poly, radius = tube.sample(control, tube.dense(self.paint_step_m))
            radius = radius + (tube.wall_m if include_wall else 0)
            reach = radius.max()
            candidate = ((points >= poly.amin(0) - reach) & (points <= poly.amax(0) + reach)).all(
                1
            ) & ~inside
            rows = torch.nonzero(candidate).flatten()
            if len(rows):
                inside[rows] = margin_bruteforce(points[rows], poly, radius) < 0
        return inside

    def paint(self, part_id, grid, frame):
        ids = mesh_parts.part_ids()
        controls = self.controls(frame)
        items = []
        for tube, control in zip(self.tubes, controls, strict=True):
            poly, radius = tube.sample(control, tube.dense(self.paint_step_m))
            items.append(
                PaintItem(poly, radius, tube.wall_m, ids[tube.lumen_part], ids[tube.wall_part])
            )
            for s0, s1, thickness in self.plaque.get(tube.name, ()):
                s = tube.dense(self.paint_step_m).s
                keep = (s >= s0) & (s <= s1)
                if int(keep.sum()) >= 2:
                    items.append(
                        PaintItem(
                            poly[keep],
                            radius[keep],
                            tube.wall_m,
                            0,
                            0,
                            ids["scene:coronary_plaque"],
                            float(thickness),
                        )
                    )
        out, by_id = paint_tubes(
            part_id,
            grid,
            items,
            self._ids(self.writable_lumen),
            self._ids(self.writable_wall),
            self.device,
            margin_backend=self.margin_backend,
        )
        return out, {name: int(by_id.get(ids[name], 0)) for name in self.part_names}

    def scatterers(self, density_per_mm3, seed):
        from cardioforger.imaging.scene.layer import LayerScatterers

        if not density_per_mm3 > 0:
            raise ValueError("density_per_mm3 must be positive")
        ids = mesh_parts.part_ids()
        cloud, references = sample_tube_scatterers(
            self.tubes,
            density_per_mm3,
            seed,
            self.paint_step_m,
            [ids[t.lumen_part] for t in self.tubes],
            [ids[t.wall_part] for t in self.tubes],
        )
        inverse = {ids[name]: name for name in self.part_names}
        counts = {name: 0 for name in self.part_names}
        counts.update({inverse[k]: v for k, v in cloud.counts.items()})
        ref_tangents = references

        def move(frame):
            polys = []
            for tube, control in zip(self.tubes, self.controls(frame), strict=True):
                centres, _ = tube.sample(control, tube.dense(self.paint_step_m))
                polys.append((centres, tangents(centres)))
            return cloud.positions(polys, ref_tangents)

        return LayerScatterers(cloud.part, counts, int(seed), move)

    def _interface_reference(self):
        if getattr(self, "_iface_ref", None) is None:
            rows = []
            for tube in self.tubes:
                dense = tube.dense(self.interface_step_m)
                centres, _ = tube.sample(tube.control_ref, dense)
                rows.append(parallel_frames(centres))
            self._iface_ref = rows
        return self._iface_ref

    def interfaces(self, frame):
        """Lumen face (inner roles) and outer wall face (outer roles) of all tubes; vertex arrays
        have one row per mesh node (the ultrasound sampler addresses scene vertex blocks by node
        count), the tube vertices come first and the rest is zero."""
        from cardioforger.imaging.scene.layer import LayerInterface

        groups = {}
        references = self._interface_reference()
        for tube, control, (t_ref, e1_ref, _e2) in zip(
            self.tubes, self.controls(frame), references, strict=True
        ):
            dense = tube.dense(self.interface_step_m)
            centres, radius = tube.sample(control, dense)
            t_new = tangents(centres)
            e1 = rotate_minimal(t_ref, t_new, e1_ref)
            e2 = torch.cross(t_new, e1, dim=1)
            live = dense.s >= tube.live_from_s
            for face, roles, offset in (
                ("lumen", tube.inner_roles, 0.0),
                ("outer", tube.outer_roles, tube.wall_m),
            ):
                vertices, triangles = tube_surface(
                    centres[live], e1[live], e2[live], radius[live] + offset, self.ring_points
                )
                groups.setdefault((face, roles), []).append((vertices, triangles))
        out = []
        for (face, roles), pieces in groups.items():
            vertices = torch.cat([v for v, _ in pieces])
            shift = np.cumsum([0] + [len(v) for v, _ in pieces[:-1]])
            triangles = torch.cat([t + int(o) for (_, t), o in zip(pieces, shift, strict=True)])
            # A packet holds at most one row per mesh node; a tube set with more surface vertices
            # (a small mesh with long vessels) is split into runs of whole triangles, each with
            # the vertices it uses. The split depends on the topology only, so it is the same in
            # every frame.
            run = max(
                1, len(triangles) if len(vertices) <= self.node_count else self.node_count // 3
            )
            for number, start in enumerate(range(0, len(triangles), run)):
                tri = triangles[start : start + run]
                if len(vertices) > self.node_count:
                    used, tri = torch.unique(tri, return_inverse=True)
                    tri = tri.reshape(-1, 3)
                    part = vertices[used]
                else:
                    part = vertices
                padded = torch.zeros(self.node_count, 3, dtype=torch.float64, device=self.device)
                padded[: len(part)] = part
                suffix = "" if run >= len(triangles) else f":{number}"
                out.append(
                    LayerInterface(
                        f"{self.name}:{face}{suffix}",
                        padded,
                        tri,
                        *roles,
                        normal_first_to_second=True,
                    )
                )
        return out

    def tube_summary(self):
        rows = {}
        for tube in self.tubes:
            length = float((tube.control_ref[1:] - tube.control_ref[:-1]).norm(dim=1).sum())
            rows[tube.name] = {
                "lumen_part": tube.lumen_part,
                "controls": len(tube.control_ref),
                "length_m": length,
                "lumen_radius_m": [float(tube.radius[0]), float(tube.radius[-1])],
                "wall_m": tube.wall_m,
            }
        return rows
