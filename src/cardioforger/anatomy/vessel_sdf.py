"""Analytic signed distance of the vessel systems of a graph on the GPU.

A segment is a round cone: the distance of a point is its distance to the segment axis minus the
radius interpolated at the axis projection (exact for a cylinder or a sphere, within the cone
slope squared for a taper). Segments of one vessel are combined by a hard minimum (a bend has no
gap), the vessels of one system by a polynomial smooth minimum whose blend length is
``blend`` times the smaller local radius (a bifurcation has a fillet, no crease and no interior
wall). A uniform-grid segment index, built on the GPU, lists for every cell the segments within
``reach_mm`` of the cell, so the cost per point does not grow with the graph. Distances saturate
at ``reach_mm`` and points in cells without segments return it without any evaluation.
"""

from dataclasses import dataclass
from functools import cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import torch

from cardioforger.anatomy.device_constants import cupy_view, module_table
from cardioforger.anatomy.vessel_graph import (
    LUMEN_CODE,
    SYSTEMS,
    WALL_CODE,
    VesselGraph,
)

SOURCE = Path(__file__).with_suffix(".cu")
THREADS = 128
MAX_CELLS = 60_000_000
PAIR_CHUNK = 6_000_000
CAP_SLOPE = 4.0
MIN_LENGTH_MM = 1e-4


@cache
def _kernel(device_index):
    import cupy

    with cupy.cuda.Device(device_index):
        return cupy.RawKernel(SOURCE.read_text(), "vessel_sdf")


def segment_table(graph: VesselGraph):
    """Float64 per-segment arrays in query order (system, vessel, child node)."""
    seg = graph.segment_nodes
    par = graph.parent[seg]
    pos = graph.position_mm.astype(np.float64)
    same = graph.vessel[par] == graph.vessel[seg]
    rb = graph.radius_mm[seg].astype(np.float64)
    ra = np.where(same, graph.radius_mm[par], rb).astype(np.float64)
    wb = graph.wall_mm[seg].astype(np.float64)
    wa = np.where(same, graph.wall_mm[par], wb).astype(np.float64)
    a, b = pos[par], pos[seg]
    short = np.linalg.norm(b - a, axis=1) < MIN_LENGTH_MM
    ra, rb = np.where(short, np.maximum(ra, rb), ra), np.where(short, np.maximum(ra, rb), rb)
    wa, wb = np.where(short, np.maximum(wa, wb), wa), np.where(short, np.maximum(wa, wb), wb)
    system, vessel = graph.node_system[seg], graph.vessel[seg].astype(np.int32)
    o = np.lexsort((seg, vessel, system))
    return {
        "a": a[o],
        "b": b[o],
        "ra": ra[o],
        "rb": rb[o],
        "wa": wa[o],
        "wb": wb[o],
        "system": system[o].astype(np.int32),
        "vessel": vessel[o],
        "node": seg[o].astype(np.int32),
    }


@dataclass(frozen=True)
class SdfResult:
    """Per system s (channel order ``SYSTEMS``) at M points.

    distance: signed distance to the lumen surface, saturated at the reach (negative inside).
    wall_mm: wall thickness interpolated at the nearest segment (0 where nothing was evaluated).
    segment: child node index of the nearest segment, -1 where nothing was evaluated.
    """

    distance: torch.Tensor
    wall_mm: torch.Tensor
    segment: torch.Tensor

    def classify(self):
        return classify(self.distance, self.wall_mm)


LUMEN_GAP_MM = 0.6
"""Lumens of two systems never touch: a pulmonary vein (zero-thickness wall) gives way where its
lumen lies within this distance of another system's lumen, a caval vein likewise to the arteries
(about one voxel of the audit, 0.5 mm, so the voxel rasters keep a voxel of tissue between)."""
YIELDS_TO = {
    "pulmonary_vein": ("svc", "ivc", "aorta", "pulmonary_artery"),
    "svc": ("aorta", "pulmonary_artery"),
    "ivc": ("aorta", "pulmonary_artery"),
}


CIRCUIT = np.array([{"aorta": 0, "pulmonary_vein": 0}.get(s, 1) for s in SYSTEMS], np.int8)
"""The circuit of each system: left (the aorta, the pulmonary veins) or right (the pulmonary
artery, the cavae)."""
CIRCUIT_MARGIN_MM = 1.0
"""A lumen point within this distance of the lumen of a system of the other circuit is wall of its
own system (``separate_circuits``): the bloods of the two circuits are never painted face to face,
whatever the walls of the two systems (a vein has none). Two voxels of the 0.5 mm audit: a face
neighbour is 0.5 mm away, and the distance fields are not exact near the support of a body (the
pulmonary vein's field jumps from -0.5 mm to its reach within 0.5 mm there), so the margin is
probed by classifying at steps of 0.5 and 1.0 mm along the axes, not read from the distances. On a
raster coarser than 0.5 mm a face between the circuits can remain: a wall thinner than a voxel is
not resolved there."""
CIRCUIT_PROBES_MM = (0.5, CIRCUIT_MARGIN_MM)


def separate_circuits(classify_fn, points, code, system):
    """``(code, system)`` with the lumen points that lie within ``CIRCUIT_MARGIN_MM`` (probed at
    ``CIRCUIT_PROBES_MM`` along the axes, both ways) of a lumen of the other circuit made wall: the
    wall class of the system the point belongs to (``WALL_CODE``; the class a vein or a cava has
    too, though its wall band is zero). ``classify_fn(points) -> (code, system)`` is the
    classification that gave ``code``; the probes are classified by it, not by this rule."""
    lumen_codes = module_table("lumen_code", LUMEN_CODE, code.device)
    index = torch.nonzero(torch.isin(code, lumen_codes))[:, 0]
    if not len(index):
        return code, system
    circuit = module_table("circuit", CIRCUIT, code.device)
    own = circuit[system[index].long()]
    pinched = torch.zeros(len(index), dtype=torch.bool, device=code.device)
    base = points[index]
    for step in CIRCUIT_PROBES_MM:
        for axis in range(3):
            for sign in (-1.0, 1.0):
                probe = base.clone()
                probe[:, axis] += sign * step
                c, s = classify_fn(probe)
                there = torch.isin(c, lumen_codes) & (circuit[s.long().clamp(min=0)] != own)
                pinched |= there
    code, system = code.clone(), system.clone()
    wall = module_table("wall_code", WALL_CODE, code.device)
    hit = index[pinched]
    code[hit] = wall[system[hit].long()]
    return code, system


MUSCLE_ABOVE_MM = 1.2
"""A vein wall thicker than this is the atrial muscle sleeve (``vessel_tubes.MUSCLE_ABOVE_MM``)."""
MUSCLE_CODE = np.array(
    [{"pulmonary_vein": 1033, "svc": 1032, "ivc": 1032}.get(s, 0) for s in SYSTEMS], np.int32
)
"""Native atrial wall code (1033 left, 1032 right atrium) of the sleeve of each system's wall."""


def classify(distance, wall_mm):
    """Class code and system of every point from per-system distance and wall thickness.

    Walls are written after all lumens: wall where a distance lies between 0 and the local wall
    thickness (the lowest one wins), also where the point is in the lumen of another system, so
    that where two vessels overlap a wall always separates their bloods (the lumens are pinched,
    never joined: a point inside two lumens is wall too); lumen where a distance is negative and the
    point is in no wall (the lowest one wins); otherwise (0, -1). A vein lumen gives way
    (``YIELDS_TO``) within ``LUMEN_GAP_MM`` of the lumen of another system."""
    d = distance
    if d.shape[1] == len(SYSTEMS):
        d = d.clone()
        for a_name, others in YIELDS_TO.items():
            a = SYSTEMS.index(a_name)
            near = torch.zeros_like(d[:, a], dtype=torch.bool)
            for o in others:
                near |= distance[:, SYSTEMS.index(o)] < LUMEN_GAP_MM
            d[:, a] = torch.where((d[:, a] < 0) & near, torch.zeros_like(d[:, a]), d[:, a])
    lumen_d, lumen_s = torch.where(d < 0, d, torch.inf).min(1)
    in_wall = (d >= 0) & (d < wall_mm)
    wall_d, wall_s = torch.where(in_wall, d, torch.inf).min(1)
    is_wall = torch.isfinite(wall_d)
    # a point inside two lumens is wall, the wall of the system whose lumen is shallower there
    shared = (d < 0).sum(1) >= 2
    shallow_s = torch.where(d < 0, d, -torch.inf).max(1).indices
    wall_s = torch.where(is_wall, wall_s, shallow_s)
    is_wall = is_wall | shared
    is_lumen = torch.isfinite(lumen_d) & ~is_wall
    lumen_code = module_table("lumen_code", LUMEN_CODE, d.device)
    wall_code = module_table("wall_code", WALL_CODE, d.device)
    wall_c = wall_code[wall_s]
    if d.shape[1] == len(
        SYSTEMS
    ):  # the sleeve of atrial muscle of a vein: a wall thicker than a vein's
        muscle = module_table("muscle_code", MUSCLE_CODE, d.device)[wall_s]
        thick = wall_mm.gather(1, wall_s[:, None])[:, 0] > MUSCLE_ABOVE_MM
        wall_c = torch.where((muscle > 0) & thick, muscle, wall_c)
    code = torch.where(is_lumen, lumen_code[lumen_s], torch.where(is_wall, wall_c, 0)).to(
        torch.int32
    )
    system = torch.where(is_lumen, lumen_s, torch.where(is_wall, wall_s, -1)).to(torch.int8)
    return code, system


class GraphSDF:
    """Segment index of one graph on one CUDA device and the queries that use it."""

    def __init__(
        self, graph: VesselGraph, *, device="cuda:0", reach_mm=None, cell_mm=None, blend=0.5
    ):
        self.graph = graph
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("GraphSDF runs on a CUDA device")
        wall_max = float(graph.wall_mm.max()) if graph.n_nodes else 0.0
        self.reach_mm = float(reach_mm if reach_mm is not None else max(1.5 * wall_max, 1.0))
        self.cell_mm = float(cell_mm if cell_mm is not None else max(1.5 * self.reach_mm, 1.5))
        self.blend = float(blend)
        self.n_systems = len(SYSTEMS)
        self._build()

    # --------------------------------------------------------------------- index
    def _build(self):
        dev, cell, reach = self.device, self.cell_mm, self.reach_mm
        t = segment_table(self.graph)
        ns = len(t["node"])
        self.n_segments = ns
        self.grid = None
        rmax = np.maximum(t["ra"], t["rb"]) if ns else np.zeros(0)
        influence = reach + self.blend * rmax  # points closer than this can see the segment
        pad = rmax + influence
        if ns:
            lo = np.minimum(t["a"], t["b"]) - pad[:, None]
            hi = np.maximum(t["a"], t["b"]) + pad[:, None]
            origin = lo.min(0)
            dims = np.ceil((hi.max(0) - origin) / cell).astype(np.int64) + 1
            if int(np.prod(dims)) > MAX_CELLS:
                raise ValueError(f"segment index of {tuple(dims)} cells; increase cell_mm")
        else:
            origin, dims = np.zeros(3), np.ones(3, np.int64)
        origin = origin.astype(np.float32).astype(np.float64)
        self.origin, self.dims = origin, dims
        rel = lambda x: torch.as_tensor(x, dtype=torch.float32, device=dev)  # noqa: E731
        a4 = np.concatenate([t["a"] - origin, t["ra"][:, None]], 1) if ns else np.zeros((0, 4))
        b4 = np.concatenate([t["b"] - origin, t["rb"][:, None]], 1) if ns else np.zeros((0, 4))
        self.seg_a, self.seg_b = rel(a4).contiguous(), rel(b4).contiguous()
        self.seg_wall = rel(
            np.stack([t["wa"], t["wb"]], 1) if ns else np.zeros((0, 2))
        ).contiguous()
        meta = np.stack([t["system"], t["vessel"], t["node"], np.zeros(ns, np.int32)], 1)
        self.seg_meta = torch.as_tensor(meta, dtype=torch.int32, device=dev).contiguous()
        ncell = int(np.prod(dims))
        keys = []
        if ns:
            lo_c = np.clip(np.floor((lo - origin) / cell), 0, dims - 1).astype(np.int64)
            hi_c = np.clip(np.floor((hi - origin) / cell), 0, dims - 1).astype(np.int64)
            span = hi_c - lo_c + 1
            count = span.prod(1)
            cum = np.cumsum(count)
            bounds, start = [0], 0
            while start < ns:
                done = cum[start - 1] if start else 0
                start = max(int(np.searchsorted(cum, done + PAIR_CHUNK, side="right")), start + 1)
                bounds.append(min(start, ns))
                start = bounds[-1]
            lo_t = torch.as_tensor(lo_c, device=dev)
            span_t = torch.as_tensor(span, device=dev)
            infl_t = rel(influence)
            slope = np.minimum(
                np.abs(t["rb"] - t["ra"])
                / np.maximum(np.linalg.norm(t["b"] - t["a"], axis=1), MIN_LENGTH_MM),
                CAP_SLOPE,
            )
            lip_t = rel(1.0 + slope)
            half_diag = 0.5 * cell * np.sqrt(3.0)
            for s0, s1 in pairwise(bounds):
                c = span_t[s0:s1].prod(1)
                seg = torch.repeat_interleave(torch.arange(s0, s1, device=dev), c)
                first = torch.cumsum(c, 0) - c
                off = torch.arange(int(c.sum()), device=dev) - torch.repeat_interleave(first, c)
                sp = span_t[seg]
                cellxyz = lo_t[seg] + torch.stack(
                    [off // (sp[:, 1] * sp[:, 2]), (off // sp[:, 2]) % sp[:, 1], off % sp[:, 2]], 1
                )
                centre = (cellxyz.float() + 0.5) * cell
                d = self._capsule(centre, seg) - lip_t[seg] * half_diag
                keep = d <= infl_t[seg]
                cellxyz, seg = cellxyz[keep], seg[keep]
                lin = (cellxyz[:, 0] * int(dims[1]) + cellxyz[:, 1]) * int(dims[2]) + cellxyz[:, 2]
                keys.append(lin * ns + seg)
        if keys:
            key = torch.sort(torch.cat(keys))[0]
            self.entries = (key % ns).to(torch.int32).contiguous()
            counts = torch.bincount(key // ns, minlength=ncell)
        else:
            self.entries = torch.zeros(1, dtype=torch.int32, device=dev)
            counts = torch.zeros(ncell, dtype=torch.int64, device=dev)
        self.cell_start = torch.zeros(ncell + 1, dtype=torch.int32, device=dev)
        self.cell_start[1:] = torch.cumsum(counts, 0)

    def _capsule(self, p, seg):
        """Capsule distance of points ``p`` (index-relative coordinates) to segments ``seg``."""
        a, b = self.seg_a[seg], self.seg_b[seg]
        ab = b[:, :3] - a[:, :3]
        len2 = (ab * ab).sum(1)
        u = ((p - a[:, :3]) * ab).sum(1) / len2.clamp_min(1e-10)
        u = torch.where(len2 > 1e-10, u.clamp(0, 1), torch.zeros_like(u))
        r = a[:, 3] + u * (b[:, 3] - a[:, 3])
        return (p - a[:, :3] - u[:, None] * ab).norm(dim=1) - r

    # --------------------------------------------------------------------- query
    def distance(self, points) -> SdfResult:
        """Signed distance per system at ``points`` [M,3] (any float array; run in float32)."""
        import cupy

        pts = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        pts = pts.contiguous()
        m, s = len(pts), self.n_systems
        dist = torch.empty((m, s), dtype=torch.float32, device=self.device)
        wall = torch.empty_like(dist)
        seg = torch.empty((m, s), dtype=torch.int32, device=self.device)
        if m == 0:
            return SdfResult(dist, wall, seg)
        stream = torch.cuda.current_stream(self.device)
        nx, ny, nz = (int(v) for v in self.dims)
        with (
            cupy.cuda.Device(self.device.index),
            cupy.cuda.ExternalStream(stream.cuda_stream),
        ):
            run = _kernel(self.device.index)
            f32, i32 = np.float32, np.int32
            run(
                ((m + THREADS - 1) // THREADS,),
                (THREADS,),
                (
                    cupy.from_dlpack(pts),
                    i32(m),
                    cupy_view(self, "seg_a", self.seg_a),
                    cupy_view(self, "seg_b", self.seg_b),
                    cupy_view(self, "seg_wall", self.seg_wall),
                    cupy_view(self, "seg_meta", self.seg_meta),
                    cupy_view(self, "cell_start", self.cell_start),
                    cupy_view(self, "entries", self.entries),
                    f32(self.origin[0]),
                    f32(self.origin[1]),
                    f32(self.origin[2]),
                    f32(1.0 / self.cell_mm),
                    i32(nx),
                    i32(ny),
                    i32(nz),
                    f32(self.reach_mm),
                    f32(self.blend),
                    i32(s),
                    cupy.from_dlpack(dist),
                    cupy.from_dlpack(wall),
                    cupy.from_dlpack(seg),
                ),
            )
        return SdfResult(dist, wall, seg)

    def classify(self, points):
        """(class code int32 [M], system int8 [M]; 0 and -1 where nothing)."""
        r = self.distance(points)
        return classify(r.distance, r.wall_mm)

    def voxel_coverage(self, centres, spacing_mm, subsamples=4, chunk_points=8_000_000):
        """Lumen and wall volume fraction per system of voxels given by their centers."""
        return voxel_coverage(self, centres, spacing_mm, subsamples, chunk_points)


def voxel_coverage(sdf: GraphSDF, centres, spacing_mm, subsamples=4, chunk_points=8_000_000):
    """Fraction of each voxel (centers [M,3], edge ``spacing_mm`` scalar or [3]) in lumen and wall.

    Each voxel is sampled on ``subsamples``^3 regular points whose class follows ``classify``, so
    a point is lumen of its lowest-distance system and wall only outside every lumen. Returns
    (lumen [M,S], wall [M,S]) float32 fractions; the remainder of a voxel is neither."""
    dev = sdf.device
    centres = torch.as_tensor(centres, dtype=torch.float32, device=dev).reshape(-1, 3)
    h = torch.as_tensor(spacing_mm, dtype=torch.float32, device=dev).expand(3)
    n, s = subsamples, sdf.n_systems
    k = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n - 0.5
    offsets = torch.stack(torch.meshgrid(k, k, k, indexing="ij"), -1).reshape(-1, 3) * h
    lumen = torch.zeros((len(centres), s), dtype=torch.float32, device=dev)
    wall = torch.zeros_like(lumen)
    step = max(chunk_points // len(offsets), 1)
    for i in range(0, len(centres), step):
        c = centres[i : i + step]
        pts = (c[:, None, :] + offsets[None]).reshape(-1, 3)
        code, system = sdf.classify(pts)
        slot = torch.where(
            code == 0,
            2 * s,
            system.long() * 2 + (~torch.isin(code, torch.as_tensor(LUMEN_CODE, device=dev))).long(),
        )
        counts = torch.zeros((len(c), 2 * s + 1), dtype=torch.float32, device=dev)
        counts.scatter_add_(
            1, slot.reshape(len(c), -1), torch.ones((len(c), len(offsets)), device=dev)
        )
        lumen[i : i + step] = counts[:, 0 : 2 * s : 2] / len(offsets)
        wall[i : i + step] = counts[:, 1 : 2 * s : 2] / len(offsets)
    return lumen, wall
