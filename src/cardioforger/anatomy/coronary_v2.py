"""Pericoronary composition of the v2 recipe: lifted centerlines, fat margins, ostial connectors.

The coronary template routes every vessel directly on the epicardium (wall clearance about
0.2 mm). Real proximal and groove vessels lie inside the epicardial fat: fat continues between
the vessel and the myocardium (0.44 of the directions at 1.5 mm from the annotation, a fat run of
1.2 mm), while distal thin vessels lie nearly on the muscle. ``lift_network`` moves every
centerline point along the outward gradient of the distance to the heart by what its context
needs (``gap_mm``), smoothly along the vessel and identically at shared junctions. The fat around
a vessel is a smooth cuff whose radius beyond the wall (``margin_mm``) follows the measured fat
fraction by path position, calibre and local tissue; it joins the regional layer in
``pericardium_v2`` by a smooth union, so no film or sac wraps the vessel.

``ostium_connectors`` finds, in the reference raster of the native heart, the straight course
from the aortic root lumen through the root wall to the start of the first tube of the left and
right coronary; the scanner layer paints it over native label 40 only.
"""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.anatomy.vascular import Junction, VascularNetwork

OSTIUM_JUNCTIONS = {"left_main": "left_ostium", "rca.1": "right_ostium"}
CLEARANCE_MARGIN_MM = 0.3
"""Distance kept between the centreline of a tube and the native heart (the lumen paints over
fat, not over the heart; the centreline must be in fat)."""
CLEARANCE_STEP_M = 0.0005
"""Voxel size of the raster the clearance distance is taken from."""
TOLERANCE_MM = 0.1
"""Deficit below which the clearing stops (the reference passes and the screen finish it)."""
RELAX_MM = 4.0
"""Path length over which the clearing shift decays once a course is free again."""
OSTIUM_FREE_MM = 3.0
"""Path length from an ostium over which the centreline may stay in the root wall."""


def _smoothstep(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def is_takeoff(edge):
    """The declared ostial takeoff of a coronary: an arterial segment whose id contains "takeoff"
    (excluded from the geometry screens and not a tube of the coronary layer)."""
    return edge.kind == "coronary_artery" and "takeoff" in edge.id


TAKEOFF_DECLARATION = (
    "Declared ostial takeoff (new structure for generated trees whose registered roots are not on "
    "the aortic root wall; the default fit network has none): a two-point segment from the lumen "
    "section centre to the point where the tree leaves the exposed outer wall. It is exempt from "
    "the geometry screens only while every sample lies in the aortic lumen or root wall (label "
    "40), checked in the fit; the tree from its exit onward is screened unchanged. For owner "
    "review before any landing."
)
TAKEOFF_STEP_M = 1e-4
"""Sample spacing of the takeoff check."""
WALL_LABEL = 40
"""Native label of the aortic root wall."""


def takeoff_check(start, end, lumen_inside, wall_inside, step_m=TAKEOFF_STEP_M):
    """Sample the straight takeoff and classify every sample as lumen, wall or neither.

    ``lumen_inside`` and ``wall_inside`` map points [n, 3] to booleans. Returns the record (lengths
    in mm by class, ``outside_samples``); the last sample is the exit on the wall surface and
    counts as wall."""
    start, end = np.asarray(start, float), np.asarray(end, float)
    length = float(np.linalg.norm(end - start))
    count = max(2, int(np.ceil(length / step_m)) + 1)
    points = start + np.linspace(0, 1, count)[:, None] * (end - start)
    lumen = lumen_inside(points)
    wall = wall_inside(points) & ~lumen
    wall[-1] = True  # the exit is on the outer wall surface
    outside = ~(lumen | wall)
    step = length / (count - 1)
    return {
        "length_m": length,
        "samples": count,
        "lumen_mm": float(lumen.sum() * step * 1e3),
        "wall_mm": float(wall.sum() * step * 1e3),
        "outside_samples": int(outside.sum()),
        "outside_mm": float(outside.sum() * step * 1e3),
        "start_in_lumen": bool(lumen[0]),
    }


def check_takeoffs(takeoffs, parts, reference_nodes_m):
    """Record of ``takeoff_check`` for every declared takeoff, on the heart's reference geometry.

    The exempt segment must lie in the aortic lumen and the root wall (label 40): the exact
    membership of its samples in the closed lumen surface and in the wall cells. A segment with a
    sample in neither, or not starting in the lumen, is refused by name; nothing outside lumen and
    wall is ever exempt."""
    from cardioforger.anatomy.vascular_audit import (
        CellMembership,
        inside_closed_surface,
    )

    if not takeoffs:
        return {}
    x = np.asarray(reference_nodes_m, np.float64)
    cells, labels = parts.cells.cpu().numpy(), parts.labels.cpu().numpy()
    lumen = parts.native_arterial_lumens["aortic"]
    triangles = np.concatenate(
        [
            np.asarray(t.cpu() if hasattr(t, "cpu") else t, np.int64)
            for t in (lumen.proximal_triangles, lumen.distal_triangles, lumen.lateral_triangles)
        ]
    )
    wall = CellMembership(x, cells[labels == WALL_LABEL])
    out = {}
    for edge in takeoffs:
        check = takeoff_check(
            edge.points_m[0],
            edge.points_m[-1],
            lambda p: inside_closed_surface(p, x, triangles),
            wall.contains,
        )
        if check["outside_samples"] or not check["start_in_lumen"]:
            raise ValueError(
                f"Takeoff {edge.id} leaves the aortic lumen and root wall: {json.dumps(check)}"
            )
        out[edge.id] = check
    return out


def split_takeoffs(network):
    """``(tree network, takeoffs)``: the network without its ostial takeoff segments (and their
    upstream junctions), and those segments. A network without takeoffs is returned unchanged
    (the same object): the lift, clearing and checks run on the tree proper."""
    takeoffs = [e for e in network.segments.values() if is_takeoff(e)]
    if not takeoffs:
        return network, []
    segments = {k: e for k, e in network.segments.items() if not is_takeoff(e)}
    used = {e.upstream for e in segments.values()} | {e.downstream for e in segments.values()}
    junctions = {k: j for k, j in network.junctions.items() if k in used}
    return VascularNetwork(junctions, segments, dict(network.metadata)).validate(), takeoffs


def with_takeoffs(network, takeoffs, junctions):
    """``network`` with the takeoff segments added again (``junctions``: the template's, for the
    upstream ends). The takeoffs end at the tree's ostial junctions, which never move; with no
    takeoffs the same object is returned."""
    if not takeoffs:
        return network
    joined = dict(network.junctions)
    for edge in takeoffs:
        joined[edge.upstream] = junctions[edge.upstream]
        end = network.junctions[edge.downstream].position_m
        if np.linalg.norm(edge.points_m[-1] - end) > 1e-9:
            raise ValueError(f"The ostium of {edge.id} moved: the takeoff no longer meets the tree")
    segments = dict(network.segments)
    segments.update({e.id: e for e in takeoffs})
    return VascularNetwork(joined, segments, dict(network.metadata)).validate()


def junction_arcs_mm(network):
    """Arclength (mm) from the nearest ostium to every junction; trees follow flow direction."""
    downstream = {edge.downstream for edge in network.segments.values()}
    arcs = {j: 0.0 for j in network.junctions if j not in downstream}
    pending = list(network.segments.values())
    while pending:
        rest = []
        for edge in pending:
            if edge.upstream in arcs:
                arcs[edge.downstream] = arcs[edge.upstream] + edge.length_m * 1e3
            else:
                rest.append(edge)
        if len(rest) == len(pending):
            raise ValueError("Coronary network is not a rooted tree")
        pending = rest
    return arcs


def edge_arcs_mm(network):
    """Per segment: arclength (mm) from the ostium at every centerline point."""
    junction = junction_arcs_mm(network)
    out = {}
    for edge in network.segments.values():
        step = np.linalg.norm(np.diff(edge.points_m, axis=0), axis=1) * 1e3
        out[edge.id] = junction[edge.upstream] + np.r_[0.0, np.cumsum(step)]
    return out


def margin_noise(vessel, arc_mm, length_mm, amplitude):
    """Unit-variance smooth noise along the path, a deterministic function of the vessel name."""
    seed = int.from_bytes(hashlib.sha256(vessel.encode()).digest()[:8], "little")
    rng = np.random.default_rng(seed)
    phase = rng.uniform(0, 2 * np.pi, 3)
    wave = np.array([1.0, 0.61, 0.37]) * length_mm
    total = sum(np.cos(2 * np.pi * arc_mm / w + p) for w, p in zip(wave, phase, strict=True))
    return amplitude * total / np.sqrt(1.5)


class Context:
    """Local tissue around points (native metres): LV-myocardium weight from the nearest
    epicardial vertices."""

    def __init__(self, vertex_m, lv_weight):
        self.tree = cKDTree(vertex_m)
        self.lv_weight = np.asarray(lv_weight, float)

    def lv(self, points_m):
        _, nearest = self.tree.query(points_m)
        return self.lv_weight[nearest]


def gap_mm(rc, arc, radius, lv):
    """Wanted distance between the lumen edge and the myocardium (the vessel's fat bed)."""
    gaps = rc["gap_to_myocardium_mm"]
    w_calibre = _smoothstep((radius - rc["thin_lumen_radius_mm"]) / 0.4)
    w_path = 1 - _smoothstep((arc - rc["proximal_path_mm"]) / 30.0)
    gap = gaps["thin"] + (gaps["proximal"] - gaps["thin"]) * w_calibre * w_path
    return gap + (gaps["lv_myocardium"] - gap) * lv


def fat_fraction_target(rc, arc, radius, lv):
    """Fat fraction wanted around the vessel (the report's strata, blended smoothly)."""
    bands = rc["fat_fraction_by_path_mm"]
    edges = np.array(bands["edges"], float)
    centres = np.r_[edges[0] / 2, (edges[:-1] + edges[1:]) / 2, edges[-1] + 15.0]
    fraction = np.interp(arc, centres, bands["values"])
    fraction = fraction + (rc["fat_fraction_on_lv_myocardium"] - fraction) * lv
    w_calibre = _smoothstep((radius - rc["thin_lumen_radius_mm"]) / 0.4)
    return rc["fat_fraction_thin"] + (fraction - rc["fat_fraction_thin"]) * w_calibre


def margin_mm(rc, vessel, arc, radius, lv):
    """Fat reach beyond the vessel wall: proportional to the target fat fraction, modulated
    smoothly along the path so cross-sections differ as they do in real CT."""
    fraction = fat_fraction_target(rc, arc, radius, lv)
    noise = margin_noise(vessel, arc, rc["margin_noise_length_mm"], rc["margin_noise"])
    return np.maximum(
        rc["margin_min_mm"], rc["margin_mm_per_fat_fraction"] * fraction * np.exp(noise)
    )


class SurfaceHeight:
    """Signed distance (mm, positive outside) to the epicardial mesh and the outward unit
    normal of the closest feature, at native-metre points; the screen of ``audit_network`` uses
    exactly this distance. ``surface`` is a ``vascular_audit_gpu.GpuSurface`` (exact, CUDA)."""

    def __init__(self, surface):
        self.surface = surface

    def __call__(self, points_m):
        points_m = np.asarray(points_m)
        base, normal, distance = self.surface.query(points_m, feature_normals=True)
        outside = ((points_m - base) * normal).sum(1) >= 0
        return np.where(outside, distance, -distance) * 1e3, normal


REPAIR_PASSES = 12
"""Most extra passes of ``_repair_clearance``."""
REPAIR_MARGIN_MM = 0.05
"""Clearance the repair aims for beyond lumen plus wall (the screen's tolerance is 1 micrometre)."""
REPAIR_TOLERANCE_MM = 1e-3
"""The screen's wall-clearance tolerance (``audit_network``: -1e-6 m): no repair below it."""
REPAIR_SIGMA_MM = 1.0
"""Smoothing of the repair increment along the path (narrower than the lift's: it is local)."""


def _repair_clearance(network, points, total, arcs, height):
    """Extra passes for the points that the lift left closer to the epicardium than lumen plus
    wall (by more than the screen's tolerance). The lift is a smoothed fixed-point iteration whose
    three passes meet the wanted gap on the template routes; where the epicardial normal changes
    abruptly (a trunk squeezed between two roots) it can stop short of the screen. A repair pass
    moves only the violating points further along the outward normal by their deficit plus
    ``REPAIR_MARGIN_MM``, smoothed with ``REPAIR_SIGMA_MM``, ends of an edge (junctions) fixed.
    It does nothing when no point violates, so a lift that already passes is returned unchanged.
    Edits ``points`` and ``total`` in place; returns the record."""
    edges = list(network.segments.values())
    bounds = np.cumsum([0] + [len(points[e.id]) for e in edges])
    need = np.concatenate([(e.radius_m + e.wall_m) * 1e3 for e in edges])
    passes, added = 0, 0.0
    for _ in range(REPAIR_PASSES):
        every = np.concatenate([points[e.id] for e in edges])
        c, n = height(every)
        deficit = np.where(c < need - REPAIR_TOLERANCE_MM, need + REPAIR_MARGIN_MM - c, 0.0)
        if not deficit.any():
            break
        passes += 1
        for k, edge in enumerate(edges):
            d = deficit[bounds[k] : bounds[k + 1]]
            if not d.any():
                continue
            move = d[:, None] * n[bounds[k] : bounds[k + 1]] * 1e-3
            move = _smooth_components(move, arcs[edge.id], REPAIR_SIGMA_MM)
            move[0] = move[-1] = 0.0
            points[edge.id] = points[edge.id] + move
            total[edge.id] += move
            added = max(added, float(np.linalg.norm(move, axis=1).max()) * 1e3)
    return {"passes": passes, "max_increment_mm": added}


def repair_network(network, height):
    """``network`` with ``_repair_clearance`` applied (returned unchanged, the same object, when no
    point violates), and the record of the passes."""
    points = {e.id: np.array(e.points_m) for e in network.segments.values()}
    total = {e.id: np.zeros((len(e.points_m), 3)) for e in network.segments.values()}
    record = _repair_clearance(network, points, total, edge_arcs_mm(network), height)
    if not record["passes"]:
        return network, record
    segments = {e.id: replace(e, points_m=points[e.id]) for e in network.segments.values()}
    for vessel in {e.vessel for e in segments.values()}:
        start = 0.0
        for edge in sorted(
            (e for e in segments.values() if e.vessel == vessel), key=lambda e: e.start_m
        ):
            segments[edge.id] = edge = replace(edge, start_m=start)
            start += edge.length_m
    return VascularNetwork(
        dict(network.junctions), segments, dict(network.metadata)
    ).validate(), record


def lift_network(
    network, height, context, recipe, passes=3, field_sigma_mm=0.0, junction_blend_mm=0.0
):
    """New network with every centerline point lifted to its fat bed (native metres).

    ``height(points_m)`` is ``(distance mm, outward unit normals)`` to the epicardium. Returns
    ``(network, summary)``. Ostial junctions do not move; the lift at a junction is the same
    vector for every edge that ends there; two passes reach the wanted gap on bends.

    ``field_sigma_mm`` > 0 smooths each pass's lift vectors in SPACE (a Gaussian over every tree
    point within three sigma, whichever vessel it belongs to) before the smoothing along the
    vessel: neighboring vessels then move together instead of each along its own epicardial
    normal, which closes the gap between two vessels in a groove where the normals converge. It is
    the fallback of ``pericardium_v2_prepare.lift_and_screen``; 0 is the lift as it always was.
    ``junction_blend_mm`` > 0 lets the vector of a shared end point decay into that of the points
    beside it over that path length (the first chord of an edge otherwise jumps by the difference).
    """
    rc = recipe.coronary
    arcs = edge_arcs_mm(network)
    maximum = rc["max_lift_mm"]
    points = {e.id: np.array(e.points_m) for e in network.segments.values()}
    total = {e.id: np.zeros((len(e.points_m), 3)) for e in network.segments.values()}
    fixed = set()
    for _ in range(passes):
        cache = {}
        raw = {}
        edges = list(network.segments.values())
        # One batched query per pass: the closest-feature search dominates the cost.
        bounds = np.cumsum([0] + [len(points[e.id]) for e in edges])
        every = np.concatenate([points[e.id] for e in edges])
        all_c, all_n = height(every)
        all_lv = context.lv(every)
        for k, edge in enumerate(edges):
            points[edge.id]
            radius = edge.radius_m * 1e3
            c, n = all_c[bounds[k] : bounds[k + 1]], all_n[bounds[k] : bounds[k + 1]]
            lv = all_lv[bounds[k] : bounds[k + 1]]
            want = radius + edge.wall_m * 1e3 + gap_mm(rc, arcs[edge.id], radius, lv)
            delta = np.clip(want - c, 0, maximum)[:, None] * n * 1e-3
            raw[edge.id] = delta
            for end, junction in ((0, edge.upstream), (-1, edge.downstream)):
                key = tuple(np.round(edge.points_m[end], 9))
                cache.setdefault(key, delta[end].copy())
                if junction in OSTIUM_JUNCTIONS.values():
                    cache[key] = np.zeros(3)
                    fixed.add(key)
        spatial = _spatial_field(edges, points, raw, field_sigma_mm) if field_sigma_mm > 0 else {}

        smoothed = {}
        for edge in network.segments.values():
            smooth = _smooth_components(
                spatial.get(edge.id, raw[edge.id]), arcs[edge.id], rc["lift_smoothing_mm"]
            )
            # The lift grows smoothly from an ostial end, which does not move.
            ramp = rc["lift_smoothing_mm"]
            if edge.upstream in OSTIUM_JUNCTIONS.values():
                smooth = smooth * _smoothstep(arcs[edge.id] / ramp)[:, None]
            if edge.downstream in OSTIUM_JUNCTIONS.values():
                smooth = smooth * _smoothstep((arcs[edge.id][-1] - arcs[edge.id]) / ramp)[:, None]
            smoothed[edge.id] = smooth
        held = {}
        if junction_blend_mm > 0:
            # The vector of a shared end point is the mean of the smoothed vectors that the edges
            # ending there have ``junction_blend_mm`` along their path (an ostium keeps its zero),
            # and decays into each edge's own vector over that length: the raw vector of one edge at
            # the point (``cache``) differs from the smoothed vectors beside it by up to several mm,
            # which made the first chord of every edge a straight cut through the groove.
            ends_of = {}
            for edge in network.segments.values():
                for end in (0, -1):
                    key = tuple(np.round(edge.points_m[end], 9))
                    reach = np.abs(arcs[edge.id] - arcs[edge.id][end]) >= junction_blend_mm
                    if not reach.any():
                        index = len(reach) - 1 if end == 0 else 0  # a short edge: its far end
                    elif end == 0:
                        index = int(np.argmax(reach))
                    else:
                        index = len(reach) - 1 - int(np.argmax(reach[::-1]))
                    ends_of.setdefault(key, []).append(smoothed[edge.id][index])
            held = {key: np.mean(v, axis=0) for key, v in ends_of.items() if key not in fixed}
        for edge in network.segments.values():
            smooth = smoothed[edge.id]
            if junction_blend_mm > 0:
                for end in (0, -1):
                    key = tuple(np.round(edge.points_m[end], 9))
                    if key in held:
                        keep = 1 - _smoothstep(
                            np.abs(arcs[edge.id] - arcs[edge.id][end]) / junction_blend_mm
                        )
                        smooth = (1 - keep[:, None]) * smooth + keep[:, None] * held[key]
                        cache[key] = held[key]
            smooth[0] = cache[tuple(np.round(edge.points_m[0], 9))]
            smooth[-1] = cache[tuple(np.round(edge.points_m[-1], 9))]
            total[edge.id] += smooth
            points[edge.id] = points[edge.id] + smooth
    # Shared end points moved by the same total vector: re-impose it exactly.
    ends = {}
    for edge in network.segments.values():
        for end in (0, -1):
            key = tuple(np.round(edge.points_m[end], 9))
            ends.setdefault(key, total[edge.id][end])
    new_edges = {}
    for edge in network.segments.values():
        t = total[edge.id].copy()
        for end in (0, -1):
            t[end] = ends[tuple(np.round(edge.points_m[end], 9))]
        new_edges[edge.id] = replace(edge, points_m=edge.points_m + t)
        total[edge.id] = t
    for vessel in {e.vessel for e in new_edges.values()}:
        start = 0.0
        for edge in sorted(
            (e for e in new_edges.values() if e.vessel == vessel), key=lambda e: e.start_m
        ):
            new_edges[edge.id] = edge = replace(edge, start_m=start)
            start += edge.length_m
    junctions = {}
    for key, node in network.junctions.items():
        edge = next(e for e in new_edges.values() if key in (e.upstream, e.downstream))
        point = edge.points_m[0] if edge.upstream == key else edge.points_m[-1]
        junctions[key] = Junction(key, point, node.label, node.boundary)
    lifted = VascularNetwork(
        junctions,
        new_edges,
        {
            **network.metadata,
            "composition_v2": {
                "policy": "lifted into the epicardial fat bed (pericardium-composition-v2)",
                "recipe_sha256": recipe.sha256,
            },
        },
    ).validate()
    norm = np.concatenate([np.linalg.norm(v, axis=1) for v in total.values()]) * 1e3
    summary = {
        "lift_mm": {
            "mean": float(norm.mean()),
            "p95": float(np.percentile(norm, 95)),
            "max": float(norm.max()),
        },
        "points": len(norm),
        "fixed_junctions": len(fixed),
    }
    return lifted, summary


class NativeClearance:
    """Signed distance (mm, positive outside) to the union of the native heart's parts (every
    cavity, wall, myocardium, root lumen and leaflet of a frame's raster), and its gradient.

    ``occupied`` is a boolean raster of ``step_m`` voxels whose first voxel starts at
    ``origin_m`` (native metres). The distance is a 26-neighbor chamfer on the GPU (a few
    percent high along oblique directions) clipped at ``band_mm`` on either side."""

    def __init__(self, occupied, origin_m, step_m, band_mm=10.0, device="cuda:0", part_ids=None):
        import torch

        from cardioforger.anatomy.swept_envelope import _chamfer

        mm = step_m * 1e3
        steps = int(np.ceil(band_mm / mm)) + 1
        with torch.no_grad():
            inside = torch.as_tensor(np.ascontiguousarray(occupied), device=device)
            outside_d = _chamfer(inside, mm, steps)
            inside_d = _chamfer(~inside, mm, steps)
            sdf = torch.where(inside, -(inside_d - 0.5 * mm), outside_d - 0.5 * mm)
            self.sdf = sdf.clamp(-band_mm, band_mm).cpu().numpy()
        self.origin_m, self.step_m = np.asarray(origin_m, float), float(step_m)
        self.part_ids = part_ids

    @classmethod
    def from_raster(cls, raster, low_m, high_m, step_m=0.0005, exclude_ids=(), device="cuda:0"):
        """``exclude_ids``: part ids that are not the heart (the surround labels)."""
        ids, origin = raster(np.asarray(low_m), np.asarray(high_m), step_m)
        occupied = (ids > 0) & ~np.isin(ids, list(exclude_ids))
        return cls(occupied, origin, step_m, device=device, part_ids=ids)

    def part_at(self, points_m):
        """Native part id of the voxel of each point (0: none, or outside the raster)."""
        index = np.floor((np.asarray(points_m) - self.origin_m) / self.step_m).astype(int)
        shape = np.array(self.part_ids.shape)
        inside = ((index >= 0) & (index < shape)).all(1)
        out = np.zeros(len(index), int)
        out[inside] = self.part_ids[tuple(index[inside].T)]
        return out

    def _at(self, index):
        from scipy import ndimage

        return ndimage.map_coordinates(self.sdf, index, order=1, mode="nearest")

    def __call__(self, points_m):
        """``(distance mm, outward unit normal)`` at native-metre points; outside the raster the
        heart is not known: a large distance."""
        index = ((np.asarray(points_m) - self.origin_m) / self.step_m - 0.5).T
        inside = ((index >= 1) & (index <= np.array(self.sdf.shape)[:, None] - 2)).all(0)
        d = np.full(index.shape[1], 1e3)
        g = np.zeros((index.shape[1], 3))
        if inside.any():
            sub = index[:, inside]
            d[inside] = self._at(sub)
            for axis in range(3):
                step = np.zeros((3, 1))
                step[axis] = 1.0
                g[inside, axis] = self._at(sub + step) - self._at(sub - step)
        n = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        return d, n


def _tube_samples(layer, positions, step_m):
    """Per tube, the dense centerline at one frame: ``(points_m, fraction of its length)``."""
    frame = SimpleNamespace(positions_m=positions)
    out = []
    for tube, control in zip(layer.tubes, layer.controls(frame), strict=True):
        dense = tube.dense(step_m)
        points, _ = tube.sample(control, dense)
        s = dense.s.cpu().numpy()
        out.append((points.cpu().numpy(), s / s[-1]))
    return out


WINDOW_ARC_MM = 80.0
"""The clearing watches the tubes within this path length of the ostia (where the course meets the
root and the grooves); the raster of the heart is taken only around them."""


def proximal_box(layer, frames, step_m=0.002, arc_mm=WINDOW_ARC_MM):
    """Bounding box (native metres) of the tube samples within ``arc_mm`` of an ostium at any
    of ``frames``."""
    network = layer.network
    arcs = junction_arcs_mm(network)
    low, high = np.full(3, np.inf), np.full(3, -np.inf)
    for frame in frames:
        samples = _tube_samples(layer, frame, step_m)
        for edge, (points, fraction) in zip(network.segments.values(), samples, strict=True):
            keep = arcs[edge.upstream] + fraction * edge.length_m * 1e3 <= arc_mm
            if keep.any():
                low = np.minimum(low, points[keep].min(0))
                high = np.maximum(high, points[keep].max(0))
    return low, high


def clear_native(network, build_layer, frames, clearances, height, rounds=7, inner=5, step_m=0.001):
    """New network whose tubes keep clear of the native heart at every frame, and a summary.

    The template runs on a CT heart's epicardium; the tubes of the layer built from it move by
    their own attachments, which differ from the local motion of the native nodes by a few
    millimetres. So the clearance is measured on the tubes as they are at each frame: where a
    tube centerline sample is closer than ``CLEARANCE_MARGIN_MM`` to the native heart (every
    part: root lumen and wall, cavities, myocardium, leaflets), the network is moved by the
    deficit along the outward normal of the worst frame, smoothed along the vessel, equal at
    shared junctions, zero at the ostia (the ostial edges are free over ``OSTIUM_FREE_MM`` past
    the point where they leave the root, where the connector opens it). The tubes follow a
    network shift like a translation, so the moves of one round are made on the sampled tubes
    of its layer and the layer is rebuilt once per round to correct that.

    ``build_layer(network)`` returns the ``CoronaryTreeLayer`` of a network; ``frames`` are node
    positions and ``clearances`` the matching ``NativeClearance`` fields."""
    history = []
    for _round in range(rounds):
        margin = CLEARANCE_MARGIN_MM
        layer = build_layer(network)
        per_frame = [_tube_samples(layer, f, step_m) for f in frames]
        edges = list(network.segments.values())
        base = {e.id: np.asarray(e.points_m) for e in edges}
        free = {}
        for k, edge in enumerate(edges):
            if edge.upstream in OSTIUM_JUNCTIONS.values():
                fraction = per_frame[0][k][1]
                inside = clearances[0](per_frame[0][k][0])[0] < 0
                exit_ = _first_exit(inside)
                if exit_ >= len(fraction):
                    raise OstialEdgeNeverExits(
                        f"the ostial segment {edge.id} stays inside the native heart over its "
                        f"{len(fraction)} samples ({edge.length_m * 1e3:.1f} mm): it has no first "
                        "exit"
                    )
                free[edge.id] = fraction[exit_] * edge.length_m * 1e3 + OSTIUM_FREE_MM
        before = len(history)
        for _inner in range(inner):
            raw, worst, pending = {}, 0.0, []
            for k, edge in enumerate(network.segments.values()):
                pts = np.asarray(edge.points_m)
                plen = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
                frac_pts = plen / plen[-1]
                moved = pts - base[edge.id]
                deficit, normal = None, None
                for clearance, samples in zip(clearances, per_frame, strict=True):
                    points, fraction = samples[k]
                    offset = np.stack(
                        [np.interp(fraction, frac_pts, moved[:, c]) for c in range(3)], 1
                    )
                    d, n = clearance(points + offset)
                    lack = margin - d
                    if deficit is None:
                        deficit, normal = lack, n
                    else:
                        pick = lack > deficit
                        deficit = np.where(pick, lack, deficit)
                        normal = np.where(pick[:, None], n, normal)
                arc_mm = fraction * edge.length_m * 1e3
                if edge.id in free:
                    deficit = np.where(arc_mm <= free[edge.id], np.minimum(deficit, 0.0), deficit)
                worst = max(worst, float(deficit.max()))
                vector = np.clip(deficit + 0.05, 0, None)[:, None] * (deficit > 0)[:, None]
                vector = _smooth_samples(vector * normal, arc_mm, 1.0) * 1e-3
                shift = np.stack([np.interp(frac_pts, fraction, vector[:, c]) for c in range(3)], 1)
                pending.append((edge, pts, shift))
            for (edge, _pts, shift), (lack, n) in zip(
                pending, _reference_lacks(pending, height), strict=True
            ):
                worst = max(worst, float(lack.max()))
                raw[edge.id] = shift + lack[:, None] * n * 1e-3
            history.append(worst)
            if worst <= TOLERANCE_MM or (len(history) - before >= 3 and history[-3] - worst < 0.05):
                break
            network = _apply_shift(network, raw)
        if history[before] <= TOLERANCE_MM:  # the true layer met the clearance at round start
            break
    # the geometry screen has the last word: a few passes of the reference clearance alone
    final = []
    for _ in range(10):
        edges = list(network.segments.values())
        items = [(e, np.asarray(e.points_m), np.zeros_like(e.points_m)) for e in edges]
        raw = {}
        worst = 0.0
        for (edge, _pts, _zero), (lack, n) in zip(
            items, _reference_lacks(items, height, 0.2), strict=True
        ):
            worst = max(worst, float(lack.max()))
            raw[edge.id] = lack[:, None] * n * 1e-3
        final.append(worst)
        if worst <= 0.02:
            break
        network = _apply_shift(network, raw)
    return network, {
        "rounds_iterations": len(history),
        "worst_deficit_mm_by_iteration": history,
        "reference_passes_worst_mm": final,
        "final_measurement": final_measurement(build_layer(network), frames, clearances),
    }


def final_measurement(layer, frames, clearances, step_m=0.0005):
    """The clearing's result as the readback sees it: the tubes of ``layer`` (the true layer of
    the returned network) at every frame, sampled every ``step_m`` (0.5 mm, the readback's), against
    the native heart. ``worst`` is the least centerline clearance beyond the ostial free length
    with its segment, frame and arc; ``deficit_mm`` is ``CLEARANCE_MARGIN_MM`` less that
    clearance (0 where the margin is met) and ``samples_inside_native`` the number of samples
    with a negative clearance, which the readback gate refuses. The deficits the clearing
    reports in ``worst_deficit_mm_by_iteration`` are measured on its predicted layers, at 1 mm,
    and can be smaller than this."""
    edges = list(layer.network.segments.values())
    per_frame = [_tube_samples(layer, f, step_m) for f in frames]
    worst, inside = None, 0
    for k, edge in enumerate(edges):
        arc_mm = per_frame[0][k][1] * edge.length_m * 1e3
        measured = [
            clearance(samples[k][0])[0]
            for clearance, samples in zip(clearances, per_frame, strict=True)
        ]
        free = 0.0
        if edge.upstream in OSTIUM_JUNCTIONS.values():
            exit_ = _first_exit(measured[0] < 0)
            free = float(arc_mm[min(exit_, len(arc_mm) - 1)]) + OSTIUM_FREE_MM
        for frame, d in enumerate(measured):
            known = (d < 999.0) & (arc_mm > free)
            inside += int((known & (d < 0)).sum())
            if known.any():
                i = int(np.flatnonzero(known)[d[known].argmin()])
                if worst is None or d[i] < worst["clearance_mm"]:
                    worst = {
                        "segment": edge.id,
                        "frame": frame,
                        "arc_mm": float(arc_mm[i]),
                        "clearance_mm": float(d[i]),
                    }
    worst = worst or {"segment": None, "frame": None, "arc_mm": None, "clearance_mm": None}
    least = worst["clearance_mm"]
    return {
        **worst,
        "deficit_mm": 0.0 if least is None else max(CLEARANCE_MARGIN_MM - least, 0.0),
        "samples_inside_native": inside,
        "step_mm": step_m * 1e3,
    }


def _reference_lacks(items, height, buffer_mm=0.05):
    """Per edge, the deficit (mm) of lumen and wall against the epicardium of the template frame
    (what the geometry screen demands) after a shift, and the outward normal there.

    ``items`` are ``(edge, points_m, shift_m)``. The deficit is read on a 0.5 mm resampling in
    one query for all edges, and the largest one in a point's neighborhood wins."""
    fine_parts = []
    for edge, pts, shift in items:
        wanted = (
            np.broadcast_to(np.asarray(edge.radius_m, float), (len(pts),))
            + np.broadcast_to(np.asarray(edge.wall_m, float), (len(pts),))
        ) * 1e3 + buffer_mm
        plen = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        fine_len = np.arange(0.0, plen[-1] + 5e-4, 5e-4)
        moved = pts + shift
        fine = np.stack([np.interp(fine_len, plen, moved[:, k]) for k in range(3)], 1)
        fine_parts.append((fine_len, plen, np.interp(fine_len, plen, wanted), fine))
    c, n = height(np.concatenate([f[3] for f in fine_parts]))
    out, start = [], 0
    for fine_len, plen, wanted, _fine in fine_parts:
        stop = start + len(fine_len)
        lack_fine = np.clip(wanted - c[start:stop], 0.0, None)
        normal_fine = n[start:stop]
        start = stop
        owner = np.abs(fine_len[:, None] - plen[None, :]).argmin(1)
        lack, normal = np.zeros(len(plen)), np.zeros((len(plen), 3))
        for j in np.argsort(lack_fine):
            lack[owner[j]], normal[owner[j]] = lack_fine[j], normal_fine[j]
        out.append((lack, normal))
    return out


def _first_exit(inside, run=4):
    """Index of the first sample after the tube has left the heart for ``run`` samples in a row."""
    seen = False
    out = 0
    for k, flag in enumerate(inside):
        if flag:
            seen, out = True, k
        elif seen and not inside[k : k + run].any():
            return out + 1
    return out + 1 if seen else 0


def _smooth_samples(v, arc_mm, sigma_mm):
    """Gaussian smoothing along the path that never lowers the peak (max-filtered first)."""
    if len(v) < 3:
        return v
    w = np.exp(-0.5 * ((arc_mm[:, None] - arc_mm[None, :]) / sigma_mm) ** 2)
    mag = np.linalg.norm(v, axis=1)
    reach = (w * mag[None, :]).max(1)  # the deficit at a sample also lifts its neighbors
    out = (w / w.sum(1, keepdims=True)) @ v
    norm = np.linalg.norm(out, axis=1)
    scale = np.where(norm > 1e-12, reach / np.maximum(norm, 1e-12), 0.0)
    return out * np.minimum(scale, 4.0)[:, None]


def _apply_shift(network, shifts):
    """Network moved by per-point shifts; shared junctions take the mean of their edges' end
    shifts (blended into each edge over 3 mm), ostial junctions do not move."""
    ends = {}
    for edge in network.segments.values():
        ends.setdefault(edge.upstream, []).append(shifts[edge.id][0])
        ends.setdefault(edge.downstream, []).append(shifts[edge.id][-1])
    target = {
        j: (np.zeros(3) if j in OSTIUM_JUNCTIONS.values() else np.mean(v, axis=0))
        for j, v in ends.items()
    }
    segments = {}
    for edge in network.segments.values():
        pts = np.asarray(edge.points_m)
        arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))] * 1e3
        s = shifts[edge.id].copy()
        w0 = 1 - _smoothstep(arc / 3.0)
        w1 = 1 - _smoothstep((arc[-1] - arc) / 3.0)
        s += (target[edge.upstream] - s[0])[None] * w0[:, None]
        s += (target[edge.downstream] - s[-1])[None] * w1[:, None]
        s[0], s[-1] = target[edge.upstream], target[edge.downstream]
        segments[edge.id] = replace(edge, points_m=pts + s)
    for vessel in {e.vessel for e in segments.values()}:
        start = 0.0
        for edge in sorted(
            (e for e in segments.values() if e.vessel == vessel), key=lambda e: e.start_m
        ):
            segments[edge.id] = edge = replace(edge, start_m=start)
            start += edge.length_m
    junctions = {}
    for key, node in network.junctions.items():
        edge = next(e for e in segments.values() if key in (e.upstream, e.downstream))
        point = edge.points_m[0] if edge.upstream == key else edge.points_m[-1]
        junctions[key] = Junction(key, point, node.label, node.boundary)
    return VascularNetwork(junctions, segments, dict(network.metadata)).validate()


def _spatial_field(edges, points, raw, sigma_mm):
    """The lift vectors of every tree point smoothed in space (Gaussian of ``sigma_mm``, cut at
    three sigma), per edge: ``{edge id: [n, 3]}``."""
    every = np.concatenate([points[e.id] for e in edges])
    vectors = np.concatenate([raw[e.id] for e in edges])
    tree = cKDTree(every)
    sigma = sigma_mm * 1e-3
    out, start = {}, 0
    for edge in edges:
        stop = start + len(points[edge.id])
        smoothed = np.zeros((stop - start, 3))
        for i, near in enumerate(tree.query_ball_point(every[start:stop], 3 * sigma)):
            weight = np.exp(
                -0.5 * (np.linalg.norm(every[near] - every[start + i], axis=1) / sigma) ** 2
            )
            smoothed[i] = weight @ vectors[near] / weight.sum()
        out[edge.id] = smoothed
        start = stop
    return out


def _smooth_components(delta, arc, sigma_mm):
    """Gaussian smoothing of the lift vector along the path (ends held). Smoothing the vector
    rather than its magnitude keeps the path from zig-zagging where the nearest epicardial
    feature, and so the normal, changes abruptly."""
    if len(delta) < 3 or sigma_mm <= 0:
        return delta.copy()
    w = np.exp(-0.5 * ((arc[:, None] - arc[None, :]) / sigma_mm) ** 2)
    w /= w.sum(1, keepdims=True)
    out = w @ delta
    out[0], out[-1] = delta[0], delta[-1]
    return out


def tree_arrays(layer, frame_positions, to_volume, step_m=0.0005):
    """Dense centerline of the tree at one frame: native-metre points, volume-mm points, lumen
    radius, wall (mm), arclength from the ostium (mm) and the vessel name of every sample."""
    network = layer.network
    arcs = junction_arcs_mm(network)
    controls = layer.controls(frame_positions)
    native, points, radius, wall, arc, name = [], [], [], [], [], []
    for tube, control, edge in zip(layer.tubes, controls, layer.edges, strict=True):
        dense = tube.dense(step_m)
        p, r = tube.sample(control, dense)
        native.append(p.cpu().numpy())
        points.append(to_volume(native[-1]))
        radius.append(r.cpu().numpy() * 1e3)
        wall.append(np.full(len(r), tube.wall_m * 1e3))
        arc.append(arcs[edge.upstream] + dense.s.cpu().numpy() * 1e3)
        name.append(np.full(len(r), edge.vessel))
    return (
        np.concatenate(native),
        np.concatenate(points),
        np.concatenate(radius),
        np.concatenate(wall),
        np.concatenate(arc),
        np.concatenate(name),
    )


def cuff_samples(
    native,
    points,
    radius,
    wall,
    arc,
    name,
    context,
    recipe,
    height=None,
    to_volume=None,
    margin_scale=1.0,
):
    """Swelling around the vessels: sphere centers (volume mm) and radii (mm).

    Along the vessel: lumen + wall + the fat margin (at least ``margin_min_mm``, so fat covers
    the outer side of the wall; the excess over the floor is scaled by ``margin_scale``).
    Toward the heart: where the vessel was lifted off the
    myocardium (``gap_mm``), a bridge of spheres of the vessel's own width (lumen + wall plus
    the minimum margin) fills the gap down to the epicardium, so no film or sac separates a
    vessel from the heart or from its fat.
    """
    rc = recipe.coronary
    lv = context.lv(native)
    margin = np.zeros(len(points))
    for vessel in np.unique(name):
        m = name == vessel
        margin[m] = margin_mm(rc, vessel, arc[m], radius[m], lv[m])
    # a smaller fat budget thins the margin beyond its floor (the bridge keeps the vessel's width)
    margin = rc["margin_min_mm"] + margin_scale * (margin - rc["margin_min_mm"])
    centres, radii = [points[::2]], [(radius + wall + margin)[::2]]
    if height is not None and rc["bridge"]["step_mm"] > 0:
        stride = max(1, round(rc["bridge"]["stride_mm"] * 1e-3 / 0.0005))
        keep = np.arange(0, len(points), stride)
        distance, normal = height(native[keep])
        width = radius[keep] + wall[keep] + rc["margin_min_mm"] + rc["bridge"]["extra_radius_mm"]
        depth = distance - 0.5 * radius[keep]  # reaches into the wall, under the lumen center
        for t in np.arange(rc["bridge"]["step_mm"], depth.max() + 1e-9, rc["bridge"]["step_mm"]):
            on = depth >= t
            if not on.any():
                break
            down = native[keep][on] - normal[on] * t * 1e-3
            centres.append(to_volume(down))
            radii.append(width[on])
    return np.concatenate(centres), np.concatenate(radii)


class OstialEdgeNeverExits(ValueError):
    """The ostial segment of a tree stays inside the native heart over all its samples: it has no
    first exit, so the opening of its ostium (the exit plus ``OSTIUM_FREE_MM``) is undefined and the
    tree is not one that opens into the root and then runs clear of it."""


class ClearanceNotMeasured(ValueError):
    """A tree has no sample beyond its ostial opening with a known clearance: "0 samples inside the
    native heart" would be an absence of measurement, not a pass."""


def tree_checks(layer, frames, clearances, ostia, step_m=0.0005, detail=None):
    """Per coronary tree (one per ostium): is it one connected lumen that opens into the root and
    then runs clear of the native heart at every frame?

    A tree is the set of segments reached from its ostial junction. Reported per tree: the
    segments and connected components (1), the open cross-section of its ostium (the connector's
    ``pi r^2``), the path length of the ostial opening (from the start to the first exit of the
    root at the source ``frames[0]`` plus ``OSTIUM_FREE_MM``), and, beyond that opening and the
    worst of the frames, the centerline length inside any native part (the root lumen and wall,
    cavities, myocardium, leaflets), the number of samples inside, and the least clearance.
    ``clearances`` are the ``NativeClearance`` of the frames, valid around the proximal tubes
    (``WINDOW_ARC_MM``); samples elsewhere have no value there and are not counted.

    ``detail``, a list, receives one record per counted sample (tree, frame, segment, path
    length along the segment in mm, clearance in mm, the native part id of its voxel and its
    point); it changes nothing in the report."""
    network = layer.network
    edges = list(network.segments.values())
    per_frame = [_tube_samples(layer, f, step_m) for f in frames]
    free = {}
    for k, edge in enumerate(edges):
        if edge.upstream in OSTIUM_JUNCTIONS.values():
            points, fraction = per_frame[0][k]
            exit_ = _first_exit(clearances[0](points)[0] < 0)
            if exit_ >= len(fraction):  # inside at the last sample: no first exit within the edge
                raise OstialEdgeNeverExits(
                    f"the ostial segment {edge.id} stays inside the native heart over its "
                    f"{len(fraction)} samples ({edge.length_m * 1e3:.1f} mm): it has no first exit"
                )
            free[edge.id] = fraction[exit_] * edge.length_m * 1e3 + OSTIUM_FREE_MM
    report = {}
    for entry in ostia:
        root = next(e for e in edges if e.id == entry["segment"])
        members, frontier = {root.id}, {root.downstream}
        while frontier:
            nxt = {e.downstream for e in edges if e.upstream in frontier and e.id not in members}
            members |= {e.id for e in edges if e.upstream in frontier}
            frontier = nxt
        # components of the member segments joined at junctions
        parent = {e.id: e.id for e in edges if e.id in members}

        def find(x, parent=parent):
            while parent[x] != x:
                x = parent[x]
            return x

        for a in edges:
            for b in edges:
                if a.id in members and b.id in members and a.downstream == b.upstream:
                    parent[find(a.id)] = find(b.id)
        inside_mm, inside_n, clearance, measured = 0.0, 0, np.inf, 0
        for frame_index, (samples, clear) in enumerate(zip(per_frame, clearances, strict=True)):
            frame_mm, frame_n = 0.0, 0
            for k, edge in enumerate(edges):
                if edge.id not in members:
                    continue
                points, fraction = samples[k]
                d = clear(points)[0]
                arc = fraction * edge.length_m * 1e3
                known = d < 999.0
                beyond = known & (arc > free.get(edge.id, -1.0))
                measured += int(beyond.sum())
                clearance = min(clearance, float(d[beyond].min()) if beyond.any() else np.inf)
                bad = beyond & (d < 0.0)
                if detail is not None and bad.any():
                    where = np.flatnonzero(bad)
                    parts = clear.part_at(points[where]) if clear.part_ids is not None else None
                    detail.extend(
                        {
                            "tree": entry["segment"],
                            "frame": frame_index,
                            "segment": edge.id,
                            "arc_mm": float(arc[j]),
                            "clearance_mm": float(d[j]),
                            "part_id": None if parts is None else int(parts[i]),
                            "point_m": points[j].tolist(),
                        }
                        for i, j in enumerate(where)
                    )
                frame_n += int(bad.sum())
                frame_mm += float(bad.sum()) * step_m * 1e3
            inside_mm, inside_n = max(inside_mm, frame_mm), max(inside_n, frame_n)
        if not measured:  # nothing beyond the opening was inside the clearance fields: unknown
            raise ClearanceNotMeasured(
                f"tree {entry['segment']}: no centreline sample beyond its ostial opening lies in "
                "a clearance field of any frame, so its distance from the native heart is unknown"
            )
        report[entry["segment"]] = {
            "segments": sorted(members),
            "connected_components": len({find(m) for m in members}),
            "ostium_open_area_mm2": float(np.pi * (entry["radius_m"] * 1e3) ** 2),
            "ostium_opening_length_mm": float(free[entry["segment"]]),
            "length_inside_native_beyond_ostium_mm": inside_mm,
            "samples_inside_native_beyond_ostium": inside_n,
            "min_clearance_beyond_ostium_mm": None if np.isinf(clearance) else float(clearance),
        }
    return report


def _takeoff_entry(edge, takeoff, rc):
    """Connector entry of a declared takeoff: its own course (lumen section center to the point
    where the tree leaves the wall), opening the wall."""
    return {
        "segment": edge.id,
        "points_m": np.asarray(takeoff.points_m).tolist(),
        "radius_m": float(takeoff.radius_m[0]) * rc["radius_scale"],
        "wall_m": float(takeoff.wall_m),
        "opens": "aortic_root_wall",
        "last_root_sample": 0,
    }


def ostium_connectors(layer, frame, raster, recipe, root_ids, step_m=0.00025, takeoffs=()):
    """Connector points (native metres, reference) per ostial segment.

    At ``frame`` (the saved source frame) the first dense samples of the root tubes run through
    the aortic root lumen and the root wall (native label 40) before they leave the root. The
    connector is the reference course of those samples up to ``exit_margin_mm`` past the last
    root sample, extended ``extension_mm`` backwards along the start tangent, so the opening
    reaches the lumen from the wall side. ``raster(low_m, high_m, step_m)`` returns the native
    part ids of ``frame`` as ``(ids, origin_m)``; ``root_ids`` are the lumen and wall part ids.

    A tree that leaves the wall at its own start (a coronary the template joins to the root by a
    declared takeoff; ``takeoffs``: the segments ending at its ostial junction) is opened along
    that takeoff instead: its course is the connector, which ``check_takeoffs`` has shown to lie in
    the lumen and the wall.
    """
    rc = recipe.coronary["ostium"]
    controls = layer.controls(frame)
    entries = []
    by_end = {e.downstream: e for e in takeoffs}
    for tube, control, edge in zip(layer.tubes, controls, layer.edges, strict=True):
        if edge.id not in OSTIUM_JUNCTIONS:
            continue
        if OSTIUM_JUNCTIONS[edge.id] in by_end:
            entries.append(_takeoff_entry(edge, by_end[OSTIUM_JUNCTIONS[edge.id]], rc))
            continue
        dense = tube.dense(step_m)
        moved, radius = tube.sample(control, dense)
        moved = moved.cpu().numpy()
        ids, origin = raster(moved[:80].min(0) - 0.006, moved[:80].max(0) + 0.006, step_m)
        index = np.floor((moved[:120] - origin) / step_m).astype(int)
        index = np.clip(index, 0, np.array(ids.shape) - 1)
        inside = np.isin(ids[tuple(index.T)], root_ids)
        if not inside[:4].any():
            raise ValueError(f"The {edge.id} tube does not start in the aortic root")
        outside_run, last = 0, 0
        for k, flag in enumerate(inside):
            outside_run = 0 if flag else outside_run + 1
            if flag:
                last = k
            if outside_run >= 4:
                break
        end = last + round(rc["exit_margin_mm"] * 1e-3 / step_m)
        reference, _ = tube.sample(tube.control_ref, dense)
        reference = reference.cpu().numpy()
        course = reference[: end + 1 : 4]
        if (end % 4) != 0:
            course = np.vstack([course, reference[end]])
        tangent = reference[4] - reference[0]
        tangent /= np.linalg.norm(tangent)
        inner = reference[0] - tangent * rc["extension_mm"] * 1e-3
        points = np.vstack([inner, course])
        entries.append(
            {
                "segment": edge.id,
                "points_m": points.tolist(),
                "radius_m": float(radius[0]) * rc["radius_scale"],
                "wall_m": float(tube.wall_m),
                "opens": "aortic_root_wall",
                "last_root_sample": int(last),
            }
        )
    if len(entries) != len(OSTIUM_JUNCTIONS):
        raise ValueError("Both coronary ostia are required")
    return entries
