"""Bounded measured clearance corrections on a synthetic native coronary graph."""

from dataclasses import replace

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.anatomy.coronary_v2 import OSTIUM_JUNCTIONS
from cardioforger.anatomy.vascular import VascularNetwork
from cardioforger.anatomy.vascular_audit import TIE_M, sample_segment
from cardioforger.anatomy.vascular_geometry import stations

WALL_LIMIT_M = -1e-6
CLEARANCE_MARGIN_M = 5e-5
CROSSING_M = 0.0003
SHARED_DISTANCE_M = 0.008
LOCAL_SUPPORT_M = 0.004
MAX_MOVEMENT_M = 0.008


def taper(distance, support):
    t = np.clip(distance / support, 0.0, 1.0)
    return 1 - t**2 * (3 - 2 * t)


def deform(network, template, edge, point, displacement, protected):
    arc = stations(edge.points_m)
    sample = sample_segment(edge)
    selected = np.linalg.norm(sample - point, axis=1).argmin()
    location = arc[-1] * selected / (len(sample) - 1)
    end_distances = (location, arc[-1] - location)
    end = int(np.argmin(end_distances))
    end_distance = end_distances[end]
    junction = (edge.upstream, edge.downstream)[end]
    junctions = dict(network.junctions)
    if end_distance <= 0.5e-3 and junction not in protected:
        parents = [e for e in network.segments.values() if junction in (e.upstream, e.downstream)]
        moved = {}
        for e in parents:
            ar = stations(e.points_m)
            distance = ar if e.upstream == junction else ar[-1] - ar
            delta = taper(distance, min(LOCAL_SUPPORT_M, ar[-1]))[:, None] * displacement
            moved[e.id] = e.points_m + delta
        anchor = junctions[junction]
        junctions[junction] = replace(anchor, position_m=anchor.position_m + displacement)
        receipt = {"junction": junction}
    elif end_distance > 1e-9:
        parents = [edge]
        weight = taper(np.abs(arc - location), min(LOCAL_SUPPORT_M, end_distance))
        if not weight.any():
            raise ValueError("No independent site remains near the protected endpoint")
        moved = {edge.id: edge.points_m + weight[:, None] * displacement}
        receipt = {"segment": edge.id, "point_m": point.tolist()}
    else:
        raise ValueError(f"Source-bound ostium {junction} cannot move")
    maximum = max(
        float(np.linalg.norm(points - template.segments[key].points_m, axis=1).max())
        for key, points in moved.items()
    )
    if maximum > MAX_MOVEMENT_M:
        raise ValueError("Proposed movement exceeds the existing 8 mm route correction budget")
    edges = {
        key: replace(e, points_m=moved[key]) if key in moved else e
        for key, e in network.segments.items()
    }
    for vessel in {e.vessel for e in parents}:
        start = 0.0
        for e in sorted((e for e in edges.values() if e.vessel == vessel), key=lambda e: e.start_m):
            edges[e.id] = replace(e, start_m=start)
            start += e.length_m
    receipt.update(
        adjusted_segments=sorted(moved),
        adjustment_mm=float(np.linalg.norm(displacement) * 1000),
        max_total_movement_mm=maximum * 1000,
    )
    return VascularNetwork(junctions, edges, dict(network.metadata)).validate(), receipt


def crossing_proposals(network, failure, surface):
    first, second = [network.segments[key] for key in failure["segments"]]
    a, b = sample_segment(first), sample_segment(second)
    distance, nearest = cKDTree(b).query(a)
    hits = distance < CROSSING_M
    for key in {first.upstream, first.downstream} & {second.upstream, second.downstream}:
        point = network.junctions[key].position_m
        hits &= np.linalg.norm(a - point, axis=1) > SHARED_DISTANCE_M
        hits &= np.linalg.norm(b[nearest] - point, axis=1) > SHARED_DISTANCE_M
    nearby = np.flatnonzero(hits)
    if not len(nearby):
        return
    i = nearby[distance[nearby].argmin()]
    for edge, at, other in ((first, a[i], b[nearest[i]]), (second, b[nearest[i]], a[i])):
        direction = at - other
        size = np.linalg.norm(direction)
        if size <= 1e-9:
            direction = surface.query(at[None], feature_normals=True)[1][0]
        else:
            direction /= size
        yield edge, at, (CROSSING_M - distance[i] + 1e-4) * direction


def score(report):
    return (
        sum(report["inside_chamber_samples"].values()) + report["inside_native_myocardium_samples"],
        sum(x["near_samples"] for x in report["nonjunction_near_centreline_crossings"]),
        sum(
            max(0.0, WALL_LIMIT_M - x["clearance_m"])
            for x in report["wall_clearance_minima"].values()
        ),
    )


def better(quality, best):
    """Whether score ``quality`` beats ``best``: the counts first, then the wall-deficit sum, which
    must be lower by more than ``TIE_M`` (two scores equal to rounding are no improvement, so the
    first candidate is kept on every device)."""
    if quality[:2] != best[:2]:
        return quality[:2] < best[:2]
    return quality[2] < best[2] - TIE_M


def repair_local_routes(
    lifted, template, report, surface, audit, takeoffs=(), *, max_steps=6, min_gain_m=None
):
    """Only alter failed sample neighborhoods. Acceptance uses the supplied unchanged screen.

    ``max_steps`` (6: the repair as it always was) bounds the steps. With ``min_gain_m`` set a step
    that leaves the counts of the score as they were and lowers its wall-deficit sum (metres) by
    less than that ends the repair (the longer repair of the lift's fallback: it goes on while the
    steps improve, up to ``max_steps``)."""
    protected = {*OSTIUM_JUNCTIONS.values(), *(e.downstream for e in takeoffs)}
    network, steps = lifted, []
    for _ in range(max_steps):
        if report["status"] == "verified_limited":
            break
        proposals = []
        for key, row in report["wall_clearance_minima"].items():
            clearance = row["clearance_m"]
            if clearance < WALL_LIMIT_M:
                point = np.asarray(row["point_m"])
                base, normal, _ = surface.query(point[None], feature_normals=True)
                signed = np.dot(point - base[0], normal[0])
                travel = CLEARANCE_MARGIN_M - clearance - 2 * min(signed, 0.0)
                proposals.append((network.segments[key], point, travel * normal[0]))
        for row in report["nonjunction_near_centreline_crossings"]:
            proposals.extend(crossing_proposals(network, row, surface))
        best, best_score = None, score(report)
        for edge, point, displacement in proposals:
            try:
                candidate, step = deform(network, template, edge, point, displacement, protected)
            except ValueError:
                continue
            check = audit(candidate)
            quality = score(check)
            if better(quality, best_score) or check["status"] == "verified_limited":
                best, best_score = (candidate, step, check), quality
            if check["status"] == "verified_limited":
                break
        if best is None:
            break
        previous = score(report)
        network, step, report = best
        steps.append(step)
        if min_gain_m is not None:
            gained = score(report)
            if gained[:2] == previous[:2] and previous[2] - gained[2] < min_gain_m:
                break
    return network, steps, report
