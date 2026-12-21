"""Terminal rule of generated coronary veins at their openings (generator guarantee).

A vein that ends in its own opening (a vein-entry bore, or the end ring of a passive stub) gets
a last stretch of length ``bore length + extra_radii x radius`` that is straight, starts at the
opening's cavity-side center and runs along the opening axis (out of the heart, into the
vessel); before it, a blend to the generated course whose bend stays at curvature x radius
<= ``max_curvature_x_radius`` within ``window_mm`` of the opening. ``condition_end`` builds
that stretch; ``check_end`` measures it. Neither adjusts anything silently: a vein that cannot
meet the rule (no join point on its course with a bend under the limit, a course that already
bends too much further on, a branch inside the stretch) raises ``TerminalRuleError`` with the
gate name and numbers.

An opening is a dict: ``c_in`` (cavity-side center, mm), ``c_out`` (outer center; equal to
``c_in`` for a stub end ring), optional ``shift`` (bore placement displacement), ``r_in``
(inscribed radius of the opening)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from .coronary_graph import Graph, components


@dataclass
class TerminalRuleParameters:
    extra_radii: float = 2.0  # straight stretch = bore length + this x vessel radius
    angle_tol_deg: float = 5.0  # stretch direction against the opening axis
    offset_tol_mm: float = 0.15  # stretch nodes off the opening axis
    max_curvature_x_radius: float = 0.5
    window_mm: float = 15.0  # bend limit applies within this graph distance of the opening
    span_mm: float = 1.0  # chord of the bend measure (keeps 0.3 mm resampling noise out)
    end_match_mm: float = 10.0  # the opening's vein: graph end nearest its center, this close
    join_min_mm: float = 2.0  # blend join point: first candidate this far along the old course
    join_max_mm: float = 40.0
    join_step_mm: float = 0.6
    tangent_factors: tuple = (1.0, 1.15, 1.3)  # blend node count x chord / spacing
    spacing_mm: float = 0.3  # node spacing of the new stretch and blend
    reattach_branches: bool = True  # side branches on the replaced stretch join the nearest
    # node of the new stretch/blend (reported); False: the replaced stretch ends at a branch


class TerminalRuleError(ValueError):
    """A vein end cannot meet (or does not meet) the terminal rule."""

    def __init__(self, gate, message, numbers):
        super().__init__(f"terminal rule {gate}: {message}")
        self.gate, self.numbers = gate, numbers


def _frame(opening):
    sh = np.asarray(opening.get("shift", np.zeros(3)), float)
    c_in = np.asarray(opening["c_in"], float) + sh
    c_out = np.asarray(opening["c_out"], float) + sh
    a = np.asarray(opening["axis"], float) if "axis" in opening else c_out - c_in
    a = a / np.linalg.norm(a)
    return c_in, c_out, a, float(np.linalg.norm(c_out - c_in))


def curvature_x_radius(points, radius, edges, nodes, span_mm=1.0):
    """Largest bend x radius over ``nodes`` of a graph: the turning angle between the chords to
    the neighbors about ``span_mm`` away on either side, per ``span_mm``. Returns (value, node)."""
    g = Graph(points, radius, edges)
    if not len(nodes):
        return 0.0, -1
    dist = dijkstra(g.adjacency(), indices=nodes, limit=1.5 * span_mm)
    best = (0.0, -1)
    for k, i in enumerate(nodes):
        nb = np.flatnonzero(np.isfinite(dist[k]) & (dist[k] >= 0.8 * span_mm))
        if len(nb) < 2:
            continue
        v = points[nb] - points[i]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        c = (v @ v.T).min()
        if c > 0:  # chords on one side only (a graph end): no bend defined here
            continue
        ang = np.pi - np.arccos(np.clip(c, -1, 1))
        best = max(best, (float(ang / span_mm * radius[i]), int(i)))
    return best


def _chain_from_end(g: Graph, end, max_mm, through_branches=False):
    """Nodes from a degree-1 ``end`` along the graph with their arc lengths, up to ``max_mm``.
    At a branch node the walk stops (inclusive) or, with ``through_branches``, continues into
    the thickest neighbor (the trunk; the side branches are re-attached by ``_splice``)."""
    n = len(g.points)
    nbrs = [[] for _ in range(n)]
    for a, b in g.edges:
        nbrs[a].append(b)
        nbrs[b].append(a)
    path, s, prev, cur = [end], [0.0], -1, end
    while s[-1] < max_mm:
        nxt = [j for j in nbrs[cur] if j != prev]
        if not nxt or (len(nxt) > 1 and not through_branches):
            break
        if len(nxt) > 1:  # the trunk: thickest neighbor; within 10 % of it, the straightest
            rmax = max(g.radius[j] for j in nxt)
            nxt = [j for j in nxt if g.radius[j] >= 0.9 * rmax]
            if prev >= 0 and len(nxt) > 1:
                d0 = g.points[cur] - g.points[prev]
                nxt = sorted(nxt, key=lambda j: -float(d0 @ (g.points[j] - g.points[cur]))
                             / (np.linalg.norm(g.points[j] - g.points[cur]) + 1e-12))  # fmt: skip
        prev, cur = (
            cur,
            (nxt[0] if len(nxt) == 1 or prev >= 0 else max(nxt, key=lambda j: g.radius[j])),
        )
        path.append(cur)
        s.append(s[-1] + float(np.linalg.norm(g.points[cur] - g.points[prev])))
        if len(nbrs[cur]) > 2 and not through_branches:
            break
    return np.array(path), np.array(s)


def opening_end(g: Graph, opening, prm: TerminalRuleParameters):
    """Graph end (degree-1 node) nearest the opening's center."""
    c_in, c_out, _, _ = _frame(opening)
    deg = np.bincount(g.edges.ravel(), minlength=len(g.points))
    ends = np.flatnonzero(deg == 1)
    d = np.linalg.norm(g.points[ends] - 0.5 * (c_in + c_out), axis=1)
    if not len(ends) or d.min() > prm.end_match_mm:
        nearest = f"nearest {d.min():.1f} mm" if len(d) else "the graph has no end"
        raise TerminalRuleError(
            "end_match", f"no vein end within {prm.end_match_mm} mm of the opening ({nearest})",
            {"c_in": c_in.tolist(), "nearest_mm": float(d.min()) if len(d) else None},
        )  # fmt: skip
    return int(ends[np.argmin(d)])


def _fair(p0, t0, q, tq, k, h=None):
    """Minimum bending energy polyline of ``k`` nodes from ``p0`` (tangent ``t0``) to ``q``
    (tangent ``tq``): the clamped discrete spline (second differences squared, two ghost nodes
    at each end fix the tangents); returns the interior nodes."""
    h = h or float(np.linalg.norm(q - p0)) / (k - 1)
    n = k + 2  # with the ghost nodes p0 - h t0 and q + h tq
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i : i + 3] = (1, -2, 1)
    fixed = np.zeros(n, bool)
    fixed[[0, 1, n - 2, n - 1]] = True
    xf = np.zeros((n, 3))
    xf[0], xf[1], xf[n - 2], xf[n - 1] = p0 - h * t0, p0, q, q + h * tq
    A = D[:, ~fixed]
    rhs = -D[:, fixed] @ xf[fixed]
    xi = np.linalg.lstsq(A, rhs, rcond=None)[0]
    return xi


def _cubic_arc_blend(start, start_axis, end, end_axis, start_arm, end_arm, spacing):
    """Sample the tangent-clamped cubic uniformly in approximate arc length."""
    estimated_length = np.linalg.norm(end - start) + start_arm + end_arm
    t = np.linspace(0.0, 1.0, max(12, int(np.ceil(estimated_length / (spacing / 4))) + 1))[:, None]
    u = 1 - t
    points = (
        u**3 * start
        + 3 * u**2 * t * (start + start_arm * start_axis)
        + 3 * u * t**2 * (end - end_arm * end_axis)
        + t**3 * end
    )
    arc = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))]
    targets = np.linspace(0.0, arc[-1], max(4, int(np.ceil(arc[-1] / spacing)) + 1))[1:-1]
    return np.column_stack([np.interp(targets, arc, component) for component in points.T])


def _independent_tangent_join(
    g, opening, prm, path, arc, straight, axis, length, radius, *, taper, clearance_field
):
    """Fit independent tangent lengths after the common-length spline fails."""
    ratios = (
        (0.33, 0.33), (0.50, 0.33), (0.33, 0.50), (0.50, 0.50), (0.20, 0.50),
        (0.50, 0.20), (0.65, 0.33), (0.33, 0.65), (0.65, 0.50), (0.50, 0.65), (0.65, 0.65),
    )  # fmt: skip
    stations = np.arange(prm.join_min_mm + length, prm.join_max_mm + length, prm.join_step_mm)
    for j in np.unique(np.searchsorted(arc, stations)):
        if j >= len(path) - 2:
            break
        end = g.points[path[j]]
        tangent = g.points[path[j + 2]] - g.points[path[max(j - 2, 0)]]
        tangent /= np.linalg.norm(tangent)
        chord = np.linalg.norm(end - straight[-1])
        for start_ratio, end_ratio in ratios:
            start_arm, end_arm = chord * start_ratio, chord * end_ratio
            blend = _cubic_arc_blend(
                straight[-1], axis, end, tangent, start_arm, end_arm, prm.spacing_mm
            )
            candidate, info = _splice(g, path, j, straight, blend, radius, taper=taper)
            bend = _terminal_bend(candidate, info, opening, prm, measured=taper)
            if bend > prm.max_curvature_x_radius:
                continue
            if (
                clearance_field is not None
                and _transition_gap(candidate, info, clearance_field) < 0
            ):
                continue
            check = check_end(candidate, opening, prm)
            if check["gate_straight"] and check["gate_bend"]:
                return (
                    bend,
                    (candidate, info),
                    dict(join_arc_mm=float(arc[j]), tangent_control_arm_mm=[start_arm, end_arm]),
                )
    return None


def condition_end(
    g: Graph,
    opening,
    prm: TerminalRuleParameters | None = None,
    *,
    fit_measured_calibre=False,
    clearance_field=None,
):
    """The graph with the vein end at ``opening`` replaced by the rule's straight stretch and a
    bend-limited blend into the old course; returns (graph, report). Raises
    ``TerminalRuleError`` when no join point gives a bend within the limit.

    Measured-calibre conditioning reserves the opening's clearance, never increases
    the generated radius, and tapers to the unchanged radius at the distal join.
    The candidate must also pass the full branch window used for seating readback.
    """
    prm = prm or TerminalRuleParameters()
    c_in, _, a, length = _frame(opening)
    end = opening_end(g, opening, prm)
    path, s = _chain_from_end(
        g, end, prm.join_max_mm + prm.window_mm + 5, through_branches=prm.reattach_branches
    )
    r_end = float(g.radius[end])
    calibre = None
    if fit_measured_calibre:
        from .bores import BoreParameters

        fit = BoreParameters()
        margin = float(opening.get("margin_mm", fit.margin_mm))
        aperture = float(opening["r_in"])
        component = components(g)[1]
        floor = float(g.radius[component == component[end]].min())
        r_end = min(r_end, aperture - margin)
        calibre = dict(
            measured_inscribed_radius_mm=aperture,
            generated_vessel_radius_mm=float(g.radius[end]),
            target_vessel_radius_mm=r_end,
            nominal_clearance_mm=margin,
            generated_component_radius_floor_mm=floor,
        )
        if (
            not np.isfinite(aperture)
            or not np.isfinite(margin)
            or margin < fit.min_vessel_clearance_mm
            or r_end <= 0
            or r_end < floor
        ):
            raise TerminalRuleError(
                "calibre", "measured opening cannot fit the generated vessel radius floor", calibre
            )
    L = length + prm.extra_radii * r_end
    p_str = c_in + np.outer(np.linspace(0, L, max(2, int(np.ceil(L / prm.spacing_mm)) + 1)), a)
    best = None
    searched = dict(candidates=0, refused_by_clearance=0, least_negative_gap_mm=-np.inf)
    for sq in np.arange(prm.join_min_mm + L, prm.join_max_mm + L, prm.join_step_mm):
        j = int(np.searchsorted(s, sq))
        if j >= len(path) - 2:
            break
        q = g.points[path[j]]
        tq = g.points[path[min(j + 2, len(path) - 1)]] - g.points[path[max(j - 2, 0)]]
        tq /= np.linalg.norm(tq)
        dist = float(np.linalg.norm(q - p_str[-1]))
        for f in prm.tangent_factors:
            k = max(4, int(np.ceil(dist * f / prm.spacing_mm)) + 1)
            blend = _fair(p_str[-1], a, q, tq, k)
            cand = _splice(g, path, j, p_str, blend, r_end, taper=fit_measured_calibre)
            kr = _terminal_bend(*cand, opening, prm, measured=fit_measured_calibre)
            searched["candidates"] += 1
            if clearance_field is not None:
                gap = _transition_gap(*cand, clearance_field)
                if gap < 0:
                    searched["refused_by_clearance"] += 1
                    searched["least_negative_gap_mm"] = max(searched["least_negative_gap_mm"], gap)
                    continue
            if best is None or kr < best[0]:
                best = (kr, cand, dict(join_arc_mm=float(s[j]), length_factor=f))
        if best is not None and best[0] <= prm.max_curvature_x_radius:
            break
    if (best is None and clearance_field is not None) or (
        best is not None and best[0] > prm.max_curvature_x_radius
    ):
        fallback = _independent_tangent_join(
            g,
            opening,
            prm,
            path,
            s,
            p_str,
            a,
            L,
            r_end,
            taper=fit_measured_calibre,
            clearance_field=clearance_field,
        )
        if fallback is not None:
            best = fallback
    if best is None or best[0] > prm.max_curvature_x_radius:
        details = {
            "best_curvature_x_radius": None if best is None else best[0],
            "limit": prm.max_curvature_x_radius,
            "c_in": c_in.tolist(),
            "vessel_radius_mm": r_end,
            "straight_mm": L,
            "join_arc_searched_mm": [prm.join_min_mm + L, min(prm.join_max_mm + L, float(s[-1]))],
            "closed_form_candidates": searched["candidates"],
            "refused_by_clearance": searched["refused_by_clearance"],
            "least_negative_transition_gap_mm": (
                None if searched["refused_by_clearance"] == 0 else searched["least_negative_gap_mm"]
            ),
        }
        if clearance_field is not None:
            clear = "none cleared tissue" if best is None else f"best bend {best[0]:.2f}"
            raise TerminalRuleError(
                "clearance_or_bend",
                "no course meets the transition clearance and bend limits "
                f"({searched['candidates']} closed-form candidates, "
                f"{searched['refused_by_clearance']} refused by tissue clearance"
                + (
                    f", least negative gap {searched['least_negative_gap_mm']:.2f} mm"
                    if searched["refused_by_clearance"]
                    else ""
                )
                + f"; {clear}; limit {prm.max_curvature_x_radius})",
                details,
            )
        raise TerminalRuleError(
            "bend", "no blend into the generated course keeps the bend within the limit", details
        )
    out, info = best[1]
    rep = dict(
        best[2],
        reattached_branches=info["reattached_branches"],
        reattach_gap_mm=info["reattach_gap_mm"],
        connectors=info["connectors"],
        straight_mm=L,
        vessel_radius_mm=r_end,
        max_curvature_x_radius=best[0],
    )
    if calibre is not None:
        rep["calibre"] = calibre
    if clearance_field is not None:
        ids = info["transition_nodes"]
        rep["transition_points_mm"] = out.points[ids].tolist()
        rep["transition_minimum_tissue_gap_mm"] = transition_gap(out, ids, clearance_field)
    rep.update(check_end(out, opening, prm))
    return out, rep


def _splice(g: Graph, path, j, p_str, blend, r_end, *, taper=False, junction_min_arc_mm=0.0):
    """Replace path[0:j] (end .. before the join node) by the stretch (from the cavity side)
    and the blend. The end radius is constant along the stretch and changes to the
    original radius at the join. Measured-calibre runs smooth that change along arc length.
    """
    drop = path[:j]
    keep = np.setdiff1d(np.arange(len(g.points)), drop)
    remap = -np.ones(len(g.points), np.int64)
    remap[keep] = np.arange(len(keep))
    e = g.edges[np.isin(g.edges, drop).sum(1) == 0]
    pts = np.vstack([g.points[keep], p_str, blend])
    rq = float(g.radius[path[j]])
    if taper:
        transition = np.vstack([p_str[-1], blend, g.points[path[j]]])
        arc = np.cumsum(np.linalg.norm(np.diff(transition, axis=0), axis=1))
        fraction = arc[:-1] / arc[-1]
        blend_radius = r_end + (rq - r_end) * fraction**2 * (3 - 2 * fraction)
    else:
        blend_radius = np.linspace(r_end, rq, len(blend) + 2)[1:-1]
    rad = np.r_[g.radius[keep], np.full(len(p_str), r_end), blend_radius]
    first = len(keep)
    chain = np.arange(first, first + len(p_str) + len(blend))
    new_e = np.c_[chain[:-1], chain[1:]]
    tail = np.array([[chain[-1], remap[path[j]]]])
    # side branches that hung on the replaced stretch join the nearest trunk node beyond the
    # straight terminal stretch (blend or kept course); the connector is subdivided at the
    # stretch's node spacing so the seating can move it like any other segment
    cut = g.edges[np.isin(g.edges, drop).sum(1) == 1]
    side = side_all = np.where(np.isin(cut[:, 0], drop), cut[:, 1], cut[:, 0])
    side = side[side != path[j]]
    trunk = np.r_[chain[len(p_str) :], remap[path[j:]]]
    if junction_min_arc_mm > 0:  # side branches join the trunk beyond this arc from the end
        seq = pts[np.r_[chain[len(p_str) - 1], trunk]]
        arc_from_end = np.cumsum(np.linalg.norm(np.diff(seq, axis=0), axis=1))
        eligible = arc_from_end >= junction_min_arc_mm
        if eligible.any():
            trunk = trunk[eligible]
    near = (
        cKDTree(pts[trunk]).query(g.points[side]) if len(side) else (np.zeros(0), np.zeros(0, int))
    )
    spacing = float(np.linalg.norm(p_str[1] - p_str[0])) if len(p_str) > 1 else 0.3
    xs, rs, es, connectors = [], [], [], []
    nxt = len(pts)
    for k, sn in enumerate(side):
        a, b = remap[sn], trunk[near[1][k]]
        n = max(1, int(np.ceil(near[0][k] / spacing)))
        u = np.linspace(0, 1, n + 1)[1:-1]
        ids = np.arange(nxt, nxt + len(u))
        xs.append(pts[a] + np.outer(u, pts[b] - pts[a]))
        rs.append(rad[a] + u * (rad[b] - rad[a]))
        seq = np.r_[a, ids, b]
        es.append(np.c_[seq[:-1], seq[1:]])
        connectors.append(dict(nodes=seq.tolist(), length_mm=float(near[0][k]),
                               junction_node=int(b), branch_node=int(a)))  # fmt: skip
        nxt += len(u)
    if xs:
        pts = np.vstack([pts, *xs])
        rad = np.r_[rad, *rs]
    for c in connectors:  # coordinates survive later renumbering (node ids do not)
        c["points"] = pts[c["nodes"]].round(6).tolist()
    edges = np.vstack([remap[e], new_e, tail, *es]) if es else np.vstack([remap[e], new_e, tail])
    del side_all
    info = {"end_node": first, "reattached_branches": len(side),
            "transition_nodes": np.r_[chain[len(p_str) - 1 :], remap[path[j]]],
            "reattach_gap_mm": [float(v) for v in near[0]], "connectors": connectors}  # fmt: skip
    return (Graph(pts, rad, edges), info)


def _transition_gap(g, info, field):
    return transition_gap(g, info["transition_nodes"], field)


def transition_gap(g, ids, field):
    """Sample the new transition outside the aperture stretch at nodes and edge midpoints."""
    x, r = g.points[ids], g.radius[ids]
    mid = field((x[:-1] + x[1:]) / 2) - (r[:-1] + r[1:]) / 2
    gap = float(np.min([(field(x) - r).min(), mid.min()]))
    return gap if np.isfinite(gap) else -np.inf


def _path_bend(g: Graph, path, sel, span_mm):
    """Bend x radius on the vein's own course: the measure on the chain of ``path`` alone, so
    side branches at a junction cannot supply a straighter chord pair."""
    loc = np.arange(len(path))
    sub = Graph(g.points[path], g.radius[path], np.c_[loc[:-1], loc[1:]])
    kr, ki = curvature_x_radius(sub.points, sub.radius, sub.edges, loc[sel], span_mm)
    return kr, (int(path[ki]) if ki >= 0 else -1), ki


def _window_bend(g: Graph, info, prm):
    path, s = _chain_from_end(g, info["end_node"], prm.window_mm + 2, through_branches=True)
    return _path_bend(g, path, s <= prm.window_mm, prm.span_mm)[0]


def measured_opening_window(g, opening, end, limit_mm, *, include_bore):
    """Indices in the seating gate's bend window, measured from the bore or stub end."""
    centre, _, axis, length = _frame(opening)
    adj = g.adjacency()
    if length == 0:
        return np.flatnonzero(np.isfinite(dijkstra(adj, indices=end, limit=limit_mm)))
    _, component = components(g)
    relative = g.points - centre
    axial = relative @ axis
    off = np.linalg.norm(relative - axial[:, None] * axis, axis=1)
    in_bore = (component == component[end]) & (axial >= 0) & (axial <= length)
    in_bore &= off < 3 * opening["r_in"]
    distance = dijkstra(adj, indices=np.flatnonzero(in_bore), min_only=True, limit=limit_mm)
    window = np.isfinite(distance)
    return np.flatnonzero(window if include_bore else window & ~in_bore)


def _terminal_bend(g, info, opening, prm, *, measured):
    bend = _window_bend(g, info, prm)
    if not measured or bend > prm.max_curvature_x_radius:
        return bend
    window = measured_opening_window(
        g, opening, info["end_node"], prm.window_mm, include_bore=False
    )
    all_branches, _ = curvature_x_radius(g.points, g.radius, g.edges, window, prm.span_mm)
    return max(bend, all_branches)


def measured_terminal_pins(g, openings, overrides, hold_mm):
    """Preserve the conditioned aperture, the checked bend and the chords used to measure it."""
    indices = []
    for op, ov in zip(openings, overrides, strict=True):
        prm = TerminalRuleParameters(**ov)
        end = opening_end(g, op, prm)
        limit = max(hold_mm, prm.window_mm + 2 * prm.span_mm)
        indices.append(measured_opening_window(g, op, end, limit, include_bore=True))
    held = np.unique(np.concatenate(indices))
    return held, g.points[held]


def check_end(g: Graph, opening, prm: TerminalRuleParameters | None = None, raise_on_fail=False):
    """Measures of the rule at the opening: straight stretch angle and axis offset, bend within
    the window; with ``raise_on_fail`` a failing gate raises ``TerminalRuleError``."""
    prm = prm or TerminalRuleParameters()
    c_in, _, a, length = _frame(opening)
    end = opening_end(g, opening, prm)
    L = length + prm.extra_radii * float(g.radius[end])
    path, s = _chain_from_end(g, end, L + prm.window_mm + 1, through_branches=True)
    st = path[s <= L + 1e-6]
    q = g.points[st] - c_in
    ax = q @ a
    off = float(np.linalg.norm(q - np.outer(ax, a), axis=1).max())
    v = g.points[st[-1]] - g.points[st[0]]
    ang = float(np.degrees(np.arccos(np.clip(v @ a / max(np.linalg.norm(v), 1e-12), -1, 1))))
    reached = float(s[s <= L + 1e-6][-1])
    kr, _, kl = _path_bend(g, path, s <= prm.window_mm, prm.span_mm)  # the vein's own course
    rep = dict(
        straight_required_mm=L, straight_reached_mm=reached, straight_angle_deg=ang,
        straight_axis_offset_mm=off, window_max_curvature_x_radius=kr,
        window_bend_at_mm=float(s[kl]) if kl >= 0 else None,
        gate_straight=bool(reached >= L - prm.spacing_mm and ang <= prm.angle_tol_deg
                           and off <= prm.offset_tol_mm),
        gate_bend=bool(kr <= prm.max_curvature_x_radius),
    )  # fmt: skip
    if raise_on_fail:
        for gate in ("straight", "bend"):
            if not rep[f"gate_{gate}"]:
                raise TerminalRuleError(gate, "vein end fails the terminal rule", rep)
    return rep


SINUS_CONNECTIONS = ("connect_required", "connect_or_trim")
TRIM_CLEARANCE_MM = (
    0.15  # tube surface above the heart surface: the seating clearance (SeatParameters)
)


STUB_RING_RULES = ("straight_stretch", "bounded_arc")
RING_ARMS = (0.25, 0.4, 0.55, 0.7, 0.9)  # Bezier arm lengths as fractions of the chord


def _bezier(p0, p1, p2, p3, n):
    u = np.linspace(0, 1, n)[:, None]
    x = (1 - u) ** 3 * p0 + 3 * (1 - u) ** 2 * u * p1 + 3 * (1 - u) * u**2 * p2 + u**3 * p3
    d = 3 * (1 - u) ** 2 * (p1 - p0) + 6 * (1 - u) * u * (p2 - p1) + 3 * u**2 * (p3 - p2)
    dd = 6 * (1 - u) * (p2 - 2 * p1 + p0) + 6 * u * (p3 - 2 * p2 + p1)
    return x, d, dd


def _ring_samples(points, radius, c_in, axis, delta, n_around=12):
    """Points on the tube surface around a centerline, those in front of the ring plane (at least
    ``delta`` from it): the part of the tube behind the plane is the stub's lumen, where the tube
    ends flush, and the plane's own face is the stub's closed end."""
    t = np.gradient(points, axis=0)
    t /= np.linalg.norm(t, axis=1, keepdims=True)
    helper = np.where(np.abs(t[:, :1]) < 0.9, np.array([[1.0, 0, 0]]), np.array([[0, 1.0, 0]]))
    n1 = np.cross(t, helper)
    n1 /= np.linalg.norm(n1, axis=1, keepdims=True)
    n2 = np.cross(t, n1)
    th = np.linspace(0, 2 * np.pi, n_around, endpoint=False)
    ring = np.cos(th)[None, :, None] * n1[:, None, :] + np.sin(th)[None, :, None] * n2[:, None, :]
    surface = (points[:, None, :] + radius[:, None, None] * ring).reshape(-1, 3)
    return surface[(surface - c_in) @ axis >= delta]


def condition_stub_ring(g: Graph, opening, prm: TerminalRuleParameters, field, *, spacing_mm=0.3):
    """Stub end ring terminal rule (``stub_ring_rule: bounded_arc``): the sinus trunk leaves the
    ring at its center, tangent to the ring axis, on a bounded-curvature arc into the generated
    course. A ring is the free end face of an external tube, not a bore through a wall: what the
    join needs is position, tangent continuity and the bend limit (curvature x radius at most
    ``prm.max_curvature_x_radius``), not a straight stretch.

    The sinus trunk is the thickest path from the graph end of largest calibre
    (``sinus_trunk_end``);
    the stub replaces its course up to its closest approach to the ring (which must be within
    ``prm.end_match_mm`` of the ring), and joins are searched from that approach, at
    ``prm.join_min_mm`` to ``prm.join_max_mm`` along the old course. Candidates are cubic Beziers
    (arms 0.25 to 0.9 of the chord) whose vessel radius runs from the ring's (generated radius,
    never above the aperture less its margin) to the generated radius at the join by the
    measured-calibre smoothstep. A candidate must keep the bend within the limit on the spliced
    graph (stock measure) and its tube surface (in front of the ring plane) out of tissue
    (``field`` >= 0). The first join that has one is taken, the arms with the smallest bend.
    Side branches on the replaced stretch are re-attached as in ``condition_end``, but to trunk
    nodes beyond the bend window of the ring (``prm.window_mm`` + 2 ``prm.span_mm`` from it), so no
    junction sits in the terminal window; a join whose course has a junction of its own inside
    that window is passed over. Returns
    (graph, report); raises ``TerminalRuleError`` (``end_match`` or ``bounded_arc``)."""
    c_in, _, a, _ = _frame(opening)
    end = sinus_trunk_end(g, c_in)
    path, s = _chain_from_end(g, end, 1e9, through_branches=True)
    p = g.points[path]
    distance = np.linalg.norm(p - c_in, axis=1)
    i0 = int(np.argmin(distance))
    numbers = dict(nearest_mm=float(distance[i0]), trunk_end_to_ring_mm=float(distance[0]),
                   c_in=c_in.tolist())  # fmt: skip
    if distance[i0] > prm.end_match_mm:
        raise TerminalRuleError(
            "end_match",
            f"no sinus course within {prm.end_match_mm} mm of the ring "
            f"(nearest {numbers['nearest_mm']:.1f} mm)",
            numbers,
        )
    r_end = min(
        float(g.radius[end]), float(opening["r_in"]) - float(opening.get("margin_mm", 0.15))
    )
    delta = 1.5 * float(field.h)
    arc = s - s[i0]
    tested = 0
    for j in range(i0, len(path) - 3):
        if arc[j] < prm.join_min_mm:
            continue
        if arc[j] > prm.join_max_mm:
            break
        q = p[j]
        tq = p[min(j + 3, len(p) - 1)] - p[max(j - 3, 0)]
        tq /= np.linalg.norm(tq)
        rq = float(g.radius[path[j]])
        chord = float(np.linalg.norm(q - c_in))
        found = None
        for alpha in RING_ARMS:
            for beta in RING_ARMS:
                x, d, dd = _bezier(c_in, c_in + alpha * chord * a, q - beta * chord * tq, q, 160)
                speed = np.linalg.norm(d, axis=1)
                length = float(np.sum(0.5 * (speed[1:] + speed[:-1])) / (len(x) - 1))
                if length > 5 * chord + 5:  # an absurd curve is not resampled
                    continue
                tested += 1
                fraction = np.r_[0, np.cumsum(0.5 * (speed[1:] + speed[:-1]))] / (len(x) - 1)
                fraction /= fraction[-1]
                radius = r_end + (rq - r_end) * fraction**2 * (3 - 2 * fraction)
                kr = float((np.linalg.norm(np.cross(d, dd), axis=1) / speed**3 * radius).max())
                if kr > 0.96 * prm.max_curvature_x_radius:
                    continue
                grid = np.unique(
                    np.searchsorted(fraction, np.linspace(0, 1, max(8, int(length / 0.6))))
                ).clip(0, len(x) - 1)
                surface = _ring_samples(x[grid], radius[grid], c_in, a, delta)
                if len(surface) and field(surface).min() < 0:
                    continue
                if found is None or kr < found[0]:
                    found = (kr, alpha, beta, (x, d, dd))
        if found is None:
            continue
        kr, alpha, beta, (x, d, dd) = found
        sample = np.r_[0, np.cumsum(np.linalg.norm(np.diff(x, axis=0), axis=1))]
        at = np.linspace(0, sample[-1], max(4, int(np.ceil(sample[-1] / spacing_mm)) + 1))[1:-1]
        blend = np.column_stack([np.interp(at, sample, v) for v in x.T])
        candidate = _splice(
            g, path, j, c_in[None, :], blend, r_end, taper=True,
            junction_min_arc_mm=prm.window_mm + 2 * prm.span_mm,
        )  # fmt: skip
        bend = _terminal_bend(*candidate, opening, prm, measured=False)
        info = candidate[1]
        ids = info["transition_nodes"]
        tube = candidate[0]
        surface = _ring_samples(tube.points[ids], tube.radius[ids], c_in, a, delta)
        gap = float(field(surface).min()) if len(surface) else float("inf")
        if bend > prm.max_curvature_x_radius or gap < 0:
            continue
        # no junction in the ring's bend window: the all-branch bend measure of the ring row
        # (seat check) reads a junction there as a corner of the full calibre
        degree = np.bincount(tube.edges.ravel(), minlength=len(tube.points))
        near = tube.adjacency()
        reach = dijkstra(near, indices=[info["end_node"]], limit=prm.window_mm + 2 * prm.span_mm)[0]
        if (degree[np.isfinite(reach)] > 2).any():
            continue
        report = dict(
            method="bounded_arc",
            join_arc_mm=float(s[j]),
            join_arc_from_nearest_approach_mm=float(arc[j]),
            trunk_nearest_to_ring_mm=float(distance[i0]),
            trunk_end_to_ring_mm=float(distance[0]),
            arms=[alpha, beta],
            straight_mm=0.0,
            vessel_radius_mm=r_end,
            max_curvature_x_radius=bend,
            transition_minimum_tube_gap_mm=gap,
            candidates_tested=tested,
            reattached_branches=info["reattached_branches"],
            reattach_gap_mm=info["reattach_gap_mm"],
            connectors=info["connectors"],
        )
        report.update(check_ring_end(tube, opening, prm))
        return tube, report
    raise TerminalRuleError(
        "bounded_arc",
        "no bounded-curvature course from the ring into the sinus trunk clears tissue",
        dict(numbers, candidates_tested=tested, limit=prm.max_curvature_x_radius),
    )


def check_ring_end(g: Graph, opening, prm: TerminalRuleParameters | None = None):
    """Measures of the bounded-arc rule at a stub end ring: the vein starts at the ring center,
    leaves along the ring axis (over a chord of a quarter of the vessel radius,
    ``prm.angle_tol_deg``) and keeps the bend
    within the limit over ``prm.window_mm``. Keys as ``check_end``; no straight stretch is
    required (``straight_required_mm`` 0)."""
    prm = prm or TerminalRuleParameters()
    c_in, _, a, _ = _frame(opening)
    end = opening_end(g, opening, prm)
    path, s = _chain_from_end(g, end, prm.window_mm + 1, through_branches=True)
    # chord of a quarter vessel radius: at the bend limit a tangent-continuous curve turns the
    # chord by at most 0.5 x 0.5 x 0.25 rad (3.6 deg), whatever the calibre
    k = min(int(np.searchsorted(s, 0.25 * float(g.radius[end]) - 1e-9)), len(path) - 1)
    v = g.points[path[k]] - g.points[path[0]]
    angle = float(np.degrees(np.arccos(np.clip(v @ a / max(np.linalg.norm(v), 1e-12), -1, 1))))
    offset = float(np.linalg.norm(g.points[end] - c_in))
    kr, _, kl = _path_bend(g, path, s <= prm.window_mm, prm.span_mm)
    return dict(
        straight_required_mm=0.0, straight_reached_mm=0.0, straight_angle_deg=angle,
        straight_axis_offset_mm=offset, window_max_curvature_x_radius=kr,
        window_bend_at_mm=float(s[kl]) if kl >= 0 else None,
        gate_straight=bool(angle <= prm.angle_tol_deg and offset <= prm.offset_tol_mm),
        gate_bend=bool(kr <= prm.max_curvature_x_radius),
    )  # fmt: skip


def sinus_trunk_end(g: Graph, ring_centre=None):
    """The right-atrial end of the sinus trunk: the graph end (degree 1) of largest calibre (the
    generator fixes the sinus end at the stub radius, far above every other vein end); among equal
    calibres the one nearest ``ring_centre``."""
    deg = np.bincount(g.edges.ravel(), minlength=len(g.points))
    ends = np.flatnonzero(deg == 1)
    top = ends[g.radius[ends] >= g.radius[ends].max() - 1e-9]
    if ring_centre is None or len(top) == 1:
        return int(top[0])
    return int(top[np.argmin(np.linalg.norm(g.points[top] - ring_centre, axis=1))])


def stub_wall_points(heart, group="CS", spacing_mm=0.25):
    """Points (mm) on the free boundary of the stub group's tetrahedra: its outer wall, its lumen
    surface and its end annulus, sampled on a lattice of about ``spacing_mm``. Faces shared with
    other cells (the junction to the atrial wall) are not stub wall and are left out."""
    cells = np.asarray(heart["cells"])
    x = np.asarray(heart["nodes"], float) * 1e3
    mine = np.asarray(heart["groups"]) == group
    # a face of the group is shared when another cell has it, and that cell touches the group's
    # nodes: only those cells are counted (the same faces, in the same order, with the same counts)
    touching = np.flatnonzero(np.isin(cells, np.unique(cells[mine])).any(1))
    cells, mine = cells[touching], mine[touching]
    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    _, inverse, count = np.unique(
        np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True
    )
    free = (count[inverse.ravel()] == 1) & mine[owner]
    corners = x[faces[free]]
    lattice = {}
    out = []
    for a, b, c in corners:
        n = max(1, int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - b),
                                   np.linalg.norm(a - c)) / spacing_mm)))  # fmt: skip
        if n not in lattice:
            ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
            lattice[n] = ij
        ij = lattice[n]
        out.append(a + ij[:, :1] * (b - a) + ij[:, 1:] * (c - a))
    return np.vstack(out)


def trim_unconnected_trunk(
    g: Graph, opening, stub_wall, refusal, margin_mm=TRIM_CLEARANCE_MM, spacing_mm=0.3
):
    """Deliver the sinus trunk unconnected when the terminal rule refused it at the stub end ring.

    The trunk (thickest path from its right-atrial end, as ``_chain_from_end`` walks it) is cut
    back past the last station whose tube (generated radius plus ``margin_mm``, the seating
    clearance) conflicts with the stub: its wall (``stub_wall``, sampled points of the group's free
    boundary: outer wall, lumen, end annulus) or its closed end (the disk of the ring).
    Contact of the trunk with the ordinary heart wall is not a stub conflict and stays for the
    seating stage and the QA. A side branch that hung on the removed stretch is re-attached to
    the nearest node of the kept trunk as ``_splice`` re-attaches branches (its connector is listed
    in the record and pruned later by the same rule as every connector). Nothing is conditioned
    and no gate is reported as passed: the record carries the refused gate with its numbers.
    Returns (graph, record); raises ``TerminalRuleError('trim', ...)`` when the whole trunk
    conflicts."""
    c_in, _, a, _ = _frame(opening)
    end = sinus_trunk_end(g, c_in)
    path, s = _chain_from_end(g, end, 1e9, through_branches=True)
    p, r = g.points[path], g.radius[path]
    q = p - c_in
    axial = q @ a
    lateral = np.linalg.norm(q - np.outer(axial, a), axis=1)
    over = np.maximum(lateral - float(opening["r_in"]), 0)
    reach = margin_mm + r
    distance = dict(
        stub_wall=cKDTree(np.asarray(stub_wall, float)).query(p)[0] - reach,
        end_disk=np.hypot(axial, over) - reach,
    )
    conflicts = {k: np.flatnonzero(v < 0) for k, v in distance.items()}
    last = max((int(v[-1]) for v in conflicts.values() if len(v)), default=-1)
    j = last + 1
    if j >= len(path):
        raise TerminalRuleError(
            "trim", "the whole sinus trunk conflicts with the stub",
            {"stations": len(path), "refused_gate": refusal.gate},
        )  # fmt: skip
    removed = np.zeros(len(g.points), bool)
    removed[path[:j]] = True
    n = len(g.points)
    kept_trunk = path[j:]
    from scipy import sparse
    from scipy.sparse.csgraph import connected_components

    e2 = g.edges[~removed[g.edges].any(1)]
    comp = connected_components(
        sparse.coo_matrix((np.ones(len(e2)), (e2[:, 0], e2[:, 1])), shape=(n, n)), directed=False
    )[1]
    arc_of = {int(v): float(x) for v, x in zip(path[:j], s[:j], strict=True)}
    hung = {}  # side-branch component -> (removed node it hung on, its node at the junction)
    for u, v in g.edges[removed[g.edges].sum(1) == 1]:
        gone, kept = (u, v) if removed[u] else (v, u)
        if comp[kept] != comp[path[j]]:
            hung.setdefault(int(comp[kept]), (int(gone), int(kept)))
    keep = ~removed
    remap = -np.ones(n, np.int64)
    remap[keep] = np.arange(keep.sum())
    pts, rad = [g.points[keep]], [g.radius[keep]]
    edges = [remap[g.edges[keep[g.edges].all(1)]]]
    tree = cKDTree(g.points[kept_trunk])
    next_id = int(keep.sum())
    connectors, reattached = [], []
    for label, (gone, branch) in sorted(hung.items(), key=lambda kv: arc_of[kv[1][0]]):
        d, k = tree.query(g.points[branch])
        junction = int(kept_trunk[k])
        m = max(1, int(np.ceil(d / spacing_mm)))
        u = np.linspace(0, 1, m + 1)[1:-1]
        ids = np.arange(next_id, next_id + len(u))
        pts.append(g.points[branch] + np.outer(u, g.points[junction] - g.points[branch]))
        rad.append(g.radius[branch] + u * (g.radius[junction] - g.radius[branch]))
        seq = np.r_[remap[branch], ids, remap[junction]]
        edges.append(np.c_[seq[:-1], seq[1:]])
        next_id += len(u)
        reattached.append(
            dict(
                joined_at_arc_from_trunk_end_mm=arc_of[gone],
                connector_length_mm=float(d),
                branch_radius_mm=float(g.radius[branch]),
                members=int((comp == label).sum()),
            )
        )
        connectors.append(dict(nodes=seq.tolist(), length_mm=float(d)))
    out = Graph(np.vstack(pts), np.concatenate(rad), np.vstack(edges))
    for c in connectors:  # coordinates survive later renumbering (node ids do not)
        c["points"] = out.points[c["nodes"]].round(6).tolist()
    record = dict(
        status="withheld",
        refused_gate=refusal.gate,
        refusal=str(refusal),
        numbers=refusal.numbers,
        rule=dict(
            trunk_end="graph end of largest calibre",
            clearance_margin_mm=margin_mm,
            cut=(
                "back past the last station whose tube conflicts with the stub wall or the stub "
                "end disk; contact with the heart wall is left to seating and QA"
            ),
        ),
        trunk_end_to_ring_mm=float(np.linalg.norm(p[0] - c_in)),
        trunk_end_radius_mm=float(r[0]),
        trimmed_mm=float(s[j]) if j else 0.0,
        trimmed_stations=int(j),
        conflicting_stations={k: len(v) for k, v in conflicts.items()},
        end_point_mm=p[j].round(3).tolist(),
        end_radius_mm=float(r[j]),
        reattached_tributaries=reattached,
        connectors=connectors,
    )  # fmt: skip
    return out, record


def openings_for_heart(bores_json, cs_stub_json=None, ring_match_mm=20.0):
    """Openings of a built heart: its vein-entry bores (``bores.json``) except the one a CS stub
    replaced (``cs_stub.json``: ``bore_centre_out_mm``), plus the stub's end ring (center
    ``c``, ``axis`` out of the stub into the vessel, ``r_in``). Returns (openings, parameter
    overrides per opening)."""
    import json
    from pathlib import Path

    from .coronary_seat_check import bores_from_report

    bores = bores_from_report(bores_json)
    ops, over = [], []
    replaced = None
    if cs_stub_json:
        cs = json.loads(Path(cs_stub_json).read_text())
        replaced = np.asarray(cs["bore_centre_out_mm"], float)
        er = cs["end_ring"]
        c = np.asarray(er["c"], float)
        ops.append(dict(c_in=c, c_out=c, axis=np.asarray(er["axis"], float), r_in=er["r_in"],
                        margin_mm=er.get("margin_mm", 0.15),
                        kind="stub_end_ring"))  # fmt: skip
        over.append(dict(end_match_mm=ring_match_mm, join_max_mm=60.0))
    for b in bores:
        if replaced is not None and np.linalg.norm(b["c_out"] - replaced) < 1.0:
            continue
        ops.append(dict(b, kind="bore"))
        over.append({})
    return ops, over


def main(
    argv=None,
    *,
    fit_measured_calibre=False,
    clearance_field=None,
    sinus_connection="connect_required",
    stub_wall=None,
    stub_ring_rule="straight_stretch",
    ring_field=None,
):
    """python -m ...coronary_terminal GRAPH.npz SHA256 BORES_JSON CS_STUB_JSON|- OUT.npz"""
    import hashlib
    import json
    import sys
    from dataclasses import replace
    from pathlib import Path

    a = argv or sys.argv[1:]
    graph_path, sha, bores_json, cs_json, out = a
    if hashlib.sha256(Path(graph_path).read_bytes()).hexdigest() != sha:
        raise ValueError(f"hash mismatch: vessel graph {graph_path}")
    z = np.load(graph_path)
    g = Graph(z["points"], z["radius"], z["edges"])
    ops, over = openings_for_heart(bores_json, None if cs_json == "-" else cs_json)
    base = TerminalRuleParameters()
    if stub_ring_rule not in STUB_RING_RULES:
        raise ValueError(f"stub_ring_rule must be one of {STUB_RING_RULES}")
    if stub_ring_rule == "bounded_arc" and (ring_field is None or fit_measured_calibre):
        raise ValueError("bounded_arc needs the solid field and is a plain-rule option")
    if sinus_connection not in SINUS_CONNECTIONS:
        raise ValueError(f"sinus_connection must be one of {SINUS_CONNECTIONS}")
    if sinus_connection == "connect_or_trim" and stub_wall is None:
        raise ValueError("connect_or_trim needs the stub wall points (stub_wall_points)")
    reps, sinus = [], None
    for op, ov in zip(ops, over, strict=True):
        try:
            if op["kind"] == "stub_end_ring" and stub_ring_rule == "bounded_arc":
                g, r = condition_stub_ring(g, op, replace(base, **ov), ring_field)
            else:
                g, r = condition_end(
                    g,
                    op,
                    replace(base, **ov),
                    fit_measured_calibre=fit_measured_calibre,
                    clearance_field=clearance_field,
                )
        except TerminalRuleError as refusal:  # only the stub end ring may be withheld
            if sinus_connection != "connect_or_trim" or op["kind"] != "stub_end_ring":
                raise
            g, sinus = trim_unconnected_trunk(g, op, stub_wall, refusal)
            continue
        r.update(kind=op["kind"], c_in=np.round(np.asarray(op["c_in"]), 3).tolist())
        if op["kind"] == "stub_end_ring" and sinus_connection == "connect_or_trim":
            sinus = dict(status="connected", method=r.get("method", "closed_form"))
        reps.append(r)
    np.savez(out, points=g.points, radius=g.radius, edges=g.edges)
    rep = dict(input=graph_path, input_sha256=sha, bores_json=str(bores_json),
               cs_stub_json=cs_json, parameters=base.__dict__, ends=reps,
               output_sha256=hashlib.sha256(Path(out).read_bytes()).hexdigest())  # fmt: skip
    if sinus is not None:
        rep["sinus_connection"] = sinus
    Path(out).with_suffix(".json").write_text(json.dumps(rep, indent=1, default=float))
    for r in reps:
        print(r["kind"], {k: r[k] for k in ("straight_mm", "join_arc_mm",
                                            "window_max_curvature_x_radius")})  # fmt: skip


if __name__ == "__main__":
    main()
