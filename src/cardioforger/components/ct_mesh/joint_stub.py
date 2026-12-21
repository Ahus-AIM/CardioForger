"""Coarse rebuild of a passive vessel extension (stub) of a joint heart mesh.

A stub is the set of label-40 cells of one ``groups`` entry (PA, SVC, IVC, PV1-4): a thin tube
from the heart to a cut end closed by a cell-less disk (177 for the pulmonary trunk, 181-186 for
the veins, whose lumen faces belong to the atrial cavity surface 132/133 and whose disk has a
closure copy in that cavity). The rebuild keeps the faces it shares with the rest of the heart
bit-identical (an annulus with an inner loop on the lumen and an outer loop on the exterior)
and replaces the stub by

* ring stations along the stub axis, from just beyond the interface to a planar cut normal to
  the axis at the old end; the ring edge grows from the interface edge by at most ``growth``
  per station to ``end_edge_mm``; each ring has at least ``min_ring_nodes`` nodes;
* lumen rings on the old lumen (rays in the station plane), scaled so the polygon area equals
  the old section area; outer rings at the smoothed old wall thickness (at least
  ``min_thickness_mm``);
* lumen and outer surfaces zipped ring to ring, a planar end annulus, a new planar cap disk
  (same id, plus its closure copy for a vein);
* a TetGen fill of that closed shell with its boundary kept (no Steiner points on it).

``vessel_end_nodes`` of the stub become the new end rings (lumen and outer)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import aorta as A
from . import cap_triangulation as CT
from . import joint_vessel as V
from . import vessel_table as VT
from .cap_gate import CapGateParameters
from .joint_remesh import boundary_faces, boundary_self_intersections, revert_crossing_nodes


@dataclass
class StubParameters:
    pinhole_max_nodes: int = 6  # extra interface loops this small are pinholes (repaired)
    pinhole_rounds: int = 4
    end_edge_mm: float = 4.5
    growth: float = 1.3
    min_ring_nodes: int = 14
    start_margin_mm: float = 1.0
    min_thickness_mm: float = 1.0
    switches: str = "pYq1.4"
    label: int = 40
    debug_path: str | None = None
    cut_offset_mm: float = 1.0
    end_inset_mm: float = 0.5
    end_at: str = "centroid"
    flatten_interface: bool = True
    flatten_surface_nodes: bool = False


# Rebuild attempts of one stub, in order. The first ten (trim 1.0 mm past the interface, first ring
# 1-6 mm beyond it, surface nodes kept then flattened) are the earlier sequence; the rungs with a
# deeper trim run only when all of them failed. A funnel-shaped stub (PV4 of case 250) leaves a
# ragged interface that the first strip crosses at every margin; trimming 2-3 mm deeper moves the
# interface past that flare. The outcome is not monotone in either parameter, so the ladder is a
# search with the shell self-intersection test of TetGen as the oracle, not a fix by margin alone.
START_MARGINS_MM = (1.0, 2.0, 3.0, 4.5, 6.0)
CUT_OFFSETS_MM = (1.0, 2.0, 3.0)


def rebuild_attempts():
    """(cut_offset_mm, start_margin_mm, flatten_surface_nodes) in the order they are tried."""
    return [
        (cut, margin, surf)
        for cut in CUT_OFFSETS_MM
        for surf in (False, True)
        for margin in START_MARGINS_MM
    ]


def repeated_triangles(mesh):
    """Triangles listed more than once within one surface id (any winding): the contract's
    ``surface_overlaps`` defect, which TetGen does not notice."""
    k = np.sort(np.asarray(mesh["triangles"]), 1)
    s = np.asarray(mesh["surface_ids"])
    key = np.c_[s, k]
    _, cnt = np.unique(key, axis=0, return_counts=True)
    return int((cnt > 1).sum())


def _crossings(x, cells):
    return len(boundary_self_intersections({"nodes": np.asarray(x) * 1e-3, "cells": cells}))


def flatten_keeping_surface_clean(x, cells, nodes, frozen, **kwargs):
    """``joint_vessel.flatten_bumps`` that never adds boundary self-intersections. All bumps are
    flattened first (the earlier result when that adds no crossing); otherwise the list is
    halved recursively and each part is kept only if it adds none, so the bumps whose
    flattening crosses a neighboring wall stay and the others are still flattened.
    Returns (x, moved list, kept) with ``kept`` False when some bump was refused."""
    nodes = list(nodes)
    all_kept = True

    def go(x, nodes, before, depth):
        nonlocal all_kept
        y, moved = V.flatten_bumps(x, cells, nodes, frozen, **kwargs)
        n = _crossings(y, cells)
        if n <= before:
            return y, moved, n
        all_kept = False
        if len(nodes) == 1 or depth == 0:
            return np.array(x, float), [], before
        h = len(nodes) // 2
        y1, m1, n1 = go(x, nodes[:h], before, depth - 1)
        y2, m2, n2 = go(y1, nodes[h:], n1, depth - 1)
        return y2, m1 + m2, n2

    x0 = np.array(x, float)
    y, moved, _ = go(x0, nodes, _crossings(x0, cells), 5)
    return y, moved, all_kept


def repair_bumps_keeping_surface_clean(x, cells, nodes, frozen):
    """``joint_vessel.repair_bumps`` that is dropped (mesh unchanged, ``reverted`` in its report)
    when it would raise the number of boundary self-intersections."""
    x2, c2, rep = V.repair_bumps(x, cells, nodes, frozen)
    if _crossings(x2, c2) <= _crossings(x, cells):
        return x2, c2, rep
    return (
        np.array(x, float),
        np.asarray(cells),
        {**rep, "reverted": "would add boundary crossings"},
    )


def relax_keeping_surface_clean(x, cells, frozen, is_heart, *args, **kwargs):
    """``joint_vessel.relax_slivers`` that never adds boundary self-intersections.

    The relaxation moves boundary nodes inside their tangent plane; where two vessel walls lie
    closer than that move (case 250 v6: PA and the aortic root, PV3, PV4) the surfaces cross,
    which TetGen and the quality floor do not notice. When the free relaxation raises the number
    of self-intersecting boundary faces the nodes of the crossing faces are put back (up to six
    rounds, keeping every tetrahedron positive), and when crossings or an inverted tetrahedron
    remain, nothing moves. Returns (x, report, mode) with mode ``free`` (the earlier result,
    always taken when it adds no crossing), ``crossing-nodes-reverted`` or ``none``."""

    def crossings(y):
        return _crossings(y, cells)

    x = np.asarray(x, float)
    before = crossings(x)
    x1, rr = V.relax_slivers(x, cells, frozen, is_heart, *args, **kwargs)
    if crossings(x1) <= before:
        return x1, rr, "free"
    xr = revert_crossing_nodes(x, x1, cells, before)  # keep the rest of the relaxation
    if xr is not None:
        moved = np.flatnonzero(np.any(xr != x, axis=1))
        return xr, {**rr, "moved_nodes": moved.tolist()}, "crossing-nodes-reverted"
    return x.copy(), {"moved_nodes": []}, "none"


def rebuild_stub_robust(
    mesh: dict, group: str, debug_path: str | None = None, log=print, table=None
):
    """``rebuild_stub`` over ``rebuild_attempts``: the first attempt that builds is returned with
    its parameters in the report (``cut_offset_mm`` only when it is not the default). An interface
    that is not a cross-section annulus is independent of the attempt and raises at once (see
    ``is_interface_error``); an attempt whose result repeats a triangle within a surface is a
    failed attempt (``repeated_triangles``); when every attempt fails the last error is raised."""
    last = None
    for cut, margin, surf in rebuild_attempts():
        try:
            out, rep = rebuild_stub(
                mesh,
                group,
                StubParameters(
                    debug_path=debug_path,
                    start_margin_mm=margin,
                    flatten_surface_nodes=surf,
                    cut_offset_mm=cut,
                ),
                table=table,
            )
        except ValueError as err:
            log(group, "cut", cut, "margin", margin, surf, "failed:", str(err)[:90])
            if is_interface_error(err):
                raise
            last = err
            continue
        extra = repeated_triangles(out) - repeated_triangles(mesh)
        if extra > 0:  # the contract's surface_overlaps check, per attempt rather than at the end
            log(group, "cut", cut, "margin", margin, surf, f"failed: {extra} repeated triangle(s)")
            last = ValueError(f"{group}: rebuilt surface repeats {extra} triangle(s)")
            continue
        rep["start_margin_mm"] = margin
        rep["flatten_surface_nodes"] = surf
        if cut != StubParameters.cut_offset_mm:
            rep["cut_offset_mm"] = cut
        return out, rep
    raise ValueError(f"{group}: no stub rebuild attempt worked ({last})") from last


def _sorted_keys(f):
    return [tuple(k) for k in np.sort(f, 1).tolist()]


def _frame(t):
    e1 = np.cross(t, [1.0, 0, 0])
    if np.linalg.norm(e1) < 0.3:
        e1 = np.cross(t, [0, 1.0, 0])
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(t, e1)


def _poly_area(p, t):
    c = p.mean(0)
    return 0.5 * abs(np.sum(np.cross(p - c, np.roll(p, -1, 0) - c) @ t))


def _orient_like(new, ref_faces):
    """Flip ``new`` triangles so that edges shared with ``ref_faces`` run opposite (consistent
    orientation of one surface)."""
    ref = {
        (int(a), int(b)) for f in ref_faces for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))
    }
    votes = 0
    for f in new:
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            if (int(a), int(b)) in ref:
                votes -= 1
            elif (int(b), int(a)) in ref:
                votes += 1
    return new if votes >= 0 else new[:, [0, 2, 1]]


def zip_by_angle(x, loop_a, loop_b, centre, t):
    """Strip triangles between two loops around an axis, merged in angle order (robust for a
    jagged loop whose nodes go back and forth along the axis)."""
    e1, e2 = _frame(t)

    def ang(lp):
        v = x[lp] - centre
        a = np.unwrap(np.arctan2(v @ e2, v @ e1))
        return a if a[-1] > a[0] else None

    a, b = list(loop_a), list(loop_b)
    ta = ang(a)
    if ta is None:
        a = a[::-1]
        ta = ang(a)
    tb = ang(b)
    if tb is None:
        b = b[::-1]
        tb = ang(b)
    ta, tb = ta - ta[0], tb - tb[0]
    # start b at the node closest in angle to a[0]
    v0 = x[a[0]] - centre
    th0 = np.arctan2(v0 @ e2, v0 @ e1)
    vb = x[b] - centre
    k = int(np.argmin(np.abs(np.angle(np.exp(1j * (np.arctan2(vb @ e2, vb @ e1) - th0))))))
    b = b[k:] + b[:k]
    tb = ang(b)
    tb = tb - tb[0]
    ta = np.r_[ta, 2 * np.pi]
    tb = np.r_[tb, 2 * np.pi]
    i = j = 0
    na, nb = len(a), len(b)
    out = []
    while i < na or j < nb:
        if j >= nb or (i < na and ta[i + 1] <= tb[j + 1]):
            out.append((a[i % na], a[(i + 1) % na], b[j % nb]))
            i += 1
        else:
            out.append((a[i % na], b[(j + 1) % nb], b[j % nb]))
            j += 1
    return np.array(out, np.int64)


def _crossing(X, faces):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(X, faces))
    ms.compute_selection_by_self_intersections_per_face()
    return np.flatnonzero(ms.current_mesh().face_selection_array())


def repair_strip(X, strip, others, rounds=40):
    """Edge flips inside a zipped strip (quads of two strip triangles) that reduce the number of
    self-intersecting faces of ``strip`` + ``others``. Returns (strip, crossings left)."""
    strip = np.array(strip)
    sel = _crossing(X, np.vstack([strip, others]))
    for _ in range(rounds):
        bad = sel[sel < len(strip)]
        if not len(sel):
            break
        if not len(
            bad
        ):  # crossings involve only the other faces' neighbors: try all strip faces near them
            bad = np.arange(len(strip))
        improved = False
        for i in bad:
            for j in range(len(strip)):
                sh = set(strip[i].tolist()) & set(strip[j].tolist())
                if j == i or len(sh) != 2:
                    continue
                a = next(v for v in strip[i] if v not in sh)
                b = next(v for v in strip[j] if v not in sh)
                u, w = list(sh)
                ti = strip[i].tolist()
                # keep orientation: (a, u, w) order as in strip[i]
                k = ti.index(a)
                u, w = ti[(k + 1) % 3], ti[(k + 2) % 3]
                trial = strip.copy()
                trial[i] = (a, u, b)
                trial[j] = (a, b, w)
                s2 = _crossing(X, np.vstack([trial, others]))
                if len(s2) < len(sel):
                    strip, sel, improved = trial, s2, True
                    break
            if improved:
                break
        if not improved:
            break
    return strip, len(sel)


def cap_and_lumen(group, table=None):
    """Cap and lumen surface ids of a stub group (venous, pulmonary or the aortic stub) in the
    vessel ``table`` (default: ``vessel_table.DEFAULT``)."""
    return (table or VT.DEFAULT).cap_and_lumen(group)


INTERFACE_ERRORS = (": interface has ", ": interface folds ")


def is_interface_error(err):
    """True when ``rebuild_stub`` failed because the group's interface with the rest of the heart
    is not a cross-section annulus (not a free tube); such a failure does not depend on the
    start margin."""
    return any(k in str(err) for k in INTERFACE_ERRORS)


def interface_report(mesh, group, label=40):
    """Interface of a stub group with the rest of the heart: face area (mm2) by neighbor
    ``label/group`` and the number of boundary loops of the interface."""
    x = np.asarray(mesh["nodes"], float) * 1e3
    c, labels, groups = mesh["cells"], mesh["labels"], mesh["groups"]
    gm = (groups == group) & (labels == label)
    faces = ((1, 2, 3), (0, 3, 2), (0, 1, 3), (0, 2, 1))
    fk = np.concatenate([np.sort(c[:, list(k)], 1) for k in faces])
    own = np.tile(np.arange(len(c)), 4)
    u, inv = np.unique(fk, axis=0, return_inverse=True)
    inv = inv.ravel()
    o = np.argsort(inv, kind="stable")
    q = np.flatnonzero(inv[o][1:] == inv[o][:-1])
    a, b = own[o[q]], own[o[q + 1]]
    sel = gm[a] ^ gm[b]
    other = np.where(gm[a[sel]], b[sel], a[sel])
    tri = u[inv[o[q]]][sel]
    area = 0.5 * np.linalg.norm(
        np.cross(x[tri[:, 1]] - x[tri[:, 0]], x[tri[:, 2]] - x[tri[:, 0]]), axis=1
    )
    by = {}
    for k, ar in zip((f"{labels[i]}/{groups[i]}" for i in other), area, strict=True):
        by[k] = by.get(k, 0.0) + float(ar)
    return {
        "cells": int(gm.sum()),
        "interface_area_mm2": {k: round(v, 1) for k, v in sorted(by.items(), key=lambda t: -t[1])},
        **_edge_loops(tri),
    }


def _edge_loops(tri):
    """Boundary loops of a face set as connected components of its once-used edges, and the
    number of edges used by more than two faces (folds); robust where the set is not manifold."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if not len(tri):
        return {"interface_loops": 0, "interface_fold_edges": 0}
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), 1)
    u, cnt = np.unique(e, axis=0, return_counts=True)
    b = u[cnt == 1]
    if not len(b):
        return {"interface_loops": 0, "interface_fold_edges": int((cnt > 2).sum())}
    nodes, inv = np.unique(b, return_inverse=True)
    inv = inv.reshape(-1, 2)
    adj = coo_matrix((np.ones(len(b)), (inv[:, 0], inv[:, 1])), shape=(len(nodes),) * 2)
    return {
        "interface_loops": int(connected_components(adj, directed=False)[0]),
        "interface_fold_edges": int((cnt > 2).sum()),
    }


def rebuild_stub(mesh: dict, group: str, p: StubParameters | None = None, log=print, table=None):
    """Rebuild one stub of ``mesh`` (npz dict, nodes in metres). Returns (new mesh dict,
    report); node ids of the kept nodes are preserved in order, new nodes are appended
    (``source_node`` in the result maps to the input ids, -1 for new)."""
    import tetgen

    p = p or StubParameters()
    x = mesh["nodes"] * 1e3
    c, labels, groups = mesh["cells"], mesh["labels"], mesh["groups"]
    T, S, CC = mesh["triangles"], mesh["surface_ids"], mesh["closure_copy"]
    cap_id, lum_id = cap_and_lumen(group, table)
    lum_nodes = set(np.unique(T[lum_id == S]).tolist())
    tag = {k: s for k, s in zip(_sorted_keys(T), S.tolist(), strict=True)}

    def interface(gm):
        absorbed = 0
        for _ in range(p.pinhole_rounds + 1):
            gm, iface, own, loops, absorbed = _annulus(gm, absorbed)
            if len(loops) <= 2:
                break
            # pinholes: a loop of at most ``pinhole_max_nodes`` beyond the lumen rim and the
            # outer rim is a face of a rebuilt cell that lies on the mesh boundary inside the
            # annulus (a cut cell touching the exterior or a neighboring wall); that cell stays
            loops = sorted(loops, key=len, reverse=True)
            extra = [lp for lp in loops[2:] if len(lp) <= p.pinhole_max_nodes]
            if len(extra) != len(loops) - 2:
                break
            for lp in extra:
                gm = gm & ~(np.isin(c, lp).sum(1) >= 3)
        if len(loops) != 2:
            raise ValueError(f"{group}: interface has {len(loops)} loops, expected 2")
        inner = next(np.asarray(lp) for lp in loops if all(v in lum_nodes for v in lp))
        outer = next(np.asarray(lp) for lp in loops if not all(v in lum_nodes for v in lp))
        return gm, iface, own, inner, outer, absorbed

    def _annulus(gm, absorbed):
        for _ in range(8):  # a manifold annulus: absorb label-40 cells at folds
            bg, _ = boundary_faces(c[gm])
            bh, _ = boundary_faces(c[~gm])
            kh = set(_sorted_keys(bh))
            is_if = np.array([k in kh for k in _sorted_keys(bg)])
            iface, own = bg[is_if], bg[~is_if]
            ek = np.sort(np.concatenate([iface[:, [0, 1]], iface[:, [1, 2]], iface[:, [2, 0]]]), 1)
            u_, cnt_ = np.unique(ek, axis=0, return_counts=True)
            bad_n = np.unique(u_[cnt_ > 2])
            if not len(bad_n):
                break
            add = ~gm & (labels == p.label) & np.isin(c, bad_n).any(1)
            if not add.any():
                raise ValueError(f"{group}: interface folds at non-vessel cells")
            absorbed += int(add.sum())
            gm = gm | add
        return gm, iface, own, V.boundary_loops(iface), absorbed

    g_all = (groups == group) & (labels == p.label)
    _, _, own_all, inner0, _, _ = interface(g_all)
    own_tag = np.array([tag.get(k, 1) for k in _sorted_keys(own_all)])
    l_old, o_old = own_all[own_tag == lum_id], own_all[own_tag != lum_id]
    cap_nodes = np.unique(T[cap_id == S])
    c0, c1 = x[inner0].mean(0), x[cap_nodes].mean(0)
    t = (c1 - c0) / np.linalg.norm(c1 - c0)
    # trim: rebuild only the cells wholly beyond a transverse plane past the old interface
    s_cell = ((x[c] - c0) @ t).min(1)
    s_cut = float(((x[inner0] - c0) @ t).max()) + p.cut_offset_mm
    gm, iface, own, inner, outer, absorbed = interface(g_all & (s_cell > s_cut))
    flattened = 0
    if p.flatten_interface:
        # interface nodes used only by kept stub cells slide along the axis onto the cut plane
        # (bounded by the quality floor), so the shell starts from a near-planar annulus
        x = x.copy()
        kept_stub = g_all & ~gm
        other = np.zeros(len(x), bool)
        other[np.unique(c[~g_all])] = True
        cand = np.setdiff1d(np.unique(iface), np.flatnonzero(other))
        cand = np.setdiff1d(cand, mesh["vessel_end_nodes"])
        if not p.flatten_surface_nodes:  # surface nodes stay: cavity and lumen volume
            cand = np.setdiff1d(cand, np.unique(T))
        star = np.flatnonzero(kept_stub | gm)
        for v in cand:
            sv = (x[v] - c0) @ t
            st = star[(c[star] == v).any(1)]
            for lam in (1.0, 0.6, 0.3):
                old_v = x[v].copy()
                x[v] = old_v + lam * (s_cut - sv) * t
                if V._quality_ok(x, c[st[kept_stub[st]]], 4.0, 0.04)[0].all():
                    flattened += 1
                    break
                x[v] = old_v
    e1, e2 = _frame(t)
    s_if = (x[np.r_[inner, outer]] - c0) @ t
    # the new cut: normal to the axis, inside the old stub on every side (an old cap may be tilted)
    s0 = s_if.max() + p.start_margin_mm
    s_cap = (x[cap_nodes] - c0) @ t
    # planar cut normal to the axis; at the cap centroid the wedges of a tilted old cap cancel
    # (cavity volume kept), "inside" keeps the cut inside the old stub on every side
    s_end = float(s_cap.mean() if p.end_at == "centroid" else s_cap.min() - p.end_inset_mm)
    if s_end - s0 < 2.0:
        raise ValueError(f"{group}: stub too short ({s_end - s0:.1f} mm beyond the interface)")
    e0 = float(np.linalg.norm(x[inner] - x[np.roll(inner, -1)], axis=1).mean())
    # station spacing graded from e0 by `growth`, capped at end_edge_mm, fitted to the length
    ds, e = [], e0
    while sum(ds) < s_end - s0:
        e = min(e * p.growth, p.end_edge_mm)
        ds.append(e)
    ds = np.array(ds) * (s_end - s0) / sum(ds)
    stations = s0 + np.r_[0.0, np.cumsum(ds)]
    edges = np.r_[min(e0 * p.growth, p.end_edge_mm), ds]
    tri_l, tri_o = x[l_old], x[o_old]
    rings_l, rings_o, rep_st = [], [], []
    thick_prev = None
    for s, ed in zip(stations, edges, strict=True):
        cen = c0 + s * t
        loop = None
        # the old lumen ends at the cut: sample just inside
        for back in (0.0, 0.5, 1.0, 1.5, 2.5, 3.5):
            loop = A.section_polygon(x, l_old, cen - back * t, t, reach=40)
            if loop is not None:
                break
        if loop is not None:
            area = A.polygon_metrics(loop, t)["area_mm2"]
            off = loop.mean(0) - cen
            cen = cen + off - (off @ t) * t
        r_guess = np.sqrt(area / np.pi) if loop is not None else None
        if r_guess is None:
            raise ValueError(f"{group}: no lumen section at station {s:.1f} mm")
        n = max(p.min_ring_nodes, round(2 * np.pi * r_guess / ed))
        th = np.linspace(0, 2 * np.pi, n, endpoint=False)
        u = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        rl = V._ray_hits(cen - back * t, u, tri_l)
        rl = np.where(np.isfinite(rl), rl, r_guess)
        ro = V._ray_hits(cen - back * t, u, tri_o)
        tw = np.where(np.isfinite(ro) & (ro > rl), ro - rl, np.nan)
        tw_m = float(np.nanmedian(tw)) if np.isfinite(tw).any() else (thick_prev or 2.0)
        tw = np.where(np.isfinite(tw), tw, tw_m)
        tw = np.maximum(0.5 * (tw + tw_m), p.min_thickness_mm)  # half-way to the median: smooth
        thick_prev = tw_m
        ring = cen + rl[:, None] * u
        f = np.sqrt(area / _poly_area(ring, t))
        rl = rl * f
        rings_l.append(cen + rl[:, None] * u)
        rings_o.append(cen + (rl + tw)[:, None] * u)
        rep_st.append(
            dict(
                s_from_junction_mm=round(float(s - s_if.max()), 2),
                s_from_cut_mm=round(float(s_end - s), 2),
                nodes=n,
                area_mm2=round(float(area), 2),
                thickness_median_mm=round(tw_m, 2),
                edge_mm=round(float(ed), 2),
            )
        )
    # node table: keep every node not used only by removed cells/triangles
    n0 = len(x)
    new_x = []
    ids_l, ids_o = [], []
    k = n0
    for rl_, ro_ in zip(rings_l, rings_o, strict=True):
        ids_l.append(np.arange(k, k + len(rl_)))
        k += len(rl_)
        ids_o.append(np.arange(k, k + len(ro_)))
        k += len(ro_)
        new_x += [rl_, ro_]
    X = np.vstack([x, *new_x])
    cz = c0 + stations[0] * t
    surf_l = [zip_by_angle(X, inner, ids_l[0], cz, t)]
    surf_o = [zip_by_angle(X, outer, ids_o[0], cz, t)]
    for a, b in zip(range(len(ids_l) - 1), range(1, len(ids_l)), strict=True):
        surf_l.append(V.zip_loops(X[ids_l[a]], ids_l[a], X[ids_l[b]], ids_l[b]))
        surf_o.append(V.zip_loops(X[ids_o[a]], ids_o[a], X[ids_o[b]], ids_o[b]))
    end_ann = V.zip_loops(X[ids_l[-1]], ids_l[-1], X[ids_o[-1]], ids_o[-1])
    rest_l, rest_o = np.vstack(surf_l[1:]), np.vstack(surf_o[1:])
    surf_l[0], _left_l = repair_strip(X, surf_l[0], np.vstack([iface, surf_o[0], rest_l, rest_o]))
    surf_o[0], _left_o = repair_strip(X, surf_o[0], np.vstack([iface, surf_l[0], rest_l, rest_o]))
    surf_l, surf_o = np.vstack(surf_l), np.vstack(surf_o)
    plc = np.vstack([iface, surf_l, surf_o, end_ann])
    ek = np.sort(np.concatenate([plc[:, [0, 1]], plc[:, [1, 2]], plc[:, [2, 0]]]), 1)
    _, cnt = np.unique(ek, axis=0, return_counts=True)
    if (cnt != 2).any():
        u_, c_ = np.unique(ek, axis=0, return_counts=True)
        badk = {tuple(r) for r in u_[c_ != 2].tolist()}
        for name, part in (
            ("iface", iface),
            ("lumen", surf_l),
            ("outer", surf_o),
            ("end", end_ann),
        ):
            pk = np.sort(np.concatenate([part[:, [0, 1]], part[:, [1, 2]], part[:, [2, 0]]]), 1)
            log(name, sum(tuple(r) in badk for r in pk.tolist()), [r for r in badk][:3])
        log("inner", inner.tolist()[:80], "outer", outer.tolist()[:80])
        raise ValueError(f"{group}: stub shell not closed (edge use {np.bincount(cnt).tolist()})")
    used, inv = np.unique(plc, return_inverse=True)
    try:
        nodes, elems = tetgen.TetGen(X[used], inv.reshape(-1, 3)).tetrahedralize(
            switches=p.switches + "Q"
        )[:2]
    except RuntimeError as err:
        if p.debug_path:
            np.savez(
                p.debug_path,
                X=X,
                iface=iface,
                lumen=surf_l,
                outer=surf_o,
                end=end_ann,
                axis=t,
                c0=c0,
                s0=s0,
                s_end=s_end,
                s_cut=s_cut,
                inner=inner,
                outer_loop=outer,
                n_input_nodes=n0,
            )
        raise ValueError(f"{group}: TetGen failed on the stub shell ({err})") from err
    nodes, elems = np.asarray(nodes), np.asarray(elems, np.int64)
    gid = np.r_[used, len(X) + np.arange(len(nodes) - len(used))]
    X = np.vstack([X, nodes[len(used) :]])
    new_cells = gid[elems]
    pp = X[new_cells]
    vol = np.einsum(
        "ij,ij->i", np.cross(pp[:, 1] - pp[:, 0], pp[:, 2] - pp[:, 0]), pp[:, 3] - pp[:, 0]
    )
    new_cells[vol < 0] = new_cells[vol < 0][:, [1, 0, 2, 3]]
    # surfaces: drop old lumen faces of the stub, the old cap and its closure copy
    own_t = np.array([tag.get(k, 1) for k in _sorted_keys(own)])
    old_l = set(_sorted_keys(own[own_t == lum_id]))
    old_cap = set(_sorted_keys(T[cap_id == S]))
    drop = np.array([(k_ in old_l) or (k_ in old_cap) for k_ in _sorted_keys(T)])
    lum_ref = T[(lum_id == S) & ~drop & ~CC]
    lum_new = _orient_like(surf_l, lum_ref)
    cap = V.cap_triangles(ids_l[-1])
    cap_rule = "zig-zag strip"
    if CT.quality(X, cap).min() < CapGateParameters().min_quality:
        # the cap gate's floor by construction: the best-quality triangulation of the same loop
        cap = CT.best_triangulation(X, ids_l[-1], np.cross(*(X[cap[0, 1:]] - X[cap[0, 0]])))[0]
        cap_rule = "max-min-quality rim triangulation (zig-zag strip under the cap gate floor)"
    cap = _orient_like(cap, lum_new)  # cavity copy continues the lumen orientation
    old_cap_f = T[cap_id == S]
    old_copy_same = bool(old_cap_f.size) and _same_orientation(T, S, CC, cap_id, lum_id)
    cap_disk = cap if old_copy_same else cap[:, [0, 2, 1]]
    add_t = [lum_new, cap_disk]
    add_s = [np.full(len(lum_new), lum_id), np.full(len(cap), cap_id)]
    add_c = [np.zeros(len(lum_new), bool), np.zeros(len(cap), bool)]
    if lum_id in (130, 131, 132, 133):
        add_t.append(cap)
        add_s.append(np.full(len(cap), lum_id))
        add_c.append(np.ones(len(cap), bool))
    cells = np.vstack([c[~gm], new_cells])
    lab = np.r_[labels[~gm], np.full(len(new_cells), p.label)]
    grp = np.r_[groups[~gm], np.full(len(new_cells), group)].astype(groups.dtype)
    tri = np.vstack([T[~drop], *add_t])
    sid = np.r_[S[~drop], *add_s]
    cc = np.r_[CC[~drop], *add_c]
    old_end = mesh["vessel_end_nodes"]
    ends = np.r_[old_end[~np.isin(old_end, np.unique(c[gm]))], ids_l[-1], ids_o[-1]]
    ends = np.unique(np.r_[ends, np.intersect1d(old_end, np.r_[inner, outer])])
    # compact: drop nodes no longer referenced
    alive = np.zeros(len(X), bool)
    alive[cells.ravel()] = True
    alive[tri.ravel()] = True
    keep = np.flatnonzero(alive)
    remap = -np.ones(len(X), np.int64)
    remap[keep] = np.arange(len(keep))
    src_in = mesh.get("source_node", np.arange(n0))
    src = np.where(keep < n0, np.asarray(src_in)[np.minimum(keep, n0 - 1)], -1)
    out = dict(mesh)
    out.update(
        nodes=X[keep] * 1e-3,
        cells=remap[cells],
        labels=lab,
        groups=grp,
        triangles=remap[tri],
        surface_ids=sid,
        closure_copy=cc,
        vessel_end_nodes=remap[ends[remap[ends] >= 0]],
        source_node=src,
        input_node=np.where(keep < n0, keep, -1),
    )
    rep = dict(
        group=group,
        removed_tets=int(gm.sum()),
        absorbed_neighbour_tets=absorbed,
        interface_nodes_flattened=flattened,
        new_tets=len(new_cells),
        steiner_points=int(len(nodes) - len(used)),
        interface_faces=len(iface),
        loops=[len(inner), len(outer)],
        stations=rep_st,
        cap_faces=len(cap),
        cap_rule=cap_rule,
    )
    log(group, {k_: v for k_, v in rep.items() if k_ != "stations"})
    return out, rep


def _same_orientation(T, S, CC, cap_id, cav_id):
    """Whether the old cap disk has the same winding as its closure copy in the cavity."""
    cap = T[cap_id == S]
    cp = T[(cav_id == S) & CC]
    if not len(cp):
        return True
    keys = {tuple(sorted(f)): tuple(f) for f in cp.tolist()}
    for f in cap.tolist():
        g = keys.get(tuple(sorted(f)))
        if g is not None:
            i = g.index(f[0])
            return (g[(i + 1) % 3]) == f[1]
    return True
