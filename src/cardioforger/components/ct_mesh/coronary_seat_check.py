"""Seating fit check of the coronary trees on a heart with vessel-entry bores.

Seats the raw centerline graphs (hash-checked) with anchors per tree by surface id and the
in-bore stretches pinned on the bore axes (``coronary_graph.bore_pins``, faded over
``pin_blend_mm``; 0 = no fade), then reports per bore: the seated vessel's fit in the
inscribed circle (gate ``vessel_fit`` >= ``min_fit_mm`` along the bore length), the bend
outside the wall (largest curvature x vessel radius within ``bend_window_mm`` of the bore),
the displacement of the first ``near_mm`` outside the wall against the raw course and the
smallest tissue gap there; per tree the entry-penetration numbers of the tube surface.

Usage: python -m cardioforger.components.ct_mesh.coronary_seat_check CONFIG OUT_DIR
CONFIG (json): heart, bores_json, graphs {name: {path, sha256}}, anchors {name: [surface ids]},
pins [names], pin_blend_mm, hold_terminal_mm (the terminal window of every declared vessel end
held as generated: graph distance from the end along the trunk), optional seat
(SeatParameters fields), voxel_mm, min_fit_mm,
max_curvature_x_radius (bend gate, default 0.5: pass when the bend outside the wall is at most
this), pin_extra_radii (pins also cover the terminal rule's straight stretch, bore length + this
x vessel radius; default 0 = in-bore only), openings_json (stub end rings: list of
{c, axis, r_in, tree}; the seated vessel's pose there is reported, ``ring_rows``) and
cs_stub_json (a pipeline ``cs_stub.json``: drops the bore the stub replaced and adds its end
ring)."""

from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import coronary_graph as G

ENTRY_WALL_MM = 2.0  # entry exemption of the tube surface near an anchor (as the j2 gates)


def solid_mask(mesh, voxel_mm=0.3, reuse=None):
    """Voxel mask of the heart's solid (tissue, filled cavities, closed surfaces) on a grid of the
    mesh plus 12 mm: returns (grid, mask). ``reuse``: the ``MeshReuse`` of ``mesh``."""
    from cardioforger.components.ct_mesh import joint_fat as F
    from cardioforger.components.ct_mesh import joint_remesh as J

    x = mesh["nodes"] * 1e3
    g = F.Grid(x.min(0) - 12, x.max(0) + 12, voxel_mm)
    cons = J.constraints(mesh, reuse=reuse)
    tissue = F.voxelize_surface(g, x, cons["btri"])
    barrier = F.rasterise_triangles(g, x, mesh["triangles"][~cons["on_face"]])
    solid = F.filled_heart(tissue, barrier) | F.solid_heart(
        g, x, mesh["triangles"], mesh["surface_ids"]
    )
    return g, solid


def solid_field(mesh, voxel_mm=0.3, max_distance_mm=None):
    g, solid = solid_mask(mesh, voxel_mm)
    return G.SolidField(g.lo, g.h, solid, max_distance_mm=max_distance_mm)


def crop_field(lo, h, solid, centre_mm, half_width_mm, max_distance_mm):
    """``SolidField`` of the box of ``half_width_mm`` around ``centre_mm`` cut from a solid mask.
    Where the nearest tissue is inside the box (always within ``half_width_mm`` less the distance
    to the box edge) the values are those of the whole grid; farther out they can only be larger,
    which a caller using it within ``half_width_mm`` minus the clearance it asks for never sees."""
    lo = np.asarray(lo, float)
    i0 = np.maximum(np.floor((np.asarray(centre_mm) - half_width_mm - lo) / h).astype(int), 0)
    i1 = np.minimum(
        np.ceil((np.asarray(centre_mm) + half_width_mm - lo) / h).astype(int) + 1, solid.shape
    )
    box = solid[i0[0] : i1[0], i0[1] : i1[1], i0[2] : i1[2]]
    return G.SolidField(lo + i0 * h, h, box, max_distance_mm=max_distance_mm)


def solid_field_near(
    mesh, centre_mm, half_width_mm=45.0, voxel_mm=0.3, max_distance_mm=30.0, reuse=None
):
    """Solid field of a box around ``centre_mm`` (the whole-heart mask is built, the distance map
    only for the box: minutes less than ``solid_field`` when the question is local)."""
    g, solid = solid_mask(mesh, voxel_mm, reuse=reuse)
    return crop_field(g.lo, g.h, solid, centre_mm, half_width_mm, max_distance_mm)


def load_graph(entry):
    h = hashlib.sha256(Path(entry["path"]).read_bytes()).hexdigest()
    if h != entry["sha256"]:
        raise ValueError(f"hash mismatch: vessel graph {entry['path']}")
    z = np.load(entry["path"])
    return G.Graph(z["points"], z["radius"], z["edges"])


def bores_from_report(path):
    """Read venous bores from an older report or a rule-placed opening report."""
    report = json.loads(Path(path).read_text())
    bores = report["bores"] if "bores" in report else report["vein"]["bores"]
    out = []
    for b in bores:
        pl = b.get("plan", {})
        out.append(
            dict(
                c_in=np.array(b["centre_in_mm"]), c_out=np.array(b["centre_out_mm"]),
                shift=np.array(pl.get("shift", [0.0, 0.0, 0.0])),
                radius_mm=b["inscribed_radius_mm"], r_in=b["inscribed_radius_mm"],
                surface=int(b.get("surface_id", 2401)),
            )
        )  # fmt: skip
    return out


def _curvature_x_radius(g: G.Graph, nodes, span_mm=1.0):
    """Largest bend x radius over ``nodes``: the turning angle between the chords to the
    graph neighbors about ``span_mm`` away on either side, per ``span_mm`` (a 1 mm chord
    keeps the 0.3 mm resampling noise out)."""
    if not len(nodes):
        return 0.0, -1
    dist = G.dijkstra(g.adjacency(), indices=nodes, limit=1.5 * span_mm)
    best = (0.0, -1)
    for k, i in enumerate(nodes):
        nb = np.flatnonzero(np.isfinite(dist[k]) & (dist[k] >= 0.8 * span_mm))
        if len(nb) < 2:
            continue
        v = g.points[nb] - g.points[i]
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        c = v @ v.T
        if c.min() > 0:  # chords on one side only (a graph end): no bend defined
            continue
        ang = np.pi - np.arccos(np.clip(c.min(), -1, 1))
        best = max(best, (float(ang / span_mm * g.radius[i]), int(i)))
    return best


def bore_rows(raw: G.Graph, seated: G.Graph, bores, field, near_mm=10.0, bend_window_mm=15.0):
    rows = []
    comp = G.connected_components(raw.adjacency(), directed=False)[1]
    for b in bores:
        c_in, c_out = b["c_in"] + b["shift"], b["c_out"] + b["shift"]
        length = float(np.linalg.norm(c_out - c_in))
        a = (c_out - c_in) / length
        idx, _ = G.bore_pins(raw, [dict(b, radius_mm=3 * b["r_in"])])
        cid = comp[idx[0]] if len(idx) else -1
        q = seated.points - c_in
        s = q @ a
        perp = np.linalg.norm(q - np.outer(s, a), axis=1)
        inb = (comp == cid) & (s >= 0) & (s <= length) & (perp < 3 * b["r_in"])
        fit = float(np.min(b["r_in"] - perp[inb] - seated.radius[inb])) if inb.any() else None
        d = G.dijkstra(
            raw.adjacency(), indices=np.flatnonzero(inb), min_only=True, limit=bend_window_mm
        )
        win = np.flatnonzero(np.isfinite(d) & ~inb)
        near = win[d[win] <= near_mm]
        disp = np.linalg.norm(seated.points - raw.points, axis=1)
        kr, ki = _curvature_x_radius(seated, win)
        kr0, _ = _curvature_x_radius(raw, win)
        rows.append(
            dict(
                c_in=np.round(b["c_in"], 2).tolist(), inscribed_mm=b["r_in"],
                in_bore_nodes=int(inb.sum()), vessel_fit_mm=fit,
                max_curvature_x_radius=kr, raw_max_curvature_x_radius=kr0,
                at_graph_mm_from_bore=float(d[ki]) if ki >= 0 else None,
                near_displacement_max_mm=float(disp[near].max()) if len(near) else 0.0,
                near_displacement_mean_mm=float(disp[near].mean()) if len(near) else 0.0,
                near_tissue_gap_min_mm=(
                    float((field(seated.points[near]) - seated.radius[near]).min())
                    if len(near) else None
                ),
            )
        )  # fmt: skip
    return rows


def _end_radius(graph, b):
    """Radius of the graph end nearest the opening's center."""
    deg = np.bincount(graph.edges.ravel(), minlength=len(graph.points))
    ends = np.flatnonzero(deg == 1)
    c = 0.5 * (np.asarray(b["c_in"]) + np.asarray(b["c_out"])) + np.asarray(b.get("shift", 0))
    return float(graph.radius[ends[np.argmin(np.linalg.norm(graph.points[ends] - c, axis=1))]])


def ring_rows(seated: G.Graph, rings, kr_max=0.5, window_mm=15.0, chord_mm=2.0):
    """Pose of the seated vessel at stub end rings: the graph end nearest the ring center, its
    offset from the center, the angle of the first ``chord_mm`` against the ring axis, calibre
    against the ring's inscribed radius and the bend within ``window_mm`` (gate ``kr_max``)."""
    rows = []
    deg = np.bincount(seated.edges.ravel(), minlength=len(seated.points))
    ends = np.flatnonzero(deg == 1)
    adj = seated.adjacency()
    for o in rings:
        c, a = np.asarray(o["c"], float), np.asarray(o["axis"], float)
        e = ends[np.argmin(np.linalg.norm(seated.points[ends] - c, axis=1))]
        d = G.dijkstra(adj, indices=[e], limit=window_mm)[0]
        win = np.flatnonzero(np.isfinite(d))
        far = win[np.argmin(np.abs(d[win] - chord_mm))]
        v = seated.points[far] - seated.points[e]
        ang = float(np.degrees(np.arccos(np.clip(v @ a / np.linalg.norm(v), -1, 1))))
        kr, ki = _curvature_x_radius(seated, win)
        rows.append(
            dict(
                c=np.round(c, 2).tolist(), offset_mm=float(np.linalg.norm(seated.points[e] - c)),
                angle_deg=ang, vessel_radius_mm=float(seated.radius[e]),
                ring_inscribed_mm=o["r_in"],
                calibre_error=float(seated.radius[e] / (o["r_in"] - o.get("margin_mm", 0.15)) - 1),
                max_curvature_x_radius=kr, bend_at_mm=float(d[ki]) if ki >= 0 else None,
                bend_limit=kr_max, gate_bend=bool(kr <= kr_max),
            )
        )  # fmt: skip
    return rows


def run(cfg, out_dir, log=print, *, shared_field=None):
    """Seat the two trees. ``shared_field``: a ``coronary_graph.write_shared_field`` folder of the
    cached field (memory-mapped instead of loaded; the same values, recorded nowhere)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    mesh = dict(np.load(cfg["heart"], allow_pickle=True))
    x = mesh["nodes"] * 1e3
    cache = cfg.get("field_cache")  # npz of the solid field of this heart (G.save_field)
    if cache and Path(cache).exists():
        field = G.load_field(cache, shared=shared_field)
    else:
        field = solid_field(mesh, cfg.get("voxel_mm", 0.3), cfg.get("field_max_distance_mm"))
        if cache:
            G.save_field(cache, field)
    log("field")
    trees = {nm: load_graph(e) for nm, e in cfg["graphs"].items()}
    anchors = {
        nm: x[np.unique(mesh["triangles"][np.isin(mesh["surface_ids"], ids)])]
        for nm, ids in cfg["anchors"].items()
    }
    bores = bores_from_report(cfg["bores_json"])
    if cfg.get("cs_stub_json"):  # the bore a CS stub replaced is no opening any more
        cs = json.loads(Path(cfg["cs_stub_json"]).read_text())
        gone = np.asarray(cs["bore_centre_out_mm"], float)
        bores = [b for b in bores if np.linalg.norm(b["c_out"] - gone) >= 1.0]
    by_tree = {
        nm: [b for b in bores if b["surface"] in cfg["anchors"].get(nm, ())]
        for nm in cfg.get("pins", ())
    }
    extra = cfg.get("pin_extra_radii", 0.0)
    if extra:
        for nm, bs in by_tree.items():
            for b in bs:
                r = _end_radius(trees[nm], b)
                b["pin_length_mm"] = float(np.linalg.norm(b["c_out"] - b["c_in"])) + extra * r
    rings = json.loads(Path(cfg["openings_json"]).read_text()) if cfg.get("openings_json") else []
    if cfg.get("cs_stub_json") and not rings:
        rings = [json.loads(Path(cfg["cs_stub_json"]).read_text())["end_ring"]]
    for o in rings:  # stub end rings: anchors (the tree roots there) and pinned straight stretch
        nm = o["tree"]
        c, a = np.asarray(o["c"], float), np.asarray(o["axis"], float)
        anchors[nm] = np.vstack([anchors.get(nm, np.zeros((0, 3))), c[None]])
        if nm in by_tree and extra and cfg.get("ring_straight_pin", True):
            r = _end_radius(trees[nm], dict(c_in=c, c_out=c, shift=np.zeros(3)))
            by_tree[nm].append(dict(c_in=c, c_out=c + 1e-3 * a, shift=np.zeros(3),
                                    radius_mm=3 * o["r_in"], r_in=o["r_in"], ring=True,
                                    pin_length_mm=extra * r))  # fmt: skip
    hold_measured = cfg.get("hold_measured_venous_windows", False)
    pins = {
        nm: G.bore_pins(trees[nm], [dict(b, radius_mm=b["radius_mm"]) for b in bs])
        for nm, bs in by_tree.items()
        if bs and not (hold_measured and nm == "venous")
    }
    hold = cfg.get("hold_terminal_mm", 0.0)
    if hold_measured:
        from cardioforger.components.ct_mesh import coronary_terminal as T

        ops, over = T.openings_for_heart(cfg["bores_json"], cfg.get("cs_stub_json"))
        pins["venous"] = T.measured_terminal_pins(trees["venous"], ops, over, hold)
    if hold:  # the generator's terminal windows stay as generated (coronary_terminal rule)
        from cardioforger.components.ct_mesh import coronary_terminal as T

        ops, over = T.openings_for_heart(cfg["bores_json"], cfg.get("cs_stub_json"))
        for nm in pins:
            if hold_measured and nm == "venous":
                continue
            g = trees[nm]
            idx, tgt = [pins[nm][0]], [pins[nm][1]]
            for op, ov in zip(ops, over, strict=True):
                end = T.opening_end(g, op, T.TerminalRuleParameters(**ov))
                path, s_ = T._chain_from_end(g, end, hold, through_branches=True)
                idx.append(path[s_ <= hold])
                tgt.append(g.points[path[s_ <= hold]])
            idx, tgt = np.concatenate(idx), np.concatenate(tgt)
            _, first = np.unique(idx, return_index=True)  # bore pins first (on the axis)
            pins[nm] = (idx[first], tgt[first])
    correction = cfg.get("seating_correction")
    parameters = G.SeatParameters(**cfg.get("seat", {}))
    if correction:
        from . import coronary_local_seat as local
        from . import coronary_terminal as T

        seated = {nm: load_graph(entry) for nm, entry in cfg["ordinary_seated_graphs"].items()}
        rep = json.loads(Path(cfg["ordinary_seat_report"]).read_text())
        for nm, graph in seated.items():
            if not np.array_equal(graph.edges, trees[nm].edges) or not np.array_equal(
                graph.radius, trees[nm].radius
            ):
                raise ValueError(
                    "ordinary seating does not have the original coronary graph topology"
                )
        source_path = Path(cfg["source_tree"])
        raw_tree = source_path.read_bytes()
        if hashlib.sha256(raw_tree).hexdigest() != cfg["source_tree_sha256"]:
            raise ValueError("local seating recipe does not match its source tree")
        source_tree = json.loads(raw_tree)
        all_openings, _ = T.openings_for_heart(cfg["bores_json"], cfg["cs_stub_json"])
        seated["venous"] = local.blend_bore_transitions(
            trees["venous"], seated["venous"], all_openings, correction["venous_transitions"]
        )
        fork = correction["arterial_daughters"]
        paths = local.daughter_paths(
            source_tree,
            trees["arterial"],
            side=fork["side"],
            labels=fork["labels"],
            spacing_mm=cfg["source_resample_mm"],
        )
        seated["arterial"], rep["seating_correction"] = local.separate_daughters(
            trees["arterial"],
            seated["arterial"],
            seated["venous"],
            field,
            paths,
            active_arc_mm=fork["active_arc_mm"],
            stretch=parameters.stretch,
            log=log,
        )
        for nm, graph in seated.items():
            initial = trees[nm]
            disp = np.linalg.norm(graph.points - initial.points, axis=1)
            rep[nm]["displacement_mm_p50_p95_max"] = np.percentile(disp, [50, 95, 100]).tolist()
            rep[nm]["length_mm_before_after"] = [initial.length(), graph.length()]
            rep[nm]["lumen_ml_before_after"] = [initial.lumen_ml(), graph.lumen_ml()]
    else:
        seated, rep = G.seat_trees(
            trees, field, anchors, parameters, log=log, pins=pins,
            pin_blend_mm=cfg.get("pin_blend_mm", 0.0),
        )  # fmt: skip
    rep["config"] = cfg
    min_fit = cfg.get("min_fit_mm", 0.05)
    kr_max = cfg.get("max_curvature_x_radius", 0.5)
    for nm, g in seated.items():
        np.savez(out / f"{nm}-graph.npz", points=g.points, radius=g.radius, edges=g.edges)
        s = G.tube_surface(g, 0.15)
        X = np.asarray(s.points)
        fx = field(X)
        an = anchors.get(nm, np.zeros((0, 3)))
        ex = (
            cKDTree(an).query(X)[0] < g.radius[cKDTree(g.points).query(X)[1]] + ENTRY_WALL_MM
            if len(an)
            else np.zeros(len(X), bool)
        )
        rep[nm].update(
            entry_penetration_vertices=int((ex & (fx < -0.1)).sum()),
            entry_penetration_depth_mm=float(-fx[ex].min()) if ex.any() else 0.0,
            inside_tissue_outside_entry_zones=int((~ex & (fx < -0.1)).sum()),
            surface_vertices_deeper_than_0p1mm=int((fx < -0.1).sum()),
        )
        if cfg.get("cs_stub_json") or cfg.get("entry_zones_by_rule"):
            # entry zone by rule at every declared vessel end (bore or stub end ring): the
            # opening's disk (inscribed radius) extended by the vessel radius along its axis
            from cardioforger.components.ct_mesh import coronary_terminal as T

            ops, _ = T.openings_for_heart(cfg["bores_json"], cfg.get("cs_stub_json"))
            zone = np.zeros(len(X), bool)
            for op in ops:
                c_in, _, ax, length = T._frame(op)
                rv = _end_radius(g, dict(c_in=c_in, c_out=c_in + length * ax))
                q = X - c_in
                t = q @ ax
                rad = np.linalg.norm(q - np.outer(t, ax), axis=1)
                zone |= (t >= -rv) & (t <= length + rv) & (rad <= op["r_in"])
            gd = field(g.points) - g.radius
            bad = np.flatnonzero(gd < -0.1)
            rep[nm].update(
                inside_tissue_outside_rule_entry_zones=int((~zone & (fx < -0.1)).sum()),
                inside_tissue_in_rule_entry_zones=int((zone & (fx < -0.1)).sum()),
                graph_nodes_tube_in_tissue=[
                    dict(node=int(i), point=np.round(g.points[i], 2).tolist(),
                         radius=float(g.radius[i]), depth_mm=float(-gd[i]))
                    for i in bad
                ],
            )  # fmt: skip
        s.save(out / f"{nm}.vtp")
        if nm in by_tree:
            rows = bore_rows(trees[nm], g, [b for b in by_tree[nm] if not b.get("ring")], field)
            for r in rows:
                r["gate_vessel_fit"] = (
                    r["vessel_fit_mm"] is not None and r["vessel_fit_mm"] >= min_fit
                )
                r["bend_limit"] = kr_max
                r["gate_bend"] = bool(r["max_curvature_x_radius"] <= kr_max)
            rep[nm]["bores"] = rows
        own = [o for o in rings if o["tree"] == nm]
        if own:
            rep[nm]["rings"] = ring_rows(g, own, kr_max)
        log(nm, "done")
    if correction:
        venous = rep["venous"]
        if not all(b["gate_vessel_fit"] and b["gate_bend"] for b in venous["bores"]) or not all(
            ring["gate_bend"] for ring in venous["rings"]
        ):
            raise ValueError("corrected seating failed its bore or ring fit checks")
    (out / "seatcheck.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def main(argv=None):
    a = argv or sys.argv[1:]
    t0 = time.time()
    run(
        json.loads(Path(a[0]).read_text()),
        a[1],
        log=lambda *m: print(*m, round(time.time() - t0), flush=True),
    )


if __name__ == "__main__":
    main()
