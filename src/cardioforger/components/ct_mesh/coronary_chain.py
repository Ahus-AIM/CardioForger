"""One command for the seated coronary trees of a heart: generated tree + heart + per-case config
in, seated arterial and venous graphs, evaluation and vessel registry out.

    python -m cardioforger.components.ct_mesh.coronary_chain \
        --heart HEART.npz --bores-json bores.json --cs-stub-json cs_stub.json \
        [--tree tree.json] --config configs/coronary-case250.json --out OUTDIR

``bores.json`` and ``cs_stub.json`` are records of the heart build (vein-entry bores, passive
coronary-sinus stub). ``tree.json`` is a generated coronary tree (``coronary_atlas generate``, seed
7 for case 250; the seed is part of that file's provenance, not a parameter here); the config
names the one of the repository pack (``data/ct250-inputs/inputs/tree.json``), the default of
``--tree``. Stages (each skipped on a rerun
with unchanged inputs):

1. ``raw``: the tree as centerline graphs resampled to ``resample_max_edge_mm``;
2. ``condition``: the terminal rule at the venous openings (``coronary_terminal``). Config
   ``sinus_connection: "connect_or_trim"`` (default ``connect_required``) delivers a sinus trunk
   the rule refuses unconnected, trimmed back past what conflicts with the stub, and records the
   refused gate (``sinus_connection`` in the receipt, ``evaluation.json`` and the registry); the
   bores keep every gate. Config ``opening_field: {"max_distance_mm": D}`` makes the chain build
   the solid field capped at ``D`` mm in slabs (default: the exact field, which exceeds 16 GB on
   a whole-heart grid at 0.3 mm);
3. ``seat``: ``coronary_seat_check.run`` seats both trees on the heart's solid field, pins and
   holds the terminal windows, and reports the per-opening gates;
   a case with a measured ``seating_correction`` also runs ``seat-corrected`` on the ordinary
   seated curves, with a separate cache and the same measured fit checks. Its named daughters
   and venous bore windows refer to the generated tree and the matched native openings.
4. ``prune``: a re-attached tributary whose connector crosses tissue or the stub's outer wall
   (gap < 0) is removed with the tributary it alone joined; the rule picks the branches, the
   record lists each with its lost length (case 250: three venous branches);
5. ``evaluate`` and ``registry``: tube-in-tissue nodes, terminal-rule numbers, hashes, and the
   ``run-viewer-vessel-registry-v1`` entry the fat chain reads its tube roots from.

Writes ``OUTDIR/trees/{arterial,venous}-graph.npz``, ``vessel-registry.json``,
``evaluation.json``, ``connectors.json`` and ``OUTDIR/coronary-chain.json`` (input/output sha256,
per-stage wall seconds). CPU only; set the BLAS thread variables (the case 250 run used 12).
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from cardioforger.core.hashing import file_sha256

from . import coronary_graph as G
from . import coronary_seat_check as S
from . import coronary_terminal as T
from .chain_stages import check_inputs, digest
from .chain_stages import stage as run_stage

DEFAULT_CONFIG = Path(__file__).parent / "configs" / "coronary-case250.json"
TREES = ("arterial", "venous")


class CoronaryChainError(RuntimeError):
    """An input does not match the config, or the trees cannot be delivered."""


def raw_graphs(tree_json, max_edge_mm):
    """Arterial and venous centerline graphs of a generated tree, resampled."""
    art, ven = G.graphs_from_tree_json(json.loads(Path(tree_json).read_text()))
    return {"arterial": G.resample(art, max_edge_mm), "venous": G.resample(ven, max_edge_mm)}


def prune_connectors(
    heart, field, conditioned, cond_report, seated, bores_json, cs_stub_json, extra_connectors=()
):
    """Delivered venous graph and one row per re-attached tributary connector.

    A connector that crosses tissue (``min_gap_heart_mm`` < 0, solid field with the RA lumen
    filled) or the stub's outer wall (``min_gap_stub_outer_mm`` < 0) is pruned with its tributary
    (the component it alone joined to the tree)."""
    if len(conditioned["points"]) != len(seated["points"]):
        raise CoronaryChainError("seated graph and conditioned graph differ in node count")
    g = G.Graph(seated["points"].copy(), seated["radius"].copy(), seated["edges"].copy())
    conns = [c for e in cond_report["ends"] for c in e.get("connectors", [])]
    conns += list(extra_connectors)  # a withheld sinus trunk's re-attached side branches
    kd = cKDTree(conditioned["points"])
    x = heart["nodes"] * 1e3
    stub_nodes = np.unique(heart["cells"][heart["groups"] == "CS"])
    skd = cKDTree(x[stub_nodes])
    if cs_stub_json:
        ops, over = T.openings_for_heart(bores_json, cs_stub_json)
        end = T.opening_end(g, ops[0], T.TerminalRuleParameters(**over[0]))
    else:  # sinus trunk withheld: its free end plays the ring's part
        end = T.sinus_trunk_end(g)
    path, sarc = T._chain_from_end(g, end, 400, through_branches=True)
    rows, drop = [], np.zeros(len(g.points), bool)
    for c in conns:
        ids = kd.query(np.asarray(c["points"]))[1]
        P, r = g.points[ids], g.radius[ids]
        inner = ids[1:-1]
        gap = float((field(P[1:-1]) - r[1:-1]).min()) if len(inner) else float("nan")
        gap_stub = float((skd.query(P[1:-1])[0] - r[1:-1]).min()) if len(inner) else float("nan")
        kr = T.curvature_x_radius(g.points, g.radius, g.edges, ids, 1.0)[0]
        j = ids[-1]
        junction_s = float(sarc[np.flatnonzero(path == j)[0]]) if (path == j).any() else None
        row = dict(
            length_mm=float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum()),
            min_gap_heart_mm=gap,
            min_gap_stub_outer_mm=gap_stub,
            max_k_r=float(kr),
            junction_arc_from_ring_mm=junction_s,
            branch_radius_mm=float(r[0]),
            pruned=bool(gap < 0 or gap_stub < 0),
        )  # fmt: skip
        if row["pruned"]:
            drop[inner] = True
            # the tributary: component of the branch node once the connector is gone
            keep_e = ~drop[g.edges].any(1)
            n = len(g.points)
            e2 = g.edges[keep_e]
            comp = connected_components(
                sp.coo_matrix((np.ones(len(e2)), (e2[:, 0], e2[:, 1])), shape=(n, n)),
                directed=False,
            )[1]
            trib = comp == comp[ids[0]]
            if trib[end]:
                raise CoronaryChainError("tributary still joined to the trunk")
            te = g.edges[np.isin(g.edges, np.flatnonzero(trib)).all(1)]
            row.update(
                lost_length_mm=float(
                    np.linalg.norm(g.points[te[:, 0]] - g.points[te[:, 1]], axis=1).sum()
                ),
                lost_nodes=int(trib.sum()),
                lost_radius_max_mm=float(g.radius[trib].max()),
                lost_radius_median_mm=float(np.median(g.radius[trib])),
                lost_centre_mm=g.points[trib].mean(0).round(1).tolist(),
            )  # fmt: skip
            drop |= trib
        rows.append(row)
    keep = ~drop
    remap = -np.ones(len(keep), np.int64)
    remap[keep] = np.arange(keep.sum())
    e = g.edges[keep[g.edges].all(1)]
    out = G.Graph(g.points[keep], g.radius[keep], remap[e])
    return out, rows


def evaluate(
    field, graphs, paths, bores_json, cs_stub_json, *, measured_fit_options=None,
    stub_ring_rule="straight_stretch",
):  # fmt: skip
    """Tube-in-tissue nodes per tree, terminal-rule numbers of the venous trunk, ring row."""
    ops, over = T.openings_for_heart(bores_json, cs_stub_json)
    out = {}
    for nm in TREES:
        g = graphs[nm]
        d = field(g.points) - g.radius
        bad = np.flatnonzero(d < -0.1)
        o = dict(
            file=str(paths[nm]),
            sha256=file_sha256(paths[nm]),
            points=len(g.points),
            components=int(G.components(g)[0]),
            nodes_tube_in_tissue=[
                dict(
                    point=np.round(g.points[i], 2).tolist(),
                    radius=float(g.radius[i]),
                    depth_mm=round(float(-d[i]), 3),
                )
                for i in bad
            ],
        )  # fmt: skip
        if nm == "venous":
            o["terminal_rule_trunk"] = [
                dict(
                    kind=op["kind"],
                    **(
                        T.check_ring_end
                        if op["kind"] == "stub_end_ring" and stub_ring_rule == "bounded_arc"
                        else T.check_end
                    )(g, op, T.TerminalRuleParameters(**ov)),
                )
                for op, ov in zip(ops, over, strict=True)
            ]
            if cs_stub_json:
                er = json.loads(Path(cs_stub_json).read_text())["end_ring"]
                o["cs_root_ring_row_all_branches"] = S.ring_rows(g, [er])[0]
            if measured_fit_options is not None:
                from .bores import BoreParameters

                min_fit = max(
                    BoreParameters().min_vessel_clearance_mm,
                    measured_fit_options.get(
                        "min_fit_mm", BoreParameters().min_vessel_clearance_mm
                    ),
                )
                bend_limit = T.TerminalRuleParameters().max_curvature_x_radius
                bores = [op for op in ops if op["kind"] == "bore"]
                measures = S.bore_rows(g, g, bores, field)
                for row in measures:
                    fit = row["vessel_fit_mm"]
                    row["gate_vessel_fit"] = fit is not None and fit >= min_fit
                    row["gate_bend"] = row["max_curvature_x_radius"] <= bend_limit
                o["measured_opening_fit"] = dict(min_clearance_mm=min_fit, bores=measures)
                if cs_stub_json:
                    ring = o["cs_root_ring_row_all_branches"]
                    ring_gap = (
                        ring["ring_inscribed_mm"] - ring["vessel_radius_mm"] - ring["offset_mm"]
                    )
                    o["measured_opening_fit"].update(
                        sinus_ring_clearance_mm=ring_gap,
                        gate_sinus_ring_clearance=ring_gap >= min_fit,
                    )
        out[nm] = o
    return out


def _require_measured_opening_fit(venous):
    checks = venous["measured_opening_fit"]
    if not all(row["gate_straight"] and row["gate_bend"] for row in venous["terminal_rule_trunk"]):
        raise CoronaryChainError("measured-calibre final venous trunks failed the terminal rule")
    if not all(row["gate_vessel_fit"] and row["gate_bend"] for row in checks["bores"]):
        raise CoronaryChainError("measured-calibre final venous bores failed clearance or bend")
    if "cs_root_ring_row_all_branches" in venous and (
        not checks["gate_sinus_ring_clearance"]
        or not venous["cs_root_ring_row_all_branches"]["gate_bend"]
    ):
        raise CoronaryChainError("measured-calibre final sinus ring failed clearance or bend")
    if any(gap < 0 for gap in checks["seated_transition_tissue_gap_mm"]):
        raise CoronaryChainError("measured-calibre seated transition enters tissue")


def registry_entry(
    heart_path, heart, evaluation, connectors, seatcheck, cs_stub_json, trees, text,
    sinus_connection=None,
):  # fmt: skip
    """``run-viewer-vessel-registry-v1`` document for the delivered trees on this heart; ``text`` is
    the config's ``registry_text`` (free-text fields of the record)."""
    from cardioforger.diagnostics.run_viewer_vessels import mesh_reference

    er = json.loads(Path(cs_stub_json).read_text())["end_ring"]
    ev = evaluation
    entry = dict(
        mesh_sha256=file_sha256(heart_path),
        label=(
            f"{text['label']} (arterial {ev['arterial']['points']} points, "
            f"venous {ev['venous']['points']})"
        ),
        source_note=text["source_note"],
        seated_on_this_heart=True,
        seated_on=text["seated_on"],
        reference=mesh_reference(
            heart["nodes"], heart["cells"], heart["triangles"], heart["surface_ids"]
        ),
        trees=trees,
        cs_root=dict(
            kind="stub_end_ring",
            centre_mm=er["c"],
            axis=er["axis"],
            inner_radius_mm=er["r_in"],
            note=text["cs_root_note"],
        ),
        connections=text["connections"],
        fit=dict(
            terminal_rule=ev["venous"]["terminal_rule_trunk"],
            cs_ring_row_all_branches=ev["venous"].get("cs_root_ring_row_all_branches"),
            pruned_connectors=connectors,
            nodes_tube_in_tissue={
                nm: len(ev[nm]["nodes_tube_in_tissue"]) for nm in ("venous", "arterial")
            },
            seat_check={
                k: {kk: v for kk, v in seatcheck[k].items() if not isinstance(v, list | dict)}
                for k in ("venous", "arterial")
            },
        ),
    )  # fmt: skip
    if sinus_connection is not None:  # only configs that select a connection rule carry it
        entry["sinus_connection"] = sinus_connection
        if sinus_connection["status"] == "withheld":
            venous = dict(entry["connections"].get("venous", {}))
            venous["CS trunk"] = (
                "withheld: delivered unconnected, trimmed from its right-atrial end "
                f"(refused gate {sinus_connection['refused_gate']})"
            )
            entry["connections"] = {**entry["connections"], "venous": venous}
    return dict(schema="run-viewer-vessel-registry-v1", meshes=[entry])


def prepare_opening_field(heart, output, voxel_mm, log=print, max_distance_mm=None):
    """Create or reuse the solid-clearance field used for measured openings and for seating: the
    exact map, or with ``max_distance_mm`` (config ``opening_field``) the map capped at that
    distance, built in slabs (values within the cap are the exact ones)."""
    output = Path(output)
    cache = output / "seat" / "field.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    receipts = output / "stages"
    receipts.mkdir(exist_ok=True)

    def make():
        with np.load(heart, allow_pickle=True) as archive:
            G.save_field(cache, S.solid_field(dict(archive), voxel_mm, max_distance_mm))
        return {}

    key = digest(file_sha256(heart), voxel_mm)
    if max_distance_mm is not None:  # exact fields keep their receipts
        key = digest(file_sha256(heart), voxel_mm, dict(max_distance_mm=max_distance_mm))
    record = run_stage(receipts, "opening-field", key, [cache], make, log)
    return cache, record


def ensure_opening_field(heart, config, out, log=print):
    """Make (or reuse) ``out/seat/field.npz`` the way the first ``run`` into ``out`` makes it: with
    the ``opening-field`` stage and its receipt when the configuration needs the field before the
    seating, else as ``coronary_seat_check.run`` saves it. The workers of the coronary ladder start
    from it instead of each making its own. Returns the path of the saved field."""
    cfg = json.loads(Path(config).read_text())
    field_cap = cfg.get("opening_field", {}).get("max_distance_mm")
    voxel_mm = cfg.get("seat_check", {}).get("voxel_mm", 0.3)
    needs_field = (
        cfg.get("fit_measured_venous_calibre", False)
        or field_cap is not None
        or cfg.get("stub_ring_rule", "straight_stretch") == "bounded_arc"
    )
    if needs_field:
        return prepare_opening_field(heart, out, voxel_mm, log, field_cap)[0]
    cache = Path(out) / "seat" / "field.npz"
    cache.parent.mkdir(parents=True, exist_ok=True)
    if not cache.exists():
        with np.load(heart, allow_pickle=True) as archive:
            G.save_field(cache, S.solid_field(dict(archive), voxel_mm, field_cap))
    return cache


def run(heart, bores_json, cs_stub_json, tree_json, config, out, log=print, *, shared_field=None):
    """Build and deliver the trees; returns the receipt (also written to ``out``).

    ``shared_field``: a ``coronary_graph.write_shared_field`` folder of ``out/seat/field.npz``; the
    stages that read the field memory-map it instead of loading the compressed file (workers of
    the coronary ladder share one copy). It is no identity and changes no value."""
    out = Path(out)
    receipts = out / "stages"
    tdir = out / "trees"
    for d in (out, receipts, tdir, out / "raw", out / "seat"):
        d.mkdir(parents=True, exist_ok=True)
    cfg = json.loads(Path(config).read_text())
    fit_measured_calibre = cfg.get("fit_measured_venous_calibre", False)
    if not isinstance(fit_measured_calibre, bool):
        raise CoronaryChainError("fit_measured_venous_calibre must be a boolean")
    field_cap = cfg.get("opening_field", {}).get("max_distance_mm")
    if field_cap is not None and not (isinstance(field_cap, int | float) and field_cap > 0):
        raise CoronaryChainError("opening_field.max_distance_mm must be a positive number")
    stub_ring_rule = cfg.get("stub_ring_rule", "straight_stretch")
    if stub_ring_rule not in T.STUB_RING_RULES:
        raise CoronaryChainError(f"stub_ring_rule must be one of {T.STUB_RING_RULES}")
    if stub_ring_rule == "bounded_arc" and fit_measured_calibre:
        raise CoronaryChainError("stub_ring_rule bounded_arc is a plain-rule option")
    seat_rule = cfg.get("seat_rule", G.DEFAULT_SEAT_RULE)
    if seat_rule not in G.SEAT_RULES:
        raise CoronaryChainError(f"seat_rule must be one of {G.SEAT_RULES}")
    sinus_connection = cfg.get("sinus_connection", "connect_required")
    if sinus_connection not in T.SINUS_CONNECTIONS:
        raise CoronaryChainError(f"sinus_connection must be one of {T.SINUS_CONNECTIONS}")
    files = {
        "heart": Path(heart),
        "bores_json": Path(bores_json),
        "cs_stub_json": Path(cs_stub_json),
        "tree": Path(tree_json),
    }
    check_inputs(cfg, files, CoronaryChainError)
    shas = {k: file_sha256(v) for k, v in files.items()}
    m = dict(np.load(heart, allow_pickle=True))
    stages = {}
    t_start = time.time()

    # 1. raw graphs
    raw = {nm: out / "raw" / f"{nm}-graph-before.npz" for nm in TREES}

    def make_raw():
        graphs = raw_graphs(tree_json, cfg["resample_max_edge_mm"])
        if seat_rule == G.WALL_AWARE_RULE:  # the arterial roots start at their first exit
            from . import coronary_ostial

            graphs["arterial"], trim = coronary_ostial.trim_arterial_roots(
                graphs["arterial"], coronary_ostial.envelope_distance(heart)
            )
            (out / "raw" / "arterial-trim.json").write_text(json.dumps(trim, indent=1))
        for nm, g in graphs.items():
            np.savez(raw[nm], points=g.points, radius=g.radius, edges=g.edges)
        return {}

    key = digest(
        shas["tree"],
        cfg["resample_max_edge_mm"],
        *([] if seat_rule != G.WALL_AWARE_RULE else [shas["heart"], {"seat_rule": seat_rule}]),
    )
    stages["raw"] = run_stage(receipts, "raw", key, list(raw.values()), make_raw, log)

    # 2. terminal rule on the venous tree
    cond = out / "raw" / "venous-graph-conditioned.npz"
    seat_dir = out / "seat"
    field_cache = seat_dir / "field.npz"
    ring_arc = stub_ring_rule == "bounded_arc"
    needs_field = fit_measured_calibre or field_cap is not None or ring_arc
    if needs_field:
        voxel_mm = cfg["seat_check"].get("voxel_mm", 0.3)
        field_cache, stages["opening-field"] = prepare_opening_field(
            heart, out, voxel_mm, log, field_cap
        )

    def condition():
        field = (
            G.load_field(field_cache, with_gradient=False, shared=shared_field)
            if fit_measured_calibre or ring_arc
            else None
        )
        stub_wall = T.stub_wall_points(m) if sinus_connection != "connect_required" else None
        T.main(
            [
                str(raw["venous"]),
                file_sha256(raw["venous"]),
                str(bores_json),
                str(cs_stub_json),
                str(cond),
            ],
            fit_measured_calibre=fit_measured_calibre,
            clearance_field=field if fit_measured_calibre else None,
            sinus_connection=sinus_connection,
            stub_wall=stub_wall,
            stub_ring_rule=stub_ring_rule,
            ring_field=field if ring_arc else None,
        )
        return {}

    key = digest(stages["raw"]["key"], shas["bores_json"], shas["cs_stub_json"])
    if fit_measured_calibre:
        key = digest(
            key, stages["opening-field"]["key"], "measured venous calibre and clear transition"
        )
    if field_cap is not None:
        key = digest(key, stages["opening-field"]["key"])
    if ring_arc:
        key = digest(key, stub_ring_rule, stages["opening-field"]["key"])
    if sinus_connection != "connect_required":
        key = digest(key, sinus_connection, "stub wall conflict trim")
    stages["condition"] = run_stage(
        receipts, "condition", key, [cond, cond.with_suffix(".json")], condition, log
    )

    # a sinus trunk delivered unconnected (connect_or_trim) has no stub end ring as an opening
    sinus_record = json.loads(cond.with_suffix(".json").read_text()).get("sinus_connection")
    withheld = sinus_record is not None and sinus_record["status"] == "withheld"
    if withheld:  # re-attached connectors go to prune; the record keeps their summary
        sinus_connectors = sinus_record["connectors"]
        sinus_record = {k: v for k, v in sinus_record.items() if k != "connectors"}
    ring_json = None if withheld else cs_stub_json

    # 3. seating
    seat_cfg = {
        "heart": str(heart),
        "bores_json": str(bores_json),
        "cs_stub_json": None if withheld else str(cs_stub_json),
        **({"entry_zones_by_rule": True} if withheld else {}),
        **({"field_max_distance_mm": field_cap} if field_cap is not None else {}),
        # a vein leaving the ring on a bounded arc has no straight stretch to pin to the axis
        **({"ring_straight_pin": False} if ring_arc else {}),
        "graphs": {
            "arterial": {"path": str(raw["arterial"]), "sha256": file_sha256(raw["arterial"])},
            "venous": {"path": str(cond), "sha256": file_sha256(cond)},
        },
        **cfg["seat_check"],
        "field_cache": str(field_cache),
    }
    if seat_rule != G.DEFAULT_SEAT_RULE:  # the default rule, named or not, adds nothing
        seat_cfg["seat"] = {**cfg["seat_check"].get("seat", {}), "rule": seat_rule}
    if fit_measured_calibre:
        seat_cfg["hold_measured_venous_windows"] = True

    def seat_stage(name, key, directory, settings):
        def seat():
            S.run(settings, directory, log=log, shared_field=shared_field)
            return {}

        stages[name] = run_stage(
            receipts,
            name,
            key,
            [*(directory / f"{nm}-graph.npz" for nm in TREES), directory / "seatcheck.json"],
            seat,
            log,
        )

    key = digest(
        stages["condition"]["key"],
        shas["heart"],
        cfg["seat_check"],
        *([] if seat_rule == G.DEFAULT_SEAT_RULE else [{"seat_rule": seat_rule}]),
    )
    seat_stage("seat", key, seat_dir, seat_cfg)
    seating_key = stages["seat"]["key"]
    correction = cfg.get("seating_correction")
    if correction:
        ordinary = {
            nm: {
                "path": str(seat_dir / f"{nm}-graph.npz"),
                "sha256": file_sha256(seat_dir / f"{nm}-graph.npz"),
            }
            for nm in TREES
        }
        corrected_cfg = {
            **seat_cfg,
            "seating_correction": correction,
            "source_tree": str(tree_json),
            "source_tree_sha256": shas["tree"],
            "source_resample_mm": cfg["resample_max_edge_mm"],
            "ordinary_seated_graphs": ordinary,
            "ordinary_seat_report": str(seat_dir / "seatcheck.json"),
        }
        seat_dir = out / "seat-corrected"
        data_hashes = {nm: row["sha256"] for nm, row in ordinary.items()}
        key = digest(seating_key, correction, data_hashes)
        seat_stage("seat-corrected", key, seat_dir, corrected_cfg)
        seating_key = stages["seat-corrected"]["key"]

    # 4-5. prune, evaluate, registry
    final = {nm: tdir / f"{nm}-graph.npz" for nm in TREES}

    def deliver():
        field = G.load_field(field_cache, shared=shared_field)  # minutes: the cached field is large
        conditioned = np.load(cond)
        cond_report = json.loads(cond.with_suffix(".json").read_text())
        seated = np.load(seat_dir / "venous-graph.npz")
        g, rows = prune_connectors(
            m,
            field,
            conditioned,
            cond_report,
            seated,
            bores_json,
            ring_json,
            sinus_connectors if withheld else (),
        )
        np.savez(final["venous"], points=g.points, radius=g.radius, edges=g.edges)
        za = np.load(seat_dir / "arterial-graph.npz")
        np.savez(final["arterial"], points=za["points"], radius=za["radius"], edges=za["edges"])
        (tdir / "connectors.json").write_text(json.dumps(rows, indent=1))
        graphs = {
            nm: G.Graph(*(np.load(final[nm])[k] for k in ("points", "radius", "edges")))
            for nm in TREES
        }
        ev = evaluate(
            field, graphs, final, bores_json, ring_json,
            measured_fit_options=cfg["seat_check"] if fit_measured_calibre else None,
            stub_ring_rule=stub_ring_rule,
        )  # fmt: skip
        if sinus_record is not None:
            ev["venous"]["sinus_connection"] = sinus_record
        if fit_measured_calibre:
            reference = cKDTree(conditioned["points"])
            seated_graph = G.Graph(seated["points"], seated["radius"], seated["edges"])
            transitions = []
            for end in cond_report["ends"]:
                distances, ids = reference.query(end["transition_points_mm"])
                if distances.max() > 1e-10:
                    raise CoronaryChainError("a measured opening lost its conditioned transition")
                transitions.append(T.transition_gap(seated_graph, ids, field))
            ev["venous"]["measured_opening_fit"]["seated_transition_tissue_gap_mm"] = transitions
        (tdir / "evaluation.json").write_text(json.dumps(ev, indent=1, default=float))
        if correction:
            venous = ev["venous"]
            if not all(
                row["gate_straight"] and row["gate_bend"] for row in venous["terminal_rule_trunk"]
            ):
                raise CoronaryChainError("corrected final venous trunks failed the terminal rule")
            if (
                "cs_root_ring_row_all_branches" in venous
                and not (venous["cs_root_ring_row_all_branches"]["gate_bend"])
            ):
                raise CoronaryChainError(
                    "corrected final sinus trunk failed the all-branch bend check"
                )
        if fit_measured_calibre:
            _require_measured_opening_fit(ev["venous"])
        return {"pruned": [r for r in rows if r["pruned"]]}

    key = digest(seating_key, cfg["seat_check"])
    stages["deliver"] = run_stage(
        receipts, "deliver", key, [*final.values(), tdir / "evaluation.json"], deliver, log
    )
    final_hashes = {nm: file_sha256(path) for nm, path in final.items()}
    if cfg.get("expected_trees_sha256", final_hashes) != final_hashes:
        raise CoronaryChainError(
            f"delivered tree hashes differ from the expected geometry: {final_hashes}"
        )

    def registry():
        ev = json.loads((tdir / "evaluation.json").read_text())
        rows = json.loads((tdir / "connectors.json").read_text())
        seatcheck = json.loads((seat_dir / "seatcheck.json").read_text())
        trees = {
            nm: dict(file=f"trees/{nm}-graph.npz", sha256=file_sha256(final[nm])) for nm in TREES
        }
        if seat_rule != G.DEFAULT_SEAT_RULE:  # the default rule leaves the registry as it was
            trees["arterial"]["seat_rule"] = seat_rule
        reg = registry_entry(
            heart, m, ev, rows, seatcheck, cs_stub_json, trees, cfg["registry_text"],
            ev["venous"].get("sinus_connection"),
        )  # fmt: skip
        (tdir / "vessel-registry.json").write_text(json.dumps(reg, indent=1, default=float))
        return {}

    key = digest(stages["deliver"]["key"], cfg["registry_text"])
    stages["registry"] = run_stage(
        receipts, "registry", key, [tdir / "vessel-registry.json"], registry, log
    )

    receipt = {
        "config": cfg,
        "inputs_sha256": shas,
        "trees_sha256": final_hashes,
        "registry_sha256": file_sha256(tdir / "vessel-registry.json"),
        "pruned_branches": len(stages["deliver"].get("pruned", [])),
        **({"sinus_connection": sinus_record} if sinus_record is not None else {}),
        "wall_s": {k: v["wall_s"] for k, v in stages.items()},
        "wall_s_total": sum(v["wall_s"] for v in stages.values()),
        "this_invocation_s": time.time() - t_start,
        "threads": {
            k: os.environ.get(k)
            for k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },
        "stages": stages,
    }
    (out / "coronary-chain.json").write_text(json.dumps(receipt, indent=1, default=float))
    log(f"trees {receipt['trees_sha256']}; total {receipt['wall_s_total']:.0f} s")
    return receipt


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--heart", required=True)
    ap.add_argument("--bores-json", required=True)
    ap.add_argument("--cs-stub-json", required=True)
    ap.add_argument(
        "--tree",
        help="generated tree.json (default: the config's `tree`, a data/ct250-inputs path)",
    )
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    from cardioforger.core.artifacts import resolve_input

    named = json.loads(Path(a.config).read_text()).get("tree")
    if a.tree is None and named is None:
        ap.error("--tree is required: the config names no tree (a generated atlas tree per heart)")
    tree = a.tree or resolve_input(named)
    run(a.heart, a.bores_json, a.cs_stub_json, tree, a.config, a.out,
        lambda *s: print(*s, flush=True))  # fmt: skip


if __name__ == "__main__":
    main()
