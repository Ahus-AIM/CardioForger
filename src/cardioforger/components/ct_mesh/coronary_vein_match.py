"""The venous end match of a heart, evaluated once before the donor ladder."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from . import coronary_chain
from . import coronary_terminal as T


def check(tree_json, bores_json, cs_stub_json, max_edge_mm, *, stub_refuses=True):
    """``{"ok", "openings": [{index, kind, nearest_mm, limit_mm, ok}], "refused": [...]}``:
    per opening of the heart, the distance from its center to the nearest end of the raw venous
    graph of ``tree_json`` against the terminal rule's limit. A stub end ring counts as refused
    only with ``stub_refuses`` (``sinus_connection: connect_required``)."""
    graph = coronary_chain.raw_graphs(Path(tree_json), max_edge_mm)["venous"]
    ends = np.flatnonzero(np.bincount(graph.edges.ravel(), minlength=len(graph.points)) == 1)
    ops, over = T.openings_for_heart(bores_json, cs_stub_json)
    rows = []
    for index, (op, overrides) in enumerate(zip(ops, over, strict=True)):
        c_in, c_out, _, _ = T._frame(op)
        nearest = (
            float(np.linalg.norm(graph.points[ends] - 0.5 * (c_in + c_out), axis=1).min())
            if len(ends)
            else None
        )
        limit = T.TerminalRuleParameters(**overrides).end_match_mm
        rows.append(
            {
                "index": index,
                "kind": op.get("kind", "bore"),
                "nearest_mm": nearest,
                "limit_mm": limit,
                "ok": nearest is not None and nearest <= limit,
            }
        )
    refused = [r for r in rows if not r["ok"] and (stub_refuses or r["kind"] != "stub_end_ring")]
    return {"ok": not refused, "openings": rows, "refused": [r["index"] for r in refused]}


def known(record):
    """Whether a venous end match record was evaluated: ``None`` (not measured yet) and an error
    recorded as ``{"evaluated": False, "ok": None, "why": ...}`` are unknown, never a pass."""
    return record is not None and record.get("evaluated", True)


def message(record):
    """One line naming every opening with its distance and limit, the failing ones first."""
    rows = sorted(record["openings"], key=lambda r: r["ok"])
    return "; ".join(
        f"opening {r['index']} ({r['kind']}): nearest vein end "
        f"{'none' if r['nearest_mm'] is None else format(r['nearest_mm'], '.1f')} mm, "
        f"limit {r['limit_mm']:.0f} mm{'' if r['ok'] else ' EXCEEDED'}"
        for r in rows
    )
