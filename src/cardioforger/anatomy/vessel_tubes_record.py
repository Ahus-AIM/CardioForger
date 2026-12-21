"""Record of the vessel tubes of one position: what was chosen, the figures and the flags.

``record_dict(res)`` is the JSON-safe part that a model keeps (``TubeSet.record``): the per-vessel
table (hand-over, turn, bending, length change, curvature jump, clearances, followers, flags), the
vein entries, the searches that made the choices, the repairs and the timings.
"""

from __future__ import annotations

import numpy as np

from cardioforger.anatomy.vessel_tubes import CONSTRUCTION, FORMAT


def _round(v, k=3):
    if isinstance(v, dict):
        return {a: _round(b, k) for a, b in v.items()}
    if isinstance(v, (list, tuple)):
        return [_round(a, k) for a in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), k)
    return v


def vessel_rows(res):
    """The per-vessel table: one dictionary per port."""
    rows = []
    for tube in res["tubes"]:
        fig = tube.figures
        row = {
            "name": tube.name,
            "system": tube.system,
            "wall": "surface (zero thickness, flag)" if tube.surface_wall else "volumetric",
            "vessels": list(tube.vessel_names),
            "free_nodes": int(tube.n_free),
            **fig,
            "repairs": res["repairs"][tube.name],
            "feasible": not fig["flags"],
        }
        if tube.name in res["entries"]:
            row["entry"] = res["entries"][tube.name]
        rows.append(_round(row))
    return rows


def record_dict(res, arrays=None):
    """The ``vessel-tubes-v1`` record of a result (JSON-safe)."""
    return {
        "format": FORMAT,
        "construction": CONSTRUCTION,
        "position": res["position"],
        "arrays": arrays,
        "trees": [
            {"name": t.name, "system": t.system, "nodes": int(t.n), "vessels": list(t.vessel_names)}
            for t in res["tubes"]
        ],
        "frames_s": [float(v) for v in res.get("times_s", [])],
        "vessels": vessel_rows(res),
        "timings_s": res["timings"],
        "info": {
            k: (float(v) if isinstance(v, (float, np.floating)) else v)
            for k, v in res["info"].items()
        },
        "search": _round(res["search"]),
        "vein_candidates": _round(
            {
                n: {k: v for k, v in r.items() if not k.startswith("stations")}
                for n, r in res["vein_search"].items()
            }
        ),
        "artery_stations": _round(
            {
                n: {
                    "start_mm": r["start_station_mm"],
                    "window_mm": r["window_mm"],
                    "tried": r["tried"],
                    **{
                        k: r[k]
                        for k in (
                            "limit",
                            "rule",
                            "n_meeting_limit",
                            "pinned_station_mm",
                            "collar_mm",
                            "stub_end_mm",
                            "native_roots_in_contact_mm",
                            "chest_classes_ml",
                        )
                        if k in r
                    },
                }
                for n, r in res["artery_search"].items()
            }
        ),
        "replaced_graph_nodes": res["replaced_nodes"],
        "removed_thin_branches_mm": _round(res.get("removed_thin_branches", {})),
        "ostial_radius_mm": res.get("ostial_mm", {}),
    }
