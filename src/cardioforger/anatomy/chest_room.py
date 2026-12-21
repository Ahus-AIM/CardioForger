"""The scale of ``--chest-scale auto``: the accepted configuration's similarity, raised only for
room.

A heart keeps the base scale when its room there is as good as the calibration's: the
``ct_mr`` pose stage of the fit itself (same objective, same swept nodes, full resolution) is run
at the scale, and at the pose it finds the deepest penetration of the native nodes into the
yielding set is at most ``DEEPEST_YIELD_MM`` (8.0 mm of the calibration, 8.89 mm in the
scaled chest) and at most ``SAC_VIOLATORS`` epicardial nodes lie within the sac margin of bone and
chest wall. Both limits are what the calibration itself has
(7.96 mm and 8 violators). Only a heart that fails at the base scale moves up the ladder (1.15,
1.20), to the first rung with room, else to the bound with the deficit recorded; no heart moves
below the base scale. A larger chest costs the acoustic windows (more of the A2C, A3C and A5C fans
meet bone), so a heart above the base scale needs the ultrasound window audit in its record
(``us_check``); the record states it.
"""

from __future__ import annotations

import time

import numpy as np
import torch

CALIBRATION_HEART_SCALE = 0.90
"""The heart scale at which the room limits were measured (a reference, never a fitting scale)."""
BASE_SCALE = 1.0 / CALIBRATION_HEART_SCALE
LADDER = (1.15, 1.20)
ACCEPTED_DEEPEST_YIELD_MM = 8.0
POSE_REPEAT_MM = 0.25
"""Measured repeatability of the pose stage's deepest yield for case 250 at the base scale. The
stage is bit-repeatable for identical inputs (six runs at 1/0.90: 8.9929 mm, 4 violators, every
loss and pose identical; three runs at 1.1111111111: 8.8211 mm, 6 violators). It is not stable
against the scale's last digits: 1.1111111111 and 1/0.90 differ by 1e-10 and give 8.8211 and
8.9929 mm, a spread of 0.172 mm over all runs (two distinct values) (the chest-scale validation
record). The limit's slack is this spread rounded up, not a tolerance chosen to
pass."""
DEEPEST_YIELD_MM = ACCEPTED_DEEPEST_YIELD_MM * BASE_SCALE + POSE_REPEAT_MM
SAC_VIOLATORS = 8
BASIS = (
    "the accepted default's own room: case 250 at heart scale 0.90 in the unscaled chest has a "
    "deepest yield of 7.96 mm (limit 8.0 mm, in the chest scaled by 1/0.90: 8.89 mm, plus the pose "
    "stage's repeat spread of 0.25 mm) and "
    "8 sac-margin violators (853 and 748 at 0.90: 3.8 and 5.7 mm, 0 and 1); no gate of the fit, "
    "a choice of scale"
)


def room_at(asset, placement, swept, device, sac_margin_mm):
    """Room of a pose on the full swept node sets (``rigid_m``, ``surface_m``: native metres)."""
    from cardioforger.anatomy import pose_fit as pf

    obst = asset.npz("obstacles.npz")
    d = torch.device(device)
    solid = pf.SdfBox(obst["obstacle_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
    yielding = (
        pf.SdfBox(obst["yielding_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
        if "yielding_sdf_mm" in obst
        else None
    )

    def chest(x_m):
        mm = placement.forward(np.asarray(x_m).reshape(-1, 3))
        return torch.as_tensor(mm, dtype=torch.float64, device=d)

    rigid, surface = chest(swept["rigid_m"]), chest(swept["surface_m"])
    out = {
        "swept_min_native_obstacle_distance_mm": float(solid(rigid).min()),
        "sac_violators": int((solid(surface) < sac_margin_mm).sum()),
        "native_nodes_inside_obstacle": int((solid(rigid) < 0).sum()),
    }
    if yielding is not None:
        y = yielding(rigid)
        out["yielding_nodes"] = int((y < 0).sum())
        out["deepest_yield_mm"] = float(max(0.0, -float(y.min())))
    else:  # no yielding set measured: unknown, which does not count as room
        out["yielding_nodes"], out["deepest_yield_mm"] = None, None
    return out


def sufficient(room):
    """True when both measures are known and inside their limits; a missing measure is not room."""
    deepest, violators = room.get("deepest_yield_mm"), room.get("sac_violators")
    if deepest is None or violators is None:
        return False
    return deepest <= DEEPEST_YIELD_MM and violators <= SAC_VIOLATORS


def _over(value, limit, zero):
    return None if value is None else max(zero, value - limit)


def candidates(base=BASE_SCALE):
    """Scales the search visits in order: the base scale, then the ladder rungs above it."""
    return [base, *[r for r in LADDER if r > base + 1e-9]]


def choose_scale(evaluate, base=BASE_SCALE):
    """Pure search: ``evaluate(scale) -> room``. Returns ``(chosen, reason, rows)``; ``reason`` is
    ``base`` (the accepted similarity), ``room`` (a rung) or ``bound_with_deficit``."""
    rows = []
    scales = candidates(base)
    for scale in scales:
        room = evaluate(scale)
        rows.append({"chest_scale": float(scale), "sufficient": bool(sufficient(room)), **room})
        if rows[-1]["sufficient"]:
            return scale, ("base" if scale == scales[0] else "room"), rows
    return scales[-1], "bound_with_deficit", rows


def choose_similarity(
    native, asset, landmarks, centroids_mm, initial_pose, device, swept, log=print
):
    """The similarity of ``--chest-scale auto``: the base scale 1/0.90, raised only for room.
    Returns ``(similarity, posed)``.

    ``native``, ``asset`` (unscaled), ``landmarks`` (``landmarks.json``), ``centroids_mm`` (the
    simulated heart's four chamber centroids), ``initial_pose`` (``nominal`` or ``landmarks``) and
    ``swept`` (the swept node sets of the fit) are the fit's own. The ``rule`` of the similarity
    carries the size match (a recorded number, not the scale) and, under ``room``, the evaluations,
    the chosen scale and why.
    ``posed`` is the pose stage of the chosen scale ``(placement, report)``, which the fit uses as
    its own ``pose.ct_mr`` (same inputs, same function)."""
    from cardioforger.anatomy import chest_scale as cs
    from cardioforger.anatomy import pose_fit as pf

    started = time.time()
    base = cs.auto_similarity(centroids_mm, landmarks)
    size_match = float(base.scale)
    margin = pf.CtMrObjective().sac_margin_mm
    seconds, posed = {}, {}

    def evaluate(scale):
        t = time.time()
        sim = cs.given_similarity(scale, landmarks)
        scaled = asset.with_chest_scale(sim)
        graph = scaled.vessel_graph()
        if initial_pose == "landmarks":
            scaled = scaled.with_placement(*pf.landmark_placement(native.geometry, scaled))
        else:
            scaled = scaled.with_placement(*pf.scaled_nominal_placement(native.geometry, scaled))
        placement, report = pf.fit_ct_mr(native.geometry, scaled, graph, device, swept=swept)
        room = room_at(scaled, placement, swept, device, margin)
        posed[float(scale)] = (placement, report)
        seconds[float(scale)] = time.time() - t
        log(f"chest room at {scale:.4f}: {room}")
        return room

    chosen, reason, rows = choose_scale(evaluate)
    for row in rows:
        row["seconds"] = seconds.get(row["chest_scale"])
    deficit = None
    if reason == "bound_with_deficit":
        last = rows[-1]
        deficit = {  # None: the measure is unknown at the bound
            "deepest_yield_mm_over_limit": _over(last["deepest_yield_mm"], DEEPEST_YIELD_MM, 0.0),
            "sac_violators_over_limit": _over(last["sac_violators"], SAC_VIOLATORS, 0),
        }
    sim = cs.Similarity(
        chosen,
        base.centre_mm,
        {
            **{k: v for k, v in base.rule.items() if k not in ("used", "clamped", "rule")},
            "kind": "auto-room",
            "size_match_rule": base.rule["rule"],
            "size_match_used_if_it_drove": base.rule["used"],
            "used": float(chosen),
            "room": {
                "rule": "the similarity 1/0.90 of the accepted configuration, raised for room",
                "base_scale": BASE_SCALE,
                "basis": BASIS,
                "limits": {"deepest_yield_mm": DEEPEST_YIELD_MM, "sac_violators": SAC_VIOLATORS},
                "ladder": list(LADDER),
                "size_match_scale": size_match,
                "us_window_audit_needed": bool(chosen > BASE_SCALE + 1e-9),
                "chosen_scale": float(chosen),
                "reason": reason,
                "room_deficit_at_the_bound": deficit,
                "evaluations": rows,
                "search_seconds": time.time() - started,
                "pose_of_the_chosen_scale_reused": True,
                "confirmed": None,
            },
        },
    )
    log(f"chest scale {chosen:.4f} ({reason}; size match {size_match:.4f}, recorded only)")
    return sim, posed[float(chosen)]


def confirm(similarity, pose_report):
    """Record, from the fit's own pose stage at the chosen scale, whether the room is
    sufficient there; nothing is rescaled. A measure the pose report lacks (no swept frames, no
    yielding set) is ``None`` and ``sufficient`` reads ``None`` ("unknown"), never True."""
    room = (similarity.rule or {}).get("room")
    if room is None:
        return
    swept = pose_report.get("swept") or {}
    yielded = swept.get("to_be_accommodated") or {}
    nearest = yielded.get("min_native_yielding_distance_mm")
    numbers = {
        "deepest_yield_mm": None if nearest is None else max(0.0, -float(nearest)),
        "yielding_nodes": yielded.get("native_nodes_inside_yielding_set"),
        "sac_violators": swept.get("sac_margin_violated_nodes"),
    }
    missing = sorted(k for k in ("deepest_yield_mm", "sac_violators") if numbers[k] is None)
    room["confirmed"] = {
        **numbers,
        "sufficient": None if missing else bool(sufficient(numbers)),
        "unknown_because_missing": missing,
    }
