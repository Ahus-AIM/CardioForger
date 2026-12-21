"""Deterministic scans of the tube construction: hand-over stations by the length rule, vein
entries.

Every choice is the evaluation of closed-form curves (``vessel_curves``, ``vessel_tubes_length``)
for all candidates and the selection of the first one that meets a rule; nothing is searched among
neighbors and no state is carried between choices, so two runs give the same tubes.

* ``artery_stations``: the hand-over of an artery is the nearest station of the patient's
  centerline at which the minimum-bending curve from the moving ring keeps its radius of curvature
  over lumen radius at the limit in every frame of the beat;
* ``vein_options``: for one vein, every entry vertex of its patch x every direction of the cone
  around the inward wall normal x every station; per (vertex, direction) the nearest station that
  meets the rule (and does not penetrate the swept heart or bone), then the options in the order of
  that station and of the bending. Directions up to 45 degrees from the normal everywhere, up to 60
  where the oval mouth lies on free wall with margin.
"""

from __future__ import annotations

import numpy as np
import torch

from cardioforger.anatomy import vessel_curves as vc
from cardioforger.anatomy import vessel_tubes_clear as cl
from cardioforger.anatomy import vessel_tubes_heart as vh
from cardioforger.anatomy import vessel_tubes_length as ln

CHUNK = 4096
STATION_STEP_MM = 1.0
VEIN_STATION_STEP_MM = 2.0
MIN_FREE_MM = 12.0
"""A vein tube is at least this long (the antral taper and the mouth need the length)."""
SHORTLIST = 12
"""Entry vertices of a vein kept for the scan of all directions."""
SEPARATION_MM = 5.0
"""The shortlisted vertices of one vein are at least this far apart (chest mm, frame 0)."""
STATION_BUCKET_MM = 4.0
"""Options whose nearest valid stations lie in one bucket of this size are ordered by bending."""
MAX_OPTIONS = 60
PER_VERTEX = 4
"""Options kept per entry vertex (the best directions), so that a vein whose best vertex is taken
by a vein of higher precedence has others."""
VERIFY_EXTRA_MM = 14.0
"""A station that fails in some frame of the beat moves outward by at most this much."""
SAMPLES = 12


def solve_rest_batch(p0, t0, p1, t1, r0, r1, trans, device, *, k_s=ln.REST_STIFFNESS,
                     chunk=CHUNK):  # fmt: skip
    """Rest curves of flat batches (numpy [N,...]) in chunks: ``a0``, ``a1``, ``length``, ``ratio``
    (least Rc / r) and ``turning`` (the bending energy in lumen radii times the length, about the
    square of the turn in radians) as numpy arrays."""
    n = len(p0)
    out = {k: [] for k in ("a0", "a1", "length", "ratio", "turning")}
    tt = lambda a, s: torch.as_tensor(np.asarray(a)[s], device=device, dtype=torch.float64)  # noqa: E731
    for i in range(0, n, chunk):
        s = slice(i, i + chunk)
        q0, u0, q1, u1 = tt(p0, s), tt(t0, s), tt(p1, s), tt(t1, s)
        a, b, c = tt(r0, s), tt(r1, s), tt(trans, s)
        r = ln.solve_rest(q0, u0, q1, u1, k_s, (a, b, c))
        length, ratio = ln.curve_figures(q0, u0, r["a0"], q1, u1, r["a1"], a, b, c)
        out["a0"].append(r["a0"].cpu().numpy())
        out["a1"].append(r["a1"].cpu().numpy())
        out["length"].append(length.cpu().numpy())
        out["ratio"].append(ratio.cpu().numpy())
        out["turning"].append((r["energy"] * length).cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items()}


def first_valid(valid, axis=-1):
    """Index of the first True along ``axis`` (-1 where none)."""
    idx = np.argmax(valid, axis=axis)
    return np.where(valid.any(axis=axis), idx, -1)


# --------------------------------------------------------------------------- arteries
def artery_stations(end, chain, lo, hi, limit, device, *, step=STATION_STEP_MM):
    """Hand-over stations of an artery tube in the order of the length rule (mm of the patient's
    chain, in ``[lo, hi]``): first the stations at which the curve from the ring ``end`` keeps
    ``Rc / r`` at ``limit`` in every frame of the beat and the length change over the beat within
    ``LENGTH_CHANGE_LIMIT``, nearest first; then those that keep ``Rc / r`` only; then the others
    by decreasing ``Rc / r``. Returns the stations and a record of the scan."""
    stations = np.arange(np.ceil(lo / step) * step, hi + 1e-9, step)
    limit = limit * ln.LIMIT_MARGIN
    sc = ln.station_scan(
        torch.as_tensor(end.centre_mm, device=device, dtype=torch.float64),
        torch.as_tensor(end.direction, device=device, dtype=torch.float64),
        torch.as_tensor(end.radius_mm, device=device, dtype=torch.float64),
        chain.at("position_mm", stations), chain.at("tangent", stations),
        chain.at("radius_mm", stations), end.transition_mm,
    )  # fmt: skip
    ratio, change = sc["ratio_min"], sc["length_change"]
    ok_both = (ratio >= limit) & (change <= ln.LENGTH_CHANGE_LIMIT)
    ok_ratio = (ratio >= limit) & ~ok_both
    rest = np.nonzero(~(ok_both | ok_ratio))[0]
    order = np.concatenate([
        np.nonzero(ok_both)[0], np.nonzero(ok_ratio)[0],
        rest[np.argsort(-ratio[rest], kind="stable")],
    ]).astype(int)  # fmt: skip
    rule = ("nearest station that meets the limit in every frame" if ok_both.any() else
            "nearest station that meets the radius limit" if ok_ratio.any() else
            "no station meets the limit: by decreasing radius of curvature")  # fmt: skip
    record = {"limit": float(limit), "rule": rule, "stations_mm": stations.tolist(),
              "n_meeting_limit": int(ok_both.sum() + ok_ratio.sum()),
              "ratio_min": ratio.tolist(), "length_change": change.tolist()}  # fmt: skip
    return stations[order], record


# --------------------------------------------------------------------------- the veins
def _nms(position, scores, k, separation):
    """Indices of the ``k`` best-scoring entries that are at least ``separation`` apart."""
    order = np.argsort(scores, kind="stable")
    keep = []
    for i in order:
        if not np.isfinite(scores[i]):
            break
        if all(np.linalg.norm(position[i] - position[j]) >= separation for j in keep):
            keep.append(int(i))
            if len(keep) == k:
                break
    return np.array(keep, int)


def curve_violation(p0, t0, p1, t1, a0, a1, length, gap_fn, exempt_mm, samples=SAMPLES):
    """Deficit (mm) of each curve [N] against the swept heart (beyond ``exempt_mm`` [N] along the
    curve) and bone, at ``samples`` points of its parameter. ``gap_fn`` maps points [P,3] to a dict
    of gaps (mm, the tube radius already taken off) for ``heart`` and ``rigid`` (and ``far``, the
    systems of higher precedence, for a vein). The need of bone is
    a millimetre, lowered to the gap the patient's own vessel has at the hand-over."""
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float64)  # noqa: E731
    u = torch.linspace(0.0, 1.0, samples, dtype=torch.float64)
    x = vc.points(t(p0), t(t0), t(a0), t(p1), t(t1), t(a1), u).numpy()  # [N,Q,3]
    g = gap_fn(x.reshape(-1, 3))
    n = len(x)
    arc = np.asarray(length)[:, None] * u.numpy()[None]
    hh = g["heart"].reshape(n, samples)
    heart = np.where(arc <= np.asarray(exempt_mm)[:, None], np.inf, hh)
    need_h = np.minimum(-cl.HEART_TOLERANCE_MM, hh[:, -1] - cl.INHERITED_MM)
    out = np.maximum(need_h - heart.min(1), 0.0)
    gg = g["rigid"].reshape(n, samples)
    need = np.minimum(cl.CLEARANCE_MM, gg[:, -1] - cl.INHERITED_MM)
    out = out + np.maximum(need - gg[:, 1:].min(1), 0.0)
    if "far" in g:  # the whole of every system of higher precedence
        ff = g["far"].reshape(n, samples)
        need = np.minimum(cl.CLEARANCE_MM, ff[:, -1] - cl.INHERITED_MM)
        out = out + np.maximum(need - ff[:, 1:].min(1), 0.0)
    return out


def _order_key(o):
    """The order of the length rule: valid options first, then by the nearest valid station in
    buckets of ``STATION_BUCKET_MM``, then by the least bending, then by position in the tables."""
    return (not o["valid"], np.floor(o["station"] / STATION_BUCKET_MM), o["turning"], o["vertex"],
            o["station"], o["polar"], o["azimuth"])  # fmt: skip


def vein_options(chain, stations, ostial_mm, vertices, frames_v, positions0, transition_mm,
                 max_polar, device, *, allowed_station=None, shortlist=SHORTLIST, table=None,
                 gap_fn=None, exempt_mm=None, limit=ln.BEND_LIMIT):  # fmt: skip
    """Options of one vein in the order of the length rule.

    ``vertices`` [V] entry candidates, ``frames_v`` [F,V,3,3] their frames, ``positions0`` [V,3] at
    frame 0, ``transition_mm`` [V] the radius transition of a tube from each vertex,
    ``max_polar`` [V] the largest angle from the wall normal (radians) allowed at each vertex,
    ``table`` the
    (polar, azimuth) directions. ``allowed_station`` [S] bool (the calibre rule of the caller).

    For every (vertex, direction) the nearest station with ``Rc / r`` at ``limit`` for the curve at
    rest, at least ``MIN_FREE_MM`` long, outside the swept heart and bone; the options are ordered
    by that station (in buckets of ``STATION_BUCKET_MM``) and the bending. Each has the station,
    direction, the magnitudes and the figures of the rest curve and the stations from there on that
    stay valid. Verification over the beat is ``verify``."""
    limit = limit * ln.LIMIT_MARGIN
    s = np.asarray(stations, np.float64)
    ok_s = np.ones(len(s), bool) if allowed_station is None else np.asarray(allowed_station, bool)
    table = vh.cone_table() if table is None else table
    st_idx = np.nonzero(ok_s)[0]
    p1 = chain.at("position_mm", s)[st_idx]
    t1 = chain.at("tangent", s)[st_idx]
    r1 = chain.at("radius_mm", s)[st_idx]
    n_s = len(st_idx)
    pos0 = np.asarray(positions0, np.float64)

    def evaluate(vs, dir_rows):
        """Rest figures of vertices ``vs`` (indices into ``vertices``) x directions (rows of the
        table) x stations: arrays [n_v, n_d, n_s]."""
        n_v, n_d = len(vs), len(dir_rows)
        dirs = np.stack(
            [vh.frame_direction(frames_v[:1, vs], table[d, 0], table[d, 1])[0] for d in dir_rows], 1
        )  # [n_v, n_d, 3]
        shape = (n_v, n_d, n_s)
        b = lambda a, extra: np.ascontiguousarray(  # noqa: E731
            np.broadcast_to(a, shape + extra).reshape(-1, *extra)
        )
        p0 = b(pos0[vs][:, None, None], (3,))
        t0 = b(dirs[:, :, None], (3,))
        q1 = b(p1[None, None], (3,))
        u1 = b(t1[None, None], (3,))
        r0 = b(np.full((1, 1, 1), ostial_mm), ())
        rr1 = b(r1[None, None], ())
        tr = b(np.asarray(transition_mm)[vs][:, None, None], ())
        r = solve_rest_batch(p0, t0, q1, u1, r0, rr1, tr, device)
        viol = np.zeros(len(p0))
        if gap_fn is not None:
            ex = b(np.asarray(exempt_mm)[vs][:, None, None], ())
            viol = curve_violation(p0, t0, q1, u1, r["a0"], r["a1"], r["length"], gap_fn, ex)
        valid = (r["ratio"] >= limit) & (r["length"] >= MIN_FREE_MM) & (viol <= 1e-9)
        out = {k: v.reshape(shape) for k, v in r.items()}
        out["valid"], out["viol"] = valid.reshape(shape), viol.reshape(shape)
        return out

    # ---- 1: every vertex, the wall normal and the outermost ring of the cone
    ring = np.nonzero(np.isclose(table[:, 0], table[:, 0].max()))[0]
    coarse = [0, *ring.tolist()]
    r = evaluate(np.arange(len(vertices)), coarse)
    first = first_valid(r["valid"])  # [V, D]
    reach = np.where(first >= 0, first, n_s + 1).min(1)
    turning = np.where(r["valid"], r["turning"], np.inf).min((1, 2))
    score = np.where(reach <= n_s, reach * 1e3 + turning, 1e6 - r["ratio"].max((1, 2)))
    chosen = _nms(pos0, score, shortlist, SEPARATION_MM)
    # ---- 2: all directions (of the allowed cone of the vertex) of the chosen vertices
    r2 = evaluate(chosen, np.arange(len(table)))
    options = []
    for ci, v in enumerate(chosen):
        mine = []
        for d in range(len(table)):
            if table[d, 0] > max_polar[v] + 1e-9:
                continue
            ok = r2["valid"][ci, d]
            i = int(np.argmax(ok)) if ok.any() else int(np.argmax(r2["ratio"][ci, d]))
            mine.append({
                "vertex": int(v), "dir": int(d), "station": float(s[st_idx[i]]),
                "polar": float(table[d, 0]), "azimuth": float(table[d, 1]),
                "valid": bool(ok.any()), "ratio_rest": float(r2["ratio"][ci, d, i]),
                "a0": float(r2["a0"][ci, d, i]), "a1": float(r2["a1"][ci, d, i]),
                "length": float(r2["length"][ci, d, i]), "turning": float(r2["turning"][ci, d, i]),
                "viol": float(r2["viol"][ci, d, i]),
                "valid_stations": s[st_idx][ok].tolist(),
            })  # fmt: skip
        mine.sort(key=_order_key)
        options.extend(mine[:PER_VERTEX])
    options.sort(key=_order_key)
    return options[:MAX_OPTIONS]


def verify(option, chain, end, device, limit=ln.BEND_LIMIT):
    """The option over the whole beat at its station and, where some frame breaks the limit, at
    the following valid stations (up to ``VERIFY_EXTRA_MM``): the option with ``station``, the
    magnitudes of every frame (``frames_a0``, ``frames_a1``), ``ratio_all_frames``,
    ``length_change`` and ``ok`` (the rule is met in every frame)."""
    t = lambda a: torch.as_tensor(np.asarray(a), device=device, dtype=torch.float64)  # noqa: E731
    limit = limit * ln.LIMIT_MARGIN
    stations = [x for x in option["valid_stations"] if x <= option["station"] + VERIFY_EXTRA_MM]
    best = None
    for s_h in stations or [option["station"]]:
        p1, t1 = t(chain.at("position_mm", s_h)), t(chain.at("tangent", s_h))
        r1 = t(float(chain.at("radius_mm", s_h)))
        f = ln.station_figures(t(end.centre_mm), t(end.direction), p1, t1, t(end.radius_mm), r1,
                               end.transition_mm)  # fmt: skip
        ratio = float(f["ratio"].min())
        change = float((f["length"] / f["length"][0] - 1.0).abs().max())
        if best is None or ratio > best[1]:
            best = (s_h, ratio, change, f)
        if ratio >= limit and change <= ln.LENGTH_CHANGE_LIMIT:
            best = (s_h, ratio, change, f)
            break
    s_h, ratio, change, f = best
    return dict(option, station=float(s_h), ratio_all_frames=ratio, length_change=change,
                frames_a0=f["a0"].cpu().numpy(), frames_a1=f["a1"].cpu().numpy(),
                ok=bool(ratio >= limit))  # fmt: skip
