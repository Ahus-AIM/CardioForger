"""Closure test of the semilunar shells: the gate ``valve_shell_closure``.

A heart's aortic or pulmonary shell can be built, fitted and cleared of the wall (``valve_shells``)
and still not coapt under the closing load: heart 424's aortic valve (three free edges of 24.0,
29.9 and 29.7 mm) left a central hole of about 50 mm2 for 400 ms of the beat (regurgitant fraction
0.86), the first 395 fit's pulmonary valve 220 mm2 (1.19), while every closing valve of the seven
beat hearts has a gap of at most 1.3 mm2. The shape of the built shell does not separate them (the
gap at the closed reference is 1 to 4 mm2 on all of them; ``valve_shells`` records the cusp symmetry
and the root offset as warnings), the dynamics under the load do.

The test advances the shells of the valves stage (``valves/ring-valves``, built as the default
launch profile builds them: ``first_beat.valve_launch_options``, ``ShellHeartValves``) for
``DURATION_S`` at the beat's step, with the supports fixed at the prepared pose and the closing
pressure the beat applies to the valve in its first 150 ms (``CLOSING_PRESSURE_PA``, the median of
the leaflet pressures of the six accepted first beats of 870, 395, 823, 464, 879 and 373 over
20 to 150 ms: aortic -8.3 to -8.55 kPa, pulmonary -1.27 to -1.35 kPa; the mitral and tricuspid
loads are 0). The residual gap is the projected open area the hydraulics use
(``shell_bench.Orifice.area`` of the shell), taken before the 0.3 mm2 floor, as the median and the
maximum over the settled part of the window (``SETTLED_FROM_S`` on, after the 10 ms pressure ramp
and the first leaflet motion). A median above ``REFUSE_MM2`` refuses (gate
``valve_shell_closure``, :class:`ValveClosureError`), above ``WARN_MM2`` warns. The record has the
numbers of every valve, pass or not, and for a refused valve the free-edge length of each cusp, the
shortest cusp and the sector of the final gap.

It needs the shell dynamics, which run on CUDA: it belongs to the valves stage of ``whole_model``
(the chain's GPU session; about a minute) and records ``not_run`` without a CUDA device. It cannot
run in the build's heart stage, which is CPU only.
"""

from __future__ import annotations

import itertools

import numpy as np

GATE = "valve_shell_closure"
VALVES = ("aortic", "pulmonary")
# the beat's closing load per valve, Pa (leaflet pressure, negative = closing); see the module text
CLOSING_PRESSURE_PA = {"aortic": -8400.0, "pulmonary": -1300.0}
STEP_S = 0.001  # the beat's step
DURATION_S = 0.150  # the window in which the beat's own shells settle and, if they leak, leak
SETTLED_FROM_S = 0.050
REFUSE_MM2 = 5.0
WARN_MM2 = 2.0
SECTORS = 6  # the sector of the gap is named in 60 degree sectors of the annular plane


class ValveClosureError(RuntimeError):
    """A semilunar shell that does not close under the beat's closing load; ``gate`` names it and
    ``numbers`` is the closure record (every valve)."""

    gate = GATE

    def __init__(self, record):
        self.numbers = record
        bad = [v for v in VALVES if record["valves"][v]["status"] == "refused"]
        super().__init__(summary(record, bad))


def judge(median_mm2, maximum_mm2):
    """``"refused"``, ``"warning"`` or ``"pass"`` for the settled residual gap of one valve. A gap
    that is not a finite number (a shell whose positions left the finite range) is refused: a
    comparison with NaN is false, so it would otherwise pass."""
    if not (np.isfinite(median_mm2) and np.isfinite(maximum_mm2)):
        return "refused"
    if median_mm2 > REFUSE_MM2:
        return "refused"
    return "warning" if median_mm2 > WARN_MM2 else "pass"


def projected_gap(positions, arrays, resolution=160):
    """``(area_mm2, open_points)`` of the shell: the grid points inside the annulus (to the
    attachment line) whose ray along the annular axis passes no leaflet tissue, the measure of
    ``shell_bench.Orifice`` in numpy (a projected triangle, or a quarter of the summed vertex
    thickness around a projected edge, blocks a ray). ``positions`` are in the valve's local frame
    (+z downstream)."""
    tri = np.asarray(arrays["triangles"])
    fixed = np.asarray(arrays["fixed_mask"]).astype(bool)
    thickness = np.asarray(arrays["vertex_thickness_m"])
    p2 = np.asarray(positions)[:, :2]
    attached = p2[fixed]
    radius = float(np.hypot(attached[:, 0], attached[:, 1]).max())
    axis = np.linspace(-radius, radius, resolution)
    gx, gy = np.meshgrid(axis, axis)
    inside = gx**2 + gy**2 <= radius**2
    bins = 72
    angle = np.arctan2(attached[:, 1], attached[:, 0])
    index = ((angle + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    limit = np.full(bins, radius)
    filled = np.zeros(bins, bool)
    filled[index] = True
    np.minimum.at(limit, index, np.hypot(attached[:, 0], attached[:, 1]))
    centres = np.arange(bins)
    limit = np.interp(
        centres,
        np.concatenate([centres[filled] - bins, centres[filled], centres[filled] + bins]),
        np.tile(limit[filled], 3),
    )
    bin_of = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
    inside &= np.hypot(gx, gy) <= limit[bin_of]
    points = np.stack((gx[inside], gy[inside]), 1).astype(np.float32)
    cell = (axis[1] - axis[0]) ** 2
    a, b, c = (p2[tri[:, k]].astype(np.float32) for k in range(3))
    edges = np.unique(
        np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1), axis=0
    )
    u = p2[edges[:, 0]].astype(np.float32)
    d = (p2[edges[:, 1]] - p2[edges[:, 0]]).astype(np.float32)
    half = (0.25 * (thickness[edges[:, 0]] + thickness[edges[:, 1]])).astype(np.float32)

    def side(p, q, r):
        return (q[None, :, 0] - p[None, :, 0]) * (r[:, None, 1] - p[None, :, 1]) - (
            q[None, :, 1] - p[None, :, 1]
        ) * (r[:, None, 0] - p[None, :, 0])

    is_open = np.zeros(len(points), bool)
    for start in range(0, len(points), 1500):
        chunk = points[start : start + 1500]
        s0, s1, s2 = side(a, b, chunk), side(b, c, chunk), side(c, a, chunk)
        hit = (((s0 >= 0) & (s1 >= 0) & (s2 >= 0)) | ((s0 <= 0) & (s1 <= 0) & (s2 <= 0))).any(1)
        t = (
            ((chunk[:, None, :] - u[None]) * d[None]).sum(-1)
            / np.maximum((d * d).sum(-1), 1e-20)[None]
        ).clip(0, 1)
        near = (
            np.linalg.norm(u[None] + t[..., None] * d[None] - chunk[:, None, :], axis=-1)
            < half[None]
        ).any(1)
        is_open[start : start + 1500] = ~(hit | near)
    return float(is_open.sum() * cell * 1e6), points[is_open]


def free_edge_lengths_mm(positions, arrays):
    """Length (mm) of the free edge of each cusp."""
    ids, offsets = (
        np.asarray(arrays["free_edge_vertex_ids"]),
        np.asarray(arrays["free_edge_offsets"]),
    )
    x = np.asarray(positions)
    return [
        float(np.linalg.norm(np.diff(x[ids[a:b]], axis=0), axis=1).sum() * 1e3)
        for a, b in itertools.pairwise(offsets)
    ]


def describe(positions, arrays):
    """Where a shell's gap is and which cusp is short: the free-edge length of each cusp, the
    shortest, the number of the 60 degree sectors of the annular plane (counted from -x about +z)
    holding the open points, the radius of the open points and the gap area recomputed."""
    area, points = projected_gap(positions, arrays)
    lengths = free_edge_lengths_mm(positions, arrays)
    sectors = (
        np.histogram(np.degrees(np.arctan2(points[:, 1], points[:, 0])), SECTORS, (-180, 180))[
            0
        ].tolist()
        if len(points)
        else [0] * SECTORS
    )
    return {
        "gap_mm2_recomputed": area,
        "free_edge_length_mm_per_cusp": lengths,
        "short_cusp": int(np.argmin(lengths)),
        "free_edge_min_over_max": min(lengths) / max(lengths),
        "gap_sector_counts_60deg_from_minus_180": sectors,
        "gap_main_sector": int(np.argmax(sectors)),
        "gap_median_radius_mm": float(np.median(np.hypot(points[:, 0], points[:, 1])) * 1e3)
        if len(points)
        else None,
    }


def judge_valve(gaps_mm2, times_s):
    """The record of one valve from its gap series (mm2, at ``times_s``)."""
    gaps, times = np.asarray(gaps_mm2, float), np.asarray(times_s, float)
    settled = gaps[times >= SETTLED_FROM_S]
    median, maximum = float(np.median(settled)), float(settled.max())
    record = {
        "gap_mm2_median_settled": median,
        "gap_mm2_max_settled": maximum,
        "gap_mm2_first_step": float(gaps[0]),
        "gap_mm2_last_step": float(gaps[-1]),
        "settled_from_s": SETTLED_FROM_S,
        "steps": len(gaps),
        "refuse_above_mm2": REFUSE_MM2,
        "warn_above_mm2": WARN_MM2,
        "status": judge(median, maximum),
    }
    return record


def summary(record, refused):
    """The refusal sentence: the valve, its gap and the short cusp with the sector of the gap."""
    parts = []
    for valve in refused:
        v = record["valves"][valve]
        text = (
            f"the {valve} shell leaves a residual gap of {v['gap_mm2_median_settled']:.1f} mm2 "
            f"(median over {v['settled_from_s'] * 1e3:.0f} to {DURATION_S * 1e3:.0f} ms, maximum "
            f"{v['gap_mm2_max_settled']:.1f}; limit {REFUSE_MM2:g}) under "
            f"{-record['closing_pressure_pa'][valve]:.0f} Pa of closing load"
        )
        shape = v.get("shape")
        if shape:
            edges = ", ".join(f"{x:.1f}" for x in shape["free_edge_length_mm_per_cusp"])
            text += (
                f"; free edges {edges} mm "
                f"(cusp {shape['short_cusp']} shortest, {shape['free_edge_min_over_max']:.2f} of "
                f"the longest), gap in sector {shape['gap_main_sector']} of {SECTORS} at a median "
                f"radius of {shape['gap_median_radius_mm'] or 0:.1f} mm"
            )
        parts.append(text)
    return f"{GATE}: " + "; ".join(parts)


def shell_valves(valves_dir, device):
    """The shells of the valves stage as the default launch profile builds them (the beat's
    ``ShellHeartValves``): ring-fit aortic and mitral, tricuspid and pulmonary from
    ``valves_dir/ring-valves``."""
    from cardioforger.cli import SHELL_VALVE_CANDIDATES
    from cardioforger.components.ct_mesh.first_beat import valve_launch_options
    from cardioforger.components.shell_heart_valves import ShellHeartValves
    from cardioforger.core.simulate_defaults import EXECUTION_DEFAULTS

    options, flags = valve_launch_options(valves_dir)
    candidate = SHELL_VALVE_CANDIDATES[options["shell-valve-candidate"]]
    return ShellHeartValves(
        device,
        valves=("aortic", "mitral"),
        modulus_factor=1.0,
        modulus_factors={
            "mitral": options["shell-mitral-modulus-factor"],
            "tricuspid": options["shell-tricuspid-modulus-factor"],
            "pulmonary": options["shell-pulmonary-modulus-factor"],
        },
        right_valves_directory=options["shell-right-valves"],
        left_ring_refit="shell-left-ring-refit" in flags,
        ring_mitral=True,
        leak_m2=0.3e-6,
        preset=candidate["shell_valve_preset"],
        executor=candidate["shell_valve_executor"],
        frame_every_s=options["shell-valve-frame-every-ms"] * 1e-3,
        aortic_graph_dtype=EXECUTION_DEFAULTS["shell-aortic-graph-dtype"],
        aortic_steps_per_replay=EXECUTION_DEFAULTS["shell-aortic-steps-per-replay"],
        aortic_wall_execution=EXECUTION_DEFAULTS["shell-aortic-wall-execution"],
        aortic_force_execution=EXECUTION_DEFAULTS["shell-aortic-force-execution"],
    )


def gap_series(valves_dir, device):
    """``(times_s, {valve: gaps_mm2}, {valve: end positions})``: the shells advanced under the
    closing load, the projected open area of each semilunar shell after every step before the
    floor of the hydraulics, and the end positions of the shells."""
    import torch

    shells = shell_valves(valves_dir, device)
    load = torch.tensor(
        [0.0, 0.0, CLOSING_PRESSURE_PA["aortic"], CLOSING_PRESSURE_PA["pulmonary"]],
        dtype=torch.float64,
        device=shells.device,
    )
    steps = round(DURATION_S / STEP_S)
    times = np.arange(1, steps + 1) * STEP_S
    gaps = {valve: [] for valve in VALVES}
    for k in range(steps):
        shells.advance(load, STEP_S, k * STEP_S)
        for valve in VALVES:
            entry = shells.valves[valve]
            gaps[valve].append(float(entry["orifice"].area(entry["x"])[0]) * 1e6)
    ends = {v: shells.valves[v]["x"][0].detach().cpu().numpy() for v in VALVES}
    return times, {v: np.asarray(g) for v, g in gaps.items()}, ends


def closure_test(valves_dir, device="cuda:0", *, series=None):
    """The closure record of the shells in ``valves_dir`` (every valve, pass or not):
    ``{"gate", "closing_pressure_pa", "duration_s", "step_s", "valves": {valve: record},
    "status", "seconds"}``. Raises :class:`ValveClosureError` (with the record) when a valve is
    refused. ``series`` replaces the dynamics by ``(times, gaps, end positions)`` (tests)."""
    import time
    from pathlib import Path

    started = time.perf_counter()
    times, gaps, ends = series if series is not None else gap_series(valves_dir, device)
    ring = Path(valves_dir) / "ring-valves"
    valves = {}
    for valve in VALVES:
        with np.load(ring / f"{valve}.npz", allow_pickle=True) as z:
            arrays = {k: z[k] for k in z.files}
        valves[valve] = judge_valve(gaps[valve], times)
        if valves[valve]["status"] != "pass":
            valves[valve]["shape"] = describe(ends[valve], arrays)
    status = (
        "refused"
        if any(v["status"] == "refused" for v in valves.values())
        else "warning"
        if any(v["status"] == "warning" for v in valves.values())
        else "pass"
    )
    record = {
        "gate": GATE,
        "closing_pressure_pa": CLOSING_PRESSURE_PA,
        "duration_s": DURATION_S,
        "step_s": STEP_S,
        "valves": valves,
        "status": status,
        "seconds": time.perf_counter() - started,
    }
    if status == "refused":
        raise ValveClosureError(record)
    return record
