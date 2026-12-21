"""Beat realism report of a whole-model run: screening flags from the saved beat (report only).

    python -m cardioforger.components.ct_mesh.beat_realism RUN_DIR [RUN_DIR ...] [--beat N]

``RUN_DIR`` is a ``full-beat`` folder (``record.zarr``, ``metrics.json``, ``shell-valves/``). Each
beat of the record is analyzed from the valve model's own flows, the cavity volumes and the
pressures of the record, and the result is written to ``RUN_DIR/beat-realism.json`` next to the
metrics. Nothing here fails a run: it names flags so that a cohort heart does not depend on
someone noticing a leaking valve, an atrium larger than its ventricle or a stuck leaflet. The
thresholds are screening values for a simulated cohort, not clinical criteria.

Channels read: ``circulation[:, 0|3|4|7]`` the cavity volumes (LV, RA, RV, LA, ml);
``circulation[:, 8..11]`` the flows through the aortic, tricuspid, pulmonary and mitral valve of
the circulation model (ml/s, positive in the physiological direction);
``pressure_mmhg_lv_ra_rv_la``; ``aortic_lumen_pressure_mmhg``. The shell valves' orifice areas are
the record's ``shell_<valve>_area_m2`` series at its export cadence (``shell_valid`` and NaN
samples skipped); their wall-certificate counters come from ``shell-valves/shell-valves.json``.

Each beat also carries a ``filling`` block (report only, no flag): the diastolic filling pattern of
the filling cycle that starts at the ventricular activation of that beat. See ``filling_cycles``
for the definitions.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from cardioforger.components.ct_mesh.cycle import DEFAULT_CYCLE_S

PARTIAL_WINDOW_TOLERANCE_S = 0.02  # a trailing window this close to a full period is a whole beat
# Screening thresholds (simulated cohort, not clinical criteria); one comment each.
REGURGITANT_FRACTION_MAX = 0.15  # backward over forward volume of any valve
LV_EF_RANGE = (0.45, 0.75)  # left ventricular ejection fraction
RV_EF_RANGE = (0.35, 0.75)  # right ventricular ejection fraction
STROKE_VOLUME_MISMATCH_MAX = 0.20  # relative LV/RV stroke volume difference (both sources)
ATRIUM_OVER_VENTRICLE_NOTE = 1.0  # an atrium above this share of its ventricle's EDV is noted
# LV cavity over LV wall (label 31) volume of the reference state below which the CT is suspected
# to be a systolic one. The fitted meshes of the cohort: 0.50 (146) and 0.65 (373) against 0.87
# (the lowest unremarkable heart, 118) to 1.20 (`fit-robust/phase_signature.txt`).
LV_CAVITY_OVER_WALL_MIN = 0.75
LV_WALL_LABEL = 31
LV_CAVITY_SURFACE = 131
LA_PEAK_MMHG_MAX = 20.0  # peak left atrial pressure
LV_PEAK_MMHG_RANGE = (90.0, 160.0)  # peak left ventricular pressure
SEMILUNAR_MIN_OVER_MAX_AREA = (
    0.05  # a semilunar valve whose smallest area exceeds this share never closed
)
CERTIFICATE_QUERIES_REBUILT_MAX = 50  # wall-certificate queries rebuilt by the exact search
CERTIFICATE_WORST_USE_MAX = 2.0  # worst two-path use over the margin
OPEN_FLOW_ML_S = 2.0  # a valve counts as open above this forward flow
REPLAY_SPEED_SHARE_ABOVE = 5.0  # a replay frame counts as fast above this maximum speed (m/s)
REPLAY_FAST_FRAME_SHARE_MAX = 0.10  # more than this share of fast frames flags the replay
REPLAY_SPEED_MAX_M_S = 15.0  # maximum speed in blood after the start of the replay (m/s)
REPLAY_START_FROM_REST_S = 0.02  # the replay's first frames, excluded from the maximum-speed flag
REPLAY_SPEED_THRESHOLDS_M_S = (2.0, 5.0, 10.0)  # frame shares reported above these speeds
REPLAY_EXTERIOR_FAST_FRAME_SHARE_MAX = 0.10  # the same limit for the exterior support
# Valve flows: column of ``circulation`` and the pressure/cavity pairs used below.
VALVE_COLUMN = {"aortic": 8, "tricuspid": 9, "pulmonary": 10, "mitral": 11}
VOLUME_COLUMN = {"LV": 0, "RA": 3, "RV": 4, "LA": 7}
# Filling pattern (the ``filling`` block; definitions in ``filling_cycles``).
ONSET_PRESSURE_MMHG = 40.0  # a ventricular activation is the upward crossing of this LV pressure
FILLING_OPEN_FLOW_ML_S = 5.0  # a valve is open in the filling run above this smoothed forward flow
FILLING_SMOOTHING_SAMPLES = 5  # centered boxcar of the flow before the peaks are located
FILLING_PEAK_PROMINENCE = 0.05  # a wave counts as a peak when this share of the run's maximum
FILLING_DECELERATION_BAND = (0.8, 0.4)  # E decline used for the deceleration time (share of peak)
# The absolute times below (and ``FILLING_PREVIOUS_TAIL_S``) are measured from the ventricular
# activation, which follows the atrial stimulus by the AV delay and not the cycle length: they do
# not scale with the period (``cycle`` lists every window and the reason).
FILLING_WINDOW_EXTENSION_S = (
    0.03  # the closing of the valve is looked for this long past the next onset
)
FILLING_A_PASSED_SHARE = 0.5  # an unfinished cycle's A peak counts once the flow fell to this share
FILLING_PREVIOUS_TAIL_S = 0.1  # an open run at the activation ending within this is the last A
FILLING_PRESSURE_SKIP_S = 0.2  # the LV minimum is looked for from this long after the onset
THRESHOLDS_NOTE = (
    "The thresholds are screening values for a simulated cohort, not clinical criteria; a first "
    "beat from rest is not a periodic state."
)


def _beat_windows(times, period=DEFAULT_CYCLE_S):
    """Beat index per frame: frames within 1.25 frame intervals after a beat end stay in it."""
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.002
    return np.maximum(np.floor((np.asarray(times) - 1.25 * dt) / period), 0).astype(int)


def _partial_tail(times, period=DEFAULT_CYCLE_S):
    """The trailing window shorter than a beat as ``(beat index, frame mask)``, else ``None``.

    The last window counts as a beat when it reaches the end of its period within
    ``PARTIAL_WINDOW_TOLERANCE_S`` (a record of 798 or 800 steps is one whole beat); a shorter
    tail after at least one whole beat (a record that stops early in the next beat) is a
    partial window. A record shorter than one period has no whole beat before it, so its only
    window stays reported as beat 1, as before."""
    times = np.asarray(times, float)
    index = _beat_windows(times, period)
    last = int(index.max())
    if last <= 0 or times[-1] >= (last + 1) * period - PARTIAL_WINDOW_TOLERANCE_S:
        return None
    return last, index == last


def _integral(t, y):
    return float(np.trapezoid(y, t)) if len(t) > 1 else 0.0


def _valve_flows(t, flow):
    forward = _integral(t, np.clip(flow, 0.0, None))
    backward = _integral(t, np.clip(flow, None, 0.0))
    open_t = t[flow > OPEN_FLOW_ML_S]
    return {
        "forward_ml": forward,
        "backward_ml": backward,
        "regurgitant_fraction": (-backward / forward) if forward > 0 else None,
        "peak_forward_ml_s": float(flow.max()),
        "peak_backward_ml_s": float(flow.min()),
        "opens_s": float(open_t.min()) if len(open_t) else None,
        "closes_s": float(open_t.max()) if len(open_t) else None,
    }


def _ventricle(t, volume, flow):
    """End-diastolic (peak before the valve opens) and end-systolic (smallest after) volumes."""
    open_t = t[flow > OPEN_FLOW_ML_S]
    if len(open_t):
        before = t <= open_t.min()
        edv = float(volume[before].max())
        esv = float(volume[t >= open_t.min()].min())
    else:  # the valve never opened: whole-beat extremes, flagged separately
        edv, esv = float(volume.max()), float(volume.min())
    return {
        "edv_ml": edv,
        "esv_ml": esv,
        "stroke_volume_ml": edv - esv,
        "ejection_fraction": (edv - esv) / edv if edv > 0 else None,
    }


def _upcrossings(t, x, level):
    """Times (linear interpolation) at which ``x`` rises through ``level``."""
    below_to_above = np.nonzero((x[:-1] < level) & (x[1:] >= level))[0]
    if not len(below_to_above):
        return np.array([])
    i = below_to_above
    return t[i] + (level - x[i]) / (x[i + 1] - x[i]) * (t[i + 1] - t[i])


def _smooth(x, n=FILLING_SMOOTHING_SAMPLES):
    return np.convolve(np.pad(x, (n // 2, n // 2), mode="edge"), np.ones(n) / n, mode="valid")


def _filling_wave(t, flow, start, end, complete):
    """E and A of one inflow valve in the filling cycle ``[start, end]`` (see ``filling_cycles``).

    ``end`` is the next ventricular activation when ``complete``, else the end of the record. The
    entry always carries ``status``: ``ok`` (E and A found), ``fused`` (one hump only: the waves
    merge and no E/A is given), ``e_wave_not_resolved`` (an unfinished cycle without an E peak),
    ``a_peak_in_record_cycle_open`` (an unfinished cycle whose A peak is passed),
    ``a_wave_not_in_record`` (an unfinished cycle: E only) or ``no_filling``."""
    from scipy.signal import find_peaks

    stop = end + FILLING_WINDOW_EXTENSION_S if complete else end + 1e-9
    window = (t >= start) & (t < stop)
    tt, raw = t[window], flow[window]
    entry = {"status": "no_filling", "complete_cycle": bool(complete)}
    if len(tt) < 3:
        return entry, None
    q = _smooth(raw)
    open_ = q > FILLING_OPEN_FLOW_ML_S
    runs, begin = [], None
    for i, o in enumerate(open_):
        if o and begin is None:
            begin = i
        if not o and begin is not None:
            runs.append((begin, i))
            begin = None
    if begin is not None:
        runs.append((begin, len(q)))
    if runs and runs[0][0] == 0 and tt[runs[0][1] - 1] - start < FILLING_PREVIOUS_TAIL_S:
        runs = runs[1:]  # the closing of the previous cycle's A wave, still open at the activation
    if not runs:
        return entry, None
    s, e = runs[0][0], runs[-1][1]  # first opening to last closing: E and A with a gap between
    peaks, _ = find_peaks(q[s:e], prominence=FILLING_PEAK_PROMINENCE * q[s:e].max())
    peaks = peaks + s
    entry["opens_s"] = float(tt[s])
    entry["closes_s"] = float(tt[e - 1]) if (complete or e < len(q)) else None
    if not len(peaks):
        entry["status"] = "e_wave_not_resolved" if not complete else "fused"
        if complete:
            entry["single_peak_ml_s"] = float(q[s:e].max())
        return entry, None
    ie = int(peaks[0])
    entry["e_peak_ml_s"] = float(q[ie])
    entry["e_peak_s"] = float(tt[ie])
    upper, lower = FILLING_DECELERATION_BAND
    ia = itrough = a_candidate = None
    if complete and len(peaks) < 2:
        entry["status"] = "fused"
        entry["single_peak_ml_s"] = float(q[ie])
        for key in ("e_peak_ml_s", "e_peak_s"):
            entry.pop(key)
        return entry, None
    if len(peaks) >= 2:
        later = peaks[1:]
        ia = int(later[np.argmax(q[later])])
        a_candidate = ia
        passed = bool(q[ia:].min() <= FILLING_A_PASSED_SHARE * q[ia])  # flow fell after the peak
        if complete or passed:
            itrough = ie + int(np.argmin(q[ie : ia + 1]))
            entry |= {
                "status": "ok" if complete else "a_peak_in_record_cycle_open",
                "a_peak_ml_s": float(q[ia]),
                "a_peak_s": float(tt[ia]),
                "e_over_a": float(q[ie] / q[ia]),
                "trough_ml_s": float(q[itrough]),
                "trough_s": float(tt[itrough]),
                "e_volume_ml": _integral(tt[s : itrough + 1], raw[s : itrough + 1]),
            }
            if complete:
                entry["a_volume_ml"] = _integral(tt[itrough:e], raw[itrough:e])
                total = entry["e_volume_ml"] + entry["a_volume_ml"]
                entry["a_share_of_filling"] = entry["a_volume_ml"] / total if total > 0 else None
            else:  # integrated to the end of the record: the closing of the valve is not in it
                entry["a_volume_partial_ml"] = _integral(tt[itrough:], raw[itrough:])
        else:
            ia = None
    if itrough is None:
        entry["status"] = "a_wave_not_in_record"
    # deceleration time: straight line through the E decline between 80 % and 40 % of its peak
    if itrough is not None:
        stop_index = itrough
    elif a_candidate is not None:  # an A peak not yet passed: the decline ends where A begins
        stop_index = ie + int(np.argmin(q[ie : a_candidate + 1]))
    else:  # the decline ends at the smallest flow after E (the record's end if still falling)
        stop_index = ie + int(np.argmin(q[ie:]))
    segment = np.arange(ie, stop_index + 1)
    used = segment[(q[segment] <= upper * q[ie]) & (q[segment] >= lower * q[ie])]
    entry["deceleration_time_ms"] = None
    if len(used) >= 3:
        slope, intercept = np.polyfit(tt[used], q[used], 1)
        if slope < 0:
            entry["deceleration_time_ms"] = float((-intercept / slope - tt[ie]) * 1e3)
    return entry, {"e": ie, "a": ia, "trough": itrough, "tt": tt}


def filling_cycles(times, circulation, pressures):
    """Diastolic filling pattern per filling cycle of a record (report only).

    A filling cycle runs from one ventricular activation to the next; an activation is the upward
    crossing of ``ONSET_PRESSURE_MMHG`` (40 mmHg) by the LV pressure, interpolated linearly. The
    cycle starting at the activation of beat k is reported with beat k (one entry per activation
    in ``onsets_s``). The last activation's cycle is ``complete`` only when the record holds the
    next one. An unfinished cycle reports the E side; its A peak (with E/A and the E volume) is
    reported only when a resolved peak after E lies in the record and the flow has fallen to at
    most half of it before the record ends (status ``a_peak_in_record_cycle_open``; the A volume is
    then ``a_volume_partial_ml``, integrated to the record's end, and nothing that needs the
    closing of the valve or the next activation is given). Otherwise the entry says
    ``a_wave_not_in_record`` instead of guessing.

    Per cycle, for the mitral valve (``circulation[:, 11]``) and the tricuspid valve (``[:, 9]``):

    * the flow is smoothed with a centered five-sample boxcar; the valve is open where the
      smoothed flow exceeds ``FILLING_OPEN_FLOW_ML_S`` (5 mL/s) within the cycle (plus 30 ms past
      the next activation, so a valve closing just after it is included). An open run that
      touches the activation and ends within 0.1 s is the closing of the previous A wave and is
      dropped. Filling opens at the start of the first remaining run and closes at the end of the
      last, so E and A separated by a stretch of no flow belong to one filling;
    * peaks are found on the smoothed flow with a prominence of 5 % of the run's maximum; E is the
      first peak, A the highest later peak; the trough is the smallest flow between them. One hump
      only is ``fused`` (the waves merge: no E/A is given, only the single peak); no run is
      ``no_filling``;
    * ``e_volume_ml`` is the integral of the (unsmoothed) flow from opening to the trough,
      ``a_volume_ml`` from the trough to closing, ``a_share_of_filling`` their ratio to the sum;
    * the deceleration time extrapolates a straight line fitted to the smoothed E decline between
      80 % and 40 % of the E peak (at least three samples, falling slope, before the trough) to
      zero flow and subtracts the time of the E peak; ``None`` when the decline is cut off by the A
      wave or the record before it has three samples in the band.

    Mitral-side extras: ``isovolumic_relaxation_ms`` (last aortic flow above 5 mL/s to the mitral
    opening), the opening and E peak times after the activation (ms), the LV minimum pressure
    from 0.2 s after the activation to the E-A trough (to 0.1 s after the E peak when there is no
    trough), and the LV and LA pressures at the E peak. A first beat from rest starts from an
    unloaded state: its first cycle is reported like any other but is not a periodic filling.
    """
    times = np.asarray(times, float)
    c = np.asarray(circulation, float)
    p = np.asarray(pressures, float)
    onsets = _upcrossings(times, p[:, 0], ONSET_PRESSURE_MMHG)
    cycles = []
    for k, start in enumerate(onsets):
        complete = k + 1 < len(onsets)
        end = float(onsets[k + 1]) if complete else float(times[-1])
        cycle = {
            "onset_s": float(start),
            "next_onset_s": float(onsets[k + 1]) if complete else None,
            "complete": bool(complete),
        }
        waves = {}
        details = {}
        for name, column in (
            ("mitral", VALVE_COLUMN["mitral"]),
            ("tricuspid", VALVE_COLUMN["tricuspid"]),
        ):
            waves[name], details[name] = _filling_wave(times, c[:, column], start, end, complete)
        mitral = waves["mitral"]
        detail = details["mitral"]
        if detail is not None and "opens_s" in mitral:
            opening = mitral["opens_s"]
            mitral["opens_after_onset_ms"] = float((opening - start) * 1e3)
            mitral["e_peak_after_onset_ms"] = float((mitral["e_peak_s"] - start) * 1e3)
            aortic_open = (
                (times >= start)
                & (times < opening)
                & (c[:, VALVE_COLUMN["aortic"]] > FILLING_OPEN_FLOW_ML_S)
            )
            if aortic_open.any():
                closure = float(times[aortic_open].max())
                mitral["aortic_closure_s"] = closure
                mitral["isovolumic_relaxation_ms"] = float((opening - closure) * 1e3)
            upper = mitral.get("trough_s", mitral["e_peak_s"] + 0.1)
            window = (times >= start + FILLING_PRESSURE_SKIP_S) & (times <= upper)
            if window.any():
                mitral["lv_minimum_pressure_mmhg"] = float(p[window, 0].min())
            mitral["lv_pressure_at_e_peak_mmhg"] = float(
                np.interp(mitral["e_peak_s"], times, p[:, 0])
            )
            mitral["la_pressure_at_e_peak_mmhg"] = float(
                np.interp(mitral["e_peak_s"], times, p[:, 3])
            )
        cycle |= waves
        cycles.append(cycle)
    return {
        "onsets_s": [float(x) for x in onsets],
        "cycles": cycles,
        "definition": "see beat_realism.filling_cycles; report only, no flag",
    }


def _filling_of_beat(filling, times, beat, period=DEFAULT_CYCLE_S):
    """The filling cycle whose ventricular activation lies in ``beat`` (``None`` if none does)."""
    dt = float(np.median(np.diff(times))) if len(times) > 1 else 0.002
    for cycle in filling["cycles"]:
        index = max(int(np.floor((cycle["onset_s"] - 1.25 * dt) / period)), 0)
        if index == beat:
            return cycle
    return None


def reference_state(record):
    """LV cavity volume over LV wall volume at the record's first stored frame (``None`` if the
    record lacks the mesh). For a beat from rest that frame is the fitted (CT) start state one
    step on; the cavity is the closed LV surface 131, the wall the tetrahedra of label 31.
    Read through ``BeatRecord`` (``static.mesh`` and ``frame(0)``)."""
    mesh = getattr(getattr(record, "static", None), "mesh", None) or {}
    if not all(k in mesh for k in ("triangles", "surface_ids", "cells", "cell_labels")):
        return None
    frame = record.frame(0)
    x = np.asarray(frame.position, float)
    faces = np.asarray(mesh["triangles"])[np.asarray(mesh["surface_ids"]) == LV_CAVITY_SURFACE]
    cells = np.asarray(mesh["cells"])[np.asarray(mesh["cell_labels"]) == LV_WALL_LABEL]
    if not len(faces) or not len(cells):
        return None
    a, b, c = x[faces[:, 0]], x[faces[:, 1]], x[faces[:, 2]]
    cavity = abs(float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum())) / 6.0
    q = x[cells]
    wall = float(
        np.abs(
            np.einsum("ij,ij->i", q[:, 1] - q[:, 0], np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 0]))
        ).sum()
        / 6.0
    )
    return {
        "frame_time_s": float(frame.time_s),
        "lv_cavity_ml": cavity * 1e6,
        "lv_wall_ml": wall * 1e6,
        "lv_cavity_over_wall": cavity / wall if wall > 0 else None,
        "note": "LV cavity (surface 131) over LV wall (label 31) volume at the first stored frame, "
        "the fitted start state for a beat from rest",
    }


def beat_report(
    times, circulation, pressures, aortic_pressure, beat, period=DEFAULT_CYCLE_S, reference=None
):
    """One beat's values and flags from stacked arrays (``beat`` counts from 0).

    ``reference`` is ``reference_state(record)`` (or ``None``): an LV cavity over wall volume below
    ``LV_CAVITY_OVER_WALL_MIN`` flags ``systolic_reference_suspected``. An atrium above its
    ventricle's end-diastolic volume is an anatomy note (``large_left_atrium`` and
    ``large_right_atrium``, report only, no flag), and only while the LV ratio is not suspect."""
    times = np.asarray(times, float)
    keep = _beat_windows(times, period) == beat
    if not keep.any():
        raise ValueError(f"no frames of beat {beat}")
    t = times[keep]
    c = np.asarray(circulation, float)[keep]
    p = np.asarray(pressures, float)[keep]
    flags = []

    def flag(name, value, threshold, detail):
        flags.append({"flag": name, "value": value, "threshold": threshold, "detail": detail})

    valves = {name: _valve_flows(t, c[:, col]) for name, col in VALVE_COLUMN.items()}
    for name, v in valves.items():
        fraction = v["regurgitant_fraction"]
        if fraction is not None and fraction > REGURGITANT_FRACTION_MAX:
            flag(
                f"regurgitation_{name}",
                fraction,
                REGURGITANT_FRACTION_MAX,
                f"{name} valve flow: forward {v['forward_ml']:.1f} mL, "
                f"backward {v['backward_ml']:.1f} mL",
            )
        if v["opens_s"] is None:
            flag(
                f"valve_never_opens_{name}", None, OPEN_FLOW_ML_S, "no forward flow above threshold"
            )
    ventricles = {
        "LV": _ventricle(t, c[:, VOLUME_COLUMN["LV"]], c[:, VALVE_COLUMN["aortic"]]),
        "RV": _ventricle(t, c[:, VOLUME_COLUMN["RV"]], c[:, VALVE_COLUMN["pulmonary"]]),
    }
    for name, (low, high) in (("LV", LV_EF_RANGE), ("RV", RV_EF_RANGE)):
        ef = ventricles[name]["ejection_fraction"]
        if ef is None or not low <= ef <= high:
            flag(f"{name.lower()}_ejection_fraction", ef, [low, high], f"{name} ejection fraction")
    # stroke volumes: from the cavity volumes and from the net valve flows (aortic, pulmonary)
    sv_cavity = (ventricles["LV"]["stroke_volume_ml"], ventricles["RV"]["stroke_volume_ml"])
    sv_valve = tuple(
        valves[n]["forward_ml"] + valves[n]["backward_ml"] for n in ("aortic", "pulmonary")
    )

    def relative(a, b):
        mean = 0.5 * (a + b)
        return abs(a - b) / mean if mean > 0 else None

    mismatch = {"cavity": relative(*sv_cavity), "valve_flow": relative(*sv_valve)}
    if all(v is not None and v > STROKE_VOLUME_MISMATCH_MAX for v in mismatch.values()):
        flag(
            "stroke_volume_mismatch",
            mismatch,
            STROKE_VOLUME_MISMATCH_MAX,
            "LV and RV stroke volumes differ by cavity volume and by net valve flow; a first beat "
            "from rest differs somewhat, so both sources must exceed the limit",
        )
    lv_ratio = (reference or {}).get("lv_cavity_over_wall")
    systolic = lv_ratio is not None and lv_ratio < LV_CAVITY_OVER_WALL_MIN
    if systolic:
        flag(
            "systolic_reference_suspected",
            lv_ratio,
            LV_CAVITY_OVER_WALL_MIN,
            f"LV cavity {reference['lv_cavity_ml']:.1f} mL over LV wall "
            f"{reference['lv_wall_ml']:.1f} mL at the reference state: the CT was probably "
            "taken in systole",
        )
    atria, notes = {}, []
    for atrium, ventricle in (("RA", "RV"), ("LA", "LV")):
        maximum = float(c[:, VOLUME_COLUMN[atrium]].max())
        ratio = maximum / ventricles[ventricle]["edv_ml"]
        atria[atrium] = {
            "max_volume_ml": maximum,
            "min_volume_ml": float(c[:, VOLUME_COLUMN[atrium]].min()),
            "ventricle_edv_ml": ventricles[ventricle]["edv_ml"],
            "max_over_ventricle_edv": ratio,
        }
        if ratio > ATRIUM_OVER_VENTRICLE_NOTE and not systolic:
            notes.append(
                {
                    "note": f"large_{'left' if atrium == 'LA' else 'right'}_atrium",
                    "value": ratio,
                    "lv_cavity_over_wall": lv_ratio,
                    "detail": f"{atrium} maximum {maximum:.1f} mL against {ventricle} "
                    f"end-diastolic {ventricles[ventricle]['edv_ml']:.1f} mL"
                    + ("" if lv_ratio is not None else " (reference ratio unknown)"),
                }
            )
    # Periodicity: the left ventricular volume from the last frame of the beat to its first (the
    # step a looped beat would have). A first beat from rest starts at the fitted state.
    lv_volume = c[:, VOLUME_COLUMN["LV"]]
    lv_stroke = ventricles["LV"]["stroke_volume_ml"]
    step = float(lv_volume[0] - lv_volume[-1])
    periodicity = {
        "lv_first_frame_ml": float(lv_volume[0]),
        "lv_last_frame_ml": float(lv_volume[-1]),
        "lv_step_last_to_first_ml": step,
        "lv_step_over_stroke_volume": abs(step) / lv_stroke if lv_stroke > 0 else None,
    }
    la_peak = float(p[:, 3].max())
    if la_peak > LA_PEAK_MMHG_MAX:
        flag("left_atrial_peak_pressure", la_peak, LA_PEAK_MMHG_MAX, "peak left atrial pressure")
    lv_peak = float(p[:, 0].max())
    if not LV_PEAK_MMHG_RANGE[0] <= lv_peak <= LV_PEAK_MMHG_RANGE[1]:
        flag("left_ventricular_peak_pressure", lv_peak, list(LV_PEAK_MMHG_RANGE), "LV peak")
    aortic = None
    if aortic_pressure is not None:
        a = np.asarray(aortic_pressure, float)[keep]
        aortic = {"min_mmhg": float(a.min()), "max_mmhg": float(a.max())}
    report = {
        "beat": beat + 1,
        "first_beat_from_rest": beat == 0,
        "time_s": [float(t[0]), float(t[-1])],
        "valves": valves,
        "ventricles": {
            **ventricles,
            "stroke_volume_difference": {
                "cavity": mismatch["cavity"],
                "valve_flow": mismatch["valve_flow"],
            },
        },
        "reference_state": reference,
        "periodicity": periodicity,
        "anatomy_notes": notes,
        "atria": {
            **atria,
            "left_atrial_pressure_mean_mmhg": float(p[:, 3].mean()),
            "left_atrial_pressure_peak_mmhg": la_peak,
        },
        "pressures_mmhg": {
            "lv_peak": lv_peak,
            "rv_peak": float(p[:, 2].max()),
            "ra_peak": float(p[:, 1].max()),
            "aortic_lumen": aortic,
        },
    }
    report["flags"] = flags
    return report


def shell_valve_report(record, shell_directory, beat, period=DEFAULT_CYCLE_S):
    """Orifice areas of the shell valves and their wall-certificate counters.

    The areas are the record's ``shell_<valve>_area_m2`` series at the record's export cadence
    (every second solver step on the whole-model beats, 2 ms): samples the record marks invalid
    (``shell_valid``) or leaves NaN (the resumed state) are skipped. The counters come from
    ``shell-valves.json`` (not beat state), when present. ``None`` for a record without shells."""
    times = np.asarray(record.series("time_s"), float)
    keep = _beat_windows(times, period) == beat
    try:
        valid = np.asarray(record.series("shell_valid"), bool)
    except (KeyError, ValueError):
        valid = np.ones(len(times), bool)
    meta_path = Path(shell_directory) / "shell-valves.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    report, flags = {}, []
    for name in ("aortic", "mitral", "tricuspid", "pulmonary"):
        try:
            series = np.asarray(record.series(f"shell_{name}_area_m2"), float)
        except (KeyError, ValueError):
            continue
        area = series[keep & valid & np.isfinite(series)]
        if not len(area):
            continue
        maximum = float(area.max())
        entry = {
            "min_m2": float(area.min()),
            "max_m2": maximum,
            "min_over_max": float(area.min()) / maximum if maximum > 0 else None,
            "first_frame_m2": float(area[0]),
            "late_diastolic_m2": float(area[len(area) * 7 // 8 :].mean()),
            "cadence": f"record export interval {float(np.median(np.diff(times))):g} s",
            "samples": len(area),
        }
        certificate = (meta.get("execution_policies", {}).get(name) or {}).get("wall_certificate")
        if certificate:
            entry["wall_certificate"] = {**certificate, "scope": "all beats of the run"}
        if name in ("aortic", "pulmonary") and maximum > 0:
            if entry["min_over_max"] > SEMILUNAR_MIN_OVER_MAX_AREA:
                flags.append(
                    {
                        "flag": f"semilunar_valve_never_closes_{name}",
                        "value": entry["min_over_max"],
                        "threshold": SEMILUNAR_MIN_OVER_MAX_AREA,
                        "detail": "smallest orifice area over largest during the beat",
                    }
                )
            if entry["first_frame_m2"] > SEMILUNAR_MIN_OVER_MAX_AREA * maximum:
                flags.append(
                    {
                        "flag": f"semilunar_valve_open_at_first_frame_{name}",
                        "value": entry["first_frame_m2"] / maximum,
                        "threshold": SEMILUNAR_MIN_OVER_MAX_AREA,
                        "detail": "orifice area of the first frame over the beat's largest",
                    }
                )
        if certificate:
            rebuilt = certificate.get("queries_rebuilt", 0)
            use = certificate.get("worst_two_path_over_margin", 0.0)
            if rebuilt > CERTIFICATE_QUERIES_REBUILT_MAX or use > CERTIFICATE_WORST_USE_MAX:
                flags.append(
                    {
                        "flag": f"wall_certificate_heavy_use_{name}",
                        "value": {"queries_rebuilt": rebuilt, "worst_use": use},
                        "threshold": {
                            "queries_rebuilt": CERTIFICATE_QUERIES_REBUILT_MAX,
                            "worst_use": CERTIFICATE_WORST_USE_MAX,
                        },
                        "detail": "leaflet nodes travelled far beyond their margin at the wall",
                    }
                )
        report[name] = entry
    return {"valves": report, "flags": flags}


def _cell_centre_speed(faces):
    """Cell-centered speed (m/s) of a stored MAC lower-face velocity ``(3, nx, ny, nz)``: the two
    faces of a cell are averaged per component (the last cell keeps its lower face)."""
    faces = np.asarray(faces, np.float32)
    total = np.zeros(faces.shape[1:], np.float32)
    for axis in range(3):
        upper = np.copy(faces[axis])
        lower_cells = [slice(None)] * 3
        upper_faces = [slice(None)] * 3
        lower_cells[axis] = slice(None, -1)
        upper_faces[axis] = slice(1, None)
        upper[tuple(lower_cells)] = faces[axis][tuple(upper_faces)]
        total += (0.5 * (faces[axis] + upper)) ** 2
    return np.sqrt(total)


def _read_replay_fields(replay, clocks_ms):
    """``(clock ms, faces, fluid mask, origin_m, spacing_m)`` of every requested clock the replay
    stores, through the replay's own reader (any layout); ``None`` for a clock it lacks."""
    from cardioforger.flow import replay_fields

    paths = replay_fields.field_paths(replay)
    for clock in clocks_ms:
        path = paths.get(int(clock))
        if path is None:
            yield int(clock), None, None, None, None
            continue
        with replay_fields.open_flow_file(path) as field:
            layout = str(field["velocity_layout"]) if "velocity_layout" in field else ""
            if layout and layout != "mac-lower-faces":
                raise ValueError(f"unsupported replay velocity layout {layout!r}")
            yield (
                int(clock),
                np.asarray(field["velocity_m_s"], np.float32),
                np.asarray(field["fluid_mask"], bool),
                np.asarray(field["origin_m"], float),
                float(np.asarray(field["spacing_m"]).reshape(-1)[0]),
            )


def _speed_summary(clock_s, speed, position):
    """Maximum, maximum after the start from rest, and frame shares of per-frame maxima."""
    after = clock_s - clock_s[0] > REPLAY_START_FROM_REST_S
    top = int(np.argmax(speed))
    late = np.where(after, speed, -np.inf)
    late_top = int(np.argmax(late)) if after.any() else None
    return {
        "frames": len(speed),
        "max_speed_m_s": float(speed[top]),
        "max_speed_time_ms": float(clock_s[top] * 1e3),
        "max_speed_position_m": position[top],
        "max_speed_after_start_m_s": float(speed[late_top]) if late_top is not None else 0.0,
        "max_speed_after_start_time_ms": float(clock_s[late_top] * 1e3)
        if late_top is not None
        else None,
        "max_speed_after_start_position_m": position[late_top] if late_top is not None else None,
        "frame_share_above_m_s": {
            f"{t:g}": float((speed > t).mean()) for t in REPLAY_SPEED_THRESHOLDS_M_S
        },
    }


def replay_field_speeds(replay, steps):
    """Per-frame maximum cell-centered speed in the blood and in the exterior support, from the
    stored fields (report only; ``None`` when the replay stores no field of any frame).

    The replay stores the velocity on the fluid mask grown by two cells, so the solver's frame
    maximum (``steps[].max_speed_m_s``) mixes the blood with that exterior support (cells outside
    the fluid mask, where the solver holds extrapolated values near an outlet cap). Here the cell-
    centered speed of every stored frame is split by the fluid mask: ``blood`` is the maximum over
    fluid cells, ``exterior_support`` over the other stored cells (all further cells are zero).
    Positions are the cell-center lattice ``origin + spacing * index`` of the maximum."""
    clocks_ms = [round(s["time_s"] * 1000) for s in steps]
    blood, exterior, position = [], [], {"blood": [], "exterior": []}
    kept = []
    for clock, faces, mask, origin, spacing in _read_replay_fields(replay, clocks_ms):
        if faces is None:
            continue
        speed = _cell_centre_speed(faces)
        for name, selected, store in (
            ("blood", mask, blood),
            ("exterior", ~mask, exterior),
        ):
            values = np.where(selected, speed, 0.0)
            index = np.unravel_index(int(np.argmax(values)), values.shape)
            store.append(float(values[index]))
            position[name].append([float(x) for x in origin + spacing * np.array(index)])
        kept.append(clock / 1000.0)
    if not kept:
        return None
    clock_s = np.array(kept)
    return {
        "blood": _speed_summary(clock_s, np.array(blood), position["blood"]),
        "exterior_support": _speed_summary(clock_s, np.array(exterior), position["exterior"]),
        "missing_frames": len(clocks_ms) - len(kept),
        "field": "stored velocity field, cell-centred speed, split by the stored fluid mask",
    }


def _port_passage_record(replay):
    """``(status, warnings, peaks)`` of ``port-passage-report.json`` in a replay folder: status
    ``found`` with the warning list (empty when none was raised) and the exact prescribed profile
    peak speed of every port, else the reason the record is unknown (missing, unreadable or a
    report that failed) with ``None`` for both; no record is not "no warnings"."""
    path = replay / "port-passage-report.json"
    if not path.is_file():
        return "missing", None, None
    try:
        document = json.loads(path.read_text())
    except ValueError as error:
        return f"unreadable: {error}", None, None
    if not isinstance(document, dict) or not isinstance(document.get("warnings"), list):
        reason = document.get("reason") if isinstance(document, dict) else None
        return f"failed: {reason or 'no warning list in the record'}", None, None
    peaks = {}
    for name, entry in (document.get("ports") or {}).items():
        peak = ((entry or {}).get("cap") or {}).get("prescribed_peak_speed_m_s")
        peaks[name] = None if peak is None else float(peak)
    return "found", document["warnings"], peaks


def replay_report(replay_dir):
    """Speed, wall leak, port flux error, connector ledger and port-passage warnings of a finished
    flow replay (``metrics.json``; report only). The speed is judged in the blood: per-frame maxima
    over the fluid cells and, separately, over the exterior support come from the stored fields
    (``replay_field_speeds``); the solver's per-frame ``steps[].max_speed_m_s`` (blood and exterior
    support together) is kept as ``combined_with_exterior_support``. A replay whose fields cannot
    be read falls back to the combined numbers for the blood flags and says so."""
    replay = Path(replay_dir)
    path = replay / "metrics.json"
    if not path.is_file():
        return None
    metrics = json.loads(path.read_text())
    if not metrics.get("complete"):
        return {"complete": False, "replay": str(replay), "flags": [], "flag_names": []}
    steps = [s for s in metrics["steps"] if "substeps" in s]
    clock = np.array([s["time_s"] for s in steps])
    speed = np.array([s["max_speed_m_s"] for s in steps])
    after_start = clock - clock[0] > REPLAY_START_FROM_REST_S
    sides = {
        "left": lambda s: s["dense_surface"],
        "right": lambda s: s["dense_surface"]["right_heart"],
    }
    leak, worst = {}, None
    for side, get in sides.items():
        try:
            leak[side] = float(np.mean([get(s)["wall_absolute_leak_ml_s"] for s in steps]))
            for port in get(steps[0])["port_flux_error_ml_s"]:
                error = np.abs([get(s)["port_flux_error_ml_s"][port] for s in steps]).max()
                peak = np.abs([get(s)["target_relative_port_flux_ml_s"][port] for s in steps]).max()
                if peak > 0 and (worst is None or error / peak > worst["share_of_peak"]):
                    worst = {"port": f"{side}:{port}", "share_of_peak": float(error / peak)}
        except KeyError:  # a replay without this side
            leak.setdefault(side, None)
    ledger = {}
    for key, name in (("source_provenance", "mitral"), ("right_heart_provenance", "tricuspid")):
        volume = (metrics.get(key) or {}).get("validation", {}).get("connector_volume_range_m3")
        ledger[name] = (
            {"min_ml": float(volume[0]) * 1e6, "max_ml": float(volume[1]) * 1e6} if volume else None
        )
    passage_status, warnings, port_peaks = _port_passage_record(replay)
    fraction = {f"{t:g}": float((speed > t).mean()) for t in REPLAY_SPEED_THRESHOLDS_M_S}
    late_max = float(speed[after_start].max()) if after_start.any() else 0.0
    combined = {
        "speed_field": "steps[].max_speed_m_s (maximum speed of each advanced frame, blood and "
        "exterior support together)",
        "max_speed_m_s": float(speed.max()),
        "max_speed_time_ms": float(clock[speed.argmax()] * 1e3),
        "max_speed_after_start_m_s": late_max,
        "frame_share_above_m_s": fraction,
    }
    try:
        split = replay_field_speeds(replay, steps)
    except Exception as error:  # report only: the flags then use the combined numbers
        split = {"unreadable": f"{type(error).__name__}: {error}"}
    if split is not None and "blood" in split:
        blood, exterior = split["blood"], split["exterior_support"]
        judged = "blood (stored fields, fluid cells)"
    else:
        blood = exterior = None
        judged = "combined (no stored field could be read: blood and exterior support together)"
        blood_fast, blood_late = fraction, late_max
    if blood is not None:
        blood_fast, blood_late = blood["frame_share_above_m_s"], blood["max_speed_after_start_m_s"]
    key = f"{REPLAY_SPEED_SHARE_ABOVE:g}"
    flags = []
    if blood_fast[key] > REPLAY_FAST_FRAME_SHARE_MAX:
        flags.append(
            {
                "flag": "replay_fast_frames",
                "value": blood_fast[key],
                "threshold": REPLAY_FAST_FRAME_SHARE_MAX,
                "detail": f"share of frames above {REPLAY_SPEED_SHARE_ABOVE:g} m/s maximum speed, "
                f"judged on {judged}",
            }
        )
    if blood_late > REPLAY_SPEED_MAX_M_S:
        flags.append(
            {
                "flag": "replay_maximum_speed",
                "value": blood_late,
                "threshold": REPLAY_SPEED_MAX_M_S,
                "detail": "maximum speed after the first 20 ms of the replay (start from rest), "
                f"judged on {judged}",
            }
        )
    if exterior is not None and (
        exterior["frame_share_above_m_s"][key] > REPLAY_EXTERIOR_FAST_FRAME_SHARE_MAX
    ):
        flags.append(
            {
                "flag": "replay_exterior_fast_frames",
                "value": exterior["frame_share_above_m_s"][key],
                "threshold": REPLAY_EXTERIOR_FAST_FRAME_SHARE_MAX,
                "detail": f"share of frames above {REPLAY_SPEED_SHARE_ABOVE:g} m/s in the exterior "
                "support (stored cells outside the fluid mask, e.g. at an outlet cap): kept apart "
                "from the blood verdict",
            }
        )
    undefined = [
        name
        for name, value in (
            ("solver per-frame maximum", combined["max_speed_m_s"]),
            ("blood", None if blood is None else blood["max_speed_m_s"]),
            ("exterior support", None if exterior is None else exterior["max_speed_m_s"]),
        )
        if value is not None and not np.isfinite(value)
    ]
    if undefined:  # a comparison with NaN is false: the speed limits above cannot see it
        flags.append(
            {
                "flag": "replay_nonfinite_speed",
                "value": undefined,
                "threshold": "all finite",
                "detail": "a maximum speed of the replay is not a finite number, so its speed "
                "flags are undecided",
            }
        )
    if warnings:
        flags.append(
            {
                "flag": "replay_port_passage_warning",
                "value": warnings,
                "threshold": 0,
                "detail": "port-passage report warnings",
            }
        )
    return {
        "complete": True,
        "replay": str(replay),
        "frames": len(steps),
        # porous leaflet bands (open fraction G x hydraulic area / sheet area); the key is absent
        # (None) in replays made before the setting existed, which had impermeable bands (G = 0)
        "leaflet_hydraulic_porosity": (metrics.get("arguments") or {}).get(
            "leaflet_hydraulic_porosity"
        ),
        # fraction of the venous return given to the coronary vein mouth(s) (the rest: caval
        # inlets by area); None in replays made before the setting existed (all inlets by area)
        "coronary_venous_share": (metrics.get("arguments") or {}).get("coronary_venous_share"),
        "speed_judged_on": judged,
        "blood": blood,
        "exterior_support": exterior,
        "speed_split": {
            k: v for k, v in (split or {}).items() if k not in ("blood", "exterior_support")
        },
        "combined_with_exterior_support": combined,
        "wall_leak_gross_mean_ml_s": leak,
        "largest_port_flux_error": worst,
        "connector_ledger_ml": ledger,
        "port_passage_warnings": warnings,
        # "found", or why the port-passage record is unknown (no warning list is then claimed)
        "port_passage_report": passage_status,
        # the prescribed profile peak of every port in the record, exact (the warning text rounds)
        "port_prescribed_peak_speed_m_s": port_peaks,
        "flags": flags,
        "flag_names": [f["flag"] for f in flags],
    }


def run_report(run_dir, period=DEFAULT_CYCLE_S, replay_dir=None):
    """The report of every beat of the record in ``run_dir`` (a ``full-beat`` folder).

    A trailing window shorter than the beat period (see ``_partial_tail``) is not a beat: it is
    listed as ``partial_window`` with its time span and frame count, gets no beat checks and no
    flags, and ``last_beat_flags`` refer to the last complete beat. The ``filling`` block still
    uses its frames, and the cycle that closes in it says so
    (``closed_by_activation_in_partial_window``)."""
    from cardioforger.core.beat_record import BeatRecord

    run = Path(run_dir)
    record = BeatRecord.open(run)
    times = record.series("time_s")
    circulation = record.series("circulation")
    pressures = record.series("pressure_mmhg_lv_ra_rv_la")
    try:
        aortic = record.series("aortic_lumen_pressure_mmhg")
    except Exception:  # an older record without the aortic lumen
        aortic = None
    filling = filling_cycles(times, circulation, pressures)
    reference = reference_state(record)
    times_array = np.asarray(times, float)
    tail = _partial_tail(times_array, period)
    beats, partial = [], None
    if tail is not None:
        tail_index, tail_frames = tail
        span = [float(times_array[tail_frames][0]), float(times_array[tail_frames][-1])]
        partial = {
            "partial_window": True,
            "beat_index_it_would_have": tail_index + 1,
            "time_s": span,
            "span_s": span[1] - span[0],
            "frames": int(tail_frames.sum()),
            "period_s": period,
            "ventricular_activations_s": [
                x for x in filling["onsets_s"] if span[0] - 1e-9 <= x <= span[1] + 1e-9
            ],
            "note": "a trailing window shorter than the beat period is not judged: no beat "
            "checks and no flags; its frames still serve the filling cycle that closes in it",
        }
    for beat in sorted(set(_beat_windows(times, period).tolist())):
        if beat < 0 or (tail is not None and beat == tail[0]):
            continue
        report = beat_report(
            times, circulation, pressures, aortic, beat, period, reference=reference
        )
        cycle = _filling_of_beat(filling, times_array, beat, period)
        report["filling"] = cycle or {"status": "no_ventricular_activation_in_this_beat"}
        closing = cycle.get("next_onset_s") if cycle is not None else None
        if closing is not None and partial is not None and closing >= partial["time_s"][0] - 1e-9:
            report["filling"] = {**cycle, "closed_by_activation_in_partial_window": True}
        shell = shell_valve_report(record, run / "shell-valves", beat, period)
        if shell is not None:
            report["shell_valves"] = shell["valves"]
            report["flags"] += shell["flags"]
        report["flag_names"] = [f["flag"] for f in report["flags"]]
        beats.append(report)
    if tail is None and len(times_array) and times_array[-1] < period - PARTIAL_WINDOW_TOLERANCE_S:
        beats[0]["shorter_than_one_period"] = True  # the only window, judged like a beat as before
    if replay_dir is None and (run.parent / "replay" / "metrics.json").is_file():
        replay_dir = run.parent / "replay"  # a finished replay next to the beat
    replay = replay_report(replay_dir) if replay_dir is not None else None
    return {
        "schema": "beat-realism-v3",
        "run": str(run),
        "period_s": period,
        "thresholds": {
            "regurgitant_fraction_max": REGURGITANT_FRACTION_MAX,
            "lv_ejection_fraction": list(LV_EF_RANGE),
            "rv_ejection_fraction": list(RV_EF_RANGE),
            "stroke_volume_mismatch_max": STROKE_VOLUME_MISMATCH_MAX,
            "atrium_over_ventricle_edv_note": ATRIUM_OVER_VENTRICLE_NOTE,
            "lv_cavity_over_wall_min": LV_CAVITY_OVER_WALL_MIN,
            "left_atrial_peak_mmhg_max": LA_PEAK_MMHG_MAX,
            "lv_peak_mmhg": list(LV_PEAK_MMHG_RANGE),
            "semilunar_min_over_max_area": SEMILUNAR_MIN_OVER_MAX_AREA,
            "certificate_queries_rebuilt_max": CERTIFICATE_QUERIES_REBUILT_MAX,
            "certificate_worst_use_max": CERTIFICATE_WORST_USE_MAX,
            "open_flow_ml_s": OPEN_FLOW_ML_S,
        },
        "note": THRESHOLDS_NOTE,
        "beats": beats,
        **({"partial_window": partial} if partial is not None else {}),
        "last_beat_flags": beats[-1]["flag_names"] if beats else [],
        "replay": replay,
        "replay_flags": replay["flag_names"] if replay else [],
    }


def write_report(run_dir, period=DEFAULT_CYCLE_S, replay_dir=None):
    """Write ``beat-realism.json`` next to the metrics and return the report."""
    report = run_report(run_dir, period, replay_dir)
    (Path(run_dir) / "beat-realism.json").write_text(json.dumps(report, indent=1) + "\n")
    return report


def summary_line(report):
    """One log line: the flags of the last beat."""
    flags = report["last_beat_flags"] + report.get("replay_flags", [])
    return "beat realism (report only): " + (", ".join(flags) if flags else "no flag")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("run_dirs", nargs="+")
    parser.add_argument("--period", type=float, default=DEFAULT_CYCLE_S)
    parser.add_argument(
        "--replay",
        action="append",
        default=[],
        help="finished replay folder of the run (given once per run, in order); without it a "
        "replay/ folder with finished metrics next to the beat is read",
    )
    args = parser.parse_args(argv)
    if args.replay and len(args.replay) != len(args.run_dirs):
        parser.error("give --replay once per run folder, in order")
    replays = args.replay or [None] * len(args.run_dirs)
    failed = 0
    for run_dir, replay_dir in zip(args.run_dirs, replays, strict=True):
        try:
            report = write_report(run_dir, args.period, replay_dir)
        except Exception as error:  # name the failure, go on with the other runs, exit 1 at the end
            print(f"{run_dir}: beat realism report failed: {type(error).__name__}: {error}")
            failed += 1
            continue
        print(f"{run_dir}: {summary_line(report)}")
    return 1 if failed else 0  # the replay screen of the chain reads the report this writes


if __name__ == "__main__":
    sys.exit(main())
