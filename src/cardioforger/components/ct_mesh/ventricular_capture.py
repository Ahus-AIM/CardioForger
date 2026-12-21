"""Did the ventricles capture? The fraction of ventricular cells that activate in each beat.

A run whose ventricles are not activated (a conduction block, a stimulus that never reaches the
myocardium) is pulseless, yet the solver advances it and the replay, the screens and the imaging
read it. ``measure`` reads the cell voltage of a beats record (``first_beat.activation_report``
reads the same record's first upward crossing, which has only the first beat of a run) and gives,
per beat of the record's whole beats, the number and the fraction of the left and right ventricular
cells (labels 30 and 31, by the nearer cavity surface 131 or 130) whose voltage crosses
``ACTIVATION_THRESHOLD_MV`` upward in the beat's window. ``refusals`` names the beats below
``CAPTURE_LIMIT`` in either ventricle: the beats stage of ``whole_model`` refuses with
``ventricular_capture`` (the refusal of ``cohort_chain_report.beat_verdict``).
"""

from __future__ import annotations

import numpy as np

CAPTURE_LIMIT = 0.99
"""The share of the cells of a ventricle that must activate in a beat."""
VENTRICULAR_LABELS = (30, 31)
LEFT_SURFACE, RIGHT_SURFACE = 131, 130


class VentricularCaptureError(ValueError):
    """The record cannot be read for the check (named, never a pass)."""


def _chambers(record, positions):
    """Boolean masks over the cells of the record: left and right ventricular cells."""
    from scipy.spatial import cKDTree

    mesh = record.static.mesh
    cells, labels = np.asarray(mesh["cells"]), np.asarray(mesh["cell_labels"])
    triangles, surfaces = np.asarray(mesh["triangles"]), np.asarray(mesh["surface_ids"])
    ventricular = np.isin(labels, VENTRICULAR_LABELS)
    if not ventricular.any():
        raise VentricularCaptureError("the record has no ventricular cell labels (30, 31)")
    centroid = np.asarray(positions, float)[cells[ventricular]].mean(1)
    left = cKDTree(positions[np.unique(triangles[surfaces == LEFT_SURFACE])]).query(centroid)[0]
    right = cKDTree(positions[np.unique(triangles[surfaces == RIGHT_SURFACE])]).query(centroid)[0]
    is_left = np.zeros(len(labels), bool)
    is_right = np.zeros(len(labels), bool)
    is_left[np.flatnonzero(ventricular)] = left <= right
    is_right[np.flatnonzero(ventricular)] = left > right
    return is_left, is_right


def measure(run_dir, period_s, count=None):
    """Per beat ``{"beat", "LV": {"cells", "activated", "fraction"}, "RV": {...}}`` of the whole
    beats of the beats record ``run_dir`` (``count``: the beats of the run; default the whole
    beats the record holds, the trailing partial window excluded)."""
    from cardioforger.core.beat_record import ACTIVATION_THRESHOLD_MV, BeatRecord

    from . import beat_realism

    record = BeatRecord.open(run_dir)
    times = np.asarray(record.times, float)
    window = beat_realism._beat_windows(times, period_s)
    tail = beat_realism._partial_tail(times, period_s)
    if tail is not None:
        window = np.where(tail[1], -1, window)
    beats = int(window.max()) + 1 if count is None else int(count)
    first = record.frame(0)
    if first.voltage_mv is None or first.position is None:
        raise VentricularCaptureError("the record has no cell voltage or node positions")
    left, right = _chambers(record, np.asarray(first.position, float))
    voltages = ((index, record.frame(index).voltage_mv) for index in range(len(record)))
    return fractions(voltages, window, beats, left, right, ACTIVATION_THRESHOLD_MV)


def fractions(voltages, window, beats, left, right, threshold):
    """The rows of ``measure`` from ``(frame index, cell voltage or None)`` pairs in time order,
    the beat of each frame (``window``, -1 for none) and the boolean cell masks of the two
    ventricles: a cell activates in the beat of the frame at which its voltage rises through
    ``threshold``."""
    activated = {beat: np.zeros(len(left), bool) for beat in range(beats)}
    previous = None
    for index, voltage in voltages:
        if voltage is None:
            continue
        voltage = np.asarray(voltage, float)
        beat = int(window[index])
        if previous is not None and 0 <= beat < beats:
            activated[beat] |= (voltage >= threshold) & (previous < threshold)
        previous = voltage
    rows = []
    for beat in range(beats):
        row = {"beat": beat + 1}
        for name, mask in (("LV", left), ("RV", right)):
            cells = int(mask.sum())
            hit = int((activated[beat] & mask).sum())
            row[name] = {
                "cells": cells,
                "activated": hit,
                "fraction": hit / cells if cells else 0.0,
            }
        rows.append(row)
    return rows


def refusals(rows, limit=CAPTURE_LIMIT):
    """The beats below ``limit`` in a ventricle, as ``"beat 1 LV 0.000, RV 0.000"`` texts."""
    return [
        f"beat {row['beat']} "
        + ", ".join(f"{name} {row[name]['fraction']:.3f}" for name in ("LV", "RV"))
        for row in rows
        if min(row["LV"]["fraction"], row["RV"]["fraction"]) < limit
    ]
