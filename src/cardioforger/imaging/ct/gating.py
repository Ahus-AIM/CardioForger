"""Projection timing, nearest-frame mapping and retrospective gating.

Every projection uses the saved frame nearest to its acquisition time; frames are
never interpolated and the sequence is never repeated cyclically. A projection
more than ``max_gap_s`` from every frame is an error.
"""

from dataclasses import dataclass

import numpy as np


def nearest_frames(projection_times_s, frame_times_s, max_gap_s):
    """Index of the nearest frame for each projection; refuses uncovered projections."""
    times = np.asarray(frame_times_s, dtype=float)
    queries = np.asarray(projection_times_s, dtype=float)
    if times.ndim != 1 or len(times) == 0 or (np.diff(times) <= 0).any():
        raise ValueError("Frame times must be strictly increasing")
    if not np.isfinite(max_gap_s) or max_gap_s <= 0:
        raise ValueError("max_gap_s must be finite positive seconds")
    right = np.clip(np.searchsorted(times, queries), 1, len(times) - 1) if len(times) > 1 else None
    if right is None:
        index = np.zeros(len(queries), dtype=int)
    else:
        left = right - 1
        index = np.where(
            np.abs(queries - times[left]) <= np.abs(times[right] - queries), left, right
        )
    gap = np.abs(times[index] - queries)
    if (gap > max_gap_s).any():
        raise ValueError(
            f"{int((gap > max_gap_s).sum())} projections lie more than {max_gap_s} s from "
            "any saved frame; extend the frame range (frames are not repeated or interpolated)"
        )
    return index


def default_max_gap(frame_times_s):
    """Half the largest spacing between consecutive frames."""
    times = np.asarray(frame_times_s, dtype=float)
    if len(times) < 2:
        raise ValueError("At least two frames are needed to infer the frame spacing")
    return float(np.diff(times).max()) / 2


def cardiac_phase(times_s, r_peaks_s):
    """Fraction of the R-R interval elapsed; NaN outside the first and last R peak."""
    peaks = np.asarray(r_peaks_s, dtype=float)
    if peaks.ndim != 1 or len(peaks) < 2 or (np.diff(peaks) <= 0).any():
        raise ValueError("At least two strictly increasing R-peak times are required")
    times = np.asarray(times_s, dtype=float)
    right = np.searchsorted(peaks, times, side="right")
    inside = (right >= 1) & (right < len(peaks))
    left = np.clip(right - 1, 0, len(peaks) - 2)
    phase = (times - peaks[left]) / (peaks[left + 1] - peaks[left])
    return np.where(inside, phase, np.nan)


def retrospective_window(times_s, r_peaks_s, phase_window):
    """Boolean mask of projections whose R-R phase lies in ``[low, high]`` (within 0..1)."""
    low, high = phase_window
    if not 0 <= low < high <= 1:
        raise ValueError("phase_window is (low, high) with 0 <= low < high <= 1")
    phase = cardiac_phase(times_s, r_peaks_s)
    return (phase >= low) & (phase <= high)


@dataclass(frozen=True)
class ProspectiveWindow:
    """Scan interval placed by ``prospective_window`` (seconds) and the beat it belongs to."""

    start_s: float
    end_s: float
    beat_start_s: float
    beat_end_s: float
    phase_start: float
    phase_end: float


def prospective_window(acquisition, r_peaks_s, phase, beat_time_s=None):
    """Place a scan so that its first projection is at R-R ``phase`` of one beat.

    The beat is the R-R interval containing ``beat_time_s`` (default: the acquisition's
    ``start_time_s``, i.e. "the beat that contains the nominal start"). The scan occupies
    ``acquisition.scan_duration_s`` from that start, so it is meant for short scans (a full
    rotation can also be placed). The window must end before the next R peak after the beat
    (the next beat's phase is not extrapolated); otherwise the request is refused.
    Prospective triggering needs the R peaks in advance; here they are inputs, not predicted.
    """
    peaks = np.asarray(r_peaks_s, dtype=float)
    if peaks.ndim != 1 or len(peaks) < 2 or (np.diff(peaks) <= 0).any():
        raise ValueError("At least two strictly increasing R-peak times are required")
    if not 0 <= phase < 1:
        raise ValueError("phase must lie in [0, 1)")
    reference = acquisition.start_time_s if beat_time_s is None else float(beat_time_s)
    if not peaks[0] <= reference < peaks[-1]:
        raise ValueError("The reference time is not inside any R-R interval")
    beat = int(np.searchsorted(peaks, reference, side="right")) - 1
    begin, finish = float(peaks[beat]), float(peaks[beat + 1])
    start = begin + phase * (finish - begin)
    end = start + float(acquisition.scan_duration_s)
    if end > finish + 1e-12:
        raise ValueError(
            f"The scan ({end - start:.4f} s) starting at phase {phase} ends after the next R "
            "peak; choose an earlier phase"
        )
    return ProspectiveWindow(start, end, begin, finish, phase, (end - begin) / (finish - begin))
