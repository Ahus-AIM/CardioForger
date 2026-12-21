"""Segmented cine on a continuous TR clock with explicitly periodic source motion.

A single recorded beat is replayed identically; this does not model beat variability.
Every RF pulse is retained, including startup and unacquired pulses. Linear ky
segments are filled over repeated beats, never compressed into a cine frame.
"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SegmentedCineSchedule:
    rf_time_s: np.ndarray
    echo_time_s: np.ndarray
    source_phase_s: np.ndarray
    cine_phase_index: np.ndarray
    ky_index: np.ndarray
    acquisition_cycle: np.ndarray
    cycle_duration_s: float
    source_start_s: float
    startup_cycles: int
    lines_per_segment: int
    matrix_phase: int
    phases: int
    source_time_map: object = None  # scanner time (s) -> source time (s); None: periodic replay
    rhythm: dict | None = None

    @property
    def acquired(self):
        return self.ky_index >= 0

    def line_table(self):
        """Absolute echo time and periodic source time, each (phase, linear ky)."""
        absolute = np.empty((self.phases, self.matrix_phase))
        source = np.empty_like(absolute)
        use = self.acquired
        indices = self.cine_phase_index[use], self.ky_index[use]
        absolute[indices] = self.echo_time_s[use]
        source[indices] = self.source_phase_s[use]
        return absolute, source

    def metadata(self):
        if self.rhythm is not None:
            return self._rhythm_metadata()
        return {
            "mode": "segmented_cine_periodic_single_beat",
            "source_repetition_assumption": "identical recorded beat repeated periodically",
            "cycle_duration_s": self.cycle_duration_s,
            "tr_s": float(self.rf_time_s[1] - self.rf_time_s[0])
            if len(self.rf_time_s) > 1
            else None,
            "te_s": float(self.echo_time_s[0] - self.rf_time_s[0]),
            "source_start_s": self.source_start_s,
            "startup_cycles": self.startup_cycles,
            "startup_rf_pulses": int(np.sum(self.acquisition_cycle < 0)),
            "rf_pulses": len(self.rf_time_s),
            "acquisition_cycles": int(self.acquisition_cycle.max()) + 1,
            "lines_per_segment": self.lines_per_segment,
            "phase_encoding_order": "linear contiguous segments across repeated beats",
            "readout_evaluation": "echo centre; finite readout not resolved",
            "rf_clock": "continuous constant TR, including unacquired pulses",
        }

    def _rhythm_metadata(self):
        return {
            "mode": "segmented_cine_retimed_single_beat",
            "source_repetition_assumption": "one recorded beat re-timed per beat: the part up "
            "to fixed_until_s keeps its duration, the diastasis absorbs the RR change; no "
            "distinct contraction per beat",
            "cycle_duration_s": self.cycle_duration_s,
            "tr_s": float(self.rf_time_s[1] - self.rf_time_s[0]),
            "te_s": float(self.echo_time_s[0] - self.rf_time_s[0]),
            "source_start_s": self.source_start_s,
            "startup_cycles": self.startup_cycles,
            "startup_rf_pulses": int(np.sum(self.acquisition_cycle < 0)),
            "rf_pulses": len(self.rf_time_s),
            "acquisition_cycles": int(self.acquisition_cycle.max()) + 1,
            "lines_per_segment": self.lines_per_segment,
            "phase_encoding_order": "linear contiguous segments across beats",
            "readout_evaluation": "echo centre; finite readout not resolved",
            "rf_clock": "continuous constant TR, including unacquired pulses",
            "rhythm": self.rhythm,
        }


class RhythmTimeline:
    """R-wave times and the re-timing map of one declared rhythm (lazily extended)."""

    def __init__(self, spec, period_s, source_start_s, startup_cycles=0):
        self.spec, self.period_s, self.source_start_s = spec, float(period_s), float(source_start_s)
        self.mean = float(spec.mean_rr_s or period_s)
        self.rng = np.random.default_rng(spec.seed)
        self.rr = []
        self.starts = [0.0]
        self.startup_cycles = startup_cycles

    def _extend(self):
        n, spec = len(self.rr), self.spec
        if n in spec.ectopic_beats:
            rr = spec.ectopic_coupling * self.mean
        elif n - 1 in spec.ectopic_beats:
            rr = (2.0 - spec.ectopic_coupling) * self.mean
        else:
            rr = self.mean * (1.0 + spec.rr_sd_fraction * float(self.rng.standard_normal()))
            rr = max(rr, 0.5 * self.mean)
        self.rr.append(rr)
        self.starts.append(self.starts[-1] + rr)

    def ensure(self, time_s):
        while self.starts[-1] <= np.max(time_s):
            self._extend()

    def beat(self, time_s):
        time_s = np.asarray(time_s, float)
        self.ensure(time_s)
        return np.searchsorted(np.asarray(self.starts), time_s, side="right") - 1

    def rejected(self, beat):
        window = self.spec.rejection_window
        return window is not None and abs(self.rr[beat] - self.period_s) > window * self.period_s

    def source_time(self, time_s):
        """Source time (plus ``source_start_s``) of scanner times: re-timed per beat."""
        time_s = np.asarray(time_s, float)
        n = self.beat(time_s)
        rr = np.asarray(self.rr)[n]
        tau = time_s - np.asarray(self.starts)[n]
        fixed, period = self.spec.fixed_until_s, self.period_s
        long = rr >= fixed + 0.05
        stretched = np.where(
            tau < fixed,
            tau,
            fixed + (tau - fixed) * (period - fixed) / np.maximum(rr - fixed, 1e-9),
        )
        scaled = tau * period / rr
        return np.where(long, stretched, scaled) + self.source_start_s


def build_rhythm_schedule(
    spec,
    *,
    matrix_phase=256,
    phases=20,
    lines_per_segment=10,
    tr_s=0.003,
    te_s=0.0015,
    cycle_duration_s=0.8,
    startup_cycles=2,
    source_start_s=0.0,
):
    """The segmented schedule of ``build_segmented_cine_schedule`` under a declared rhythm.

    The RF clock stays continuous. Each echo belongs to the beat that contains it; its source
    time is the re-timed time of that beat, its cine bin is its fraction of the beat
    (retrospective gating) or its absolute time after the R wave in ``window_fraction`` of the
    nominal period (prospective gating). Lines are read from the first ``lines_per_segment``
    echoes of a bin per beat, and rejected beats are skipped, so the scan is longer when beats
    are rejected. With a regular rhythm the result equals the periodic schedule.
    """
    integers = (matrix_phase, phases, lines_per_segment, startup_cycles)
    if any(int(v) != v for v in integers) or min(integers[:3]) < 1 or startup_cycles < 0:
        raise ValueError("dimensions must be positive integers; startup_cycles nonnegative")
    if not 0 < te_s < tr_s or cycle_duration_s <= 0:
        raise ValueError("require 0 < TE < TR and a positive beat duration")
    timeline = RhythmTimeline(spec, cycle_duration_s, source_start_s, startup_cycles)
    counts = np.zeros(phases, dtype=int)
    cycle_counts = {}
    records = []
    pulse = 0
    limit = int(30 * matrix_phase / lines_per_segment * cycle_duration_s / tr_s) + 10000
    window = spec.window_fraction * cycle_duration_s
    while np.any(counts < matrix_phase):
        if pulse > limit:
            raise ValueError("rhythm never fills every phase and line; relax gating/rejection")
        rf = pulse * tr_s
        echo = rf + te_s
        beat = int(timeline.beat(echo))
        tau = echo - timeline.starts[beat]
        source = float(timeline.source_time(echo))
        if spec.gating == "retrospective":
            phase = min(int(tau / timeline.rr[beat] * phases), phases - 1)
            in_window = True
        else:
            phase = min(int(tau / window * phases), phases - 1)
            in_window = tau < window
        cycle = beat - startup_cycles
        ky = -1
        key = cycle, phase
        used = cycle_counts.get(key, 0)
        if (
            cycle >= 0
            and in_window
            and not timeline.rejected(beat)
            and used < lines_per_segment
            and counts[phase] < matrix_phase
        ):
            ky = counts[phase]
            counts[phase] += 1
            cycle_counts[key] = used + 1
        records.append((rf, echo, source, phase, ky, cycle))
        pulse += 1
    columns = np.asarray(records).T
    last_beat = int(timeline.beat(records[-1][1]))
    rr = np.asarray(timeline.rr[: last_beat + 1])
    record = {
        "spec": spec.to_dict(),
        "beats": last_beat + 1,
        "rr_s": rr.tolist(),
        "rejected_beats": [b for b in range(last_beat + 1) if timeline.rejected(b)],
        "nominal_period_s": cycle_duration_s,
        "mean_rr_s": float(rr.mean()),
        "rr_sd_s": float(rr.std()),
        "source_time_map": "piecewise linear per beat: identity up to fixed_until_s, diastasis "
        "stretched to the rest of the source beat (whole beat scaled if RR is too short)",
    }
    return SegmentedCineSchedule(
        *(columns[i].astype(float if i < 3 else np.int64) for i in range(6)),
        cycle_duration_s,
        source_start_s,
        startup_cycles,
        lines_per_segment,
        matrix_phase,
        phases,
        timeline.source_time,
        record,
    )


def build_segmented_cine_schedule(
    *,
    matrix_phase=256,
    phases=20,
    lines_per_segment=10,
    tr_s=0.003,
    te_s=0.0015,
    cycle_duration_s=0.8,
    startup_cycles=2,
    source_start_s=0.0,
):
    """Fill every phase/ky once; select first available echoes per phase/beat.

    Cine bins classify echo centers, not RF starts. Up to ``lines_per_segment``
    echoes per bin per beat are read; other pulses still advance the spin history.
    Startup uses the same full flip-angle RF train (no invented catalysation ramp).
    ``source_phase_s`` includes source_start_s; absolute scanner clock starts at zero.
    """
    integers = (matrix_phase, phases, lines_per_segment, startup_cycles)
    if any(int(v) != v for v in integers) or min(integers[:3]) < 1 or startup_cycles < 0:
        raise ValueError("dimensions must be positive integers; startup_cycles nonnegative")
    if not np.isfinite([tr_s, te_s, cycle_duration_s, source_start_s]).all():
        raise ValueError("timing must be finite")
    if not 0 < te_s < tr_s or cycle_duration_s <= 0:
        raise ValueError("require 0 < TE < TR and a positive beat duration")
    if lines_per_segment > int(np.floor(cycle_duration_s / phases / tr_s)):
        raise ValueError("segment does not fit within the cine phase at the given TR")
    counts = np.zeros(phases, dtype=int)
    cycle_counts = {}
    records = []
    pulse = 0
    while np.any(counts < matrix_phase):
        rf = pulse * tr_s
        echo = rf + te_s
        beat = int(np.floor(echo / cycle_duration_s))
        phase_time = echo - beat * cycle_duration_s
        phase = min(int(phase_time / cycle_duration_s * phases), phases - 1)
        cycle = beat - startup_cycles
        ky = -1
        key = cycle, phase
        used = cycle_counts.get(key, 0)
        if cycle >= 0 and used < lines_per_segment and counts[phase] < matrix_phase:
            ky = counts[phase]
            counts[phase] += 1
            cycle_counts[key] = used + 1
        records.append((rf, echo, source_start_s + phase_time, phase, ky, cycle))
        pulse += 1
    columns = np.asarray(records).T
    return SegmentedCineSchedule(
        *(columns[i].astype(float if i < 3 else np.int64) for i in range(6)),
        cycle_duration_s,
        source_start_s,
        startup_cycles,
        lines_per_segment,
        matrix_phase,
        phases,
    )
