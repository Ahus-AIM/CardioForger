"""Irregular beats: the re-timed single beat, gating, rejection and the ghost spacing."""

import numpy as np
import pytest

from cardioforger.imaging.mr.cine_schedule import (
    RhythmTimeline,
    build_rhythm_schedule,
    build_segmented_cine_schedule,
)
from cardioforger.imaging.mr.effects import MRRhythm

KW = dict(
    matrix_phase=160,
    phases=20,
    lines_per_segment=10,
    tr_s=1.6e-3,
    te_s=0.8e-3,
    cycle_duration_s=0.798,
    startup_cycles=2,
    source_start_s=0.004,
)


def test_regular_rhythm_is_the_periodic_schedule():
    periodic = build_segmented_cine_schedule(**KW)
    regular = build_rhythm_schedule(MRRhythm(), **KW)
    for name in ("rf_time_s", "echo_time_s", "source_phase_s"):
        np.testing.assert_allclose(getattr(regular, name), getattr(periodic, name), atol=1e-9)
    for name in ("cine_phase_index", "ky_index", "acquisition_cycle"):
        np.testing.assert_array_equal(getattr(regular, name), getattr(periodic, name))


def test_source_time_map_keeps_systole_and_stretches_diastasis():
    spec = MRRhythm(mean_rr_s=0.95, fixed_until_s=0.55)
    timeline = RhythmTimeline(spec, 0.798, 0.004)
    tau = np.array([0.1, 0.5, 0.55, 0.75, 0.949])
    source = timeline.source_time(tau) - 0.004
    np.testing.assert_allclose(source[:3], tau[:3])  # systole is not re-timed
    assert source[-1] < 0.798 and np.all(np.diff(source) > 0)  # the diastasis spans the rest
    short = RhythmTimeline(MRRhythm(mean_rr_s=0.45, fixed_until_s=0.55), 0.798, 0.0)
    assert short.source_time(np.array([0.449]))[0] == pytest.approx(0.449 * 0.798 / 0.45)


def test_ectopic_beat_is_premature_then_compensated():
    timeline = RhythmTimeline(MRRhythm(ectopic_beats=(3,), ectopic_coupling=0.6), 0.8, 0.0)
    timeline.ensure(6.0)
    assert timeline.rr[3] == pytest.approx(0.48) and timeline.rr[4] == pytest.approx(1.12)
    assert timeline.rr[3] + timeline.rr[4] == pytest.approx(2 * 0.8)  # full compensatory pause


def test_variable_rhythm_fills_every_line_once_and_reports_its_beats():
    spec = MRRhythm(rr_sd_fraction=0.08, ectopic_beats=(5,), rejection_window=0.2, seed=3)
    schedule = build_rhythm_schedule(spec, **KW)
    use = schedule.acquired
    pairs = set(zip(schedule.cine_phase_index[use], schedule.ky_index[use], strict=True))
    assert len(pairs) == use.sum() == 20 * 160
    assert 5 in schedule.rhythm["rejected_beats"]
    # rejected beats contribute no line
    cycles = set(schedule.acquisition_cycle[use] + KW["startup_cycles"])
    assert not cycles & set(schedule.rhythm["rejected_beats"])
    # the RF train is continuous: constant TR including unacquired pulses
    np.testing.assert_allclose(np.diff(schedule.rf_time_s), KW["tr_s"], atol=1e-12)
    # rejection costs pulses
    assert len(schedule.rf_time_s) > len(build_segmented_cine_schedule(**KW).rf_time_s)


def test_retrospective_binning_misplaces_lines_when_rr_differs():
    spec = MRRhythm(mean_rr_s=0.9)  # constantly slower than the source beat
    schedule = build_rhythm_schedule(spec, **KW)
    use = schedule.acquired
    centre = (schedule.cine_phase_index[use] + 0.5) * KW["cycle_duration_s"] / KW["phases"]
    error = schedule.source_phase_s[use] - KW["source_start_s"] - centre
    assert np.abs(error).max() > 0.02  # systole is not re-timed, normalized bins assume it is
    regular = build_rhythm_schedule(MRRhythm(), **KW)
    ru = regular.acquired
    rcentre = (regular.cine_phase_index[ru] + 0.5) * KW["cycle_duration_s"] / KW["phases"]
    assert np.abs(regular.source_phase_s[ru] - KW["source_start_s"] - rcentre).max() < 0.0205


def test_prospective_gating_leaves_the_tail_of_the_beat_unread():
    spec = MRRhythm(gating="prospective", window_fraction=0.8)
    schedule = build_rhythm_schedule(spec, **KW)
    use = schedule.acquired
    assert (schedule.source_phase_s[use] - KW["source_start_s"]).max() < 0.8 * KW[
        "cycle_duration_s"
    ] + 1e-6


def test_alternating_segments_ghost_at_fov_over_the_modulation_period():
    # ten contiguous lines per beat, two beat types alternating: the k-space amplitude is a
    # square wave of period 20 lines, so a ghost appears FOV/20 = 8 pixels (matrix 160) away
    schedule = build_rhythm_schedule(MRRhythm(), **KW)
    use = schedule.acquired & (schedule.cine_phase_index == 7)
    ky = schedule.ky_index[use]
    parity = (schedule.acquisition_cycle[use] % 2) * 2 - 1
    modulation = np.zeros(160)
    modulation[ky] = 1 + 0.2 * parity
    kspace = modulation * np.ones(160)  # a point object at y = 0 (flat k-space) with the modulation
    image = np.abs(np.fft.ifft(np.fft.ifftshift(kspace)))
    ghost = np.argsort(image[1:])[::-1][0] + 1
    assert min(ghost, 160 - ghost) == 8
