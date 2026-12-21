"""The cardiac cycle of a cohort run: one source of truth for the cycle length and the beat.

The cycle length (the period of the sinus stimulus, 0.8 s at 75 per minute) and the beat that a
later stage reads used to be constants in about fifteen places. Here are the default, the
derivations of everything that is a function of the period and of the beat number, and the list of
what is *not* a function of the period (absolute times, with the reason). The caller names the
period (``beats.cycle_length_s`` of the whole-model configuration, written by the chain driver from
the variant overlay) and the beat (``--beats`` runs N, ``--beat`` names the one that the replay, the
replay screen, the coronary screen and the imaging read, default the last one run).

Beat ``k`` (counted from 1) spans ``[(k - 1) P, k P)`` of the run's clock; the record's first
frame of a beat is 2 ms after its start (the export interval) and its last frame is its end.

Windows that follow the period (physiological fractions of the cycle, or the beat itself)
    beat windows of every report (``whole_model.beat_health``, ``beat_realism``), the replay
    window (the beat less its first 2 ms), the sweep of the coronary screen (the beat from its
    first frame), the dense volume grid and the cine's source period (``cine_phase_duration_s``).
Windows that are absolute times after the atrial stimulus (they do not follow the period)
    * wave foot window 0.2 to 0.45 s (``whole_model.wave_beat``): ventricular ejection starts after
      the AV delay (0.08 to 0.17 s) and the isovolumic phase and ends about 0.4 s, which the cycle
      length does not set;
    * valve closure search from 0.3 s and the 20 ms rebound delay (``wave_beat``): the earliest
      moment the aortic valve can close;
    * filling skip 0.2 s and previous-tail 0.1 s (``beat_realism``): times after the ventricular
      activation (the contraction), not after the cycle start;
    * the coronary screen's source frame 0.252 s into the beat (``beat_screen``): the same phase of
      the contraction (it follows the atrial stimulus through the AV node, not the period);
    * the trailing window of the record (``TAIL_S``): the next ventricular activation follows the
      next atrial stimulus by the AV delay, whatever the period.
"""

from __future__ import annotations

import math

DEFAULT_CYCLE_S = 0.8
"""The cycle length of every cohort run so far (75 per minute): ``ep.EPRules.sinus_row`` period."""
RECORD_INTERVAL_S = 0.002
"""Export interval of the beat record (``export-every 2`` of the launch at 1 ms steps): a beat
boundary has to fall on a frame."""
SOLVER_STEP_S = 0.001
TAIL_S = 0.25
"""Time run beyond the last beat: the trailing partial window of the realism report in which the
filling cycle of the last beat closes (the next ventricular activation)."""
MIN_CYCLE_S = 0.5
"""Shortest cycle the windows below are written for: the wave foot window ends at 0.45 s and the
rebound is read from the valve closure on. Not a physiological limit (120 per minute here)."""
MAX_CYCLE_S = 2.0
FIT_FRAME_S = 0.252
"""Source frame of the coronary screen and the imaging fit, after the start of the beat."""
FIT_SWEEP_BEFORE_S = 0.25
CINE_PHASES = 20
REPLAY_GAP_S = 0.002


class CycleError(ValueError):
    """A named refusal of a cycle length or a beat number."""


def validate(period_s):
    """The cycle length as a float, or :class:`CycleError`: finite, a whole number of record
    frames, inside ``MIN_CYCLE_S`` to ``MAX_CYCLE_S``."""
    try:
        period = float(period_s)
    except (TypeError, ValueError):
        raise CycleError(f"CycleLength: {period_s!r} is not a number") from None
    if isinstance(period_s, bool) or not math.isfinite(period):
        raise CycleError(f"CycleLength: {period_s!r}")
    if not MIN_CYCLE_S <= period <= MAX_CYCLE_S:
        raise CycleError(
            f"CycleLength: {period:g} s is outside {MIN_CYCLE_S:g} to {MAX_CYCLE_S:g} s "
            "(the range the beat windows are written for)"
        )
    frames = period / RECORD_INTERVAL_S
    if abs(frames - round(frames)) > 1e-6:
        raise CycleError(
            f"CycleLength: {period:g} s is not a whole number of {RECORD_INTERVAL_S * 1e3:g} ms "
            "record frames"
        )
    return period


def count_of(count):
    """The number of beats as an int of at least one."""
    if isinstance(count, bool) or int(count) != count or count < 1:
        raise CycleError(f"BeatCount: {count!r} is not a whole number of beats, at least 1")
    return int(count)


def declared_beat(beat, count):
    """The beat a later stage reads: ``beat`` (1 to ``count``) or, when ``None``, the last run."""
    count = count_of(count)
    if beat is None:
        return count
    if isinstance(beat, bool) or int(beat) != beat or not 1 <= beat <= count:
        raise CycleError(f"BeatNumber: beat {beat!r} is not one of the {count} beats run")
    return int(beat)


def beat_steps(count, period_s=DEFAULT_CYCLE_S):
    """Solver steps of a run of ``count`` beats and the trailing window: 1,050 for one beat of
    0.8 s (the cohort's one-beat test)."""
    period = validate(period_s)
    return round(count_of(count) * period / SOLVER_STEP_S) + round(TAIL_S / SOLVER_STEP_S)


def beat_start_s(beat, period_s=DEFAULT_CYCLE_S):
    """Start of beat ``beat`` on the run's clock."""
    return (beat - 1) * validate(period_s)


def replay_window_ms(beat, period_s=DEFAULT_CYCLE_S):
    """``(start_ms, duration_ms)`` of the flow replay of beat ``beat``: the beat less the 2 ms
    before its first frame (``(0, 798)`` for beat 1 of 0.8 s)."""
    period = validate(period_s)
    return round((beat - 1) * period * 1e3), round(period * 1e3) - round(REPLAY_GAP_S * 1e3)


def _argument(value):
    """``.25`` for 0.25: the text the fit's arguments have always had (a leading zero dropped)."""
    text = f"{value:g}"
    return text[1:] if text.startswith("0.") else text


def fit_route_arguments(beat=1, period_s=DEFAULT_CYCLE_S):
    """The beat-dependent arguments of the anatomy fit of the coronary screen and the imaging:
    the source frame (``FIT_FRAME_S`` into the beat) and the sweep of the beat from its first
    frame (``FIT_SWEEP_BEFORE_S`` before the source frame to the end of the beat), every 40 ms.
    Beat 1 of 0.8 s gives ``--time-s 0.252 --sweep-relative .25 .55 .04``."""
    period = validate(period_s)
    frame = beat_start_s(beat, period) + FIT_FRAME_S
    after = period - FIT_SWEEP_BEFORE_S
    return (
        "--time-s",
        f"{frame:.3f}".rstrip("0").rstrip("."),
        "--sweep-relative",
        _argument(FIT_SWEEP_BEFORE_S),
        _argument(round(after, 6)),
        ".04",
    )


def dense_times(beat=1, period_s=DEFAULT_CYCLE_S):
    """Frame clocks of beat ``beat`` on the record's 2 ms grid (0.002 to 0.800 s for beat 1)."""
    import numpy as np

    period = validate(period_s)
    start = beat_start_s(beat, period)
    return [
        float(start + x) for x in np.arange(RECORD_INTERVAL_S, period + 1e-4, RECORD_INTERVAL_S)
    ]


def cine_phase_duration_s(period_s=DEFAULT_CYCLE_S):
    """Phase duration of a 20-phase cine whose source period is the replay of the beat
    (``period - 2 ms``): 0.0399 s for 0.8 s, which the pinned contract holds."""
    return round((validate(period_s) - REPLAY_GAP_S) / CINE_PHASES, 6)


def ep_rules(period_s=DEFAULT_CYCLE_S):
    """The electrical preparation's rules (``ep.EPRules``) for a sinus cycle length: the sinus row
    and the ventricular placeholder row (the His schedule of ``prepare_conduction`` is taken from
    it; the functional AV node drives the His bundle, so only its recorded period follows) with
    the period replaced and everything else as it is. Equal to ``EPRules()`` at 0.8 s."""
    from dataclasses import replace

    from .ep import EPRules

    base, period = EPRules(), validate(period_s)
    sinus, ventricular = base.sinus_row, base.ventricular_placeholder_row
    return replace(
        base,
        sinus_row=(sinus[0], period, sinus[2], sinus[3]),
        ventricular_placeholder_row=(ventricular[0], period, ventricular[2], ventricular[3]),
    )


def beat_tag(beat=1, count=1):
    """The label of the beat in names of requests, fits and files: ``one-beat`` for the one-beat
    test (the names of every cine so far), else ``beat2-of-3``."""
    return "one-beat" if (beat, count) == (1, 1) else f"beat{beat}-of-{count}"


def beat_note(beat=1, count=1, period_s=DEFAULT_CYCLE_S):
    """What the beat is, for captions: the first beat is from rest; a later one continues it."""
    if (beat, count) == (1, 1) and period_s == DEFAULT_CYCLE_S:
        return "Beat 1 from rest"
    first = (
        "from rest" if beat == 1 else f"after {beat - 1} beat{'s' if beat > 2 else ''} from rest"
    )
    return f"Beat {beat} of {count}, {first}, cycle length {period_s:g} s"


CINE_PINNED_FIXED_S = 0.55
"""``rhythm.fixed_until_s`` of the pinned MR contract (the replay in real time up to the diastasis
that absorbs a beat-to-beat RR change) for the pinned cine clock of 0.0399 s per phase. A cine of
another cycle length keeps the same share of the replayed beat (``cine_fixed_until_s``): at 0.6 s
the 0.55 s would leave 48 ms of the 598 ms beat to absorb an RR change of +-18 ms (a stretch of up
to 40 % of the last part), where the 0.8 s beat spreads the same change over 248 ms."""


def cine_fixed_until_s(period_s=DEFAULT_CYCLE_S):
    """0.55 s for the 0.8 s cycle (the contract's value, exactly), else its share of the replayed
    beat (the declared phase duration over the pinned one; the request's ``declared_timing``
    computes the same value)."""
    period = validate(period_s)
    if period == DEFAULT_CYCLE_S:
        return CINE_PINNED_FIXED_S
    return round(CINE_PINNED_FIXED_S * cine_phase_duration_s(period) / cine_phase_duration_s(), 4)
