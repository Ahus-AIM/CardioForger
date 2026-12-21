"""The declared defaults of the fixed pericardial sac of the whole-model chain: one place."""

# Pericardium model of the whole-model chain, recorded in its receipt: the fixed tight sac with
# the combined law. The groove-following pad chain of the November records is in the history.
DEFAULT_PERICARDIUM = "sac"

# Nominal offset of the sac from the closed heart-plus-fat solid, metres (owner:
# "move it closer by 3 mm" from 5 mm; the smoothed surface below raises the contour offset where the
# builder's rest-gap check needs it, to 2.42 mm on case 250).
DEFAULT_FILM_OFFSET_M = 0.002

# Smoothing of the signed distance field before the contour, metres (owner: "make it
# smoother"): Gaussian of 4 mm on the signed distance of the closed solid, never lower than the
# original minus ``FixedSacParameters.smoothing_inward_limit_m`` (1 mm). None = the unsmoothed
# closing rule (``--sac-smoothing-sigma-mm 0``).
DEFAULT_SMOOTHING_SIGMA_M = 0.004

# Stiffness of the local sliding film, Pa per metre of normal gap change, for motion away from the
# sac; towards and through the sac it is this times the ratio below. Pfaller et al. 2019 calibrated
# 0.2 kPa/mm = 2e5 Pa/m for the human heart; the default is twenty times that on the bare wall and
# the wall under the fat (film patch "epicardium"), with the damper below; the outer surface of the
# fat carries the published value (a stiffer film there stalled the interface solve).
DEFAULT_FILM_STIFFNESS_PA_PER_M = 4.0e6

# Faces of the film: "all" = the whole exposed outer surface of heart and fat (tag 195) at the
# film stiffness; "epicardium" = the bare outer wall and the myocardium under the fat (each point
# with its own rest gap through the fat) at the film stiffness, the outer surface of the fat at
# the stiffness below. The fat is then a carrier between the film and the muscle: a stiff spring
# on fat surface nodes is a node oscillator (345 Hz at 2e6 Pa/m) that inverts thin fat cells.
# The global volume term and the crossed-area measure stay on tag 195 in both.
DEFAULT_FILM_PATCH = "epicardium"

# Film stiffness of the outer surface of the fat with film patch "epicardium", Pa/m (at most the
# film stiffness; the damping of those faces scales with it).
DEFAULT_FILM_STIFFNESS_FAT_PA_PER_M = 2.0e5

# Damping of the film, Pa s per metre of normal gap rate: the dashpot in parallel with the spring of
# the published film law (Pfaller et al. 2019: cp about 5e-3 kPa s/mm = 5e3 Pa s/m). It damps the
# node-level oscillator that a stiff film makes of the light fat surface (about 2.7 times critical
# value of that mode at k = 2e6). Zero is the film without damper.
DEFAULT_FILM_DAMPING_PA_S_PER_M = 5.0e3

# Bilinear film (``--film-outward-stiffness-ratio``): motion of the wall towards and through the sac
# (gap below its rest value) meets the nearly inextensible sac and is held at this multiple of the
# stiffness above (2.5 x 4e6 = 1e7 Pa/m); motion away from the sac (gap above rest) is held by the
# film's suction at the stiffness above. 1 is the single-stiffness film (no blend, the law of all
# earlier records).
DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO = 2.5

# The same ratio for the outer surface of the fat (film patch "epicardium"; with patch "all" it
# applies to the fat's outer faces within the whole surface). Kept at 1: a stiff spring on the
# fat's light surface nodes stalls the interface solve (2e5 clean, 1e6 and 2e6 stall).
DEFAULT_FILM_OUTWARD_STIFFNESS_RATIO_FAT = 1.0

# Width of the cubic blend between the two stiffnesses of the bilinear film, metres (used only when
# the ratio is not 1; stiffness continuous, traction C2).
DEFAULT_FILM_OUTWARD_BLEND_WIDTH_M = 2.0e-4

# Hard backstop between heart and sac: "contact" (one-sided penalty contact, penetration gate at a
# quarter of the offset) or "none" (the film is the only wall-to-sac force and acts on both sides
# of the sac; the crossed area gate below replaces the penetration gate).
DEFAULT_BACKSTOP = "none"

# With backstop "none": the largest share of the facing patch area (reference area of the faces
# whose signed gap is negative over the total) that may lie beyond the sac surface in an accepted
# step. Owner decision (robustness; the heart then shows over the drawn sac there): 2 %,
# raised to 3 % the same day ("Limit from 2 to 3 percent overlap, so we are good.").
DEFAULT_CROSSED_AREA_LIMIT = 0.03

# Newton globalization of the beats stage of the sac chain (``first_beat run
# --newton-globalization``): "backtracking" falls back to the position when the
# predicted one is infeasible (a thin fat cell inverted by the Newmark predictor under the film's
# acceleration); "none" is the solver default.
DEFAULT_NEWTON_GLOBALIZATION = "none"  # backtracking did not remove the stall

# Film stiffness per myocardial wall label (``--film-stiffness-by-label 30=1e7:1,31=4e6:2.5``):
# each entry is LABEL=STIFFNESS_PA_PER_M:OUTWARD_RATIO and replaces the film stiffness and the
# outward ratio of the faces of that wall (bare faces of the label and, with film patch
# "epicardium", the faces under the fat whose heart cell has the label). Empty (the default) is
# the uniform film above. The film damper of a face scales with its stiffness factor (stiffness
# over the film stiffness).
FILM_STIFFNESS_LABELS = (30, 31, 32, 33)
DEFAULT_FILM_STIFFNESS_BY_LABEL = {}


def normalise_film_stiffness_by_label(value):
    """Mapping ``{label: (stiffness_pa_per_m, outward_ratio)}`` from None, '', a text or a mapping.

    The text is ``LABEL=STIFFNESS:RATIO`` entries separated by commas (a missing ``:RATIO`` is 1).
    Labels are myocardial wall labels, stiffness positive and finite, ratio finite and at least 1;
    anything else is a ``ValueError`` naming ``FilmStiffnessByLabelInvalid``."""
    import math

    if value is None or value == "" or value == {}:
        return {}
    entries = {}
    try:
        if isinstance(value, str):
            for part in value.split(","):
                label, rest = part.strip().split("=")
                stiffness, _, ratio = rest.partition(":")
                if int(label) in entries:
                    raise ValueError(f"label {label} twice")
                entries[int(label)] = (float(stiffness), float(ratio) if ratio else 1.0)
        else:
            for label, entry in dict(value).items():
                if isinstance(entry, dict):
                    entry = (entry["stiffness_pa_per_m"], entry.get("outward_ratio", 1.0))
                stiffness, ratio = entry
                entries[int(label)] = (float(stiffness), float(ratio))
    except (ValueError, TypeError, KeyError) as error:
        raise ValueError(f"FilmStiffnessByLabelInvalid: {value!r} ({error})") from None
    for label, (stiffness, ratio) in entries.items():
        if label not in FILM_STIFFNESS_LABELS:
            raise ValueError(
                f"FilmStiffnessByLabelInvalid: label {label} is not a wall label "
                f"{FILM_STIFFNESS_LABELS}"
            )
        if not (math.isfinite(stiffness) and stiffness > 0 and math.isfinite(ratio) and ratio >= 1):
            raise ValueError(
                f"FilmStiffnessByLabelInvalid: label {label}: stiffness {stiffness}, ratio {ratio}"
            )
    return dict(sorted(entries.items()))


def format_film_stiffness_by_label(mapping):
    """Canonical text of a mapping (round trip of ``normalise_film_stiffness_by_label``)."""
    return ",".join(
        f"{label}={stiffness!r}:{ratio!r}" for label, (stiffness, ratio) in mapping.items()
    )


def film_stiffness_by_label_record(mapping):
    """The record form: ``{"30": {"stiffness_pa_per_m": .., "outward_ratio": ..}}`` (JSON keys)."""
    return {
        str(label): {"stiffness_pa_per_m": stiffness, "outward_ratio": ratio}
        for label, (stiffness, ratio) in mapping.items()
    }
