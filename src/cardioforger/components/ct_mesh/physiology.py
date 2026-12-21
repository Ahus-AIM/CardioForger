"""Experimental resting physiology proposals from exposed CT mesh packs, CPU only.

The variant has a single sinus period. The three-minute interval reference beside it is
offline only. See docs/ct-physiology.md for evidence, assumptions and integration limits.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np

from . import ct_inputs, cycle, variant

SCHEMA = "ct-resting-physiology-v1"
RESISTANCE = "Plugins.Circulation.Circs.Circ_1.CircParameters.SysPerResist"
FRAME_MS = round(1000 * cycle.RECORD_INTERVAL_S)
WINDOW_MS = 180_000
# Koskela et al., doi:10.1080/14017431.2022.2079713, Tables 1 and 2 (supine).
# Sex-specific tertiles pooled over sexes. Counts and group summaries, not individual data.
COUNTS = (187, 190, 192)
BPM = (54, 62, 74)
SDNN_MS = (36, 32, 25)
RMSSD_MS = (41, 32, 21)
# Design assumptions for sensitivity studies. These widths are not confidence intervals.
HALF_WIDTH_BPM = (4, 4, 8)
RESISTANCE_CENTRES = (1.06, 1.0, 0.94)


def measures(mesh):
    """Reference mesh volumes in mL, including the closure triangles on each chamber."""
    from cardioforger.core.shape_variant import cavity_volume_ml, signed_volumes
    from cardioforger.flow.coarse_flow_geometry import _closed_oriented

    from .contract import CHAMBERS

    nodes, faces, ids = mesh["nodes"], mesh["triangles"], mesh["surface_ids"]
    cavities = {}
    for name, (surface, _) in CHAMBERS.items():
        chamber = faces[ids == surface]
        if not len(chamber):
            raise ValueError(f"Missing chamber {name}")
        _closed_oriented(chamber)
        volume = cavity_volume_ml(nodes, chamber)
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError(f"Invalid {name} volume")
        cavities[name] = volume
    wall = signed_volumes(nodes, mesh["cells"][mesh["labels"] == CHAMBERS["LV"][1]])
    if not len(wall) or not np.isfinite(wall).all() or wall.min() <= 0:
        raise ValueError("Invalid LV wall elements")
    wall_ml = float(wall.sum() * 1e6)
    return {
        "cavity_ml": cavities,
        "lv_wall_ml": wall_ml,
        "lv_wall_to_cavity": wall_ml / cavities["LV"],
        "la_to_lv_cavity": cavities["LA"] / cavities["LV"],
    }


def packed_heart(case):
    """Read only the cohort pack's mesh and config in memory. Carry the fit warnings."""
    if not str(case).isdecimal():
        raise ValueError("Expected a numeric cohort mesh pack")
    package = ct_inputs.package_directory(case, "mesh")
    pack = ct_inputs.read_manifest(package, "mesh", case)
    files = {e["name"]: e for e in pack["files"]}
    if "heart.npz" not in files or "whole-model-config.json" not in files:
        raise ValueError(f"Case {case} needs a cohort pack with heart.npz and a beat config")
    config = json.loads(ct_inputs._decode(package, files["whole-model-config.json"]))
    sha = files["heart.npz"]["sha256"]
    if str(config["case"]) != str(case) or not (
        sha == config["heart"]["sha256"] == pack["heart"]["identity"]["heart.npz"]["sha256"]
    ):
        raise ValueError("Pack and beat identities disagree")
    beats = config["beats"]
    if (
        beats["circulation"] != "periodic-lv"
        or "circulation_reference_lv_ml" in beats
        or config.get("variant")
        or config.get("settings")
    ):
        raise ValueError("Expected an unmodified periodic-lv baseline")
    with np.load(io.BytesIO(ct_inputs._decode(package, files["heart.npz"]))) as mesh:
        return {
            "case": str(case),
            "version": pack["version"],
            "heart_sha256": sha,
            "config_sha256": files["whole-model-config.json"]["sha256"],
            "labels": pack["heart"]["labels"],
            **measures(mesh),
        }


def interval_reference(rng, period_ms, group):
    """Stationary AR(1) deviations, cropped to complete intervals in the observation window."""
    sd, successive = SDNN_MS[group], RMSSD_MS[group]
    rho = 1 - 0.5 * (successive / sd) ** 2
    noise = sd * math.sqrt(1 - rho**2)
    deviation = rng.normal(0, sd)
    intervals = []
    end = 0
    while True:
        interval = round((period_ms + deviation) / FRAME_MS) * FRAME_MS
        cycle.validate(interval / 1000)
        end += interval
        if end > WINDOW_MS:
            break
        intervals.append(interval)
        deviation = rho * deviation + rng.normal(0, noise)
    return {
        "window_ms": WINDOW_MS,
        "target_sdnn_ms": sd,
        "target_rmssd_ms": successive,
        "lag_one": rho,
        "sdnn_ms": float(np.std(intervals, ddof=1)),
        "rmssd_ms": float(np.sqrt(np.mean(np.diff(intervals) ** 2))),
        "intervals_ms": intervals,
    }


def sinus_event_rows(sinus, intervals_ms):
    """Offline proof of representation for [0, WINDOW_MS], after coarse node mapping.

    Each event duplicates the prepared sinus cluster with its own offset. The repeat is
    beyond the window. Never install this table into an existing prepared run.
    """
    rows = np.asarray(sinus, dtype=float)
    if (
        rows.ndim != 2
        or rows.shape[1] != 5
        or not len(rows)
        or not np.isfinite(rows).all()
        or len(np.unique(rows[:, 0])) != len(rows)
        or not np.all(rows[:, 1:] == rows[0, 1:])
        or rows[0, 4] != 0
        or rows[0, 3] <= 0
        or rows[0, 3] >= cycle.MIN_CYCLE_S
    ):
        raise ValueError("Expected one sinus cluster at offset zero")
    cycle.validate(rows[0, 2])
    if not len(intervals_ms):
        raise ValueError("Missing intervals")
    for interval in intervals_ms:
        cycle.validate(interval / 1000)
    times = np.cumsum([0, *intervals_ms])
    if times[-1] > WINDOW_MS:
        raise ValueError("Intervals exceed the observation window")
    events = np.tile(rows, (len(times), 1, 1))
    events[:, :, 2] = WINDOW_MS / 1000 + 1
    events[:, :, 4] = times[:, None] / 1000
    return events.reshape(-1, 5)


def proposal(heart, seed, draw, *, wall_sensitivity=False):
    """One reproducible draw, invariant to pack order and to the number of other draws."""
    if min(seed, draw) < 0:
        raise ValueError("Seed and draw must be nonnegative")
    identity = variant.canonical([SCHEMA, seed, heart["case"], draw])
    rng = np.random.Generator(
        np.random.PCG64(int(hashlib.sha256(identity.encode()).hexdigest(), 16))
    )
    group = int(np.searchsorted(np.cumsum(COUNTS), rng.integers(sum(COUNTS)), side="right"))
    centre, width = BPM[group], HALF_WIDTH_BPM[group]
    bpm = float(rng.triangular(centre - width, centre, centre + width))
    period_ms = round(60_000 / bpm / FRAME_MS) * FRAME_MS
    residual = float(rng.uniform(0.88, 1.12))
    # A bounded, deliberately weak sensitivity to a dimensionless geometry proxy.
    ratio = heart["lv_wall_to_cavity"]
    wall = 1 + float(np.clip(0.2 * (ratio - 1), -0.025, 0.025)) if wall_sensitivity else 1.0
    multiplier = RESISTANCE_CENTRES[group] * residual * wall
    overlay = variant.parse(
        {
            "schema": variant.SCHEMA,
            "name": f"rest-{heart['case']}-{seed}-{draw}" + ("-wall" if wall_sensitivity else ""),
            "heart_sha256": heart["heart_sha256"],
            "note": f"Experimental {SCHEMA}, fixed rate only",
            "cycle_length_s": period_ms / 1000,
            "settings": {RESISTANCE: {"multiply": multiplier, "unit": "mmHg*s/ml"}},
        }
    )
    return {
        "schema": SCHEMA,
        "status": "experimental proposals only, no simulated beats or individual estimates",
        "generator": {"engine": "PCG64", "numpy": np.__version__},
        "seed": seed,
        "draw": draw,
        "heart": heart,
        "tertile": group + 1,
        "target_bpm": bpm,
        "fixed_bpm": 60_000 / period_ms,
        "resistance_factors": {
            "tertile": RESISTANCE_CENTRES[group],
            "residual": residual,
            "wall_sensitivity": wall_sensitivity,
            "wall": wall,
        },
        "variant": overlay.record(),
        "offline_only": interval_reference(rng, period_ms, group),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pack", type=int, nargs="+", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--wall-sensitivity", action="store_true", help="Hypothetical LV effect")
    args = parser.parse_args(argv)
    if args.draws < 1 or args.seed < 0 or len(set(args.pack)) != len(args.pack):
        parser.error("Use positive draws, a nonnegative seed and distinct pack numbers")
    hearts = [packed_heart(case) for case in args.pack]
    args.output.mkdir(parents=True, exist_ok=False)
    for heart in hearts:
        for index in range(args.draws):
            sample = proposal(heart, args.seed, index, wall_sensitivity=args.wall_sensitivity)
            folder = args.output / heart["case"] / str(index)
            folder.mkdir(parents=True)
            for name, data in (("sample", sample), ("variant", sample["variant"]["overlay"])):
                (folder / f"{name}.json").write_text(
                    json.dumps(data, indent=2, allow_nan=False) + "\n"
                )


if __name__ == "__main__":
    main()
