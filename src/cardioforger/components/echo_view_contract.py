"""Shared grid and provenance of the plane renderer. Also used by the CPU dataset writer."""

import hashlib
import json
import math
from functools import cache
from pathlib import Path
from types import SimpleNamespace

import numpy as np

POLAR_BEAM_DEG = 0.33
REFERENCE_PHASES = 24
MAP_KEYS = ("classes", "fibre_angle_deg", "x_m", "z_m", "pixel_m")
RENDERER = "echo_view_bmode"


def polar_grid(depth_m, sector_deg, pixel_m, beam_deg=POLAR_BEAM_DEG, depth_min_m=0.0):
    """The clinical convention: radial ``r_i = r0 + i dr``, ``dr = (depth - r0) / (nr - 1)``
    (``r0`` = ``depth_start_m``, 0 for a full fan), beams ``-w/2 + k dtheta`` inclusive."""
    nr = round((depth_m - depth_min_m) / pixel_m) + 1
    nb = round(sector_deg / beam_deg) + 1
    w = math.radians(sector_deg)
    return SimpleNamespace(
        nr=nr,
        nb=nb,
        dr=(depth_m - depth_min_m) / (nr - 1),
        depth_m=depth_m,
        depth_min_m=depth_min_m,
        width_rad=w,
        angles=np.linspace(-w / 2, w / 2, nb),
        dtheta=w / (nb - 1),
    )


def digest(*values):
    return hashlib.sha256(json.dumps(values, sort_keys=True, default=float).encode()).hexdigest()


@cache
def source_digest(stage):
    """Fingerprint the sources once per process, independently of checkout location."""
    here = Path(__file__).resolve().parent
    package = here.parents[1]
    imaging = package / "cardioforger/imaging"
    files = {Path(__file__).resolve(), here / "echo_view_planes.py"}
    if stage == "plane":
        files.update(
            here / f"echo_view_{name}.py"
            for name in ("anatomy", "heart", "mesh", "press", "slab", "us")
        )
        files.update((package / "cardioforger/anatomy").rglob("*.py"))
        files.update((imaging / "scene").rglob("*.py"))
        files.update(imaging / name for name in ("parts.py", "frames.py", "us/anisotropy.py"))
        files.update(imaging.glob("anatomy*.py"))
    elif stage == "bmode":
        files.update((here / "echo_view_bmode.py", here / "echo_view_us_layers.py"))
        files.update(imaging.glob("anatomy*.py"))
        files.update(imaging / name for name in ("settings.py", "materials.py"))
        files.update((imaging / "configs").glob("us_*.json"))
        files.update((imaging / "configs").glob("*acoustic*.json"))
        files.update(p for p in (imaging / "us").rglob("*") if p.suffix in {".py", ".cu"})
    else:
        raise ValueError(stage)
    return digest(
        [
            (str(p.relative_to(package)), hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(files)
        ]
    )


def array_digest(a):
    """``data_sha256`` of the export: sha256 of ``str(dtype) + str(list(shape))`` and the bytes."""
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update((str(a.dtype) + str(list(a.shape))).encode())
    h.update(a)
    return h.hexdigest()


def maps_digest(maps):
    """Ignore review-only arrays. Frame times are validated separately."""
    return digest({k: array_digest(maps[k]) for k in MAP_KEYS if k in maps})


def read_maps(z):
    return {k: z[k] for k in (*MAP_KEYS, "times_s")}


def view_grid(row, maps):
    probe = row["probe"]
    return polar_grid(
        probe["depth_mm"] / 1000,
        float(probe["sector_deg"]),
        float(maps["pixel_m"]),
        depth_min_m=probe["depth_min_mm"] / 1000,
    )


def inputs(heart, name, row, maps, times, parts_sha256):
    if not all(k in maps for k in MAP_KEYS):
        raise ValueError("incomplete B-mode maps")
    if "times_s" in maps:
        check_times(maps["times_s"], times, "maps")
    return digest(
        RENDERER,
        source_digest("bmode"),
        heart,
        name,
        row["probe"],
        row.get("plane_key"),
        row.get("variant"),
        row.get("drift"),
        maps_digest(maps),
        list(map(float, times)),
        parts_sha256,
    )


def check_times(actual, expected, label):
    times = np.asarray(actual)
    if times.shape != np.shape(expected) or not np.allclose(times, expected, rtol=0, atol=1e-6):
        raise ValueError(f"{label}: frame times differ from the view")


def check_polar(z, heart, name, times, input_hash, grid, tag, settings=None):
    """Check the saved cine against its inputs, and optionally the current scanner settings."""
    if not {
        "provenance",
        "settings_sha256",
        "display",
        "times_s",
        "grey",
        "radial_spacing_m",
        "depth_start_m",
        "depth_end_m",
        "beam_angles_rad",
    } <= set(z):
        raise ValueError(f"{heart}/{name}: missing plane provenance, regenerate the polar cine")
    display = json.loads(str(z["display"]))
    if not isinstance(display, dict) or (
        display.get("renderer"),
        display.get("heart"),
        display.get("view"),
    ) != (RENDERER, heart, name):
        raise ValueError(f"{heart}/{name}: wrong renderer, heart or view")
    check_times(z["times_s"], times, f"{heart}/{name} polar")
    if display.get("tag") != tag:
        raise ValueError(f"{heart}/{name}: wrong renderer tag")
    saved = str(z["settings_sha256"])
    grey = z["grey"]
    if (
        grey.shape != (len(times), grid.nr, grid.nb)
        or grey.dtype != np.uint8
        or not np.allclose(z["beam_angles_rad"], grid.angles)
        or not np.isclose(z["radial_spacing_m"], grid.dr)
        or not np.isclose(z["depth_start_m"], grid.depth_min_m)
        or not np.isclose(z["depth_end_m"], grid.depth_m)
    ):
        raise ValueError(f"{heart}/{name}: polar geometry differs from the view")
    if settings is not None and saved != settings:
        raise ValueError(f"{heart}/{name}: renderer settings changed")
    if str(z["provenance"]) != digest(input_hash, saved, display, array_digest(grey)):
        raise ValueError(f"{heart}/{name}: inconsistent polar provenance, regenerate the cine")
    return grey, display
