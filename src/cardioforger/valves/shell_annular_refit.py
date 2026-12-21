"""Explicit reference-shape fork from a measured native annular rim.

Only the reference and initial template are changed. There is no projection of
evolving states, moving support constraint, or claim of resolved attachment FSI.
"""

import hashlib
import json
from pathlib import Path

import numpy as np


def load_annular_refit(value, *, valve_path=None):
    """Validate a portable measured-rim specification and optional prepared identity."""
    spec = json.loads(Path(value).read_text()) if isinstance(value, (str, Path)) else dict(value)
    if spec.get("schema") != "aortic-annular-height-refit-v1":
        raise ValueError("Unsupported aortic annular refit schema")
    angle = np.asarray(spec["ring_angle_rad"], dtype=float)
    height = np.asarray(spec["ring_height_m"], dtype=float)
    if (
        angle.ndim != 1
        or len(angle) < 3
        or height.shape != angle.shape
        or not np.isfinite(angle).all()
        or not np.isfinite(height).all()
        or np.any(np.diff(angle) <= 0)
        or angle[-1] - angle[0] >= 2 * np.pi
    ):
        raise ValueError("Annular refit requires ordered finite polar rim samples in SI units")
    values = [
        spec[key]
        for key in ("nominal_diameter_m", "clearance_m", "radial_power", "template_roll_deg")
    ]
    if not np.isfinite(values).all() or values[0] <= 0 or values[1] < 0 or values[2] < 1:
        raise ValueError("Invalid annular refit diameter, clearance, power, or roll")
    if valve_path is not None:
        with Path(valve_path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        if digest != spec.get("source_aortic_npz_sha256"):
            raise ValueError("Annular refit differs from the prepared aortic geometry")
    return spec


def refit_annular_height(vertices, spec):
    """Lift low reference points to the native rim's downstream envelope.

    For r0 = nominal diameter / 2, delta_z = max(h(theta)+clearance-z, 0)
    * min(r/r0, 1)**power. Here theta includes the prescribed positive template
    roll into the native annular frame. XY coordinates and the axial centerline
    are preserved. This explicit assumption needs independent anatomical checks.
    """
    result = np.asarray(vertices, dtype=float).copy()
    theta = np.arctan2(result[..., 1], result[..., 0]) + np.deg2rad(spec["template_roll_deg"])
    height = np.interp(theta, spec["ring_angle_rad"], spec["ring_height_m"], period=2 * np.pi)
    radius = np.linalg.norm(result[..., :2], axis=-1)
    weight = np.minimum(radius / (0.5 * spec["nominal_diameter_m"]), 1) ** spec["radial_power"]
    result[..., 2] += np.maximum(height + spec["clearance_m"] - result[..., 2], 0) * weight
    return result


def positive_roll_matrix(degrees):
    """Right-handed rotation for the reader's row-vector convention, local @ R."""
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, s, 0.0], [-s, c, 0.0], [0.0, 0.0, 1.0]])
