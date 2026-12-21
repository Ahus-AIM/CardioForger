"""Imaging-only thorax environment: a declared parametric body around the heart (scene layer).

The mesh has no chest wall; this layer adds one so CT, MR and ultrasound all see the same
illustrative environment. Everything is ADDED anatomy declared in
``configs/scene_thorax_default.json`` (sizes with provenance, not patient specific, never fed
back to the solver).

Frame. The apical probe convention (``us.probe.apical_probe`` on the four-chamber plane of
``mr.planes``) gives ``v``, the direction from the heart toward the apex and beyond, which is the
anterior chest-wall normal; ``L`` is the in-plane direction from the RV toward the LV (the
patient's left for normal situs) and ``c = v x L`` (cranial for normal situs). Body coordinates
are ``(L, c, v)`` relative to the heart centroid. The anteroposterior axis is thus the apical axis
(a declared simplification: the real long axis is tilted about 45 degrees to it).
An optional explicit ``contact_frame`` supports probe-local contact scenes generated
by ``scene.probe_contact``. Its L/c axes are local tangents, not anatomical landmarks;
earlier specs keep the original derived apical frame and identity.

Bodies, in painting priority (first body that contains a voxel wins): ribs (capsules along
``L``, ``count`` at ``pitch``, one bone role for cortical shell and cancellous core), sternum
(box), spine (cylinder along ``c``), right and left lung (ellipsoids), liver dome (ellipsoid),
skin / subcutaneous fat / chest-wall muscle (shells of the rounded-box torso at declared depths,
exact offset surfaces), mediastinal connective (the rest of the torso interior) and air
(everything outside the torso). Lungs and liver are clipped to the thoracic cavity (inside the
wall plus a pleural gap) and never enter the exclusion envelope, the heart (rasterized mesh,
every part but the surround) plus a declared margin; the ribs and wall are placed by
``chest_wall_gap_m`` beyond the apex instead.

Painting writes into background voxels only (ids 0, 60, 61), so mesh parts and the
pericardial layer's ids are never overwritten. A rigid respiratory pose acts on the body, not on
the heart. Ultrasound gets persistent scatterers per body, specular interfaces (ribs, sternum,
pleura, spine, liver) and ``shadowing``: the two-way excess path attenuation from the chords of
the probe-to-scatterer segment inside ribs, sternum, spine, lungs and liver (the integration
point for the engine is documented in docs/imaging.md; the engine is not modified).
"""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.layer import (
    LayerScatterers,
)

SCHEMA = 1
NAMES = mesh_parts.THORAX_PART_NAMES
INDEX = {name: i for i, name in enumerate(NAMES)}
AIR = INDEX["scene:air"]
PAINTABLE = (mesh_parts.BACKGROUND_ID, *mesh_parts.SURROUND_LABELS)
PAINT_CHUNK = 1 << 21  # voxels per painting batch
SCATTER_CHUNK = 1 << 22
SHADOW_CHUNK = 1 << 17
# part -> acoustic role used when no material set is given (copies of the catalog roles)
DEFAULT_OCCLUDER_ROLES = {
    "scene:rib": "rib",
    "scene:sternum": "bone",
    "scene:spine": "bone",
    "scene:lung_right": "lung",
    "scene:lung_left": "lung",
    "scene:liver": "liver",
}
DEFAULT_ATTENUATION_DB_CM_MHZ = {"rib": 4.0, "bone": 10.0, "lung": 8.0, "liver": 0.5}

NUM, INT, BOOL, VEC3 = "num", "int", "bool", "vec3"
SECTIONS = {
    "placement": {
        "chest_wall_gap_m": (NUM, 0.0, 0.05),
        "midline_offset_m": (NUM, -0.2, 0.2),
        "ap_depth_m": (NUM, 0.1, 0.5),
        "half_width_m": (NUM, 0.1, 0.4),
        "half_length_m": (NUM, 0.1, 0.8),
        "corner_radius_m": (NUM, 0.005, 0.15),
    },
    "wall": {
        "skin_m": (NUM, 0.0005, 0.01),
        "fat_m": (NUM, 0.001, 0.08),
        "muscle_m": (NUM, 0.002, 0.06),
    },
    "ribs": {
        "count": (INT, 1, 12),
        "pitch_m": (NUM, 0.01, 0.06),
        "radius_m": (NUM, 0.002, 0.015),
        "centre_c_m": (NUM, -0.3, 0.3),
        "x_start_m": (NUM, -0.3, 0.3),
        "x_end_m": (NUM, -0.3, 0.3),
        "axis_depth_m": (NUM, 0.0, 0.05),
    },
    "sternum": {
        "half_width_m": (NUM, 0.005, 0.05),
        "half_length_m": (NUM, 0.02, 0.2),
        "half_thickness_m": (NUM, 0.002, 0.02),
        "centre_c_m": (NUM, -0.3, 0.3),
        "axis_depth_m": (NUM, 0.0, 0.05),
    },
    "spine": {
        "radius_m": (NUM, 0.01, 0.05),
        "offset_from_back_m": (NUM, 0.02, 0.2),
    },
    "lungs": {
        "centre_offset_m": (NUM, 0.02, 0.2),
        "semi_axes_m": (VEC3, 0.01, 0.4),
        "centre_c_m": (NUM, -0.3, 0.3),
        "centre_depth_m": (NUM, 0.0, 0.3),
        "pleural_gap_m": (NUM, 0.0, 0.02),
    },
    "liver": {
        "centre_offset_m": (NUM, 0.0, 0.2),
        "semi_axes_m": (VEC3, 0.01, 0.4),
        "centre_c_m": (NUM, -0.4, 0.3),
        "centre_depth_m": (NUM, 0.0, 0.3),
    },
    "exclusion": {
        "margin_m": (NUM, 0.001, 0.05),
        "field_spacing_m": (NUM, 0.0005, 0.006),
    },
    "respiration": {
        "enabled": (BOOL,),
        "frequency_hz": (NUM, 0.01, 2.0),
        "phase_rad": (NUM, -7.0, 7.0),
        "translation_m": (VEC3, -0.05, 0.05),
        "rotation_rad": (NUM, 0.0, 0.2),
        "pivot_m": (VEC3, -0.5, 0.5),
    },
    "ultrasound": {
        "region_radius_m": (NUM, 0.02, 0.4),
        "density_fraction": (NUM, 1e-4, 1.0),
        "max_points": (INT, 1000, 50_000_000),
        "heart_clearance_m": (NUM, 0.0, 0.05),
        "surface_segments": (INT, 6, 64),
    },
}


def default_thorax_config_path(name="scene_thorax_default.json"):
    return Path(__file__).parent / "configs" / name


def _check(section, key, rule, value):
    kind = rule[0]
    where = f"{section}.{key}"
    if kind == BOOL:
        if not isinstance(value, bool):
            raise ValueError(f"{where}: boolean required")
        return value

    def number(x, label):
        if isinstance(x, bool) or not isinstance(x, int | float) or not math.isfinite(x):
            raise ValueError(f"{label}: finite number required")
        if not rule[1] <= x <= rule[2]:
            raise ValueError(f"{label}: value {x} outside [{rule[1]}, {rule[2]}]")
        return x

    if kind == INT:
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: integer required")
        return int(number(value, where))
    if kind == VEC3:
        if not isinstance(value, list | tuple) or len(value) != 3:
            raise ValueError(f"{where}: three numbers required")
        return tuple(float(number(x, where)) for x in value)
    return float(number(value, where))


def host_positions(positions):
    """(N, 3) float64 array of mesh positions from an array or a tensor (explicit host read)."""
    if torch.is_tensor(positions):
        positions = positions.detach().cpu().numpy()
    return np.array(positions, dtype=np.float64)


def _tensor(array, device, dtype=torch.float64):
    return torch.as_tensor(np.asarray(array, dtype=np.float64), device=device).to(dtype)


class ThoraxScatterers(LayerScatterers):
    """``LayerScatterers`` with the thinning applied (documented in the layer metadata)."""


def build_scene(*args, **kwargs):
    raise ValueError("Analytic thorax scenes are retired; use the prepared fitted anatomy")


__all__ = ["build_scene", "default_thorax_config_path"]
