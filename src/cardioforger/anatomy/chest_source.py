"""What a chest takes from the old v1 prepared model, for a chest built from its CT alone.

The field, asset and overlay stages used the v1 model of the chest for its voxel lattice and box
(``grid``), its class table, the code-to-part tables of the chest label volume, the nominal
placement of the reference heart and, for ultrasound only, the review of the v1 ``us`` map and the
named probe windows. For a chest built without it:

* the lattice is that of the default chest (``LATTICE``: 0.99531 mm, the origin of its voxel 0);
  the box is the CT crop with ``AIR_MARGIN_MM`` of air on each side in x and z (the v1 box padded
  the crop by 52 to 71 mm there) and on each y face that the body does not reach
  (``face_margins``: air around the patient; a y face that the body reaches gets none and stays a
  recorded limit of the chest); the field builder widens it to the whole crop as before
  (``chest_field_build.grid_covering``);
* the class table, the code-to-part and code-to-name tables and the 106 chest names are
  ``configs/chest_class_table.json``;
* the nominal placement is a translation to the center of the chest's own CT heart (no
  orientation): a heart is placed by ``fit-anatomy --initial-pose landmarks``, and the box of the
  scanner region is stated around the same center;
* no ``us`` map preparation, no review records and no probe windows: the asset is marked
  ``us_qualified: false`` and ``fit-anatomy`` fits ``ct_mr`` only.
"""

import json
from pathlib import Path

import numpy as np

CLASS_TABLE = Path(__file__).with_name("configs") / "chest_class_table.json"
LATTICE = {
    "spacing_mm": 0.995312511920929,
    "origin_mm": [-304.6222734451294, -42.04414165019989, 198.30702435970306],
}
"""Voxel lattice of the default chest (``anatomy-v2-cover``): that of every chest built
without a v1 model."""
AIR_MARGIN_MM = 75.0
"""Air around the CT crop in x and z (the default chest has 52 to 71 mm) and on a y face that the
body does not reach."""
CT_SPACING_MM = 1.5
PLACEMENT_RULE = (
    "translation to the centre of the chest's CT heart (CADS group 553), native metres to "
    "millimetres, no orientation: the pose search starts from landmark_placement "
    "(fit-anatomy --initial-pose landmarks)"
)


def load_table():
    """The class table document (classes, label_parts, label_names, chest_names)."""
    return json.loads(CLASS_TABLE.read_text())


BODY_REACH_MIN_CM2 = 5.0
"""Tissue area on a face of the CT crop (cm2) from which the body reaches it (a cut through it);
less is the tip of a convex surface touching the crop's plane (the air beyond is air around the
patient). Set on six chests, 7 December 2026: touching tips 0.02 to 1.7 cm2 (s0884 anterior one
voxel), cut faces 47 to 900 cm2."""


def face_tissue_areas(parts, body, spacing_mm=CT_SPACING_MM):
    """Area (cm2) of the tissue (the body mask or any CADS label) in the layer of each CT-crop face:
    ``{"x-": cm2, "x+": ..., "y-": ..., ...}`` for the arrays of the thorax input (x, y, z)."""
    volumes = [np.asarray(body, bool)] + [np.asarray(v) > 0 for v in parts.values()]
    out = {}
    for axis, name in enumerate("xyz"):
        for side, index in (("-", 0), ("+", -1)):
            layer = np.zeros(np.take(volumes[0], index, axis=axis).shape, bool)
            for v in volumes:
                layer |= np.take(v, index, axis=axis)
            out[name + side] = float(layer.sum()) * spacing_mm**2 / 100.0
    return out


def body_reaches_faces(parts, body, spacing_mm=CT_SPACING_MM):
    """Whether the body reaches each face of the CT crop (``face_tissue_areas`` of at least
    ``BODY_REACH_MIN_CM2``): ``{"x-": bool, ...}``."""
    return {
        face: area >= BODY_REACH_MIN_CM2
        for face, area in face_tissue_areas(parts, body, spacing_mm).items()
    }


def face_margins(parts, body, margin_mm=AIR_MARGIN_MM):
    """``(x_low, x_high, y_low, y_high, z_low, z_high)``: ``margin_mm`` of air in x and z as the
    default chest has it, and on a y face that no tissue reaches (air around the patient); a y face
    that the body reaches gets none. Returns the margins and the faces the body reaches."""
    reaches = body_reaches_faces(parts, body)
    y_low = 0.0 if reaches["y-"] else margin_mm
    y_high = 0.0 if reaches["y+"] else margin_mm
    return (margin_mm, margin_mm, y_low, y_high, margin_mm, margin_mm), reaches


def frame_grid(affine, ct_shape, margin_mm=AIR_MARGIN_MM):
    """The grid dict standing in for the v1 model's (default lattice, CT crop and air).

    ``margin_mm``: one value (air each side in x and z), ``(x_low, x_high, z_low, z_high)`` or
    ``(x_low, x_high, y_low, y_high, z_low, z_high)``."""
    spacing = float(LATTICE["spacing_mm"])
    lattice = np.asarray(LATTICE["origin_mm"], float)
    ct_lo = np.asarray(affine)[:3, 3].astype(float) - 0.5 * CT_SPACING_MM
    ct_hi = ct_lo + np.asarray(ct_shape, float) * CT_SPACING_MM
    m = np.asarray(margin_mm, float)
    if m.size <= 4:
        m = np.broadcast_to(m, (4,))
        m = np.array([m[0], m[1], 0.0, 0.0, m[2], m[3]])
    pad_lo, pad_hi = np.array([m[0], m[2], m[4]]), np.array([m[1], m[3], m[5]])
    first = np.ceil((ct_lo - pad_lo - lattice + 0.5 * spacing) / spacing - 1e-6).astype(int)
    last = np.floor((ct_hi + pad_hi - lattice - 0.5 * spacing) / spacing + 1e-6).astype(int)
    return {
        "shape": [int(n) for n in last - first + 1],
        "spacing_mm": spacing,
        "origin_mm": (lattice + first * spacing).tolist(),
        "order": "C; z fastest",
    }
