"""Named per-view and per-chest checks of a heart placed in a prepared chest.

``view_outside_ct``: the view's plane and the faces of its slab against the box of the CT the chest was built from. The chest
model ends at the CT's faces (padding air beyond), so a plane that leaves the box shows black air where the patient continues:
a view with more than ``OUTSIDE_CT_LIMIT`` of its pixels outside is ``outside_ct`` for that chest and is not rendered for
publication (the chest stays usable for its other views). Basis: two measured chests, s0011 (A4C 0.0, A2C 0.0073) and
s0076 (A4C 0.0, A2C 0.138); the limit sits in the gap.

``heart_fills_its_footprint``: the part of the chest's own heart (CT envelope) that the simulated heart does not cover is filled by
the field's footprint prior (class 108 mediastinal fat and lung): when that leftover exceeds ``FOOTPRINT_LEFTOVER_LIMIT`` of the
footprint, the simulated heart is too small for the chest and the chest-scale rule applies. Basis: s0011 0.25, s0076 0.465; the
limit sits in the gap, nearer s0011's value.
"""

import numpy as np

from cardioforger.anatomy.chest_source import BODY_REACH_MIN_CM2

# Both limits are set between two chests (6 December 2026), not measured thresholds; to be revisited at ten chests.
OUTSIDE_CT_LIMIT = 0.02
FOOTPRINT_LEFTOVER_LIMIT = 0.35


FACES = ("x-", "x+", "y-", "y+", "z-", "z+")
FACE_WORDS = {  # the chest frame is RAS: x towards the patient's right, y anterior, z superior
    "x-": "left",
    "x+": "right",
    "y-": "posterior",
    "y+": "anterior",
    "z-": "lower",
    "z+": "upper",
}


def face_shares(points_mm, box_mm):
    """Share of ``points_mm`` (n, 3) beyond each face of ``box_mm`` ([low, high] in mm) and beyond any face (``union``)."""
    points = np.asarray(points_mm, float).reshape(-1, 3)
    low, high = (np.asarray(b, float) for b in box_mm)
    below, above = points < low, points > high
    per_face = {
        f"{axis}{side}": round(float((below if side == "-" else above)[:, k].mean()), 5)
        for k, axis in enumerate("xyz")
        for side in "-+"
    }
    return {
        "n": len(points),
        "union": round(float((below | above).any(1).mean()), 5) if len(points) else 0.0,
        "per_face": per_face,
    }


def body_at_ct_faces(field, box_mm):
    """Per face of the CT box, the layer of the chest field just inside it: its area and the area that is not air (cm2) and
    ``reaches`` (any tissue). ``field``: ``chest_field.ChestField``; air is class code 0."""
    from cardioforger.anatomy.chest_field import UNKNOWN

    low, high = (np.asarray(b, float) for b in box_mm)
    table = np.append(field.codes, np.uint16(UNKNOWN))
    out = {}
    for axis, name in enumerate("xyz"):
        for side, edge in (("-", low[axis]), ("+", high[axis])):
            if side == "-":
                i = int(np.ceil((edge - field.origin_mm[axis]) / field.spacing_mm))
            else:
                i = int(np.floor((edge - field.origin_mm[axis]) / field.spacing_mm)) - 1
            i = int(np.clip(i, 0, field.shape[axis] - 1))
            index = np.take(field.class_index[..., 0], i, axis=axis)
            weight = np.take(field.weight[..., 0], i, axis=axis)
            code = table[np.where(weight > 0, index, len(field.codes))]
            inside, body = code != UNKNOWN, (code != UNKNOWN) & (code != 0)
            cm2 = field.spacing_mm**2 / 100.0
            out[name + side] = {
                "face_area_cm2": round(float(inside.sum() * cm2), 1),
                "body_area_cm2": round(float(body.sum() * cm2), 1),
                "reaches": bool(body.sum() * cm2 >= BODY_REACH_MIN_CM2),
            }
    return out


def beyond_ct_faces(fov_points_mm, strip_points_mm, box_mm, body):
    """The record of one view: ``fov`` and each ``strips`` entry as ``face_shares``, ``body`` as ``body_at_ct_faces``, and
    ``beyond_body_reached_faces`` (the shares of the field of view and of each strip on the faces that tissue reaches, where
    the model has air and the body ends in the image) next to ``outside_ct`` (the flag of ``view_outside_ct``)."""
    fov = face_shares(fov_points_mm, box_mm)
    strips = [face_shares(points, box_mm) for points in strip_points_mm]
    reached = {f: v["reaches"] for f, v in body.items()}
    return {
        "ct_box_mm": [list(map(float, b)) for b in box_mm],
        "fov": fov,
        "strips": strips,
        "body_at_faces": body,
        "beyond_body_reached_faces": {
            "fov": {f: s for f, s in fov["per_face"].items() if reached.get(f) and s > 0},
            "strips": [
                {f: s for f, s in row["per_face"].items() if reached.get(f) and s > 0}
                for row in strips
            ],
        },
        "outside_ct": "outside_ct" if fov["union"] > OUTSIDE_CT_LIMIT else "inside_ct",
    }


def view_outside_ct(points_mm, ct_crop_box_mm, limit=OUTSIDE_CT_LIMIT):
    """Fraction of ``points_mm`` (n, 3; the plane's pixel centers and the slab faces in the chest frame) outside the CT crop box."""
    points = np.asarray(points_mm, float).reshape(-1, 3)
    box = np.asarray(ct_crop_box_mm, float)
    inside = ((points >= box[0]) & (points <= box[1])).all(axis=1)
    fraction = float(1.0 - inside.mean()) if len(points) else 0.0
    return {
        "fraction_outside_ct_crop": fraction,
        "limit": float(limit),
        "verdict": "outside_ct" if fraction > limit else "inside_ct",
    }


def heart_fills_its_footprint(footprint, simulated, voxel_ml, limit=FOOTPRINT_LEFTOVER_LIMIT):
    """The footprint of the chest's own heart (bool volume), the voxels of the simulated heart and its layers (bool volume on
    the same grid), the voxel volume (mL): the leftover and its share of the footprint, with the verdict."""
    footprint, simulated = np.asarray(footprint, bool), np.asarray(simulated, bool)
    total = float(footprint.sum() * voxel_ml)
    leftover = float((footprint & ~simulated).sum() * voxel_ml)
    ratio = leftover / total if total else 0.0
    return {
        "footprint_ml": total,
        "leftover_ml": leftover,
        "leftover_fraction": ratio,
        "limit": float(limit),
        "verdict": "heart_fills_its_footprint" if ratio <= limit else "footprint_leftover",
    }
