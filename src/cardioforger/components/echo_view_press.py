"""The probe pressed into the chest: a smooth deformation of the scene around the probe, not a
virtual column.

A view's pose rule (``echo_view_planes``) asks for a press ``d``: the apical probe moved inward
along its beam until the fan tip lies ``FAN_TIP_ABOVE_APEX_M`` above the epicardial apex
(``probe_shift_mm``), the parasternal and subcostal probes pressed into the intercostal space and
the soft abdomen (``probe_pressed_in_mm``). ``press_pose`` turns that request into a deformation
of the scene and a probe on the deformed skin:

- every non-cardiac tissue of the chest (skin, fat, muscle, cartilage, lung, liver, organs) moves
  along the beam ``b`` by ``u(x) = d g(x) b`` with ``g(x) = exp(-|x - s|^2 / (2 SIGMA_M^2))``
  about the skin point ``s`` (the anatomical contact point: the requested probe origin minus
  ``d b``);
- the heart, its sac, fat, coronary and vessel tubes and the great vessels stay where they are
  (no beat is rerun); a chest point whose pre-image lies in the chest's own fitted heart keeps the
  painted label (the pressed tissue stops at the pericardium);
- the skeleton (rib, sternum, spine, cartilage of the bone classes) is fixed; soft tissue flows
  around it (a chest point whose pre-image is bone becomes chest-wall muscle);
- the press stops ``RESIDUAL_M`` short of the first solid organ (liver, heart) on the beam from
  the skin: only the compressible wall gives way and the lung slides aside, so the subcostal liver
  stays in the near field;
- the probe face rests on the deformed skin: the requested origin moves back by the applied press's
  shortfall and forward over any air gap left at the face (``skin_gap``).

The labels of the plane are those of the deformed scene (``deform_labels``): the painted plane at a
chest pixel ``y`` is replaced by the chest class at its pre-image ``x`` (``x = y - u(x)``, five
fixed-point steps). The deformation is the same function of the pose for every view (no view name
is read), so a pose sweep presses wherever its probe is.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from cardioforger.components import echo_view_planes as ev

SIGMA_M = 0.20
"""Width of the press field about the skin point: the chest wall moves almost rigidly under the
probe, the field fades over the thorax."""
RESIDUAL_M = 0.010
"""Wall left between the probe face and the first solid organ on the beam."""
FIXED_POINT_STEPS = 5
GAP_STEP_M = 0.0005
GAP_MAX_M = 0.015
FIXED_NAMES = ("Heart (fitted)", "Aorta", "Pulmonary", "vena cava", "Carotid")
"""Chest parts that stay with the heart (the great vessels and the chest's own fitted heart)."""
SKELETON_ROLES = ("bone_effective", "bone_cortex", "bone_marrow", "marrow_fatty",
                  "marrow_water_rich", "rib", "bone")  # fmt: skip
SOLID_ROLES = ("liver", "myocardium", "blood", "pericardial_surface", "serous_fluid")
CHEST_SCENE_NAMES = ("scene:skin", "scene:rib", "scene:sternum", "scene:spine", "scene:liver",
                     "scene:lung_right", "scene:subcutaneous_fat", "scene:air")  # fmt: skip


@dataclass(frozen=True)
class TissuePress:
    """The deformation of one view: ``depth_m`` applied along ``axis`` about ``skin``."""

    depth_m: float
    skin: np.ndarray
    axis: np.ndarray

    def preimage(self, points):
        """Scene points ``x`` (N, 3) that the press carries to ``points``."""
        y = np.asarray(points, float)
        x = y.copy()
        for _ in range(FIXED_POINT_STEPS):
            g = np.exp(-((x - self.skin) ** 2).sum(-1) / (2 * SIGMA_M**2))
            x = y - self.depth_m * g[..., None] * self.axis
        return x

    def to_dict(self):
        return {
            "depth_mm": round(1000 * self.depth_m, 2),
            "skin_mm": (1000 * np.asarray(self.skin)).round(2).tolist(),
            "axis": np.asarray(self.axis).round(5).tolist(),
            "sigma_mm": 1000 * SIGMA_M,
        }


def _ids(parts, keep):
    return np.array(
        sorted(int(k) for k, row in parts.items() if keep(row["name"], row["role"] or "")),
        np.int64,
    )


def part_sets(parts):
    """``(movable, skeleton, fitted_heart, solid, air, wall_muscle)`` part ids of ``parts``."""

    def chest(name, role):
        inside = name.startswith(("scene:fitted_chest:", "scene:chest_interior:"))
        return (inside or name in CHEST_SCENE_NAMES) and not any(w in name for w in FIXED_NAMES)

    movable = np.append(_ids(parts, chest), ev.OUTSIDE)
    skeleton = _ids(
        parts, lambda n, r: r in SKELETON_ROLES or n in ("scene:sternum", "scene:spine")
    )
    heart = _ids(parts, lambda n, r: "Heart (fitted)" in n)
    solid = _ids(parts, lambda n, r: r in SOLID_ROLES or n == "scene:epicardial_fat")
    air = _ids(parts, lambda n, r: r == "air")
    muscle = _ids(parts, lambda n, r: n == "scene:fitted_chest:Muscle (other)")
    if len(muscle) != 1:
        raise ValueError(f"the chest has {len(muscle)} 'Muscle (other)' parts, expected one")
    return movable, skeleton, heart, solid, air, int(muscle[0])


def requested_press_m(info):
    """The press the pose rule asks for (metres): the apical shift or the pressed-in depth."""
    return (info.get("probe_shift_mm") or info.get("probe_pressed_in_mm") or 0.0) / 1000


def press_limit(query, skin, axis, depth_m, solid):
    """The press, stopped ``RESIDUAL_M`` short of the first solid organ on the beam."""
    steps = np.arange(0.0, depth_m + RESIDUAL_M + 0.002, 0.001)
    hit = np.nonzero(np.isin(query.ids(0, skin + steps[:, None] * axis), solid))[0]
    if not len(hit):
        return depth_m
    return float(max(0.0, min(depth_m, steps[hit[0]] - RESIDUAL_M)))


def skin_gap(query, press, origin, air):
    """Depth along the beam from ``origin`` to the first body tissue of the deformed chest."""
    for k in range(round(GAP_MAX_M / GAP_STEP_M) + 1):
        y = origin + GAP_STEP_M * k * press.axis
        code = int(query.chest_ids(press.preimage(y[None]))[0])
        if code >= 0 and code not in air:
            return GAP_STEP_M * k
    return 0.0


def press_pose(query, probe, info):
    """``(probe, press or None)``: the probe on the deformed skin and the press of the view;
    ``info`` gains the press record. No press is asked: the probe is returned unchanged."""
    asked = requested_press_m(info)
    if asked <= 0:
        return probe, None
    _, _, _, solid, air, _ = part_sets(query.parts)
    axis = np.asarray(probe.axis, float)
    skin = np.asarray(probe.origin, float) - asked * axis
    depth = press_limit(query, skin, axis, asked, solid)
    press = TissuePress(depth, skin, axis)
    origin = skin + depth * axis
    gap = skin_gap(query, press, origin, air) if depth > 0 else 0.0
    info["tissue_press"] = {
        **press.to_dict(),
        "asked_mm": round(1000 * asked, 1),
        "probe_face_gap_closed_mm": round(1000 * gap, 1),
    }
    return replace(probe, origin=origin + gap * axis), (press if depth > 0 else None)


def deform_labels(query, labels, x0, z0, spacing, probes, press):
    """The painted plane ``labels`` (T, nx, nz) in the deformed scene (in place)."""
    movable, skeleton, heart, _, _, muscle = part_sets(query.parts)
    nx, nz = labels.shape[1:]
    xs = x0 + (np.arange(nx) + 0.5) * spacing
    zs = z0 + (np.arange(nz) + 0.5) * spacing
    for t, p in enumerate(probes):
        y = (p.origin + xs[:, None, None] * p.lateral + zs[None, :, None] * p.axis).reshape(-1, 3)
        flat = labels[t].reshape(-1)
        moved = np.isin(flat, movable) & ~np.isin(flat, skeleton)
        new = query.chest_ids(press.preimage(y[moved])).astype(np.int64)
        new = np.where(new < 0, ev.OUTSIDE, new)
        new = np.where(np.isin(new, heart), flat[moved], new)
        new = np.where(np.isin(new, skeleton), muscle, new)
        flat[moved] = new.astype(labels.dtype)
        labels[t] = flat.reshape(nx, nz)
    return labels
