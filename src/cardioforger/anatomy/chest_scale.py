"""Chest similarity scale: a bigger or smaller patient around an unscaled simulated heart.

The simulated heart is never scaled. The prepared chest of an asset is scaled once, as a similarity
about a declared center, by a factor ``s`` in ``[CHEST_SCALE_MIN, CHEST_SCALE_MAX]``::

    point        x' = c + s (x - c)       (millimetres, scene frame)
    length       l' = s l                 (distance values, spacings, radii, thicknesses)
    volume       v' = s^3 v               (mL)
    unchanged    voxel indices, class codes, unit directions, angles, flags

Because a scaled regular grid is a regular grid, no array is resampled: grid origins and spacings
change, distance values are multiplied by ``s`` and the voxel arrays are shared with the unscaled
asset. Everything downstream (pose, push, accommodation, tubes, pericardium, bake) then sees an
ordinary chest in physical millimetres, and so does every consumer of the stored model.

Every array of every file of an asset has a stated rule here. An array or file without one is
refused by name: the scaling of unknown data is unknown, never "unchanged".

Heart-side constants and algorithm tolerances stay physical: they are not part of the chest. Known
consequence: a chest scaled by ``1/h`` around the unscaled heart equals the heart scaled by ``h``
in the unscaled chest only up to these constants (``NON_EQUIVALENCES``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

CHEST_SCALE_MIN = 0.80
CHEST_SCALE_MAX = 1.20
FORMAT = "chest-similarity-v1"
CENTRE_RULE = "mean of the four CT-heart chamber centroids (LV, RV, LA, RA) of landmarks.json"
AUTO_RULE = (
    "RMS spread of the simulated heart's four chamber centroids at the fit frame over the RMS "
    "spread of the CT heart's (landmarks.json); the estimate is clamped to the bounds and both "
    "values are recorded"
)
CHAMBERS = ("LV", "RV", "LA", "RA")

NON_EQUIVALENCES = (
    "physical constants are not scaled with the chest: bone clearance 0.7 mm, Gaussian push "
    "amplitude/step/sigma (30/1/150 mm), pose bounds, pericardial sac 0.9 mm, fluid film, vein "
    "wall 0.9 mm, aortic collar 25 mm, fat envelope closing 6 mm, tube ostial radii (heart "
    "openings), the heart-side scan region and material properties; a heart scaled by h in the "
    "unscaled chest and the unscaled heart in a chest scaled by 1/h therefore agree only up to "
    "these constants",
    "the compatibility volumes keep the asset's grid shape, so their voxel is s times the asset's "
    "(scanners query the continuous scene)",
    "the chest field's baked smoothing length and the CT segmentation resolution scale with the "
    "chest",
)


class ChestScaleOutOfBounds(ValueError):
    """A given chest scale outside the declared range."""


def check_chest_scale(scale):
    """The given scale as a float; refused by name when not finite or outside the bounds."""
    s = float(scale)
    if not math.isfinite(s) or not CHEST_SCALE_MIN <= s <= CHEST_SCALE_MAX:
        raise ChestScaleOutOfBounds(
            f"chest scale {scale!r} is outside the allowed range "
            f"[{CHEST_SCALE_MIN}, {CHEST_SCALE_MAX}]"
        )
    return s


def clamp_chest_scale(estimate):
    """``(used, clamped)``: the estimate limited to the bounds."""
    e = float(estimate)
    if not math.isfinite(e):
        raise ValueError(f"the chest scale estimate is not finite: {estimate!r}")
    used = min(max(e, CHEST_SCALE_MIN), CHEST_SCALE_MAX)
    return used, used != e


@dataclass(frozen=True)
class Similarity:
    """``x' = c + s (x - c)`` and the scaling of lengths and volumes that goes with it."""

    scale: float
    centre_mm: tuple
    rule: dict | None = None

    def __post_init__(self):
        object.__setattr__(self, "scale", check_chest_scale(self.scale))
        object.__setattr__(self, "centre_mm", tuple(float(x) for x in self.centre_mm))
        if len(self.centre_mm) != 3:
            raise ValueError("the similarity centre is a three-vector")

    def point(self, x):
        x = np.asarray(x)
        c = np.asarray(self.centre_mm)
        return (c + self.scale * (x.astype(np.float64) - c)).astype(
            x.dtype if x.dtype.kind == "f" else np.float64
        )

    def inverse_point(self, x):
        c = np.asarray(self.centre_mm)
        return c + (np.asarray(x, np.float64) - c) / self.scale

    def length(self, v):
        v = np.asarray(v)
        if v.dtype == np.float16:  # torch converts half precision about 100 times faster than numpy
            import torch

            scaled = torch.from_numpy(np.array(v)).float().mul_(self.scale)
            return scaled.half().numpy()
        return (v * self.scale).astype(v.dtype if v.dtype.kind == "f" else np.float64)

    def volume(self, v):
        return np.asarray(v) * self.scale**3

    def record(self):
        doc = {
            "format": FORMAT,
            "scale": self.scale,
            "centre_mm": list(self.centre_mm),
            "centre_rule": CENTRE_RULE,
            "bounds": [CHEST_SCALE_MIN, CHEST_SCALE_MAX],
            "equation": "x' = c + s (x - c); lengths x s; volumes x s^3; the simulated heart is "
            "unscaled",
            "non_equivalences": list(NON_EQUIVALENCES),
        }
        if self.rule is not None:
            doc["rule"] = self.rule
        return doc

    @classmethod
    def from_record(cls, record):
        if record.get("format") != FORMAT:
            raise ValueError(f"unsupported chest similarity format {record.get('format')!r}")
        return cls(record["scale"], record["centre_mm"], record.get("rule"))


def centre_from_landmarks(landmarks):
    """The similarity center of an asset: ``CENTRE_RULE`` on ``landmarks.json`` content."""
    return np.mean([landmarks["ct_heart"][n]["centroid_mm"] for n in CHAMBERS], axis=0)


def rms_spread(points):
    p = np.asarray(points, float)
    return float(np.sqrt(((p - p.mean(0)) ** 2).sum(1).mean()))


def estimate_chest_scale(heart_centroids_mm, landmarks):
    """Raw size-match estimate: RMS centroid spread of the simulated heart over the CT heart's.

    Also the Umeyama scale of the CT centroids onto the heart's (rotation free), recorded beside it
    for reference only."""
    x = np.asarray([heart_centroids_mm[n] for n in CHAMBERS], float)
    y = np.asarray([landmarks["ct_heart"][n]["centroid_mm"] for n in CHAMBERS], float)
    estimate = rms_spread(x) / rms_spread(y)
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, sv, vt = np.linalg.svd(yc.T @ xc)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    umeyama = float((sv * np.array([1.0, 1.0, d])).sum() / (yc**2).sum())
    return estimate, {
        "heart_spread_mm": rms_spread(x),
        "ct_heart_spread_mm": rms_spread(y),
        "umeyama_scale": umeyama,
    }


def auto_similarity(heart_centroids_mm, landmarks):
    """The similarity of ``--chest-scale auto``: size-match estimate, clamped, both recorded."""
    estimate, detail = estimate_chest_scale(heart_centroids_mm, landmarks)
    used, clamped = clamp_chest_scale(estimate)
    rule = {
        "kind": "auto",
        "rule": AUTO_RULE,
        "raw_estimate": estimate,
        "used": used,
        "clamped": clamped,
        **detail,
    }
    return Similarity(used, centre_from_landmarks(landmarks), rule)


def given_similarity(scale, landmarks):
    s = check_chest_scale(scale)
    return Similarity(s, centre_from_landmarks(landmarks), {"kind": "given", "used": s})


# ---------------------------------------------------------------------------- the registry
POINT, LENGTH, VOLUME, SAME = "point", "length", "volume", "same"

NPZ_RULES = {
    "obstacles.npz": {
        "origin_mm": POINT,
        "spacing_mm": LENGTH,
        "bone_sdf_mm": LENGTH,
        "fixed_sdf_mm": LENGTH,
        "obstacle_sdf_mm": LENGTH,
        "yielding_sdf_mm": LENGTH,
    },
    "ct_heart.npz": {"sdf_mm": LENGTH, "origin_mm": POINT, "spacing_mm": LENGTH},
    "us_prep.npz": {
        "bone_codes": SAME,
        "bone_roots_mm": POINT,
        "bone_offsets": SAME,
        "bone_points_mm": POINT,
        "bone_covered": SAME,
        "interface_points_mm": POINT,
        "guard_points_mm": POINT,
        "coverage_margin_mm": LENGTH,
        "source_crop_lo": SAME,
        "source_crop_shape": SAME,
        "air_distance_mm": LENGTH,
        "air_depth_q": SAME,  # uint8 steps; the step length is carried as air_depth_step_mm
        "surface_sdf_mm": LENGTH,
        "helper_codes": SAME,
        "stride": SAME,
        "lung_codes": SAME,
        "wall_codes": SAME,
    },
}
PATIENT_RULES = {
    **{
        k: LENGTH
        for k in (
            "heart_env",
            "LA",
            "LV",
            "RA",
            "RV",
            "protected",
            "airway",
            "oesophagus",
            "rigid_distance",
            "yielding_distance",
            "ct_heart_sdf",
            "aortic_station",
            "pulmonary_station",
        )
    },
    "aortic_lumen": SAME,
    "pulmonary_lumen": SAME,
}
PATIENT_JSON_POINTS = ("crop_origin_mm", "rigid_origin_mm", "ct_heart_origin_mm")
PATIENT_JSON_LENGTHS = ("spacing_mm", "rigid_spacing_mm", "ct_heart_spacing_mm")
PATIENT_JSON_SAME = ("shape", "total_directory")
PATIENT_PORT_POINTS = ("position_mm",)
PATIENT_PORT_LENGTHS = ("station_mm", "radius_mm")
PATIENT_PORT_SAME = ("node", "axis", "tangent", "vessel")


def _apply(rule, similarity, value):
    if rule == POINT:
        return similarity.point(value)
    if rule == LENGTH:
        return similarity.length(value)
    if rule == VOLUME:
        return similarity.volume(value)
    return value


def scale_arrays(name, arrays, similarity, rules):
    """The arrays of file ``name`` under ``similarity``; refuses an array without a rule."""
    unknown = sorted(set(arrays) - set(rules))
    if unknown:
        raise ValueError(
            f"chest scale: {name} has arrays without a scaling rule: {unknown}; add them to "
            "chest_scale.NPZ_RULES before scaling this chest"
        )
    return {k: _apply(rules[k], similarity, v) for k, v in arrays.items()}


def scale_npz(name, arrays, similarity):
    """An asset npz file under the similarity; ``us_prep.npz`` also gets the scaled depth step."""
    if name not in NPZ_RULES:
        raise ValueError(f"chest scale: no scaling rule for {name}")
    out = scale_arrays(name, arrays, similarity, NPZ_RULES[name])
    if name == "us_prep.npz":
        from cardioforger.anatomy.chest_asset import AIR_DEPTH_STEP_MM

        out["air_depth_step_mm"] = np.float64(AIR_DEPTH_STEP_MM * similarity.scale)
    return out


def scale_patient(meta, arrays, similarity):
    """``patient.json`` content and ``patient.npz`` arrays under the similarity."""
    known = set(PATIENT_JSON_POINTS + PATIENT_JSON_LENGTHS + PATIENT_JSON_SAME) | {"ports"}
    unknown = sorted(set(meta) - known)
    if unknown:
        raise ValueError(f"chest scale: patient.json has fields without a rule: {unknown}")
    out = dict(meta)
    for k in PATIENT_JSON_POINTS:
        out[k] = similarity.point(np.asarray(meta[k], float)).tolist()
    for k in PATIENT_JSON_LENGTHS:
        out[k] = float(meta[k]) * similarity.scale
    ports = {}
    for name, port in meta["ports"].items():
        known_port = set(PATIENT_PORT_POINTS + PATIENT_PORT_LENGTHS + PATIENT_PORT_SAME)
        unknown = sorted(set(port) - known_port)
        if unknown:
            raise ValueError(
                f"chest scale: patient port {name} has fields without a rule: {unknown}"
            )
        new = dict(port)
        for k in PATIENT_PORT_POINTS:
            new[k] = similarity.point(np.asarray(port[k], float)).tolist()
        for k in PATIENT_PORT_LENGTHS:
            new[k] = (np.asarray(port[k], float) * similarity.scale).tolist()
        ports[name] = new
    out["ports"] = ports
    return out, scale_arrays("patient.npz", arrays, similarity, PATIENT_RULES)


def scale_landmarks(doc, similarity):
    out = {"ct_heart": {}}
    unknown = sorted(set(doc) - {"ct_heart"})
    if unknown:
        raise ValueError(f"chest scale: landmarks.json has fields without a rule: {unknown}")
    for name, entry in doc["ct_heart"].items():
        extra = sorted(set(entry) - {"centroid_mm", "volume_ml"})
        if extra:
            raise ValueError(f"chest scale: landmark {name} has fields without a rule: {extra}")
        out["ct_heart"][name] = {
            "centroid_mm": similarity.point(np.asarray(entry["centroid_mm"], float)).tolist(),
            "volume_ml": float(similarity.volume(entry["volume_ml"])),
        }
    return out


def scale_probe_windows(doc, similarity):
    """Window poses carried with the chest: origins are points, depths lengths; axes, laterals and
    sector angles are unchanged. The recorded shift (a v1 placement record) is not geometry."""
    extra = sorted(set(doc) - {"source", "shift", "poses"})
    if extra:
        raise ValueError(f"chest scale: probe_windows.json has fields without a rule: {extra}")
    poses = {}
    for name, pose in doc["poses"].items():
        unknown = sorted(set(pose) - {"origin", "axis", "lateral", "sector_deg", "depth_mm"})
        if unknown:
            raise ValueError(
                f"chest scale: window pose {name} has fields without a rule: {unknown}"
            )
        poses[name] = {
            **pose,
            "origin": similarity.point(np.asarray(pose["origin"], float)).tolist(),
            "depth_mm": float(pose["depth_mm"]) * similarity.scale,
        }
    return {**doc, "poses": poses}


def scale_fat_pattern(doc, similarity):
    extra = sorted(set(doc) - {"source", "total_ml", "share"})
    if extra:
        raise ValueError(f"chest scale: fat_pattern.json has fields without a rule: {extra}")
    return {**doc, "total_ml": float(similarity.volume(doc["total_ml"]))}


JSON_RULES = {
    "landmarks.json": scale_landmarks,
    "probe_windows.json": scale_probe_windows,
    "fat_pattern.json": scale_fat_pattern,
    "classes.json": lambda doc, similarity: doc,  # class table: names and colors, no geometry
    "us_map_reference.json": lambda doc, similarity: doc,  # a record of the reference model
}


def scale_json(name, doc, similarity):
    if name not in JSON_RULES:
        raise ValueError(f"chest scale: no scaling rule for {name}")
    return JSON_RULES[name](doc, similarity)


def scale_manifest(manifest, similarity):
    """Asset manifest under the similarity: grid, regions and the nominal placement of the asset's
    own heart (an affine with scale ``s``: the asset-frame map of ``from_asset_frame``)."""
    out = dict(manifest)
    grid = dict(manifest["grid"])
    grid["origin_mm"] = similarity.point(np.asarray(grid["origin_mm"], float)).tolist()
    grid["spacing_mm"] = float(grid["spacing_mm"]) * similarity.scale
    for key in ("ct_crop_box_mm", "inherited_air_padding_box_mm"):
        if key in grid:
            grid[key] = [similarity.point(np.asarray(p, float)).tolist() for p in grid[key]]
    out["grid"] = grid
    roi = dict(manifest["roi"])
    roi["origin_mm"] = similarity.point(np.asarray(roi["origin_mm"], float)).tolist()
    roi["spacing_mm"] = float(roi["spacing_mm"]) * similarity.scale
    out["roi"] = roi
    out["ct_heart_bbox_mm"] = [
        similarity.point(np.asarray(p, float)).tolist() for p in manifest["ct_heart_bbox_mm"]
    ]
    if "source_model_v1_grid" in manifest:  # a chest built from its CT alone has no v1 model
        v1 = dict(manifest["source_model_v1_grid"])
        v1["origin_mm"] = similarity.point(np.asarray(v1["origin_mm"], float)).tolist()
        v1["spacing_mm"] = float(v1["spacing_mm"]) * similarity.scale
        out["source_model_v1_grid"] = v1
    placement = dict(manifest["placement"])
    a = np.asarray(placement["matrix"], float)
    b = np.asarray(placement["offset_mm"], float)
    c = np.asarray(similarity.centre_mm)
    placement["matrix"] = (similarity.scale * a).tolist()
    placement["offset_mm"] = (c + similarity.scale * (b - c)).tolist()
    if "asset_frame" in placement:  # an asset that was already given another placement
        raise ValueError("chest scale: scale the asset before giving it another placement")
    out["placement"] = placement
    out["chest_similarity"] = similarity.record()
    return out


# ------------------------------------------------------------------ graph, bodies, field
def scale_graph(graph, similarity):
    """Vessel graph under the similarity: positions are points, radii, walls and port radii and
    anchors lengths (axes and topology unchanged)."""
    from cardioforger.anatomy.vessel_graph import Port

    ports = tuple(
        Port(p.name, p.node, p.axis, p.radius_mm * similarity.scale, p.anchor_mm * similarity.scale)
        for p in graph.ports
    )
    return graph.replace(
        position_mm=similarity.point(graph.position_mm.astype(np.float64)),
        radius_mm=graph.radius_mm.astype(np.float64) * similarity.scale,
        wall_mm=graph.wall_mm.astype(np.float64) * similarity.scale,
        ports=ports,
    )


def scale_bodies(bodies, graph, similarity):
    """Body set of the scaled ``graph``: grid origin and spacing, distance values and band scale;
    the checksum belongs to the scaled graph. The precomputed support is dropped (it depends on
    the layer's physical node spacing and is measured again)."""
    from cardioforger.anatomy.vessel_body import BodySet, VesselBody, graph_sha256

    scaled = {
        system: VesselBody(
            body.system,
            body.vessels,
            similarity.length(np.asarray(body.sdf)),
            similarity.point(body.origin_mm),
            body.spacing_mm * similarity.scale,
            body.band_mm * similarity.scale,
            body.provenance,
        )
        for system, body in bodies.bodies.items()
    }
    result = BodySet(scaled, graph_sha256(graph), bodies.provenance, {})
    result.check(graph)
    return result


def scale_field(field, similarity):
    """The chest field on the scaled grid (the class and weight arrays are shared)."""
    import dataclasses

    return dataclasses.replace(
        field,
        origin_mm=similarity.point(field.origin_mm),
        spacing_mm=float(field.spacing_mm) * similarity.scale,
        _device={},
    )
