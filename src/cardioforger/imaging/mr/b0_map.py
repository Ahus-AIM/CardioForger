"""Whole-body B0 off-resonance map: susceptibility dipole field of the prepared chest plus a shim.

The in-slab susceptibility effect of the cine protocol (``susceptibility.py``) builds its dipole
field from the 21 mm thick scan raster only, which is a thin truncated slab rather than the
patient. This module computes the field once per prepared anatomical model and position from the
complete class volume and stores it as an ordinary declared field map (``off_resonance.map_path``)
that the renderer samples; nothing about the map is computed at render time.

Physics. Volume susceptibility chi (ppm relative to tissue, per class) perturbs the main field
by the Lorentz-corrected dipole convolution ``f = gamma B0 IFFT(D FFT(chi))``,
``D(k) = 1/3 - (k.b0)^2/|k|^2`` (Salomir et al. 2003; Marques and Bowtell 2005). The main field
points along the patient's head-foot axis (the bore), which is the z axis of the fitted CT RAS
volume of the prepared position; it is recorded together with its image in native (scanner)
coordinates through the model's own pose. The exterior is air (chi_air everywhere outside the
volume): the pad of the FFT box is filled with the air value, not with tissue.

Shim. A scanner removes the low-order part of the field over an adjustment volume around the
heart before imaging. Here a polynomial of order 0 (center frequency), 1 (linear gradient
shims) or 2 (second-order shims) in the magnet axes is least-squares fitted over the declared
region (heart classes dilated by a margin, non-air non-lung voxels) and subtracted everywhere,
including its extrapolation outside the region. The field is static: it is computed from the
pinned source frame, so the cardiac motion of the heart-lung interface is not followed.

Unknown (65535) voxels of the class volume lie at the box edge outside the CT coverage and are
treated as air; their count is recorded. Classes without a susceptibility entry are tissue (0);
this includes stomach and bowel gas, for which the model has no gas class, so sub-diaphragmatic
off-resonance is absent for that reason (unknown, not zero).
"""

import json
import time
from pathlib import Path

import numpy as np
import torch

from cardioforger.anatomy import labels
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T
from cardioforger.imaging.mr.susceptibility import dipole_field_hz
from cardioforger.imaging.mr.susceptibility_roles import (
    default_protocol_role_ppm,
    interior_value_roles,
    resolve_role_ppm,
)

UNKNOWN = 65535
HEART_CLASSES = (*labels.NATIVE_MYOCARDIUM, *labels.NATIVE_CAVITIES, *labels.NATIVE_ROOT_LUMENS)
BUILDER_VERSION = 2
DEFAULT_CLASS_PPM = {68: 9.0}  # trachea lumen is air; no gas class exists for stomach or bowel
SHIM_TERMS = {
    0: ("1",),
    1: ("1", "x", "y", "z"),
    2: ("1", "x", "y", "z", "xy", "xz", "yz", "xx-yy", "2zz-xx-yy"),
}


def class_susceptibility_table(classes, role_ppm, class_ppm=None, unknown_ppm=None):
    """uint16-indexed table of chi in ppm: category (role) value, then explicit class overrides.

    ``classes`` is the model's class dictionary (code -> {category, ...}); a class whose category
    has no entry is tissue (0). ``unknown_ppm`` is the value of the 65535 coverage-hole code.
    """
    table = np.zeros(65536, np.float32)
    for code, info in classes.items():
        table[int(code)] = role_ppm.get(info.get("category"), 0.0)
    for code, value in (class_ppm or {}).items():
        table[int(code)] = value
    table[UNKNOWN] = role_ppm.get("air", 0.0) if unknown_ppm is None else unknown_ppm
    return table


class SusceptibilityOverlay:
    """A declared uint8 label crop of the class grid whose codes override the class chi.

    ``array`` is the crop, ``crop_lo`` the voxel offset of its corner in the class grid (same
    spacing and origin), ``ppm`` the declared code -> chi table (codes not listed leave the class
    value). The overlay path and the table's file are recorded by sha256 in the map record.
    """

    def __init__(self, array, crop_lo, ppm, class_family=None, value_family=None):
        self.array, self.crop_lo = array, tuple(int(v) for v in crop_lo)
        self.lut = np.full(256, np.nan, np.float32)
        for code, value in ppm.items():
            self.lut[int(code)] = value
        # Optional family rule of the scene's overlay (anatomy/chest_interior.py): an overlay value
        # applies only where the class of the voxel is of the family of that value.
        self.class_family, self.value_family = class_family, value_family

    def override(self, x0, x1, y1, z1, classes=None):
        """chi (NaN without an overlay entry) of class-grid voxels [x0,x1) x [0,y1) x [0,z1).

        ``classes`` (the class codes of the same block) is required when a family rule is set."""
        out = np.full((x1 - x0, y1, z1), np.nan, np.float32)
        ox0, oy0, oz0 = self.crop_lo
        ox, oy, oz = self.array.shape
        lo = max(x0, ox0), max(0, oy0), max(0, oz0)
        hi = min(x1, ox0 + ox), min(y1, oy0 + oy), min(z1, oz0 + oz)
        if all(h > low for h, low in zip(hi, lo, strict=True)):
            crop = np.asarray(
                self.array[
                    lo[0] - ox0 : hi[0] - ox0, lo[1] - oy0 : hi[1] - oy0, lo[2] - oz0 : hi[2] - oz0
                ]
            )
            values = self.lut[crop]
            if self.class_family is not None:
                if classes is None:
                    raise ValueError("an overlay with a family rule needs the class codes")
                base = np.asarray(classes[lo[0] - x0 : hi[0] - x0, lo[1] : hi[1], lo[2] : hi[2]])
                same = self.class_family[base] == self.value_family[crop]
                values = np.where(same, values, np.nan)
            out[lo[0] - x0 : hi[0] - x0, lo[1] : hi[1], lo[2] : hi[2]] = values
        return out


def load_overlay_spec(path):
    """(overlay, record) of a declared overlay specification file.

    The JSON names ``overlay`` (a uint8 .npy crop of the class grid), the code -> chi ``ppm``
    table, optionally ``crop_lo`` (default: from the ``manifest.json`` beside the array) and
    free-text ``provenance``/``verification`` of the values. The record keeps the sha256 of the
    specification and of the array, so the map states which declared inputs built it.
    """
    path = Path(path)
    spec = json.loads(path.read_text())
    array_path = Path(spec["overlay"])
    crop_lo = spec.get("crop_lo")
    if crop_lo is None:
        crop_lo = json.loads((array_path.parent / "manifest.json").read_text())["crop_lo"]
    array = np.load(array_path, mmap_mode="r", allow_pickle=False)
    if array.dtype != np.uint8 or array.ndim != 3:
        raise ValueError("overlay must be a 3D uint8 array")
    record = {
        "spec": str(path),
        "spec_sha256": file_sha256(path),
        "array": str(array_path),
        "array_sha256": file_sha256(array_path),
        "crop_lo": list(crop_lo),
        "shape": list(array.shape),
        "ppm": spec["ppm"],
        "provenance": spec.get("provenance"),
        "verification": spec.get("verification"),
    }
    return SusceptibilityOverlay(array, crop_lo, spec["ppm"]), record


def interior_overlay(directory, families, lung_rule, model, catalog, protocol_role_ppm=None):
    """Susceptibility overlay of the chest interior of a scene, from the scene's own declaration.

    ``(overlay, record, role_ppm)``: ``role_ppm`` is the protocol table extended by the roles of the
    declared families through the one resolver (``susceptibility_roles``); each overlay value takes
    the susceptibility of the material role of its scanner part (the anatomy ``catalog`` label),
    exactly what the per-role path assigns, and applies only where the class of the voxel is of
    the family of the value (the scene's rule). Refuses an overlay that is not on the model's grid.
    """
    from cardioforger.anatomy import chest_interior as ci

    interior = ci.ChestInterior.load(directory)
    if hasattr(model, "chest_similarity"):  # a model fitted in a scaled chest: the overlay with it
        interior = interior.with_chest_scale(model.chest_similarity())
    field_sha = None
    if hasattr(model, "chest_asset"):
        field_sha = model.chest_asset().chest_field().manifest["decoded_sha256"]
    interior.require_matches(field_sha, model.document["grid"])
    protocol_role_ppm = (
        default_protocol_role_ppm() if protocol_role_ppm is None else protocol_role_ppm
    )
    role_ppm, source = resolve_role_ppm(
        protocol_role_ppm, ci.normalized_families(families), lung_rule
    )
    values = ci.values_of_families(families)
    roles = interior_value_roles(catalog)
    ppm = {str(v): role_ppm.get(roles[v], 0.0) for v in values}
    class_family = np.zeros(65536, np.uint8)
    for code, family in ci.families(model.document["classes"]).items():
        class_family[code] = family
    value_family = np.zeros(256, np.uint8)
    for v in values:
        value_family[v] = ci.VALUES[v][1]
    overlay = SusceptibilityOverlay(
        interior.overlay,
        interior.crop_lo,
        ppm,
        class_family=class_family,
        value_family=value_family,
    )
    record = {
        "kind": "chest-interior",
        "directory": str(directory),
        "overlay_sha256": interior.identity,
        "families": list(ci.normalized_families(families)),
        "lung_chi": lung_rule,
        "ppm_by_value": ppm,
        "role_of_value": {str(v): roles[v] for v in values},
        "roles_added_to_protocol_table": source,
        "crop_lo": list(interior.crop_lo),
    }
    return overlay, record, role_ppm


def coarse_susceptibility(volume, table, factor, chunk_blocks=8, overlay=None):
    """Block-average chi over ``factor``^3 voxels without reading the volume twice.

    Returns (chi, unknown_fraction); the trailing voxels that do not fill a block are dropped.
    ``overlay`` replaces class values at valid hosts. A tuple gives overlays in priority order.
    """
    nx, ny, nz = volume.shape
    cx, cy, cz = nx // factor, ny // factor, nz // factor
    chi = np.zeros((cx, cy, cz), np.float32)
    unknown = 0
    overlays = overlay if isinstance(overlay, tuple) else (overlay,) if overlay else ()
    for start in range(0, cx, chunk_blocks):
        stop = min(start + chunk_blocks, cx)
        block = np.asarray(volume[start * factor : stop * factor, : cy * factor, : cz * factor])
        unknown += int((block == UNKNOWN).sum())
        fine = table[block]
        for layer in reversed(overlays):
            over = layer.override(
                start * factor, stop * factor, cy * factor, cz * factor, classes=block
            )
            fine = np.where(np.isnan(over), fine, over)
        chi[start:stop] = fine.reshape(stop - start, factor, cy, factor, cz, factor).mean(
            axis=(1, 3, 5), dtype=np.float32
        )
    return chi, unknown / float(cx * cy * cz * factor**3)


def body_field_hz(chi_ppm, spacing_m, field_t, b0_axis, exterior_ppm, padding_factor=2):
    """Dipole field (Hz) of a chi volume surrounded by ``exterior_ppm`` (air), via FFT.

    ``dipole_field_hz`` pads with zero; the exterior value is therefore removed before the
    transform and added back as its own uniform contribution (zero field: D(0) = 0), which is
    equivalent to a pad filled with the exterior value.
    """
    shifted = torch.as_tensor(chi_ppm, dtype=torch.float32) - exterior_ppm
    # chi - exterior is non-zero only in the body; the exterior (and the pad) contributes 0.
    field = dipole_field_hz(shifted, spacing_m, field_t, b0_axis, padding_factor)
    return field.numpy()


def shim_basis(terms, points_m):
    """Design matrix of the shim terms at points (N,3) (magnet axes, metres)."""
    x, y, z = points_m[:, 0], points_m[:, 1], points_m[:, 2]
    table = {
        "1": np.ones_like(x),
        "x": x,
        "y": y,
        "z": z,
        "xy": x * y,
        "xz": x * z,
        "yz": y * z,
        "xx-yy": x * x - y * y,
        "2zz-xx-yy": 2 * z * z - x * x - y * y,
    }
    return np.stack([table[t] for t in terms], axis=1)


def fit_shim(field_hz, points_m, order):
    """Least-squares shim polynomial over the region; returns (terms, coefficients)."""
    if order not in SHIM_TERMS:
        raise ValueError("shim order must be 0, 1 or 2")
    terms = SHIM_TERMS[order]
    basis = shim_basis(terms, points_m)
    coefficients, *_ = np.linalg.lstsq(basis, field_hz.astype(np.float64), rcond=None)
    return terms, coefficients


def apply_shim(field_hz, grid_points_m, terms, coefficients):
    """Subtract the polynomial from a field sampled at the same (N,3) points."""
    return field_hz - shim_basis(terms, grid_points_m) @ coefficients


def _grid_axes(shape, spacing_m, origin_m):
    return [origin_m[i] + spacing_m * np.arange(shape[i]) for i in range(3)]


def build_field_in_volume_frame(
    model,
    position,
    *,
    field_t,
    role_ppm=None,
    class_ppm=None,
    coarse_mm=4.0,
    padding_factor=2,
    shim_order=2,
    roi_margin_mm=20.0,
    overlay=None,
    overlay_record=None,
):
    """Shimmed field (Hz) on the coarse volume lattice of the model, magnet axes = volume axes.

    Returns (field, info) with the lattice description; points of the lattice in chest millimetres
    are ``origin_mm + spacing_mm * index``.
    """
    role_ppm = dict(default_protocol_role_ppm() if role_ppm is None else role_ppm)
    class_ppm = dict(DEFAULT_CLASS_PPM if class_ppm is None else class_ppm)
    grid = model.document["grid"]
    spacing_fine = float(grid["spacing_mm"])
    factor = max(1, round(coarse_mm / spacing_fine))
    volume = model.volume(position)
    table = class_susceptibility_table(model.document["classes"], role_ppm, class_ppm)
    chi, unknown_fraction = coarse_susceptibility(volume, table, factor, overlay=overlay)
    spacing_mm = spacing_fine * factor
    # Center of coarse cell 0 in chest millimetres (block mean of fine centers).
    origin_mm = np.asarray(grid["origin_mm"], float) + 0.5 * (factor - 1) * spacing_fine
    b0_axis = (0.0, 0.0, 1.0)  # patient head-foot (CT RAS z) in the volume frame
    raw = body_field_hz(
        chi, spacing_mm * 1e-3, field_t, b0_axis, role_ppm.get("air", 0.0), padding_factor
    )
    # Shim region: heart classes dilated, tissue only.
    heart = np.zeros(chi.shape, bool)
    cx, cy, cz = chi.shape
    for start in range(0, cx, 8):
        stop = min(start + 8, cx)
        block = np.asarray(volume[start * factor : stop * factor, : cy * factor, : cz * factor])
        hit = np.isin(block, HEART_CLASSES).reshape(stop - start, factor, cy, factor, cz, factor)
        heart[start:stop] = hit.any(axis=(1, 3, 5))
    from scipy.ndimage import distance_transform_edt

    near = distance_transform_edt(~heart, sampling=spacing_mm) <= roi_margin_mm
    tissue = chi <= 0.5 * role_ppm.get("lung", 1.0)
    roi = near & tissue
    if not roi.any():
        raise ValueError("shim region is empty")
    axes = _grid_axes(chi.shape, spacing_mm * 1e-3, origin_mm * 1e-3)
    mesh = np.meshgrid(*axes, indexing="ij")
    points = np.stack([m.reshape(-1) for m in mesh], axis=1)
    centre = points[roi.reshape(-1)].mean(axis=0)
    terms, coefficients = fit_shim(raw[roi], points[roi.reshape(-1)] - centre, shim_order)
    shimmed = apply_shim(raw.reshape(-1), points - centre, terms, coefficients).reshape(raw.shape)
    info = {
        "coarse_spacing_mm": spacing_mm,
        "coarse_origin_mm": origin_mm.tolist(),
        "coarse_shape": list(chi.shape),
        "unknown_fraction": unknown_fraction,
        "b0_axis_volume": list(b0_axis),
        "shim_order": shim_order,
        "shim_terms": list(terms),
        "shim_coefficients_hz_and_per_m_powers": [float(c) for c in coefficients],
        "shim_centre_chest_m": centre.tolist(),
        "shim_roi_voxels": int(roi.sum()),
        "shim_roi_margin_mm": roi_margin_mm,
        "roi_field_before_shim_hz": _stats(raw[roi]),
        "roi_field_after_shim_hz": _stats(shimmed[roi]),
        "role_ppm": role_ppm,
        "class_ppm": {str(k): v for k, v in class_ppm.items()},
        "padding_factor": padding_factor,
        "exterior": "air (pad and surroundings at the air susceptibility)",
        "heart_voxels": int(heart.sum()),
        "overlay": overlay_record,
    }
    return shimmed.astype(np.float32), info


def _stats(values):
    v = np.asarray(values, np.float64)
    return {
        "mean": float(v.mean()),
        "std": float(v.std()),
        "p1": float(np.percentile(v, 1)),
        "p99": float(np.percentile(v, 99)),
        "min": float(v.min()),
        "max": float(v.max()),
    }


def resample_to_native(field, info, model, position, *, centre_m, half_size_m, spacing_m):
    """Trilinear resampling onto an axis-aligned native-metre lattice (the declared map frame).

    The map convention (``FieldModel``/``prescribed_field_hz``): ``field_hz`` (nx, ny, nz),
    ``origin_m`` = center of cell 0, scalar ``spacing_m``, world = native imaging metres, zero
    outside. The lattice must cover every raster point the renderer samples.
    """
    from scipy.ndimage import map_coordinates

    n = int(np.ceil(2 * half_size_m / spacing_m))
    origin = np.asarray(centre_m, float) - 0.5 * (n - 1) * spacing_m
    axes = [origin[i] + spacing_m * np.arange(n) for i in range(3)]
    native = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    chest_mm = model.native_to_volume(native, position)
    index = (chest_mm - np.asarray(info["coarse_origin_mm"])) / info["coarse_spacing_mm"]
    inside = ((index >= 0) & (index <= np.asarray(info["coarse_shape"]) - 1)).all(axis=1)
    values = map_coordinates(field, index.T, order=1, mode="nearest").astype(np.float32)
    values[~inside] = 0.0
    return values.reshape(n, n, n), origin, float(inside.mean())


class MapSceneMismatch(ValueError):
    """A B0 map was built for a different scene state than the scene it is rendered with."""


def _prepared_organ_state(model):
    organ = model.document.get("source_organ_interior")
    if organ is None:
        return {}
    return {
        "source_organ_interior": {
            "overlay_sha256": organ["overlay_sha256"],
            "families": organ["families"],
        }
    }


def scene_state_of_layer(layer):
    """The state of a scene anatomy layer that a B0 map depends on (same keys as the map record)."""
    record = getattr(layer, "chest_interior_record", None)
    applied = record is not None and getattr(layer, "chest_interior", None) is not None
    return {
        "model_identity": layer.model.document.get("identity"),
        "position": layer.position.value,
        "chest_interior": {
            "overlay_sha256": record["overlay_sha256"],
            "families": list(record["families_resolved"]),
            "lung_chi": record["lung_chi"],
        }
        if applied
        else None,
        **_prepared_organ_state(layer.model),
    }


def check_map_against_scene(record, state, map_path=""):
    """Refuse, by name, a map whose build state differs from the scene state it is used with."""
    built = record.get("scene_state")
    if built is None:
        if record.get("overlay") is not None:
            raise MapSceneMismatch(
                f"B0 map {map_path}: built with a generic overlay spec, no recorded scene state; "
                "rebuild it for this scene (b0_map --chest-interior) instead of mixing"
            )
        built = {
            "model_identity": record.get("model_identity"),
            "position": record.get("position"),
            "chest_interior": None,
        }
    for key in ("model_identity", "position"):
        if built.get(key) != state.get(key):
            raise MapSceneMismatch(
                f"B0 map {map_path}: built for {key} {built.get(key)!r}, "
                f"scene has {state.get(key)!r}"
            )
    if built.get("source_organ_interior") != state.get("source_organ_interior"):
        raise MapSceneMismatch(f"B0 map {map_path}: prepared organ interior differs from its scene")
    a, b = built.get("chest_interior"), state.get("chest_interior")
    if a != b:
        detail = (
            "overlay"
            if a is None or b is None
            else ", ".join(k for k in sorted(a.keys() | b.keys()) if a.get(k) != b.get(k))
        )
        raise MapSceneMismatch(
            f"B0 map {map_path}: chest interior differs between map and scene ({detail}): "
            f"map {a}, scene {b}; rebuild the map for this scene or render without it"
        )


def map_build_record(map_path):
    """The build record written beside a map (``.record.json``), or ``None`` for a hand-made map."""
    path = Path(map_path).with_suffix(".record.json")
    return json.loads(path.read_text()) if path.exists() else None


def validate_declared_map(job):
    """Render-time checks of a protocol's declared B0 map against the job's scene.

    A map generated from susceptibility already contains the dipole field of the body, so the
    in-slab per-role susceptibility of the protocol must be off (no double counting), and its build
    state must be the scene's: same model and position and the same chest interior overlay
    (sha256, families, lung rule). Both mismatches are refused by name. A map without a build
    record (hand-made) is not checked. Returns the record or ``None``.
    """
    protocol = job.protocol
    declared = protocol.off_resonance
    if declared is None or declared.map_path is None:
        return None
    record = map_build_record(declared.map_path)
    if record is None or record.get("kind") != "b0-susceptibility-map":
        return record
    sus = protocol.susceptibility
    if sus is not None and not sus.is_zero:
        raise MapSceneMismatch(
            f"B0 map {declared.map_path} is generated from susceptibility and the protocol also "
            "declares susceptibility.role_ppm: the field would be counted twice; drop the "
            "susceptibility block or use a map without susceptibility"
        )
    scene = getattr(getattr(job, "prepared", None), "scene", None)
    for layer in getattr(scene, "layers", ()):
        if hasattr(layer, "anatomy_identity"):
            check_map_against_scene(record, scene_state_of_layer(layer), declared.map_path)
    return record


def build_b0_map(
    model,
    position,
    output,
    *,
    field_t=1.5,
    centre_m=None,
    half_size_m=0.32,
    map_spacing_m=0.004,
    **options,
):
    """Build the map for a prepared model position and write ``output`` (.npz) and its record.

    ``interior`` (dict ``directory``, optional ``families``, ``lung_chi``, ``materials``) builds the
    map for the chest interior overlay a scene declares, with the chi of each overlay value from the
    same resolver as the per-role path; the record states the overlay it was built with.
    """
    started = time.perf_counter()
    interior = options.pop("interior", None)
    interior_state = None
    explicit_role_ppm = options.get("role_ppm") is not None
    organ = model.document.get("source_organ_interior")
    declared = [(kind, spec) for kind, spec in (("scene", interior), ("prepared", organ)) if spec]
    if declared:
        if options.get("overlay") is not None:
            raise ValueError(
                "a generic overlay cannot be combined with a chest or prepared organ overlay"
            )
        from cardioforger.imaging.anatomy_materials import load_anatomy_materials

        catalog = load_anatomy_materials((interior or {}).get("materials"), supplement=True)
        overlays, records = [], {}
        role_ppm = options.get("role_ppm")
        for kind, spec in declared:
            overlay, record, role_ppm = interior_overlay(
                spec["directory"],
                spec.get("families"),
                spec.get("lung_chi", "protocol"),
                model,
                catalog,
                role_ppm,
            )
            # Runtime refines the older scene's chest first. An already classified
            # overlay voxel is no longer an eligible raw owner for the prepared overlay.
            overlays.append(overlay)
            records[kind] = record
        legacy = records.get("scene")
        if legacy is not None:
            interior_state = {
                key: legacy[key] for key in ("overlay_sha256", "families", "lung_chi")
            }
        options.update(
            overlay=tuple(overlays), overlay_record=legacy or records["prepared"], role_ppm=role_ppm
        )
    field, info = build_field_in_volume_frame(model, position, field_t=field_t, **options)
    if centre_m is None:
        landmarks = model.document["landmarks"]["heart centre"]
        centre_m = model.volume_to_native(np.asarray(landmarks, float)[None], position)[0]
    values, origin, covered = resample_to_native(
        field,
        info,
        model,
        position,
        centre_m=centre_m,
        half_size_m=half_size_m,
        spacing_m=map_spacing_m,
    )
    patient_s = model.patient_direction_to_native((0.0, 0.0, 1.0), position)
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, field_hz=values, origin_m=origin, spacing_m=np.float64(map_spacing_m))
    record = {
        "schema": 1,
        "kind": "b0-susceptibility-map",
        "model_identity": model.document.get("identity"),
        "position": str(getattr(position, "value", position)),
        "builder_version": BUILDER_VERSION,
        "scene_state": {
            "model_identity": model.document.get("identity"),
            "position": str(getattr(position, "value", position)),
            "chest_interior": interior_state,
            **_prepared_organ_state(model),
        },
        **({"prepared_organ_overlay": records["prepared"]} if organ is not None else {}),
        "susceptibility_source": "explicit role_ppm argument"
        if explicit_role_ppm
        else "susceptibility.role_ppm of mr_cine_default.json, read at build time",
        "field_t": field_t,
        "gamma_hz_per_t": GAMMA_HZ_PER_T,
        "map": {
            "file": output.name,
            "sha256": file_sha256(output),
            "shape": list(values.shape),
            "origin_m": origin.tolist(),
            "spacing_m": map_spacing_m,
            "frame": "native imaging metres (the renderer's world), axis aligned, zero outside",
            "fraction_of_lattice_inside_volume": covered,
        },
        "b0_direction": {
            "assumption": "main field along patient head-foot = +z of the fitted CT RAS volume of "
            "this position (the bore axis, not an array axis of the oblique views)",
            "in_volume_frame": info["b0_axis_volume"],
            "in_native_imaging_axes": [float(v) for v in patient_s],
            "from": "model.patient_direction_to_native((0, 0, 1), position): the pose of the "
            "position and the declared CT/heart frame transforms",
        },
        "limits": [
            "static field of the pinned source frame; cardiac and respiratory motion of the "
            "heart-lung interface is not followed",
            "bowel gas susceptibility follows the enabled source overlay on the baked torso "
            "grid; transient bowel geometry is not modeled",
            "coarse lattice; first-order dipole field; no through-body air or sinus detail "
            "beyond the class volume",
        ],
        "build_time_s": time.perf_counter() - started,
        **info,
    }
    record_path = output.with_suffix(".record.json")
    record_path.write_text(json.dumps(record, indent=1))
    return record


def main(argv=None):
    import argparse

    from cardioforger.anatomy.model import AnatomicalModel

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="prepared fitted anatomical model (model.json)")
    parser.add_argument("output", type=Path, help="output .npz (a .record.json is written beside)")
    parser.add_argument("--position", default="ct_mr")
    parser.add_argument("--field-t", type=float, default=1.5)
    parser.add_argument("--shim-order", type=int, default=2, choices=(0, 1, 2))
    parser.add_argument("--coarse-mm", type=float, default=4.0)
    parser.add_argument("--half-size-m", type=float, default=0.32)
    parser.add_argument("--overlay-spec", type=Path, help="declared overlay of chi by label code")
    parser.add_argument("--chest-interior", type=Path, help="overlay directory of the scene")
    parser.add_argument("--families", nargs="+", help="declared families (default: all)")
    parser.add_argument("--lung-chi", default="protocol", choices=("protocol", "density"))
    parser.add_argument("--materials", type=Path, help="anatomy materials file of the scene")
    args = parser.parse_args(argv)
    model = AnatomicalModel.load(args.model)
    extra = {}
    if args.chest_interior is not None:
        extra["interior"] = {
            "directory": args.chest_interior,
            "families": args.families,
            "lung_chi": args.lung_chi,
            "materials": args.materials,
        }
    if args.overlay_spec is not None:
        overlay, record = load_overlay_spec(args.overlay_spec)
        extra = {"overlay": overlay, "overlay_record": record}
    record = build_b0_map(
        model,
        args.position,
        args.output,
        field_t=args.field_t,
        shim_order=args.shim_order,
        coarse_mm=args.coarse_mm,
        half_size_m=args.half_size_m,
        **extra,
    )
    print(json.dumps({k: record[k] for k in ("map", "b0_direction", "roi_field_after_shim_hz")}))


if __name__ == "__main__":
    main()
