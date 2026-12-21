"""Source CT evidence for exposed LV blood immediately below the aortic aperture."""

import numpy as np
from scipy import ndimage as ndi

from . import labels, walls
from .morph_target import LPS


def audit(target, faces, ct_path, label_path):
    """Return supported face indices and the independent native attenuation evidence."""
    supported = np.zeros(len(faces), dtype=bool)
    opening = target.orifice("aortic")
    if not opening or not len(faces):
        return supported, {"status": "no_aortic_candidates"}
    normal = opening["normal"]
    delta = faces - 1e3 * opening["centre_m"]
    axial = delta @ normal
    projected = np.column_stack((delta @ opening["u"], delta @ opening["v"]))
    in_hull = walls.hull_signed_distance(projected, opening["hull2d_mm"])
    candidates = np.flatnonzero((axial >= -5.0) & (axial <= 0) & (in_hull <= target.h / 2))
    if not len(candidates):
        return supported, {"status": "no_aortic_candidates"}
    ct, mask = labels.read_nifti(ct_path), labels.read_nifti(label_path)
    if ct.data.shape != mask.data.shape or not np.allclose(ct.affine, mask.affine, atol=1e-5):
        return supported, {"status": "unmatched_native_grid"}
    inverse = np.linalg.inv(ct.affine)
    patch = faces[candidates] * LPS
    extent = 15.0 * np.linalg.norm(inverse[:3, :3], axis=1)
    ijk = patch @ inverse[:3, :3].T + inverse[:3, 3]
    low = np.maximum(np.floor(ijk.min(0) - extent), 0).astype(int)
    high = np.minimum(np.ceil(ijk.max(0) + extent) + 1, ct.data.shape).astype(int)
    roi = tuple(slice(a, b) for a, b in zip(low, high, strict=True))
    scaling = float(ct.header["scl_slope"])
    offset = float(ct.header["scl_inter"])
    if not np.isfinite(scaling) or scaling == 0:
        scaling, offset = 1.0, 0.0
    if not np.isfinite(offset) or np.any(high <= low):
        return supported, {"status": "invalid_native_attenuation"}
    hu = ct.data[roi].astype(np.float32) * scaling + offset
    native = mask.data[roi]
    centre = patch.mean(0)
    values = {}
    for key, percentile in ((labels.Canon.AORTA, 5), (labels.Canon.LV_MYO, 95)):
        core = np.argwhere(ndi.binary_erosion(native == key)) + low
        ras = core @ ct.affine[:3, :3].T + ct.affine[:3, 3]
        local = core[np.linalg.norm(ras - centre, axis=1) <= 12.0]
        if len(local) < 16:
            return supported, {"status": "insufficient_local_attenuation"}
        values[key] = float(np.percentile(hu[tuple((local - low).T)], percentile))
    blood, tissue = values[labels.Canon.AORTA], values[labels.Canon.LV_MYO]
    if not np.isfinite([blood, tissue]).all() or blood <= tissue:
        return supported, {"status": "no_local_blood_tissue_separation"}
    floor = (blood + tissue) / 2.0
    steps = np.arange(-1.0, 10.01, 0.25)
    points = patch[:, None, :] + steps[None, :, None] * (normal * LPS)
    sample = points @ inverse[:3, :3].T + inverse[:3, 3] - low
    coords = sample.reshape(-1, 3).T
    attenuation = ndi.map_coordinates(hu, coords, order=1, cval=np.nan).reshape(sample.shape[:2])
    classes = ndi.map_coordinates(native, coords, order=0, cval=255).reshape(sample.shape[:2])
    minima = []
    for idx, row, lab in zip(candidates, attenuation, classes, strict=True):
        lv = np.flatnonzero((steps <= 0) & (lab == labels.Canon.LV))
        ao = np.flatnonzero((steps + axial[idx] > 0) & (lab == labels.Canon.AORTA))
        if len(lv) and len(ao):
            band = slice(lv[-1], ao[0] + 1)
            minimum = float(np.min(row[band]))
            allowed = (0, labels.Canon.LV, labels.Canon.AORTA)
            if minimum >= floor and np.isin(lab[band], allowed).all():
                supported[idx] = True
                minima.append(minimum)
    return supported, {
        "status": "measured",
        "candidate_faces": len(candidates),
        "supported_faces": len(minima),
        "native_aortic_blood_p5_HU": blood,
        "native_lv_myocardium_p95_HU": tissue,
        "minimum_threshold_HU": floor,
        "supported_path_minimum_range_HU": [min(minima), max(minima)] if minima else None,
    }
