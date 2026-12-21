"""Lightweight deterministic anatomical attachment completion; no scanner imports."""

import numpy as np

from cardioforger.anatomy.labels import ATTACHMENT_ANCHORS


def fill_attachment_gaps(field, spacing_mm):
    """Deterministic local reconstruction; never grow blood into unverified space.

    Only construction code 9000 can change. A one-voxel interface may continue
    an existing native wall/myocardium; wider exterior attachment gaps receive
    inferred connective tissue (2005), distinct from the pericardial layer.
    """
    from scipy.ndimage import distance_transform_edt

    result = field.copy()
    rows = np.argwhere(field == 9000)
    if not len(rows):
        return result, {"filled_voxels": 0, "remaining_voxels": 0}
    spacing = np.broadcast_to(np.asarray(spacing_mm, float), (3,))
    if not np.isfinite(spacing).all() or (spacing <= 0).any():
        raise ValueError("Voxel spacing must be finite and positive")
    margin = 3
    low = np.maximum(rows.min(0) - margin, 0)
    high = np.minimum(rows.max(0) + margin + 1, field.shape)
    region = tuple(slice(int(a), int(b)) for a, b in zip(low, high, strict=True))
    local = field[region]
    eligible = np.isin(local, ATTACHMENT_ANCHORS)
    target = local == 9000
    assigned = np.full(local.shape, 2005, dtype=field.dtype)
    if eligible.any():
        distance, indices = distance_transform_edt(~eligible, sampling=spacing, return_indices=True)
        nearest = local[tuple(indices)]
        extend = target & (distance <= float(spacing.max()) * 1.01)
        assigned[extend] = nearest[extend]
    out = result[region]
    out[target] = assigned[target]
    codes, counts = np.unique(out[target], return_counts=True)
    return result, {
        "filled_voxels": len(rows),
        "remaining_voxels": int((result == 9000).sum()),
        "assigned_counts": {str(int(k)): int(v) for k, v in zip(codes, counts, strict=True)},
        "policy": "One-voxel native wall/myocardial continuation; otherwise inferred "
        "attachment connective tissue. No blood growth.",
        "provenance": "Inferred reconstruction, not measured tissue; "
        "original source volume retained.",
    }
