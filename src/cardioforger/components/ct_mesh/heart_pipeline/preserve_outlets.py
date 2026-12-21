"""Hold source-pressure triangles and distal supports through mesh preparation."""

from collections import Counter

import numpy as np
from scipy.spatial import cKDTree

_NODE_TOLERANCE_M = 5e-12


def map_nodes(source, destination):
    if not len(source):
        return np.empty(0, dtype=np.int64)
    distance, indices = cKDTree(destination).query(source)
    if (distance > _NODE_TOLERANCE_M).any() or len(set(indices)) != len(indices):
        raise ValueError("A verified outlet or fixed support node moved or disappeared")
    return indices


def fixed_supports(original, current):
    """Transfer only received, approved supports, including any sleeves' dry rim nodes."""
    return map_nodes(original["nodes"][original["vessel_end_nodes"]], current["nodes"])


def boundary_records(mesh, vertices, face_keys):
    triangles = mesh["triangles"]
    lookup = dict(vertices)
    output = Counter()
    for row, face in enumerate(triangles):
        try:
            group = tuple(lookup[node] for node in face)
        except KeyError:
            continue
        if tuple(sorted(group)) not in face_keys:
            continue
        cyclic = min(group[k:] + group[:k] for k in range(3))
        output[(int(mesh["surface_ids"][row]), bool(mesh["closure_copy"][row]), cyclic)] += 1
    return output


def check_caps(original, final, vessels):
    """Reject any geometric, orientation, copy or incidence change at an acquired pressure disk."""
    result = {}
    for vessel in vessels:
        label = vessel.cap
        orig_sel = original["surface_ids"] == label
        end_sel = final["surface_ids"] == label
        orig_faces = original["triangles"][orig_sel]
        if not len(orig_faces) or orig_sel.sum() != end_sel.sum():
            raise ValueError(f"Verified {vessel.name} pressure face count changed or is empty")
        orig_ids = np.unique(orig_faces)
        try:
            final_idx = map_nodes(original["nodes"][orig_ids], final["nodes"])
        except ValueError as error:
            raise ValueError(
                f"Verified {vessel.name} pressure geometry changed: {error}"
            ) from error
        face_keys = {tuple(sorted(face)) for face in orig_faces}
        source = boundary_records(original, zip(orig_ids, orig_ids, strict=True), face_keys)
        target = boundary_records(final, zip(final_idx, orig_ids, strict=True), face_keys)
        if source != target:
            raise ValueError(f"Verified {vessel.name} cap or closure copy triangulation changed")
        result[vessel.name] = {
            "pressure_surface_id": label,
            "number_of_named_triangles": len(orig_faces),
            "number_of_pressure_and_coincident_closure_rows": sum(target.values()),
            "unchanged_coordinates_and_face_winding": True,
        }
    inherited = fixed_supports(original, final)
    if not np.array_equal(np.sort(inherited), np.sort(final["vessel_end_nodes"])):
        raise ValueError("Verified distal support set changed")
    return {"caps": result, "preserved_distal_nodes": len(inherited)}
