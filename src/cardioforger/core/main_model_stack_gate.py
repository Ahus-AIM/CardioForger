"""CPU identity check for the ring-valve root bindings used by the default stack."""

import numpy as np


def validate_ring_root_bindings(case_path, arrays, manifest, *, expected):
    """Verify each binding triangle belongs to its claimed physical lumen surface.

    Case and shell byte identities are checked by ``load_right_valves`` first.
    This checks topology and usable barycentric coordinates, not root clearance,
    fitted positions, physical material choices or numerical acceptance limits.
    """
    with np.load(case_path, allow_pickle=False) as case:
        triangles, surface_ids = case["triangles"], case["surface_ids"]
    if triangles.ndim != 2 or triangles.shape[1] != 3 or surface_ids.shape != (len(triangles),):
        raise ValueError("Mechanics case has invalid surface topology")
    checked = {}
    for valve, surface in expected.items():
        claim = manifest.get(valve, {}).get("wall_fit", {}).get("lumen_surface")
        if claim != surface:
            raise ValueError(f"Ring-fit {valve} must record its binding to lumen {surface}")
        saved = arrays.get(valve, {})
        nodes = np.asarray(saved.get("wall_lumen_nodes", []))
        bary = np.asarray(saved.get("wall_barycentric", []))
        root = np.asarray(saved.get("root_vertices_m", []))
        if (
            nodes.ndim != 2
            or nodes.shape[1] != 3
            or not len(nodes)
            or nodes.dtype.kind not in "iu"
            or root.shape != nodes.shape
            or bary.shape != nodes.shape
        ):
            raise ValueError(f"Ring-fit {valve} has invalid binding arrays for lumen {surface}")
        if (
            not np.isfinite(bary).all()
            or np.any(bary < -1e-10)
            or np.any(bary > 1 + 1e-10)
            or not np.allclose(bary.sum(axis=1), 1, rtol=0, atol=1e-10)
        ):
            raise ValueError(f"Ring-fit {valve} has invalid lumen barycentric coordinates")
        faces = {tuple(row) for row in np.sort(triangles[surface_ids == surface], axis=1)}
        if not faces or any(tuple(row) not in faces for row in np.sort(nodes, axis=1)):
            raise ValueError(f"Ring-fit {valve} binding triangles are not on lumen {surface}")
        checked[valve] = int(claim)
    return checked
