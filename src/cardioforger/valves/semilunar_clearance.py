"""Clearance of a semilunar shell's leaflet vertices to the native wall at the reference pose.

The beat's contact law (``shell_wall_contact.NativeShellWall``) is a penalty on the signed
closest-feature distance ``s`` of a leaflet vertex to the native wall (positive inside the lumen):
it acts on a vertex once ``s < thickness / 2``. A vertex that starts outside the wall, or inside
its half thickness, is pushed by the first step's contact force instead of resting
(heart 395's pulmonary valve: 82 vertices outside by up to 1.7 mm, thrown by up to 12 mm in the
first recorded frame, never closing). This module measures that margin, ``s - thickness / 2``, with
the beat's own distance function on the CPU, and ``enforce_clearance`` lifts the violating vertices
of the reference and start poses to ``CLEARANCE_GAP_M``.

Measurement uses the native wall arrays of the valve's contract (chamber + main root faces, inward)
and the 128 nearest faces (by face center) of each query as candidates, which is exact for a point
near the wall (``tests/test_semilunar_clearance.py`` compares it with the dense search).
"""

from __future__ import annotations

import numpy as np

CLEARANCE_GAP_M = 1.0e-4  # margin of s - thickness / 2 that the builder guarantees (see enforce)
CANDIDATES = 128
_CONTRACTS = ("aortic", "pulmonary")


def _wall_arrays(case, shell_arrays, name, case_identity):
    if name == "pulmonary":
        from cardioforger.valves.native_pulmonary_wall import (
            native_pulmonary_wall_arrays as build,
        )
    elif name == "aortic":
        from cardioforger.valves.native_aortic_wall import (
            native_aortic_wall_arrays as build,
        )
    else:
        raise ValueError(f"semilunar valve is aortic or pulmonary, not {name!r}")
    return build(case, shell_arrays, case_identity=case_identity)


class WallDistance:
    """Signed distance (m, positive inside the lumen) and its direction to the native wall of one
    semilunar valve, for world points."""

    def __init__(self, case, shell_arrays, name, *, case_identity="clearance"):
        import torch
        from scipy.spatial import cKDTree

        from cardioforger.components.shell_wall_contact import NativeShellWall

        self._torch = torch
        arrays = _wall_arrays(case, shell_arrays, name, case_identity)
        self.arrays = arrays
        self._wall = NativeShellWall(
            arrays["world_vertices_m"],
            arrays["boundary_triangles"],
            arrays["physical_face_mask"],
            device=torch.device("cpu"),
            dtype=torch.float64,
            node_count=1,
            candidates=CANDIDATES,
            closed_boundary=True,
        )
        triangle = self._wall.positions[self._wall.triangles].numpy()
        self._tree = cKDTree(triangle.mean(1))
        self._faces = len(triangle)

    def __call__(self, points_world, chunk=256):
        """``(signed, direction)``: signed distance and the unit vector from the wall's closest
        point to the query (into the lumen for a positive distance)."""
        torch, wall = self._torch, self._wall
        points = np.asarray(points_world, float)
        k = min(CANDIDATES, self._faces)
        signed, direction = [], []
        for start in range(0, len(points), chunk):
            block = points[start : start + chunk]
            ids = self._tree.query(block, k=k)[1].reshape(len(block), k)
            wall.candidates = torch.as_tensor(ids, dtype=torch.long)[None]
            s, n, _, _ = wall._reference_pairs(torch.as_tensor(block)[None])
            signed.append(s[0].numpy())
            direction.append(n[0].numpy())
        return np.concatenate(signed), np.concatenate(direction)


def _frame(shell_arrays):
    return np.asarray(shell_arrays["frame_centre_m"]), np.asarray(shell_arrays["frame_basis"])


def leaflet_clearance(case, shell_arrays, name, *, distance=None, key="reference_vertices_m"):
    """Per-vertex clearance ``s - thickness / 2`` (m) of the pose ``key`` of ``shell_arrays`` to
    the native wall (``nan`` for the fixed, attached vertices), with the signed distance and the
    wall direction (world). ``distance``: a prepared :class:`WallDistance` to reuse."""
    centre, basis = _frame(shell_arrays)
    distance = distance or WallDistance(case, shell_arrays, name)
    world = np.asarray(shell_arrays[key]) @ basis.T + centre
    signed, direction = distance(world)
    clearance = signed - 0.5 * np.asarray(shell_arrays["vertex_thickness_m"])
    clearance[np.asarray(shell_arrays["fixed_mask"], bool)] = np.nan
    return clearance, signed, direction


def clearance_summary(clearance, signed):
    """Counts and extremes (mm) of ``leaflet_clearance`` over the free (unfixed) vertices."""
    free = ~np.isnan(clearance)
    return {
        "free_vertices": int(free.sum()),
        "min_clearance_mm": float(clearance[free].min() * 1e3),
        "min_signed_distance_mm": float(signed[free].min() * 1e3),
        "vertices_outside_wall": int((signed[free] < 0).sum()),
        "vertices_in_contact": int((clearance[free] < 0).sum()),
    }


SPREAD_M = 6.0e-3  # reach of the lift along the leaflet surface


def _lift(clearance, direction, fixed, graph, gap_m, basis):
    """Local-frame lift of the free vertices that comes from the shortfall ``gap_m - clearance``:
    at a violating vertex the shortfall itself, decaying as ``(1 - g / SPREAD_M)**2`` to zero at the
    distance ``g`` along the leaflet edges, along the wall direction (away from the wall, so the
    lift only adds clearance); the largest contribution counts."""
    from scipy.sparse.csgraph import dijkstra

    short = np.where(np.isnan(clearance), 0.0, np.maximum(gap_m - clearance, 0.0))
    sources = np.flatnonzero(short > 0)
    reach = dijkstra(graph, directed=False, indices=sources)  # (sources, vertices)
    size = (short[sources, None] * np.clip(1.0 - reach / SPREAD_M, 0.0, 1.0) ** 2).max(0)
    size[fixed] = 0.0
    return (size[:, None] * direction) @ basis


def enforce_clearance(case, shell_arrays, name, *, gap_m=CLEARANCE_GAP_M, passes=12):
    """The shell arrays with every free vertex of the reference and start poses at least ``gap_m``
    clear of the native wall (``s - thickness / 2 >= gap_m``), and the report.


    A violating vertex is lifted away from the wall by its shortfall and the lift decays to zero
    over 6 mm along the leaflet (``_lift``; vertices attached to the root do not move), so the
    leaflet does not crease; the lift is repeated on the lifted pose until nobody violates (the
    wall curves, the second pass takes the remainder). A shell without a violator is returned
    unchanged (the very same arrays); ``open_vertices_m`` is never moved. ``ValueError`` when
    ``passes`` do not reach the margin."""
    from scipy import sparse

    _, basis = _frame(shell_arrays)
    distance = WallDistance(case, shell_arrays, name)
    fixed = np.asarray(shell_arrays["fixed_mask"], bool)
    reference = np.asarray(shell_arrays["reference_vertices_m"], float)
    clearance, signed, direction = leaflet_clearance(case, shell_arrays, name, distance=distance)
    before = clearance_summary(clearance, signed)
    report = {
        "gap_mm": gap_m * 1e3,
        "spread_mm": SPREAD_M * 1e3,
        "before": before,
        "passes": 0,
        "vertices_moved": 0,
        "max_shift_mm": 0.0,
    }
    if not (clearance[~fixed] < gap_m).any():
        report["after"] = before
        return shell_arrays, report
    triangles = np.asarray(shell_arrays["triangles"])
    edges = np.unique(
        np.sort(
            np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
        ),
        axis=0,
    )
    length = np.linalg.norm(reference[edges[:, 0]] - reference[edges[:, 1]], axis=1)
    graph = sparse.coo_matrix(
        (length, (edges[:, 0], edges[:, 1])), shape=(len(reference),) * 2
    ).tocsr()
    shift = np.zeros_like(reference)
    passes_done = 0
    for _ in range(passes):
        passes_done += 1
        shift += _lift(clearance, direction, fixed, graph, gap_m, basis)
        moved = {**shell_arrays, "reference_vertices_m": reference + shift}
        clearance, signed, direction = leaflet_clearance(case, moved, name, distance=distance)
        if not (clearance[~fixed] < gap_m - 1e-9).any():
            break
    else:
        raise ValueError(
            f"{name} leaflet clearance of {gap_m * 1e3:g} mm not reached in {passes} passes"
        )
    out = dict(shell_arrays)
    for pose in ("reference_vertices_m", "start_vertices_m"):
        if pose in out:
            out[pose] = np.asarray(out[pose], float) + shift
    size = np.linalg.norm(shift, axis=1)
    report.update(
        passes=passes_done,
        vertices_moved=int((size > 1e-6).sum()),
        max_shift_mm=float(size.max() * 1e3),
        after=clearance_summary(clearance, signed),
    )
    return out, report
