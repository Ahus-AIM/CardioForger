"""CPU preparation of native facet supports for an explicitly embedded shell fork."""

import numpy as np
from scipy.optimize import linear_sum_assignment

from cardioforger.valves.native_surface_bindings import NativeSurfaceBindings


def prepare_shell_support_bindings(
    mesh,
    definition,
    reference_source_nodes_m,
    source_wall_triangles,
    *,
    world_center_m,
    world_frame_rows,
):
    """Bind fixed midsurfaces and existing generated ventricular root proxies.

    The two unique template papillary tips are matched to the existing prepared
    root supports by minimum total reference distance. Repeated chord anchors
    retain their ordering and independent material rest lengths. This is a
    generated support association, not recovered papillary anatomy.
    """
    source = np.asarray(reference_source_nodes_m)
    if not np.array_equal(source, definition.reference_source_nodes_m):
        raise ValueError("Embedded shell support definition/source reference identity differs")
    frame, center = np.asarray(world_frame_rows), np.asarray(world_center_m)
    if (
        frame.shape != (3, 3)
        or center.shape != (3,)
        or not np.isfinite(frame).all()
        or not np.isfinite(center).all()
        or not np.allclose(frame @ frame.T, np.eye(3), rtol=0, atol=1e-10)
        or np.linalg.det(frame) <= 0
    ):
        raise ValueError("Embedded local-to-world reference requires a finite proper rigid frame")
    vertices = np.asarray(mesh.vertices) @ frame + center
    fixed_ids = np.flatnonzero(mesh.fixed)
    fixed = NativeSurfaceBindings.prepare(
        source,
        source_wall_triangles,
        vertices[fixed_ids],
        rationale="Embedded fixed midsurfaces on native lumen facets; explicit physical offsets",
    )
    anchors, assignment = None, []
    if len(mesh.chord_anchors):
        if definition.roots is None:
            raise ValueError(
                "Native shell chord supports require explicit prepared root provenance"
            )
        actual = np.asarray(mesh.chord_anchors) @ frame + center
        unique, inverse = np.unique(actual, axis=0, return_inverse=True)
        roots = definition.roots.interpolate(source)
        if len(unique) != len(roots):
            raise ValueError("Unique template tips and prepared native root proxy count differ")
        row, column = linear_sum_assignment(np.linalg.norm(unique[:, None] - roots[None], axis=2))
        match = np.empty(len(unique), dtype=np.int64)
        match[row] = column
        feet = roots[match[inverse]]
        anchors = NativeSurfaceBindings.prepare(
            source,
            source_wall_triangles,
            actual,
            support_points_m=feet,
            rationale="Existing ventricular-wall root feet; explicit template tip offsets; "
            "minimum total distance association, no anatomical papillary body",
        )
        assignment = match[inverse].tolist()
    return (
        fixed,
        anchors,
        {
            "fixed_vertex_ids": fixed_ids.tolist(),
            "anchor_prepared_root_indices": assignment,
            "prepared_root_source_ids": []
            if definition.roots is None
            else definition.roots.source_node_ids.tolist(),
            "root_provenance": None if definition.roots is None else definition.roots.provenance,
            "fixed_binding_fingerprint": fixed.fingerprint,
            "anchor_binding_fingerprint": None if anchors is None else anchors.fingerprint,
            "reactions": "No automatic source-wall reaction loads",
        },
    )
