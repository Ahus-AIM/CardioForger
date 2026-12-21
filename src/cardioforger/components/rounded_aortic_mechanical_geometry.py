"""Opt-in remeshing of rounded-aortic design coordinates for mechanics.

This changes discretization only. Reference reach, material laws and the original
provider are untouched. A ShellMesh is not evidence that pressure closes a valve.
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cardioforger.components.leaflet_shell import ShellMesh
from cardioforger.components.shell_regularize import (
    remesh_uniform,
    template_quality,
    weld_coincident,
)
from cardioforger.core.hashing import file_sha256


def _vertex_labels(mesh):
    labels = np.full(len(mesh.vertices), -1, dtype=np.int64)
    for cusp in np.unique(mesh.leaflet_of_triangle):
        ids = np.unique(mesh.triangles[mesh.leaflet_of_triangle == cusp])
        if np.any((labels[ids] >= 0) & (labels[ids] != cusp)):
            raise ValueError("Leaflet materials must have separate vertex identities")
        labels[ids] = cusp
    return labels


def _free_chains(mesh, source):
    """Actual ordered topological free boundaries, not nearest-node approximations."""
    flat, offsets = [], [0]
    for cusp in (0, 1, 2):
        tri = mesh.triangles[mesh.leaflet_of_triangle == cusp]
        edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
        edges, count = np.unique(np.sort(edges, axis=1), axis=0, return_counts=True)
        free = edges[(count == 1) & ~mesh.fixed[edges].all(1)]
        graph = {}
        for a, b in free:
            graph.setdefault(int(a), []).append(int(b))
            graph.setdefault(int(b), []).append(int(a))
        ends = [v for v, near in graph.items() if len(near) == 1]
        if len(ends) != 2 or any(len(v) > 2 for v in graph.values()):
            raise ValueError("Each cusp needs one simple free-edge chain")
        source_free = source["free_edge_vertex_ids"][source["free_edge_leaflet_ids"] == cusp]
        anchor = source["leaflet_closed_vertices_m"][source_free[0]]
        current = min(ends, key=lambda v: np.linalg.norm(mesh.vertices[v] - anchor))
        previous = None
        chain = []
        while True:
            chain.append(current)
            nxt = [v for v in graph[current] if v != previous]
            if not nxt:
                break
            previous, current = current, nxt[0]
            if current in chain:
                raise ValueError("Free edge contains a cycle")
        if len(chain) != len(graph):
            raise ValueError("Disconnected free-edge components")
        flat.extend(chain)
        offsets.append(len(flat))
    return np.asarray(flat, np.int64), np.asarray(offsets, np.int64)


def build_rounded_mechanical_geometry(geometry, target_edge_m=0.0012, reference_reach_m=0.0):
    """Return a zero-reach ShellMesh and explicit source/root/orifice correspondence.

    Both prescribed endpoint geometries participate in mesh selection. The returned
    physical baseline starts closed, at its closed reference; open_positions_m is
    only an optional separately labeled initial condition for controlled benches.
    """
    if not np.isfinite(target_edge_m) or target_edge_m <= 0:
        raise ValueError("Positive finite remesh spacing required")
    if reference_reach_m != 0:
        raise ValueError("Reference reach variants require separate evidence; baseline is zero")
    closed = np.asarray(geometry["leaflet_closed_vertices_m"])
    opened = np.asarray(geometry["leaflet_open_vertices_m"])
    fixed = np.asarray(geometry["fixed_mask"])
    thickness = np.asarray(geometry["vertex_thickness_m"])
    base_thickness = float(thickness.min())
    original = ShellMesh(
        closed.copy(),
        geometry["sharedleaflet_triangles"].copy(),
        geometry["triangle_leaflet_ids"].copy(),
        fixed.copy(),
        thickness_scale=thickness / base_thickness,
        start_vertices=opened.copy(),
    )
    old_labels = _vertex_labels(original)
    welded, weld_report = weld_coincident(original, tol_m=1e-12)
    # No tethered vertices: a cusp whose free edge has no turn above the feature threshold would
    # otherwise lose it to one fixed-to-fixed chord between its commissure corners (zero chains).
    remeshed, remesh_report = remesh_uniform(
        welded, target_edge_m, keep_vertices=np.flatnonzero(welded.fixed), tethered_vertices=()
    )
    labels = _vertex_labels(remeshed)
    source_ids = np.empty(len(remeshed.vertices), np.int64)
    for cusp in (0, 1, 2):
        dest = np.flatnonzero(labels == cusp)
        old = np.flatnonzero(old_labels == cusp)
        tree = cKDTree(np.column_stack((closed[old], opened[old])))
        distance, near = tree.query(
            np.column_stack((remeshed.vertices[dest], remeshed.start_vertices[dest]))
        )
        if np.any(distance > 1e-12):
            raise ValueError("Remeshed points left source endpoint surfaces")
        source_ids[dest] = old[near]
        # Coincident post copies normalize to the actual protected material support.
        dest_fixed = dest[remeshed.fixed[dest]]
        old_fixed = np.flatnonzero((old_labels == cusp) & fixed)
        distance, near = cKDTree(closed[old_fixed]).query(remeshed.vertices[dest_fixed])
        if np.any(distance > 1e-12):
            raise ValueError("Fixed support lost during remeshing")
        source_ids[dest_fixed] = old_fixed[near]
    vertices = closed[source_ids].copy()
    open_positions = opened[source_ids].copy()
    all_old_fixed = set(np.flatnonzero(fixed))
    if set(source_ids[remeshed.fixed]) != all_old_fixed:
        raise ValueError("Every original fixed support must survive exactly")
    # Coordinates and thickness are selected literally, never averaged or smoothed.
    remeshed = replace(
        remeshed,
        vertices=vertices,
        start_vertices=vertices.copy(),
        thickness_scale=thickness[source_ids] / base_thickness,
    )
    attached = np.flatnonzero(remeshed.fixed)
    lookup = dict(
        zip(
            geometry["attachment_leaflet_vertex_ids"],
            geometry["attachment_root_vertex_ids"],
            strict=True,
        )
    )
    root_ids = np.array([lookup[int(v)] for v in source_ids[attached]], np.int64)
    root = geometry["root_vertices_m"]
    if not np.array_equal(vertices[attached], root[root_ids]) or not np.array_equal(
        open_positions[attached], root[root_ids]
    ):
        raise ValueError("Exact shared root support coordinates required")
    basal = np.isin(root_ids, geometry["root_inlet_vertex_ids"])
    if basal.sum() != 3:
        raise ValueError("Expected one basal inlet-ring support per cusp")
    free, free_offsets = _free_chains(remeshed, geometry)
    arrays = {
        "reference_vertices_m": vertices,
        "start_vertices_m": vertices.copy(),
        "open_vertices_m": open_positions,
        "triangles": remeshed.triangles,
        "triangle_leaflet_ids": remeshed.leaflet_of_triangle,
        "fixed_mask": remeshed.fixed,
        "vertex_thickness_m": thickness[source_ids],
        "thickness_scale": remeshed.thickness_scale,
        "source_vertex_ids": source_ids,
        "attachment_leaflet_vertex_ids": attached,
        "attachment_root_vertex_ids": root_ids,
        "basal_leaflet_vertex_ids": attached[basal],
        "basal_root_vertex_ids": root_ids[basal],
        "free_edge_vertex_ids": free,
        "free_edge_offsets": free_offsets,
        "band_mask": geometry["band_mask"][source_ids].copy(),
    }
    for name in (
        "root_vertices_m",
        "root_triangles",
        "root_inlet_vertex_ids",
        "root_outlet_vertex_ids",
    ):
        arrays[name] = geometry[name].copy()
    metadata = {
        "schema": "rounded-aortic-mechanical-candidate-1",
        "units": "metres",
        "change": (
            "Remeshing only; zero reference reach, unchanged root, material "
            "and nominal thickness distribution"
        ),
        "baseline_initial_condition": (
            "Closed reference with zero velocity; open_vertices_m is "
            "an optional distinct benchmark initial condition, not a trajectory"
        ),
        "reference_reach_m": 0.0,
        "target_edge_m": target_edge_m,
        "base_thickness_m": base_thickness,
        "weld": weld_report,
        "remesh": remesh_report,
        "before_closed": template_quality(original),
        "before_open": template_quality(replace(original, vertices=opened)),
        "after_closed": template_quality(remeshed),
        "after_open": template_quality(replace(remeshed, vertices=open_positions)),
        "all_original_fixed_supports_preserved": True,
        "attachment_max_gap_m": 0.0,
        "basal_inlet_max_gap_m": 0.0,
        "limits": (
            "Mesh quality is not solver conditioning, stable timestep, contact, closure "
            "or fluid-sealing qualification. Free boundary IDs describe actual "
            "remeshed boundary chains."
        ),
    }
    return {
        "mesh": remeshed,
        "open_positions_m": open_positions,
        "arrays": arrays,
        "metadata": metadata,
    }


def export_rounded_mechanical_geometry(source_archive, output, target_edge_m=0.0012):
    """Preserve a fresh candidate and its complete source/archive binding."""

    source_archive = Path(source_archive)
    output = Path(output)
    with np.load(source_archive, allow_pickle=False) as saved:
        source = {key: saved[key] for key in saved.files}
    candidate = build_rounded_mechanical_geometry(source, target_edge_m)
    output.mkdir(parents=True, exist_ok=False)
    archive = output / "mechanical-geometry.npz"
    np.savez(archive, **candidate["arrays"])
    metadata = candidate["metadata"]
    metadata.update(
        source_archive=str(source_archive.resolve()),
        source_archive_sha256=file_sha256(source_archive),
        provider_sha256=file_sha256(__file__),
        archive=archive.name,
        archive_sha256=file_sha256(archive),
    )
    manifest = output / "mechanical-geometry.json"
    manifest.write_text(json.dumps(metadata, indent=2, allow_nan=False) + "\n")
    return manifest
