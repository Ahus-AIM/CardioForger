"""Canonical material-geometry identity shared by shell dynamics and readers."""

import hashlib
import json

import numpy as np

GEOMETRY_ARRAYS = {
    "reference_vertices_m": "<f8",
    "triangles": "<i8",
    "leaflet": "<i8",
    "fixed": "?",
    "chords": "<i8",
    "chord_anchors_m": "<f8",
    "chord_rest_m": "<f8",
    "triangle_thickness_m": "<f8",
}


def shell_geometry_identity(arrays):
    """Hash physical arrays in declared SI units, independent of archive encoding."""
    digest = hashlib.sha256(b"shell-material-geometry-v1")
    for name, dtype in GEOMETRY_ARRAYS.items():
        array = np.ascontiguousarray(arrays[name], dtype=dtype)
        digest.update(json.dumps([name, list(array.shape), dtype]).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def shell_geometry_arrays(mesh, vertex_thickness):
    """Describe actual geometry; never regenerate a preset in a consumer."""
    return {
        "reference_vertices_m": mesh.vertices,
        "triangles": mesh.triangles,
        "leaflet": mesh.leaflet_of_triangle,
        "fixed": mesh.fixed,
        "chords": mesh.chords,
        "chord_anchors_m": mesh.chord_anchors,
        "chord_rest_m": mesh.chord_rest_m,
        "triangle_thickness_m": np.asarray(vertex_thickness)[mesh.triangles].mean(1),
    }
