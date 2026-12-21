"""One shell geometry source for flow, imaging and inspection.

Local shell poses have fixed supports. Their rigid annular registration is explicit
here; sharing that geometry does not supply native support mechanics.
"""

from dataclasses import dataclass

import numpy as np


def registered_shell_positions(local, definition, source):
    """Distance-preserving local-template registration in the moving annular frame."""
    ids, weights = definition.annulus.source_node_ids, definition.annulus.weights
    reference = (definition.reference_source_nodes_m[ids] * weights[..., None]).sum(1)
    target = (source[ids] * weights[..., None]).sum(1)
    a, b = reference - reference.mean(0), target - target.mean(0)
    u, _, vh = np.linalg.svd(a.T @ b)
    rotation = u @ np.diag([1, 1, np.linalg.det(u @ vh)]) @ vh
    annulus = definition.vertices_m[definition.annulus.vertex_ids]
    normal = definition.pressure_normal / np.linalg.norm(definition.pressure_normal)
    x = np.linalg.svd(annulus - annulus.mean(0), full_matrices=False)[2][0]
    x = x - np.dot(x, normal) * normal
    x /= np.linalg.norm(x)
    x *= 1 if x[np.argmax(abs(x))] >= 0 else -1
    frame = np.stack((x, np.cross(normal, x), normal)) @ rotation
    center = target.mean(0) + (annulus.mean(0) - reference.mean(0)) @ rotation
    return np.asarray(local) @ frame + center


def register_local_shell(local, anchors, definition, source, correction=None):
    """World points of a local fixed-support shell and its chord anchors.

    The single registration used by display readers and the beat-record writer:
    optional recorded rigid placement correction (``local' = local @ R + t``)
    followed by :func:`registered_shell_positions`. Returns ``(vertices, anchors)``.
    """
    both = np.concatenate((local, anchors))
    if correction is not None:
        rotation, translation = correction
        both = both @ rotation + translation
    world = registered_shell_positions(both, definition, source)
    return world[: len(local)], world[len(local) :]


@dataclass(frozen=True)
class ShellSurface:
    name: str
    time_s: float
    vertices_m: np.ndarray
    triangles: np.ndarray
    triangle_thickness_m: np.ndarray
    chord_anchors_m: np.ndarray
    chord_edges: np.ndarray
    provenance: dict
