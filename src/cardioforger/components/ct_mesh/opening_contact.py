"""Mouth zones of declared vessel openings: epicardial faces that form no pad contact pairs.

A vessel occupies the outer mouth of a vein-entry bore, so pad pressure on the epicardial faces
around that mouth is not physical. Those faces are also where the bore stage leaves a flared
mouth whose normals meet the pad almost tangentially: the pad contact's gap along the master
normal is near-singular there, and Newton cycles in the contact start-up (case 250 v4/v5 bores).

Rule, from each opening alone: an opening is a connected component of the wall surface
``wall_ids`` (bore walls: 2401 vein entries, 2404 coronary ostia) that meets the master surface (160) along a rim loop. Its
radius is the mean distance of the rim nodes from their centroid; its zone is every master
face with a vertex within ``margin = max(min_margin_mm, margin_factor * radius)`` of the rim
(distance to the rim's segments). The zone is an explicit, recorded input of the case
(``case.json`` ``contact_master_exclusion``): the rule, every opening with its rim, radius,
margin, face count and area, and the excluded faces as node triples. Nothing is excluded for a
mesh without such walls.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

MASTER_SURFACE = 160
FORMAT = "opening-mouth-contact-exclusion-v1"


@dataclass(frozen=True)
class MouthRule:
    wall_ids: tuple = (2401, 2404)  # vein-entry bores, coronary ostia (openings.py)
    master_id: int = MASTER_SURFACE
    margin_factor: float = 1.0  # margin = max(min_margin_mm, margin_factor * rim radius)
    min_margin_mm: float = 2.0


def _edges(triangles):
    return np.sort(
        np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
    )


def _area(x):
    return 0.5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)


def _components(triangles):
    if not len(triangles):
        return np.zeros(0, np.int64), 0
    t = np.arange(len(triangles))
    # triangles sharing an edge are connected
    edges = _edges(triangles)
    owner = np.tile(t, 3)
    key = edges[:, 0] * (triangles.max() + 1) + edges[:, 1]
    order = np.argsort(key, kind="stable")
    same = key[order][1:] == key[order][:-1]
    a, b = owner[order][1:][same], owner[order][:-1][same]
    graph = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(t), len(t)))
    count, labels = connected_components(graph, directed=False)
    return labels, count


def _edge_set(triangles):
    return {tuple(v) for v in _edges(triangles).tolist()}


def _segment_distance(points, a, b):
    """Distance of each point (P, 3) to the nearest of the segments a-b (S, 3)."""
    ab = b - a
    t = np.einsum("psk,sk->ps", points[:, None] - a[None], ab) / np.maximum((ab * ab).sum(1), 1e-30)
    t = np.clip(t, 0.0, 1.0)
    foot = a[None] + t[..., None] * ab[None]
    return np.linalg.norm(points[:, None] - foot, axis=2).min(1)


def mouth_exclusion(nodes_m, triangles, surface_ids, rule: MouthRule | None = None, faces=None):
    """The recorded exclusion of ``rule`` on a mesh (nodes in metres, the reference geometry).

    ``faces`` (V, 3 node ids) replaces the master surface as the set the zones are cut from; the
    openings (rims on the master surface 160) are the same. It serves another master surface than
    160, such as the outer patch of the fixed sac, whose faces can belong to the fat over a bore."""
    rule = MouthRule() if rule is None else rule
    nodes_mm = np.asarray(nodes_m, np.float64) * 1e3
    triangles = np.asarray(triangles, np.int64)
    surface_ids = np.asarray(surface_ids, np.int64)
    master_rows = np.nonzero(surface_ids == rule.master_id)[0]
    master_edges = _edge_set(triangles[master_rows]) if len(master_rows) else set()
    master = triangles[master_rows] if faces is None else np.asarray(faces, np.int64)
    excluded = np.zeros(len(master), bool)
    openings = []
    for wall_id in rule.wall_ids:
        wall = triangles[surface_ids == wall_id]
        labels, count = _components(wall)
        for c in range(count):
            part = wall[labels == c]
            rim = np.array(sorted(_edge_set(part) & master_edges), np.int64).reshape(-1, 2)
            if not len(rim):
                continue
            rim_nodes = np.unique(rim)
            centre = nodes_mm[rim_nodes].mean(0)
            radius = float(np.linalg.norm(nodes_mm[rim_nodes] - centre, axis=1).mean())
            margin = max(rule.min_margin_mm, rule.margin_factor * radius)
            near = np.linalg.norm(nodes_mm[master].reshape(-1, 3) - centre, axis=1).reshape(-1, 3)
            candidates = np.nonzero(near.min(1) < margin + 2 * radius + 1e-9)[0]
            zone = np.zeros(len(master), bool)
            if len(candidates):
                vertices = nodes_mm[master[candidates]].reshape(-1, 3)
                d = _segment_distance(vertices, nodes_mm[rim[:, 0]], nodes_mm[rim[:, 1]])
                zone[candidates[(d.reshape(-1, 3) <= margin).any(1)]] = True
            area = float(_area(nodes_mm[master[zone]]).sum())
            openings.append(
                {
                    "wall_id": int(wall_id),
                    "rim_nodes": rim_nodes.tolist(),
                    "rim_centre_mm": centre.round(4).tolist(),
                    "rim_radius_mm": radius,
                    "margin_mm": margin,
                    "faces": int(zone.sum()),
                    "area_mm2": area,
                }
            )
            excluded |= zone
    areas = _area(nodes_mm[master]) if len(master) else np.zeros(0)
    return {
        "format": FORMAT,
        "rule": asdict(rule),
        "openings": openings,
        "excluded_faces": int(excluded.sum()),
        "master_faces": len(master),
        "excluded_area_mm2": float(areas[excluded].sum()),
        "master_area_mm2": float(areas.sum()),
        "triangles": np.sort(master[excluded], 1).tolist(),
    }
