"""Optional CPU-only containing-tetrahedron preparation, never a nearest fallback."""

from dataclasses import dataclass

import numpy as np

# Only source-documented anatomical families are admitted. An unrecognized tag
# needs an explicit reviewed policy, rather than inference from an ionic model.
FORWARD_COMPATIBILITY = {
    30: (1, 2, 3),
    31: (1, 2, 3),
    32: (32, 33, 72, 73, 74, 75, 76, 77, 78, 79, 80),
    33: (32, 33, 72, 73, 74, 75, 76, 77, 78, 79, 80),
}


@dataclass
class ContainingForwardMapping:
    points: np.ndarray
    weights: np.ndarray
    elements: np.ndarray
    distances: np.ndarray
    mapped: np.ndarray
    ambiguous: np.ndarray
    unknown_material: np.ndarray
    containing_count: np.ndarray
    compatible_count: np.ndarray
    summary: dict


def containing_tetrahedron_mapping(
    ep_nodes,
    ep_cells,
    mechanical_centers,
    ep_materials,
    mechanical_materials,
    *,
    tolerance=1e-10,
    workers=1,
):
    """Find all containing candidates, keep signed weights, expose every miss.

    Positions must already share units. Each tetrahedron's center/radius sphere
    contains its convex hull; a point KD-tree queried by *every* sphere therefore
    guarantees candidate coverage, unlike a fixed nearest-k search. The radius
    also covers the explicit barycentric tolerance band. All arithmetic promotes
    input coordinates to FP64 before subtraction. Multiple containing material
    tags, including tags within one family, are blocking ambiguity.
    """
    from scipy.spatial import cKDTree

    if not np.isfinite(tolerance) or not 0 <= tolerance <= 1e-5:
        raise ValueError("forward tolerance must be finite and between 0 and 1e-5")
    if workers < 1:
        raise ValueError("forward mapping workers must be positive")
    nodes, queries = (np.asarray(x, dtype=np.float64) for x in (ep_nodes, mechanical_centers))
    cells = np.asarray(ep_cells)
    materials, target_materials = (np.asarray(x) for x in (ep_materials, mechanical_materials))
    if (
        nodes.ndim != 2
        or nodes.shape[1] != 3
        or queries.ndim != 2
        or queries.shape[1] != 3
        or not np.isfinite(nodes).all()
        or not np.isfinite(queries).all()
    ):
        raise ValueError("forward mapping coordinates must be finite (count, 3) arrays")
    if (
        cells.ndim != 2
        or cells.shape[1] != 4
        or not np.issubdtype(cells.dtype, np.integer)
        or not len(cells)
        or cells.min() < 0
        or cells.max() >= len(nodes)
    ):
        raise ValueError("forward mapping requires valid tetrahedral connectivity")
    if (
        materials.shape != (len(cells),)
        or target_materials.shape != (len(queries),)
        or not np.isfinite(materials).all()
        or not np.isfinite(target_materials).all()
        or not np.equal(materials, np.floor(materials)).all()
        or not np.equal(target_materials, np.floor(target_materials)).all()
    ):
        raise ValueError("forward mapping requires explicit integer cell/target material tags")
    materials, target_materials = materials.astype(np.int64), target_materials.astype(np.int64)
    count = len(queries)
    selected = np.full(count, -1, dtype=np.int64)
    weights = np.zeros((count, 4), dtype=np.float64)
    depth = np.full(count, -np.inf)
    canonical = np.full((count, 4), np.iinfo(np.int64).max, dtype=np.int64)
    containing = np.zeros(count, dtype=np.int64)
    compatible = np.zeros(count, dtype=np.int64)
    lowest = np.full(count, np.iinfo(np.int64).max, dtype=np.int64)
    highest = np.full(count, -1, dtype=np.int64)
    known = np.unique(np.concatenate(list(FORWARD_COMPATIBILITY.values())))
    unknown = ~np.isin(target_materials, list(FORWARD_COMPATIBILITY))
    tree = cKDTree(queries)
    for begin in range(0, len(cells), 125_000):
        local_cells = cells[begin : begin + 125_000]
        tetrahedra = nodes[local_cells]
        edges = (tetrahedra[:, 1:] - tetrahedra[:, :1]).transpose(0, 2, 1)
        determinants = np.linalg.det(edges)
        if not np.isfinite(determinants).all() or (determinants == 0).any():
            raise ValueError("forward source contains degenerate/nonfinite tetrahedra")
        centers = tetrahedra.mean(1)
        radius = np.linalg.norm(tetrahedra - centers[:, None], axis=2).max(1)
        nearby = tree.query_ball_point(
            centers, radius * (1 + 8 * tolerance + 1e-12), workers=workers
        )
        counts = np.fromiter((len(ids) for ids in nearby), dtype=np.int64)
        if not counts.sum():
            continue
        local = np.repeat(np.arange(len(local_cells)), counts)
        ids = np.concatenate([ids for ids in nearby if len(ids)]).astype(np.int64)
        tail = np.linalg.solve(edges[local], (queries[ids] - tetrahedra[local, 0])[..., None])[
            ..., 0
        ]
        bary = np.column_stack((1 - tail.sum(1), tail))
        inside = np.isfinite(bary).all(1) & (bary.min(1) >= -tolerance)
        inside &= bary.max(1) <= 1 + tolerance
        ids, local, bary = ids[inside], local[inside], bary[inside]
        source = materials[begin + local]
        np.add.at(containing, ids, 1)
        np.minimum.at(lowest, ids, source)
        np.maximum.at(highest, ids, source)
        np.logical_or.at(unknown, ids, ~np.isin(source, known))
        allowed = np.zeros(len(ids), dtype=bool)
        for label, labels in FORWARD_COMPATIBILITY.items():
            allowed |= (target_materials[ids] == label) & np.isin(source, labels)
        ids, local, bary = ids[allowed], local[allowed], bary[allowed]
        np.add.at(compatible, ids, 1)
        if not len(ids):
            continue
        candidate_depth = bary.min(1)
        candidate_canonical = np.sort(local_cells[local], axis=1)
        order = np.lexsort((*candidate_canonical.T[::-1], -candidate_depth, ids))
        ids, local, bary = (a[order] for a in (ids, local, bary))
        candidate_depth, candidate_canonical = (
            a[order] for a in (candidate_depth, candidate_canonical)
        )
        first = np.r_[True, np.diff(ids) != 0]
        ids, local, bary = ids[first], local[first], bary[first]
        candidate_depth, candidate_canonical = candidate_depth[first], candidate_canonical[first]
        smaller = np.zeros(len(ids), dtype=bool)
        equal = np.ones(len(ids), dtype=bool)
        for column in range(4):
            smaller |= equal & (candidate_canonical[:, column] < canonical[ids, column])
            equal &= candidate_canonical[:, column] == canonical[ids, column]
        better = (candidate_depth > depth[ids]) | ((candidate_depth == depth[ids]) & smaller)
        ids, local, bary = ids[better], local[better], bary[better]
        selected[ids], weights[ids] = begin + local, bary
        depth[ids], canonical[ids] = candidate_depth[better], candidate_canonical[better]
    ambiguous = (containing > 0) & (lowest != highest)
    mapped = (selected >= 0) & ~ambiguous & ~unknown
    points = cells[np.maximum(selected, 0)].copy()
    distances = np.full(count, np.inf)
    chosen = selected >= 0
    distances[chosen] = np.linalg.norm(nodes[points[chosen]].mean(1) - queries[chosen], axis=1)
    summary = {
        "queries": count,
        "mapped": int(mapped.sum()),
        "unmatched": int((~mapped).sum()),
        "no_containing_tetrahedron": int((containing == 0).sum()),
        "incompatible_only": int(((containing > 0) & (compatible == 0)).sum()),
        "material_ambiguous": int(ambiguous.sum()),
        "unknown_material_queries": int(unknown.sum()),
        "unknown_source_material_tags": np.setdiff1d(np.unique(materials), known).tolist(),
    }
    return ContainingForwardMapping(
        points,
        weights,
        selected,
        distances,
        mapped,
        ambiguous,
        unknown,
        containing,
        compatible,
        summary,
    )
