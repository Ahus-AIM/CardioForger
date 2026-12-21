"""Local affine motion blends and ordered complete leaflet intersections."""

import numpy as np
from scipy.spatial import cKDTree


def curve_connectivity(components):
    """Separate persistent point IDs from the drawing order of current curves."""
    order = np.argsort(components, axis=-1, kind="stable")
    current = np.take_along_axis(components, order, axis=-1)
    connected = (np.diff(current, axis=-1) == 0) & (current[..., :-1] >= 0)
    return order, connected


class LocalMotionBlend:
    """Moving least squares over nearby myocardial nodes, reproducing affine motion.

    Signed shape weights reproduce the query position, including wall boundaries.
    They describe motion interpolation, not tetrahedral tissue membership.
    """

    def __init__(self, vertices, cells, neighbours=32):
        self.vertices = vertices
        self.ids = np.unique(cells)
        self.tree = cKDTree(vertices[self.ids])
        self.count = min(neighbours, len(self.ids))

    def attach(self, points):
        distance, ids = self.tree.query(points, k=self.count)
        nodes = self.ids[ids]
        scale = np.maximum(distance[:, min(7, self.count - 1)], 0.003)
        offset = (self.vertices[nodes] - points[:, None]) / scale[:, None, None]
        basis = np.concatenate((np.ones((*nodes.shape, 1)), offset), axis=-1)
        # Compact C2 kernel vanishes at the neighbour-set boundary; a Gaussian
        # truncated at k neighbors would jump when the kth node changes.
        radius = np.maximum(distance[:, -1], 0.003) * (1 + 1e-6)
        q = np.minimum(distance / radius[:, None], 1)
        radial = (1 - q) ** 4 * (4 * q + 1)
        moment = np.einsum("ni,nij,nik->njk", radial, basis, basis)
        target = np.broadcast_to([1.0, 0.0, 0.0, 0.0], (len(points), 4))
        coefficient = np.einsum("nij,nj->ni", np.linalg.pinv(moment, rcond=1e-12), target)
        weights = radial * np.einsum("nij,nj->ni", basis, coefficient)
        reconstruction = np.einsum("ni,nij->nj", weights, self.vertices[nodes])
        if not np.allclose(reconstruction, points, atol=1e-9, rtol=0):
            raise ValueError("Myocardial neighbourhood cannot reproduce the tracking location")
        return nodes, weights


def leaflet_coverage(
    predicted,
    vertices,
    triangles,
    face_ids,
    probe,
    components,
    *,
    support=None,
    return_components=False,
):
    """Constrain persistent IDs to ordered leaflets, including both curve ends.

    Closest arc coordinates retain advection, while isotonic regression prevents
    crossings/coalescence. Endpoint IDs follow current section ends. Distinct
    slice components are assigned one to one and never bridged.
    """
    from scipy.optimize import linear_sum_assignment

    from cardioforger.components.echo_valve_trackers import leaflet_grid

    if support is None:
        support = {}
    if "grid" not in support:
        support["grid"] = leaflet_grid(vertices, triangles, face_ids, probe, count=600)
    grid = support["grid"]
    if grid is None:
        absent = np.full_like(predicted, np.nan)
        return (absent, np.full(len(predicted), -1, int)) if return_components else absent
    curve = np.einsum("ij,ijk->ik", grid["barycentric_weights"], vertices[grid["node_ids"]])
    groups = [np.flatnonzero(components == c) for c in np.unique(components)]
    pieces = [curve[grid["component_id"] == c] for c in np.unique(grid["component_id"])]
    if len(groups) != len(pieces):
        # New cut components appear/disappear as a folded leaflet crosses the
        # plane. Allocate at least two existing IDs per current piece by minimum
        # displacement, exposing the resulting support exchange in corrections.
        seeds = leaflet_grid(vertices, triangles, face_ids, probe, count=len(predicted))
        seed_xyz = np.einsum(
            "ij,ijk->ik", seeds["barycentric_weights"], vertices[seeds["node_ids"]]
        )
        rows, columns = linear_sum_assignment(
            np.linalg.norm(predicted[:, None] - seed_xyz[None], axis=-1)
        )
        current = np.empty(len(predicted), int)
        current[rows] = seeds["component_id"][columns]
        groups = [np.flatnonzero(current == c) for c in np.unique(current)]
    cost = np.array(
        [
            [np.linalg.norm(predicted[g, None] - p[None], axis=-1).min(1).mean() for p in pieces]
            for g in groups
        ]
    )
    output = np.full_like(predicted, np.nan)
    output_components = np.full(len(predicted), -1, int)
    for group, piece in zip(*linear_sum_assignment(cost), strict=True):
        ids, line = groups[group], pieces[piece]
        if len(ids) < 2:
            continue
        endpoints = predicted[ids[[0, -1]]]
        if np.linalg.norm(endpoints - line[[0, -1]]) > np.linalg.norm(endpoints - line[[-1, 0]]):
            line = line[::-1]
        delta = np.diff(line, axis=0)
        length = np.linalg.norm(delta, axis=-1)
        valid = length > 1e-12
        start, delta, length = line[:-1][valid], delta[valid], length[valid]
        arc = np.r_[0.0, length.cumsum()]
        alpha = np.clip(
            np.einsum("nsi,si->ns", predicted[ids, None] - start[None], delta) / length[None] ** 2,
            0,
            1,
        )
        candidates = start[None] + alpha[..., None] * delta
        nearest = np.argmin(np.sum((predicted[ids, None] - candidates) ** 2, axis=-1), axis=1)
        s = arc[nearest] + alpha[np.arange(len(ids)), nearest] * length[nearest]
        # Keep a small positive separation, without redistributing all points.
        from scipy.optimize import isotonic_regression

        gap = min(0.00002, arc[-1] / (4 * (len(ids) - 1)))
        offsets = gap * np.arange(len(ids))
        upper = arc[-1] - offsets[-1]
        values = np.clip(s - offsets, 0, upper)
        values[0], values[-1] = 0, upper
        values = isotonic_regression(values).x + offsets
        # Whole-curve coverage: constrain the largest unsampled interval to
        # twice the mean spacing. Blend only as far as this bound requires;
        # ordinary nonuniform material advection is retained verbatim.
        mean_gap = arc[-1] / (len(ids) - 1)
        largest_gap = np.max(np.diff(values))
        if largest_gap > 2 * mean_gap:
            amount = (largest_gap - 2 * mean_gap) / (largest_gap - mean_gap)
            values = (1 - amount) * values + amount * np.linspace(0, arc[-1], len(ids))
        j = np.minimum(np.searchsorted(arc, values, side="right") - 1, len(length) - 1)
        output[ids] = start[j] + ((values - arc[j]) / length[j])[:, None] * delta[j]
        output_components[ids] = piece
    # Dense chord interpolation can bridge a native corner by microns; return
    # onto the exact same leaflet mesh, never onto a neighboring leaflet.
    from cardioforger.components.echo_inplane_trackers import (
        closest_on_segments,
        plane_segments,
    )

    finite = np.isfinite(output).all(-1)
    output[finite] = closest_on_segments(
        output[finite], plane_segments(vertices, triangles[face_ids], probe)
    )[0]
    return (output, output_components) if return_components else output
