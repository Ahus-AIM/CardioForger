"""Measurements of the surround pad (labels 60/61, inner face 161) against the heart.

Shared by the pad builder (``pad.py``) and the mesh contract (``contract.py``, stage ``case``).
Only numpy/scipy: no solver import. Lengths are metres.

The contact criterion reproduces the search of ``ContactBoundary`` (``mechanics/boundary.py``):
each master triangle (surface 160) has three quadrature points with shape weights 2/3, 1/6, 1/6;
a point matches a slave triangle (161) when its projection along the master face normal falls
inside the slave triangle (the same twice-area test, absolute tolerance 1e-6 m^2), the
distance along the normal is at most ``max_distance`` (8 mm) and the slave normal has a positive
cosine with the master normal. ``tests/test_ct_mesh_pad.py`` compares it with the solver class.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .fat_budget import FAT
from .tetmesh import face_keys

MAX_DISTANCE = 8e-3
AREA_TOLERANCE = 1e-6
SHAPE = np.full((3, 3), 1 / 6) + np.eye(3) * 0.5  # rows: quadrature weights over (a, b, c)


def triangle_normals(nodes, triangles):
    """Unit normals and areas of triangles (right-hand rule)."""
    p = nodes[triangles]
    normal = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    length = np.linalg.norm(normal, axis=1)
    return normal / np.maximum(length, 1e-300)[:, None], length / 2


def _dot(a, b):
    """Row-wise 3D dot product in xyz order."""
    return a[:, 0] * b[:, 0] + a[:, 1] * b[:, 1] + a[:, 2] * b[:, 2]


def _cross_length(a, b):
    """Lengths of 3D cross products without assembling a temporary matrix."""
    x = a[:, 1] * b[:, 2] - a[:, 2] * b[:, 1]
    y = a[:, 2] * b[:, 0] - a[:, 0] * b[:, 2]
    z = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
    return np.sqrt(x * x + y * y + z * z)


def contact_matches(
    nodes, master, slave, *, max_distance=MAX_DISTANCE, minimum_cosine=0.0, rule="first"
):
    """Per master quadrature point: matched slave triangle (or -1) and the signed gap.

    Returns ``(match, gap)`` of shape ``(len(master), 3)``; ``gap`` is the signed distance along
    the master normal to the slave plane (positive = slave in front of the master face), NaN when
    unmatched. ``rule="first"`` returns the first valid slave in source order, which is what the
    solver's initial search accepts (``ContactBoundary`` docstring); ``rule="nearest"`` the valid
    slave with the smallest ``|gap|``.
    """
    nodes = np.asarray(nodes, dtype=np.float64)
    master, slave = np.asarray(master), np.asarray(slave)
    match = np.full((len(master), 3), -1, np.int64)
    gap = np.full((len(master), 3), np.nan)
    if not len(master) or not len(slave):
        return match, gap
    mn, _ = triangle_normals(nodes, master)
    sn, _ = triangle_normals(nodes, slave)
    points = np.einsum("qi,mic->mqc", SHAPE, nodes[master])
    sp = nodes[slave]
    centre = sp.mean(1)
    radius = np.linalg.norm(sp - centre[:, None], axis=2).max(1).max() + 1e-3
    tree = cKDTree(centre)
    flat = points.reshape(-1, 3)
    owner = np.repeat(np.arange(len(master)), 3)
    twice = np.linalg.norm(np.cross(sp[:, 1] - sp[:, 0], sp[:, 2] - sp[:, 0]), axis=1)
    best = np.full(len(flat), np.inf)
    found = np.full(len(flat), -1, np.int64)
    best_gap = np.full(len(flat), np.nan)
    # Query both trees together. The radius is unchanged. The sparse
    # pairs are unordered, so explicitly break equal gaps by source index.
    candidates = cKDTree(flat).sparse_distance_matrix(
        tree, max_distance + radius, output_type="ndarray"
    )
    point, tri = candidates["i"], candidates["j"]
    # Select by cosine and plane distance before gathering the three
    # corners of each triangle. Keep xyz sums in their original order.
    for lo in range(0, len(point), 64_000):
        s = slice(lo, lo + 64_000)
        pi, ti = point[s], tri[s]
        p = flat[pi]
        n = mn[owner[pi]]
        normal = sn[ti]
        denominator = _dot(n, normal)
        with np.errstate(divide="ignore", invalid="ignore"):
            distance = _dot(sp[ti, 0] - p, normal) / denominator
        valid = np.flatnonzero((np.abs(distance) <= max_distance) & (denominator > minimum_cosine))
        ip = p[valid] + distance[valid, None] * n[valid]
        a, b, c = (sp[ti[valid], j] - ip for j in range(3))
        areas = _cross_length(a, b) + _cross_length(b, c) + _cross_length(a, c)
        ok = valid[np.abs(areas - twice[ti[valid]]) < AREA_TOLERANCE]
        q, t, g = pi[ok], ti[ok], distance[ok]
        key = t if rule == "first" else np.abs(g)
        order = np.lexsort((t, key, q))
        sorted_q = q[order]
        head = np.ones(len(order), bool)
        head[1:] = sorted_q[1:] != sorted_q[:-1]
        pick = order[head]
        previous = best[q[pick]]
        earlier = (key[pick] == previous) & (t[pick] < found[q[pick]])
        pick = pick[(key[pick] < previous) | earlier]
        best[q[pick]], found[q[pick]], best_gap[q[pick]] = key[pick], t[pick], g[pick]
    match = found.reshape(-1, 3)
    gap = best_gap.reshape(-1, 3)
    return match, gap


def barycentric(points, triangles_xyz):
    """Barycentric coordinates (n, 3) of points in the planes of triangles (n, 3, 3)."""
    a, b, c = triangles_xyz[:, 0], triangles_xyz[:, 1], triangles_xyz[:, 2]
    v0, v1, v2 = b - a, c - a, points - a
    d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
    d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
    denominator = d00 * d11 - d01 * d01
    v = (d11 * d20 - d01 * d21) / denominator
    w = (d00 * d21 - d01 * d20) / denominator
    return np.stack([1 - v - w, v, w], axis=1)


def contact_pairs(nodes, master, slave, **kwargs):
    """Matched quadrature points as a table: master face, quadrature slot, slave triangle, signed
    gap along the master normal and the barycentric coordinates of the hit point."""
    nodes = np.asarray(nodes, dtype=np.float64)
    match, gap = contact_matches(nodes, master, slave, **kwargs)
    face, slot = np.nonzero(match >= 0)
    triangle = match[face, slot]
    mn, _ = triangle_normals(nodes, np.asarray(master))
    point = np.einsum("qi,mic->mqc", SHAPE, nodes[np.asarray(master)])[face, slot]
    hit = point + gap[face, slot][:, None] * mn[face]
    return {
        "face": face,
        "slot": slot,
        "triangle": triangle,
        "gap": gap[face, slot],
        "barycentric": barycentric(hit, nodes[np.asarray(slave)][triangle]),
        "master_normal": mn[face],
    }


LAUNCH_MINIMUM_COSINE = 0.1  # the default launch's contact-minimum-cosine (first_beat.py)
GAP_LIMIT_MM = 4.0
SULCUS_WIDTH_M = 0.010  # 160 faces with another wall of the heart this near along their normal
# (a sulcus or crevice) carry no pad when ``PadParameters.sulcus_width_m``


def _solver_pairs(nodes, master, slave, fixed, minimum_cosine):
    """The master faces the solver keeps and their matched slave triangle and signed gap per
    quadrature point (``fixed``: bool per node, master faces carrying one are dropped)."""
    master = np.asarray(master)
    if fixed is not None:
        master = master[~np.asarray(fixed)[master].any(axis=1)]
    match, gap = contact_matches(nodes, master, slave, minimum_cosine=minimum_cosine)
    return master, match, gap


def gap_statistics(
    nodes, master, slave, fixed=None, *, minimum_cosine=LAUNCH_MINIMUM_COSINE, solved=None
):
    """Gap distribution of the matched pairs the solver would start with.

    The solver drops master faces that carry a fixed node (``fixed``: bool per node) and accepts
    the first valid slave in source order (``contact_matches``, identical to ``ContactBoundary`` on
    a real case). Returns |gap| percentiles in mm and the count above ``GAP_LIMIT_MM``.
    ``solved``: ``_solver_pairs`` of these same arguments, when the caller has it."""
    nodes = np.asarray(nodes, dtype=np.float64)
    master, match, gap = solved or _solver_pairs(nodes, master, slave, fixed, minimum_cosine)
    g = np.abs(gap[match >= 0]) * 1e3
    if not g.size:
        return {"pairs": 0}
    return {
        "master_faces": len(master),
        "pairs": int(g.size),
        "abs_gap_mm_median": float(np.median(g)),
        "abs_gap_mm_p99": float(np.percentile(g, 99)),
        "abs_gap_mm_p99_9": float(np.percentile(g, 99.9)),
        "abs_gap_mm_max": float(g.max()),
        "signed_gap_mm_median": float(np.median(gap[match >= 0]) * 1e3),
        "pairs_above_4mm": int((g > GAP_LIMIT_MM).sum()),
        "fraction_above_4mm": float((g > GAP_LIMIT_MM).mean()),
        "minimum_cosine": minimum_cosine,
    }


def contact_statistics(nodes, master, slave, groups=None, precomputed=None, **kwargs):
    """Area-weighted coverage of the master surface and the gap distribution of matched points;
    ``groups``: optional label per master face for a coverage per group."""
    nodes = np.asarray(nodes, dtype=np.float64)
    match, gap = (
        precomputed if precomputed is not None else contact_matches(nodes, master, slave, **kwargs)
    )
    _, area = triangle_normals(nodes, np.asarray(master))
    matched = match >= 0
    total = area.sum() * 1e4
    weight = np.repeat(area[:, None] / 3, 3, axis=1)
    coverage = float(weight[matched].sum() / max(weight.sum(), 1e-300))
    full = float(area[matched.all(1)].sum() / max(area.sum(), 1e-300))
    g = gap[matched] * 1e3
    pct = [0, 5, 50, 95, 100]
    by_group = None
    if groups is not None:
        by_group = {
            int(g): float(
                weight[matched][np.repeat(groups == g, 3).reshape(-1, 3)[matched]].sum()
                / weight[np.repeat(groups == g, 3).reshape(-1, 3)].sum()
            )
            for g in np.unique(groups)
        }
    return {
        "master_area_cm2": float(total),
        "coverage_by_owner_label": by_group,
        "coverage_area_fraction": coverage,
        "faces_fully_matched_area_fraction": full,
        "matched_gap_mm_percentiles_0_5_50_95_100": (
            [round(float(v), 3) for v in np.percentile(g, pct)] if g.size else None
        ),
        "matched_abs_gap_mm_percentiles_50_95": (
            [round(float(v), 3) for v in np.percentile(np.abs(g), [50, 95])] if g.size else None
        ),
    }


def surface_gap(nodes, master, slave, *, per_face=16, seed=0):
    """Distance of slave face centroids to the master surface (nearest of ``per_face`` random
    samples per master face) and the signed distance along that master face's normal."""
    nodes = np.asarray(nodes, dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, _ = triangle_normals(nodes, master)
    w = rng.dirichlet([1, 1, 1], (len(master), per_face))
    samples = (w[..., None] * nodes[master][:, None]).sum(2).reshape(-1, 3)
    owner = np.repeat(np.arange(len(master)), per_face)
    centroid = nodes[slave].mean(1)
    distance, i = cKDTree(samples).query(centroid)
    signed = ((centroid - samples[i]) * n[owner[i]]).sum(1)
    pct = [0, 5, 50, 95, 100]
    return {
        "slave_to_master_mm_percentiles_0_5_50_95_100": [
            round(float(v) * 1e3, 3) for v in np.percentile(distance, pct)
        ],
        "signed_along_master_normal_mm_percentiles_0_5_50_95_100": [
            round(float(v) * 1e3, 3) for v in np.percentile(signed, pct)
        ],
    }


def _barycentric_inverse(nodes, cells):
    p = nodes[cells]
    m = np.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], axis=2)
    return np.linalg.inv(m), p[:, 0]


class _CellSearch:
    """The centroid search structure of ``points_in_cells`` for one set of cells.

    The cells are binned by the size of their circumscribed sphere (doubling bins), one KD-tree of
    centroids per bin. A point inside a cell is within that cell's radius of its centroid, so the
    nearest ``neighbours`` centroids of a bin within the bin's largest radius contain every cell of
    the bin that holds the point, unless the bin has more centroids than that within reach (then
    that point is searched by radius). A cell far larger than its neighbors is therefore found
    however many small cells lie nearer to the point."""

    def __init__(self, nodes, cells, neighbours):
        corners = nodes[cells]
        self.centre = corners.mean(1)
        radius = np.linalg.norm(corners - self.centre[:, None], axis=2).max(1)
        self.inverse, self.origin = _barycentric_inverse(nodes, cells)
        self.k = neighbours
        grade = np.floor(np.log2(np.maximum(radius, 1e-300) / max(radius.min(), 1e-300))).astype(
            int
        )
        self.bins = []
        for g in np.unique(grade):
            ids = np.flatnonzero(grade == g)
            reach = float(radius[ids].max()) * (1 + 1e-6) + 1e-12
            self.bins.append((ids, cKDTree(self.centre[ids]), reach))

    def _inside(self, points, cell, tolerance):
        """Whether ``points`` (n, 3) lie in ``cell`` (n, m) (row-wise), (n, m)."""
        local = np.einsum("pkij,pkj->pki", self.inverse[cell], points[:, None] - self.origin[cell])
        lam = np.concatenate([1 - local.sum(2, keepdims=True), local], axis=2)
        return (lam >= -tolerance).all(2)

    def find(self, points, tolerance, chunk):
        result = np.full(len(points), -1, np.int64)
        for lo in range(0, len(points), chunk):
            p = points[lo : lo + chunk]
            best = np.full(len(p), np.inf)
            found = np.full(len(p), -1, np.int64)
            for ids, tree, reach in self.bins:
                k = min(self.k, len(ids))
                # Most samples are outside this size class. Reserve k columns
                # only for rows with a neighbor, then test real pairs only.
                active = np.flatnonzero(tree.query(p, distance_upper_bound=reach)[1] < len(ids))
                if not len(active):
                    continue
                distance, near = tree.query(p[active], k=k, distance_upper_bound=reach)
                distance, near = distance.reshape(-1, k), near.reshape(-1, k)
                row, slot = np.nonzero(near < len(ids))
                cell = ids[near[row, slot]]
                hit = self._inside(p[active[row]], cell[:, None], tolerance)[:, 0]
                # nonzero returns row-major order: the first hit in a row is
                # still the nearest, with ties resolved by the original query.
                at = np.flatnonzero(hit)
                at = at[np.r_[True, np.diff(row[at]) != 0]] if len(at) else at
                point = active[row[at]]
                d = distance[row[at], slot[at]]
                closer = d < best[point]
                best[point[closer]] = d[closer]
                found[point[closer]] = cell[at[closer]]
                if k < len(ids):  # a full list within reach: more centroids may lie within it
                    for i in active[near[:, -1] < len(ids)]:
                        more = ids[np.asarray(tree.query_ball_point(p[i], reach), dtype=np.int64)]
                        hit = self._inside(
                            p[i : i + 1].repeat(len(more), 0), more[:, None], tolerance
                        )[:, 0]
                        if hit.any():
                            d = np.linalg.norm(self.centre[more[hit]] - p[i], axis=1)
                            if d.min() < best[i]:
                                best[i], found[i] = d.min(), more[hit][d.argmin()]
            result[lo : lo + chunk] = found
        return result


def points_in_cells(points, nodes, cells, *, neighbours=64, tolerance=1e-9, chunk=2_000):
    """Index of the cell containing each point (-1 if none; of several, the one with the nearest
    centroid), exact: every size class of cell is searched to its own reach (``_CellSearch``);
    ``neighbours`` is the list length of one class before a point is searched by radius."""
    points = np.asarray(points, dtype=np.float64)
    if not len(cells) or not len(points):
        return np.full(len(points), -1, np.int64)
    return _CellSearch(nodes, cells, neighbours).find(points, tolerance, chunk)


class HeartTissue:
    """What ``overlap_samples`` needs of the heart cells alone: the cell search of
    ``points_in_cells`` and the sample tree of the heart's boundary. Both depend on the heart and
    not on the pad cells, so a pad build that samples many pad variants of one heart makes them once
    (``overlap_samples(..., heart=...)``); each is made when first asked for."""

    def __init__(self, nodes, cells):
        self.nodes, self.cells = nodes, cells
        self._search = self._surface = None
        self._previous = {}

    def find(self, points):
        """``points_in_cells(points, nodes, cells)`` with the default search."""
        points = np.asarray(points, dtype=np.float64)
        if not len(self.cells) or not len(points):
            return np.full(len(points), -1, np.int64)
        if self._search is None:
            self._search = _CellSearch(self.nodes, self.cells, 64)
        return self._search.find(points, 1e-9, 2_000)

    def find_lattices(self, samples):
        """Reuse the preceding trim round's containment for unchanged pad cells.

        Match the exact bytes of each cell's ordered lattice, independent of
        renumbering, thickness, or the number of cells removed in a round.
        """
        keys = [row.tobytes() for row in samples]
        found = np.empty(samples.shape[:2], np.int64)
        new = []
        for i, key in enumerate(keys):
            previous = self._previous.get(key)
            if previous is None:
                new.append(i)
            else:
                found[i] = previous
        if new:
            found[new] = self.find(samples[new].reshape(-1, 3)).reshape(len(new), -1)
        self._previous = dict(zip(keys, found, strict=True))
        return found.ravel()

    def surface_tree(self):
        """KD-tree of random samples of the boundary faces of the heart cells."""
        if self._surface is None:
            boundary = _boundary_faces(self.cells)
            rng = np.random.default_rng(0)
            w = rng.dirichlet([1, 1, 1], (len(boundary), 4))
            surface = (w[..., None] * self.nodes[boundary][:, None]).sum(2).reshape(-1, 3)
            self._surface = cKDTree(surface)
        return self._surface


def lattice(order=3):
    """Barycentric sample lattice of a tetrahedron (all points, boundary included)."""
    pts = [
        (i, j, k, order - i - j - k)
        for i in range(order + 1)
        for j in range(order + 1 - i)
        for k in range(order + 1 - i - j)
    ]
    return np.array(pts, dtype=np.float64) / order


def _boundary_faces(cells):
    faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    key = np.sort(faces, axis=1)
    n = int(cells.max()) + 1
    k = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
    _, inverse, count = np.unique(k, return_inverse=True, return_counts=True)
    return faces[count[inverse] == 1]


def overlap_samples(
    nodes, cells, labels, pad_labels, *, order=3, shrink=0.9, ignore_labels=(), heart=None
):
    """Sample points of every pad cell and what they lie in.

    Points: a barycentric lattice of each pad cell, contracted towards the centroid by ``shrink``
    so that points on the shared contact surface count as outside. Returns arrays over the
    samples: ``cell`` (index among the pad cells), ``hit`` (a heart cell contains the point),
    ``label`` (label of that heart cell, 0 if none) and ``depth`` (distance of an inside point to
    the nearest boundary face of the heart cells, 0 outside). Heart cells with a label in
    ``ignore_labels`` (the retired blood-passage proxies 38/39 of an older mesh) are not tissue and
    are left out. ``heart``: the ``HeartTissue`` of exactly those heart cells and their nodes, for a
    caller with many pad variants of one heart (made here when absent)."""
    pad = np.isin(labels, pad_labels)
    heart_ids = np.flatnonzero(~pad & ~np.isin(labels, ignore_labels))
    pad_cells = cells[pad]
    if heart is None:
        heart = HeartTissue(nodes, cells[heart_ids])
    elif len(heart.cells) != len(heart_ids):
        raise ValueError("the HeartTissue is not made of the heart cells of this mesh")
    bary = lattice(order) * shrink + 0.25 * (1 - shrink)
    samples = np.einsum("sb,cbx->csx", bary, nodes[pad_cells]).reshape(-1, 3)
    cell = np.repeat(np.arange(len(pad_cells)), len(bary))
    found = heart.find_lattices(samples.reshape(len(pad_cells), len(bary), 3))
    hit = found >= 0
    label = np.where(hit, labels[heart_ids[np.maximum(found, 0)]], 0)
    depth = np.zeros(len(samples))
    if hit.any():
        depth[hit] = heart.surface_tree().query(samples[hit])[0]
    return {"cell": cell, "hit": hit, "label": label, "depth": depth, "points": samples}


def pad_heart_overlap(nodes, cells, labels, pad_labels, *, ignore_labels=(), **kw):
    """How far the pad reaches into the heart, by sampling (see ``overlap_samples``): the fraction
    of pad samples inside the heart and the depth percentiles of those that are."""
    s = overlap_samples(nodes, cells, labels, pad_labels, ignore_labels=ignore_labels, **kw)
    hit, depth = s["hit"], s["depth"]
    return {
        "samples": len(hit),
        "fraction_inside_heart": float(hit.mean()),
        "depth_mm_percentiles_50_95_100_of_inside_samples": (
            [round(float(v) * 1e3, 3) for v in np.percentile(depth[hit], [50, 95, 100])]
            if hit.any()
            else None
        ),
        "max_depth_m": float(depth[hit].max()) if hit.any() else 0.0,
        "inside_by_heart_label": {
            int(a): int(b)
            for a, b in zip(*np.unique(s["label"][hit], return_counts=True), strict=True)
        },
    }


# ----------------------------------------------------------------------------- whole-pad record
EPICARDIAL_LABELS = (30, 31, 32, 33)
PAD_LABELS = (60, 61)
MASTER_SURFACE, PAD_FACE = 160, 161

THRESHOLDS = {
    "distance_coverage_min": 0.97,
    "contact_coverage_min": 0.95,
    "contact_abs_gap_p95_max_mm": 2.0,
    "slave_to_master_median_max_mm": 1.0,
    "overlap_max_depth_mm": 2.0,
    "overlap_max_fraction": 0.05,
    "pair_gap_median_max_mm": 0.2,
    "pair_gap_p99_max_mm": 1.2,
    "pair_gap_p99_9_max_mm": 4.5,
    "pair_fraction_above_4mm_max": 0.002,
    "height_split_min_agreement": 0.9,
    "node_cells_min": 3,
    "node_volume_fraction_min": 0.12,
    "node_volume_fraction_p5_min": 0.25,
    "node_outer_distance_p5_min_mm": 2.5,  # free node to the nearest outer-face node, p5
}


def landmarks(nodes, cells, labels, triangles, surface_ids):
    """Apex, mitral-ring center, unit axis apex to mitral and its length (m).

    mitral = mean node of the cells labeled 37; apex = node of the LV cavity surface (131)
    farthest from it (the measurement on main-root12 and the pad's height coordinate)."""
    ring = np.unique(cells[labels == 37])
    lv = np.unique(triangles[surface_ids == 131])
    if not len(ring) or not len(lv):
        raise ValueError("landmarks need the mitral ring (label 37) and the LV cavity (131)")
    mitral = nodes[ring].mean(0)
    apex = nodes[lv][np.argmax(np.linalg.norm(nodes[lv] - mitral, axis=1))]
    length = float(np.linalg.norm(mitral - apex))
    return apex, mitral, (mitral - apex) / length, length


def _on_chamber_wall(nodes, cells, labels, master):
    """Which faces of ``master`` are faces of cells labeled 30-33."""
    chosen = cells[np.isin(labels, EPICARDIAL_LABELS)]
    faces = chosen[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    n = len(nodes)
    return np.isin(face_keys(master, n), face_keys(faces, n))


def epicardial_master(nodes, cells, labels, triangles, surface_ids):
    """Surface 160 restricted to faces of cells labeled 30-33 (the pad is built against these)."""
    master = triangles[surface_ids == MASTER_SURFACE]
    return master[_on_chamber_wall(nodes, cells, labels, master)]


def open_master(nodes, cells, labels, triangles, surface_ids):
    """``epicardial_master`` without the faces of a sulcus or crevice (``SULCUS_WIDTH_M``)."""
    epicardial = epicardial_master(nodes, cells, labels, triangles, surface_ids)
    if SULCUS_WIDTH_M <= 0:
        return epicardial
    free = free_path(nodes, cells, labels, epicardial, reach=SULCUS_WIDTH_M)
    return epicardial[free >= SULCUS_WIDTH_M]


def pad_faces(cells, labels, pad_face_triangles, n):
    """Boundary faces of the pad cells: (faces, owner cell index, is-161 flag)."""
    ids = np.flatnonzero(np.isin(labels, PAD_LABELS))
    faces = cells[ids][:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    owner = np.repeat(ids, 4)
    keys = face_keys(faces, n)
    _, inverse, count = np.unique(keys, return_inverse=True, return_counts=True)
    boundary = count[inverse] == 1
    inner = (
        np.isin(keys, face_keys(pad_face_triangles, n))
        if len(pad_face_triangles)
        else (np.zeros(len(keys), bool))
    )
    return faces[boundary], owner[boundary], inner[boundary]


def measure_pad(nodes, cells, labels, triangles, surface_ids, markers=None, *, legacy=False):
    """Every pad number the contract and the pipeline report (see the module docstring)."""
    nodes = np.asarray(nodes, dtype=np.float64)
    n = len(nodes)
    inner_tri = triangles[surface_ids == PAD_FACE]
    all_master = triangles[surface_ids == MASTER_SURFACE]
    on_wall = _on_chamber_wall(nodes, cells, labels, all_master)
    epicardial = all_master[on_wall]
    # faces in a sulcus or crevice (another wall of the heart within SULCUS_WIDTH_M along the
    # normal) cannot carry a pad of useful thickness: the contact measures are those of the
    # open faces, ``contact_with_sulci`` is the coverage of all of them
    free = free_path(nodes, cells, labels, epicardial, reach=SULCUS_WIDTH_M)
    open_faces = free >= SULCUS_WIDTH_M if SULCUS_WIDTH_M > 0 else np.ones(len(epicardial), bool)
    master = epicardial[open_faces]
    _, epi_area = triangle_normals(nodes, epicardial)
    out = {
        "master_faces": len(master),
        "master_faces_epicardial": len(epicardial),
        "master_faces_all_160": len(all_master),
        "sulcus": {
            "width_mm": SULCUS_WIDTH_M * 1e3,
            "faces": int((~open_faces).sum()),
            "area_fraction": float(epi_area[~open_faces].sum() / epi_area.sum()),
        },
    }
    _, owner_ = _owner_of(cells, master, n)
    all_matches = contact_matches(nodes, epicardial, inner_tri)
    matches = (all_matches[0][open_faces], all_matches[1][open_faces])
    out["contact"] = contact_statistics(
        nodes, master, inner_tri, groups=labels[owner_], precomputed=matches
    )
    out["contact_with_sulci"] = contact_statistics(
        nodes, epicardial, inner_tri, precomputed=all_matches
    )["coverage_area_fraction"]
    out["contact_zones"] = zone_coverage(
        nodes, cells, labels, triangles, surface_ids, master, matches
    )
    # every face of 160: a point matches on its own, so the faces of the chamber walls keep the
    # match they have above and only the others are matched here
    other = contact_matches(nodes, all_master[~on_wall], inner_tri)
    every = (np.empty((len(all_master), 3), np.int64), np.empty((len(all_master), 3)))
    for part, wall_part, other_part in zip(every, all_matches, other, strict=True):
        part[on_wall], part[~on_wall] = wall_part, other_part
    out["contact_all_160"] = {
        "coverage_area_fraction": contact_statistics(
            nodes, all_master, inner_tri, precomputed=every
        )["coverage_area_fraction"]
    }
    out["surface_gap"] = surface_gap(nodes, master, inner_tri)
    fixed_nodes = None if markers is None else (np.asarray(markers).astype(np.int64) & 7) == 7
    out["pair_gaps"] = gap_statistics(nodes, epicardial, inner_tri, fixed_nodes)
    rng = np.random.default_rng(0)
    w = rng.dirichlet([1, 1, 1], (len(inner_tri), 16))
    samples = (w[..., None] * nodes[inner_tri][:, None]).sum(2).reshape(-1, 3)
    points = np.einsum("qi,mic->mqc", SHAPE, nodes[master]).reshape(-1, 3)
    area = np.repeat(triangle_normals(nodes, master)[1], 3)
    near = cKDTree(samples).query(points)[0] < MAX_DISTANCE
    out["distance_coverage_fraction"] = float(area[near].sum() / area.sum())
    out["node_support"] = (
        node_support(nodes, cells, labels, triangles, surface_ids, markers)
        if len(inner_tri)
        else None
    )
    out["overlap"] = pad_heart_overlap(
        nodes,
        cells,
        labels,
        PAD_LABELS,
        # the fat (2001) is passive tissue attached to the myocardium and overlapped by the pad
        # that was built on the myocardium; the pad record states that overlap separately
        ignore_labels=(*((38, 39) if legacy else ()), FAT),
    )
    faces, _, is_inner = pad_faces(cells, labels, inner_tri, n)
    outer = faces[~is_inner]
    w = rng.dirichlet([1, 1, 1], (len(outer), 6))
    outer_samples = (w[..., None] * nodes[outer][:, None]).sum(2).reshape(-1, 3)
    thickness = cKDTree(outer_samples).query(nodes[inner_tri].mean(1))[0]
    out["thickness_mm_percentiles_5_50_95_100"] = [
        round(float(v) * 1e3, 3) for v in np.percentile(thickness, [5, 50, 95, 100])
    ]
    pad_nodes = np.unique(cells[np.isin(labels, PAD_LABELS)])
    heart_nodes = np.unique(cells[~np.isin(labels, PAD_LABELS)])
    out["nodes"] = {
        "pad": len(pad_nodes),
        "shared_with_heart": len(np.intersect1d(pad_nodes, heart_nodes)),
        "pad_boundary_not_on_161": len(np.setdiff1d(np.unique(outer), np.unique(inner_tri))),
    }
    # 161 faces: single pad-cell owner, wound like 160 (normal points into the owner cell)
    count, owner_cell = _owner_of(cells, inner_tri, n)
    pad_owned = np.isin(labels[np.maximum(owner_cell, 0)], PAD_LABELS) & (owner_cell >= 0)
    opposite = cells[np.maximum(owner_cell, 0)].sum(1) - inner_tri.sum(1)
    normal = triangle_normals(nodes, inner_tri)[0]
    toward_owner = ((nodes[opposite] - nodes[inner_tri][:, 0]) * normal).sum(1) > 0
    out["inner_face"] = {
        "triangles": len(inner_tri),
        "single_cell_faces": int((count == 1).sum()),
        "owned_by_pad_cells": int(pad_owned.sum()),
        "normal_points_into_owner": int((toward_owner & pad_owned).sum()),
    }
    try:
        apex, _, axis, length = landmarks(nodes, cells, labels, triangles, surface_ids)
        height = ((nodes[inner_tri].mean(1) - apex) @ axis) / length
        face_label = labels[np.maximum(owner_cell, 0)]
        basal = height >= 0.5
        agree = np.where(basal, face_label == 60, face_label == 61)
        out["height_split"] = {
            "agreement_fraction": float(agree.mean()),
            "label_60_height_min": float(height[face_label == 60].min())
            if (face_label == 60).any()
            else None,
            "label_61_height_max": float(height[face_label == 61].max())
            if (face_label == 61).any()
            else None,
        }
    except ValueError as error:
        out["height_split"] = {"unavailable": str(error)}
    if markers is not None:
        m = np.asarray(markers).astype(np.int64)
        fixed = (m & 7) == 7
        outer_only = np.setdiff1d(np.unique(outer), np.unique(inner_tri))
        out["fixed_nodes"] = {
            "outer_nodes": len(outer_only),
            "outer_nodes_fixed": int(fixed[outer_only].sum()),
            "inner_face_nodes_fixed": int(fixed[np.unique(inner_tri)].sum()),
            "other_pad_nodes_fixed": int(
                fixed[np.setdiff1d(pad_nodes, np.union1d(outer_only, np.unique(inner_tri)))].sum()
            ),
        }
    return out


def node_support(nodes, cells, labels, triangles, surface_ids, markers=None, thickness=0.015):
    """Support of the free pad nodes (the nodes of 161 that ``markers`` do not fix).

    Per node: inner triangles (degree), cells, lumped volume (a quarter of the volume of its
    cells) as a fraction of the design layer's (a third of the area of its triangles times half
    the design ``thickness``: 1 for a node of a full-thickness interior), and the worst mean ratio
    and minimum dihedral angle of its cells. A node of one or two tetrahedra or with a few percent
    of the design volume has little inertia and elastic support against the contact force it
    carries. main-root12: degree >= 1 (one node), volume fraction >= 0.31 (5th percentile 0.5),
    worst cell ratio 0.17, dihedral 10.6 deg."""
    from cardioforger.components.ct_mesh.contract import element_quality

    nodes = np.asarray(nodes, dtype=np.float64)
    inner = triangles[surface_ids == PAD_FACE]
    pad = cells[np.isin(labels, PAD_LABELS)]
    p = nodes[pad]
    volume = (
        np.abs(
            np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
        )
        / 6
    )
    n = len(nodes)
    support = np.bincount(pad.ravel(), minlength=n)
    lumped = np.bincount(pad.ravel(), weights=np.repeat(volume / 4, 4), minlength=n)
    area = triangle_normals(nodes, inner)[1]
    share = np.zeros(n)
    degree = np.zeros(n, np.int64)
    for k in range(3):
        np.add.at(share, inner[:, k], area / 3)
        np.add.at(degree, inner[:, k], 1)
    ratio, dihedral, _ = element_quality(nodes, pad)
    worst_ratio = np.full(n, np.inf)
    worst_dihedral = np.full(n, np.inf)
    for k in range(4):
        np.minimum.at(worst_ratio, pad[:, k], ratio)
        np.minimum.at(worst_dihedral, pad[:, k], dihedral)
    free = degree > 0
    if markers is not None:
        free &= (np.asarray(markers).astype(np.int64) & 7) != 7
    fraction = lumped[free] / (share[free] * thickness / 2)
    faces, _, is_inner = pad_faces(cells, labels, inner, n)
    outer_nodes = np.setdiff1d(np.unique(faces[~is_inner]), np.unique(inner))
    to_outer = (
        cKDTree(nodes[outer_nodes]).query(nodes[free])[0] if len(outer_nodes) else np.zeros(1)
    )
    return {
        "outer_distance_mm_min": float(to_outer.min()) * 1e3,
        "outer_distance_mm_p5": float(np.percentile(to_outer, 5)) * 1e3,
        "free_nodes": int(free.sum()),
        "degree_one": int((degree[free] == 1).sum()),
        "cells_per_node_at_most_2": int((support[free] <= 2).sum()),
        "volume_fraction_min": float(fraction.min()),
        "volume_fraction_p5": float(np.percentile(fraction, 5)),
        "volume_fraction_below_0.2": int((fraction < 0.2).sum()),
        "volume_fraction_below_0.3": int((fraction < 0.3).sum()),
        "worst_cell_ratio_min": float(worst_ratio[free].min()),
        "worst_cell_dihedral_min_deg": float(worst_dihedral[free].min()),
        "nodes_with_worst_ratio_below_0.1": int((worst_ratio[free] < 0.1).sum()),
    }


def node_support_verdict(support):
    """Which of the node-support limits in ``THRESHOLDS`` a ``node_support`` result violates
    (a dict of name to value; empty = all met)."""
    t = THRESHOLDS
    failed = {}
    if support["cells_per_node_at_most_2"] > 0:
        failed["node_cells_min"] = support["cells_per_node_at_most_2"]
    if support["volume_fraction_min"] < t["node_volume_fraction_min"]:
        failed["node_volume_fraction_min"] = support["volume_fraction_min"]
    if support["volume_fraction_p5"] < t["node_volume_fraction_p5_min"]:
        failed["node_volume_fraction_p5_min"] = support["volume_fraction_p5"]
    if support["outer_distance_mm_p5"] < t["node_outer_distance_p5_min_mm"]:
        failed["node_outer_distance_p5_min_mm"] = support["outer_distance_mm_p5"]
    return failed


# the four limits of the pair-gap statistic: (statistic key, limit key in THRESHOLDS)
PAIR_GAP_LIMITS = (
    ("abs_gap_mm_median", "pair_gap_median_max_mm"),
    ("abs_gap_mm_p99", "pair_gap_p99_max_mm"),
    ("abs_gap_mm_p99_9", "pair_gap_p99_9_max_mm"),
    ("fraction_above_4mm", "pair_fraction_above_4mm_max"),
)
WALL_NAMES = {
    30: "right ventricular",
    31: "left ventricular",
    32: "right atrial",
    33: "left atrial",
}
PATCH_LINKAGE_M = 4e-3  # quadrature points above the gap limit closer than this form one patch


def pair_gap_exceeded(stats):
    """The limits of ``PAIR_GAP_LIMITS`` that a ``gap_statistics`` result exceeds
    (statistic key -> (value, limit)); empty when all are met."""
    t = THRESHOLDS
    return {key: (stats[key], t[limit]) for key, limit in PAIR_GAP_LIMITS if stats[key] > t[limit]}


def _wall_region(shares):
    """Words for the wall labels under a patch (label -> share of its pairs)."""
    main = sorted(label for label, share in shares.items() if share >= 0.2)
    names = [WALL_NAMES.get(label, f"label {label}") for label in main]
    walls = " and ".join(str(label) for label in main)
    if main == [31, 33]:
        return f"left atrioventricular groove (walls {walls})"
    if main == [30, 32]:
        return f"right atrioventricular groove (walls {walls})"
    if main == [30, 31]:
        return f"interventricular groove (walls {walls})"
    if len(main) == 1:
        return f"{names[0]} wall (wall {walls})"
    return f"junction of the {' and '.join(names)} walls (walls {walls})"


def pair_gap_report(
    nodes, cells, labels, triangles, surface_ids, markers=None, *, minimum_cosine=None
):
    """The pair-gap statistic of a pad mesh and where its tail sits.

    ``statistic``: ``gap_statistics`` of the pairs the solver starts with; ``exceeded``: the
    limits of ``PAIR_GAP_LIMITS`` it breaks; ``patches``: the quadrature points above
    ``GAP_LIMIT_MM`` joined where closer than ``PATCH_LINKAGE_M``, largest first, each with its
    pair count, extent (diagonal of its bounding box), centroid, standoff of the pad in front of
    surface 160 and the wall region under it. Needs only what the pad stage holds (the mesh)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nodes = np.asarray(nodes, dtype=np.float64)
    minimum_cosine = LAUNCH_MINIMUM_COSINE if minimum_cosine is None else minimum_cosine
    inner = triangles[surface_ids == PAD_FACE]
    epicardial = epicardial_master(nodes, cells, labels, triangles, surface_ids)
    fixed = None if markers is None else (np.asarray(markers).astype(np.int64) & 7) == 7
    solved = _solver_pairs(nodes, epicardial, inner, fixed, minimum_cosine)
    master, match, gap = solved
    stats = gap_statistics(
        nodes, epicardial, inner, fixed, minimum_cosine=minimum_cosine, solved=solved
    )
    report = {
        "statistic": stats,
        "limits": {limit: THRESHOLDS[limit] for _, limit in PAIR_GAP_LIMITS},
        "exceeded": {},
        "patches": [],
    }
    if not stats["pairs"]:
        return report
    report["exceeded"] = {k: list(v) for k, v in pair_gap_exceeded(stats).items()}
    face, slot = np.nonzero((match >= 0) & (np.abs(gap) * 1e3 > GAP_LIMIT_MM))
    if not len(face):
        return report
    points = np.einsum("qi,mic->mqc", SHAPE, nodes[master])[face, slot]
    standoff = gap[face, slot] * 1e3
    _, owner = _owner_of(cells, master[face], len(nodes))
    wall = labels[owner]
    pairs = np.array(list(cKDTree(points).query_pairs(PATCH_LINKAGE_M)), dtype=int).reshape(-1, 2)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(len(face),) * 2)
    count, member = connected_components(graph, directed=False)
    for c in range(count):
        at = np.flatnonzero(member == c)
        xyz = points[at]
        shares = {int(k): float((wall[at] == k).mean()) for k in np.unique(wall[at])}
        report["patches"].append(
            {
                "pairs": len(at),
                "extent_mm": float(np.linalg.norm(xyz.max(0) - xyz.min(0)) * 1e3),
                "centroid_mm": [float(v) for v in xyz.mean(0) * 1e3],
                "standoff_mm_mean_max": [
                    float(standoff[at].mean()),
                    float(np.abs(standoff[at]).max()),
                ],
                "wall_label_shares": shares,
                "region": _wall_region(shares),
            }
        )
    report["patches"].sort(key=lambda patch: -patch["pairs"])
    return report


def pair_gap_summary(report):
    """One refusal sentence: the broken limits and the largest patch of pairs over the gap limit."""
    stats = report["statistic"]
    names = {
        "abs_gap_mm_median": "|gap| median",
        "abs_gap_mm_p99": "|gap| p99",
        "abs_gap_mm_p99_9": "|gap| p99.9",
        "fraction_above_4mm": "share of pairs above 4 mm",
    }
    broken = ", ".join(
        f"{names[key]} {value:.3g} (limit {limit})"
        for key, (value, limit) in report["exceeded"].items()
    )
    text = (
        f"pad_pair_gaps: {broken}; {stats['pairs_above_4mm']} of {stats['pairs']} contact pairs "
        f"stand more than {GAP_LIMIT_MM:g} mm from surface 160, "
        f"max {stats['abs_gap_mm_max']:.2f} mm"
    )
    if report["patches"]:
        top, n = report["patches"][0], len(report["patches"])
        x, y, z = top["centroid_mm"]
        mean, peak = top["standoff_mm_mean_max"]
        text += (
            f", in {n} patch{'es' if n > 1 else ''}; the largest: {top['pairs']} pairs over "
            f"{top['extent_mm']:.0f} mm at ({x:.0f}, {y:.0f}, {z:.0f}) mm, the pad standing "
            f"{mean:.1f} mm (up to {abs(peak):.1f}) off the wall at the {top['region']}"
        )
    return text + ". A pad face must either hug surface 160 or be absent"


def pair_gap_report_of_file(path):
    """``pair_gap_report`` of a ``pad_mesh.npz`` (what ``pipeline --stop-after pad`` writes)."""
    with np.load(path) as d:
        return pair_gap_report(
            d["nodes"], d["cells"], d["labels"], d["triangles"], d["surface_ids"], d["markers"]
        )


def free_path(
    nodes, cells, labels, faces, *, reach=0.03, offset=2e-4, chunk=200_000, faces_per_call=2000
):
    """Distance (m) from each outward-wound ``faces`` triangle, along its normal, to the next
    heart tissue that faces back at it (a sulcus or crevice wall); ``inf`` when nothing lies
    within ``reach``. The ray starts ``offset`` above the face centroid. Its obstacles are the
    same tissues used to construct the pad, with the pad and epicardial fat removed.

    The candidate pairs are the faces whose centroid is within ``reach`` plus the obstacle's
    largest centroid-to-corner distance (at least 4 mm) of the start: a face the ray meets within
    ``reach`` is among them. They are made ``faces_per_call`` faces at a time (with ``reach`` 30 mm
    all 19,547 epicardial faces of a heart at once are about 1.2e8 pairs, 6 to 7 GB of index
    lists); chunks give the same distances in well under a gigabyte. Callers that only compare
    the distance with a width pass that width as ``reach``: nothing farther is looked for."""
    nodes = np.asarray(nodes, dtype=np.float64)
    faces = np.asarray(faces)
    heart = cells[~np.isin(labels, (*PAD_LABELS, FAT))]
    owner_faces = _boundary_faces(heart)
    # wind the boundary faces outward: the fourth node of the owning cell lies behind the face
    quads = heart[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]]
    key = np.sort(owner_faces, axis=1)
    n = len(nodes)
    wanted = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
    all_key = np.sort(quads.reshape(-1, 3), axis=1)
    all_key = (all_key[:, 0] * n + all_key[:, 1]) * n + all_key[:, 2]
    order = np.argsort(all_key)
    pos = np.searchsorted(all_key[order], wanted)
    owner = order[pos] // 4
    opposite = heart[owner].sum(1) - owner_faces.sum(1)
    tri = nodes[owner_faces]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    inward = ((nodes[opposite] - tri[:, 0]) * face_normal).sum(1) > 0
    owner_faces = np.where(inward[:, None], owner_faces[:, [0, 2, 1]], owner_faces)
    tri = nodes[owner_faces]
    face_normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    face_normal /= np.maximum(np.linalg.norm(face_normal, axis=1, keepdims=True), 1e-300)
    centre = tri.mean(1)
    margin = max(4e-3, float(np.linalg.norm(tri - centre[:, None], axis=2).max()))
    obstacles = cKDTree(centre)
    free = np.full(len(faces), np.inf)
    for first in range(0, len(faces), faces_per_call):
        part = slice(first, first + faces_per_call)
        normal, _ = triangle_normals(nodes, faces[part])
        start = nodes[faces[part]].mean(1) + normal * offset
        near = obstacles.query_ball_point(start, r=reach + margin)
        sizes = np.fromiter((len(c) for c in near), np.int64, len(near))
        point = np.repeat(np.arange(len(start)), sizes)
        hit = np.concatenate([np.asarray(c, np.int64) for c in near]) if sizes.sum() else sizes
        part_free = np.full(len(start), np.inf)
        for lo in range(0, len(point), chunk):
            p_, t_ = point[lo : lo + chunk], hit[lo : lo + chunk]
            sn = face_normal[t_]
            den = (normal[p_] * sn).sum(1)
            # the pairs that can count are narrowed step by step: a pair that fails a test fails
            # the whole condition, and what is computed for the rest is unchanged
            facing = den < -1e-3
            p_, t_, sn, den = p_[facing], t_[facing], sn[facing], den[facing]
            a = tri[t_, 0]
            with np.errstate(divide="ignore", invalid="ignore"):
                t = ((a - start[p_]) * sn).sum(1) / den
            along = np.isfinite(t) & (t > 0) & (t < reach)
            p_, t_, a, t = p_[along], t_[along], a[along], t[along]
            b, c = tri[t_, 1], tri[t_, 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                ip = start[p_] + t[:, None] * normal[p_]
                v0, v1, v2 = b - a, c - a, ip - a
                d00, d01, d11 = (v0 * v0).sum(1), (v0 * v1).sum(1), (v1 * v1).sum(1)
                d20, d21 = (v2 * v0).sum(1), (v2 * v1).sum(1)
                dd = d00 * d11 - d01 * d01
                v = (d11 * d20 - d01 * d21) / dd
                w = (d00 * d21 - d01 * d20) / dd
            ok = (v >= -1e-9) & (w >= -1e-9) & (1 - v - w >= -1e-9)
            np.minimum.at(part_free, p_[ok], t[ok])
        free[part] = part_free
    return free


ZONE_MM = 10.0  # vein-cap and vessel-root exclusion radius of ``zone_coverage``


def zone_coverage(nodes, cells, labels, triangles, surface_ids, master, matches, zone_mm=ZONE_MM):
    """Contact coverage of the 160 faces outside the vein-stub and vessel-root zones.

    A face is in the stub zone when its centroid is within ``zone_mm`` of a vein-cap node
    (181-186) and in the root zone within ``zone_mm`` of a cell of label 40. A 15 mm layer cannot
    wrap a tube of 7-12 mm radius or lie against a vessel root: main-root12 leaves 12.6 of 18.9 cm2
    unmatched at its roots and has no stub wall in 160 at all (nearest 160 face 2.4-6.4 mm from
    a cap rim). Reported, not a pass/fail criterion; the full coverage is the check."""
    match, _ = matches
    _, area = triangle_normals(nodes, master)
    unmatched = (match < 0).sum(1) / 3 * area
    centre = nodes[master].mean(1)
    caps = triangles[np.isin(surface_ids, (181, 182, 183, 184, 185, 186))]
    root = cells[labels == 40]
    radius = zone_mm * 1e-3
    in_stub = np.zeros(len(master), bool)
    in_root = np.zeros(len(master), bool)
    if len(caps):
        in_stub = cKDTree(nodes[np.unique(caps)]).query(centre)[0] < radius
    if len(root):
        in_root = cKDTree(nodes[np.unique(root)]).query(centre)[0] < radius
    outside = ~in_stub & ~in_root

    def covered(sel):
        total = area[sel].sum()
        return float(1 - unmatched[sel].sum() / total) if total > 0 else None

    return {
        "zone_mm": zone_mm,
        "coverage_outside_zones": covered(outside),
        "coverage_stub_zone": covered(in_stub),
        "coverage_root_zone": covered(in_root),
        "area_cm2": {
            "outside_zones": float(area[outside].sum() * 1e4),
            "stub_zone": float(area[in_stub].sum() * 1e4),
            "root_zone": float(area[in_root & ~in_stub].sum() * 1e4),
        },
        "unmatched_cm2": {
            "outside_zones": float(unmatched[outside].sum() * 1e4),
            "stub_zone": float(unmatched[in_stub].sum() * 1e4),
            "root_zone": float(unmatched[in_root & ~in_stub].sum() * 1e4),
        },
    }


def _owner_of(cells, triangles, n):
    faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    keys = face_keys(faces, n)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    wanted = face_keys(triangles, n)
    lo = np.searchsorted(sorted_keys, wanted)
    count = np.searchsorted(sorted_keys, wanted, "right") - lo
    owner = np.where(count > 0, order[np.minimum(lo, len(order) - 1)] // 4, -1)
    return count, owner
