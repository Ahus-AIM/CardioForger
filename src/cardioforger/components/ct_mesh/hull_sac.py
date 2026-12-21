"""Offset sac surfaces, conforming prism layers and static gates for the hull-fat sac (study side).

Lengths are millimetres. A prism layer extrudes the triangles of a base surface to top nodes;
each prism becomes three tetrahedra with a diagonal rule that depends only on global node
ids, so neighboring prisms and the base faces stay conforming. A top node equal to its
base node (zero thickness) collapses the corresponding tetrahedra.
"""

import numpy as np
from scipy.sparse import coo_matrix

from cardioforger.components.ct_mesh import seated_sac as ss


def prism_tetrahedra(points, base, top, rank=None):
    """Positively oriented tetrahedra from prisms ``base[i] -> top[i]`` (node ids per corner).

    ``base`` and ``top`` are (n, 3) node-id arrays; ``top[i, k]`` sits above ``base[i, k]``.
    Degenerate tetrahedra (a repeated node) are dropped."""
    key = base if rank is None else rank[base]
    order = np.argsort(key, axis=1, kind="stable")
    b = np.take_along_axis(base, order, axis=1)
    t = np.take_along_axis(top, order, axis=1)
    a, bb, c = b[:, 0], b[:, 1], b[:, 2]
    a2, b2, c2 = t[:, 0], t[:, 1], t[:, 2]
    cells = np.vstack(
        (
            np.c_[a, bb, c, c2],
            np.c_[a, bb, c2, b2],
            np.c_[a, b2, c2, a2],
        )
    )
    distinct = np.array([len(set(row)) == 4 for row in cells])
    cells = cells[distinct]
    p = points[cells]
    volume = np.einsum(
        "ij,ij->i", np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), p[:, 3] - p[:, 0]
    )
    flip = volume < 0
    cells[flip] = cells[flip][:, [0, 2, 1, 3]]
    return cells


def smooth_field(values, triangles, rounds):
    adjacency, _ = ss.adjacency(triangles, len(values))
    degree = np.asarray(adjacency.sum(1)).ravel() + 1
    out = values.copy()
    for _ in range(rounds):
        out = (adjacency @ out + out) / (degree[:, None] if out.ndim == 2 else degree)
    return out


def geodesic_distance(points, triangles, sources, limit):
    """Edge-graph distance from ``sources`` (node ids), truncated at ``limit``."""
    from scipy.sparse.csgraph import dijkstra

    _, edges = ss.adjacency(triangles, len(points))
    length = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix(
        (np.r_[length, length], (np.r_[edges[:, 0], edges[:, 1]], np.r_[edges[:, 1], edges[:, 0]])),
        shape=(len(points),) * 2,
    ).tocsr()
    return dijkstra(graph, indices=sources, min_only=True, limit=limit)


def offset_surface(points, triangles, rim_nodes, film, ramp, normal_smoothing=10):
    """Offset ``film`` along smoothed vertex normals, tapering to zero over ``ramp`` of the rim.

    Returns new coordinates for every node id in ``triangles`` (other rows copy the input)."""
    used = np.unique(triangles)
    normal = np.zeros_like(points)
    normal[used] = ss.vertex_normals(points, triangles, smoothing=normal_smoothing)[used]
    distance = geodesic_distance(points, triangles, np.asarray(rim_nodes), ramp)
    w = np.clip(np.nan_to_num(distance, posinf=ramp) / ramp, 0, 1)
    w = w * w * (3 - 2 * w)
    out = points.copy()
    out[used] = points[used] + (film * w[used])[:, None] * normal[used]
    return out, w


def closest_distance(points, surface_points, surface_triangles, with_closest=False):
    """Unsigned distance and closest triangle of query ``points`` to a triangle surface."""
    import pyvista as pv
    import vtk

    poly = pv.PolyData(
        surface_points, np.c_[np.full(len(surface_triangles), 3), surface_triangles].ravel()
    )
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(poly)
    locator.BuildLocator()
    cid, sub, d2 = vtk.mutable(0), vtk.mutable(0), vtk.mutable(0.0)
    c = [0.0] * 3
    distance = np.empty(len(points))
    triangle = np.empty(len(points), int)
    closest = np.empty((len(points), 3))
    for i, q in enumerate(points):
        locator.FindClosestPoint(q, c, cid, sub, d2)
        distance[i] = np.sqrt(float(d2))
        triangle[i] = int(cid)
        closest[i] = c
    if with_closest:
        return distance, triangle, closest
    return distance, triangle


def signed_volume(points, triangles):
    a, b, c = points[triangles[:, 0]], points[triangles[:, 1]], points[triangles[:, 2]]
    return float(np.einsum("ij,ij->", a, np.cross(b, c)) / 6.0) / 1000.0  # mL for mm input


def closed_surface_report(triangles):
    edges = triangles[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    present = set(map(tuple, edges))
    open_half = sum((b, a) not in present for a, b in present)
    undirected = np.sort(edges, axis=1)
    _, count = np.unique(undirected, axis=0, return_counts=True)
    return dict(
        faces=len(triangles),
        open_half_edges=int(open_half),
        nonmanifold_edges=int((count > 2).sum()),
        closed_oriented=bool(open_half == 0 and (count <= 2).all()),
    )


def signed_distance(points, surface_points, surface_triangles):
    """Signed distance (positive outside) of ``points`` to a closed outward-oriented surface."""
    import pyvista as pv

    surface = pv.PolyData(
        surface_points, np.c_[np.full(len(surface_triangles), 3), surface_triangles].ravel()
    )
    result = pv.PolyData(np.asarray(points, float)).compute_implicit_distance(surface)
    return np.asarray(result["implicit_distance"])


def sample_field(field, origin, spacing, xyz):
    """Trilinear value and central-difference gradient of a [z, y, x] field at points (mm)."""
    from scipy import ndimage as ndi

    g = (np.asarray(xyz) - origin) / spacing
    coords = np.stack((g[:, 2], g[:, 1], g[:, 0]))
    value = ndi.map_coordinates(field, coords, order=1, mode="nearest")
    grad = np.empty((len(xyz), 3))
    for component in range(3):
        axis = 2 - component
        up, dn = coords.copy(), coords.copy()
        up[axis] += 1.0
        dn[axis] -= 1.0
        grad[:, component] = (
            ndi.map_coordinates(field, up, order=1, mode="nearest")
            - ndi.map_coordinates(field, dn, order=1, mode="nearest")
        ) / (2 * spacing)
    grad /= np.maximum(np.linalg.norm(grad, axis=1), 1e-9)[:, None]
    return value, grad


def _segment_hits_triangle(p, q, a, b, c, eps=1e-12):
    """Whether segments p-q intersect triangles a,b,c (vectorized Moller-Trumbore on a segment)."""
    d = q - p
    e1, e2 = b - a, c - a
    h = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, h)
    ok = np.abs(det) > eps
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    s = p - a
    u = inv * np.einsum("ij,ij->i", s, h)
    qv = np.cross(s, e1)
    v = inv * np.einsum("ij,ij->i", d, qv)
    t = inv * np.einsum("ij,ij->i", e2, qv)
    return ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t >= 0) & (t <= 1)


def _coplanar_overlap(A, B, eps):
    """Whether coplanar triangles ``A``, ``B`` (n, 3, 3) overlap in area by more than ``eps`` along
    every in-plane separating axis (the three edge normals of each): touching along an edge or at a
    corner does not count."""
    normal = np.cross(A[:, 1] - A[:, 0], A[:, 2] - A[:, 0])
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
    overlap = np.ones(len(A), bool)
    for T in (A, B):
        for i in range(3):
            edge = T[:, (i + 1) % 3] - T[:, i]
            axis = np.cross(normal, edge)
            axis /= np.maximum(np.linalg.norm(axis, axis=1, keepdims=True), 1e-300)
            pa, pb = np.einsum("nkj,nj->nk", A, axis), np.einsum("nkj,nj->nk", B, axis)
            gap = np.minimum(pa.max(1), pb.max(1)) - np.maximum(pa.min(1), pb.min(1))
            overlap &= gap > eps
    return overlap


def triangle_pairs_intersect(points_a, tri_a, points_b, tri_b, pairs, tol=1e-9):
    """Intersection flags for index ``pairs`` (i of A, j of B) of triangles that may touch.

    Corners at the same position (within ``tol`` of the triangle size, whatever their node ids: a
    welded seam and a seam of duplicated nodes are one thing) are one corner. Triangles with no
    corner in common intersect when an edge of one meets the other. With one corner in common only
    the edge opposite to it can meet the other triangle (the edges at the shared corner touch it at
    that corner alone): an edge or a wall through a triangle that shares a vertex with it is found.
    Triangles that share an edge, or all three corners, intersect only when they are coplanar and
    overlap. Coplanar triangles (every vertex of each within ``tol`` of the other's plane, relative
    to its size) intersect when they overlap in area by more than ``tol`` of their size; the edge
    test cannot see this."""
    A = points_a[tri_a[pairs[:, 0]]]
    B = points_b[tri_b[pairs[:, 1]]]
    size = np.maximum(
        np.linalg.norm(A - A.mean(1, keepdims=True), axis=2).max(1),
        np.linalg.norm(B - B.mean(1, keepdims=True), axis=2).max(1),
    )
    same = np.linalg.norm(A[:, :, None] - B[:, None, :], axis=3) <= tol * size[:, None, None]
    shared_a = same.any(2)  # corner k of A is a corner of B
    shared_b = same.any(1)
    count = shared_a.sum(1)
    hit = np.zeros(len(pairs), bool)
    for k in range(3):
        for src, dst, mine in ((A, B, shared_a), (B, A, shared_b)):
            # the edge k -> k+1 is skipped when it ends at a corner shared with the other triangle
            # and the shared count is one (it meets the other triangle at that corner only)
            p, q = src[:, k], src[:, (k + 1) % 3]
            skip = ((count == 1) & (mine[:, k] | mine[:, (k + 1) % 3])) | (count >= 2)
            hit |= ~skip & _segment_hits_triangle(p, q, dst[:, 0], dst[:, 1], dst[:, 2])
    flat = np.ones(len(pairs), bool)
    for X, Y in ((A, B), (B, A)):
        normal = np.cross(X[:, 1] - X[:, 0], X[:, 2] - X[:, 0])
        normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-300)
        off = np.abs(np.einsum("nkj,nj->nk", Y - X[:, :1], normal)).max(1)
        flat &= off <= tol * size
    if flat.any():
        i = np.flatnonzero(flat)
        hit[i] |= _coplanar_overlap(A[i], B[i], tol * size[i])
    return hit


def self_intersections(points, triangles):
    """Pairs of triangles of one surface that intersect (centroid-radius search); triangles that
    only share a vertex or an edge are tested for what they do beyond it (see
    ``triangle_pairs_intersect``)."""
    from scipy.spatial import cKDTree

    centre = points[triangles].mean(1)
    radius = np.linalg.norm(points[triangles] - centre[:, None], axis=2).max(1)
    tree = cKDTree(centre)
    pairs = tree.query_pairs(2.0 * radius.max(), output_type="ndarray")
    d = np.linalg.norm(centre[pairs[:, 0]] - centre[pairs[:, 1]], axis=1)
    pairs = pairs[d <= radius[pairs[:, 0]] + radius[pairs[:, 1]]]
    hit = triangle_pairs_intersect(points, triangles, points, triangles, pairs)
    return pairs[hit]


def surfaces_intersections(points, tri_a, tri_b):
    """Intersecting triangle pairs between two surfaces on one node table. A pair that shares
    nodes counts only for what it does beyond them (see ``triangle_pairs_intersect``)."""
    from scipy.spatial import cKDTree

    ca, cb = points[tri_a].mean(1), points[tri_b].mean(1)
    ra = np.linalg.norm(points[tri_a] - ca[:, None], axis=2).max(1)
    rb = np.linalg.norm(points[tri_b] - cb[:, None], axis=2).max(1)
    tree = cKDTree(cb)
    lists = tree.query_ball_point(ca, ra + rb.max())
    pairs = np.array([(i, j) for i, js in enumerate(lists) for j in js], dtype=np.int64).reshape(
        -1, 2
    )
    d = np.linalg.norm(ca[pairs[:, 0]] - cb[pairs[:, 1]], axis=1)
    pairs = pairs[d <= ra[pairs[:, 0]] + rb[pairs[:, 1]]]
    hit = triangle_pairs_intersect(points, tri_a, points, tri_b, pairs)
    return pairs[hit]
