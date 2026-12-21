"""Remodel the Karlsruhe interatrial septum into one thin wall of atrial myocardium.

The source anatomy builds the septum from the right-atrial wall (material 32) and
the left-atrial wall (material 33). Where they meet they share nodes but the slab
is 6-9 mm thick, and toward Waterston's groove they separate around a narrow slit.
A real septum is one wall: about 2 mm at the fossa ovalis and 4-6 mm at the limbus.

Two geometric operations, both on the original (EP-nested) mechanics mesh:

1. Slit closure: conforming T4 filler built only from existing slit-wall vertices
   (Delaunay of the facing patches, kept where the slit is at most ``gap_max_m``
   wide), pruned until it shares only boundary faces with the mesh, crosses no
   boundary edge or face and leaves a two-manifold boundary. No node is added.
2. Thinning: pseudo-elastic mesh motion. Septal RA and LA endocardial nodes move
   toward each other by ``(1 - beta) h / 2`` (h: distance to the opposite
   endocardium, beta: designed/actual thickness), everything farther than
   ``motion_radius_m`` is fixed, and the rest follows linear elasticity with
   element stiffness inversely proportional to volume, in increments.

The design thickness is measured along rays normal to the fitted septal plane
from the RA to the LA cavity: unchanged at the septal rim, the limbus value after
``rim_mm`` and the fossa value from ``fossa_mm`` inward (smoothstep blends).
The unloaded and inflated node states receive the same endocardial targets mapped
by the nodal deformation gradient, and their own elastic solve. The fine EP mesh
is the twice red-refined myocardium, so its nodes follow their mechanical parent
affinely and the filler is refined the same way. Only preparation uses the host.
"""

import json
import shutil
from pathlib import Path

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from cardioforger.core.hashing import file_sha256

RA, LA = 32, 33
RA_CAVITY, LA_CAVITY = 132, 133
ATRIAL = (RA, LA)
ATRIAL_WALL_MATERIALS = (32, 33)  # plain RA/LA wall in EP.vtu; tracts use 72-80
FACES = ((1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2))
EDGES = ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))
DEFAULTS = {
    "gap_max_m": 5e-3,
    "fossa_thickness_m": 2.0e-3,
    "limbus_thickness_m": 5.0e-3,
    "rim_mm": 4.0,
    "fossa_mm": 11.0,
    "smoothing_mm": 1.5,
    "motion_radius_m": 12e-3,
    "neighbour_clearance_m": 4e-3,
    "increments": 10,
    "ray_half_width_m": 30e-3,
    "ray_depth_m": 20e-3,
    "ray_spacing_m": 1e-3,
    "ray_step_m": 1e-4,
}
# Experimental option ``filler_flip_quality`` (not in DEFAULTS, so the v6 recipe
# records exactly the options it used): filler cells whose mean-ratio quality is below this
# in any state are improved by 2-3/3-2 flips among filler cells (no node moves). 0 (default)
# keeps the v6 filler; on the v6 source 0.3 removes 10 cells by 3-2 flips but cannot improve
# the worst (enclosed-void) sliver, mean ratio 0.025.
FILLER_FLIP_QUALITY = 0.0


# Even permutations bringing column i to the front (double transpositions keep orientation).
_FRONT = np.array([[0, 1, 2, 3], [1, 0, 3, 2], [2, 3, 0, 1], [3, 2, 1, 0]])


def canonical_cells(cells):
    """``cells`` in a canonical order that depends only on the set of oriented cells.

    Each row is rotated by an orientation-preserving (even) permutation to start with its
    smallest node, followed by the smallest of the other three in cyclic order; rows are
    then sorted lexicographically. Generated cells (Delaunay, convex hull, flips) come out
    in an order that follows floating-point details of the machine (qhull's facet order
    after an SVD in another BLAS kernel), so their numbering must not depend on it.
    """
    cells = np.asarray(cells)
    if not len(cells):
        return cells.reshape(0, 4)
    rows = np.arange(len(cells))[:, None]
    front = cells[rows, _FRONT[np.argmin(cells, 1)]]
    rest = front[:, 1:]
    shift = np.argmin(rest, 1)
    rest = rest[rows, (np.arange(3)[None] + shift[:, None]) % 3]
    out = np.c_[front[:, :1], rest]
    return out[np.lexsort(out.T[::-1])]


def signed_volumes(x, cells):
    return np.linalg.det(x[cells[:, 1:]] - x[cells[:, :1]]) / 6


def cavity_volumes_ml(x, triangles, surface_ids):
    """Closed, source-oriented cavity volumes as in ``mechanics.boundary``."""
    out = {}
    for label in (RA_CAVITY, LA_CAVITY):
        p = x[triangles[surface_ids == label]]
        out[label] = float((p[:, 0] * np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])).sum()) / 6e-6
    return out


def boundary_faces(cells):
    """Boundary faces, their owning cell and the sorted keys of interior faces."""
    faces = np.concatenate([cells[:, list(f)] for f in FACES])
    owner = np.tile(np.arange(len(cells)), 4)
    keys = np.sort(faces, 1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    single = counts[inverse.ravel()] == 1
    return faces[single], owner[single], {tuple(k) for k in keys[counts[inverse.ravel()] == 2]}


def face_surface_ids(faces, triangles, surface_ids):
    table = {tuple(k): s for k, s in zip(np.sort(triangles, 1), surface_ids, strict=True)}
    return np.array([table.get(tuple(k), 0) for k in np.sort(faces, 1)], dtype=np.int64)


def locate(x, cells, tree, points, candidates=32):
    """Containing cell per point (-1 outside), searching the nearest centroids."""
    result = np.full(len(points), -1)
    _, near = tree.query(points, k=candidates)
    for k in range(candidates):
        cell = near[:, k]
        v = x[cells[cell]]
        edges = np.stack([v[:, 1] - v[:, 0], v[:, 2] - v[:, 0], v[:, 3] - v[:, 0]], 2)
        flat = np.abs(np.linalg.det(edges)) < 1e-24
        edges[flat] = np.eye(3)
        b = np.linalg.solve(edges, (points - v[:, 0])[..., None])[..., 0]
        hit = (b >= -1e-9).all(1) & (b.sum(1) <= 1 + 1e-9) & (result < 0) & ~flat
        result[hit] = cell[hit]
    return result


def septal_frame(x, triangles, surface_ids, pairing_m=12e-3):
    """Center, normal (RA -> LA) and in-plane axes fitted to facing endocardia."""
    ra = np.unique(triangles[surface_ids == RA_CAVITY])
    la = np.unique(triangles[surface_ids == LA_CAVITY])
    distance, nearest = cKDTree(x[la]).query(x[ra])
    near = distance < pairing_m
    middle = (x[ra[near]] + x[la[nearest[near]]]) / 2
    centre = middle.mean(0)
    axes = np.linalg.svd(middle - centre)[2]
    normal = axes[2]
    if ((x[la[nearest[near]]] - x[ra[near]]) @ normal).mean() < 0:
        normal = -normal
    return centre, normal, axes[0], np.cross(normal, axes[0])


def septal_rays(x, cells, labels, triangles, surface_ids, frame, options):
    """Rays normal to the septal plane; septal where they run RA cavity -> LA cavity."""
    centre, normal, e1, e2 = frame
    half, depth = options["ray_half_width_m"], options["ray_depth_m"]
    step, spacing = options["ray_step_m"], options["ray_spacing_m"]
    grid = np.arange(-half, half + 1e-12, spacing)
    depths = np.arange(-depth, depth + 1e-12, step)
    a, b = np.meshgrid(grid, grid, indexing="ij")
    base = centre + a[..., None] * e1 + b[..., None] * e2
    tree = cKDTree(x[cells].mean(1))
    points = base[:, :, None] + depths[None, None, :, None] * normal
    cell = locate(x, cells, tree, points.reshape(-1, 3)).reshape(points.shape[:3])
    material = np.where(cell >= 0, labels[np.maximum(cell, 0)], 0)
    atrial = np.isin(material, ATRIAL)
    first = atrial.argmax(-1)
    last = atrial.shape[-1] - 1 - atrial[..., ::-1].argmax(-1)
    faces, _, _ = boundary_faces(cells)
    face_ids = face_surface_ids(faces, triangles, surface_ids)
    face_tree = cKDTree(x[faces].mean(1))
    entry = face_ids[face_tree.query((base + depths[first][..., None] * normal).reshape(-1, 3))[1]]
    exit_ = face_ids[face_tree.query((base + depths[last][..., None] * normal).reshape(-1, 3))[1]]
    septal = (
        atrial.any(-1)
        & (entry.reshape(a.shape) == RA_CAVITY)
        & (exit_.reshape(a.shape) == LA_CAVITY)
        & (first > 0)
        & (last < atrial.shape[-1] - 1)
    )
    index = np.arange(atrial.shape[-1])
    inside = (index >= first[..., None]) & (index <= last[..., None])
    runs = (np.diff(atrial.astype(int), axis=-1) == 1).sum(-1) + atrial[..., 0]
    return {
        "grid": grid,
        "septal": septal,
        "runs": runs,
        "z_in": depths[first],
        "z_out": depths[last],
        "span": (last - first + 1) * step,
        "gap": ((~atrial) & inside).sum(-1) * step,
        "foreign": (inside & ~atrial & (material > 0)).sum(-1) * step,
    }


def ray_summary(rays):
    septal = rays["septal"]
    single = septal & (rays["runs"] == 1) & (rays["gap"] < 3e-4)
    span = rays["span"][single] * 1e3
    area = rays["grid"][1] - rays["grid"][0]
    bins = {"<=2.5": span <= 2.5, "2.5-4": (span > 2.5) & (span <= 4)}
    bins |= {"4-6": (span > 4) & (span <= 6), ">6": span > 6}
    return {
        "septal_area_mm2": float(septal.sum() * area**2 * 1e6),
        "single_wall_area_mm2": float(single.sum() * area**2 * 1e6),
        "doubled_or_gapped_area_mm2": float((septal & ~single).sum() * area**2 * 1e6),
        "narrow_slit_area_mm2": float(
            (septal & (rays["runs"] == 2) & (rays["gap"] <= DEFAULTS["gap_max_m"])).sum()
            * area**2
            * 1e6
        ),
        "single_wall_thickness_mm_p10_p50_p90": np.percentile(span, [10, 50, 90]).round(2).tolist()
        if len(span)
        else [],
        "single_wall_area_mm2_by_thickness_mm": {
            k: float(v.sum() * area**2 * 1e6) for k, v in bins.items()
        },
    }


def _segments_cross_triangles(p, q, a, b, c):
    """Proper (open) segment-triangle intersections, broadcast over leading axes."""
    d, e1, e2 = q - p, b - a, c - a
    h = np.cross(d, e2)
    det = (e1 * h).sum(-1)
    safe = np.where(np.abs(det) < 1e-24, 1.0, det)
    s = p - a
    u = (s * h).sum(-1) / safe
    r = np.cross(s, e1)
    v = (d * r).sum(-1) / safe
    t = (e2 * r).sum(-1) / safe
    eps = 1e-9
    return (
        (np.abs(det) >= 1e-24)
        & (u > eps)
        & (v > eps)
        & (u + v < 1 - eps)
        & (t > eps)
        & (t < 1 - eps)
    )


def _nonconforming(x, cells, filler, faces, interior_keys):
    """Indices of filler cells that overlap or touch the mesh other than by a face."""
    bad = set()
    face_tree = cKDTree(x[faces].mean(1))
    node_tree = cKDTree(x)
    edges = np.unique(
        np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]]), 1), axis=0
    )
    edge_tree = cKDTree(x[edges].mean(1))
    cell_edges = np.array(EDGES)
    cell_faces = np.array(FACES)
    for index, cell in enumerate(filler):
        if any(tuple(sorted(cell[list(f)])) in interior_keys for f in FACES):
            bad.add(index)
            continue
        centre = x[cell].mean(0)
        reach = np.linalg.norm(x[cell] - centre, axis=1).max() + 8e-3
        # Filler edges against mesh boundary faces that share none of their vertices.
        near = faces[face_tree.query_ball_point(centre, reach)]
        if len(near):
            seg = cell[cell_edges]  # (6, 2)
            disjoint = ~(near[None, :, :, None] == seg[:, None, None, :]).any((2, 3))
            hit = _segments_cross_triangles(
                x[seg[:, None, 0]], x[seg[:, None, 1]], *(x[near[None, :, k]] for k in range(3))
            )
            if (hit & disjoint).any():
                bad.add(index)
                continue
        # Mesh boundary edges against filler faces.
        near = edges[edge_tree.query_ball_point(centre, reach)]
        if len(near):
            tri = cell[cell_faces]  # (4, 3)
            disjoint = ~(tri[:, None, :, None] == near[None, :, None, :]).any((2, 3))
            hit = _segments_cross_triangles(
                x[near[None, :, 0]], x[near[None, :, 1]], *(x[tri[:, None, k]] for k in range(3))
            )
            if (hit & disjoint).any():
                bad.add(index)
                continue
        local = np.stack(
            [x[cell[1]] - x[cell[0]], x[cell[2]] - x[cell[0]], x[cell[3]] - x[cell[0]]], 1
        )
        near = [n for n in node_tree.query_ball_point(centre, reach - 8e-3) if n not in cell]
        if near:
            w = np.linalg.solve(local, (x[near] - x[cell[0]]).T).T
            if ((np.c_[1 - w.sum(1), w] > 1e-9).all(1)).any():
                bad.add(index)
    union = np.vstack([cells, filler])
    union_faces = np.concatenate([union[:, list(f)] for f in FACES])
    owner = np.tile(np.arange(len(union)), 4)
    keys = np.sort(union_faces, 1)
    _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
    counts = counts[inverse.ravel()]
    bad |= {int(o) - len(cells) for o in owner[counts > 2] if o >= len(cells)}
    single, single_owner = keys[counts == 1], owner[counts == 1]
    edge_keys = np.sort(
        np.concatenate([single[:, [0, 1]], single[:, [0, 2]], single[:, [1, 2]]]), 1
    )
    _, inverse, counts = np.unique(edge_keys, axis=0, return_inverse=True, return_counts=True)
    edge_owner = np.tile(single_owner, 3)
    bad |= {
        int(o) - len(cells) for o in edge_owner[counts[inverse.ravel()] != 2] if o >= len(cells)
    }
    return sorted(bad)


def enclosed_tetrahedral_voids(cells):
    """Closed boundary components made of exactly four faces on four nodes.

    Such a component is a single missing tetrahedron whose faces all belong to
    existing cells, so adding it back is conforming by construction.
    """
    from scipy.sparse.csgraph import connected_components

    faces, _, _ = boundary_faces(cells)
    edges = np.sort(np.concatenate([faces[:, [0, 1]], faces[:, [0, 2]], faces[:, [1, 2]]]), 1)
    _, edge_index = np.unique(edges, axis=0, return_inverse=True)
    incidence = sparse.csr_matrix(
        (np.ones(len(edges)), (np.tile(np.arange(len(faces)), 3), edge_index.ravel()))
    )
    _, component = connected_components(incidence @ incidence.T, directed=False)
    holes = []
    for label in np.nonzero(np.bincount(component) == 4)[0]:
        nodes = np.unique(faces[component == label])
        if len(nodes) == 4:
            holes.append(nodes)
    return np.array(holes, dtype=cells.dtype).reshape(-1, 4)


def _regular_heights(points, triangles, margin=1e-3):
    """Heights near |p|^2 whose lower hull reproduces ``triangles`` over 2D ``points``.

    Local convexity across every interior edge (a linear program) makes the
    lifted surface convex, so the regular subdivision it induces contains the
    given triangles. Staying near the paraboloid keeps the subdivision local
    (Delaunay-like). Returns None if no such lifting exists.
    """
    from scipy.optimize import linprog

    n = len(points)
    base = (points**2).sum(1)
    edges = {}
    for t, tri in enumerate(triangles):
        for k in range(3):
            key = tuple(sorted((tri[k], tri[(k + 1) % 3])))
            edges.setdefault(key, []).append((t, tri[(k + 2) % 3]))
    rows, rhs = [], []
    for pair in edges.values():
        if len(pair) != 2:
            continue
        for (t, _), (_, opposite) in (pair, pair[::-1]):
            a, b, c = triangles[t]
            m = np.array([points[b] - points[a], points[c] - points[a]]).T
            w = np.linalg.solve(m, points[opposite] - points[a])
            row = np.zeros(n)
            row[[a, b, c]] -= (1 - w.sum(), w[0], w[1])
            row[opposite] += 1
            # row . (base + delta) >= margin  ->  -row . delta <= row . base - margin
            rows.append(-row)
            rhs.append(row @ base - margin)
    if not rows:
        return base
    rows = np.array(rows)
    # delta = plus - minus, minimize their sum.
    result = linprog(
        np.ones(2 * n),
        A_ub=np.hstack([rows, -rows]),
        b_ub=np.array(rhs),
        bounds=[(0, None)] * (2 * n),
    )
    if not result.success:
        return None
    return base + result.x[:n] - result.x[n:]


def cayley_filler(x, lower, upper):
    """Tetrahedra between two facing triangulated patches conforming to both.

    The Cayley trick: lift lower-patch vertices to (u, v, 0, h) and upper-patch
    vertices to (u, v, 1, h') with heights that reproduce each triangulation;
    the lower convex hull is a triangulation of the prism between the patches
    whose restrictions are exactly the two input triangulations.
    """
    from scipy.spatial import ConvexHull

    vertices = [np.unique(lower), np.unique(upper)]
    allpoints = x[np.concatenate(vertices)]
    centre = allpoints.mean(0)
    axes = np.linalg.svd(allpoints - centre)[2]
    lifted, owners = [], []
    for level, (patch, nodes) in enumerate(((lower, vertices[0]), (upper, vertices[1]))):
        uv = (x[nodes] - centre) @ axes[:2].T * 1e3
        local = np.searchsorted(nodes, patch)
        d1, d2 = uv[local[:, 1]] - uv[local[:, 0]], uv[local[:, 2]] - uv[local[:, 0]]
        area = d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]
        keep = np.abs(area) > 1e-6 * np.abs(area).max()  # boundary faces carry no consistent order
        heights = _regular_heights(uv, local[keep])
        if heights is None:
            return None
        lifted.append(np.c_[uv, np.full(len(nodes), level), heights])
        owners.append(nodes)
    points = np.vstack(lifted)
    nodes = np.concatenate(owners)
    hull = ConvexHull(points, qhull_options="Qt")
    lower_facets = hull.simplices[hull.equations[:, 3] < -1e-12]
    cells = nodes[lower_facets]
    distinct = np.array([len(set(c)) == 4 for c in cells], dtype=bool)
    return cells[distinct] if len(cells) else cells


def fill_slit(x, cells, labels, triangles, surface_ids, frame, rays, gap_max, other_states=()):
    """Conforming filler cells (existing vertices only) for the narrow interatrial slit.

    The filler is built on ``x`` and must also be positive and conforming in every
    array of ``other_states`` (the same nodes in other configurations).
    """
    centre, normal, e1, e2 = frame
    grid, _step = rays["grid"], DEFAULTS["ray_step_m"]
    narrow = (
        rays["septal"] & (rays["runs"] == 2) & (rays["gap"] <= gap_max) & (rays["foreign"] == 0)
    )
    if not narrow.any():
        return np.zeros((0, 4), dtype=cells.dtype), {"narrow_rays": 0}
    faces, owner, _interior = boundary_faces(cells)
    face_ids = face_surface_ids(faces, triangles, surface_ids)
    wall = np.isin(labels[owner], ATRIAL) & ~np.isin(face_ids, (RA_CAVITY, LA_CAVITY))
    side = labels[owner]
    spacing = grid[1] - grid[0]
    footprint = ndimage.binary_dilation(narrow, iterations=1)

    def in_footprint(points):
        rel = points - centre
        i = np.rint((rel @ e1 - grid[0]) / spacing).astype(int)
        j = np.rint((rel @ e2 - grid[0]) / spacing).astype(int)
        valid = (i >= 0) & (i < len(grid)) & (j >= 0) & (j < len(grid))
        return valid & footprint[np.clip(i, 0, len(grid) - 1), np.clip(j, 0, len(grid) - 1)]

    # Slit walls: atrial boundary faces inside the slit footprint whose outward
    # normal looks across the slit and that see the other wall within the gap.
    centroid = x[faces].mean(1)
    normal_area = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    outward = np.sign(((centroid - x[cells[owner]].mean(1)) * normal_area).sum(1))
    across = (normal_area * outward[:, None]) @ normal / np.linalg.norm(normal_area, axis=1)
    candidate = wall & in_footprint(centroid)
    patch_r = candidate & (side == RA) & (across > 0.3)
    patch_l = candidate & (side == LA) & (across < -0.3)
    if not patch_r.any() or not patch_l.any():
        return np.zeros((0, 4), dtype=cells.dtype), {"narrow_rays": int(narrow.sum())}
    ra_tree, la_tree = cKDTree(centroid[patch_r]), cKDTree(centroid[patch_l])
    patch_r &= la_tree.query(centroid)[0] <= gap_max + 1.5e-3
    patch_l &= ra_tree.query(centroid)[0] <= gap_max + 1.5e-3
    ra_tree, la_tree = cKDTree(centroid[patch_r]), cKDTree(centroid[patch_l])
    vertices = np.unique(faces[patch_r | patch_l])
    candidates = cayley_filler(x, faces[patch_r], faces[patch_l])
    method = "cayley"
    if candidates is None or not len(candidates):
        candidates, method = vertices[Delaunay(x[vertices]).simplices], "delaunay"

    def admissible(candidates, mesh):
        """Candidates outside ``mesh`` in the slit footprint, not slivers, oriented."""
        centroid = x[candidates].mean(1)
        outside = locate(x, mesh, cKDTree(x[mesh].mean(1)), centroid) < 0
        reach = ra_tree.query(centroid)[0] + la_tree.query(centroid)[0]
        longest = np.max(
            [np.linalg.norm(x[candidates[:, p]] - x[candidates[:, q]], axis=1) for p, q in EDGES],
            0,
        )
        # Near-cospherical slit vertices yield flat slivers; drop them first.
        shape = np.abs(signed_volumes(x, candidates)) / longest**3
        keep = outside & in_footprint(centroid) & (reach <= gap_max + 3e-3) & (shape > 1e-3)
        result = candidates[keep & (longest <= gap_max + 6e-3)]
        negative = signed_volumes(x, result) < 0
        result[negative] = result[negative][:, [0, 1, 3, 2]]
        for state in other_states:
            result = result[signed_volumes(state, result) > 0]
        return result

    def conforming(candidates, mesh):
        mesh_faces, _, mesh_interior = boundary_faces(mesh)
        for _ in range(50):
            bad = set()
            for state in (x, *other_states):
                bad.update(_nonconforming(state, mesh, candidates, mesh_faces, mesh_interior))
            bad = sorted(bad)
            if not bad:
                return candidates
            candidates = np.delete(candidates, bad, 0)
        raise RuntimeError("Slit filler did not converge to a conforming set")

    filler = admissible(candidates, cells)
    initial = len(filler)
    filler = conforming(filler, cells)
    # Where the walls curve apart some Cayley cells cross a wall and are removed;
    # refill those holes from the Delaunay cells of the same vertices, accepting
    # only cells that conform to the mesh plus the filler accepted so far.
    delaunay = vertices[Delaunay(x[vertices]).simplices]
    refilled = 0
    for _ in range(3):
        union = np.vstack([cells, filler])
        extra = conforming(admissible(delaunay, union), union)
        if not len(extra):
            break
        filler = np.vstack([filler, extra])
        refilled += len(extra)
    # Peel spikes: filler cells with two or more exposed faces stick into open space.
    peeled = 0
    for _ in range(3):
        union = np.vstack([cells, filler])
        keys = np.sort(np.concatenate([union[:, list(f)] for f in FACES]), 1)
        _, inverse, counts = np.unique(keys, axis=0, return_inverse=True, return_counts=True)
        exposed = (counts[inverse.ravel()] == 1).reshape(4, -1).sum(0)[len(cells) :]
        if not (exposed >= 2).any():
            break
        peeled += int((exposed >= 2).sum())
        filler = conforming(filler[exposed < 2], cells)
    holes = enclosed_tetrahedral_voids(np.vstack([cells, filler]))
    longest = np.max([np.linalg.norm(x[holes[:, p]] - x[holes[:, q]], axis=1) for p, q in EDGES], 0)
    holes = holes[np.abs(signed_volumes(x, holes)) > 1e-3 * longest**3]
    holes[signed_volumes(x, holes) < 0] = holes[signed_volumes(x, holes) < 0][:, [0, 1, 3, 2]]
    for state in other_states:
        holes = holes[signed_volumes(state, holes) > 0]
    filler = np.vstack([filler, holes])
    return filler, {
        "narrow_rays": int(narrow.sum()),
        "patch_vertices": len(vertices),
        "candidate_method": method,
        "candidates": int(initial),
        "delaunay_refill_cells": int(refilled),
        "peeled_spike_cells": peeled,
        "filler_cells": len(filler),
        "filler_volume_ml": float(np.abs(signed_volumes(x, filler)).sum() * 1e6),
    }


def mean_ratio(x, cells):
    """``6 sqrt(2) V / l_rms^3``: 1 for a regular tetrahedron, 0 when flat."""
    p = x[cells]
    edges = np.stack([p[:, j] - p[:, i] for i, j in EDGES], 1)
    rms = np.sqrt((edges**2).sum(-1).mean(1))
    return 6 * np.sqrt(2) * signed_volumes(x, cells) / rms**3


def improve_filler(states, cells, filler, threshold, rounds=20):
    """Raise the worst filler quality by 2-3 and 3-2 flips among filler cells only.

    No node moves, and every flip replaces a set of filler cells by others with the
    same union, so the mesh boundary, the source cells and the wall thickness are
    unchanged and the result stays conforming. A flip is accepted only if all new
    cells are positive in every state of ``states`` and the worst mean ratio of the
    affected cells (minimum over states) increases.
    """
    filler = [tuple(int(v) for v in c) for c in filler]
    xs = list(states)
    source_edges = {tuple(sorted((int(c[i]), int(c[j])))) for c in cells for i, j in EDGES}

    def quality(tets):
        tets = np.asarray(tets, dtype=np.int64).reshape(-1, 4)
        return np.min([mean_ratio(x, tets) for x in xs], 0)

    def toward(face, apex):
        """``face`` ordered so that (face, apex) is positive in the first state."""
        a, b, c = face
        if signed_volumes(xs[0], np.array([[a, b, c, apex]]))[0] < 0:
            a, b = b, a
        return a, b, c

    def positive(tets):
        tets = np.asarray(tets, dtype=np.int64)
        return all((signed_volumes(x, tets) > 0).all() for x in xs)

    before = quality(filler) if filler else np.zeros(0)
    flips = {"2-3": 0, "3-2": 0}
    for _ in range(rounds):
        changed = False
        q = quality(filler)
        for index in np.argsort(q, kind="stable"):
            if q[index] >= threshold:
                break
            if index >= len(filler):
                continue
            tet = filler[index]
            if tet is None:
                continue
            alive = [k for k, c in enumerate(filler) if c is not None]
            edges = {}
            for k in alive:
                c = filler[k]
                for i, j in EDGES:
                    edges.setdefault(tuple(sorted((c[i], c[j]))), []).append(k)
            faces = {}
            for k in alive:
                for f in FACES:
                    faces.setdefault(tuple(sorted(filler[k][m] for m in f)), []).append(k)
            old_q = quality([tet])[0]
            done = False
            # 2-3: through each face shared with another filler cell.
            for f in FACES:
                face = tuple(sorted(tet[m] for m in f))
                owners = faces.get(face, [])
                if len(owners) != 2:
                    continue
                other = owners[0] if owners[1] == index else owners[1]
                d = next(v for v in tet if v not in face)
                e = next(v for v in filler[other] if v not in face)
                key = tuple(sorted((d, e)))
                if key in source_edges or key in edges:
                    continue
                # With (a, b, c, d) positive, the three cells (e, d, a, b), (e, d, b, c),
                # (e, d, c, a) are all positive exactly when segment de pierces abc,
                # i.e. when they tile the same bipyramid; checked in every state.
                a, b, c = toward(face, d)
                new = [(e, d, a, b), (e, d, b, c), (e, d, c, a)]
                if not positive(new):
                    continue
                if quality(new).min() <= min(old_q, quality([filler[other]])[0]) + 1e-6:
                    continue
                filler[index], filler[other] = None, None
                filler.extend(new)
                flips["2-3"] += 1
                done = True
                break
            # 3-2: around each edge shared by exactly three filler cells in a closed ring.
            for i, j in () if done else EDGES:
                key = tuple(sorted((tet[i], tet[j])))
                ring = edges.get(key, [])
                if len(ring) != 3 or key in source_edges:
                    continue
                rest = [tuple(v for v in filler[k] if v not in key) for k in ring]
                apex = sorted({v for pair in rest for v in pair})
                if len(apex) != 3 or len({tuple(sorted(p)) for p in rest}) != 3:
                    continue
                if tuple(apex) in faces:
                    continue
                a, b, c = toward(apex, key[0])
                new = [(a, b, c, key[0]), (a, c, b, key[1])]
                # Both positive in every state <=> the edge pierces abc: same union.
                if not positive(new + [filler[k] for k in ring]):
                    continue
                if quality(new).min() <= quality([filler[k] for k in ring]).min() + 1e-6:
                    continue
                for k in ring:
                    filler[k] = None
                filler.extend(new)
                flips["3-2"] += 1
                done = True
                break
            if done:
                changed = True
                break  # rebuild adjacency
        filler = [c for c in filler if c is not None]
        if not changed:
            break
    result = np.array(filler, dtype=np.int64).reshape(-1, 4)
    after = quality(result) if len(result) else np.zeros(0)
    return result, {
        "threshold": threshold,
        "flips": flips,
        "cells_before_after": [len(before), len(result)],
        "min_mean_ratio_before_after": [
            float(before.min()) if len(before) else None,
            float(after.min()) if len(after) else None,
        ],
        "cells_below_threshold_before_after": [
            int((before < threshold).sum()),
            int((after < threshold).sum()),
        ],
    }


def thickness_design(rays, options):
    """Designed septal thickness on the ray grid and the ratio beta = design / actual."""
    sigma = options["smoothing_mm"] * 1e-3 / options["ray_spacing_m"]
    mask = rays["septal"] & (rays["runs"] == 1) & (rays["gap"] < 3e-4)
    mask = ndimage.binary_closing(mask, iterations=2) & rays["septal"]
    components, count = ndimage.label(mask)
    if count == 0:
        raise ValueError("No single-wall septal region found")
    mask = components == np.argmax(np.bincount(components.ravel())[1:]) + 1
    mask = ndimage.binary_fill_holes(mask)
    weight = ndimage.gaussian_filter(mask.astype(float), sigma)
    smooth = {
        k: ndimage.gaussian_filter(np.where(mask, rays[k], 0.0), sigma) / np.maximum(weight, 1e-9)
        for k in ("z_in", "z_out")
    }
    span = smooth["z_out"] - smooth["z_in"]
    depth = ndimage.distance_transform_edt(mask) * options["ray_spacing_m"] * 1e3

    def blend(t):
        t = np.clip(t, 0, 1)
        return t * t * (3 - 2 * t)

    limbus = np.minimum(span, options["limbus_thickness_m"])
    design = span + (limbus - span) * blend(depth / options["rim_mm"])
    ramp = (depth - options["rim_mm"]) / (options["fossa_mm"] - options["rim_mm"])
    design = np.minimum(span, design + (options["fossa_thickness_m"] - design) * blend(ramp))
    beta = np.where(mask, design / np.maximum(span, 1e-12), 1.0)
    return {"mask": mask, "span": span, "design": design, "beta": beta, "depth_mm": depth}


def _bilinear(field, grid, u, v):
    h = grid[1] - grid[0]
    i, j = (u - grid[0]) / h, (v - grid[0]) / h
    i0 = np.clip(np.floor(i).astype(int), 0, len(grid) - 2)
    j0 = np.clip(np.floor(j).astype(int), 0, len(grid) - 2)
    fi, fj = np.clip(i - i0, 0, 1), np.clip(j - j0, 0, 1)
    return (
        field[i0, j0] * (1 - fi) * (1 - fj)
        + field[i0 + 1, j0] * fi * (1 - fj)
        + field[i0, j0 + 1] * (1 - fi) * fj
        + field[i0 + 1, j0 + 1] * fi * fj
    )


def _closest_on_triangles(points, x, triangles, candidates=16):
    """Exact closest point on the nearest-centroid candidate triangles (Ericson)."""
    import torch

    from cardioforger.imaging.scene.paint import closest_point_barycentric_torch

    _, near = cKDTree(x[triangles].mean(1)).query(points, k=candidates)
    corners = [torch.as_tensor(x[triangles[near][..., k]]) for k in range(3)]
    p = torch.as_tensor(points)[:, None].expand(-1, candidates, -1)
    w = closest_point_barycentric_torch(p, *corners)
    closest = (
        w[..., 0:1] * corners[0] + w[..., 1:2] * corners[1] + w[..., 2:3] * corners[2]
    ).numpy()
    distance = np.linalg.norm(closest - points[:, None], axis=-1)
    best = distance.argmin(1)
    rows = np.arange(len(points))
    return closest[rows, best], distance[rows, best]


def endocardial_targets(x, triangles, surface_ids, frame, rays, design):
    """Septal endocardial displacement: toward the opposite endocardium by (1-beta)h/2."""
    centre, _, e1, e2 = frame
    grid = rays["grid"]
    rel = x - centre
    u, v = rel @ e1, rel @ e2
    inside = (u >= grid[0]) & (u <= grid[-1]) & (v >= grid[0]) & (v <= grid[-1])
    beta = np.where(inside, _bilinear(design["beta"], grid, u, v), 1.0)
    target = np.zeros_like(x)
    prescribed = np.zeros(len(x), bool)
    for own, other in ((RA_CAVITY, LA_CAVITY), (LA_CAVITY, RA_CAVITY)):
        nodes = np.unique(triangles[surface_ids == own])
        nodes = nodes[beta[nodes] < 0.999]
        closest, distance = _closest_on_triangles(x[nodes], x, triangles[surface_ids == other])
        span = _bilinear(design["span"], grid, u[nodes], v[nodes])
        across = distance <= 1.25 * span + 1e-3
        nodes, closest, distance = nodes[across], closest[across], distance[across]
        direction = (closest - x[nodes]) / np.maximum(distance, 1e-15)[:, None]
        target[nodes] = ((1 - beta[nodes]) * distance / 2)[:, None] * direction
        prescribed[nodes] = True
    return target, prescribed


def _elastic_increment(y, cells, free, prescribed_step, poisson=0.3):
    """Linear-elastic mesh motion with stiffness ~ 1/volume; returns nodal displacement."""
    active = np.nonzero(free[cells].any(1))[0]
    local = cells[active]
    edges = (y[local[:, 1:]] - y[local[:, :1]]).transpose(0, 2, 1)
    inverse = np.linalg.inv(edges)
    g = np.concatenate((-inverse.sum(1, keepdims=True), inverse), 1)
    lam = poisson / ((1 + poisson) * (1 - 2 * poisson))
    mu = 0.5 / (1 + poisson)
    k = (
        lam * np.einsum("eia,ejb->eiajb", g, g)
        + mu * np.einsum("eib,eja->eiajb", g, g)
        + mu * np.einsum("eic,ejc,ab->eiajb", g, g, np.eye(3))
    )
    dof = (local[:, :, None] * 3 + np.arange(3)).reshape(len(local), 12)
    n = len(y) * 3
    stiffness = sparse.csr_matrix(
        (
            k.reshape(len(local), 144).ravel(),
            (np.repeat(dof, 12, 1).ravel(), np.tile(dof, (1, 12)).ravel()),
        ),
        shape=(n, n),
    )
    known = np.repeat(~free, 3)
    u = np.where(known, prescribed_step.reshape(-1), 0.0)
    unknown, fixed = np.nonzero(~known)[0], np.nonzero(known)[0]
    u[unknown] = spsolve(
        stiffness[unknown][:, unknown].tocsc(), -stiffness[unknown][:, fixed] @ u[fixed]
    )
    return u.reshape(-1, 3)


def elastic_motion(x, cells, target, prescribed, radius, increments, pinned=None):
    """Apply the endocardial targets in increments.

    Nodes beyond ``radius`` and ``pinned`` nodes (the rest of the endocardium) stay fixed.
    """
    free = (cKDTree(x[prescribed]).query(x)[0] < radius) & ~prescribed
    if pinned is not None:
        free &= ~pinned
    y = x.copy()
    reference = signed_volumes(x, cells)
    worst = []
    for _ in range(increments):
        y = y + _elastic_increment(
            y, cells, free, np.where(prescribed[:, None], target / increments, 0)
        )
        ratio = signed_volumes(y, cells) / reference
        worst.append(float(ratio.min()))
        if worst[-1] <= 0:
            raise RuntimeError("Septal mesh motion inverted an element")
    return y, {
        "free_nodes": int(free.sum()),
        "prescribed_nodes": int(prescribed.sum()),
        "min_volume_ratio": worst[-1],
    }


def nodal_deformation(source, destination, cells):
    """Volume-weighted nodal average of the cellwise gradient source -> destination."""
    a = (source[cells[:, 1:]] - source[cells[:, :1]]).transpose(0, 2, 1)
    b = (destination[cells[:, 1:]] - destination[cells[:, :1]]).transpose(0, 2, 1)
    gradient = b @ np.linalg.inv(a)
    volume = np.abs(np.linalg.det(a))[:, None, None]
    total = np.zeros((len(source), 3, 3))
    weight = np.zeros(len(source))
    for k in range(4):
        np.add.at(total, cells[:, k], gradient * volume)
        np.add.at(weight, cells[:, k], volume[:, 0, 0])
    return total / np.maximum(weight, 1e-30)[:, None, None]


def filler_labels_and_bases(x, cells, labels, bases, filler):
    """Nearer-wall material and the sign-aligned mean basis of atrial cells sharing a node."""
    centroid = x[filler].mean(1)
    distance = {m: cKDTree(x[cells[labels == m]].mean(1)).query(centroid)[0] for m in ATRIAL}
    material = np.where(distance[RA] <= distance[LA], RA, LA)
    atrial = np.nonzero(np.isin(labels, ATRIAL))[0]
    incident = sparse.csr_matrix(
        (np.ones(4 * len(atrial)), (cells[atrial].ravel(), np.repeat(np.arange(len(atrial)), 4))),
        shape=(len(x), len(atrial)),
    )
    result = np.zeros((len(filler), 3, 3))
    for index, cell in enumerate(filler):
        neighbours = atrial[np.unique(incident[cell].indices)]
        if not len(neighbours):
            neighbours = atrial[[cKDTree(x[cells[atrial]].mean(1)).query(centroid[index])[1]]]
        b = bases[neighbours].copy()  # (k, 3 vectors, 3)
        for vector in range(2):
            sign = np.sign(b[:, vector] @ b[0, vector])
            b[:, vector] *= np.where(sign == 0, 1, sign)[:, None]
        fiber = b[:, 0].mean(0)
        fiber /= np.linalg.norm(fiber)
        sheet = b[:, 1].mean(0)
        sheet -= (sheet @ fiber) * fiber
        sheet /= np.linalg.norm(sheet)
        result[index] = (fiber, sheet, np.cross(fiber, sheet))
    return material, result


def transfer_state(source, source_moved, target, cells, moved):
    """Positions in another configuration that keep every cell's gradient.

    ``source`` -> ``target`` is the original pair of configurations; ``source``
    was remodeled to ``source_moved`` at the nodes ``moved``. Unknowns are the
    moved nodes; every other node keeps its ``target``
    position. Each cell touching ``moved`` asks, volume-weighted in least squares, that its edges
    in the result equal F_e times its remodeled source edges, with F_e its own
    source -> target gradient, so no cell gains an artificial strain between states.
    """
    involved = moved[cells].any(1)
    local = cells[involved]
    unknown = moved.copy()  # unmoved nodes of these cells anchor the solve
    a = (source[local[:, 1:]] - source[local[:, :1]]).transpose(0, 2, 1)
    b = (target[local[:, 1:]] - target[local[:, :1]]).transpose(0, 2, 1)
    gradient = b @ np.linalg.inv(a)
    edges = (source_moved[local[:, 1:]] - source_moved[local[:, :1]]).transpose(0, 2, 1)
    wanted = gradient @ edges  # (cells, 3 components, 3 edges)
    weight = np.sqrt(np.abs(np.linalg.det(a)) / 6)
    index = np.full(len(source), -1)
    index[unknown] = np.arange(unknown.sum())
    rows, cols, vals = [], [], []
    rhs = np.zeros((3 * len(local), 3))
    for k in range(3):
        row = np.arange(len(local)) * 3 + k
        for node, sign in ((local[:, k + 1], 1.0), (local[:, 0], -1.0)):
            free = unknown[node]
            rows.append(row[free])
            cols.append(index[node[free]])
            vals.append(sign * weight[free])
            rhs[row[~free]] -= (sign * weight[~free])[:, None] * target[node[~free]]
        rhs[row] += weight[:, None] * wanted[:, :, k]
    matrix = sparse.csr_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(3 * len(local), int(unknown.sum())),
    )
    normal = (matrix.T @ matrix).tocsc()
    result = target.copy()
    result[unknown] = np.stack([spsolve(normal, matrix.T @ rhs[:, c]) for c in range(3)], 1)
    return result


def filler_reference_shape(states, cells, filler):
    """Stress-free filler shape consistent with the surrounding tissue.

    The source unloaded and inflated states let the two walls slide relative to
    each other across the slit, so a filler cell built on the unloaded nodes would
    start strongly strained (J up to ~1.6). Its reference edges are instead the
    inflated edges pulled back by the mean unloaded -> inflated nodal gradient of
    the source cells around it; its fibers relax with the mean original ->
    unloaded gradient, as ``prepare_case`` relaxes every source cell.
    """
    to_inflated = nodal_deformation(states["unloaded"], states["inflated"], cells)[filler].mean(1)
    to_unloaded = nodal_deformation(states["original"], states["unloaded"], cells)[filler].mean(1)
    inflated = states["inflated"]
    edges = (inflated[filler[:, 1:]] - inflated[filler[:, :1]]).transpose(0, 2, 1)
    reference = np.linalg.solve(to_inflated, edges)
    if (np.linalg.det(reference) <= 0).any():
        raise RuntimeError("Filler reference shape is not positively oriented")
    initial_j = np.linalg.det(edges) / np.linalg.det(reference)
    return {
        "edges": reference,
        "relaxation": to_unloaded,
        "initial_J_range": [float(initial_j.min()), float(initial_j.max())],
    }


def relax_bases(bases, deformation):
    """``prepare_case`` basis relaxation (upstream local-F, unnormalized sheet)."""
    local_f = bases.transpose(0, 2, 1) @ deformation @ np.linalg.inv(bases).transpose(0, 2, 1)
    moved = local_f @ bases
    fiber = moved[:, :, 0] / np.linalg.norm(moved[:, :, 0], axis=1)[:, None]
    sheet = moved[:, :, 1] / np.linalg.norm(moved[:, :, 1], axis=1)[:, None]
    sheet = sheet - (fiber * sheet).sum(1)[:, None] * fiber
    return np.stack((fiber, sheet, np.cross(fiber, sheet)), axis=-1)


def match_initial_deformation(case_npz, source_case_npz, filler_reference):
    """Give remodeled cells reference shapes that start like the source model.

    The source unloaded state is the inverse of its inflated (initial) state, so a
    remodeled anatomy built on transferred nodes starts out of balance (step-one
    divergence in tests). Every source cell whose nodes moved gets the reference
    shape inv(F_source) times its remodeled inflated edges, with F_source its
    own source unloaded -> inflated gradient, and keeps its source fiber basis:
    its initial deformation, stretch and stress equal the source model's. Filler
    cells use ``filler_reference_shape``. The node-based unloaded positions remain
    the EP-feedback reference; their mismatch is reported.
    """
    with np.load(case_npz) as data:
        case = dict(data)
    with np.load(source_case_npz) as data:
        source = {k: data[k] for k in ("cells", "nodes", "initial_position", "gradient", "basis")}
    count = len(source["cells"])
    if not np.array_equal(case["cells"][:count], source["cells"]):
        raise ValueError("Remodelled case does not extend the source cells")
    moved_nodes = (np.abs(case["nodes"] - source["nodes"]).max(1) > 0) | (
        np.abs(case["initial_position"] - source["initial_position"]).max(1) > 0
    )
    moved = np.nonzero(moved_nodes[source["cells"]].any(1))[0]
    cells = source["cells"][moved]
    gradient = np.einsum(
        "eia,eib->eab", source["initial_position"][cells], source["gradient"][moved]
    )
    inflated = case["initial_position"]
    edges = (inflated[cells[:, 1:]] - inflated[cells[:, :1]]).transpose(0, 2, 1)
    reference = np.linalg.solve(gradient, edges)
    rows = [(moved, reference)]
    if filler_reference is not None:
        rows.append((np.arange(count, len(case["cells"])), filler_reference["edges"]))
    node_based = case["nodes"]
    mismatch = []
    for index, ref in rows:
        if (np.linalg.det(ref) <= 0).any():
            raise RuntimeError("Remodelled reference shape is not positively oriented")
        c = case["cells"][index]
        nodal = (node_based[c[:, 1:]] - node_based[c[:, :1]]).transpose(0, 2, 1)
        mismatch.append(np.linalg.norm(nodal @ np.linalg.inv(ref) - np.eye(3), axis=(1, 2)))
        inverse = np.linalg.inv(ref)
        case["gradient"][index] = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
        case["volume"][index] = np.abs(np.linalg.det(ref)) / 6
    case["basis"][moved] = source["basis"][moved]
    if filler_reference is not None:
        filler = np.arange(count, len(case["cells"]))
        case["basis"][filler] = relax_bases(
            case["original_basis"][filler], filler_reference["relaxation"]
        )
    np.savez(case_npz, **case)
    mismatch = np.concatenate(mismatch)
    return {
        "cells_with_own_reference": len(moved),
        "filler_cells_with_own_reference": 0
        if filler_reference is None
        else int(len(case["cells"]) - count),
        "node_reference_mismatch_norm_p50_p99_max": [
            float(v) for v in np.percentile(mismatch, [50, 99, 100])
        ],
    }


def remodel_mechanics(states, cells, labels, bases, triangles, surface_ids, options=None):
    """Return remodeled node states, cells, labels, bases and a report.

    ``states`` maps "original", "unloaded" and "inflated" to (N, 3) metres; the
    design is made on "original". ``bases`` are (E, 3 vectors, 3) in source order.
    """
    options = {**DEFAULTS, **(options or {})}
    original = states["original"]
    frame = septal_frame(original, triangles, surface_ids)
    rays = septal_rays(original, cells, labels, triangles, surface_ids, frame, options)
    rays |= _slit_depths(original, cells, labels, frame, rays, options)
    filler, fill_report = fill_slit(
        original,
        cells,
        labels,
        triangles,
        surface_ids,
        frame,
        rays,
        options["gap_max_m"],
        other_states=[v for k, v in states.items() if k != "original"],
    )
    filler = canonical_cells(filler)
    filler_material, filler_bases = filler_labels_and_bases(original, cells, labels, bases, filler)
    new_cells = np.vstack([cells, filler])
    new_labels = np.r_[labels, filler_material]
    new_bases = np.concatenate([bases, filler_bases])
    filled_rays = septal_rays(
        original, new_cells, new_labels, triangles, surface_ids, frame, options
    )
    design = thickness_design(filled_rays, options)
    target, prescribed = endocardial_targets(
        original, triangles, surface_ids, frame, filled_rays, design
    )
    # Pin the rest of the endocardium, and exposed atrial surface within
    # ``neighbour_clearance_m`` of a separate non-atrial part (valve blocks, the
    # aortic root, the surround) that it only touches, so walls cannot move into it.
    pinned = np.zeros(len(original), bool)
    pinned[np.unique(triangles[np.isin(surface_ids, (RA_CAVITY, LA_CAVITY))])] = True
    exposed = np.unique(boundary_faces(new_cells)[0])
    foreign = np.unique(cells[~np.isin(labels, ATRIAL)])
    if len(foreign):
        near = cKDTree(original[foreign]).query(original[exposed])[0]
        pinned[exposed[near < options["neighbour_clearance_m"]]] = True
    for name, x in states.items():
        oriented = signed_volumes(x, new_cells)
        if (oriented[: len(cells)] <= 0).any():
            raise ValueError(f"Source cells are not positively oriented in the {name} state")
        if (oriented[len(cells) :] <= 0).any():
            raise ValueError(f"Filler cells invert in the {name} state")
    # Thin once, in the design state, then solve the other states so that each source
    # cell keeps its own original -> state gradient (``transfer_state``), instead of
    # gaining strain from independent solves.
    result, motion = {}, {}
    result["original"], motion["original"] = elastic_motion(
        original,
        new_cells,
        target,
        prescribed,
        options["motion_radius_m"],
        options["increments"],
        pinned=pinned,
    )
    moved = np.abs(result["original"] - original).max(1) > 0
    for name, x in states.items():
        if name == "original":
            continue
        result[name] = transfer_state(original, result["original"], x, cells, moved)
        ratio = signed_volumes(result[name], new_cells) / signed_volumes(x, new_cells)
        if ratio.min() <= 0:
            raise RuntimeError(f"Mapped septal motion inverts a cell in the {name} state")
        motion[name] = {"transferred_from": "original", "min_volume_ratio": float(ratio.min())}
    flip_report = None
    if len(filler) and options.get("filler_flip_quality", 0) > 0:
        # Judge flips in the remodeled states the solver uses and in the source
        # states (EP refinement weights); the filled region itself is unchanged.
        filler, flip_report = improve_filler(
            [*result.values(), *states.values()],
            cells,
            filler,
            options["filler_flip_quality"],
        )
        filler = canonical_cells(filler)
        filler_material, filler_bases = filler_labels_and_bases(
            original, cells, labels, bases, filler
        )
        new_cells = np.vstack([cells, filler])
        new_labels = np.r_[labels, filler_material]
        new_bases = np.concatenate([bases, filler_bases])
        fill_report = fill_report | {
            "filler_cells_constructed": fill_report["filler_cells"],
            "filler_cells": len(filler),
        }
    filler_reference = None
    if len(filler) and {"unloaded", "inflated"} <= set(states):
        filler_reference = filler_reference_shape(result, cells, filler)
    after = septal_rays(
        result["original"], new_cells, new_labels, triangles, surface_ids, frame, options
    )
    report = {
        "method": "slit filler from existing vertices, then pseudo-elastic endocardial thinning",
        "options": options,
        "frame": {
            k: v.tolist()
            for k, v in zip(("centre_m", "normal_ra_to_la", "e1", "e2"), frame, strict=True)
        },
        "filler": fill_report
        | (
            {}
            if filler_reference is None
            else {
                "reference": "stress-free shape = inflated shape pulled back by the mean "
                "unloaded->inflated nodal gradient of the surrounding source tissue",
                "initial_J_range": filler_reference["initial_J_range"],
            }
        ),
        "motion": motion,
        # only when flips ran: the v6 report has no such entry
        **({"filler_flips": flip_report} if flip_report is not None else {}),
        "moved_nodes": int((np.linalg.norm(result["original"] - original, axis=1) > 1e-9).sum()),
        "max_displacement_mm": float(
            np.linalg.norm(result["original"] - original, axis=1).max() * 1e3
        ),
        "rays_before": ray_summary(rays),
        "rays_filled": ray_summary(filled_rays),
        "rays_after": ray_summary(after),
        "cavity_volume_ml": {
            name: {
                "before": cavity_volumes_ml(states[name], triangles, surface_ids),
                "after": cavity_volumes_ml(result[name], triangles, surface_ids),
            }
            for name in states
        },
    }
    report["filler_reference"] = filler_reference
    return (
        result,
        new_cells,
        new_labels,
        new_bases,
        report,
        (frame, rays, filled_rays, after, design),
    )


def _slit_depths(x, cells, labels, frame, rays, options):
    """Depth of the first tissue exit and the following re-entry along each ray."""
    centre, normal, e1, e2 = frame
    grid = rays["grid"]
    depth = options["ray_depth_m"]
    step = options["ray_step_m"]
    depths = np.arange(-depth, depth + 1e-12, step)
    narrow = rays["septal"] & (rays["runs"] == 2)
    slit_in = np.zeros(narrow.shape)
    slit_out = np.zeros(narrow.shape)
    i, j = np.nonzero(narrow)
    if len(i):
        base = centre + grid[i][:, None] * e1 + grid[j][:, None] * e2
        points = base[:, None] + depths[None, :, None] * normal
        cell = locate(x, cells, cKDTree(x[cells].mean(1)), points.reshape(-1, 3)).reshape(
            len(i), -1
        )
        atrial = np.isin(np.where(cell >= 0, labels[np.maximum(cell, 0)], 0), ATRIAL)
        first = atrial.argmax(1)
        index = np.arange(atrial.shape[1])
        exits = np.argmin(np.where(index >= first[:, None], atrial, True), 1)
        reentry = np.argmax(np.where(index >= exits[:, None], atrial, False), 1)
        slit_in[i, j] = depths[exits - 1]
        slit_out[i, j] = depths[reentry]
    return {"slit_in": slit_in, "slit_out": slit_out}


def write_petsc_matrix(path, matrix):
    matrix = sparse.csr_matrix(matrix)
    matrix.sort_indices()
    with open(path, "wb") as handle:
        np.array([1211216, *matrix.shape, matrix.nnz], dtype=">i4").tofile(handle)
        np.diff(matrix.indptr).astype(">i4").tofile(handle)
        matrix.indices.astype(">i4").tofile(handle)
        matrix.data.astype(">f8").tofile(handle)


def write_petsc_vector(path, values):
    with open(path, "wb") as handle:
        np.array([1211214, len(values)], dtype=">i4").tofile(handle)
        np.asarray(values, dtype=">f8").tofile(handle)


def _write_nodes(source, destination, moved, positions_mm):
    """Rewrite only the moved node lines; every other line keeps its source bytes."""
    lines = Path(source).read_text().splitlines(keepends=True)
    for node in np.nonzero(moved)[0]:
        fields = lines[node + 1].split()
        if int(fields[0]) != node + 1:
            raise ValueError(f"Unexpected node numbering in {source}")
        xyz = " ".join(f"{value:.9f}" for value in positions_mm[node])
        lines[node + 1] = " ".join([fields[0], xyz, *fields[4:]]) + "\n"
    Path(destination).write_text("".join(lines))


def _append_elements(source, destination, filler, labels):
    lines = Path(source).read_text().splitlines(keepends=True)
    count, *rest = lines[0].split()
    lines[0] = " ".join([str(int(count) + len(filler)), *rest]) + "\n"
    start = int(count) + 1
    lines += [
        f"{start + k} {' '.join(str(int(v) + 1) for v in cell)} {int(label)}\n"
        for k, (cell, label) in enumerate(zip(filler, labels, strict=True))
    ]
    Path(destination).write_text("".join(lines))


def _append_bases(source, destination, bases):
    lines = Path(source).read_text().splitlines(keepends=True)
    count, *rest = lines[0].split()
    lines[0] = " ".join([str(int(count) + len(bases)), *rest]) + "\n"
    lines += [
        f"{int(count) + 1 + k} {' '.join(f'{v:.6f}' for v in basis.ravel())}\n"
        for k, basis in enumerate(bases)
    ]
    Path(destination).write_text("".join(lines))


def remodel_electrical(
    fine,
    nodal_labels,
    reverse_points,
    reverse_weights,
    original_mm,
    moved_mm,
    filler,
    filler_materials=None,
):
    """Move fine EP nodes with their mechanical parent and add the twice-refined filler.

    ``fine`` holds EP.vtu points (mm), cells and cell data; existing nodes and
    cells keep their indices, new ones are appended. Returns the new mesh dict
    and the indices of cells whose geometry changed (for operator patching).

    With ``filler_materials`` (the mechanical label of each filler cell) every EP
    child copies its cell data from the nearest plain wall cell *of its parent's
    material*, so all children of one mechanical cell share one tissue tag and the
    containing-tissue forward mapping of that cell is unambiguous. Without it each
    child takes the nearest plain wall cell of either atrium (the v6 behavior,
    which can mix RA/LA tags inside one mechanical cell).
    """
    from cardioforger.electrical.coarse_prepare import FAMILIES, refine_tetrahedra

    points = np.asarray(fine["points"], dtype=np.float64)
    displacement = moved_mm - original_mm
    node_shift = np.einsum("nk,nkj->nj", reverse_weights, displacement[reverse_points])
    moved_nodes = np.abs(node_shift).max(1) > 0
    new_points = points.copy()
    new_points[moved_nodes] += node_shift[moved_nodes]
    atrial_nodes = np.isin(nodal_labels, FAMILIES["atrium"]["electrical"])
    if len(filler):
        used, local = np.unique(filler, return_inverse=True)
        level1, cells1, parent1, _ = refine_tetrahedra(original_mm[used], local.reshape(-1, 4))
        level2, cells2, parent2, _ = refine_tetrahedra(level1, cells1)
        parent = parent1[parent2]
        # Barycentric coordinates of each child node in its filler parent (original mm).
        owner = np.full(len(level2), -1)
        owner[cells2.ravel()] = np.repeat(parent, 4)
        corners = original_mm[filler[owner]]
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        w = np.linalg.solve(edges, (level2 - corners[:, 0])[..., None])[..., 0]
        weights = np.c_[1 - w.sum(1), w]
        moved_children = np.einsum("nk,nkj->nj", weights, moved_mm[filler[owner]])
        candidates = np.nonzero(atrial_nodes)[0]
        distance, nearest = cKDTree(points[candidates]).query(level2)
        shared = distance < 2e-3
        index = np.empty(len(level2), dtype=np.int64)
        index[shared] = candidates[nearest[shared]]
        fresh = np.nonzero(~shared)[0]
        index[fresh] = len(points) + np.arange(len(fresh))
        new_points = np.vstack([new_points, moved_children[fresh]])
        new_cells = index[cells2]
        # Septal myocardium is ordinary atrial wall: material, fibers and nodal labels come
        # from the nearest plain RA/LA wall cell or node, never from a neighboring
        # specialized tract (Bachmann's bundle, sinus-node, CS bridges, crista, isthmus).
        material = np.asarray(fine["cell_data"]["Material"])
        wall_cells = np.isin(material, ATRIAL_WALL_MATERIALS)
        child_centroid = level2[cells2].mean(1)
        if filler_materials is None:
            tree = cKDTree(points[np.asarray(fine["cells"])[wall_cells]].mean(1))
            source_cell = np.nonzero(wall_cells)[0][tree.query(child_centroid)[1]]
        else:
            wanted = np.asarray(filler_materials)[parent]
            source_cell = np.empty(len(cells2), dtype=np.int64)
            for tag in np.unique(wanted):
                pool = np.nonzero(material == tag)[0]
                if not len(pool) or tag not in ATRIAL_WALL_MATERIALS:
                    raise ValueError(f"No plain atrial wall EP cells of material {tag}")
                tree = cKDTree(points[np.asarray(fine["cells"])[pool]].mean(1))
                select = wanted == tag
                source_cell[select] = pool[tree.query(child_centroid[select])[1]]
        wall_nodes = np.nonzero(np.isin(nodal_labels, ATRIAL_WALL_MATERIALS))[0]
        new_labels = nodal_labels[wall_nodes[cKDTree(points[wall_nodes]).query(level2[fresh])[1]]]
    else:
        fresh = np.zeros(0, dtype=np.int64)
        new_cells = np.zeros((0, 4), dtype=np.int64)
        source_cell = np.zeros(0, dtype=np.int64)
        new_labels = np.zeros(0, dtype=nodal_labels.dtype)
        shared = np.zeros(0, bool)
    cells = np.vstack([np.asarray(fine["cells"], dtype=np.int64), new_cells])
    negative = signed_volumes(new_points, cells) <= 0
    if negative.any():
        raise RuntimeError(f"{int(negative.sum())} EP cells invert after remodelling")
    cell_data = {k: np.concatenate([v, v[source_cell]]) for k, v in fine["cell_data"].items()}
    changed = np.nonzero(moved_nodes[np.asarray(fine["cells"])].any(1))[0]
    return {
        "points": new_points,
        "cells": cells,
        "cell_data": cell_data,
        "nodal_labels": np.r_[nodal_labels, new_labels],
        "changed_cells": changed,
        "new_cells": np.arange(len(fine["cells"]), len(cells)),
        "report": {
            "moved_nodes": int(moved_nodes.sum()),
            "filler_child_cells": len(new_cells),
            "filler_nodes_shared_with_existing": int(shared.sum()),
            "new_nodes": len(fresh),
            "min_cell_volume_ratio_changed": float(
                (
                    signed_volumes(new_points, cells[changed])
                    / signed_volumes(points, cells[changed])
                ).min()
            )
            if len(changed)
            else 1.0,
        },
    }


def patched_operators(stiffness, mass, old_points, mesh, conductivity):
    """Upstream operators with the changed and new cells' FULL-formula terms swapped.

    Cells whose nodes did not move keep their upstream entries bit for bit; the
    moved cells lose their identity-deformation contribution at the old points and
    gain it at the new points, and the filler cells add theirs. Explicit zeros are
    kept so the mass and stiffness CSR graphs stay identical.
    """
    from cardioforger.electrical.coarse_prepare import assemble_operators

    n = len(mesh["points"])
    basis = np.stack([mesh["cell_data"][k] for k in ("Fiber", "Sheet", "Sheetnormal")], -1)
    basis = basis.astype(np.float64)
    material = mesh["cell_data"]["Material"].astype(np.int64)
    changed, new = mesh["changed_cells"], mesh["new_cells"]
    padded = np.vstack([old_points, np.zeros((n - len(old_points), 3))])

    def assemble(points, index):
        return assemble_operators(
            points, mesh["cells"][index], basis[index], material[index], conductivity
        )

    m_remove, k_remove = assemble(padded, changed)
    m_add, k_add = assemble(mesh["points"], np.r_[changed, new])

    def combine(old, remove, add):
        old = sparse.coo_matrix(old)
        parts = [sparse.coo_matrix(m) for m in (remove, add)]
        rows = np.concatenate([old.row, parts[0].row, parts[1].row])
        cols = np.concatenate([old.col, parts[0].col, parts[1].col])
        data = np.concatenate([old.data, -parts[0].data, parts[1].data])
        result = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
        result.sum_duplicates()
        result.sort_indices()
        return result

    m, k = combine(mass, m_remove, m_add), combine(stiffness, k_remove, k_add)
    if not (np.array_equal(m.indptr, k.indptr) and np.array_equal(m.indices, k.indices)):
        raise ValueError("Mass/stiffness CSR topology mismatch")
    return m, k


def carry_valves_and_flow(source_prepared, prepared, max_attachment_shift_m=1e-5):
    """Re-reference the source passive valves and coarse-flow boundaries to a remodeled case.

    Both store the complete source reference. Leaflets, attachments, chords and offsets
    are kept (the attached source nodes must have moved less than the bound); the
    coarse-flow reference moves each node by its remodel displacement (initial state),
    so untouched nodes keep their exact source reference.
    """
    import dataclasses

    from cardioforger.core.case import load_case
    from cardioforger.flow.coarse_flow_geometry import (
        prepare_left_heart_boundaries,
        save_coarse_flow_geometry,
    )
    from cardioforger.valves.passive_valves import PassiveValveOptions
    from cardioforger.valves.valve_geometry import (
        load_valve_geometry,
        save_valve_geometry,
    )
    from cardioforger.valves.valve_system import VALVE_NAMES, prepare_valve_system

    source_prepared, prepared = Path(source_prepared), Path(prepared)
    with np.load(source_prepared / "mechanics/case.npz") as case:
        old = case["initial_position"]
    with np.load(prepared / "mechanics/case.npz") as case:
        new = case["initial_position"]
    report = {}
    record = json.loads((source_prepared / "valves/valves.json").read_text())
    staged = prepared / ".valves-rebased"
    staged.mkdir()
    for name in VALVE_NAMES:
        geometry = load_valve_geometry(source_prepared / f"valves/{name}.npz")
        if not np.array_equal(geometry.reference_source_nodes_m, old):
            raise ValueError(f"{name} valve does not belong to the source case")
        ids = geometry.annulus.source_node_ids.ravel()
        if geometry.roots is not None:
            ids = np.concatenate((ids, geometry.roots.source_node_ids.ravel()))
        shift = float(np.linalg.norm(new[ids] - old[ids], axis=1).max())
        if shift > max_attachment_shift_m:
            raise ValueError(f"{name} valve attachments moved {shift * 1e3:.3f} mm")
        provenance = dict(geometry.provenance)
        provenance["source_rebase"] = (
            "Bundled geometry re-referenced to the prepare-septum case: leaflets, attachments, "
            "chords and offsets unchanged; attached source nodes moved at most "
            f"{shift * 1e6:.2f} um"
        )
        save_valve_geometry(
            staged / f"{name}.npz",
            dataclasses.replace(
                geometry, reference_source_nodes_m=new.copy(), provenance=provenance
            ),
        )
        report[f"{name}_attachment_shift_m"] = shift
    metadata = prepare_valve_system(
        load_case(prepared / "mechanics", device="cpu"),
        prepared / "valves",
        supplied={name: staged / f"{name}.npz" for name in VALVE_NAMES},
        options=PassiveValveOptions(**record["mechanical_options"]),
    )
    shutil.rmtree(staged)
    for key in set(record) - set(metadata):  # provenance-only records of the source preparation
        metadata[key] = record[key]
    metadata["source_rebase"] = (
        "Bundled bootstrap valves (fingerprints %s) re-referenced to the prepare-septum case; "
        "geometry unchanged" % [v["fingerprint"][:12] for v in record["valves"]]
    )
    (prepared / "valves/valves.json").write_text(json.dumps(metadata, indent=1))
    flow_source = source_prepared / "coarse-flow.npz"
    with np.load(flow_source) as flow:
        reference = flow["reference_source_nodes_m"] + (new - old)
    geometry = prepare_left_heart_boundaries(
        prepared / "mechanics",
        reference_source_nodes_m=reference,
        source_snapshot_sha256=file_sha256(flow_source),
    )
    save_coarse_flow_geometry(prepared / "coarse-flow.npz", geometry)
    report["coarse_flow_fingerprint"] = geometry.fingerprint()
    report["valve_fingerprints"] = {v["name"]: v["fingerprint"] for v in metadata["valves"]}
    return report


def prepare_septum_data(data, output, options=None, workers=4):
    """Write a fresh data directory with the remodeled septum and prepare it.

    ``data`` is a prepared bootstrap directory (``source/`` and ``prepared/``).
    The output has the same layout, so ``bootstrap.simulation_command`` runs it
    unchanged. Passive valves and coarse-flow boundaries, when present, are
    re-referenced to the new case (``carry_valves_and_flow``).
    """
    import meshio

    from cardioforger.core.case import prepare_case
    from cardioforger.coupling.feedback import prepare_feedback, read_conductivity
    from cardioforger.coupling.mapping import prepare_ep_mapping
    from cardioforger.electrical.ep_prepare import (
        prepare_electrophysiology,
        read_petsc_matrix,
        read_petsc_vector,
    )

    data, output = Path(data).resolve(), Path(output).resolve()
    if output.exists():
        raise FileExistsError(f"Use a fresh output directory: {output}")
    source = data / "source/JPhys"
    mapping_record = json.loads((data / "prepared/mapping/mapping.json").read_text())
    if mapping_record["ep_sha256"] != file_sha256(source / "geoFiles/EP.vtu"):
        raise ValueError("Prepared mapping does not belong to this EP mesh")
    stage = output.with_name(f".{output.name}.partial")
    if stage.exists():
        shutil.rmtree(stage)
    regenerated = {
        "JPhys/geoFiles/EP.vtu",
        "JPhys/geoFiles/heart.mat",
        "JPhys/geoFiles/heart.mass.mat",
        "JPhys/geoFiles/heart.vec",
        "JPhys/tetgen/heartT4.node",
        "JPhys/tetgen/heartT4.ele",
        "JPhys/tetgen/heartT4.bases",
        "JPhys/tetgen/UnloadedState_Final.node",
        "JPhys/tetgen/InflatedState.node",
        "valves",
        "coarse-flow.npz",
    }
    shutil.copytree(
        data / "source",
        stage / "source",
        ignore=lambda folder, names: [
            n for n in names if str((Path(folder) / n).relative_to(data / "source")) in regenerated
        ],
    )
    target = stage / "source/JPhys"
    tetgen = source / "tetgen"
    unit = 1e-3
    read = lambda name: np.loadtxt(tetgen / name, skiprows=1)  # noqa: E731
    nodes = read("heartT4.node")
    elements = np.loadtxt(tetgen / "heartT4.ele", skiprows=1, dtype=np.int64)
    surfaces = np.loadtxt(tetgen / "heartT4.sur", skiprows=1, dtype=np.int64)
    bases = read("heartT4.bases")[:, 1:].reshape(-1, 3, 3)
    states = {
        "original": nodes[:, 1:4] * unit,
        "unloaded": read("UnloadedState_Final.node")[:, 1:4] * unit,
        "inflated": read("InflatedState.node")[:, 1:4] * unit,
    }
    cells, labels = elements[:, 1:5] - 1, elements[:, 5]
    triangles, surface_ids = surfaces[:, 1:4] - 1, surfaces[:, 4]
    moved, new_cells, new_labels, new_bases, report, _ = remodel_mechanics(
        states, cells, labels, bases, triangles, surface_ids, options
    )
    filler = new_cells[len(cells) :]
    for name, file in (
        ("original", "heartT4.node"),
        ("unloaded", "UnloadedState_Final.node"),
        ("inflated", "InflatedState.node"),
    ):
        changed = np.abs(moved[name] - states[name]).max(1) > 0
        _write_nodes(tetgen / file, target / "tetgen" / file, changed, moved[name] / unit)
    _append_elements(
        tetgen / "heartT4.ele", target / "tetgen/heartT4.ele", filler, new_labels[len(cells) :]
    )
    _append_bases(
        tetgen / "heartT4.bases", target / "tetgen/heartT4.bases", new_bases[len(cells) :]
    )

    fine = meshio.read(source / "geoFiles/EP.vtu")
    fine_mesh = {
        "points": fine.points,
        "cells": fine.get_cells_type("tetra"),
        "cell_data": {k: v["tetra"] for k, v in fine.cell_data_dict.items()},
    }
    nodal = read_petsc_vector(source / "geoFiles/heart.vec").astype(np.int64)
    with np.load(data / "prepared/mapping/mapping.npz") as mapping:
        reverse_points, reverse_weights = mapping["reverse_points"], mapping["reverse_weights"]
    mesh = remodel_electrical(
        fine_mesh,
        nodal,
        reverse_points,
        reverse_weights,
        states["original"] / unit,
        moved["original"] / unit,
        filler,
        # Flipped filler cells need one tissue tag per mechanical cell, otherwise their
        # containing-tissue forward mapping can become ambiguous (5 cells on v6 + flips).
        filler_materials=new_labels[len(cells) :]
        if (options or {}).get("filler_flip_quality", FILLER_FLIP_QUALITY) > 0
        else None,
    )
    meshio.write(
        target / "geoFiles/EP.vtu",
        meshio.Mesh(
            mesh["points"].astype(fine.points.dtype),
            [("tetra", mesh["cells"].astype(fine_mesh["cells"].dtype))],
            cell_data={
                k: [v.astype(fine_mesh["cell_data"][k].dtype)] for k, v in mesh["cell_data"].items()
            },
        ),
        binary=True,
    )
    stored = meshio.read(target / "geoFiles/EP.vtu").points.astype(np.float64)
    mesh["points"] = stored  # assemble with the coordinates the EP solver will read
    conductivity = read_conductivity(source / "materialFiles/materialIntra.def")
    mass, stiffness = patched_operators(
        read_petsc_matrix(source / "geoFiles/heart.mat"),
        read_petsc_matrix(source / "geoFiles/heart.mass.mat"),
        np.asarray(fine.points, dtype=np.float64),
        mesh,
        conductivity,
    )
    del fine, fine_mesh
    write_petsc_matrix(target / "geoFiles/heart.mat", stiffness)
    write_petsc_matrix(target / "geoFiles/heart.mass.mat", mass)
    write_petsc_vector(target / "geoFiles/heart.vec", mesh["nodal_labels"].astype(np.float64))
    report["electrical"] = mesh["report"] | {
        "nodes": len(mesh["points"]),
        "cells": len(mesh["cells"]),
        "operators": "upstream heart.mat/heart.mass.mat entries kept for unchanged cells; "
        "moved and filler cells use the FULL formula at identity deformation "
        "(coarse_prepare.assemble_operators). With --feedback both operators are "
        "reassembled from the mapped geometry at run time.",
    }
    prepared = stage / "prepared"
    settings = target / "settings/ultrasound_IV.xml"
    prepare_case(settings, prepared / "mechanics")
    report["reference_shapes"] = match_initial_deformation(
        prepared / "mechanics/case.npz",
        data / "prepared/mechanics/case.npz",
        report.pop("filler_reference"),
    )
    prepare_electrophysiology(target, stage / "source/cell-fixtures", prepared / "electrical")
    prepare_feedback(
        target / "geoFiles/EP.vtu",
        target / "materialFiles/materialIntra.def",
        prepared / "feedback",
    )
    prepare_ep_mapping(
        target / "geoFiles/EP.vtu",
        prepared / "mechanics",
        prepared / "mapping",
        workers=workers,
        reverse=True,
        reverse_policy="minimum-extrapolation",
        reverse_tolerance=2e-4,
        forward_policy="containing-tissue",
    )
    report["source_data"] = str(data)
    if (data / "prepared/valves").is_dir() and (data / "prepared/coarse-flow.npz").is_file():
        report["valves_and_flow"] = carry_valves_and_flow(data / "prepared", prepared)
    report["files_sha256"] = {
        str(p.relative_to(stage)): file_sha256(p)
        for p in sorted(stage.rglob("*"))
        if p.is_file()
        and (
            p.relative_to(stage).parts[0] == "prepared"
            or p.relative_to(stage).as_posix().removeprefix("source/") in regenerated
        )
    }
    (stage / "septum-remodel.json").write_text(json.dumps(report, indent=2, default=float) + "\n")
    stage.rename(output)
    return report
