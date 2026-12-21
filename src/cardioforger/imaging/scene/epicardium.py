"""Epicardial surface of the tetrahedral mesh and groove indicators.

The epicardial surface is the set of triangular faces of myocardial elements
(labels 30-33) that belong to exactly one myocardial element, are not faces of a
chamber cavity surface and are not shared with a valve/closure/vessel block
(labels 34-39: those faces are the myocardium-to-block junction, not the outside of
the heart). Faces shared with surround elements (60/61) or with nothing are kept.
Triangles are oriented outward (away from their element's fourth vertex) in the
reference configuration; the triangle list is topology and is reused for every frame,
only the per-vertex normals are recomputed from the deformed positions.

Groove indicators are Euclidean (not geodesic) distances in the reference
configuration from each epicardial vertex to a locus vertex set:

- AV groove: vertices shared by a mitral/tricuspid block (labels 37, 36) and a
  myocardial element, i.e. the annulus ring. This ring lies inside the wall, so the
  distance at the epicardium is about the wall thickness at the annulus, not zero;
  the groove width of the spec absorbs that offset (declared approximation).
- Interventricular groove: ``element_chamber`` only resolves myocardial elements touching a
  cavity, so epicardial elements are unresolved. Instead each epicardial vertex of a
  ventricular-label (30/31) element is assigned to the LV or RV by the nearer of the two
  cavity surfaces (Euclidean distance to cavity vertices); the locus is the set of epicardial
  vertices on an epicardial edge whose end points are assigned to different ventricles.
  This equidistance curve approximates the anterior and posterior grooves within a few mm
  (the thin RV free wall shifts it toward the RV side); it is not anatomy. The same rule gives
  each epicardial vertex its region (``side``: LV, RV or atrial).

``closing_depth`` is the groove depth used to fill grooves with fat: the depth of each epicardial
vertex below a morphological closing (radius r) of the heart solid, i.e. how far a sac that
bridges every concavity narrower than about 2r lies above it. The heart solid (every non-surround
element plus enclosed cavities) is rasterized on a ``CLOSING_SPACING_M`` grid in the reference
configuration; the closing and the depth use exact Euclidean distance transforms
(``depth = max(0, d_closed - d_heart)``, ``d`` the distance to the outside of each solid,
trilinearly sampled). It is zero on convex parts up to grid rounding.

``interatrial_gap`` finds where the left and right atrial walls face each other across a narrow
slit. Labels 32/33 do not tell LA from RA, so each atrial epicardial vertex and triangle is
assigned to the nearer atrial cavity (the ventricular rule above). The gap at a vertex is the
distance to the closest point of the other atrium's epicardial triangles, counted only when that
point lies in front of the vertex (within 60 degrees of its outward normal), so neighbors along
the outer LA/RA junction do not count.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy import ndimage
from scipy.spatial import cKDTree

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.frames import ImagingFrame
from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

AV_BLOCK_LABELS = (36, 37)
MAX_NODES = 2_000_000  # face keys are a*N*N + b*N + c in int64
SURROUND_LABELS = (60, 61)
CLOSING_SPACING_M = 0.001
LV, RV, ATRIAL = 0, 1, -1


def device_positions(positions, device):
    """(N, 3) float64 tensor on ``device`` from a tensor or a (possibly read-only) array."""
    if torch.is_tensor(positions):
        return positions.to(device=device, dtype=torch.float64)
    return torch.as_tensor(np.array(positions, dtype=np.float64), device=device)


def _face_keys(faces, node_count):
    ordered = faces.sort(dim=1).values
    return (ordered[:, 0] * node_count + ordered[:, 1]) * node_count + ordered[:, 2]


def _cell_faces(cells):
    """All four faces of each cell: (4E, 3) vertices and the opposite vertex (4E,)."""
    faces, opposite = [], []
    for drop in range(4):
        keep = [i for i in range(4) if i != drop]
        faces.append(cells[:, keep])
        opposite.append(cells[:, drop])
    return torch.cat(faces), torch.cat(opposite)


def vertex_normals(triangles, positions, node_count):
    """Area-weighted unit vertex normals (N, 3); zero rows for vertices without triangles."""
    points = device_positions(positions, triangles.device)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    face = torch.cross(b - a, c - a, dim=1)  # length = 2 x area
    normals = torch.zeros(node_count, 3, dtype=torch.float64, device=triangles.device)
    for i in range(3):
        normals.index_add_(0, triangles[:, i], face)
    length = normals.norm(dim=1, keepdim=True)
    return torch.where(length > 0, normals / length.clamp(min=1e-300), torch.zeros_like(normals))


def offset_triangles_valid(triangles, positions, offset_m, node_count, min_ratio=0.05):
    """(T,) bool: the triangle offset by ``offset_m`` (N,) along the vertex normals keeps its
    orientation and at least ``min_ratio`` of its projected area (it neither flips nor
    degenerates, which happens where the offset exceeds the local concave curvature radius)."""
    points = device_positions(positions, triangles.device)
    moved = points + offset_m[:, None] * vertex_normals(triangles, points, node_count)
    a, b, c = (points[triangles[:, i]] for i in range(3))
    p, q, r = (moved[triangles[:, i]] for i in range(3))
    base = torch.cross(b - a, c - a, dim=1)
    return (torch.cross(q - p, r - p, dim=1) * base).sum(1) > min_ratio * (base * base).sum(1)


@dataclass
class EpicardialSurface:
    triangles: torch.Tensor  # (T, 3) int64 mesh vertex ids, outward oriented (reference)
    element: torch.Tensor  # (T,) int64 owning myocardial element
    vertex_ids: torch.Tensor  # (V,) int64 sorted unique vertices of the triangles
    normals: torch.Tensor  # (N, 3) float64 reference outward unit normals, 0 off the surface
    node_count: int
    summary: dict


def epicardial_surface(parts, reference_positions):
    """Epicardial triangles, per-vertex outward normals and a summary; see module docstring."""
    cells, labels = parts.cells, parts.labels
    device = cells.device
    n = parts.node_count
    if n >= MAX_NODES:
        raise ValueError("Mesh too large for the face-key encoding")
    points = device_positions(reference_positions, device)
    if points.shape != (n, 3):
        raise ValueError("Reference positions must be (node_count, 3)")
    myo = torch.isin(labels, torch.tensor(mesh_parts.MYOCARDIUM_LABELS, device=device))
    myo_index = torch.nonzero(myo).squeeze(1)
    faces, opposite = _cell_faces(cells[myo_index])
    owner = myo_index.repeat(4)
    keys = _face_keys(faces, n)
    _, inverse, count = torch.unique(keys, return_inverse=True, return_counts=True)
    single = count[inverse] == 1
    excluded = {}
    block = torch.isin(labels, torch.tensor(mesh_parts.LUMEN_PROXY_LABELS, device=device))
    block_faces, _ = _cell_faces(cells[block])
    on_block = torch.isin(keys, _face_keys(block_faces, n))
    cavity = torch.cat([t.to(device) for t in parts.cavity_triangles.values()])
    on_cavity = torch.isin(keys, _face_keys(cavity, n))
    excluded["shared_with_valve_block"] = int((single & on_block & ~on_cavity).sum())
    excluded["cavity"] = int((single & on_cavity).sum())
    keep = single & ~on_block & ~on_cavity
    faces, opposite, owner = faces[keep], opposite[keep], owner[keep]
    a, b, c = (points[faces[:, i]] for i in range(3))
    normal = torch.cross(b - a, c - a, dim=1)
    inward = (a + b + c) / 3 - points[opposite]
    flip = (normal * inward).sum(1) < 0
    faces = torch.where(flip[:, None], faces[:, [0, 2, 1]], faces)
    vertex_ids = torch.unique(faces)
    normals = vertex_normals(faces, points, n)
    summary = {
        "triangles": len(faces),
        "vertices": len(vertex_ids),
        "excluded_single_faces": excluded,
        "rule": (
            "faces of labels 30-33 elements owned by exactly one myocardial element, minus "
            "cavity faces and faces shared with 34-39 blocks; outward = away from the "
            "owner element's fourth vertex (reference configuration)"
        ),
    }
    return EpicardialSurface(faces, owner, vertex_ids, normals, n, summary)


@dataclass
class GrooveIndicators:
    av_m: torch.Tensor  # (N,) distance to the AV annulus locus; inf off the surface or no locus
    iv_m: torch.Tensor  # (N,) distance to the interventricular locus; inf likewise
    side: torch.Tensor  # (N,) int8 LV (0) / RV (1) on ventricular epicardium, else ATRIAL (-1)
    av_locus_vertices: int
    iv_locus_vertices: int


def _nearest_distance(source, target, chunk=1 << 22):
    """Distance from each source point to the nearest target point (inf if no target)."""
    if (
        len(source) * len(target) > chunk
        and not source.requires_grad
        and not target.requires_grad
        and torch.autograd.forward_ad.unpack_dual(source).tangent is None
        and torch.autograd.forward_ad.unpack_dual(target).tangent is None
    ):
        query, reference = source.detach().cpu().numpy(), target.detach().cpu().numpy()
        if np.isfinite(query).all() and np.isfinite(reference).all():
            distance, _ = cKDTree(reference).query(query, eps=0)
            return torch.as_tensor(distance, dtype=torch.float64, device=source.device)
    out = torch.full((len(source),), float("inf"), dtype=torch.float64, device=source.device)
    if len(target) == 0 or len(source) == 0:
        return out
    step = max(1, chunk // len(target))
    for start in range(0, len(source), step):
        block = source[start : start + step]
        out[start : start + step] = torch.cdist(block, target).min(dim=1).values
    return out


def epicardial_av_distance(parts, surface, reference_positions):
    """Surface-path distance from the exposed atrial/ventricular myocardial seam.

    This preparation-only alternative avoids projecting an internal valve ring
    through a fixed wall offset. It fails when topology does not expose a seam;
    it never invents one. Edge-path distances overestimate smooth geodesics.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    triangles = surface.triangles.detach().cpu().numpy()
    labels = parts.labels[surface.element].detach().cpu().numpy()
    points = device_positions(reference_positions, surface.triangles.device).cpu().numpy()
    atrial = np.unique(triangles[np.isin(labels, (32, 33))])
    ventricular = np.unique(triangles[np.isin(labels, (30, 31))])
    seam = np.intersect1d(atrial, ventricular)
    if len(seam) < 3:
        raise ValueError("No resolved epicardial atrioventricular seam")
    edges = np.concatenate([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    lengths = np.linalg.norm(points[edges[:, 0]] - points[edges[:, 1]], axis=1)
    graph = coo_matrix(
        (
            np.tile(lengths, 2),
            (
                np.concatenate((edges[:, 0], edges[:, 1])),
                np.concatenate((edges[:, 1], edges[:, 0])),
            ),
        ),
        shape=(surface.node_count, surface.node_count),
    ).tocsr()
    distance = dijkstra(graph, directed=False, indices=seam, min_only=True)
    return torch.as_tensor(distance, device=surface.triangles.device), seam


def groove_indicators(parts, surface, reference_positions):
    """Euclidean distances (m) from epicardial vertices to the AV and IV groove loci."""
    cells, labels = parts.cells, parts.labels
    device = cells.device
    points = device_positions(reference_positions, device)
    n = parts.node_count
    myo_vertex = torch.zeros(n, dtype=torch.bool, device=device)
    myo = torch.isin(labels, torch.tensor(mesh_parts.MYOCARDIUM_LABELS, device=device))
    myo_vertex[cells[myo].reshape(-1)] = True
    av_block = torch.isin(labels, torch.tensor(AV_BLOCK_LABELS, device=device))
    block_vertex = torch.zeros(n, dtype=torch.bool, device=device)
    block_vertex[cells[av_block].reshape(-1)] = True
    av_locus = torch.nonzero(block_vertex & myo_vertex).squeeze(1)
    ventricular = torch.isin(labels, torch.tensor((30, 31), device=device))
    ventricular_vertex = torch.zeros(n, dtype=torch.bool, device=device)
    ventricular_vertex[cells[ventricular].reshape(-1)] = True
    on_surface = torch.zeros(n, dtype=torch.bool, device=device)
    on_surface[surface.vertex_ids] = True
    candidates = torch.nonzero(on_surface & ventricular_vertex).squeeze(1)
    near = []
    for name in ("LV", "RV"):
        cavity_vertices = torch.unique(parts.cavity_triangles[name].to(device))
        near.append(_nearest_distance(points[candidates], points[cavity_vertices]))
    side = torch.full((n,), -1, dtype=torch.int8, device=device)
    side[candidates] = (near[1] < near[0]).to(torch.int8)
    tri = surface.triangles
    differs = torch.zeros(n, dtype=torch.bool, device=device)
    for i, j in ((0, 1), (1, 2), (2, 0)):
        si, sj = side[tri[:, i]], side[tri[:, j]]
        edge = (si >= 0) & (sj >= 0) & (si != sj)
        differs[tri[edge, i]] = True
        differs[tri[edge, j]] = True
    iv_locus = torch.nonzero(differs).squeeze(1)
    inf = torch.full((n,), float("inf"), dtype=torch.float64, device=device)
    av, iv = inf.clone(), inf.clone()
    ids = surface.vertex_ids
    av[ids] = _nearest_distance(points[ids], points[av_locus])
    iv[ids] = _nearest_distance(points[ids], points[iv_locus])
    return GrooveIndicators(av, iv, side, len(av_locus), len(iv_locus))


def interatrial_gap(parts, surface, reference_positions, max_m, chunk=256):
    """Gap (N,) float64 from each atrial epicardial vertex to the facing epicardium of the other
    atrium (inf where none within ``max_m`` lies in front, and off the atria); see the module
    docstring."""
    from cardioforger.imaging.scene.paint import closest_point_barycentric_torch

    device = parts.cells.device
    points = device_positions(reference_positions, device)
    gap = torch.full((parts.node_count,), float("inf"), dtype=torch.float64, device=device)
    tri = surface.triangles
    atrial = torch.isin(parts.labels[surface.element], torch.tensor((32, 33), device=device))
    tri = tri[atrial]
    if len(tri) == 0:
        return gap
    vertices = torch.unique(tri)
    cavities = [torch.unique(parts.cavity_triangles[k].to(device)) for k in ("LA", "RA")]

    def is_left(x):
        near = [_nearest_distance(x, points[v]) for v in cavities]
        return near[0] < near[1]

    left_vertex = is_left(points[vertices])
    left_tri = is_left(points[tri].mean(1))
    for side in (True, False):
        source = vertices[left_vertex == side]
        target = tri[left_tri != side]
        if len(source) == 0 or len(target) == 0:
            continue
        a, b, c = (points[target[:, i]] for i in range(3))
        centre = (a + b + c) / 3
        reach = max_m + torch.stack([a, b, c]).sub(centre).norm(dim=2).amax()
        for start in range(0, len(source), chunk):
            ids = source[start : start + chunk]
            p = points[ids]
            near = torch.cdist(p, centre) <= reach  # (S, T) candidate pairs
            row, col = torch.nonzero(near, as_tuple=True)
            if len(row) == 0:
                continue
            w = closest_point_barycentric_torch(p[row], a[col], b[col], c[col])
            q = w[:, :1] * a[col] + w[:, 1:2] * b[col] + w[:, 2:] * c[col]
            d = q - p[row]
            dist = d.norm(dim=1)
            front = (d * surface.normals[ids][row]).sum(1) > 0.5 * dist
            dist = torch.where(front & (dist <= max_m), dist, torch.full_like(dist, float("inf")))
            best = torch.full((len(ids),), float("inf"), dtype=torch.float64, device=device)
            gap[ids] = best.scatter_reduce(0, row, dist, "amin")
    return gap


def _inside_distance_at(solid, points, spacing):
    """Exact EDT distances at selected integer voxels, without a dense field.

    Every nearest exterior voxel lies on the six-neighbor exterior boundary.
    Compute physical squared offsets in SciPy EDT's axis order. Degenerate masks
    retain SciPy's original implicit-boundary convention.
    """
    inside = solid[tuple(points.T)]
    result = np.zeros(len(points), dtype=np.float64)
    if not inside.any():
        return result
    boundary = ~solid & ndimage.binary_dilation(solid)
    exterior = np.argwhere(boundary)
    if not len(exterior):
        return ndimage.distance_transform_edt(solid, sampling=spacing)[tuple(points.T)]
    _, nearest = cKDTree(exterior).query(points[inside], eps=0)
    offset = (exterior[nearest] - points[inside]).astype(np.float64).T
    offset *= spacing
    result[inside] = np.sqrt(np.add.reduce(offset * offset, axis=0))
    return result


def _sample_depth_difference(closed, solid, index, spacing):
    """Original trilinear EDT difference at required vertex positions only."""
    maximum = np.array(solid.shape) - 1
    selected = np.clip(index, 0, maximum)
    lower = np.floor(selected).astype(np.int64)
    fraction = selected - lower
    corners = np.array([(x, y, z) for x in (0, 1) for y in (0, 1) for z in (0, 1)])
    vertices = np.minimum(lower[:, None] + corners, maximum)
    linear = np.ravel_multi_index(vertices.reshape(-1, 3).T, solid.shape)
    unique, inverse = np.unique(linear, return_inverse=True)
    points = np.column_stack(np.unravel_index(unique, solid.shape))
    difference = _inside_distance_at(closed, points, spacing) - _inside_distance_at(
        solid, points, spacing
    )
    cells = difference[inverse].reshape(len(index), 2, 2, 2)
    coordinates = np.vstack((np.arange(len(index)), fraction.T))
    return ndimage.map_coordinates(cells, coordinates, order=1, mode="nearest")


def closing_depth(parts, reference_positions, vertex_ids, radius_m):
    """Depth (N,) float64 of ``vertex_ids`` below the radius-``radius_m`` closing of the heart
    solid (0 elsewhere); see the module docstring."""
    device = parts.cells.device
    points = device_positions(reference_positions, device)
    depth = torch.zeros(parts.node_count, dtype=torch.float64, device=device)
    if radius_m <= 0 or len(vertex_ids) == 0:
        return depth
    h = CLOSING_SPACING_M
    heart = ~torch.isin(parts.labels, torch.tensor(SURROUND_LABELS, device=device))
    nodes = points[torch.unique(parts.cells[heart])]
    pad = radius_m + 3 * h
    low = nodes.min(0).values.cpu().numpy() - pad
    high = nodes.max(0).values.cpu().numpy() + pad
    grid = VoxelGrid.from_bounds((tuple(low), tuple(high)), h)
    frame = ImagingFrame(
        time_s=0.0,
        positions_m=points.cpu().numpy(),
        vertex_ids=np.arange(parts.node_count),
        mesh_identity=parts.mesh_identity,
        source_identity="0" * 64,
    )
    part_id = rasterize_grid(frame, parts, grid, device).part_id
    outside = torch.tensor((0, *SURROUND_LABELS), device=device, dtype=part_id.dtype)
    solid = ndimage.binary_fill_holes(~torch.isin(part_id, outside).cpu().numpy())
    dilated = ndimage.distance_transform_edt(~solid, sampling=h) <= radius_m
    closed = (ndimage.distance_transform_edt(dilated, sampling=h) > radius_m) | solid
    index = (grid.to_grid(points[vertex_ids]) / h - 0.5).cpu().numpy()
    sampled = _sample_depth_difference(closed, solid, index, h)
    depth[vertex_ids] = torch.as_tensor(sampled, device=device).clamp(min=0)
    return depth
