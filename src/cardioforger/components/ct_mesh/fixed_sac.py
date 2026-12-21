"""Fixed pericardial sac around the ventricles and lower atria, plus fat (experimental).

The pericardial pad (labels 60/61, contact 160/161) is replaced by a smooth triangle surface that is
fixed in space. It is built from the mesh's own labels only:

* AV frame: plane through the nodes of the tricuspid and mitral ring cells (36, 37), normal ``n``
  from the ventricles towards the atria;
* the cut height ``z_cut = atrial_fraction * h_A`` above the plane, ``h_A`` a percentile of the atrial
  node heights (the sac is open towards the base);
* solid: the heart solid is the tetrahedra of ventricles (30, 31), valve rings (34-37), atria (32, 33)
  and fat (2001) when present, with the blood cavities filled. Cavities are the regions that the
  cavity surfaces (130-133 with the orifice and vein-cap disks 171-174, 181-187) enclose; they are found
  by a flood fill from outside on a voxel grid (``solid_grid_m``), the vessel lumens stay outside. The
  pad (60, 61) and passive vessel walls (40) are never part of the solid;
* shape rule: ``closing_radius_m = R`` closes the solid with a ball of radius R (dilation by R, then
  erosion by R, distance transforms on the grid; R = 0 is the solid itself): every groove narrower
  than about 2R is bridged and every hollow broader than that is followed. ``closing_radius_m =
  None`` keeps the earlier rule, the convex hull of the nodes of ventricles, rings, fat and the atria
  below the cut (R tending to infinity), so the earlier cases stay reproducible;
* optional smoothing (off by default, ``sac_defaults.DEFAULT_SMOOTHING_SIGMA_M``; 4 mm is the
  selectable value): a pericardium is a smooth membrane and the heart slides along the sac, so bumps of a few
  mm with a wavelength of 5-15 mm of the offset surface (a closing fills hollows but keeps every bump)
  would act as detents. The signed distance of the closed solid is filtered with a Gaussian of
  ``smoothing_sigma_m`` before the level set is taken, with the filtered field never
  lower than the original minus ``smoothing_inward_limit_m`` (1 mm): the smoothing moves the sac
  inward by at most that, so the rest gap below keeps a margin and the contour offset rises only as
  far as the rest gap needs (hollows between bumps are bridged, the sac may sit farther there);
* sac: the ``film_offset`` level set of the signed distance to that solid, clipped at the plane
  ``h = z_cut``, minus every triangle within ``vessel_clearance`` of a passive vessel wall node
  (label 40) (holes where vessels leave), minus the atrial wall farther than ``atrial_reach_ring_radii``
  mean AV ring radii (1.0, 27 mm on the whole model) from the nearest AV ring node (atrial cells only:
  the venous inflow floor of the right atrium and the pulmonary vein region carry no sac), minus
  every flap and sliver narrower than ``min_sheet_width_m`` (10 mm; geodesic opening of the sheet by
  half the width, from the cut rim and from every hole alike), and minus every piece that these cuts
  leave disconnected from the main sheet (a fragment between vessel walls is never a sac in front of
  the heart; ``fixed_sac_no_island``, ``fixed_sac_min_sheet_width``). The defaults are the closing
  rule with R = 8 mm; ``closing_radius_m = None`` is the convex hull (none of the three cuts above
  applies to it).

The finished triangles are measured, not assumed: the contour offset is raised until every heart node
that the sac faces lies at least ``rest_gap_fraction * film_offset`` from the final triangles (the
build fails otherwise). The sac has no cells. It is appended to the case as fixed nodes without cells
(``fixed_sac_case``).

Signed distance field (``FixedSac.field``, written by ``fixed_sac_case`` as ``case/sac_field.npz``):
``phi`` is the signed distance to the closed sac solid (closing plus offset, before the cut-plane
clip and the vessel clearance, so it is smooth everywhere including beyond the open rim): negative
inside (towards the heart), zero on the sac, positive outside. Arrays: ``phi`` float32 of shape
``(nx, ny, nz)``, ``origin_m`` (3,), ``spacing_m`` (scalar, equal in the three axes), the value at
``phi[i, j, k]`` belongs to the point ``origin_m + spacing_m * (i, j, k)`` in the case coordinates
(metres), axes x, y, z in that order, C-order array. It covers the bounding box of the heart nodes
and the sac with ``margin_m`` (at least 0.03 m) on every side. For the closing rule the closed
solid is the decimated closed contour surface itself, so the delivered triangles lie on phi = 0 up
to the interpolation of the grid (trilinear); for the convex hull phi is the exact distance to the
hull minus the final offset. Accuracy and smoothness are in the record (``field``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from multiprocessing import Pool

import numpy as np
import pyvista as pv
from scipy import ndimage
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components, dijkstra
from scipy.spatial import ConvexHull, cKDTree

from cardioforger.components.ct_mesh import contract
from cardioforger.components.ct_mesh.sac_defaults import (
    DEFAULT_FILM_OFFSET_M,
    DEFAULT_SMOOTHING_SIGMA_M,
)

SAC_FACE = 194  # fixed sac inner surface, slave of the sliding contact
UNDER_FAT_PATCH = 196  # myocardium under the fat that the sac covers (film patch 'epicardium')
HEART_PATCH = 195  # heart envelope faces that the sac faces, master of the sliding contact
FORMAT = "fixed-hull-sac-v1"  # the case format; the shape rule is in the record ("shape")
VENTRICLES, RINGS, ATRIA, VESSEL, FAT = (30, 31), (34, 35, 36, 37), (32, 33), (40,), (2001,)
AV_RINGS = (36, 37)
HEART_TISSUE = VENTRICLES + RINGS + ATRIA + FAT
# cavity surfaces with their orifice and vein-cap disks (contract.CHAMBERS, CAP_SURFACES): they close the
# blood cavities of the four chambers; the arterial lumens and vessel walls stay outside
CAVITY_SHELL = (130, 131, 132, 133, 171, 172, 173, 174, 181, 182, 183, 184, 185, 186, 187)
CHAMBER_SURFACES = (130, 131, 132, 133)
# tags of cavity, orifice, lumen and bore faces: boundary faces of the tetrahedra but no outer surface
NOT_OUTER_SURFACES = (*CAVITY_SHELL, 175, 176, 177, 178, 188, 2401, 2404)
FIELD_MARGIN_MIN_M = 0.03


class FixedSacError(ValueError):
    """The sac could not be built to its stated requirements."""


@dataclass(frozen=True)
class FixedSacParameters:
    atrial_fraction: float = 0.5  # of the atrial height h_A: the cut plane of the open base
    atrial_percentile: float = (
        95.0  # h_A: this percentile of atrial node heights above the AV plane
    )
    film_offset_m: float = (
        DEFAULT_FILM_OFFSET_M  # nominal offset of the sac from the hull (sac_defaults)
    )
    vessel_clearance_m: float = 0.005  # sac triangles closer than this to a vessel wall node go
    rest_gap_fraction: float = 0.5  # every faced heart node at least this fraction of the offset
    grid_m: float = 0.0015  # voxel of the signed-distance contour
    target_triangles: int = 5000
    closing_radius_m: float | None = 0.008  # ball radius R of the closing; None = convex hull
    solid_grid_m: float = 0.001  # voxel of the heart solid and its closing
    field_grid_m: float = 0.001  # spacing of the written signed distance field
    field_margin_m: float = 0.03  # field margin around the heart and the sac (at least 0.03)
    max_iterations: int = 8
    margin_m: float = 5e-5  # extra offset added per correction
    main_area_fraction: float = 0.9  # the main sheet must keep at least this share of the area
    atrial_reach_ring_radii: float | None = 1.0  # atrial wall farther than this many AV ring
    # radii from the AV ring nodes: no sac (the venous inflow region of the atria is not covered)
    smoothing_sigma_m: float | None = (
        DEFAULT_SMOOTHING_SIGMA_M  # Gaussian of the distance field before the contour (sac_defaults; 0.004 m is the smoothed option)
    )
    smoothing_inward_limit_m: float = (
        0.001  # the smoothing moves the contour inward by at most this
    )
    min_sheet_width_m: float | None = 0.010  # flaps and slivers narrower than this are cut off
    workers: int = 16


@dataclass
class FixedSac:
    nodes_m: np.ndarray  # (K, 3) sac vertices, outward-oriented triangles
    triangles: np.ndarray  # (T, 3) indices into nodes_m
    frame: dict  # AV-plane center, normal, z_cut, h_A (m)
    record: dict
    field: dict | None = None  # signed distance field, see the module docstring


# ------------------------------------------------------------------------------- geometry
def _cell_nodes(cells, labels, which):
    return np.unique(cells[np.isin(labels, which)])


def av_frame(nodes_m, cells, labels, ventricle_nodes=None, atrial_nodes=None):
    """Plane through the nodes of the tricuspid and mitral ring cells; normal towards the atria."""
    ring = _cell_nodes(cells, labels, AV_RINGS)
    if len(ring) < 12:
        raise FixedSacError("no tricuspid/mitral ring cells (36, 37): the AV plane is undefined")
    centre = nodes_m[ring].mean(0)
    _, _, vt = np.linalg.svd(nodes_m[ring] - centre)
    normal = vt[2]
    vent = _cell_nodes(cells, labels, VENTRICLES) if ventricle_nodes is None else ventricle_nodes
    atria = _cell_nodes(cells, labels, ATRIA) if atrial_nodes is None else atrial_nodes
    if (nodes_m[atria].mean(0) - nodes_m[vent].mean(0)) @ normal < 0:
        normal = -normal
    return centre, normal


def hull_point_set(nodes_m, cells, labels, parameters):
    """(point node ids, frame dict) of the hull rule."""
    vent = _cell_nodes(cells, labels, VENTRICLES)
    atria = _cell_nodes(cells, labels, ATRIA)
    centre, normal = av_frame(nodes_m, cells, labels, vent, atria)
    height = lambda ids: (nodes_m[ids] - centre) @ normal  # noqa: E731
    h_a = float(np.percentile(height(atria), parameters.atrial_percentile))
    z_cut = parameters.atrial_fraction * h_a
    ids = np.unique(
        np.concatenate(
            [
                vent,
                _cell_nodes(cells, labels, RINGS),
                _cell_nodes(cells, labels, FAT),
                atria[height(atria) <= z_cut],
            ]
        )
    )
    ids = ids[height(ids) <= z_cut]
    frame = {"centre_m": centre.tolist(), "normal": normal.tolist(), "z_cut_m": z_cut, "h_a_m": h_a}
    return ids, frame


_distance_function = None


def _init_distance(poly):
    global _distance_function
    import vtk

    _distance_function = vtk.vtkImplicitPolyDataDistance()
    _distance_function.SetInput(poly)


def _evaluate(points):
    return np.array([_distance_function.EvaluateFunction(p) for p in points])


def hull_polydata(points_mm):
    hull = ConvexHull(points_mm)
    centre = points_mm[hull.vertices].mean(0)
    f = hull.simplices.copy()
    n = np.cross(points_mm[f[:, 1]] - points_mm[f[:, 0]], points_mm[f[:, 2]] - points_mm[f[:, 0]])
    flip = ((points_mm[f[:, 0]] - centre) * n).sum(1) < 0
    f[flip] = f[flip][:, [0, 2, 1]]
    faces = np.hstack([np.full((len(f), 1), 3), f]).ravel()
    return hull, pv.PolyData(points_mm, faces)


def signed_distance(poly, points_mm, workers):
    """Signed distance (mm; negative inside) of points to a closed polyhedron."""
    if workers <= 1 or len(points_mm) < 40000:
        _init_distance(poly)
        return _evaluate(points_mm)
    chunks = np.array_split(points_mm, max(1, len(points_mm) // 20000))
    with Pool(workers, initializer=_init_distance, initargs=(poly,)) as pool:
        return np.concatenate(pool.map(_evaluate, chunks))


def offset_surface(points_mm, offset_mm, grid_mm, workers, extent_mm=None):
    """Closed offset surface of the convex hull of ``points_mm`` at ``offset_mm`` (outward normals)."""
    hull, poly = hull_polydata(points_mm)
    pad = offset_mm + 3 * grid_mm if extent_mm is None else extent_mm
    lo, hi = points_mm.min(0) - pad, points_mm.max(0) + pad
    dims = np.ceil((hi - lo) / grid_mm).astype(int) + 1
    image = pv.ImageData(dimensions=tuple(dims), spacing=(grid_mm,) * 3, origin=tuple(lo))
    image.point_data["s"] = signed_distance(poly, np.asarray(image.points), workers)
    surface = image.contour([offset_mm], scalars="s").extract_surface().triangulate().clean()
    return hull, surface


# ---------------------------------------------------------------------- closed solid (grid)
_ONES3 = np.ones((3, 3, 3), bool)


def _tet_faces(tets):
    return np.vstack(
        [tets[:, [1, 2, 3]], tets[:, [0, 2, 3]], tets[:, [0, 1, 3]], tets[:, [0, 1, 2]]]
    )


def _triangle_points(nodes, triangles, spacing):
    """Barycentric lattice points of each triangle, at most ``spacing`` apart (a sealing surface
    sampled more coarsely than the voxel would leak)."""
    a, b, c = (nodes[triangles[:, i]] for i in range(3))
    longest = np.max([np.linalg.norm(u - v, axis=1) for u, v in ((a, b), (b, c), (c, a))], axis=0)
    divisions = np.maximum(1, np.ceil(longest / spacing)).astype(int)
    out = []
    for n in np.unique(divisions):
        m = divisions == n
        for i in range(n + 1):
            for j in range(n + 1 - i):
                u, v = i / n, j / n
                out.append(a[m] + u * (b[m] - a[m]) + v * (c[m] - a[m]))
    return np.concatenate(out)


def _raster(points, lo, h, dims, mask=None, chunk=1_000_000):
    """Mark the voxels (centers at lo + h * index) that contain the points."""
    mask = np.zeros(dims, bool) if mask is None else mask
    flat = mask.reshape(-1)
    lo32, upper = np.asarray(lo, np.float32), np.asarray(dims, np.int32)
    stride = np.array([dims[1] * dims[2], dims[2], 1], np.int64)
    for start in range(0, len(points), chunk):
        index = (
            (points[start : start + chunk].astype(np.float32) - lo32) / np.float32(h) + 0.5
        ).astype(np.int32)
        inside = ((index >= 0) & (index < upper)).all(1)
        flat[index[inside].astype(np.int64) @ stride] = True
    return mask


def distance_to(mask, grid_mm):
    """Euclidean distance (mm) of every voxel center to the nearest voxel center of ``mask`` (exact,
    separable; the vtk filter is about three times faster than the scipy transform here)."""
    import vtk
    from vtk.util import numpy_support

    image = vtk.vtkImageData()
    image.SetDimensions(*mask.shape)
    values = np.where(mask, 0.0, 1e9).astype(np.float32).ravel(order="F")
    image.GetPointData().SetScalars(
        numpy_support.numpy_to_vtk(values, deep=True, array_type=vtk.VTK_FLOAT)
    )
    squared = vtk.vtkImageEuclideanDistance()
    squared.SetInputData(image)
    squared.SetInitialize(0)
    squared.SetConsiderAnisotropy(0)
    squared.SetAlgorithmToSaito()
    squared.Update()
    out = numpy_support.vtk_to_numpy(squared.GetOutput().GetPointData().GetScalars())
    return np.sqrt(out.reshape(mask.shape, order="F")) * grid_mm


def _exterior(blocked):
    """Voxels connected (face neighbors) to the grid corner through unblocked voxels. The blocker is
    grown by one voxel first, so a surface sampled at sub-voxel spacing leaks nowhere."""
    grown = ndimage.binary_dilation(blocked, _ONES3)
    label, _ = ndimage.label(~grown)
    if label[0, 0, 0] == 0:
        raise FixedSacError("the corner of the solid grid is occupied")
    return label == label[0, 0, 0]


def closed_solid(nodes_mm, cells, labels, surfaces, radius_mm, grid_mm, pad_mm):
    """Closed heart solid on a voxel grid: (mask, lo, info).

    The heart solid (``HEART_TISSUE`` tetrahedra plus the blood cavities that the cavity surfaces
    enclose) closed by a ball of radius ``radius_mm`` (0: not closed), voids filled."""
    tets = cells[np.isin(labels, HEART_TISSUE)]
    used = np.unique(tets)
    lo = nodes_mm[used].min(0) - pad_mm
    dims = np.ceil((nodes_mm[used].max(0) + pad_mm - lo) / grid_mm).astype(int) + 1
    # the faces of every tetrahedron, sampled at the voxel size: the wall is tight for the flood fill
    tissue = _raster(_triangle_points(nodes_mm, _tet_faces(tets), grid_mm), lo, grid_mm, dims)
    shell = np.zeros(dims, bool)
    if surfaces is not None:
        triangles, ids = surfaces
        shell = _raster(
            _triangle_points(nodes_mm, triangles[np.isin(ids, CAVITY_SHELL)], 1.0 * grid_mm),
            lo,
            grid_mm,
            dims,
        )
    outside = _exterior(tissue | shell)
    filled = ~ndimage.binary_dilation(outside, _ONES3)
    # cavity voxels: those nearer to heart tissue than to a passive vessel wall (the caval and
    # pulmonary stubs inside the cavity surfaces are lumens of vessels, not of the heart)
    cavity = filled & ~tissue
    index = np.argwhere(cavity)
    centres = lo + index * grid_mm
    vessel_nodes = np.unique(cells[np.isin(labels, VESSEL)])
    keep = np.ones(len(index), bool)
    if len(vessel_nodes) and len(index):
        near_heart = cKDTree(nodes_mm[used]).query(centres, workers=-1)[0]
        near_vessel = cKDTree(nodes_mm[vessel_nodes]).query(centres, workers=-1)[0]
        keep = near_heart <= near_vessel
    solid = tissue.copy()
    solid[tuple(index[keep].T)] = True
    info = {
        "chamber_centroids_in_solid": _centroids_in_solid(nodes_mm, surfaces, solid, lo, grid_mm),
        "grid_mm": grid_mm,
        "dims": [int(v) for v in dims],
        "cavity_surfaces_given": surfaces is not None,
        "cavity_filled_ml": float(keep.sum() * grid_mm**3 / 1e3),
        "vessel_lumen_voxels_removed": int((~keep).sum()),
        "solid_ml": float(solid.sum() * grid_mm**3 / 1e3),
    }
    if radius_mm > 0:
        near = distance_to(solid, grid_mm) <= radius_mm
        eroded = distance_to(~near, grid_mm) > radius_mm
        solid = solid | (near & eroded)
    outside = _exterior(solid)  # voids that the closing encloses are solid
    closed = ~ndimage.binary_dilation(outside, _ONES3) | solid
    info["closed_ml"] = float(closed.sum() * grid_mm**3 / 1e3)
    return closed, lo, info


def closed_distance(mask, grid_mm, smoothing_voxels=0.75):
    """Signed distance (mm, negative inside) to the boundary of a voxel mask, lightly smoothed (the
    staircase of the mask is not geometry). The boundary lies on the centers of the outermost
    voxels of the mask: the voxels were marked by the nearest center, so the position error of the
    surface is zero on average (half a voxel at most), not one half voxel outwards."""
    outside = distance_to(mask, grid_mm)
    inside = grid_mm - distance_to(~mask, grid_mm)
    return ndimage.gaussian_filter(np.where(mask, inside, outside), smoothing_voxels)


def orient_outward(surface):
    """Triangles of a closed surface with positive enclosed volume (outward normals)."""
    points = np.asarray(surface.points)
    triangles = surface.faces.reshape(-1, 4)[:, 1:]
    a, b, c = (points[triangles[:, i]] for i in range(3))
    volume = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6
    return points, (triangles if volume > 0 else triangles[:, [0, 2, 1]])


def folded_triangles(points, triangles, field, lo_mm, grid_mm):
    """Triangles whose normal points clearly against the gradient of the signed distance (a fold that
    the decimation made; the contour itself has none). Where the gradient is short (the ridge between
    two walls closer than twice the offset) its direction is not defined and nothing is tested."""
    a, b, c = (points[triangles[:, i]] for i in range(3))
    normal = np.cross(b - a, c - a)
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-30)
    index = ((a + b + c) / 3 - lo_mm) / grid_mm
    gradient = np.stack(
        [
            ndimage.map_coordinates(g, index.T, order=1, mode="nearest")
            for g in np.gradient(field, grid_mm)
        ],
        1,
    )
    length = np.linalg.norm(gradient, axis=1)
    cosine = (gradient * normal).sum(1) / np.maximum(length, 1e-30)
    return np.flatnonzero((cosine < -0.3) & (length > 0.5))


def _repair_folds(points, triangles, field, lo_mm, grid_mm, level_mm, iterations=40):
    """Untangle folded triangles: relax the vertices of the folds and of their neighbors towards the
    mean of their neighbors and project them back onto the level set, until none is folded."""
    points = points.copy()
    n = len(points)
    rows = np.repeat(np.arange(len(triangles)), 3)
    incidence = coo_matrix(
        (np.ones(triangles.size), (triangles.ravel(), rows)), shape=(n, len(triangles))
    )
    adjacency = (incidence @ incidence.T).tocsr()
    adjacency.setdiag(0)
    adjacency.eliminate_zeros()
    degree = np.asarray(adjacency.sum(1)).ravel()
    gradients = np.gradient(field, grid_mm)

    def sample(array, q):
        return ndimage.map_coordinates(array, ((q - lo_mm) / grid_mm).T, order=1, mode="nearest")

    for _ in range(iterations):
        folded = folded_triangles(points, triangles, field, lo_mm, grid_mm)
        if not len(folded):
            return points, True
        active = np.zeros(n, bool)
        active[triangles[folded].ravel()] = True
        active = (adjacency @ active.astype(float) > 0) | active  # and one ring around them
        mean = (adjacency @ points) / np.maximum(degree, 1)[:, None]
        points[active] = 0.5 * points[active] + 0.5 * mean[active]
        for _ in range(3):  # back onto the level set
            g = np.stack([sample(gr, points[active]) for gr in gradients], 1)
            value = sample(field, points[active]) - level_mm
            points[active] -= (value / np.maximum((g * g).sum(1), 1e-12))[:, None] * g
    return points, not len(folded_triangles(points, triangles, field, lo_mm, grid_mm))


def closing_surface(field, lo, grid_mm, level_mm, frame_mm, target):
    """Closed coarse surface of the level set (outward triangles) at ``level_mm``, with about
    ``target`` triangles once clipped at the cut plane (the clipped part is its share of the
    closed surface). A decimation that folds a triangle is repeated with another triangle count."""
    image = pv.ImageData(dimensions=field.shape, spacing=(grid_mm,) * 3, origin=tuple(lo))
    image.point_data["s"] = field.ravel(order="F")
    dense = image.contour([level_mm], scalars="s").extract_surface().triangulate().clean()
    dense = dense.connectivity("largest").extract_surface().triangulate().clean()
    dense = dense.extract_cells_by_type(
        pv.CellType.TRIANGLE
    ).extract_surface()  # clean may leave lines
    points = np.asarray(dense.points)
    triangles = dense.faces.reshape(-1, 4)[:, 1:]
    height = (points[triangles].mean(1) - frame_mm["origin"]) @ frame_mm["normal"]
    share = max(float((height <= 0).mean()), 1e-3)
    folds = []
    for scale in (1.0, 0.97, 1.03, 0.94, 1.06, 0.91, 1.09, 0.88, 1.12, 0.85, 1.15):
        for staged in (False, True):  # the quadric decimation folds a triangle now and then
            reduction = max(0.0, 1.0 - scale * target / share / max(dense.n_cells, 1))
            coarse = dense
            if reduction > 0:
                first = dense.decimate(0.7) if staged else dense
                rest = 1.0 - (1.0 - reduction) / (0.3 if staged else 1.0)
                coarse = first.decimate(rest) if rest > 0 else first
                coarse = coarse.clean().triangulate()
            coarse = coarse.extract_cells_by_type(pv.CellType.TRIANGLE).extract_surface()
            points, triangles = orient_outward(coarse)
            folded = folded_triangles(points, triangles, field, lo, grid_mm)
            folds.append(len(folded))
            if len(folded):
                points, repaired = _repair_folds(points, triangles, field, lo, grid_mm, level_mm)
                if repaired:
                    folds[-1] = f"{len(folded)} repaired"
                    folded = []
            if not len(folded):
                poly = pv.PolyData(
                    points, np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
                )
                return poly, dense.n_cells
    raise FixedSacError(
        f"the decimation of the closed sac folded triangles in every trial: {folds}"
    )


def distance_field(poly, lo_mm, hi_mm, spacing_mm, workers, offset_mm):
    """phi = signed distance (mm) to the closed ``poly`` minus ``offset_mm`` on a regular grid."""
    dims = np.ceil((hi_mm - lo_mm) / spacing_mm).astype(int) + 1
    axes = [lo_mm[i] + spacing_mm * np.arange(dims[i]) for i in range(3)]
    grid = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
    phi = signed_distance(poly, grid, workers) - offset_mm
    return phi.reshape(dims), dims


def _outward(points, triangles, interior_point):
    normal = np.cross(
        points[triangles[:, 1]] - points[triangles[:, 0]],
        points[triangles[:, 2]] - points[triangles[:, 0]],
    )
    out = ((points[triangles].mean(1) - interior_point) * normal).sum(1) > 0
    # the hull is convex, so the rule is exact; every triangle must agree after the flip
    if out.mean() < 0.5:
        triangles = triangles[:, [0, 2, 1]]
        out = ~out
    return triangles, float(out.mean())


def _triangle_graph(points, triangles):
    """(sparse graph over the triangles, rim distance of each triangle's centroid, edge pairs): the
    graph joins triangles that share an edge, weighted by the distance of their centroids."""
    n = len(triangles)
    directed = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    owner = np.tile(np.arange(n), 3)
    edge = np.sort(directed, 1)
    order = np.lexsort((edge[:, 1], edge[:, 0]))
    edge, owner = edge[order], owner[order]
    same = (edge[1:] == edge[:-1]).all(1)
    first = np.flatnonzero(same)
    pair = np.c_[owner[first], owner[first + 1]]
    run = np.r_[True, ~same]
    group = np.cumsum(run) - 1
    shared = np.bincount(group)[group]
    centre = points[triangles].mean(1)
    weight = np.linalg.norm(centre[pair[:, 0]] - centre[pair[:, 1]], axis=1)
    graph = coo_matrix((weight, (pair[:, 0], pair[:, 1])), shape=(n, n))
    graph = (graph + graph.T).tocsr()
    rim = shared == 1
    midpoint = points[edge[rim]].mean(1)
    rim_distance = np.full(n, np.inf)
    np.minimum.at(rim_distance, owner[rim], np.linalg.norm(centre[owner[rim]] - midpoint, axis=1))
    return graph, rim_distance


def _geodesic(graph, sources, start):
    """Distance over the triangle graph from the triangles ``sources`` (initial distances ``start``)."""
    n = graph.shape[0]
    link = coo_matrix(
        (np.maximum(start, 1e-9), (np.full(len(sources), n), sources)), shape=(n + 1, n + 1)
    )
    body = graph.tocoo()
    big = coo_matrix((body.data, (body.row, body.col)), shape=(n + 1, n + 1))
    return dijkstra((big + link).tocsr(), directed=True, indices=n)[:n]


def sheet_opening(points_mm, triangles, width_mm, slack=1.0):
    """Keep mask of an opening of the sheet by half the width: erode by w = width / 2 (geodesic
    distance of the triangle centroids from the rim, vessel holes and cut rim alike), grow back by w.
    Flaps and slivers narrower than the width, and necks that join them to the sheet, disappear;
    wide parts keep their rim. ``slack`` < 1 loosens the erosion (the check of the finished sheet)."""
    w = 0.5 * width_mm
    graph, rim_distance = _triangle_graph(points_mm, triangles)
    n = len(triangles)
    from_rim = _geodesic(
        graph, np.flatnonzero(np.isfinite(rim_distance)), rim_distance[np.isfinite(rim_distance)]
    )
    core = np.flatnonzero(from_rim >= slack * w)
    if not len(core):
        raise FixedSacError(f"no part of the sac is wider than {width_mm:.1f} mm")
    return _geodesic(graph, core, np.zeros(len(core))) <= w + 1e-6 if n else np.ones(0, bool)


def _clip_trim(
    surface,
    frame_mm,
    vessel_mm,
    clearance_mm,
    target,
    interior_point,
    main_area_fraction=0.9,
    decimate=True,
    extra_keep=None,
    opening_mm=0.0,
):
    normal, origin = np.asarray(frame_mm["normal"]), np.asarray(frame_mm["origin"])
    surface = surface.copy()
    surface.clear_data()
    clipped = surface.clip(normal=normal, origin=origin, invert=True).extract_surface()
    clipped.clear_data()  # clip leaves cell arrays of inconsistent length
    clipped = clipped.clean().triangulate()
    clipped = clipped.extract_cells_by_type(pv.CellType.TRIANGLE).extract_surface()
    reduction = max(0.0, 1.0 - target / max(clipped.n_cells, 1)) if decimate else 0.0
    coarse = clipped.decimate(reduction).clean().triangulate() if reduction > 0 else clipped
    points = np.asarray(coarse.points)
    triangles = coarse.faces.reshape(-1, 4)[:, 1:]
    if interior_point is not None:  # the convex hull sheet: outward is exact
        triangles, _ = _outward(points, triangles, interior_point)
    keep = np.ones(len(triangles), bool)
    if len(vessel_mm):
        keep = cKDTree(vessel_mm).query(points[triangles].mean(1))[0] > clearance_mm
    removed = int((~keep).sum())
    trim = {"vessel_clearance": removed}
    if extra_keep is not None:
        reach = keep & ~extra_keep(points, triangles)
        trim["atrial_reach"] = int(reach.sum())
        keep &= ~reach
    triangles = triangles[keep]
    if opening_mm > 0 and len(triangles):
        wide = sheet_opening(points, triangles, opening_mm)
        trim["narrow_flaps"] = int((~wide).sum())
        triangles = triangles[wide]
    # The clearance cut can leave pieces of the sheet between vessel walls: keep the main sheet.
    if not len(triangles):
        raise FixedSacError(
            "the vessel clearance removes every triangle of the sac: the sac lies within "
            f"{clearance_mm:.1f} mm of passive vessel wall nodes everywhere"
        )
    count, label = triangle_components(triangles)
    area = _area(points, triangles)
    share = np.bincount(label, weights=area, minlength=count)
    main = int(share.argmax())
    fragments = [
        {
            "component": c,
            "triangles": int((label == c).sum()),
            "area_cm2": float(share[c] / 100),
            "centroid_m": (points[triangles[label == c]].reshape(-1, 3).mean(0) / 1e3).tolist(),
        }
        for c in range(count)
        if c != main
    ]
    if share[main] < main_area_fraction * share.sum():
        raise FixedSacError(
            f"the vessel clearance splits the sac: its largest sheet holds {share[main] / share.sum():.3f} "
            f"of the area, below {main_area_fraction}; {len(fragments)} other pieces"
        )
    whole = (points, triangles, label)
    triangles = triangles[label == main]
    # Taking the main sheet moves the rim of what is left: open again until nothing narrow is left.
    for _ in range(40 if opening_mm > 0 else 0):
        wide = sheet_opening(points, triangles, opening_mm)
        if wide.all():
            break
        trim["narrow_flaps"] += int((~wide).sum())
        triangles = triangles[wide]
        count, label = triangle_components(triangles)
        share = np.bincount(label, weights=_area(points, triangles), minlength=count)
        triangles = triangles[label == int(share.argmax())]
    used = np.unique(triangles)
    remap = np.full(len(points), -1)
    remap[used] = np.arange(len(used))
    return points[used], remap[triangles], removed, len(label) + removed, fragments, (whole, trim)


def triangle_components(triangles):
    """(count, label per triangle) of the triangles connected through shared vertices."""
    n = int(triangles.max()) + 1
    rows = np.repeat(np.arange(len(triangles)), 3)
    incidence = coo_matrix(
        (np.ones(triangles.size), (rows, triangles.ravel())), shape=(len(triangles), n)
    ).tocsr()
    return connected_components(incidence @ incidence.T, directed=False)


def boundary_loops(triangles):
    """(number of boundary loops, boundary edges, nonmanifold edges, inconsistent directed edges)."""
    directed = np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]])
    edges = np.sort(directed, 1)
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    nonmanifold = int((counts > 2).sum())
    _, directed_counts = np.unique(directed, axis=0, return_counts=True)
    rim = unique[counts == 1]
    if not len(rim):
        return 0, 0, nonmanifold, int((directed_counts > 1).sum())
    n = triangles.max() + 1
    graph = coo_matrix((np.ones(len(rim)), (rim[:, 0], rim[:, 1])), shape=(n, n))
    _, labels = connected_components(graph + graph.T, directed=False)
    return (
        len(np.unique(labels[np.unique(rim)])),
        len(rim),
        nonmanifold,
        int((directed_counts > 1).sum()),
    )


def faced_gaps(points_mm, triangles, query_mm, rim_tolerance_mm=1e-3, return_cell=False):
    """Signed gap (mm; positive = on the heart side of the outward sac) of query points.

    Returns (gap, faced). A point whose nearest sac point is on the open rim, or a hole boundary,
    is not faced: there is no sac in front of it."""
    import vtk

    faces = np.hstack([np.full((len(triangles), 1), 3), triangles]).ravel()
    sac = pv.PolyData(points_mm, faces)
    n = np.cross(
        points_mm[triangles[:, 1]] - points_mm[triangles[:, 0]],
        points_mm[triangles[:, 2]] - points_mm[triangles[:, 0]],
    )
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    edges = np.sort(
        np.vstack([triangles[:, [0, 1]], triangles[:, [1, 2]], triangles[:, [2, 0]]]), 1
    )
    unique, counts = np.unique(edges, axis=0, return_counts=True)
    rim = unique[counts == 1]
    locator = vtk.vtkStaticCellLocator()
    locator.SetDataSet(sac)
    locator.BuildLocator()
    cp, cell, sub, d2 = [0.0] * 3, vtk.mutable(0), vtk.mutable(0), vtk.mutable(0.0)
    feet = np.empty((len(query_mm), 3))
    distance = np.empty(len(query_mm))
    behind = np.empty(len(query_mm))
    nearest = np.empty(len(query_mm), np.int64)
    for i, q in enumerate(query_mm):
        locator.FindClosestPoint(q, cp, cell, sub, d2)
        feet[i] = cp
        distance[i] = np.sqrt(d2.get())
        behind[i] = np.dot(q - np.asarray(cp), n[cell.get()])
        nearest[i] = cell.get()
    on_rim = np.zeros(len(query_mm), bool)
    if len(rim):
        a, b = points_mm[rim[:, 0]], points_mm[rim[:, 1]]
        ab = b - a
        for start in range(0, len(feet), 4000):
            f = feet[start : start + 4000]
            t = np.clip(((f[:, None] - a[None]) * ab[None]).sum(2) / (ab * ab).sum(1)[None], 0, 1)
            d = np.linalg.norm(f[:, None] - (a[None] + t[..., None] * ab[None]), axis=2).min(1)
            on_rim[start : start + 4000] = d < rim_tolerance_mm
    gap = np.where(behind > 0, -distance, distance)
    return (gap, ~on_rim, nearest) if return_cell else (gap, ~on_rim)


# ---------------------------------------------------------------------------------- build
def build_fixed_sac(nodes_m, cells, labels, parameters=None, log=None, surfaces=None):
    """Build the fixed sac around the heart at the node positions ``nodes_m`` (metres).

    ``surfaces`` is ``(triangles, surface_ids)`` of the case: the cavity surfaces seal the blood
    cavities of the closed solid (without them cavities connected to the outside through vessel
    bores stay empty). The convex hull rule does not read it."""
    p = parameters or FixedSacParameters()
    nodes_m = np.asarray(nodes_m, np.float64)
    ids, frame = hull_point_set(nodes_m, cells, labels, p)
    if len(ids) < 100:
        raise FixedSacError(f"hull point set has {len(ids)} nodes")
    mm = 1e3
    pts = nodes_m[ids] * mm
    centre_mm = np.asarray(frame["centre_m"]) * mm
    normal = np.asarray(frame["normal"])
    frame_mm = {"normal": normal, "origin": centre_mm + frame["z_cut_m"] * mm * normal}
    vessel_mm = nodes_m[_cell_nodes(cells, labels, VESSEL)] * mm
    heart = _cell_nodes(cells, labels, VENTRICLES + RINGS + ATRIA + FAT)
    heart = heart[(nodes_m[heart] - centre_mm / mm) @ normal <= frame["z_cut_m"] + 0.005]
    target_gap = p.rest_gap_fraction * p.film_offset_m * mm
    contour_mm = p.film_offset_m * mm
    interior = pts.mean(0)
    closing = p.closing_radius_m is not None
    shape = {"rule": "closing" if closing else "convex-hull"}
    if closing:
        radius_mm = p.closing_radius_m * mm
        pad_mm = (
            radius_mm
            + 4 * (contour_mm + p.max_iterations * p.margin_m * mm)
            + 6 * p.solid_grid_m * mm
        )
        solid, lo_mm, info = closed_solid(
            nodes_m * mm, cells, labels, surfaces, radius_mm, p.solid_grid_m * mm, pad_mm
        )
        pieces, _ = ndimage.label(solid)
        at = np.rint((nodes_m[heart] * mm - lo_mm) / (p.solid_grid_m * mm)).astype(int)
        held = np.unique(pieces[tuple(at.T)])
        if len(held[held > 0]) > 1:
            raise FixedSacError(
                f"the closed solid falls into {len(held[held > 0])} pieces that hold heart tissue "
                f"(sizes in voxels {np.bincount(pieces.ravel())[held[held > 0]].tolist()}): the closing radius "
                f"{radius_mm:.1f} mm does not bridge the gap between them"
            )
        base = closed_distance(solid, p.solid_grid_m * mm)
        if p.smoothing_sigma_m:
            # bumps of the sac a few mm high are smoothed out; the contour offset below then rises
            # as far as the rest gap needs (the Gaussian lowers the field at convex bumps)
            smooth = ndimage.gaussian_filter(base, p.smoothing_sigma_m / p.solid_grid_m)
            base = np.minimum(smooth, base + p.smoothing_inward_limit_m * mm)
            shape.update(
                smoothing_sigma_mm=p.smoothing_sigma_m * mm,
                smoothing_inward_limit_mm=p.smoothing_inward_limit_m * mm,
            )
        shape.update(closing_radius_mm=radius_mm, **info)
        if log:
            log(
                f"  closed solid R={radius_mm:.1f} mm: {info['closed_ml']:.0f} mL on a {p.solid_grid_m * mm:.2f} mm grid"
            )
    # the flap and reach rules belong to the closing rule; the convex hull option is the earlier rule
    extra_keep, reach_mm = _atrial_reach_rule(
        nodes_m * mm, cells, labels, frame, p.atrial_reach_ring_radii if closing else None
    )
    if closing:
        shape["atrial_reach_mm"] = reach_mm
    opening_mm = (p.min_sheet_width_m or 0.0) * mm if closing else 0.0
    history = []
    for _ in range(p.max_iterations):
        if closing:
            poly, _ = closing_surface(
                base, lo_mm, p.solid_grid_m * mm, contour_mm, frame_mm, p.target_triangles
            )
            points, triangles, removed, total, fragments, (whole, trim) = _clip_trim(
                poly, frame_mm, vessel_mm, p.vessel_clearance_m * mm, p.target_triangles,
                None, p.main_area_fraction, decimate=False, extra_keep=extra_keep,
                opening_mm=opening_mm,
            )  # fmt: skip
            volume_ml = shape["closed_ml"]
        else:
            hull, surface = offset_surface(pts, contour_mm, p.grid_m * mm, p.workers)
            points, triangles, removed, total, fragments, (whole, trim) = _clip_trim(
                surface, frame_mm, vessel_mm, p.vessel_clearance_m * mm, p.target_triangles,
                interior, p.main_area_fraction, extra_keep=extra_keep, opening_mm=opening_mm,
            )  # fmt: skip
            volume_ml = float(hull.volume / 1e3)
        gap, faced = faced_gaps(points, triangles, nodes_m[heart] * mm)
        if closing:  # the sign from the closed surface: a ridge cusp has no reliable cell normal
            gap = _inside_sign(poly, nodes_m[heart] * mm, gap, p.workers)
        minimum = float(gap[faced].min())
        history.append(
            {
                "contour_offset_mm": contour_mm,
                "minimum_faced_gap_mm": minimum,
                "faced": int(faced.sum()),
            }
        )
        if log:
            log(f"  sac contour {contour_mm:.3f} mm: minimum faced gap {minimum:.3f} mm")
        if minimum >= target_gap:
            break
        contour_mm += (target_gap - minimum) + p.margin_m * mm
    else:
        raise FixedSacError(
            f"rest gap {history[-1]['minimum_faced_gap_mm']:.3f} mm stays below the required "
            f"{target_gap:.3f} mm after {p.max_iterations} offsets: {history}"
        )
    loops, rim_edges, nonmanifold, inconsistent = boundary_loops(triangles)
    if fragments:
        # what each removed piece faced: heart nodes whose nearest point of the unpruned sheet is on it
        _, _, cell = faced_gaps(whole[0], whole[1], nodes_m[heart] * mm, return_cell=True)
        for fragment in fragments:
            fragment["heart_nodes_nearest"] = int((whole[2][cell] == fragment["component"]).sum())
    # signed distance field of the closed sac solid on the case's coordinates
    margin_mm = max(p.field_margin_m, FIELD_MARGIN_MIN_M) * mm
    extent = np.vstack([nodes_m[_cell_nodes(cells, labels, HEART_TISSUE)] * mm, points])
    lo_f, hi_f = extent.min(0) - margin_mm, extent.max(0) + margin_mm
    if closing:
        phi, dims = distance_field(poly, lo_f, hi_f, p.field_grid_m * mm, p.workers, 0.0)
    else:
        phi, dims = distance_field(
            hull_polydata(pts)[1], lo_f, hi_f, p.field_grid_m * mm, p.workers, contour_mm
        )
    field = {
        "phi": (phi * 1e-3).astype(np.float32),
        "origin_m": lo_f * 1e-3,
        "spacing_m": p.field_grid_m,
    }
    field_record = field_quality(phi, lo_f, p.field_grid_m * mm, points, triangles)
    field_record.update(margin_mm=margin_mm, dims=[int(v) for v in dims])
    record = {
        "format": FORMAT,
        "shape": shape,
        "parameters": asdict(p),
        "frame": frame,
        "hull_points": len(ids),
        "hull_volume_ml": volume_ml,
        "contour_offset_mm": contour_mm,
        "contour_history": history,
        "nodes": len(points),
        "triangles": len(triangles),
        "triangles_removed_near_vessels": removed,
        "trim": trim,
        "fragments_removed": fragments,
        "triangles_before_removal": total,
        "boundary_loops": loops,
        "rim_edges": rim_edges,
        "nonmanifold_edges": nonmanifold,
        "inconsistent_edges": inconsistent,
        "minimum_faced_gap_mm": minimum,
        "required_gap_mm": target_gap,
        "heart_nodes_faced": int(faced.sum()),
        "heart_nodes_through": int(((gap < 0) & faced).sum()),
        "area_cm2": float(_area(points, triangles).sum() / 100),
        "field": field_record,
        "film_volume_note": (
            "Nominal film only. Space between sac and heart in grooves and pockets is not a "
            "pericardial fluid volume."
        ),
    }
    return FixedSac(points / mm, triangles, frame, record, field)


def _atrial_reach_rule(nodes_mm, cells, labels, frame, ring_radii):
    """Keep-mask function: atrial wall farther than ``ring_radii`` mean AV ring radii from the nearest
    AV ring node (cells 36, 37) carries no sac. A triangle faces the atrial wall when its nearest
    heart tissue node belongs to atrial cells only (not to ring or ventricular cells). None: no such
    rule. Returns (function, reach in mm)."""
    if ring_radii is None:
        return None, None
    ring = nodes_mm[_cell_nodes(cells, labels, AV_RINGS)]
    axis = np.asarray(frame["normal"])
    offset = ring - ring.mean(0)
    radius = np.linalg.norm(offset - np.outer(offset @ axis, axis), axis=1).mean()
    reach_mm = ring_radii * radius
    tissue = _cell_nodes(cells, labels, HEART_TISSUE)
    other = np.zeros(len(nodes_mm), bool)
    other[_cell_nodes(cells, labels, VENTRICLES + RINGS + FAT)] = True
    atrial_only = ~other[tissue]
    far = cKDTree(ring).query(nodes_mm[tissue])[0] > reach_mm
    remove = atrial_only & far
    tree = cKDTree(nodes_mm[tissue])

    def keep(points, triangles):
        return ~remove[tree.query(points[triangles].mean(1))[1]]

    return keep, reach_mm


def _inside_sign(closed_poly, points_mm, gap, workers):
    """``gap`` with its sign from the closed sac surface (positive inside, towards the heart)."""
    inside = signed_distance(closed_poly, points_mm, workers) < 0
    return np.where(inside, np.abs(gap), -np.abs(gap))


def _centroids_in_solid(nodes_mm, surfaces, solid, lo_mm, grid_mm):
    """Per chamber surface: is the centroid of its nodes in the (cavity-filled) solid? A cavity that
    the flood fill reached from outside is not."""
    if surfaces is None:
        return None
    triangles, ids = surfaces
    out = {}
    for tag in CHAMBER_SURFACES:
        chamber = np.unique(triangles[ids == tag])
        if not len(chamber):
            continue
        index = np.rint((nodes_mm[chamber].mean(0) - lo_mm) / grid_mm).astype(int)
        inside = bool((index >= 0).all() and (index < solid.shape).all())
        out[str(tag)] = bool(inside and solid[tuple(index)])
    return out


def field_quality(phi_mm, lo_mm, spacing_mm, points_mm, triangles, band_mm=8.0):
    """Accuracy of phi on the delivered triangles and smoothness near the surface."""
    nodes = ndimage.map_coordinates(
        phi_mm, ((points_mm - lo_mm) / spacing_mm).T, order=1, mode="nearest"
    )
    centres = points_mm[triangles].mean(1)
    middle = ndimage.map_coordinates(
        phi_mm, ((centres - lo_mm) / spacing_mm).T, order=1, mode="nearest"
    )
    second = []
    near = np.abs(phi_mm) <= band_mm
    for axis in range(3):
        d2 = np.abs(np.diff(phi_mm, 2, axis=axis))
        keep = np.take(near, range(1, near.shape[axis] - 1), axis=axis)
        second.append(d2[keep])
    second = np.concatenate(second)
    percentile = lambda v: {  # noqa: E731
        "p50": float(np.percentile(v, 50)),
        "p99": float(np.percentile(v, 99)),
        "max": float(v.max()),
    }
    return {
        "spacing_mm": spacing_mm,
        "abs_phi_at_nodes_mm": percentile(np.abs(nodes)),
        "abs_phi_at_triangle_centres_mm": percentile(np.abs(middle)),
        "second_difference_near_surface_mm": percentile(second),
        "band_mm": band_mm,
    }


def outward_fraction(points_mm, triangles, heart_mm, field=None, reversed_cosine=-0.5):
    """Share of the triangles that are not turned against the outside.

    With the signed distance field the normal is compared with the gradient of phi (outward): a
    triangle is reversed when the cosine is below ``reversed_cosine`` (a crease of the decimated sheet
    tilts a triangle, a fold reverses it). Without the field the
    distance to the nearest heart node must grow along the normal."""
    n = np.cross(
        points_mm[triangles[:, 1]] - points_mm[triangles[:, 0]],
        points_mm[triangles[:, 2]] - points_mm[triangles[:, 0]],
    )
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-30)
    centre = points_mm[triangles].mean(1)
    if field is not None:
        phi = np.asarray(field["phi"], np.float64) * 1e3
        spacing = field["spacing_m"] * 1e3
        index = (centre - np.asarray(field["origin_m"]) * 1e3) / spacing
        gradient = np.stack(
            [
                ndimage.map_coordinates(phi, (index + e).T, order=1, mode="nearest")
                - ndimage.map_coordinates(phi, (index - e).T, order=1, mode="nearest")
                for e in np.eye(3)
            ],
            1,
        )
        cosine = (gradient * n).sum(1) / np.maximum(np.linalg.norm(gradient, axis=1), 1e-30)
        return float((cosine >= reversed_cosine).mean())
    tree = cKDTree(heart_mm)
    ahead = tree.query(centre + 0.5 * n)[0]
    behind = tree.query(centre - 0.5 * n)[0]
    return float((ahead > behind).mean())


def _area(points, triangles):
    return 0.5 * np.linalg.norm(
        np.cross(
            points[triangles[:, 1]] - points[triangles[:, 0]],
            points[triangles[:, 2]] - points[triangles[:, 0]],
        ),
        axis=1,
    )


# ------------------------------------------------------------------------------- checks
def check_fixed_sac(sac, nodes_m, cells, labels, patch_triangles=None, fixed_nodes=None):
    """Checks of the sac path (names ``fixed_sac_*``); nodes in metres at the build state."""
    p = sac.record["parameters"]
    checks = []

    def add(name, ok, message, numbers=None):
        checks.append(
            contract.Check(name, contract.PASS if ok else contract.FAIL, message, numbers or {})
        )

    mm = 1e3
    nodes_m = np.asarray(nodes_m, np.float64)
    heart = _cell_nodes(cells, labels, VENTRICLES + RINGS + ATRIA + FAT)
    normal = np.asarray(sac.frame["normal"])
    centre = np.asarray(sac.frame["centre_m"])
    heart = heart[(nodes_m[heart] - centre) @ normal <= sac.frame["z_cut_m"] + 0.005]
    gap, faced, cell = faced_gaps(
        sac.nodes_m * mm, sac.triangles, nodes_m[heart] * mm, return_cell=True
    )
    if sac.record.get("shape", {}).get("rule") == "closing" and sac.field is not None:
        # sign from the field (negative inside the closed sac solid): ridge cusps of a closed sheet
        # have no reliable cell normal
        index = (nodes_m[heart] - np.asarray(sac.field["origin_m"])) / sac.field["spacing_m"]
        phi = ndimage.map_coordinates(
            np.asarray(sac.field["phi"], np.float64), index.T, order=1, mode="nearest"
        )
        gap = np.where(phi < 0, np.abs(gap), -np.abs(gap))
    required = p["rest_gap_fraction"] * p["film_offset_m"] * mm
    minimum = float(gap[faced].min()) if faced.any() else float("nan")
    add(
        "fixed_sac_rest_gap",
        faced.any() and minimum >= required - 1e-9,
        f"{int(faced.sum())} faced heart nodes: minimum exact distance to the final triangles "
        f"{minimum:.3f} mm, required at least {required:.3f} mm (rest_gap_fraction x offset)",
        {"minimum_mm": minimum, "required_mm": required, "faced": int(faced.sum())},
    )
    through = int(((gap < 0) & faced).sum())
    add("fixed_sac_no_node_through", through == 0, f"{through} faced heart nodes outside the sac")
    count, piece = triangle_components(sac.triangles)
    area = _area(sac.nodes_m * mm, sac.triangles)
    pieces = [
        {
            "triangles": int((piece == c).sum()),
            "area_cm2": float(area[piece == c].sum() / 100),
            "heart_nodes_nearest": int((piece[cell][faced] == c).sum()),
        }
        for c in range(count)
    ]
    add(
        "fixed_sac_no_island",
        count == 1,
        f"{count} connected sheet(s) of the sac; each faces: {pieces}. An island between vessel "
        "walls (inside a lumen) is a tether for the film and no sac in front of the heart",
        {"components": count, "pieces": pieces},
    )
    loops, rim, nonmanifold, inconsistent = boundary_loops(sac.triangles)
    outward = outward_fraction(sac.nodes_m * mm, sac.triangles, nodes_m[heart] * mm, sac.field)
    add(
        "fixed_sac_oriented_manifold_open_rim",
        nonmanifold == 0 and inconsistent == 0 and outward == 1.0 and rim > 0,
        f"{nonmanifold} nonmanifold and {inconsistent} inconsistently directed edges, "
        f"{outward:.4f} of the triangles outward, {rim} rim edges",
        {"nonmanifold": nonmanifold, "inconsistent": inconsistent, "outward_fraction": outward},
    )
    width = (
        p.get("min_sheet_width_m") if sac.record.get("shape", {}).get("rule") == "closing" else None
    )
    if width:
        loose = sheet_opening(sac.nodes_m * mm, sac.triangles, width * mm, slack=0.7)
        add(
            "fixed_sac_min_sheet_width",
            bool(loose.all()),
            f"{int((~loose).sum())} triangles lie in a flap or sliver narrower than {width * mm:.1f} mm "
            "(opening of the sheet by half that width, 30% geodesic slack for the discrete graph)",
            {"narrow_triangles": int((~loose).sum()), "width_mm": width * mm},
        )
    shape = sac.record.get("shape", {})
    if shape.get("rule") == "closing" and shape.get("chamber_centroids_in_solid") is not None:
        sealed = shape["chamber_centroids_in_solid"]
        add(
            "fixed_sac_cavities_sealed",
            bool(sealed) and all(sealed.values()),
            f"centroids of the chamber surfaces inside the closed solid: {sealed}; a cavity that "
            "the flood fill reached from outside would be empty",
            {"chambers": sealed},
        )
    recorded = sac.record["boundary_loops"]
    add(
        "fixed_sac_hole_loops_accounted",
        loops == recorded and loops >= 1,
        f"{loops} boundary loops (the cut rim plus holes at the vessels); recorded {recorded}",
        {"loops": loops, "rim_edges": rim},
    )
    if fixed_nodes is not None:
        add(
            "fixed_sac_fixed_nodes",
            bool(np.all(fixed_nodes)) and len(fixed_nodes) == len(sac.nodes_m),
            f"{int(np.sum(fixed_nodes))} of {len(sac.nodes_m)} sac nodes fixed in all directions",
        )
    if patch_triangles is not None:
        add(
            "fixed_sac_tags_known",
            len(patch_triangles) > 0,
            f"tags {SAC_FACE} (sac) and {HEART_PATCH} ({len(patch_triangles)} heart envelope faces)",
        )
    return checks
