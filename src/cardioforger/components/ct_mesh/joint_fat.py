"""Epicardial fat as a morphological closing, meshed jointly with the heart (experimental).

The fat region is derived on a voxel grid (lengths in mm):

* ``filled``: heart tissue plus its enclosed cavities and lumens (everything a flood fill from the
  grid border through non-tissue voxels cannot reach once vessel ends are blocked);
* ``vessels``: coronary tubes of radius at least ``thin_radius`` (thin branches get no bed);
* ``closed``: the morphological closing (ball radius ``closing_mm``) of ``filled`` united with the
  coronaries dilated by ``crest_mm``. The closing fills grooves and the valleys beside and under
  vessels and leaves convex free walls bare; a Gaussian ``smooth_mm`` makes it one smooth sheet;
* fat = ``closed`` minus ``filled``, no deeper than ``max_thickness_mm`` from the heart, and only
  within ``vessel_reach_mm`` of a coronary or ``groove_reach_mm`` of a groove (closing depth above
  ``groove_depth_mm``), so atria and free walls away from vessels stay bare.

The level set ``phi`` (negative in fat) is inserted into a tetrahedral mesh of the space around
the heart by MMG (``-ls`` with multi-material references): heart tetrahedra are required, so the
fat shares the heart's exterior nodes by construction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.spatial import cKDTree

from . import edt_cuda


@dataclass
class FatParameters:
    spacing_mm: float = 0.4
    closing_mm: float = 6.0
    crest_mm: float = 0.2
    thin_radius_mm: float = 0.5
    smooth_mm: float = 1.0
    max_thickness_mm: float = 15.0
    vessel_reach_mm: float = 8.0
    groove_reach_mm: float = 4.0
    groove_depth_mm: float = 3.0
    min_thickness_mm: float = 0.3
    opening_mm: float = 0.6  # fat thinner than about twice this is removed (no feather slivers)
    wall_coronary_radius_mm: float = 3.0  # on passive vessel wall only this close to a coronary
    groove_coronary_mm: float = 12.0  # groove fill only this close to a coronary
    root_pocket_mm: float = (
        7.0  # vessel wall within this of a chamber-to-vessel junction may carry fat
    )
    root_follow_mm: float = (
        12.0  # root seed takes the depth/width of a groove seed this close (else its own)
    )
    reflection_clearance_mm: float = (
        2.0  # no fat within this of tissue beyond a sac reflection ring
    )
    ring_margin_mm: float = 3.0  # fat ends this far proximal to each vessel's ring plane
    ring_reach_mm: float = 8.0  # the plane cut acts within ring radius + this of the ring axis
    root_valve_mm: float = 15.0  # root pockets only within this of valve-ring tissue (34-37)
    junction_sheet_mm: float = 0.0  # extra sheet above the closed envelope on junction seeds (off)


class Grid:
    def __init__(self, lo, hi, spacing):
        self.h = float(spacing)
        self.lo = np.asarray(lo, float)
        self.shape = tuple(np.ceil((np.asarray(hi) - self.lo) / self.h).astype(int) + 1)

    def points(self, idx):
        return self.lo + np.asarray(idx) * self.h

    def index(self, p):
        return np.floor((np.asarray(p) - self.lo) / self.h + 0.5).astype(int)

    def sample(self, field, p):
        """Trilinear sample of a grid field at points (mm)."""
        u = (np.asarray(p) - self.lo) / self.h
        return ndimage.map_coordinates(field, u.T, order=1, mode="nearest")


def rasterise_triangles(grid, x, tri, mask=None):
    """Mark voxels touched by densely sampled triangles (barriers)."""
    mask = np.zeros(grid.shape, bool) if mask is None else mask
    p = x[tri]
    size = np.linalg.norm(p - p[:, [1, 2, 0]], axis=2).max(1)
    n = int(np.ceil(size.max() / (0.5 * grid.h))) + 1
    a, b = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n), indexing="ij")
    keep = a + b <= 1
    w = np.stack([1 - a[keep] - b[keep], a[keep], b[keep]], 1)
    # Keep the same lattice (set by the longest edge of the whole barrier), but
    # bound the working set of sample coordinates and voxel indices.
    step = max(1, (1 << 17) // len(w))
    for start in range(0, len(p), step):
        q = np.einsum("sk,tkd->tsd", w, p[start : start + step]).reshape(-1, 3)
        ii = grid.index(q)
        ii = ii[((ii >= 0) & (ii < np.array(grid.shape))).all(1)]
        mask[tuple(ii.T)] = True
    return mask


def filled_heart(tissue, barrier):
    """Tissue plus everything not reachable from the grid border through free voxels."""
    free = ~(tissue | barrier)
    lab, _ = ndimage.label(free)
    border = np.unique(
        np.concatenate([lab[[0, -1]].ravel(), lab[:, [0, -1]].ravel(), lab[:, :, [0, -1]].ravel()])
    )
    border = border[border > 0]
    # With the usual padding there is just one free component at the border.
    if len(border) == 1:
        return lab != border[0]
    return ~np.isin(lab, border)


def close_loops(x, tri):
    """Close the open boundary loops of a triangle set with centroid fans.

    Returns (points, triangles)."""
    e = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    k = np.sort(e, 1)
    _u, inv, c = np.unique(k, axis=0, return_inverse=True, return_counts=True)
    op = e[c[inv] == 1]
    if not len(op):
        return x, tri
    from scipy import sparse

    n = len(x)
    A = sparse.coo_matrix((np.ones(len(op)), (op[:, 0], op[:, 1])), shape=(n, n))
    _nc, lab = sparse.csgraph.connected_components(A + A.T)
    pts, fans = [x], []
    for comp in np.unique(lab[op[:, 0]]):
        ring = op[lab[op[:, 0]] == comp]
        cid = n + len(pts) - 1
        pts.append(x[np.unique(ring)].mean(0)[None])
        fans.append(np.c_[ring[:, [1, 0]], np.full(len(ring), cid)])
    return np.vstack(pts), np.vstack([tri, *fans])


def solid_heart(
    grid, x, triangles, surface_ids, groups=((130,), (131,), (132,), (133,), (175, 176), (178, 177))
):
    """Cavities and lumens as solid voxels: each group's surface closed
    (open loops fanned) and voxelised."""
    # VTK returns x-contiguous volumes. Accumulate in that order for every shell.
    solid = np.zeros(grid.shape, bool, order="F")
    for g in groups:
        t = triangles[np.isin(surface_ids, g)]
        if len(t):
            xx, tt = close_loops(x, t)
            solid |= voxelize_surface(grid, xx, tt)
    return solid


# Anatomical junction seeds: (name, label pairs, lean depth mm, half-width mm). Pairs are exterior
# edges between two tissue labels; chamber labels come from ``walls`` and rings from the contract
# (36 tricuspid, 37 mitral, 40 vessel wall). Depth order follows the epicardial-fat literature
# (right AV > left AV > interventricular), scaled to a lean heart.
from .walls import LAB_LA, LAB_LV, LAB_RA, LAB_RV  # noqa: E402

_ROOTS = tuple(v for lab in (LAB_RV, LAB_LV, LAB_RA, LAB_LA, 34, 35, 36, 37) for v in (lab, 40))
JUNCTIONS = (
    ("right_av_groove", (LAB_RV, LAB_RA, 36, LAB_RV, 36, LAB_RA), 9.0, 8.0),
    ("left_av_groove", (LAB_LV, LAB_LA, 37, LAB_LV, 37, LAB_LA), 7.0, 7.0),
    ("interventricular_groove", (LAB_RV, LAB_LV), 5.0, 5.0),
    ("interatrial_groove", (LAB_RA, LAB_LA), 4.0, 4.0),
    ("vessel_roots", _ROOTS, 4.0, 5.0),
)


def junction_points(x, cells, labels, exterior_faces, owners, junctions=JUNCTIONS):
    """Midpoints of exterior edges whose two faces belong to tets of different labels, per seed."""
    fl = labels[owners]
    e = np.sort(
        np.concatenate(
            [exterior_faces[:, [0, 1]], exterior_faces[:, [1, 2]], exterior_faces[:, [2, 0]]]
        ),
        1,
    )
    el = np.tile(fl, 3)
    o = np.lexsort(e.T[::-1])
    e, el = e[o], el[o]
    k = np.flatnonzero((e[1:] == e[:-1]).all(1) & (el[1:] != el[:-1]))
    a, b = np.minimum(el[k], el[k + 1]), np.maximum(el[k], el[k + 1])
    mid = x[e[k]].mean(1)
    out = {}
    for name, pairs, depth, width in junctions:
        sel = np.zeros(len(k), bool)
        for i in range(0, len(pairs), 2):
            sel |= (a == min(pairs[i : i + 2])) & (b == max(pairs[i : i + 2]))
        out[name] = (mid[sel], depth, width)
    return out


def load_reflection(path, mesh=None):
    """Sac reflection rings: dicts with name, point, normal (unit, away from the heart),
    ring_nodes and beyond_nodes (heart node ids).

    Reads the sac builder's json (``vessels`` with ring_point_mm and the outward normal; node
    lists in the sibling .npz as <name>_ring and <name>_beyond) or an inline form. With
    ``mesh``, beyond nodes that are also corners of tets not labeled 40 (an atrium a vein
    lies against) are dropped, so the rule never forbids fat on the chamber itself."""
    import json
    import os

    with open(path) as fh:
        d = json.load(fh)
    v = d.get("vessels", d) if isinstance(d, dict) else d
    items = (
        v.items() if isinstance(v, dict) else ((r.get("name", str(i)), r) for i, r in enumerate(v))
    )
    npz = os.path.splitext(path)[0] + ".npz"
    z = np.load(npz) if os.path.exists(npz) else None
    keep_ok = None
    if mesh is not None:
        keep_ok = np.ones(len(mesh["nodes"]), bool)
        keep_ok[np.unique(mesh["cells"][mesh["labels"] != 40])] = False
    out = []
    for name, r in items:
        n = np.asarray(r.get("ring_unit_normal_away_from_heart") or r.get("normal"), float)
        pt = np.asarray(r.get("ring_point_mm") or r.get("point"), float)
        ring = (
            r["ring_nodes"]
            if isinstance(r.get("ring_nodes"), list)
            else (z[f"{name}_ring"] if z is not None else [])
        )
        bey = (
            r["beyond_nodes"]
            if isinstance(r.get("beyond_nodes"), list)
            else (z[f"{name}_beyond"] if z is not None else [])
        )
        bey = np.asarray(bey, int)
        if keep_ok is not None:
            bey = bey[keep_ok[bey]]
        out.append(
            {
                "name": name,
                "point": pt,
                "normal": n / np.linalg.norm(n),
                "ring_nodes": np.asarray(ring, int),
                "beyond_nodes": bey,
            }
        )
    return out


def reflection_cut(grid, rings, x_mm, p):
    """Mask of voxels where fat is forbidden by the reflection rule: proximal margin to each ring
    plane (within the ring radius + reach of its axis)."""
    lo, h = grid.lo, grid.h
    out = np.zeros(grid.shape, bool)
    planes = []
    for r in rings:
        rad = (
            np.linalg.norm(x_mm[r["ring_nodes"]] - r["point"], axis=1).max()
            if len(r["ring_nodes"])
            else 15.0
        )
        planes.append((r["point"], r["normal"], rad + p.ring_reach_mm))
    # Keep the same float32 voxel lattice, but bound the coordinate and projection
    # temporaries to a slab instead of several full-volume (N,3) allocations.
    step = max(1, (1 << 19) // (grid.shape[1] * grid.shape[2]))
    for start in range(0, grid.shape[0], step):
        slab = out[start : start + step]
        idx = np.indices(slab.shape, dtype=np.float32).reshape(3, -1).T
        idx[:, 0] += start
        xyz = lo + idx * h
        for point, normal, radius in planes:
            q = xyz - point
            ax = q @ normal
            lat = np.linalg.norm(q - ax[:, None] * normal, axis=1)
            slab.reshape(-1)[:] |= (ax > -p.ring_margin_mm) & (lat < radius)
    return out


def fat_region(
    grid,
    filled,
    vessels,
    p: FatParameters,
    chamber=None,
    wall=None,
    seeds=None,
    beyond=None,
    cut=None,
    valve_points=None,
):
    """Fat mask and the closing depth (mm of fill above the heart).

    ``chamber`` (optional): chamber tissue mask; fat farther than ``max_thickness_mm`` from it
    (along vessel extensions, inside open vessel ends) is removed.
    """
    h = grid.h
    d_vessel = edt_cuda.distance_transform_edt(~vessels, h)
    crest = d_vessel <= p.crest_mm if p.crest_mm > 0 else vessels
    union = filled | crest
    dilated = edt_cuda.distance_transform_edt(~union, h) <= p.closing_mm
    closed = (edt_cuda.distance_transform_edt(dilated, h) > p.closing_mm) | union
    if p.smooth_mm > 0:
        closed = ndimage.gaussian_filter(closed.astype(np.float32), p.smooth_mm / h) > 0.5
        closed |= filled
    depth = edt_cuda.distance_transform_edt(~filled, h)
    fat = closed & ~filled & (depth <= p.max_thickness_mm)
    if chamber is not None:
        chamber_distance = edt_cuda.distance_transform_edt(~chamber, h)
        fat &= chamber_distance <= p.max_thickness_mm
    near_vessel = d_vessel <= p.vessel_reach_mm
    groove = fat & (depth >= p.groove_depth_mm) & (d_vessel <= p.groove_coronary_mm)
    near_groove = edt_cuda.distance_transform_edt(~groove, h) <= p.groove_reach_mm
    allowed = near_vessel | near_groove
    region = {}
    if seeds:
        # anatomical grooves: within half-width of the junction line and depth of the heart,
        # always inside the closed envelope (no bulge above the line joining the groove sides)
        def _mask(pts):
            m = np.zeros(grid.shape, bool)
            idx = np.clip(np.round((pts - grid.lo) / h).astype(int), 0, np.array(grid.shape) - 1)
            m[tuple(idx.T)] = True
            return m

        grooves = [
            (q, jd, jw) for nm, (q, jd, jw) in seeds.items() if nm != "vessel_roots" and len(q)
        ]
        for name, (pts, jd, jw) in seeds.items():
            if not len(pts):
                continue
            if name == "vessel_roots" and grooves:
                # root pockets continue the adjacent groove: each root point takes the depth and
                # width of the nearest groove seed within root_follow_mm when deeper than its own
                dn = np.full(len(pts), np.inf)
                dd = np.full(len(pts), jd)
                ww = np.full(len(pts), jw)
                for q, gd, gw in grooves:
                    d_ = cKDTree(q).query(pts)[0]
                    take = (d_ < dn) & (d_ <= p.root_follow_mm) & (gd > jd)
                    dn = np.where(d_ < dn, d_, dn)
                    dd = np.where(take, gd, dd)
                    ww = np.where(take, gw, ww)
                r = np.zeros(grid.shape, bool)
                for val in np.unique(np.c_[dd, ww], axis=0):
                    sel = (dd == val[0]) & (ww == val[1])
                    r |= (edt_cuda.distance_transform_edt(~_mask(pts[sel]), h) <= val[1]) & (
                        depth <= val[0]
                    )
                region[name] = r
            else:
                region[name] = (edt_cuda.distance_transform_edt(~_mask(pts), h) <= jw) & (
                    depth <= jd
                )
            allowed |= region[name]
        if p.junction_sheet_mm > 0:
            # optional thin sheet above the envelope on the seeds, smoothed into shoulders
            near = edt_cuda.distance_transform_edt(~closed, h) <= p.junction_sheet_mm
            seeded = np.any([r for r in region.values()], axis=0) & near & ~filled
            seeded = (
                ndimage.gaussian_filter(seeded.astype(np.float32), max(p.smooth_mm, h) / h) > 0.5
            )
            fat |= seeded & ~filled & (depth <= p.max_thickness_mm)
    if chamber is not None and wall is not None:
        # nearest tissue decides: over passive vessel wall only close to a coronary
        on_wall = edt_cuda.distance_transform_edt(~wall, h) < chamber_distance
        ok_wall = d_vessel <= p.wall_coronary_radius_mm
        if seeds and len(seeds.get("vessel_roots", ((),))[0]):
            # root pockets: wall close to a chamber-to-vessel junction line
            ok_wall |= (
                edt_cuda.distance_transform_edt(~_mask(seeds["vessel_roots"][0]), h)
                <= p.root_pocket_mm
            )
        allowed &= ~on_wall | ok_wall
    fat &= allowed
    if beyond is not None:  # tissue beyond the reflection rings: keep a clearance for the sac wall
        fat &= edt_cuda.distance_transform_edt(~beyond, h) > p.reflection_clearance_mm
    if cut is not None:
        fat &= ~cut
    if p.opening_mm > 0:
        r = p.opening_mm
        eroded = edt_cuda.distance_transform_edt(fat, h) > r
        fat = (edt_cuda.distance_transform_edt(~eroded, h) <= r) & fat
    # keep components touching the heart
    lab, _n = ndimage.label(fat)
    touch = np.unique(lab[ndimage.binary_dilation(filled) & fat])
    fat = np.isin(lab, touch[touch > 0])
    if seeds is not None:
        return fat, depth, region
    return fat, depth


def signed_distance(grid, mask):
    """Signed distance (mm), negative inside ``mask``."""
    return ndimage.distance_transform_edt(~mask, sampling=grid.h) - ndimage.distance_transform_edt(
        mask, sampling=grid.h
    )


EXTERIOR_REF, CAVITY_REF, OUTSIDE_REF = 2, 3, 1000


def voxelize_surface(grid, points, triangles):
    """Inside mask of a closed (possibly multi-shell) triangle surface by VTK scan conversion."""
    import pyvista as pv
    import vtk
    from vtk.util.numpy_support import vtk_to_numpy

    surf = pv.PolyData(
        np.asarray(points, float), np.c_[np.full(len(triangles), 3), triangles].ravel()
    )
    img = vtk.vtkImageData()
    img.SetOrigin(*grid.lo)
    img.SetSpacing(grid.h, grid.h, grid.h)
    img.SetDimensions(*grid.shape)
    img.AllocateScalars(vtk.VTK_UNSIGNED_CHAR, 1)
    img.GetPointData().GetScalars().Fill(1)
    sten = vtk.vtkPolyDataToImageStencil()
    sten.SetInputData(surf)
    sten.SetOutputOrigin(*grid.lo)
    sten.SetOutputSpacing(grid.h, grid.h, grid.h)
    sten.SetOutputWholeExtent(img.GetExtent())
    sten.Update()
    st = vtk.vtkImageStencil()
    st.SetInputData(img)
    st.SetStencilConnection(sten.GetOutputPort())
    st.ReverseStencilOff()
    st.SetBackgroundValue(0)
    st.Update()
    a = vtk_to_numpy(st.GetOutput().GetPointData().GetScalars())
    return a.reshape(grid.shape[::-1]).transpose(2, 1, 0).astype(bool)


FAT_LABEL, FAT_OUTER_ID, FAT_BASE_ID = 2001, 2402, 2401


def _si_mask(points, tri):
    import pymeshlab

    ms = pymeshlab.MeshSet()
    ms.add_mesh(pymeshlab.Mesh(points, tri))
    ms.compute_selection_by_self_intersections_per_face()
    return ms.current_mesh().face_selection_array()


def end_ring_exclusion(grid, fat, end_points_mm, distance_mm):
    """Remove fat voxels within ``distance_mm`` of any vessel end-ring node."""
    from scipy.spatial import cKDTree

    idx = np.argwhere(fat)
    d, _ = cKDTree(end_points_mm).query(grid.points(idx))
    out = fat.copy()
    out[tuple(idx[d < distance_mm].T)] = False
    return out


def _top_faces(cells_heart, fat_cells):
    from . import joint_remesh as J

    allc = np.vstack([cells_heart, fat_cells])
    b, own = J.boundary_faces(allc)
    return b[own >= len(cells_heart)]


def roughness(points, fat_cells, cells_heart, heart_count, radius_mm=3.0):
    """Top-surface roughness: distance of each top node from the mean of top nodes
    within ``radius_mm`` (a 3 mm smoothed copy). Returns (median, p95) in mm."""
    top = _top_faces(cells_heart, fat_cells)
    n = np.unique(top)
    n = n[n >= heart_count]
    if not len(n):
        return 0.0, 0.0
    t = cKDTree(points[n])
    nb = t.query_ball_point(points[n], radius_mm)
    d = np.array([np.linalg.norm(points[n][i] - points[n][j].mean(0)) for i, j in enumerate(nb)])
    return float(np.median(d)), float(np.percentile(d, 95))
