"""Copy of the original spatial-bin painter (per-bin Python loop), kept only as the exactness
reference of tests/test_imaging_scene.py (axis-aligned grids).

For each paintable voxel (current id 0, 60 or 61) within the maximum layer depth of the
myocardium mask, the exact distance to the deformed epicardial triangles is computed
(closest point on a triangle, Ericson's region method) against a spatial-bin candidate
set: triangles are binned on a coarse grid after expanding their bounding boxes by the
maximum depth, so every triangle within that depth of a bin is in the bin's list and the
minimum is exact (float32 relative to the grid origin; micrometre-scale rounding). The sign
uses the vertex normals of the deformed frame interpolated at the closest point; voxels
behind the surface are left untouched. Layer thresholds (cumulative fat, fluid, shell,
connective) are interpolated by the barycentric coordinates of the closest point. Layer ids
are assigned by ``distance < threshold``; the connective layer is painted only on voxels
that are currently 60/61. Myocardium, valve blocks, lumens and chamber cavities are never
overwritten. Distance here is Euclidean to the surface, which equals the normal offset of the
layer definition on flat patches and is slightly smaller than it in concave grooves.
"""

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.epicardium import device_positions, vertex_normals
from cardioforger.imaging.scene.paint import closest_point_barycentric_torch

PAIR_BUDGET = 1 << 20  # voxel x triangle pairs per kernel chunk


def _dilate(mask, radius):
    """Separable box dilation of a bool volume (superset of any ball of that radius)."""
    out = mask.to(torch.float32)[None, None]
    for dim in range(3):
        shape = [1, 1, 1]
        shape[dim] = 2 * radius + 1
        pads = [0] * 6
        pads[2 * (2 - dim)] = radius
        pads[2 * (2 - dim) + 1] = radius
        out = torch.nn.functional.max_pool3d(
            torch.nn.functional.pad(out, pads), tuple(shape), stride=1
        )
    return out[0, 0] > 0


def nearest_triangle(points, triangle_xyz):
    """Per point: squared distance, index and barycentrics of the nearest of the triangles.

    points (P, 3), triangle_xyz (T, 3, 3), float32; memory P x T x few floats (caller chunks).
    """
    a, b, c = (triangle_xyz[None, :, i] for i in range(3))
    bary = closest_point_barycentric_torch(points[:, None], a, b, c)  # (P, T, 3)
    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    d2 = ((points[:, None] - q) ** 2).sum(-1)
    best = d2.argmin(dim=1)
    rows = torch.arange(len(points), device=points.device)
    return d2[rows, best], best, bary[rows, best]


def paint_pericardium_reference(
    raster_part_id, grid, scene, frame_positions, device, *, pair_budget=PAIR_BUDGET
):
    """New int32 part-id volume with the scene layers painted, and voxel counts by part name.

    ``frame_positions`` (N, 3) are the deformed mesh vertex positions of the frame in metres.
    The input volume is not modified.
    """
    part = raster_part_id.to(device)
    out = part.clone()
    depth = float(scene.cumulative_m[:, 3].max())
    paintable = (part == 0) | (part == 60) | (part == 61)
    myo = (part >= 30) & (part <= 33)
    spacing = grid.spacing_m
    radius = int(np.ceil(depth / spacing)) + 1
    candidate = paintable & _dilate(myo, radius)
    voxels = torch.nonzero(candidate)  # (V, 3) int64
    counts = {name: 0 for name in mesh_parts.SCENE_PART_NAMES}
    if len(voxels) == 0:
        return out, counts
    origin = torch.tensor(grid.origin_m, dtype=torch.float64, device=device)
    points = device_positions(frame_positions, device)
    tri = scene.triangles.to(device)
    normals = vertex_normals(tri, points, scene.surface.node_count).float()
    cumulative = scene.cumulative_m.to(device).float()
    local = (points - origin).float()  # relative to the grid origin
    tri_xyz = local[tri]  # (T, 3, 3)
    centres = (voxels.float() + 0.5) * spacing  # relative to origin

    bin_size = 2.0 * depth
    lo = torch.floor((tri_xyz.amin(1) - depth) / bin_size).long()
    hi = torch.floor((tri_xyz.amax(1) + depth) / bin_size).long()
    voxel_bin = torch.floor(centres / bin_size).long()
    low_bin = voxel_bin.amin(0)
    high_bin = voxel_bin.amax(0)
    lo, hi = torch.maximum(lo, low_bin), torch.minimum(hi, high_bin)
    live = (hi >= lo).all(1)
    lo, hi, tri_ids = lo[live], hi[live], torch.nonzero(live).squeeze(1)
    if len(tri_ids) == 0:
        return out, counts
    dims = high_bin - low_bin + 1
    box = (hi - lo + 1).amax(0).tolist()
    offsets = torch.stack(
        torch.meshgrid(*[torch.arange(s, device=device) for s in box], indexing="ij"), -1
    ).reshape(-1, 3)
    cell = lo[:, None, :] + offsets[None]
    valid = (cell <= hi[:, None, :]).all(-1)
    cell = cell - low_bin
    key = (cell[..., 0] * dims[1] + cell[..., 1]) * dims[2] + cell[..., 2]
    pair_tri = tri_ids[:, None].expand_as(key)[valid]
    pair_key = key[valid]
    order = pair_key.argsort()
    pair_key, pair_tri = pair_key[order], pair_tri[order]
    vb = voxel_bin - low_bin
    vkey = (vb[:, 0] * dims[1] + vb[:, 1]) * dims[2] + vb[:, 2]
    vorder = vkey.argsort()
    vkey_sorted = vkey[vorder]
    unique_keys, vcount = torch.unique_consecutive(vkey_sorted, return_counts=True)
    vstart = torch.cumsum(vcount, 0) - vcount
    tstart = torch.searchsorted(pair_key, unique_keys)
    tend = torch.searchsorted(pair_key, unique_keys, right=True)
    rows = torch.stack([vstart, vcount, tstart, tend], 1).tolist()  # explicit host boundary

    assigned = torch.zeros(len(voxels), dtype=torch.int32, device=device)
    thresholds = cumulative  # (N, 4)
    band_ids = torch.tensor(
        [mesh_parts.SCENE_PART_IDS[n] for n in mesh_parts.SCENE_PART_NAMES],
        dtype=torch.int32,
        device=device,
    )
    for vs, vc, ts, te in rows:
        if te == ts:
            continue
        candidates = pair_tri[ts:te]
        txyz = tri_xyz[candidates]
        per_chunk = max(1, pair_budget // (te - ts))
        for start in range(0, vc, per_chunk):
            ids = vorder[vs + start : vs + min(vc, start + per_chunk)]
            p = centres[ids]
            d2, best, bary = nearest_triangle(p, txyz)
            corner = tri[candidates[best]]  # (P, 3)
            q = (bary[..., None] * local[corner]).sum(1)
            n_q = (bary[..., None] * normals[corner]).sum(1)
            side = ((p - q) * n_q).sum(1)
            t_q = (bary[..., None] * thresholds[corner]).sum(1)  # (P, 4)
            d = d2.sqrt()
            inside = (d[:, None] < t_q).int().argmax(1)  # first layer whose bound exceeds d
            hit = (d < t_q[:, 3]) & (side >= -1e-7)
            assigned[ids] = torch.where(hit, band_ids[inside], assigned[ids])
    current = part[voxels[:, 0], voxels[:, 1], voxels[:, 2]]
    connective = mesh_parts.SCENE_PART_IDS["scene:connective"]
    allowed = (assigned != connective) | (current != 0)  # connective only on 60/61
    write = (assigned != 0) & allowed
    out[voxels[write, 0], voxels[write, 1], voxels[write, 2]] = assigned[write]
    for name, pid in mesh_parts.SCENE_PART_IDS.items():
        counts[name] = int((out == pid).sum())
    return out, counts
