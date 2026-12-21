"""Paint the pericardial layers into a rasterized part-id volume (device, batched, exact).

For each paintable voxel (current id 0, 60 or 61) near the myocardium the exact distance to the
deformed epicardial triangles is computed (closest point on a triangle, Ericson's region
method, float32 relative to the grid origin; micrometre-scale rounding) and the layer
thresholds (cumulative fat, fluid, shell, connective), interpolated by the barycentric
coordinates of the closest point, decide the layer by ``distance < threshold``. The sign uses
the vertex normals of the deformed frame interpolated at the closest point; voxels behind the
surface are left untouched. The connective layer is painted only on voxels that are currently
60/61. Myocardium, valve blocks, lumens and chamber cavities are never overwritten. Distance
is Euclidean to the surface, which equals the normal offset of the layer definition on flat
patches and is slightly smaller than it in concave grooves. Oriented grids are supported: the
frame is moved into grid coordinates first (distances are invariant).

The search is conservative at every stage, so the minimum is the exact nearest distance:

1. candidate voxels: paintable voxels in coarse blocks (about ``CELL_M``) of a dilated
   myocardium mask (max-pool of the mask, then dilation by the maximum layer depth);
2. triangle culling by bounding boxes, two levels: for each super-block (several blocks) the
   triangles whose bounding box comes within the maximum depth, then for each block the
   triangles whose centroid-sphere bound cannot beat the block's best upper bound (or lies
   beyond the maximum depth); blocks with no triangle in reach drop out;
3. per voxel: the exact distance to the triangle with the nearest centroid is an upper bound,
   triangles whose bounding box is farther are dropped, and the exact closest point is
   evaluated on the few survivors and reduced per voxel with ``scatter_reduce``.

Voxels in a painted layer have the same nearest triangle as an exhaustive search (ties are
broken by the lowest triangle index).
"""

import itertools

import numpy as np
import torch

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.scene.epicardium import device_positions, vertex_normals

PAIR_BUDGET = 1 << 22  # voxel x triangle pairs per batch
CELL_M = 0.002  # coarse block edge for the candidate and triangle culling
SUPER_M = 0.006  # super-block edge for the first bounding-box triangle culling
BOUND_SLACK_M = 1e-5  # float32 slack on the culling bounds, metres


def _candidate_blocks(myo, paintable, cell, depth_cells):
    """Voxel indices (V, 3) int32 of paintable voxels in myocardium-dilated coarse blocks
    (extracted slab by slab so no full-volume index list is ever built)."""
    pooled = torch.nn.functional.max_pool3d(
        myo.to(torch.float16)[None, None], cell, stride=cell, ceil_mode=True
    )
    radius = depth_cells
    for dim in range(3):
        shape = [1, 1, 1]
        shape[dim] = 2 * radius + 1
        pads = [0] * 6
        pads[2 * (2 - dim)] = radius
        pads[2 * (2 - dim) + 1] = radius
        pooled = torch.nn.functional.max_pool3d(
            torch.nn.functional.pad(pooled, pads), tuple(shape), stride=1
        )
    coarse = pooled[0, 0] > 0
    shape = paintable.shape
    slab = 16 * cell
    found = []
    for x0 in range(0, shape[0], slab):
        x1 = min(x0 + slab, shape[0])
        up = coarse[x0 // cell : (x1 - 1) // cell + 1]
        for dim in range(3):
            up = up.repeat_interleave(cell, dim)
        index = torch.nonzero(paintable[x0:x1] & up[: x1 - x0, : shape[1], : shape[2]]).int()
        index[:, 0] += x0
        found.append(index)
    return torch.cat(found)


def closest_point_barycentric(p, a, b, c, *, backend="auto"):
    """Ericson region tests; CUDA fuses pointwise work without changing precision.

    ``backend="torch"`` retains the original reference and autograd path.
    """
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("backend must be auto, torch or fused")
    inputs = (p, a, b, c)
    eligible = (
        p.is_cuda
        and p.dtype in (torch.float32, torch.float64)
        and all(
            x.device == p.device and x.dtype == p.dtype and x.ndim <= 3 and not x.requires_grad
            for x in inputs
        )
    )
    if backend == "fused" and not eligible:
        raise ValueError("fused closest-point queries need matching CUDA float tensors")
    if backend != "torch" and eligible:
        from cardioforger.imaging.scene.query_fused import closest_pairs

        return closest_pairs(p, a, b, c)
    return closest_point_barycentric_torch(p, a, b, c)


def closest_point_barycentric_torch(p, a, b, c):
    """Barycentric weights (..., 3) of the closest point of triangle abc to p (Ericson)."""
    ab, ac, ap = b - a, c - a, p - a
    d1, d2 = (ab * ap).sum(-1), (ac * ap).sum(-1)
    bp = p - b
    d3, d4 = (ab * bp).sum(-1), (ac * bp).sum(-1)
    cp = p - c
    d5, d6 = (ab * cp).sum(-1), (ac * cp).sum(-1)
    vc, vb, va = d1 * d4 - d3 * d2, d5 * d2 - d1 * d6, d3 * d6 - d5 * d4
    one = torch.ones_like(d1)
    zero = torch.zeros_like(d1)

    def safe(x):
        return torch.where(x == 0, one, x)

    total = safe(va + vb + vc)
    v, w = vb / total, vc / total
    result = torch.stack([1 - v - w, v, w], -1)
    t = (d4 - d3) / safe((d4 - d3) + (d5 - d6))
    result = torch.where(
        ((va <= 0) & (d4 - d3 >= 0) & (d5 - d6 >= 0))[..., None],
        torch.stack([zero, 1 - t, t], -1),
        result,
    )
    t = d2 / safe(d2 - d6)
    result = torch.where(
        ((vb <= 0) & (d2 >= 0) & (d6 <= 0))[..., None], torch.stack([1 - t, zero, t], -1), result
    )
    result = torch.where(
        ((d6 >= 0) & (d5 <= d6))[..., None], torch.stack([zero, zero, one], -1), result
    )
    t = d1 / safe(d1 - d3)
    result = torch.where(
        ((vc <= 0) & (d1 >= 0) & (d3 <= 0))[..., None], torch.stack([1 - t, t, zero], -1), result
    )
    result = torch.where(
        ((d3 >= 0) & (d4 <= d3))[..., None], torch.stack([zero, one, zero], -1), result
    )
    return torch.where(
        ((d1 <= 0) & (d2 <= 0))[..., None], torch.stack([one, zero, zero], -1), result
    )


def nearest_triangle(points, triangle_xyz):
    """Per point: squared distance, index and barycentrics of the nearest of the triangles.

    points (P, 3), triangle_xyz (T, 3, 3), float32; memory P x T x few floats (caller chunks).
    Kept as the dense exhaustive reference of the batched search in ``paint_pericardium``.
    """
    a, b, c = (triangle_xyz[None, :, i] for i in range(3))
    bary = closest_point_barycentric(points[:, None], a, b, c, backend="torch")  # (P,T,3)
    q = bary[..., 0:1] * a + bary[..., 1:2] * b + bary[..., 2:3] * c
    d2 = ((points[:, None] - q) ** 2).sum(-1)
    best = d2.argmin(dim=1)
    rows = torch.arange(len(points), device=points.device)
    return d2[rows, best], best, bary[rows, best]


def _expand(first, count, flat, budget):
    """Batches ``(lo, row, value)`` of a CSR list: row ``r`` has ``count[r]`` values from
    ``flat[first[r]:]``; every batch holds whole rows ``lo..`` and about ``budget`` pairs."""
    cum = torch.cumsum(count, 0)
    total = int(cum[-1]) if len(cum) else 0  # explicit host boundary: batch sizes
    targets = torch.arange(budget, total + budget, budget, device=count.device)
    cuts = torch.searchsorted(cum, targets, right=True).clamp(max=len(count)).tolist()
    bounds = [0]
    bounds += [c for c in cuts if c > bounds[-1]]
    if bounds[-1] != len(count):
        bounds.append(len(count))
    for lo, hi in itertools.pairwise(bounds):
        cnt = count[lo:hi]
        row = torch.repeat_interleave(torch.arange(lo, hi, device=count.device), cnt)
        within = torch.arange(len(row), device=count.device) - torch.repeat_interleave(
            torch.cumsum(cnt, 0) - cnt, cnt
        )
        yield lo, row, flat[first[row] + within]


def _csr(rows, values, n_rows):
    count = torch.bincount(rows, minlength=n_rows)
    return torch.cumsum(count, 0) - count, count, values


def _block_triangles(blocks, cell_m, tri_data, depth, budget, *, backend="torch"):
    """CSR (start, count, flat) of the triangles that can be nearest to a voxel of each block
    within ``depth``; ``blocks`` (B, 3) int64 block indices of edge ``cell_m``."""
    centroid, radius, box_low, box_high, tri_depth = tri_data
    device, n_tri = blocks.device, len(centroid)
    per_super = max(1, round(SUPER_M / cell_m))
    sdims = (blocks.amax(0) // per_super + 1).tolist()
    sidx = blocks // per_super
    skey = (sidx[:, 0] * sdims[1] + sidx[:, 1]) * sdims[2] + sidx[:, 2]
    unique_key, block_super = torch.unique(skey, return_inverse=True)
    sz = unique_key % sdims[2]
    sy = (unique_key // sdims[2]) % sdims[1]
    sx = unique_key // (sdims[1] * sdims[2])
    s_low = torch.stack([sx, sy, sz], 1).float() * (per_super * cell_m) - depth - BOUND_SLACK_M
    s_high = s_low + per_super * cell_m + 2 * depth + 2 * BOUND_SLACK_M
    rows = max(1, (1 << 24) // max(n_tri, 1))
    s_count, s_flat = [], []
    for first in range(0, len(s_low), rows):  # dense super-block x triangle box overlap
        if backend == "csr":
            from cardioforger.imaging.scene.query_fused import box_overlap

            near = box_overlap(
                s_low[first : first + rows], s_high[first : first + rows], box_low, box_high
            )
        else:
            near = (box_low[None] <= s_high[first : first + rows, None]).all(2)
            near &= (box_high[None] >= s_low[first : first + rows, None]).all(2)
        s_count.append(near.sum(1))
        s_flat.append(torch.nonzero(near)[:, 1])
    s_count, s_flat = torch.cat(s_count), torch.cat(s_flat)
    s_start = torch.cumsum(s_count, 0) - s_count
    centres = (blocks.float() + 0.5) * cell_m
    block_radius = float(np.sqrt(3.0) * cell_m / 2)
    if backend == "csr":
        from cardioforger.imaging.scene.query_fused import block_triangle_candidates

        return block_triangle_candidates(
            centres,
            (centroid, radius, tri_depth),
            (block_super, s_start, s_count, s_flat),
            depth,
            block_radius,
            BOUND_SLACK_M,
        )
    kept_rows, kept_tri, kept_floor = [], [], []
    for lo, row, tri in _expand(s_start[block_super], s_count[block_super], s_flat, budget):
        gap = (centres[row] - centroid[tri]).norm(dim=1)
        upper = torch.full((len(blocks) - lo,), float("inf"), device=device)
        upper = upper.scatter_reduce(0, row - lo, gap, "amin")  # a centroid is a triangle point
        reach = torch.minimum(upper[row - lo] + block_radius, torch.full_like(gap, depth))
        floor = gap - radius[tri] - block_radius
        keep = floor <= reach + BOUND_SLACK_M
        kept_rows.append(row[keep])
        kept_tri.append(tri[keep])
        kept_floor.append(floor[keep])
    rows_all, tri_all, floor_all = torch.cat(kept_rows), torch.cat(kept_tri), torch.cat(kept_floor)
    # a block whose nearest possible distance is beyond the largest layer depth of every
    # candidate triangle cannot hold a painted voxel
    inf = torch.full((len(blocks),), float("inf"), device=device)
    near = inf.scatter_reduce(0, rows_all, floor_all, "amin")
    deep = torch.zeros(len(blocks), device=device).scatter_reduce(
        0, rows_all, tri_depth[tri_all], "amax"
    )
    live = (near < deep + BOUND_SLACK_M)[rows_all]
    return _csr(rows_all[live], tri_all[live], len(blocks))


def paint_pericardium(
    raster_part_id, grid, scene, frame_positions, device, *, pair_budget=PAIR_BUDGET, backend="auto"
):
    """New int32 part-id volume with the scene layers painted, and voxel counts by part name.

    ``frame_positions`` (N, 3) are the deformed mesh vertex positions of the frame in metres.
    The input volume is not modified; counts are the voxels written by this call.
    """
    part = raster_part_id.to(device)
    if backend == "csr" and not part.is_cuda:
        raise ValueError("CSR pericardial painting requires CUDA")
    use_csr = backend == "csr" or (backend == "auto" and part.is_cuda)
    out = part.clone()
    counts = {name: 0 for name in mesh_parts.SCENE_PART_NAMES}
    depth = float(scene.cumulative_m[:, 3].max())
    spacing = grid.spacing_m
    cell = max(1, round(CELL_M / spacing))
    paintable = (part == 0) | (part == 60) | (part == 61)
    myo = (part >= 30) & (part <= 33)
    # box dilation of the mask by the maximum depth (+1 voxel for the raster boundary), in blocks
    depth_cells = int(np.ceil((np.ceil(depth / spacing) + 1) / cell)) + 1
    voxels = _candidate_blocks(myo, paintable, cell, depth_cells)
    if len(voxels) == 0:
        return out, counts
    points = device_positions(frame_positions, device)
    tri = scene.triangles.to(device)
    normals = vertex_normals(tri, points, scene.surface.node_count)
    local = grid.to_grid(points)  # float64 grid coordinates
    if not grid.axis_aligned:  # normals into the grid frame: R^T n (row vectors n R)
        normals = normals @ torch.tensor(grid.rotation, dtype=torch.float64, device=device)
    local, normals = local.float(), normals.float()
    cumulative = scene.cumulative_m.to(device).float()
    tri_xyz = local[tri]  # (T, 3, 3)
    centroid = tri_xyz.mean(1)
    radius = (tri_xyz - centroid[:, None]).norm(dim=2).amax(1)
    box_low, box_high = tri_xyz.amin(1), tri_xyz.amax(1)
    tri_depth = cumulative[tri][:, :, 3].amax(1)  # largest layer depth at the corners
    centres = (voxels.float() + 0.5) * spacing  # relative to the origin

    # voxels sorted by block, block triangle lists, voxels of unreachable blocks dropped
    dims = [int(np.ceil(n / cell)) for n in grid.shape]
    key = ((voxels[:, 0] // cell).long() * dims[1] + (voxels[:, 1] // cell).long()) * dims[2] + (
        voxels[:, 2] // cell
    ).long()
    order = key.argsort()
    key, voxels, centres = key[order], voxels[order], centres[order]
    unique_key, voxel_block = torch.unique_consecutive(key, return_inverse=True)
    bz = unique_key % dims[2]
    by = (unique_key // dims[2]) % dims[1]
    bx = unique_key // (dims[1] * dims[2])
    blocks = torch.stack([bx, by, bz], 1)
    start, count, flat = _block_triangles(
        blocks,
        cell * spacing,
        (centroid, radius, box_low, box_high, tri_depth),
        depth,
        pair_budget,
        backend="csr" if use_csr else "torch",
    )
    per_voxel = count[voxel_block]
    live = per_voxel > 0
    voxels, centres, voxel_block, per_voxel = (
        voxels[live],
        centres[live],
        voxel_block[live],
        per_voxel[live],
    )
    if len(voxels) == 0:
        return out, counts
    # voxels whose winning triangle has an interatrial contact corner may take connective on
    # background (pericardium module docstring); None keeps the original rule
    contact = getattr(scene, "interatrial_contact", None)
    contact_tri = None if contact is None else contact.to(device)[tri].any(1)
    band_ids = torch.tensor(
        [mesh_parts.SCENE_PART_IDS[n] for n in mesh_parts.SCENE_PART_NAMES],
        dtype=torch.int32,
        device=device,
    )
    table_near = torch.cat([centroid, radius[:, None], tri_depth[:, None]], 1)
    table_box = torch.cat([box_low, box_high], 1)
    if use_csr:
        from cardioforger.imaging.scene.query_fused import pericardial_assignment

        assigned, on_contact = pericardial_assignment(
            centres,
            tri,
            local,
            normals,
            cumulative,
            (voxel_block, start, count, flat),
            (table_near, table_box),
            band_ids,
            contact_tri,
        )
        return _write_assignments(part, out, voxels, assigned, counts, on_contact)
    assigned = torch.zeros(len(voxels), dtype=torch.int32, device=device)
    on_contact = torch.zeros(len(voxels), dtype=torch.bool, device=device)
    big = torch.iinfo(torch.int64).max
    for lo, row, tri_id in _expand(start[voxel_block], per_voxel, flat, pair_budget):
        n = int(row[-1]) + 1 - lo if len(row) else 0
        hi = lo + n
        # the row range of a batch is exactly its voxels: every live voxel has a candidate
        pair_voxel = row - lo
        pv = centres[lo:hi]
        p = pv[pair_voxel]
        # voxel culling. A voxel can only be painted if its sphere lower bound on the distance
        # is below the largest layer depth at any candidate triangle; then the exact distance to
        # the nearest-centroid triangle bounds the distance from above and the triangle's
        # axis-aligned box bounds it from below
        near_tri = table_near[tri_id]  # one gather: centroid, radius, largest layer depth
        gap = (p - near_tri[:, :3]).norm(dim=1)
        inf = torch.full((n,), float("inf"), device=device)
        nearest_gap = inf.scatter_reduce(0, pair_voxel, gap, "amin")
        floor = inf.scatter_reduce(0, pair_voxel, gap - near_tri[:, 3], "amin")
        reach = torch.zeros(n, device=device).scatter_reduce(0, pair_voxel, near_tri[:, 4], "amax")
        closest = gap <= nearest_gap[pair_voxel]
        first = torch.full((n,), big, dtype=torch.int64, device=device).scatter_reduce(
            0, pair_voxel[closest], tri_id[closest], "amin"
        )
        alive = torch.nonzero(floor < reach + BOUND_SLACK_M).squeeze(1)
        if len(alive) == 0:
            continue
        remap = torch.full((n,), -1, dtype=torch.int64, device=device)
        remap[alive] = torch.arange(len(alive), device=device)
        keep = remap[pair_voxel] >= 0
        pair_voxel, tri_id, p = remap[pair_voxel[keep]], tri_id[keep], p[keep]
        pv, first, n = pv[alive], first[alive], len(alive)
        a, b, c = tri_xyz[first].unbind(1)
        bary = closest_point_barycentric(pv, a, b, c, backend=backend)
        q = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
        upper = ((pv - q) ** 2).sum(1)
        box = table_box[tri_id]
        outside = (box[:, :3] - p).clamp(min=0) + (p - box[:, 3:]).clamp(min=0)
        keep = (outside**2).sum(1) <= upper[pair_voxel] * (1 + 1e-5) + BOUND_SLACK_M**2
        pair_voxel, tri_id, p = pair_voxel[keep], tri_id[keep], p[keep]
        # exact closest point on the survivors, minimum per voxel
        a, b, c = tri_xyz[tri_id].unbind(1)
        bary = closest_point_barycentric(p, a, b, c, backend=backend)
        q = bary[:, 0:1] * a + bary[:, 1:2] * b + bary[:, 2:3] * c
        d2 = ((p - q) ** 2).sum(1)
        best = torch.full((n,), float("inf"), device=device).scatter_reduce(
            0, pair_voxel, d2, "amin"
        )
        wins = d2 <= best[pair_voxel]
        winner = torch.full((n,), big, dtype=torch.int64, device=device).scatter_reduce(
            0, pair_voxel[wins], tri_id[wins], "amin"
        )
        a, b, c = tri_xyz[winner].unbind(1)
        bary = closest_point_barycentric(pv, a, b, c, backend=backend)  # (n, 3) of the winners
        corner = tri[winner]  # (n, 3)
        q = (bary[..., None] * local[corner]).sum(1)
        n_q = (bary[..., None] * normals[corner]).sum(1)
        side = ((pv - q) * n_q).sum(1)
        t_q = (bary[..., None] * cumulative[corner]).sum(1)  # (n, 4)
        d = best.sqrt()
        layer = (d[:, None] < t_q).int().argmax(1)  # first layer whose bound exceeds d
        hit = (d < t_q[:, 3]) & (side >= -1e-7)
        assigned[lo + alive] = torch.where(hit, band_ids[layer], assigned[lo + alive])
        if contact_tri is not None:
            on_contact[lo + alive] = hit & contact_tri[winner]
    return _write_assignments(part, out, voxels, assigned, counts, on_contact)


def _write_assignments(part, out, voxels, assigned, counts, on_contact):
    current = part[voxels[:, 0].long(), voxels[:, 1].long(), voxels[:, 2].long()]
    connective = mesh_parts.SCENE_PART_IDS["scene:connective"]
    allowed = (assigned != connective) | (current != 0) | on_contact  # connective on 60/61
    write = (assigned != 0) & allowed
    written_at = voxels[write].long()
    out[written_at[:, 0], written_at[:, 1], written_at[:, 2]] = assigned[write]
    written = torch.bincount(
        assigned[write].long(), minlength=max(mesh_parts.SCENE_PART_IDS.values()) + 1
    ).tolist()  # export read: counts by name
    for name, pid in mesh_parts.SCENE_PART_IDS.items():
        counts[name] = int(written[pid])
    return out, counts
