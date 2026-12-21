"""Device ray-parity classification of Cartesian cell centers inside a closed surface.

Same +z ray parity law as ``vortical_audit.SurfaceLocator.grid_mask``: a center is inside
when an odd number of facets lies strictly above it in its column. The CPU reference
resolves rays that pass exactly through facet edges/vertices with a solid-angle winding
test; here such measure-zero columns are not special-cased (a half-open barycentric rule
counts a shared edge once in exact arithmetic). This is an export/diagnostic mask only.
"""

import torch


def grid_mask(vertices_m, triangles, shape, origin_m, spacing_m, *, device="cuda"):
    """Boolean (nx, ny, nz) numpy mask of cell centers origin + index * spacing."""
    vertices = torch.as_tensor(vertices_m, device=device, dtype=torch.float64)
    faces = torch.as_tensor(triangles, device=device, dtype=torch.long)
    origin = torch.as_tensor(origin_m, device=device, dtype=torch.float64)
    h = float(spacing_m)
    nx, ny, nz = (int(n) for n in shape)
    tri = vertices[faces]  # F,3,3
    lo = torch.ceil((tri[..., :2].amin(1) - origin[:2]) / h).long().clamp_min(0)
    hi = torch.floor((tri[..., :2].amax(1) - origin[:2]) / h).long()
    hi[:, 0].clamp_(max=nx - 1)
    hi[:, 1].clamp_(max=ny - 1)
    span = (hi - lo + 1).clamp_min(0)
    count = span[:, 0] * span[:, 1]
    total = int(count.sum())
    counts = torch.zeros((nx, ny, nz + 1), device=device, dtype=torch.int32)
    if total:
        offsets = torch.cumsum(count, 0) - count
        for first in range(0, total, 1 << 24):
            # Pair (triangle, column) enumeration in bounded chunks.
            pair = torch.arange(first, min(total, first + (1 << 24)), device=device)
            face = torch.searchsorted(offsets, pair, right=True) - 1
            local = pair - offsets[face]
            width = span[face, 1]
            i = lo[face, 0] + local // width
            j = lo[face, 1] + local % width
            x = origin[0] + i * h
            y = origin[1] + j * h
            a, b, c = tri[face, 0], tri[face, 1], tri[face, 2]
            d = (b[:, 0] - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (
                b[:, 1] - a[:, 1]
            )
            valid = d.abs() > 1e-18
            safe = torch.where(valid, d, torch.ones_like(d))
            u = ((x - a[:, 0]) * (c[:, 1] - a[:, 1]) - (c[:, 0] - a[:, 0]) * (y - a[:, 1])) / safe
            v = ((b[:, 0] - a[:, 0]) * (y - a[:, 1]) - (x - a[:, 0]) * (b[:, 1] - a[:, 1])) / safe
            hit = valid & (u >= 0) & (v >= 0) & (u + v < 1)
            z = a[:, 2] + u * (b[:, 2] - a[:, 2]) + v * (c[:, 2] - a[:, 2])
            # Number of centers strictly below this facet height in the column.
            level = torch.ceil((z - origin[2]) / h).long().clamp(0, nz)
            keep = hit
            flat = (i[keep] * ny + j[keep]) * (nz + 1) + level[keep]
            counts.view(-1).index_add_(
                0, flat, torch.ones(len(flat), device=device, dtype=torch.int32)
            )
    # Facets above center k: those with level > k.
    above = torch.flip(torch.cumsum(torch.flip(counts, (2,)), 2), (2,))[..., 1:]
    return (above % 2 == 1).cpu().numpy()
