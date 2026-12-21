"""Fused exact open-triangle thickness queries on the caller's CUDA stream.

Only compiled modules are cached. Geometry, points and bounds are rebuilt for
every call; mutable motion tensors never acquire pointer-based cache identities.
"""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}
_SOURCE = r"""
extern "C" __global__ void shell_contains(
    const double* points, const double* triangles, const double* radius,
    const double* threshold, const double* bounds, long long count, int faces, bool* out) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)blockDim.x * gridDim.x) {
        const double* p = points + i*3;
        bool hit = false;
        for (int j=0; j<faces && !hit; ++j) {
            const double* tri = triangles + j*9;
            const double* box = bounds + j*6;
            bool candidate = true;
            for (int k=0;k<3;++k) {
                // Bounds only reject; slack covers separate-operation rounding
                // in barycentric reconstruction at exactly-on-thickness points.
                double slack = 64.0*2.220446049250313e-16 *
                    (fmax(fabs(box[k]), fabs(box[k+3])) + radius[j] + 1.0);
                candidate &= p[k] >= box[k]-radius[j]-slack &&
                             p[k] <= box[k+3]+radius[j]+slack;
            }
            if (!candidate) continue;
            double bary[3], delta[3];
            closest(p, tri, tri+3, tri+6, bary);
            for (int k=0;k<3;++k) {
                double q = (bary[0]*tri[k] + bary[2]*tri[6+k]) + bary[1]*tri[3+k];
                delta[k] = p[k]-q;
            }
            hit = dot3(delta, delta) <= threshold[j];
        }
        out[i] = hit;
    }
}

extern "C" __global__ void shell_contains_binned(
    const double* points, const double* triangles, const double* radius,
    const double* threshold, const double* bounds, long long count,
    const double* grid, const long long* offsets, const int* faces, bool* out) {
    for (long long i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
         i += (long long)blockDim.x * gridDim.x) {
        const double* p = points+i*3;
        int cell[3];
        for(int k=0;k<3;k++) cell[k]=max(0,min(7,(int)floor((p[k]-grid[k])/grid[k+3])));
        int bin=(cell[0]*8+cell[1])*8+cell[2];
        bool hit=false;
        for(long long entry=offsets[bin];entry<offsets[bin+1]&&!hit;entry++) {
            int j=faces[entry];const double* tri=triangles+j*9;const double* box=bounds+j*6;
            bool candidate=true;
            for(int k=0;k<3;k++) {
                double slack=64.0*2.220446049250313e-16 *
                    (fmax(fabs(box[k]),fabs(box[k+3]))+radius[j]+1.0);
                candidate &= p[k]>=box[k]-radius[j]-slack && p[k]<=box[k+3]+radius[j]+slack;
            }
            if(!candidate) continue;
            double bary[3],delta[3];closest(p,tri,tri+3,tri+6,bary);
            for(int k=0;k<3;k++) {
                double q=(bary[0]*tri[k]+bary[2]*tri[6+k])+bary[1]*tri[3+k];delta[k]=p[k]-q;
            }
            hit=dot3(delta,delta)<=threshold[j];
        }
        out[i]=hit;
    }
}
"""


def _spatial_bins(bounds, radius):
    """Stable face lists; neighboring cells cover bin-division roundoff."""
    boxes = bounds.cpu().numpy()
    reach = radius.cpu().numpy()[:, None]
    slack = (
        64
        * np.finfo(np.float64).eps
        * (np.maximum(np.abs(boxes[:, :3]), np.abs(boxes[:, 3:])) + reach + 1)
    )
    low, high = boxes[:, :3] - reach - slack, boxes[:, 3:] + reach + slack
    if not np.isfinite(low).all() or not np.isfinite(high).all():
        return None
    origin = low.min(0)
    spacing = (high.max(0) - origin) / 8
    if np.any(spacing <= 0) or not np.isfinite(spacing).all():
        return None
    lower = np.clip(np.floor((low - origin) / spacing).astype(np.int64) - 1, 0, 7)
    upper = np.clip(np.floor((high - origin) / spacing).astype(np.int64) + 1, 0, 7)
    spans = upper - lower + 1
    counts = spans.prod(1)
    total = int(counts.sum())
    if total > 2_000_000:
        return None
    face = np.repeat(np.arange(len(boxes), dtype=np.int32), counts)
    local = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    shape = spans[face]
    ijk = lower[face] + np.column_stack(
        (
            local // (shape[:, 1] * shape[:, 2]),
            (local // shape[:, 2]) % shape[:, 1],
            local % shape[:, 2],
        )
    )
    bins = (ijk[:, 0] * 8 + ijk[:, 1]) * 8 + ijk[:, 2]
    order = np.argsort(bins, kind="stable")
    offsets = np.r_[0, np.cumsum(np.bincount(bins, minlength=512))].astype(np.int64)
    return np.r_[origin, spacing], offsets, face[order]


def contains(points, triangles, thickness):
    """CUDA implementation after the original global candidate predicate."""
    import cupy

    occupied = torch.zeros(len(points), dtype=torch.bool, device=points.device)
    if not len(points) or not len(triangles):
        return occupied
    reach = thickness.max() / 2
    rows = torch.nonzero(
        (
            (points >= triangles.amin((0, 1)) - reach) & (points <= triangles.amax((0, 1)) + reach)
        ).all(1)
    ).flatten()
    if not len(rows):
        return occupied
    query = points[rows].double().contiguous()
    tri = triangles.double().contiguous()
    radius = (thickness / 2).abs().double().contiguous()
    threshold = ((thickness / 2) ** 2).double().contiguous()
    bounds = torch.cat((tri.amin(1), tri.amax(1)), dim=1).contiguous()
    bins = _spatial_bins(bounds, radius) if len(tri) >= 128 and len(rows) >= 128 else None
    result = torch.empty(len(rows), dtype=torch.bool, device=points.device)
    index = points.device.index
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            source = (Path(__file__).parent / "closest_triangle.cuh").read_text() + _SOURCE
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        arguments = [cupy.from_dlpack(x) for x in (query, tri, radius, threshold, bounds)]
        arguments.append(np.int64(len(rows)))
        if bins is None:
            name = "shell_contains"
            arguments.append(np.int32(len(tri)))
        else:
            name = "shell_contains_binned"
            tensors = [torch.as_tensor(x, device=points.device) for x in bins]
            arguments.extend(cupy.from_dlpack(x) for x in tensors)
        arguments.append(cupy.from_dlpack(result))
        _MODULES[index].get_function(name)(
            (min((len(rows) + 127) // 128, 4096),),
            (128,),
            tuple(arguments),
        )
    occupied[rows] = result
    return occupied
