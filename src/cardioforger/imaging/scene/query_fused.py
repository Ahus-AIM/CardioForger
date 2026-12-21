"""Bounded CUDA scene queries; geometry and painting policies belong to callers.

These kernels only fuse existing arithmetic. Float32 vertex selection stays in
Torch; region tests retain their input precision, candidate order and first-minimum
tie rule. No fast math, FMA, CPU geometry, or implicit stream changes.
"""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def _launch(name, work, like, args, *, threads=128, shared_mem=0, items_per_thread=1):
    import cupy

    if work == 0:
        return
    index = like.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            folder = Path(__file__).parent
            # Header contents participate in the compiler cache identity.
            source = (folder / "closest_triangle.cuh").read_text()
            source += (folder / "query_kernels.cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        converted = tuple(cupy.from_dlpack(t) if isinstance(t, torch.Tensor) else t for t in args)
        _MODULES[index].get_function(name)(
            (min((work + threads * items_per_thread - 1) // (threads * items_per_thread), 4096),),
            (threads,),
            converted,
            shared_mem=shared_mem,
        )


def nearest_incident(points, triangles, near, incident, *, out=None, topology=None, packing=True):
    """Closest of incident triangles, preserving the first encountered minimum.

    Explicit ``topology`` enables ordered shared-memory face packing after a
    complete incidence certificate. Omit it or set ``packing=False`` for the
    unchanged original CUDA row traversal. Unsupported topology retains that path.
    """
    if packing and topology is not None:
        from cardioforger.imaging.scene.nearest_packed import try_nearest

        packed = try_nearest(points, triangles, near, incident, topology, out=out)
        if packed is not None:
            return packed
    n = len(points)
    if out is None:
        chosen = torch.empty(n, dtype=torch.int64, device=points.device)
        bary = torch.empty((n, 3), dtype=torch.float64, device=points.device)
        depth = torch.empty(n, dtype=torch.float64, device=points.device)
    else:
        chosen, bary, depth = out
    _launch(
        "nearest_incident",
        n,
        points,
        (
            points.double().contiguous(),
            triangles.double().contiguous(),
            near.contiguous(),
            incident.contiguous(),
            np.int32(n),
            np.int32(near.shape[1]),
            np.int32(incident.shape[1]),
            chosen,
            bary,
            depth,
        ),
    )
    return chosen, bary, depth


def incident_order_safe(
    points, triangles, near, incident, membership, known_order, *, compact=True
):
    """Prove that each row already has its original incident-triangle winner.

    A known order is sufficient. Otherwise certified membership plus a unique
    FP64 winning triangle is sufficient; exact ties between different triangle
    IDs require restoring the reference order. No geometry arrays are written.
    ``compact=False`` retains the original sparse-branch execution for debugging.
    """
    result = torch.empty(len(points), dtype=torch.bool, device=points.device)
    _launch(
        "incident_order_safe_compact" if compact else "incident_order_safe",
        len(points),
        points,
        (
            points.double().contiguous(),
            triangles.double().contiguous(),
            near.contiguous(),
            incident.contiguous(),
            np.int32(len(points)),
            np.int32(near.shape[1]),
            np.int32(incident.shape[1]),
            membership.contiguous(),
            known_order.contiguous(),
            result,
        ),
        items_per_thread=8 if compact else 1,
    )
    return result


def cavity_contains(points, triangles):
    """Same half-open +x ray parity, with conservative per-triangle box rejection."""
    result = torch.empty(len(points), dtype=torch.bool, device=points.device)
    if not len(triangles):
        return result.zero_()
    _launch(
        "cavity_contains",
        len(points),
        points,
        (
            points.double().contiguous(),
            triangles.double().contiguous(),
            np.int32(len(points)),
            np.int32(len(triangles)),
            result,
        ),
    )
    return result


def apply_classes(part, classes, ids):
    """Single read/write pass for cached anatomy; bounded block-local counting."""
    out = torch.empty_like(part, memory_format=torch.contiguous_format)
    counts = torch.zeros(len(ids), dtype=torch.int64, device=part.device)
    _launch(
        "apply_classes",
        part.numel(),
        part,
        (
            part.contiguous(),
            classes.contiguous(),
            ids.contiguous(),
            np.int64(part.numel()),
            np.int32(len(ids)),
            out,
            counts,
        ),
        threads=256,
        shared_mem=len(ids) * 4,
    )
    return out, counts


def closest_pairs(p, a, b, c):
    """Broadcasted closest-point barycentrics, without broadcast copies/temporaries."""
    inputs = (p, a, b, c)
    shape = torch.broadcast_shapes(*(x.shape for x in inputs))
    rows, cols = (1, 1) if len(shape) == 1 else ((1, shape[0]) if len(shape) == 2 else shape[:2])
    out = torch.empty(shape, dtype=p.dtype, device=p.device)
    strides = []
    for x in inputs:
        sizes = (1,) * (3 - x.ndim) + tuple(x.shape)
        step = (0,) * (3 - x.ndim) + x.stride()
        strides.extend(
            np.int64(0 if size == 1 else stride) for size, stride in zip(sizes, step, strict=True)
        )
    name = "closest_pairs_f32" if p.dtype == torch.float32 else "closest_pairs_f64"
    _launch(name, rows * cols, p, (*inputs, np.int64(rows * cols), np.int32(cols), *strides, out))
    return out


def pericardial_assignment(
    centres, triangles, positions, normals, cumulative, neighbours, bounds, ids, contact_tri=None
):
    """Assign per-voxel bands from the caller's unchanged conservative CSR candidates.

    No voxel-by-triangle arrays: the kernel scans each voxel's existing row and
    preserves the original pruning, closest-point order, tie rule and interpolation.
    Volume ownership/protection and count reporting remain in the painter.
    """
    block, start, count, flat = neighbours
    near, box = bounds
    out = torch.empty(len(centres), dtype=torch.int32, device=centres.device)
    on_contact = torch.empty(len(centres), dtype=torch.bool, device=centres.device)
    has_contact = contact_tri is not None
    if contact_tri is None:
        contact_tri = on_contact  # valid dummy pointer; has_contact prevents reads
    _launch(
        "pericardial_assignment",
        len(centres),
        centres,
        (
            centres.contiguous(),
            triangles.contiguous(),
            positions.contiguous(),
            normals.contiguous(),
            cumulative.contiguous(),
            block.contiguous(),
            start.contiguous(),
            count.contiguous(),
            flat.contiguous(),
            near.contiguous(),
            box.contiguous(),
            ids.contiguous(),
            np.int64(len(centres)),
            np.float32(1e-5),
            np.float32(1e-5**2),
            np.float32(1e-7),
            out,
            contact_tri.contiguous(),
            np.int32(has_contact),
            on_contact,
        ),
    )
    return out, on_contact


def block_triangle_candidates(centres, triangle_data, super_map, depth, block_radius, slack):
    """Exact existing block candidate pruning, with count/prefix/emission storage.

    Only the retained CSR list is allocated; temporary pair rows/floors and their
    concatenations are not constructed. The one host size read owns flat storage.
    """
    centroid, radius, tri_depth = triangle_data
    block_super, super_start, super_count, super_flat = super_map
    upper = torch.empty(len(centres), dtype=torch.float32, device=centres.device)
    count = torch.empty(len(centres), dtype=torch.int64, device=centres.device)
    common = (
        centres.contiguous(),
        centroid.contiguous(),
        radius.contiguous(),
        tri_depth.contiguous(),
        block_super.contiguous(),
        super_start.contiguous(),
        super_count.contiguous(),
        super_flat.contiguous(),
        np.int64(len(centres)),
        np.float32(depth),
        np.float32(block_radius),
        np.float32(slack),
    )
    _launch("block_candidate_counts", len(centres), centres, (*common, upper, count))
    start = count.cumsum(0) - count
    flat = torch.empty(int(count.sum()), dtype=torch.int64, device=centres.device)
    if len(flat):
        _launch("block_candidate_emit", len(centres), centres, (*common, upper, count, start, flat))
    return start, count, flat


def _grid_args(origin, spacing, shape):
    return (*[np.float64(v) for v in origin], np.float64(spacing), *[np.int32(v) for v in shape])


def mark_band_boxes(triangles, reach, origin, spacing, mask):
    """Mark every lattice cell touched by an expanded triangle bounding box."""
    _launch(
        "mark_triangle_band_boxes",
        len(triangles) * 64,
        triangles,
        (
            triangles.double().contiguous(),
            np.int32(len(triangles)),
            np.float64(reach),
            *_grid_args(origin, spacing, mask.shape),
            mask,
        ),
        threads=64,
    )


def band_candidates(points, mask, origin, spacing, bounds):
    """Query a conservative box lattice inside the original surface bounds."""
    result = torch.empty(len(points), dtype=torch.bool, device=points.device)
    name = (
        "query_triangle_band_boxes_f32"
        if points.dtype == torch.float32
        else "query_triangle_band_boxes_f64"
    )
    _launch(
        name,
        len(points),
        points,
        (
            points.contiguous(),
            np.int64(len(points)),
            mask,
            *_grid_args(origin, spacing, mask.shape),
            *[np.float64(v) for v in bounds.ravel()],
            result,
        ),
    )
    return result


def box_overlap(low, high, box_low, box_high):
    """Exact dense AABB predicate, without expanded coordinate temporaries."""
    result = torch.empty((len(low), len(box_low)), dtype=torch.bool, device=low.device)
    _launch(
        "box_overlap",
        result.numel(),
        low,
        (
            low.contiguous(),
            high.contiguous(),
            box_low.contiguous(),
            box_high.contiguous(),
            np.int64(len(low)),
            np.int64(len(box_low)),
            result,
        ),
    )
    return result
