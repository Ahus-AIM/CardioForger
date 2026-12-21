"""Exact FP64 cavity events and ordered painting, with bounded shared scratch.

Unsupported inputs return ``None``/``False`` before writing; ``volume`` retains
its original Torch path. Geometry eligibility is execution policy, not an
inclusion tolerance. The kernel preserves Torch's CPU-scalar reciprocal law.
"""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}
# Execution-size policy: small slabs keep the original path without ROI reductions.
ROI_SCRATCH_THRESHOLD = 64 * 1024**2


def _eligible(triangle):
    return (
        type(triangle) is torch.Tensor
        and triangle.is_cuda
        and triangle.dtype == torch.float64
        and triangle.layout == torch.strided
        and triangle.ndim == 3
        and triangle.shape[1:] == (3, 3)
        and not triangle.requires_grad
        and not triangle.is_conj()
        and not triangle.is_neg()
        and not triangle.is_inference()
        and not torch.is_inference_mode_enabled()
    )


def _supported(triangles, grid, budget):
    if not isinstance(budget, int) or budget <= 0 or not all(_eligible(t) for t in triangles):
        return False
    if len({t.device for t in triangles}) > 1:
        return False
    # These conservative bounds keep all floor-to-int64 conversions in range.
    # The original Torch path handles every geometry outside this policy.
    if not (
        1e-9 <= grid.spacing_m <= 1e6
        and all(1 <= n <= np.iinfo(np.int32).max for n in grid.shape)
        and math.prod(grid.shape) < 2**63
        and all(math.isfinite(v) and abs(v) <= 1e6 for v in grid.origin_m)
    ):
        return False
    maxima = [t.abs().amax() for t in triangles if t.numel()]
    if not maxima:
        return True
    largest = float(torch.stack(maxima).amax())  # one boundary for all four cavities
    return math.isfinite(largest) and largest <= 1e6


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("cavity_kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return _MODULES[index]


def _events(triangle, grid, count, column_offset, layout=None):
    import cupy

    index = triangle.device.index
    stream = torch.cuda.current_stream(index)
    triangle.record_stream(stream)
    triangle = triangle.contiguous()
    count.zero_()
    if not len(triangle) or not count.numel():
        return count
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        arguments = (
            cupy.from_dlpack(triangle),
            np.int64(len(triangle)),
            *(np.int32(v) for v in grid.shape),
            *(np.float64(v) for v in grid.origin_m),
            np.float64(grid.spacing_m),
            np.float64(1.0 / grid.spacing_m),
            *(np.float64(v) for v in column_offset),
        )
        if layout is not None:
            arguments += tuple(np.int32(v) for v in layout)
        arguments += (cupy.from_dlpack(count),)
        _module(index, cupy).get_function("events" if layout is None else "roi_events")(
            (min(len(triangle), 65535),),
            (128,),
            arguments,
        )
    return count


def try_counts(triangle, grid, budget, column_offset):
    """Raw int32 events, or ``None`` when the original Torch path is required."""
    if not _supported([triangle], grid, budget):
        return None
    count = torch.empty(grid.shape, dtype=torch.int32, device=triangle.device)
    return _events(triangle, grid, count, column_offset)


def try_parity(triangle, grid, budget, column_offset):
    """Boolean cavity volume, or ``None`` for the original Torch path."""
    import cupy

    count = try_counts(triangle, grid, budget, column_offset)
    if count is None:
        return None
    parity = torch.empty(grid.shape, dtype=torch.bool, device=count.device)
    index = count.device.index
    columns = grid.shape[1] * grid.shape[2]
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _module(index, cupy).get_function("prefix_parity")(
            (min((columns + 127) // 128, 65535),),
            (128,),
            (
                cupy.from_dlpack(count),
                np.int32(grid.shape[0]),
                np.int64(columns),
                cupy.from_dlpack(parity),
            ),
        )
    return parity


def _paint_layouts(cavities, grid):
    """Conservative global YZ rectangles, using the original index-range arithmetic.

    Rounded subtraction, multiplication by the positive spacing reciprocal and
    ceil/floor are monotone. Chamber extrema therefore enclose every original
    triangle rectangle. Keep global coordinates and full X to retain open-surface
    prefix tails. One batched host read supplies all four allocation bounds.
    """
    nonempty = [(i, t) for i, (_, t) in enumerate(cavities) if t.numel()]
    result = [(0, 0, 0, 0)] * len(cavities)
    if not nonempty:
        return result
    bounds = torch.stack(
        [torch.stack((t[..., 1:].amin((0, 1)), t[..., 1:].amax((0, 1)))) for _, t in nonempty]
    )
    origin = torch.tensor(grid.origin_m[1:], device=bounds.device, dtype=torch.float64)
    first = torch.ceil((bounds[:, 0] - origin) / grid.spacing_m - 0.5).long()
    last = torch.floor((bounds[:, 1] - origin) / grid.spacing_m - 0.5).long()
    first = torch.minimum(
        torch.maximum(first, torch.zeros_like(first)),
        torch.tensor(grid.shape[1:], device=bounds.device),
    )
    last = torch.minimum(
        torch.maximum(last, -torch.ones_like(last)),
        torch.tensor(grid.shape[1:], device=bounds.device) - 1,
    )
    host = torch.stack((first, last), dim=1).cpu().tolist()
    for (i, _), (lo, hi) in zip(nonempty, host, strict=True):
        result[i] = (lo[0], lo[1], max(hi[0] - lo[0] + 1, 0), max(hi[1] - lo[1] + 1, 0))
    return result


def _paint_roi(part, cavities, grid, column_offset):
    import cupy

    layouts = _paint_layouts(cavities, grid)
    sizes = [grid.shape[0] * ny * nz for _, _, ny, nz in layouts]
    count = torch.empty(max(sizes, default=0), dtype=torch.int32, device=part.device)
    index = part.device.index
    stream = torch.cuda.current_stream(index)
    part.record_stream(stream)
    for (label, triangle), layout, size in zip(cavities, layouts, sizes, strict=True):
        if not size:
            continue
        _, _, ny, nz = layout
        view = count[:size].view(grid.shape[0], ny, nz)
        _events(triangle, grid, view, column_offset, layout)
        columns = ny * nz
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(stream.cuda_stream),
        ):
            _module(index, cupy).get_function("roi_prefix_paint")(
                (min((columns + 127) // 128, 65535),),
                (128,),
                (
                    cupy.from_dlpack(view),
                    *(np.int32(v) for v in grid.shape),
                    *(np.int32(v) for v in layout),
                    np.int32(label),
                    cupy.from_dlpack(part),
                ),
            )
    return True


def try_paint(part, cavities, grid, budget, column_offset, *, scratch="auto"):
    """Paint in chamber order; false leaves ``part`` untouched for the Torch fallback.

    ``scratch="full"`` retains full-volume scratch; ``"roi"`` forces YZ-column
    scratch for debugging. ``"auto"`` uses ROI only for full buffers >=64 MiB,
    so small slabs avoid the additional bounds reductions and host boundary.
    Standalone raw-count and parity APIs always retain their full-volume output.
    """
    if scratch not in ("auto", "full", "roi"):
        raise ValueError("Cavity scratch must be auto, full or roi")
    if (
        part.dtype != torch.int32
        or not part.is_cuda
        or not part.is_contiguous()
        or part.is_inference()
        or tuple(part.shape) != tuple(grid.shape)
        or any(t.device != part.device for _, t in cavities)
        or not _supported([t for _, t in cavities], grid, budget)
    ):
        return False
    if scratch == "roi" or (
        scratch == "auto" and part.numel() * part.element_size() >= ROI_SCRATCH_THRESHOLD
    ):
        return _paint_roi(part, cavities, grid, column_offset)
    import cupy

    count = torch.empty(grid.shape, dtype=torch.int32, device=part.device)
    index = part.device.index
    stream = torch.cuda.current_stream(index)
    part.record_stream(stream)
    columns = grid.shape[1] * grid.shape[2]
    for label, triangle in cavities:
        _events(triangle, grid, count, column_offset)
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(stream.cuda_stream),
        ):
            _module(index, cupy).get_function("prefix_paint")(
                (min((columns + 127) // 128, 65535),),
                (128,),
                (
                    cupy.from_dlpack(count),
                    np.int32(grid.shape[0]),
                    np.int64(columns),
                    np.int32(label),
                    cupy.from_dlpack(part),
                ),
            )
    return True
