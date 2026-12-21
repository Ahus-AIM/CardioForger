"""CUDA execution primitives for raster volumes, independent of geometry policy."""

from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging.kernel_args import launch_arguments

_MODULES = {}


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("volume_kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return _MODULES[index]


def cavity_prefix(count):
    """Odd crossing parity along x without materialising integer prefix volumes."""
    import cupy

    if (
        not count.is_cuda
        or count.ndim != 3
        or count.dtype != torch.int32
        or not count.is_contiguous()
    ):
        raise ValueError("cavity prefix needs contiguous CUDA int32 (nx,ny,nz) counts")
    nx, ny, nz = count.shape
    result = torch.empty(count.shape, dtype=torch.bool, device=count.device)
    columns = ny * nz
    if not result.numel():
        return result
    index = count.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        threads = 128 if columns >= 16384 else 32
        _module(index, cupy).get_function("cavity_prefix")(
            (min((columns + threads - 1) // threads, 65535),),
            (threads,),
            (cupy.from_dlpack(count), np.int32(nx), np.int64(columns), cupy.from_dlpack(result)),
        )
    return result


def convert_proxy_labels(part, proxy, bands, spacing_m, offset):
    """Convert label interiors using the immutable joint proxy occupancy mask.

    Only voxels carrying a requested label inspect their Boolean neighborhood. This is
    exactly the box erosion used by the Torch reference, including the outside-grid rule,
    without full-volume float padding, max-pool or per-label intermediate masks.
    ``part`` is owned by the rasterizer and is updated in place; ``proxy`` stays unchanged.
    """
    import cupy

    if (
        not part.is_cuda
        or part.ndim != 3
        or part.dtype != torch.int32
        or not part.is_contiguous()
        or proxy.device != part.device
        or proxy.shape != part.shape
        or proxy.dtype != torch.bool
        or not proxy.is_contiguous()
    ):
        raise ValueError(
            "proxy conversion needs contiguous CUDA int32 labels and Boolean occupancy"
        )
    if not bands or not part.numel():
        return
    table = torch.tensor(
        [(int(label), int(np.ceil(band / spacing_m))) for label, band in bands],
        dtype=torch.int32,
        device=part.device,
    )
    index = part.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _module(index, cupy).get_function("convert_proxy_labels")(
            (min((part.numel() + 255) // 256, 65535),),
            (256,),
            (
                cupy.from_dlpack(proxy),
                cupy.from_dlpack(part),
                cupy.from_dlpack(table),
                np.int32(len(bands)),
                *(np.int32(n) for n in part.shape),
                np.int32(offset),
            ),
        )


def tet_relative(first, corner, box, spacing):
    """Original (element, box, 3) float32 relative coordinates without index/centre arrays."""
    import cupy

    per = int(np.prod(box))
    relative = torch.empty((len(first), per, 3), dtype=torch.float32, device=first.device)
    n = len(first) * per
    if not n:
        return relative
    index = first.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        convert = launch_arguments(cupy)
        _module(index, cupy).get_function("tet_relative")(
            (min((n + 127) // 128, 65535),),
            (128,),
            (
                convert(first),
                convert(corner),
                np.int64(n),
                np.int32(box[1]),
                np.int32(box[2]),
                np.int64(per),
                np.float64(spacing),
                convert(relative),
            ),
        )
    return relative


def tet_scatter(
    part,
    first,
    last,
    bary,
    lam0,
    labels,
    box,
    tolerance,
    tracked=None,
    elements=None,
    *,
    bitmask=None,
    hit_count=None,
):
    """Scatter the original Torch barycentric decisions; optionally keep sparse element hits."""
    import cupy

    per = int(np.prod(box))
    n = len(first) * per
    track = tracked is not None
    batched = bitmask is not None
    hit = torch.empty(n, dtype=torch.int64, device=part.device) if track and not batched else None
    index = part.device.index
    if index is None:
        index = torch.cuda.current_device()
    if n:
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            convert = launch_arguments(cupy)
            args = (
                *(convert(v) for v in (first, last, bary, lam0, labels)),
                convert(tracked) if track else np.uint64(0),
                np.int64(n),
                np.int64(per),
                *(np.int64(v) for v in bary.stride()),
                np.int32(box[1]),
                np.int32(box[2]),
                np.int32(part.shape[1]),
                np.int32(part.shape[2]),
                np.float32(tolerance),
                convert(part),
            )
            outputs = (
                (convert(bitmask), convert(hit_count))
                if batched
                else (convert(hit) if track else np.uint64(0),)
            )
            _module(index, cupy).get_function("tet_scatter_bits" if batched else "tet_scatter")(
                (min((n + 127) // 128, 65535),),
                (128,),
                (*args, *outputs),
            )
    if not track or batched:
        return None
    at = torch.nonzero(hit >= 0).flatten()
    return hit[at], elements[torch.div(at, per, rounding_mode="floor")]
