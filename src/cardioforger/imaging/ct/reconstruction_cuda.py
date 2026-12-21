"""Direct FDK interpolation, independent of acquisition and filtering policy.

Geometry is prepared once per (x,y) column. No normalized coordinate, sampled
value or weighted value volume is materialized for each projection.
"""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("reconstruction_kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
    return _MODULES[index]


def backproject(filtered, axes, acquisition, cosine, sine, result, *, correction=None):
    """Add one filtered projection to an owned contiguous reconstruction.

    ``axes`` are float64 coordinates relative to the acquisition isocenter. The filtered FFT real
    view may be strided; its actual element strides are used. Algebraically canceling the
    grid-sampler normalization keeps the same bilinear detector samples and zero padding. An
    optional FP32 correction volume selects compensated FP32 interpolation/accumulation; otherwise
    the original float64 interpolation and sum are retained for a float64 result. A float32 result
    without correction selects the naive FP32 path.
    """
    import cupy

    if not result.numel():
        return
    x, y = axes[0][:, None], axes[1][None, :]
    sid = acquisition.source_to_isocenter_m
    sdd = acquisition.source_to_detector_m
    pu, pv = acquisition.detector_pitch_m
    depth = sid - (x * cosine + y * sine)
    pixel_x = (-x * sine + y * cosine) * sdd / depth / pu + (acquisition.detector_cols - 1) / 2
    vscale = (sdd / depth) / pv
    weight = (sid / depth) ** 2
    fast = result.dtype == torch.float32 and correction is None
    if correction is not None or fast:
        filtered = filtered.float().contiguous()
        weight = weight.float()
    if fast:
        pixel_x, vscale = pixel_x.float(), vscale.float()
    index = result.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        arguments = (
            *(cupy.from_dlpack(v) for v in (filtered, pixel_x, vscale, weight, axes[2])),
            *(np.int32(v) for v in result.shape),
            np.int32(acquisition.detector_rows),
            np.int32(acquisition.detector_cols),
        )
        if fast:
            # The artifact's compensate=false branch never reads this alias.
            # Keep its exact kernel body without allocating a correction volume.
            arguments += (cupy.from_dlpack(result), cupy.from_dlpack(result), np.int32(0))
            name = "fdk_fp32"
        else:
            arguments += (*(np.int64(v) for v in filtered.stride()), cupy.from_dlpack(result))
            if correction is not None:
                arguments += (cupy.from_dlpack(correction),)
            name = "fdk_prepared" if correction is None else "fdk_compensated"
        _module(index, cupy).get_function(name)(
            (min((result.numel() + 127) // 128, 65535),),
            (128,),
            arguments,
        )


def finish(result, angle, factor):
    """Apply the original two rounded multiplications without volume temporaries."""
    import cupy

    mixed = result.dtype == torch.float32
    output = result if mixed else torch.empty_like(result, dtype=torch.float32)
    if not result.numel():
        return output
    index = result.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        arrays = (cupy.from_dlpack(result),)
        if not mixed:
            arrays += (cupy.from_dlpack(output),)
        scalar = np.float32 if mixed else np.float64
        arguments = (*arrays, np.int64(result.numel()), scalar(angle), scalar(factor))
        _module(index, cupy).get_function("scale_fdk_float" if mixed else "scale_fdk_double")(
            (min((result.numel() + 255) // 256, 65535),), (256,), arguments
        )
    return output


def backproject_transpose(gradient, axes, acquisition, cosine, sine, *, precision):
    """Matched bilinear detector splat, distinct from the ray projector."""
    import cupy

    x, y = axes[0][:, None], axes[1][None, :]
    sid, sdd = acquisition.source_to_isocenter_m, acquisition.source_to_detector_m
    pu, pv = acquisition.detector_pitch_m
    depth = sid - (x * cosine + y * sine)
    pixel_x = (-x * sine + y * cosine) * sdd / depth / pu + (acquisition.detector_cols - 1) / 2
    vscale = (sdd / depth) / pv
    weight = (sid / depth) ** 2
    if precision != "float64":
        weight = weight.float()
    if precision == "float32":
        pixel_x, vscale = pixel_x.float(), vscale.float()
    data = gradient.contiguous()
    result = torch.zeros(
        (acquisition.detector_rows, acquisition.detector_cols),
        dtype=gradient.dtype,
        device=gradient.device,
    )
    index = gradient.device.index
    if index is None:
        index = torch.cuda.current_device()
    stream = torch.cuda.current_stream(index)
    data.record_stream(stream)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        arrays = (data, pixel_x, vscale, weight, axes[2], result)
        arguments = (
            *(cupy.from_dlpack(value) for value in arrays),
            *(np.int32(v) for v in gradient.shape),
            np.int32(acquisition.detector_rows),
            np.int32(acquisition.detector_cols),
        )
        _module(index, cupy).get_function("fdk_transpose_" + precision)(
            (min((gradient.numel() + 127) // 128, 65535),), (128,), arguments
        )
    return result


def view_batches(acquisition, grid, selected, device):
    """Prepare selected view directions once, with bounded filter/geometry workspace."""
    rows, cols = acquisition.detector_rows, acquisition.detector_cols
    padded = 1 << (2 * cols - 1).bit_length()
    workspace = 64 * rows * padded + 128 * grid.shape[0] * grid.shape[1]
    batch = max(1, min(16, (64 << 20) // workspace))
    indices = [i for i, keep in enumerate(selected.tolist()) if keep]
    if not indices:
        return
    views = torch.tensor(indices, device=device)
    directions = [
        (math.cos(acquisition.angles_rad[i]), math.sin(acquisition.angles_rad[i])) for i in indices
    ]
    angles = torch.tensor(directions, device=device, dtype=torch.float64)
    yield from zip(views.split(batch), angles.split(batch), strict=True)


def _batch_geometry(axes, acquisition, directions, precision):
    x, y, z = axes
    shape = (len(directions), len(x), len(y))
    coord_dtype = torch.float32 if precision == "float32" else torch.float64
    value_dtype = torch.float64 if precision == "float64" else torch.float32
    pixel_x = torch.empty(shape, dtype=coord_dtype, device=x.device)
    scale = torch.empty_like(pixel_x)
    weight = torch.empty(shape, dtype=value_dtype, device=x.device)
    columns = pixel_x.numel()
    if columns:
        _launch_batch(
            "fdk_geometry_" + precision,
            x.device,
            (min((columns + 127) // 128, 65535),),
            (x, y, directions, pixel_x, scale, weight),
            (
                *(np.int32(v) for v in shape),
                np.float64(acquisition.source_to_isocenter_m),
                np.float64(acquisition.source_to_detector_m),
                *(np.float64(v) for v in acquisition.detector_pitch_m),
                np.float64((acquisition.detector_cols - 1) / 2),
            ),
        )
    return pixel_x, scale, weight, z


def _launch_batch(name, device, batch_grid, arrays, scalars):
    import cupy

    index = device.index
    stream = torch.cuda.current_stream(index)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _module(index, cupy).get_function(name)(
            batch_grid, (128,), (*(cupy.from_dlpack(v) for v in arrays), *scalars)
        )


def backproject_batch(filtered, axes, acquisition, directions, result, precision, correction):
    """Apply a selected tile in acquisition order with the existing rounding policy."""
    geometry = _batch_geometry(axes, acquisition, directions, precision)
    work = filtered.contiguous() if precision == "float64" else filtered.float().contiguous()
    arrays = (work, *geometry, result, result if correction is None else correction)
    blocks = min((result.numel() + 127) // 128, 65535)
    if blocks:
        _launch_batch(
            "fdk_batch_" + precision,
            result.device,
            (blocks,),
            arrays,
            tuple(np.int32(v) for v in (*result.shape, *work.shape)),
        )


def backproject_transpose_batch(gradient, axes, acquisition, directions, precision):
    """Splat into independent views in one launch, sharing input voxel gradients."""
    geometry = _batch_geometry(axes, acquisition, directions, precision)
    rows, cols = acquisition.detector_rows, acquisition.detector_cols
    result = gradient.new_zeros(len(directions), rows, cols)
    blocks = min((gradient.numel() + 127) // 128, 65535)
    if blocks:
        _launch_batch(
            "fdk_transpose_batch_" + precision,
            gradient.device,
            (blocks, len(directions)),
            (gradient.contiguous(), *geometry, result),
            tuple(np.int32(v) for v in (*gradient.shape, rows, cols)),
        )
    return result
