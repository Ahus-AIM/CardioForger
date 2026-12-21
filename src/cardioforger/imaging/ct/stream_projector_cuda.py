"""Streamed CUDA forward and transpose of a fixed categorical CT basis."""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.imaging.ct.projector import STEP_FRACTION

TEXTURE_FLAG = 128
MAX_COLUMNS = 42  # Three channels times the columns must fit one block's reduction threads.
# Two columns by sixteen rows per warp: 35% faster than 32-column warps on the
# default contract (fewer L2 sectors per sample); one or eight columns were not better.
WARP_COLS = 2


def _tiles(acquisition):
    """Blocks of 128 rays: four warps of WARP_COLS columns by 32 / WARP_COLS rows."""
    across = math.ceil(acquisition.detector_cols / (4 * WARP_COLS))
    return across * math.ceil(acquisition.detector_rows / (32 // WARP_COLS))


_MODULES = {}


def uniform_cells(owners):
    """Owner byte of each interior cell whose corners agree without texture, otherwise 255."""
    a = owners[:-1]
    b = owners[1:]
    same = a == b
    faces = same[:, :-1] & same[:, 1:] & (a[:, :-1] == a[:, 1:])
    same = faces[:, :, :-1] & faces[:, :, 1:] & (a[:, :-1, :-1] == a[:, :-1, 1:])
    cells = torch.full_like(owners, 255)
    keep = a[:, :-1, :-1]
    cells[:-1, :-1, :-1] = torch.where(same & (keep < TEXTURE_FLAG), keep, 255)
    return cells


def _plans(grid, acquisition, angles, device):
    extent = [n * grid.spacing_m for n in grid.shape]
    reach = math.sqrt(sum((v / 2) ** 2 for v in extent)) + grid.spacing_m
    step = STEP_FRACTION * grid.spacing_m
    iso, sid = acquisition.isocenter_m, acquisition.source_to_isocenter_m
    plans = []
    for angle in angles:
        c, s = math.cos(float(angle)), math.sin(float(angle))
        source = (iso[0] + sid * c, iso[1] + sid * s, iso[2])
        distance = math.sqrt(
            sum((grid.origin_m[i] + extent[i] / 2 - source[i]) ** 2 for i in range(3))
        )
        start = max(distance - reach, 0.0)
        plans.append((c, s, *source, start, math.ceil((distance + reach - start) / step)))
    return torch.tensor(plans, device=device, dtype=torch.float64), step


def _launch(
    name,
    owners,
    cells,
    textures,
    array,
    grid,
    acquisition,
    angles,
    slots,
    output,
    channels,
    *,
    materials,
):
    import cupy

    device = owners.device
    columns = materials + len(textures)
    if not 1 <= columns <= min(MAX_COLUMNS, TEXTURE_FLAG - 1):
        raise ValueError("Streamed CT basis supports at most 42 columns")
    plans, step = _plans(grid, acquisition, angles, device)
    key = (device.index, channels, columns)
    stream = torch.cuda.current_stream(device)
    tensors = (owners, cells, textures, array, plans, slots, output)
    for tensor in tensors:
        tensor.record_stream(stream)
    with cupy.cuda.Device(device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        if key not in _MODULES:
            _MODULES[key] = cupy.RawModule(
                code=f"#define CHANNELS {channels}\n#define LUT_ENTRIES {channels * columns}\n"
                f"#define WARP_COLS {WARP_COLS}\n"
                f"#define LENGTH_COLUMNS {columns}\n"
                + Path(__file__).with_name("stream_projector_kernels.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
        _MODULES[key].get_function(name)(
            (_tiles(acquisition), len(angles)),
            (128,),
            (
                *[cupy.from_dlpack(tensor) for tensor in tensors],
                *[
                    np.int32(v)
                    for v in (
                        *grid.shape,
                        acquisition.detector_rows,
                        acquisition.detector_cols,
                        materials,
                        len(textures),
                    )
                ],
                *[
                    np.float64(v)
                    for v in (
                        *grid.origin_m,
                        grid.spacing_m,
                        acquisition.source_to_detector_m,
                        *acquisition.detector_pitch_m,
                        step,
                    )
                ],
            ),
        )


def forward(
    owners, cells, textures, coefficients, grid, acquisition, angles, slots, output, *, materials
):
    """Write channel integrals of each view into ``output[slots]`` (slots, channels, rows, cols)."""
    table = coefficients.float().t().contiguous()  # (columns, channels)
    _launch(
        "stream_forward",
        owners,
        cells,
        textures,
        table,
        grid,
        acquisition,
        angles,
        slots,
        output,
        output.shape[1],
        materials=materials,
    )


def adjoint(owners, cells, textures, cotangent, grid, acquisition, angles, slots, *, materials):
    """Transpose (slots, channels, rows, cols) FP32 cotangents to (channels, columns) FP64."""
    channels, columns = cotangent.shape[1], materials + len(textures)
    blocks = _tiles(acquisition)
    output = torch.empty(
        len(angles) * blocks * channels * columns, dtype=torch.float64, device=owners.device
    )
    _launch(
        "stream_adjoint",
        owners,
        cells,
        textures,
        cotangent,
        grid,
        acquisition,
        angles,
        slots,
        output,
        channels,
        materials=materials,
    )
    return output.reshape(-1, channels, columns).sum(0)


def _spectral_function(name, device, channels, bins):
    import cupy

    key = ("spectral", device.index, channels, bins)
    if key not in _MODULES:
        with cupy.cuda.Device(device.index):
            _MODULES[key] = cupy.RawModule(
                code=f"#define CHANNELS {channels}\n#define BINS {bins}\n"
                + Path(__file__).with_name("stream_spectral_kernels.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
    return _MODULES[key].get_function(name)


def _spectral_launch(name, device, channels, bins, pixels, tensors, sizes):
    import cupy

    stream = torch.cuda.current_stream(device)
    for tensor in tensors:
        tensor.record_stream(stream)
    function = _spectral_function(name, device, channels, bins)
    with cupy.cuda.Device(device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
        function(
            (math.ceil(pixels / 256),),
            (256,),
            (*[cupy.from_dlpack(tensor) for tensor in tensors], *[np.int32(v) for v in sizes]),
        )


def spectral_counts(integrals, ratios, log_weights, air, samples):
    """View-mean primary counts (views, rows, cols) FP64 of (slots, channels, rows, cols)."""
    slots, channels, rows, cols = integrals.shape
    pixels, views = rows * cols, slots // samples
    counts = torch.empty(views, rows, cols, dtype=torch.float64, device=integrals.device)
    _spectral_launch(
        "spectral_counts",
        integrals.device,
        channels,
        ratios.shape[1],
        pixels,
        (integrals, ratios, log_weights, air, counts),
        (views, samples, pixels),
    )
    return counts


def spectral_backward(integrals, gradient, ratios, log_weights, air, samples, cotangent):
    """Write integral cotangents; return FP64 log-weight (bins, rows, cols) and ratio
    (channels, bins) gradients of ``sum(gradient * spectral_counts(...))``."""
    slots, channels, rows, cols = integrals.shape
    bins, pixels = ratios.shape[1], rows * cols
    logw_gradient = torch.empty(bins, rows, cols, dtype=torch.float64, device=integrals.device)
    partials = torch.empty(
        math.ceil(pixels / 256), channels * bins, dtype=torch.float64, device=integrals.device
    )
    _spectral_launch(
        "spectral_backward",
        integrals.device,
        channels,
        bins,
        pixels,
        (integrals, gradient, ratios, log_weights, air, cotangent, logw_gradient, partials),
        (slots // samples, samples, pixels),
    )
    return logw_gradient, partials.sum(0).reshape(channels, bins)
