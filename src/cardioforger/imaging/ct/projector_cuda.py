"""Bounded CUDA Joseph projector and its matched discrete volume transpose.

Only acquisition/grid metadata is retained for backward. Native kernels consume
Torch storage on the current stream; no ray sample grids survive the forward.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_MODULES = {}


def check_atomic_backward():
    """Honor Torch's deterministic policy for the CUDA atomic splat adjoints."""
    if torch.are_deterministic_algorithms_enabled():
        message = "Native CT CUDA atomic backward is nondeterministic"
        if torch.is_deterministic_algorithms_warn_only_enabled():
            warnings.warn(message, RuntimeWarning, stacklevel=2)
        else:
            raise RuntimeError(message)


def _launch(volume, grid, acquisition, angle, sample_grid, z_range_m, *, adjoint=False):
    import cupy

    from cardioforger.imaging.ct.projector import STEP_FRACTION

    sample_grid = grid if sample_grid is None else sample_grid
    c, s = math.cos(angle), math.sin(angle)
    iso = acquisition.isocenter_m
    sid, sdd = acquisition.source_to_isocenter_m, acquisition.source_to_detector_m
    source = (iso[0] + sid * c, iso[1] + sid * s, iso[2])
    extent = [n * sample_grid.spacing_m for n in sample_grid.shape]
    reach = math.sqrt(sum((v / 2) ** 2 for v in extent)) + sample_grid.spacing_m
    distance = math.sqrt(
        sum((sample_grid.origin_m[i] + extent[i] / 2 - source[i]) ** 2 for i in range(3))
    )
    start = max(distance - reach, 0.0)
    step = STEP_FRACTION * sample_grid.spacing_m
    steps = math.ceil((distance + reach - start) / step)
    rows, cols = acquisition.detector_rows, acquisition.detector_cols
    channels = volume.shape[0] if adjoint or volume.ndim == 4 else 1
    output = torch.zeros(
        (channels, *grid.shape) if adjoint else (channels, rows, cols),
        dtype=torch.float32 if adjoint else torch.float64,
        device=volume.device,
    )
    data = volume.detach().contiguous() if adjoint else volume.detach().float().contiguous()
    bounds = z_range_m or (None, None)
    lower = -math.inf if bounds[0] is None else bounds[0]
    upper = math.inf if bounds[1] is None else bounds[1]
    index = volume.device.index
    if index is None:
        index = torch.cuda.current_device()
    stream = torch.cuda.current_stream(index)
    data.record_stream(stream)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        if index not in _MODULES:
            _MODULES[index] = cupy.RawModule(
                code=Path(__file__).with_name("projector_kernels.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
        arguments = (
            cupy.from_dlpack(data),
            cupy.from_dlpack(output),
            *(np.int32(v) for v in (*grid.shape, rows, cols, channels, steps)),
            *(
                np.float64(v)
                for v in (
                    *grid.origin_m,
                    grid.spacing_m,
                    *source,
                    c,
                    s,
                    sdd,
                    *acquisition.detector_pitch_m,
                    start,
                    step,
                    lower,
                    upper,
                )
            ),
            np.int32(z_range_m is not None),
        )
        if not adjoint:
            from . import projector_texture

            if projector_texture.launch(volume, data, output, arguments, stream):
                return output
        if adjoint:
            kernel, blocks = "joseph_adjoint", channels * rows * cols
        elif 1 <= channels <= 3:
            kernel, blocks = "joseph_forward_material_tile", (rows * cols + 3) // 4
        else:
            kernel, blocks = "joseph_forward", channels * rows * cols
        _MODULES[index].get_function(kernel)(
            (blocks,),
            (128,),
            arguments,
        )
    return output


class _Project(torch.autograd.Function):
    @staticmethod
    def forward(ctx, volume, grid, acquisition, angle, sample_grid, z_range_m):
        ctx.operator_data = (grid, acquisition, angle, sample_grid, z_range_m)
        ctx.stacked, ctx.dtype = volume.ndim == 4, volume.dtype
        result = _launch(volume, *ctx.operator_data)
        return result if ctx.stacked else result[0]

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        check_atomic_backward()
        values = gradient if ctx.stacked else gradient[None]
        result = _launch(values.double(), *ctx.operator_data, adjoint=True).to(ctx.dtype)
        return (result if ctx.stacked else result[0]), None, None, None, None, None


def project(volume, grid, acquisition, angle, sample_grid=None, z_range_m=None):
    """CUDA implementation with fixed geometry and first-order volume gradients."""
    if not volume.is_cuda:
        raise ValueError("fused CT projection requires CUDA")
    if type(volume) is not torch.Tensor or volume.layout != torch.strided:
        raise ValueError("fused CT projection requires a native strided Torch tensor")
    if volume.is_conj() or volume.is_neg():
        raise ValueError("fused CT projection requires resolved tensor view bits")
    if volume.dtype not in (torch.float32, torch.float64) or volume.ndim not in (3, 4):
        raise ValueError("fused CT projection requires a float32/float64 volume or channel stack")
    if tuple(volume.shape[-3:]) != tuple(grid.shape):
        raise ValueError("fused CT projection volume shape must match its grid")
    grid.require_axis_aligned("The CT projector")
    (grid if sample_grid is None else sample_grid).require_axis_aligned("The CT projector")
    with torch.cuda.device(volume.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("fused CT projection does not support CUDA graph capture")
    return _Project.apply(volume, grid, acquisition, angle, sample_grid, z_range_m)
