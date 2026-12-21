"""FP32/FP64 separable Gaussian with input and analytic width VJPs on CUDA.

The radius is supplied by the unchanged ceil(3*sigma/pitch) policy. Derivatives
apply within that fixed integer support. The normalized derivative is
``dk_i/ds = k_i * (x_i**2 - sum(k*x**2)) / s**3``. The equivalent scaled form
below avoids zero-times-infinity at the zero-width identity limit.
"""

import math
from pathlib import Path

import numpy as np
import torch
from torch.autograd.function import once_differentiable

_MODULES = {}
MAX_RADIUS = 80  # Vertical tile uses at most 43 KiB of shared memory.


def _module(index, dtype, cupy):
    key = index, dtype
    if key not in _MODULES:
        _MODULES[key] = cupy.RawModule(
            code=Path(__file__).with_name("gaussian_kernels.cu").read_text(),
            options=(
                "--std=c++17",
                "--fmad=false",
                f"-DCT_GAUSSIAN_FP32={int(dtype == torch.float32)}",
            ),
        )
    return _MODULES[key]


def _pass(data, kernel, derivative, axis, padding):
    import cupy

    data = data.detach().contiguous()
    rows, cols = data.shape[-2:]
    batches = data.numel() // (rows * cols)
    radius = (kernel.numel() - 1) // 2
    result = torch.empty_like(data)
    slope = torch.empty_like(data) if derivative is not None else None
    if data.numel() == 0:
        return result, slope
    index = data.device.index
    stream = torch.cuda.current_stream(index)
    arrays = (data, kernel, kernel if derivative is None else derivative, result)
    for array in arrays:
        array.record_stream(stream)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        arguments = (
            *(cupy.from_dlpack(value) for value in arrays),
            cupy.from_dlpack(result if slope is None else slope),
            *(np.int32(v) for v in (rows, cols, radius, padding == "replicate")),
        )
        if axis == -1:
            name, block, grid, shared = (
                "gaussian_x",
                (128,),
                ((cols + 127) // 128, batches * rows),
                (128 + 2 * radius) * data.element_size(),
            )
        else:
            name, block, grid, shared = (
                "gaussian_y",
                (32, 8),
                ((cols + 31) // 32, (rows + 7) // 8, batches),
                (8 + 2 * radius) * 32 * data.element_size(),
            )
        if slope is not None:
            name += "_slope"
        _module(index, data.dtype, cupy).get_function(name)(
            grid, block, arguments, shared_mem=shared
        )
    return result, slope


def _transpose(gradient, kernel, axis, padding):
    result, _ = _pass(gradient, kernel, None, axis, "constant")
    if padding == "constant" or not gradient.numel():
        return result
    import cupy

    data = gradient.detach().contiguous()
    prefix, suffix = kernel.cumsum(0), kernel.flip(0).cumsum(0).flip(0)
    rows, cols = data.shape[-2:]
    batches = data.numel() // (rows * cols)
    index = data.device.index
    stream = torch.cuda.current_stream(index)
    for value in (data, prefix, suffix, result):
        value.record_stream(stream)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        arguments = (
            *(cupy.from_dlpack(v) for v in (data, prefix, suffix, result)),
            *(np.int32(v) for v in (batches, rows, cols, (kernel.numel() - 1) // 2, axis == -2)),
        )
        lines = batches * (rows if axis == -1 else cols)
        _module(index, data.dtype, cupy).get_function("gaussian_replicate_edges")(
            (min((lines + 127) // 128, 65535),), (128,), arguments
        )
    return result


class _GaussianAxis(torch.autograd.Function):
    @staticmethod
    def forward(ctx, image, sigma, radius, axis, padding, table_cache, table_key, table_source):
        # Tiny coefficient tables and the final width reduction stay FP64;
        # image storage, convolution and input adjoints use the selected dtype.
        key = (
            (
                table_key,
                ctx.needs_input_grad[1],
                torch.cuda.current_stream(image.device).cuda_stream,
            )
            if table_cache is not None
            else None
        )
        if table_cache is not None and key in table_cache:
            _, kernel, derivative = table_cache[key]
        else:
            x = torch.arange(-radius, radius + 1, dtype=sigma.dtype, device=image.device)
            safe = sigma.clamp(min=math.sqrt(torch.finfo(sigma.dtype).tiny))
            relative_square = (x / safe).square()
            kernel = torch.exp(-0.5 * relative_square)
            kernel = kernel / kernel.sum()
            derivative = None
            if ctx.needs_input_grad[1]:
                weighted = kernel * torch.where(kernel != 0, relative_square, 0)
                derivative = (weighted - kernel * weighted.sum()) / safe
            kernel = kernel.to(image.dtype)
            derivative = derivative.to(image.dtype) if derivative is not None else None
            if table_cache is not None:
                # Only detached coefficient tables are shared. Every pass still
                # gets its own live sigma input and analytic VJP. Retain the
                # source identity against Python id reuse during the scope.
                table_cache[key] = (table_source, kernel, derivative)
        result, slope = _pass(image, kernel, derivative, axis, padding)
        ctx.save_for_backward(kernel if ctx.needs_input_grad[0] else None, slope)
        ctx.axis, ctx.padding = axis, padding
        return result

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        kernel, slope = ctx.saved_tensors
        image_gradient = (
            _transpose(gradient, kernel, ctx.axis, ctx.padding) if kernel is not None else None
        )
        sigma_gradient = (gradient.double() * slope.double()).sum() if slope is not None else None
        return image_gradient, sigma_gradient, None, None, None, None, None, None


def gaussian_axis(
    image, sigma, radius, axis, padding, *, table_cache=None, table_key=None, table_source=None
):
    """Native first-order CUDA pass; explicit Torch reference lives in effects."""
    if not image.is_cuda or image.dtype not in (torch.float32, torch.float64) or image.ndim < 2:
        raise ValueError("Native CT Gaussian needs a CUDA float32/float64 image or image batch")
    if type(image) is not torch.Tensor or image.layout != torch.strided:
        raise ValueError("Native CT Gaussian needs a strided Torch tensor")
    if image.is_conj() or image.is_neg():
        raise ValueError("Native CT Gaussian needs resolved tensor view bits")
    if not 1 <= radius <= MAX_RADIUS or axis not in (-1, -2):
        raise ValueError("Native CT Gaussian radius/axis outside supported tile domain")
    if padding not in ("constant", "replicate"):
        raise ValueError("Native CT Gaussian needs zero or replicate padding")
    if not all(image.shape[-2:]):
        raise ValueError("Native CT Gaussian needs nonempty spatial dimensions")
    if image.numel() // image.shape[-1] > 65535:
        raise ValueError("Native CT Gaussian batch exceeds launch grid domain")
    with torch.cuda.device(image.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("Native CT Gaussian does not support CUDA graph capture")
    sigma = torch.as_tensor(sigma, dtype=torch.float64, device=image.device).reshape(())
    return _GaussianAxis.apply(
        image, sigma, radius, axis, padding, table_cache, table_key, table_source
    )
