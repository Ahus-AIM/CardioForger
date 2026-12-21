"""Ordered finite causal CUDA echoes with the ordinary Torch graph as oracle."""

from pathlib import Path

import torch

from .echo_vjp import ordered_echo_vjp

_MODULES = {}


def _forward(source, gains, step):
    import cupy
    import numpy as np

    output = torch.empty_like(source)
    index = source.device.index or 0
    if index not in _MODULES:
        _MODULES[index] = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _MODULES[index].get_function("echo_train")(
            (min((source.numel() + 255) // 256, 65535),),
            (256,),
            (
                cupy.from_dlpack(source.detach()),
                cupy.from_dlpack(output),
                cupy.from_dlpack(gains.detach()),
                np.int64(source.numel()),
                np.int32(source.shape[-1]),
                np.int32(step),
                np.int32(len(gains)),
            ),
        )
    return output


class _EchoTrain(torch.autograd.Function):
    @staticmethod
    def forward(ctx, source, gains, step):
        ctx.step = step
        ctx.save_for_backward(source if gains.requires_grad else source.new_empty(0), gains)
        return _forward(source, gains, step)

    @staticmethod
    def backward(ctx, gradient):
        source, gains = ctx.saved_tensors
        source_gradient = gains_gradient = None
        if ctx.needs_input_grad[0]:
            gradient = gradient.contiguous()
            source_gradient = torch.empty_like(gradient)
            transpose_gains = gains if torch.is_grad_enabled() else gains.detach()
            if not ordered_echo_vjp(gradient, source_gradient, transpose_gains, ctx.step):
                source_gradient = gradient.clone()
                for echo, gain in enumerate(gains.unbind(), 1):
                    offset = echo * ctx.step
                    if offset >= gradient.shape[-1]:
                        break
                    source_gradient[..., :-offset] += gain * gradient[..., offset:]
        if ctx.needs_input_grad[1]:
            values = []
            for echo in range(1, len(gains) + 1):
                offset = echo * ctx.step
                values.append(
                    (gradient[..., offset:] * source[..., :-offset]).sum()
                    if offset < gradient.shape[-1]
                    else gradient.new_zeros(())
                )
            gains_gradient = torch.stack(values)
        return source_gradient, gains_gradient, None


def finite_echo_train(source, config, strength, step):
    """Return None for unsupported layouts/dtypes; never detach fitted controls.

    Coefficients use the original scalar expression and wrapped FP32 conversion.
    Every sample adds echoes in the original order, with separate multiply/add
    rounding and no circular extension. Higher-order AD uses the Torch oracle.
    """
    if (
        not source.is_cuda
        or source.dtype != torch.float32
        or not source.is_contiguous()
        or source.numel() == 0
        or source.shape[-1] > 2**31 - 1
        or not 1 <= step <= (2**31 - 1) // 8
        or torch.autograd.forward_ad.unpack_dual(source).tangent is not None
    ):
        return None
    values = [strength * (1 - config.decay) * config.decay**echo for echo in range(config.echoes)]
    if any(isinstance(value, torch.Tensor) and value.ndim != 0 for value in values):
        return None
    gains = torch.stack(
        [
            value.to(device=source.device, dtype=source.dtype)
            if isinstance(value, torch.Tensor)
            else source.new_tensor(value)
            for value in values
        ]
    )
    if any(
        torch.autograd.forward_ad.unpack_dual(value).tangent is not None
        for value in values
        if isinstance(value, torch.Tensor)
    ):
        return None
    return _EchoTrain.apply(source, gains, step)
