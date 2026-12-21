"""Fused fixed three-tap complex receiver equalization and its matched VJP."""

from functools import cache

import numpy as np
import torch


def eligible(values, control):
    """Native eager tensors only; transformations retain the Torch operator."""
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    return (
        type(values) is torch.Tensor
        and type(control) is torch.Tensor
        and values.is_cuda
        and values.dtype == torch.complex64
        and values.layout == torch.strided
        and control.layout == torch.strided
        and control.device == values.device
        and control.dtype == torch.float32
        and control.numel() == 1
        and _get_current_dispatch_mode() is None
        and not torch._C._is_torch_function_mode_enabled()
        and not torch._C._are_functorch_transforms_active()
        and not torch.compiler.is_compiling()
    )


@cache
def _kernel(device):
    import cupy

    with cupy.cuda.Device(device):
        return cupy.RawKernel(
            r"""
extern "C" __global__ void fir(const float2* x,const float* t,float2* y,
 long n,long stride,long size,int delta){
 long i=(long)blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 long j=(i/stride)%size;float2 a=x[i];
 float2 l=j?x[i-stride]:make_float2(0,0);
 float2 r=j+1<size?x[i+stride]:make_float2(0,0);
 float u=l.x*.25f+a.x*.5f+r.x*.25f-a.x;
 float v=l.y*.25f+a.y*.5f+r.y*.25f-a.y;
 y[i]=delta?make_float2(u,v):make_float2(a.x+t[0]*u,a.y+t[0]*v);
}""",
            "fir",
            options=("--fmad=false",),
        )


def _launch(x, control, axis, *, delta=False):
    import cupy

    x = x.resolve_conj().resolve_neg().contiguous()
    control = control.resolve_conj().resolve_neg().contiguous()
    output = torch.empty_like(x)
    if not x.numel():
        return output
    stride = int(np.prod(x.shape[axis + 1 :]))
    device = x.device.index
    stream = torch.cuda.current_stream(device)
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(device),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _kernel(device)(
            ((x.numel() + 255) // 256,),
            (256,),
            (
                cupy.from_dlpack(x.detach()),
                cupy.from_dlpack(control.detach()),
                cupy.from_dlpack(output),
                np.int64(x.numel()),
                np.int64(stride),
                np.int64(x.shape[axis]),
                np.int32(delta),
            ),
        )
    x.record_stream(stream)
    control.record_stream(stream)
    return output


class _Equalize(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, control, axis):
        ctx.save_for_backward(x, control)
        ctx.axis = axis
        return _launch(x, control, axis)

    @staticmethod
    def backward(ctx, gradient):
        from .volume_receive import filter_axis

        x, control = ctx.saved_tensors
        if torch.is_grad_enabled():
            weights = x.real.new_tensor([0.25, 0.5, 0.25])
            delta = filter_axis(x, weights, ctx.axis) - x
            gx = gradient + control * (filter_axis(gradient, weights, ctx.axis) - gradient)
        else:
            delta = _launch(x, control, ctx.axis, delta=True)
            gx = _launch(gradient, control, ctx.axis)
        gc = (gradient.conj() * delta).real.sum().reshape_as(control)
        return gx, gc, None


def equalize(values, control, axis):
    """Preserve zero extension and real-control complex VJP on the input stream."""
    return _Equalize.apply(values, control, axis)
