"""Optional FP64 fusion of the existing material-coordinate fiber stretch.

This computes ``norm((B.T @ F @ B_inverse.T)[:, 0])``, retaining the
``F`` then ``B.T @ F`` association. Relaxed bases need not be orthogonal:
the inverse is the actual inverse cached by Mechanics, never a transpose.
There is no projected-gradient reassociation or reduced precision.
"""

from functools import lru_cache

import numpy as np
import torch

_SOURCE = r"""
extern "C" __global__ void fiber_stretch(
    const int elements, const double* position, const long long* cells,
    const double* gradient, const double* basis, const double* inverse,
    double* result) {
  const int e=blockIdx.x*blockDim.x+threadIdx.x;
  if(e>=elements) return;
  double F[9];
  #pragma unroll
  for(int i=0;i<3;++i) {
    #pragma unroll
    for(int j=0;j<3;++j) {
      double value=0.;
      #pragma unroll
      for(int a=0;a<4;++a)
        value+=position[3*cells[4*e+a]+i]*gradient[12*e+3*a+j];
      F[3*i+j]=value;
    }
  }
  double fiber[3];
  #pragma unroll
  for(int k=0;k<3;++k) {
    double column=0.;
    #pragma unroll
    for(int j=0;j<3;++j) {
      double left=0.;
      #pragma unroll
      for(int i=0;i<3;++i)
        left+=basis[9*e+3*i+k]*F[3*i+j];
      column+=left*inverse[9*e+j];
    }
    fiber[k]=column;
  }
  result[e]=sqrt(fiber[0]*fiber[0]+fiber[1]*fiber[1]+fiber[2]*fiber[2]);
}
"""


@lru_cache(maxsize=8)
def _kernel(device):
    import cupy as cp

    with torch.cuda.device(device), cp.cuda.Device(device.index):
        module = cp.RawModule(code=_SOURCE, options=("--std=c++17", "--fmad=false"))
        kernel = module.get_function("fiber_stretch")
        kernel.compile()
    return cp, kernel


def fused_fiber_stretch(position, cells, gradient, basis, basis_inverse):
    """Read current geometry buffers and return a fresh per-element stretch.

    Inputs are the prepared contiguous FP64 geometry and int64 connectivity.
    No input, output, or geometry values are cached. Kernel compilation must be
    warmed before graph capture, as with the other raw CUDA kernels. This raw
    evaluation has no autograd implementation and explicitly rejects gradients.
    """
    if position.device.type != "cuda":
        raise ValueError("Fused fiber stretch requires CUDA")
    if position.ndim != 2 or position.shape[1] != 3:
        raise ValueError("Fiber-stretch positions must have shape (nodes, 3)")
    if cells.ndim != 2 or cells.shape[1] != 4 or cells.dtype != torch.int64:
        raise ValueError("Fiber-stretch cells must be int64 with shape (elements, 4)")
    count = len(cells)
    for value, shape in (
        (position, position.shape),
        (gradient, (count, 4, 3)),
        (basis, (count, 3, 3)),
        (basis_inverse, (count, 3, 3)),
    ):
        if value.dtype != torch.float64 or value.shape != shape:
            raise ValueError("Fiber-stretch geometry must be FP64 with matching element shapes")
        if value.requires_grad:
            raise ValueError("Fused fiber stretch does not implement autograd")
    values = (position, cells, gradient, basis, basis_inverse)
    if any(value.device != position.device or not value.is_contiguous() for value in values):
        raise ValueError("Fiber-stretch inputs must be contiguous on the same CUDA device")
    result = torch.empty((count,), dtype=position.dtype, device=position.device)
    if count == 0:
        return result
    cp, kernel = _kernel(position.device)
    with (
        torch.cuda.device(position.device),
        cp.cuda.Device(position.device.index),
        cp.cuda.ExternalStream(torch.cuda.current_stream(position.device).cuda_stream),
    ):
        kernel(
            ((count + 127) // 128,),
            (128,),
            (np.int32(count), *(cp.from_dlpack(value) for value in values), cp.from_dlpack(result)),
        )
    return result
