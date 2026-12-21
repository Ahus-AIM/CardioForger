"""Random Fourier feature reduction without point-by-feature temporary arrays.

The caller owns the seeded features and physical field definition. One warp
reduces a point's features in float64 on the current Torch stream. The Torch
implementation remains the CPU, autograd and explicit reference path.
"""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def evaluate(points, omega, phase, *, axis=None, stretch=0.0):
    import cupy

    points, omega, phase = (x.contiguous() for x in (points, omega, phase))
    out = torch.empty(len(points), dtype=torch.float64, device=points.device)
    if not len(points):
        return out
    # Only the small feature packet is materialized, never an N x M array.
    outer = omega[:, :, None] * omega[:, None, :] if axis is not None else omega
    kind = 0 if axis is None else (1 if axis.ndim == 2 else 2)
    axis = points if axis is None else axis.contiguous()
    index = points.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            source = Path(__file__).with_name("fields_kernels.cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        arrays = tuple(cupy.from_dlpack(x) for x in (points, omega, phase, axis, outer, out))
        _MODULES[index].get_function("fourier_field")(
            (min((len(points) + 3) // 4, 4096),),
            (128,),
            (
                *arrays[:5],
                np.int64(len(points)),
                np.int32(len(omega)),
                np.int32(kind),
                np.float64(stretch),
                np.float64(math.sqrt(2 / len(omega))),
                arrays[5],
            ),
        )
    return out
