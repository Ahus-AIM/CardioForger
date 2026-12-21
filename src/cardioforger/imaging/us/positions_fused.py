"""Exact FP64 tetrahedral interpolation without materialized per-source corners."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(None)
def _module(index):
    import cupy

    return cupy.RawModule(
        code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17", "--fmad=false")
    )


def positions(vertices, indices, weights):
    if (
        torch.is_grad_enabled()
        or not vertices.is_cuda
        or vertices.ndim != 2
        or vertices.shape[1] != 3
        or indices.ndim != 2
        or indices.shape[1] != 4
        or weights.shape != indices.shape
        or vertices.dtype != torch.float64
        or indices.dtype != torch.int64
        or weights.dtype != torch.float64
        or any(
            t.device != vertices.device or not t.is_contiguous() or t.requires_grad
            for t in (vertices, indices, weights)
        )
    ):
        return None
    import cupy

    output = torch.empty((len(indices), 3), device=vertices.device, dtype=vertices.dtype)
    if not len(indices):
        return output
    index = vertices.device.index or 0
    stream = torch.cuda.current_stream(index)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _module(index).get_function("positions")(
            ((output.numel() + 255) // 256,),
            (256,),
            (
                cupy.from_dlpack(vertices),
                cupy.from_dlpack(indices),
                cupy.from_dlpack(weights),
                cupy.from_dlpack(output),
                np.int64(len(indices)),
                np.int64(len(vertices)),
            ),
        )
    return output
