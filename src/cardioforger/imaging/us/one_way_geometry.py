"""Transient exact source-port geometry reuse across physical formation rows.

Forward caches are scratch values, never a replacement for the canonical
source/element adjoint. No state survives the current compacted source chunk.
"""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


def cached_row_source():
    """Specialize the canonical row without duplicating its physical operator."""
    source = Path(__file__).with_name("realism_propagation.cu").read_text()
    source = source[: source.index('extern "C" __global__ void path_grid')]
    replacements = {
        "void form_row(": "void form_row_precomputed(",
        "double kref){": "double kref,const double* ranges,const float* ports){",
        "double rj=sqrt(dxj*dxj+yy+zz),re=sqrt(dxe*dxe+yy+zz);": (
            "double rj=ranges[s*E+j],re=ranges[s*E+e];"
        ),
        "sinc0(directivity*(x-ex[j])/(float)rj)*(.05f/(float)rj)": "ports[s*E+j]",
        "sinc0(directivity*(x-ex[e])/(float)re)*(.05f/(float)re)": "ports[s*E+e]",
    }
    for before, after in replacements.items():
        if source.count(before) != 1:
            raise RuntimeError("Canonical RF row changed; requalify precomputed geometry")
        source = source.replace(before, after)
    return source


@lru_cache(None)
def cuda_module(index):
    import cupy

    return cupy.RawModule(code=cached_row_source(), options=("--std=c++17", "--fmad=false"))


def elementary_geometry(points, element_x, directivity):
    """Compute with the existing exact CUDA elementary kernel on this stream."""
    import cupy

    from .fixed_geometry import cuda_module as fixed_module

    if points.device.type != "cuda":
        raise ValueError("Transient elementary geometry requires CUDA")
    index = points.device.index or 0
    shape = (len(points), len(element_x))
    ranges = torch.empty(shape, dtype=torch.float64, device=points.device)
    ports = torch.empty(shape, dtype=torch.float32, device=points.device)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        args = (
            cupy.from_dlpack(points.detach()),
            cupy.from_dlpack(element_x.detach()),
            np.int64(len(points)),
            np.int32(len(element_x)),
            np.float32(directivity),
            cupy.from_dlpack(ranges),
            cupy.from_dlpack(ports),
        )
        if ranges.numel():
            fixed_module(index).get_function("elementary_geometry")(
                (min((ranges.numel() + 255) // 256, 1 << 20),), (256,), args
            )
    return ranges, ports
