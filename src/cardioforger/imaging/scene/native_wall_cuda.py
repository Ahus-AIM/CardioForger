"""Exact signed closest-triangle wall query with open-rim exclusion."""

from functools import cache
from pathlib import Path

import numpy as np
import torch


@cache
def _kernel(index):
    import cupy

    with cupy.cuda.Device(index):
        directory = Path(__file__).parent
        source = (directory / "closest_triangle.cuh").read_text()
        source += (directory / "native_wall_cuda.cu").read_text()
        return cupy.RawKernel(source, "wall_contains", options=("--fmad=false",))


def signed_wall(points, triangles, normals, rims, band):
    """Candidate points already satisfy the canonical global bounding box."""
    import cupy

    result = torch.empty(len(points), dtype=torch.bool, device=points.device)
    if not len(points):
        return result
    bounds = torch.cat((triangles.amin(1), triangles.amax(1)), dim=1)
    tensors = tuple(x.contiguous() for x in (points, triangles, normals, rims, bounds, result))
    index = points.device.index
    stream = torch.cuda.current_stream(index)
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(stream.cuda_stream),
    ):
        _kernel(index)(
            (min((len(points) + 127) // 128, 65535),),
            (128,),
            (
                *(cupy.from_dlpack(x) for x in tensors),
                np.int64(len(points)),
                np.int32(len(triangles)),
                np.float64(band),
            ),
        )
    for tensor in tensors:
        tensor.record_stream(stream)
    return result
