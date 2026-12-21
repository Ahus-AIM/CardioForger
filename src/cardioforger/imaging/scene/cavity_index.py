"""Conservative projected triangle lists for repeated exact cavity ray queries.

The lattice only selects faces. The unchanged float64 half-open +x parity rule
still decides every crossing. Geometry and lists belong to one immutable pose.
"""

import math
from pathlib import Path

import numpy as np
import torch

MAX_REFERENCES = 4 * 1024**2
_MODULES = {}


def _launch(name, work, like, args):
    import cupy

    if not work:
        return
    index = like.device.index
    if index is None:
        index = torch.cuda.current_device()
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        if index not in _MODULES:
            source = Path(__file__).with_name("cavity_index_kernels.cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        converted = tuple(cupy.from_dlpack(x) if isinstance(x, torch.Tensor) else x for x in args)
        _MODULES[index].get_function(name)((min((work + 127) // 128, 4096),), (128,), converted)


class CavityIndex:
    """Bounded YZ broad phase; ``contains`` declines unsupported queries with None."""

    def __init__(self, triangles):
        if not triangles.is_cuda or triangles.requires_grad:
            raise ValueError("cavity index needs CUDA geometry without gradients")
        self.triangles = triangles.double().contiguous()
        self.offsets = self.faces = None
        self.version = None
        if torch.is_inference(self.triangles):
            return
        self.version = self.triangles._version
        if not len(triangles):
            return
        # One small pose-to-host boundary, never a point-cloud transfer.
        bounds = torch.stack((self.triangles.amin((0, 1)), self.triangles.amax((0, 1))))
        bounds = bounds.cpu().numpy()
        extent = bounds[1, 1:] - bounds[0, 1:]
        if not np.isfinite(bounds).all() or not (extent > 0).all():
            return
        width = min(256, max(4, math.ceil(math.sqrt(len(triangles)))))
        self.origin = tuple(bounds[0, 1:])
        self.spacing = tuple(extent / width)
        self.shape = (width + 1, width + 1)
        cells = math.prod(self.shape)
        counts = torch.zeros(cells, dtype=torch.int32, device=triangles.device)
        args = self._grid_args()
        _launch(
            "count_faces",
            len(triangles),
            triangles,
            (self.triangles, np.int32(len(triangles)), *args, counts),
        )
        offsets = torch.empty(cells + 1, dtype=torch.int64, device=triangles.device)
        offsets[0] = 0
        torch.cumsum(counts, 0, out=offsets[1:])
        total = int(offsets[-1])
        if total > MAX_REFERENCES:
            return
        self.offsets = offsets
        self.faces = torch.empty(total, dtype=torch.int32, device=triangles.device)
        counts.zero_()
        _launch(
            "fill_faces",
            len(triangles),
            triangles,
            (self.triangles, np.int32(len(triangles)), *args, offsets, counts, self.faces),
        )

    def _grid_args(self):
        return (
            *[np.float64(v) for v in self.origin],
            *[np.float64(v) for v in self.spacing],
            *[np.int32(v) for v in self.shape],
        )

    def contains(self, points):
        if self.version is not None and self.triangles._version != self.version:
            raise ValueError("cavity index geometry changed; rebuild the index")
        if (
            self.faces is None
            or points.requires_grad
            or points.device != self.triangles.device
            or points.dtype not in (torch.float32, torch.float64)
        ):
            return None
        result = torch.empty(len(points), dtype=torch.bool, device=points.device)
        _launch(
            "indexed_contains",
            len(points),
            points,
            (
                points.double().contiguous(),
                np.int64(len(points)),
                self.triangles,
                *self._grid_args(),
                self.offsets,
                self.faces,
                result,
            ),
        )
        return result
