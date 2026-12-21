"""Owned arrival-bin workspace for receive impulse accumulation.

The receive model is shared with the direct kernel. Bins only schedule work:
every pair still evaluates its original sample, cubic taps and attenuation.
Contributions outside a bin's halo go directly to the global output.
"""

import math
from pathlib import Path

import numpy as np
import torch

_MODULES = {}
_THREADS = 256
_WIDTH = 512
_SHARED_LIMIT = 48 * 1024


class BinnedReceive:
    def __init__(self, capacity, samples, elements, classes, aperture_m, speed, rate, device):
        self.capacity = int(capacity)
        if not 0 < self.capacity < 2**31:
            raise ValueError("receive workspace capacity must fit int32")
        self.samples, self.elements, self.classes = int(samples), int(elements), int(classes)
        self.device = torch.device(device)
        self.blocks = math.ceil(self.capacity / _THREADS)
        self.bins = math.ceil(self.samples / _WIDTH)
        self.halo = math.ceil(abs(aperture_m) * rate / speed) + 4
        self.shared_bytes = self.classes * (_WIDTH + 2 * self.halo) * 4
        if self.shared_bytes > _SHARED_LIMIT:
            raise ValueError("receive bins exceed the shared memory budget")
        self.counts = torch.empty(self.bins * self.blocks, dtype=torch.int32, device=device)
        self.offsets = torch.empty(len(self.counts) + 1, dtype=torch.int32, device=device)
        self.offsets[0] = 0
        self.order = torch.empty(self.capacity, dtype=torch.int32, device=device)

    def add(self, impulses, points, path, gain, element_x, *, constants):
        """Add one chunk on its current stream, reusing all partition storage."""
        import cupy

        if len(points) > self.capacity:
            raise ValueError("receive chunk exceeds its workspace capacity")
        if not len(points):
            return
        speed, rate, directivity, reference, alpha, slope, max_path, power = constants
        points, path, gain, element_x = (
            x.float().contiguous() for x in (points, path, gain, element_x)
        )
        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            if index not in _MODULES:
                directory = Path(__file__).parent
                source = (directory / "receive_model.cuh").read_text()
                source += (directory / "receive_binned.cu").read_text()
                module = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
                _MODULES[index] = {
                    name: module.get_function(name)
                    for name in ("bin_count", "bin_emit", "deposit_impulses_binned")
                }
            kernels = _MODULES[index]

            def arguments(*values):
                return tuple(
                    cupy.from_dlpack(v) if isinstance(v, torch.Tensor) else v for v in values
                )

            common = (
                points,
                path,
                gain,
                np.int32(len(points)),
                np.float32(speed),
                np.float32(rate),
                np.int32(self.bins),
                np.int32(_WIDTH),
            )
            kernels["bin_count"](
                (self.blocks,),
                (_THREADS,),
                arguments(*common, self.counts),
                shared_mem=self.bins * 4,
            )
            torch.cumsum(self.counts, 0, dtype=torch.int32, out=self.offsets[1:])
            kernels["bin_emit"](
                (self.blocks,),
                (_THREADS,),
                arguments(*common, self.offsets, self.order),
                shared_mem=self.bins * 4,
            )
            splits = min(4, max(1, math.ceil(len(points) / (self.bins * 16384))))
            kernels["deposit_impulses_binned"](
                (self.elements, self.bins, splits),
                (_THREADS,),
                arguments(
                    points,
                    path,
                    gain,
                    element_x,
                    impulses,
                    np.int64(len(points)),
                    np.int32(self.elements),
                    np.int32(self.samples),
                    np.int32(self.classes),
                    np.float32(speed),
                    np.float32(rate),
                    np.float32(directivity),
                    np.float32(reference),
                    np.float32(alpha),
                    np.float32(slope),
                    np.float32(max_path),
                    np.int32(power),
                    path,
                    path,
                    path,
                    np.int32(0),
                    np.float32(0),
                    np.float32(0),
                    np.float32(0),
                    np.float64(speed),
                    np.float64(rate),
                    self.offsets,
                    self.order,
                    np.int32(self.bins),
                    np.int32(self.blocks),
                    np.int32(_WIDTH),
                    np.int32(self.halo),
                ),
                shared_mem=self.shared_bytes,
            )
