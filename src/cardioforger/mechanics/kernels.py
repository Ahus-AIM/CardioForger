"""CUDA kernels operating directly on Torch storage, on the Torch stream."""

from pathlib import Path

import numpy as np
import torch


class Kernels:
    def __init__(self):
        import cupy

        self.cp = cupy
        self.module = cupy.RawModule(
            code=Path(__file__).with_name("mechanics.cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
        self.functions = {}

    def call(self, name, size, *args):
        cp = self.cp
        device = next(a.device for a in args if isinstance(a, torch.Tensor))
        with (
            torch.cuda.device(device),
            cp.cuda.Device(device.index),
            cp.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
        ):
            if name not in self.functions:
                self.functions[name] = self.module.get_function(name)
            values = tuple(cp.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args)
            self.functions[name](((size + 63) // 64,), (64,), (np.int32(size), *values))
