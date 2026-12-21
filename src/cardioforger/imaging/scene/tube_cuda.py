"""Stream existing tube segment boxes without point/segment temporary arrays."""

from pathlib import Path

import numpy as np
import torch

_MODULES = {}


def fill_margin(prepared, spacing):
    """Fill prepared margin; false requires a fresh original Torch evaluation.

    The integer-bit arithmetic guard detects domains where FTZ, overflow or
    nonfinite inputs could differ. Its single scalar read completes writes on
    the owning current stream before returning. No geometry is retained.
    """
    import cupy

    _, margin, terms, (first, last) = prepared
    # Prepared metadata can be a strided view for user-supplied float32 radii
    # or column-major control points. Copies preserve its stored values.
    terms = tuple(t.contiguous() for t in terms)
    first, last = first.contiguous(), last.contiguous()
    device = margin.device.index
    if device is None:
        device = torch.cuda.current_device()
    unsafe = torch.zeros(1, dtype=torch.int32, device=margin.device)
    with (
        torch.cuda.device(device),
        cupy.cuda.Device(device),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(device).cuda_stream),
    ):
        if device not in _MODULES:
            source = Path(__file__).with_name("tube_kernels.cu").read_text()
            _MODULES[device] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        _MODULES[device].get_function("margin")(
            (len(first), 4),
            (128,),
            (
                *(cupy.from_dlpack(t) for t in (*terms, first, last)),
                np.int64(len(first)),
                np.int64(margin.shape[1]),
                np.int64(margin.shape[2]),
                np.float32(spacing),
                cupy.from_dlpack(margin),
                cupy.from_dlpack(unsafe),
            ),
        )
    return not int(unsafe)
