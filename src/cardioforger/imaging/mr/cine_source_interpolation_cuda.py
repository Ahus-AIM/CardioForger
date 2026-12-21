"""Fresh inference-only transport source interpolation on the caller's stream."""

from functools import cache
from pathlib import Path

import numpy as np
import torch


@cache
def _kernel(device):
    import cupy

    with cupy.cuda.Device(device):
        module = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
        return module.get_function("interpolate_transport")


def transport(schedule, pulse, slot):
    """Return four independent outputs, or retain the differentiable Torch path.

    Recompute the rounded knot difference from CURRENT source values. Retained
    output tensors remain independent of future queries and source mutations.
    """
    if torch.is_grad_enabled():
        return None
    source = schedule.sources
    values = (source.t1_ms, source.t2_ms, source.frequency_hz, source.velocity_m_s)
    first = values[0]
    if not first.is_cuda or first.dtype != torch.float32:
        return None
    with torch.cuda.device(first.device):
        if torch.cuda.is_current_stream_capturing():
            return None
    if any(
        v.device != first.device
        or v.dtype != torch.float32
        or v.layout != torch.strided
        or not v.is_contiguous()
        or v.is_conj()
        or v.is_neg()
        for v in values
    ):
        return None
    if first.ndim != 4 or any(v.shape != first.shape for v in values[1:3]):
        return None
    if values[3].shape != (first.shape[0], 3, *first.shape[1:]):
        return None
    weight = schedule.weights[torch.float32][pulse, slot]
    index = schedule._host_indices[pulse][slot]
    outputs = tuple(torch.empty_like(value[0]) for value in values)
    n = outputs[0].numel()
    if not n:
        return None
    import cupy

    device = first.device.index
    with torch.cuda.device(device), cupy.cuda.Device(device):
        stream = torch.cuda.current_stream(device)
        for value in (*values, weight):
            value.record_stream(stream)
        kernel = _kernel(device)
        with cupy.cuda.ExternalStream(stream.cuda_stream):
            kernel(
                (min((6 * n + 255) // 256, 65535),),
                (256,),
                (
                    *(np.uint64(value.data_ptr()) for value in values),
                    *(np.uint64(value.data_ptr()) for value in outputs),
                    np.uint64(weight.data_ptr()),
                    np.int64(n),
                    np.int64(index),
                ),
            )
    return outputs
