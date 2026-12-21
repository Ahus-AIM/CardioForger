"""Reusable FP32 interpolation buffers owned by one inference graph workspace."""

from functools import cache
from pathlib import Path

import numpy as np
import torch

FIELDS = ("pd", "t1_ms", "t2_ms", "frequency_hz", "velocity_m_s", "excitation_scale")


def eligible(schedule):
    """Metadata only: graph capture must never discover a scalar-copy fallback."""
    if schedule is None or not hasattr(schedule, "indices") or not hasattr(schedule, "sources"):
        return False
    values = tuple(getattr(schedule.sources, name) for name in FIELDS)
    first = values[0]
    if not first.is_cuda or first.dtype != torch.float32 or first.ndim != 4:
        return False
    return (
        first.numel() > 0
        and all(
            value.shape == first.shape for value in (values[1], values[2], values[3], values[5])
        )
        and values[4].shape == (first.shape[0], 3, *first.shape[1:])
        and all(
            value.device == first.device and value.dtype == torch.float32 and value.is_contiguous()
            for value in values
        )
        and schedule.indices.device == first.device
        and schedule.indices.dtype == torch.int64
        and schedule.indices.ndim == 2
        and schedule.indices.is_contiguous()
        and torch.float32 in schedule.weights
        and schedule.weights[torch.float32].device == first.device
        and schedule.weights[torch.float32].shape == schedule.indices.shape
        and schedule.weights[torch.float32].is_contiguous()
    )


@cache
def _kernel(device):
    import cupy

    with cupy.cuda.Device(device):
        source = Path(__file__).with_suffix(".cu").read_text()
        module = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        return (
            module.get_function("interpolate_source"),
            module.get_function("interpolate_varying_transport"),
        )


def varying_transport_cells(sources):
    masks = []
    for values in (sources.t1_ms, sources.t2_ms, sources.velocity_m_s):
        words = values.view(torch.int32)
        first = words[0]
        # Retain the arithmetic for negative zero, subnormals and nonfinite
        # values even when their raw words agree across all knots.
        magnitude = first.bitwise_and(0x7FFF_FFFF)
        subnormal = (magnitude != 0) & (magnitude < 0x0080_0000)
        varying = subnormal | magnitude.ge(0x7F80_0000) | first.eq(-(2**31))
        for next_word in words[1:]:
            varying.logical_or_(next_word.ne(first))
        masks.append(varying.flatten())
    cells = torch.cat(masks).nonzero().flatten()
    return cells if len(cells) < 2 * sources.pd[0].numel() else None


class GraphSource:
    """Fresh output buffers; source values/weights belong to the current call.

    Each interpolation overwrites these buffers on the caller's CUDA stream.
    This is inference-only: consumers must finish before another interpolation.
    No state, material control or interpolation schedule survives an acquisition.
    """

    def __init__(self, schedule, varying=None):
        from .cine_spin_history import SpinSource

        if not eligible(schedule):
            raise ValueError("graph source requires contiguous FP32 CUDA source fields")
        self.sources = schedule.sources
        self.device = self.sources.pd.device
        stream = torch.cuda.current_stream(self.device)
        # Raw CuPy pointers do not inform Torch's caching allocator about these
        # reads. Keep third-stream inputs safe after the caller releases them.
        for value in (
            *(getattr(self.sources, name) for name in FIELDS),
            schedule.indices,
            schedule.weights[torch.float32],
        ):
            value.record_stream(stream)
        self.indices = torch.empty_like(schedule.indices[0])
        self.weights = torch.empty_like(schedule.weights[torch.float32][0])
        self.varying = varying
        if varying is not None:
            varying.record_stream(stream)
        fixed = {"t1_ms", "t2_ms", "velocity_m_s"} if varying is not None else set()
        self.output = SpinSource(
            *(
                value.clone() if field in fixed else torch.empty_like(value)
                for field, value in ((name, getattr(self.sources, name)[0]) for name in FIELDS)
            )
        )
        self.n = self.output.pd.numel()
        # Compile outside capture. Holding the function retains its owning module.
        self.kernel, self.transport_kernel = _kernel(self.device.index)

    def refresh(self, schedule, pulse):
        self.indices.copy_(schedule.indices[pulse])
        self.weights.copy_(schedule.weights[torch.float32][pulse])

    def at(self, slot, *, first=0, count=8):
        """Refresh a contiguous channel range, with other fields left in their buffers."""
        import cupy

        with (
            torch.cuda.device(self.device),
            cupy.cuda.Device(self.device.index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            if first == 1 and count == 6 and self.varying is not None:
                fields = ("t1_ms", "t2_ms", "frequency_hz", "velocity_m_s")
                total = self.n + self.varying.numel()
                self.transport_kernel(
                    (min((total + 255) // 256, 65535),),
                    (256,),
                    (
                        *(np.uint64(getattr(self.sources, name).data_ptr()) for name in fields),
                        *(np.uint64(getattr(self.output, name).data_ptr()) for name in fields),
                        np.uint64(self.indices.data_ptr()),
                        np.uint64(self.weights.data_ptr()),
                        np.uint64(self.varying.data_ptr()),
                        np.int64(self.n),
                        np.int64(total),
                        np.int32(slot),
                    ),
                )
                return self.output
            self.kernel(
                (min((count * self.n + 255) // 256, 65535),),
                (256,),
                (
                    *(np.uint64(getattr(self.sources, name).data_ptr()) for name in FIELDS),
                    *(np.uint64(getattr(self.output, name).data_ptr()) for name in FIELDS),
                    np.uint64(self.indices.data_ptr()),
                    np.uint64(self.weights.data_ptr()),
                    np.int64(self.n),
                    np.int32(slot),
                    np.int32(first),
                    np.int32(count),
                ),
            )
        return self.output
