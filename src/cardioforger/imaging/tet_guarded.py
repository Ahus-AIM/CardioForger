"""Conservative tet classification with original-shaped Torch uncertainty fallback.

This execution option leaves inverse construction and the reference arithmetic in
``volume`` intact. Certified chunks write the shared one-bit hit collector; any
uncertain chunk repeats the original Torch dot/sum at its original E/B shapes and
strides. FP64 evaluates conservative bounds here; its necessity is not asserted.
"""

import os
from pathlib import Path
from typing import NamedTuple

import numpy as np
import torch

from cardioforger.imaging.kernel_args import launch_arguments
from cardioforger.imaging.volume_cuda import tet_relative, tet_scatter

_MODULES = {}


class TetChunk(NamedTuple):
    first: torch.Tensor
    last: torch.Tensor
    corner: torch.Tensor
    inverse: torch.Tensor
    labels: torch.Tensor
    tracked: torch.Tensor
    elements: torch.Tensor
    box: tuple
    safe: torch.Tensor


def supported():
    """Bounds require full FP32 multiplication; retain Torch for forced low precision."""
    return (
        torch.get_float32_matmul_precision() == "highest"
        and not torch.backends.cuda.matmul.allow_tf32
        and os.environ.get("NVIDIA_TF32_OVERRIDE") in (None, "0")
    )


def scatter_chunks(part, chunks, grid, spacing, tolerance, collector):
    """Write exact labels and collector masks; return the number of fallback chunks.

    ``collector`` owns the bounded candidate counts, masks and compact output.
    ``chunks`` is consumed so certified geometry can be released before fallback.
    The caller invokes ``collector.finish()`` and the original element reduction.
    """
    import cupy

    index = part.device.index
    if index is None:
        index = torch.cuda.current_device()
    uncertain = torch.zeros(len(chunks), dtype=torch.int32, device=part.device)
    outputs = [collector.reserve(c.first, c.elements, c.box) for c in chunks]
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        convert = launch_arguments(cupy)
        if index not in _MODULES:
            source = Path(__file__).with_name("tet_guarded_kernels.cu").read_text()
            _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17", "--fmad=false"))
        classify = _MODULES[index].get_function("classify")
        for job, (chunk, (mask, count)) in enumerate(zip(chunks, outputs, strict=True)):
            per = int(np.prod(chunk.box))
            n = len(chunk.first) * per
            classify(
                (min((n + 127) // 128, 65535),),
                (128,),
                (
                    *(convert(t) for t in (chunk.first, chunk.last, chunk.corner, chunk.inverse)),
                    *(np.int64(s) for s in chunk.inverse.stride()),
                    convert(chunk.labels),
                    convert(chunk.tracked),
                    convert(chunk.safe),
                    np.int64(n),
                    np.int64(per),
                    np.int32(chunk.box[1]),
                    np.int32(chunk.box[2]),
                    np.int32(grid.shape[1]),
                    np.int32(grid.shape[2]),
                    np.float64(spacing),
                    np.float64(np.float32(tolerance)),
                    convert(part),
                    convert(mask),
                    convert(uncertain[job:]),
                    convert(count),
                ),
            )
    flags = uncertain.tolist()  # one frame-wide boundary, never one per chunk
    pending = [
        (chunk, output) for flag, chunk, output in zip(flags, chunks, outputs, strict=True) if flag
    ]
    chunks.clear()
    outputs.clear()
    del uncertain
    for chunk, (mask, count) in pending:
        count.zero_()
        relative = tet_relative(chunk.first, chunk.corner, chunk.box, spacing)
        bary = torch.einsum("eij,ebj->ebi", chunk.inverse, relative)
        lam0 = 1 - bary.sum(-1)
        tet_scatter(
            part.reshape(grid.shape),
            chunk.first,
            chunk.last,
            bary,
            lam0,
            chunk.labels,
            chunk.box,
            tolerance,
            chunk.tracked,
            chunk.elements,
            bitmask=mask,
            hit_count=count,
        )
        del relative, bary, lam0
    return sum(flags)
