"""Exact native int32 part histograms with fixed scratch and a Torch reference.

Warp equal-label groups avoid contending once per background voxel. The range
flag shares the original metadata return boundary; unsupported labels or inputs
repeat Torch's original count/error behavior. No input is modified.
"""

from pathlib import Path

import numpy as np
import torch

_BINS = 2048
_MODULES = {}


def _reference(part):
    values = torch.bincount(part.flatten(), minlength=1).tolist()
    return {i: count for i, count in enumerate(values) if count > 0}


def _eligible(part):
    return (
        type(part) is torch.Tensor
        and part.is_cuda
        and part.dtype == torch.int32
        and part.layout == torch.strided
        and part.is_contiguous()
        and not part.is_conj()
        and not part.is_neg()
        and not part.is_inference()
        and not torch.is_inference_mode_enabled()
        and part.untyped_storage().resizable()
        # This also bounds each shared int32 subtotal; global outputs stay int64.
        and part.numel() <= np.iinfo(np.int32).max
    )


def _module(index, cupy):
    if index not in _MODULES:
        source = Path(__file__).with_name("volume_counts_kernels.cu").read_text()
        _MODULES[index] = cupy.RawModule(code=source, options=("--std=c++17",))
    return _MODULES[index]


def count_parts(part, *, backend="auto"):
    """Return the original ``{part_id: positive int64 count}`` metadata.

    ``backend="torch"`` retains the original implementation. CUDA native int32
    inputs use 2049 int64 output slots and 2048 shared int32 bins per block;
    negative/out-of-capacity labels retain Torch errors or larger histograms.
    CPU, views requiring materialisation, inference and imported storage use
    Torch. Graph capture retains the original host-return behavior as well.
    """
    if backend not in ("auto", "torch"):
        raise ValueError("Part count backend must be auto or torch")
    if backend == "torch" or not _eligible(part):
        return _reference(part)
    if not part.numel():
        return {}
    import cupy

    index = part.device.index
    with torch.cuda.device(index):
        if torch.cuda.is_current_stream_capturing():
            return _reference(part)
        stream = torch.cuda.current_stream(index)
        part.record_stream(stream)
        output = torch.zeros(_BINS + 1, dtype=torch.int64, device=part.device)
        with cupy.cuda.Device(index), cupy.cuda.ExternalStream(stream.cuda_stream):
            _module(index, cupy).get_function("label_histogram")(
                (min((part.numel() + 4095) // 4096, 4096),),
                (256,),
                (
                    cupy.from_dlpack(part),
                    np.int64(part.numel()),
                    np.int32(_BINS),
                    cupy.from_dlpack(output),
                ),
                shared_mem=_BINS * 4,
            )
        values = output.tolist()
    if values[-1]:
        return _reference(part)
    return {i: count for i, count in enumerate(values[:-1]) if count > 0}
