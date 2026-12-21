"""Batch unchanged per-face geometric eligibility across scene interfaces."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch


@lru_cache(None)
def _module(device):
    import cupy

    return cupy.RawModule(
        code=Path(__file__).with_suffix(".cu").read_text(), options=("--std=c++17", "--fmad=false")
    )


def scene_normals(bindings, window, device, *, static_cache=None):
    if torch.is_grad_enabled() or torch.device(device).type != "cuda":
        return {}
    records = []
    offsets = []
    tensors = []
    total = 0
    for j, binding in enumerate(bindings):
        if binding.scene_index is None:
            continue
        for _, interfaces in window:
            item = interfaces[binding.scene_index]
            p, t, b = item.positions, item.triangles, binding.triangles
            prior = None if static_cache is None else static_cache.get(j)
            if (
                prior is not None
                and item.static_geometry
                and item._normal_valid_provider is None
                and not p.requires_grad
                and prior[0] is p
                and prior[1] is t
            ):
                try:
                    if prior[2] == (p._version, t._version):
                        continue  # The caller uses precisely this cached eligibility.
                except RuntimeError:
                    pass
            if (
                p.dtype != torch.float64
                or t.dtype != torch.int64
                or b.dtype != torch.int64
                or t.shape != b.shape
                or t.ndim != 2
                or t.shape[1] != 3
                or p.ndim != 2
                or p.shape[1] != 3
                or any(v.device != device or v.requires_grad for v in (p, t, b))
            ):
                return {}
            records.append(
                (
                    p.data_ptr(),
                    b.data_ptr(),
                    t.data_ptr(),
                    len(b),
                    total,
                    len(p),
                    *p.stride(),
                    *b.stride(),
                    *t.stride(),
                )
            )
            offsets.append((j, id(item), total, len(b)))
            tensors.extend((p, t, b))
            total += len(b)
    if not records:
        return {}
    metadata = torch.as_tensor(np.asarray(records, dtype=np.uint64), device=device)
    current = torch.empty(total, dtype=torch.bool, device=device)
    topology = torch.ones(len(records), dtype=torch.int32, device=device)
    import cupy

    index = torch.device(device).index or 0
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _module(index).get_function("scene_normals")(
            (len(records),),
            (128,),
            (cupy.from_dlpack(metadata), cupy.from_dlpack(current), cupy.from_dlpack(topology)),
        )
    topology_valid = topology.tolist()
    return {
        (j, key): (current.narrow(0, offset, n), ok)
        for (j, key, offset, n), ok in zip(offsets, topology_valid, strict=True)
    }


def summarize(bindings, valid, normal_orientation):
    """Apply face eligibility and aggregate exact counts in one launch per binding."""
    if (
        torch.is_grad_enabled()
        or not normal_orientation.is_cuda
        or normal_orientation.dtype != torch.int8
        or normal_orientation.ndim != 1
    ):
        return None
    records = []
    selected = []
    held = []
    for j, binding in enumerate(bindings):
        if j not in valid:
            continue
        values = (valid[j], binding.chosen, binding.orientation, binding.area_mm2)
        if (
            tuple(v.dtype for v in values)
            != (
                torch.bool,
                torch.int64,
                torch.int8,
                torch.float64,
            )
            or valid[j].ndim != 1
            or binding.chosen.ndim != 1
            or binding.orientation.shape != valid[j].shape
            or binding.area_mm2.shape != valid[j].shape
            or any(v.device != normal_orientation.device or not v.is_contiguous() for v in values)
        ):
            return None
        held.extend(values)
        records.append(
            (
                *tuple(v.data_ptr() for v in values),
                len(valid[j]),
                len(binding.chosen),
                binding.start,
            )
        )
        selected.append(j)
    rows = normal_orientation.clone()
    if not records:
        return rows, selected, []
    device = rows.device
    metadata = torch.as_tensor(np.asarray(records, dtype=np.uint64), device=device)
    counts = torch.empty((len(records), 7), dtype=torch.float64, device=device)
    import cupy

    index = device.index or 0
    with (
        torch.cuda.device(index),
        cupy.cuda.Device(index),
        cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
    ):
        _module(index).get_function("summarize")(
            (len(records),),
            (128,),
            (cupy.from_dlpack(metadata), cupy.from_dlpack(rows), cupy.from_dlpack(counts)),
        )
    count_rows = counts.tolist()
    if any(row[6] for row in count_rows):
        raise IndexError("Surface source face index is out of range")
    return rows, selected, [row[:6] for row in count_rows]
