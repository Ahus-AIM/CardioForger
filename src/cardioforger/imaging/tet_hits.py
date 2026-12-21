"""One-bit tracked raster hits, compacted once after all chunks of a frame.

The collector owns only hit storage. Callers retain geometry, barycentric math,
label writes and the final sorted voxel/maximum-element reduction. ``reserve``
also lets another exact classifier write the same masks and counts directly.
"""

import numpy as np
import torch

from cardioforger.imaging.volume_cuda import _module


class TetHitCollector:
    def __init__(self, shape, device, candidate_counts):
        self.shape, self.device = tuple(shape), torch.device(device)
        self.candidate_counts = tuple(int(n) for n in candidate_counts)
        if any(n < 1 or n > np.iinfo(np.int32).max for n in self.candidate_counts):
            raise ValueError("tracked chunks need between 1 and INT32_MAX candidates")
        words = [(n + 31) // 32 for n in self.candidate_counts]
        self.offsets = np.cumsum([0, *words]).tolist()
        self.masks = torch.empty(self.offsets[-1], dtype=torch.int32, device=self.device)
        self.counts = torch.zeros(len(words), dtype=torch.int32, device=self.device)
        self.rows = []
        self.inputs = []
        self.finished = False

    def reserve(self, first, elements, box):
        """Register one original-shaped chunk, returning writable (mask, count)."""
        job = len(self.rows)
        if self.finished or job == len(self.candidate_counts):
            raise ValueError("tracked hit collector has no remaining chunk")
        per = int(np.prod(box))
        if len(first) * per != self.candidate_counts[job]:
            raise ValueError("tracked chunk does not match its candidate count")
        if (
            first.shape != (len(first), 3)
            or elements.shape != (len(first),)
            or any(
                t.dtype != torch.int64 or t.device != self.masks.device or not t.is_contiguous()
                for t in (first, elements)
            )
        ):
            raise ValueError("tracked chunk needs contiguous CUDA int64 first/element arrays")
        start, end = self.offsets[job : job + 2]
        self.inputs.append((first, elements))  # raw pointers remain live until unpack completes
        self.rows.append(
            [start, end - start, per, first.data_ptr(), elements.data_ptr(), box[1], box[2], 0]
        )
        return self.masks[start:end], self.counts[job : job + 1]

    def finish(self):
        """Return exact (voxel, element) hits with one scalar host boundary."""
        if self.finished or len(self.rows) != len(self.candidate_counts):
            raise ValueError("tracked hit collector is incomplete or already finished")
        self.finished = True
        if not self.rows:
            empty = torch.empty(0, dtype=torch.int64, device=self.device)
            return empty, empty
        ends = self.counts.cumsum(0, dtype=torch.int64)
        total = int(ends[-1])
        voxel = torch.empty(total, dtype=torch.int64, device=self.device)
        element = torch.empty_like(voxel)
        if not total:
            return voxel, element
        table = torch.tensor(self.rows, dtype=torch.int64, device=self.device)
        self.counts.zero_()
        import cupy

        index = self.device.index
        if index is None:
            index = torch.cuda.current_device()
        with (
            torch.cuda.device(index),
            cupy.cuda.Device(index),
            cupy.cuda.ExternalStream(torch.cuda.current_stream(index).cuda_stream),
        ):
            _module(index, cupy).get_function("tet_unpack_bits")(
                (min(len(self.rows), 65535), 4),
                (128,),
                (
                    *(cupy.from_dlpack(t) for t in (self.masks, table, ends, self.counts)),
                    np.int32(len(self.rows)),
                    np.int32(self.shape[1]),
                    np.int32(self.shape[2]),
                    cupy.from_dlpack(voxel),
                    cupy.from_dlpack(element),
                ),
            )
        return voxel, element
