"""Bounded lossless point-indexed host memoization for ordinary harmonic frames.

Source compaction changes chunk boundaries between carrier and receiver passes.
Exact coordinate lookup reuses already computed point-local fields across those
partitions. Evaluation stays on CUDA; only immutable memoized values live on CPU.
This does not enable harmonic fixed-geometry fitting or material derivatives.
"""

import numpy as np
import torch

KEY = np.dtype([("x", "<f8"), ("y", "<f8"), ("z", "<f8")])


def keys(points):
    values = points.detach().double().cpu().numpy()
    return np.ascontiguousarray(values).view(KEY).reshape(-1)


class PointGeometryCache:
    def __init__(self, points, budget, *, zero_fields=()):
        self.keys = np.unique(keys(points))
        self.present = np.zeros(len(self.keys), bool)
        self.budget = budget
        self.zero_fields = set(zero_fields)
        self.buffers = None
        self.specifications = None
        self.bytes = 0
        self.disabled = False
        self.index_cache = {}
        self.index_cache_bytes = 0
        self.statistics = dict(
            computed=0,
            host_hits=0,
            unknown_coordinate_queries=0,
            index_map_hits=0,
            index_searches=0,
            source_points=len(self.keys),
        )

    def get(self, points, build):
        if self.disabled:
            return build(points)
        query = keys(points)
        key = (len(query), query[0].tobytes(), query[-1].tobytes())
        cached = self.index_cache.get(key)
        if cached is not None and np.array_equal(cached[0], query):
            indices = cached[1]
            self.statistics["index_map_hits"] += 1
        else:
            indices = np.searchsorted(self.keys, query)
            self.statistics["index_searches"] += 1
        valid = indices < len(self.keys)
        if not valid.all() or not np.array_equal(self.keys[indices], query):
            self.statistics["unknown_coordinate_queries"] += 1
            return build(points)
        map_bytes = query.nbytes + indices.nbytes
        map_limit = min(1 << 30, max(0, self.budget - self.bytes))
        if cached is None and self.index_cache_bytes + map_bytes <= map_limit:
            self.index_cache[key] = query.copy(), indices.copy()
            self.index_cache_bytes += map_bytes
        if not self.present[indices].all():
            # Evaluate the original complete requested chunk. No change to CUDA
            # matrix/reduction dimensions merely because some rows are cached.
            values = build(points)
            self.statistics["computed"] += 1
            if self.buffers is None:
                self.specifications = [(tuple(v.shape[1:]), v.dtype) for v in values]
                arrays = [v.detach().cpu().numpy() for v in values]
                size = (
                    self.keys.nbytes
                    + self.present.nbytes
                    + sum(
                        len(self.keys) * a[0].nbytes
                        for i, a in enumerate(arrays)
                        if i not in self.zero_fields
                    )
                )
                print(
                    "Harmonic point cache required bytes", size, "budget", self.budget, flush=True
                )
                if size > self.budget:
                    self.disabled = True
                    return values
                self.buffers = [
                    None
                    if i in self.zero_fields
                    else np.empty((len(self.keys), *a.shape[1:]), dtype=a.dtype)
                    for i, a in enumerate(arrays)
                ]
                self.bytes = size
                if self.bytes + self.index_cache_bytes > self.budget:
                    self.index_cache.clear()
                    self.index_cache_bytes = 0
            for i, value in enumerate(values):
                if i in self.zero_fields:
                    if bool(torch.count_nonzero(value)):
                        raise ValueError("Declared invariant-zero harmonic field became nonzero")
                else:
                    self.buffers[i][indices] = value.detach().cpu().numpy()
            self.present[indices] = True
            return values
        self.statistics["host_hits"] += 1
        return tuple(
            torch.zeros((len(points), *shape), dtype=dtype, device=points.device)
            if i in self.zero_fields
            else torch.from_numpy(self.buffers[i][indices]).to(points.device)
            for i, (shape, dtype) in enumerate(self.specifications)
        )
