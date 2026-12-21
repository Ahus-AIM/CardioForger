"""Exact bounded device point lookup for ordinary harmonic forward frames.

Hashes only locate candidates. Source collisions disable the optimization, and
all three coordinates are checked on every lookup; unknown queries use the
original provider. No quantization or fitted-geometry model is introduced.
"""

import numpy as np
import torch

from .harmonic_geometry_cache import keys


def _shift(value, n):
    return (value >> n) & ((1 << (64 - n)) - 1)


def _mix(value):
    value = (value ^ _shift(value, 30)) * (-4658895280553007687)
    value = (value ^ _shift(value, 27)) * (-7723592293110705685)
    return value ^ _shift(value, 31)


def coordinate_hash(points):
    p = points.detach().double().contiguous()
    bits = p.view(torch.int64).reshape(-1, 3)
    bits = torch.where(p == 0, torch.zeros_like(bits), bits)
    return (
        _mix(bits[:, 0])
        ^ _mix(bits[:, 1] - 7046029254386353131)
        ^ _mix(bits[:, 2] + 7046029254386353131)
    )


def _device_index(points):
    coordinates = points.detach().double().contiguous()
    hashes, order = coordinate_hash(coordinates).sort()
    coordinates = coordinates.index_select(0, order)
    same_hash = hashes[1:] == hashes[:-1]
    same_point = same_hash & (coordinates[1:] == coordinates[:-1]).all(dim=1)
    collisions = int((same_hash & ~same_point).sum())
    keep = torch.cat((same_hash.new_ones(1), ~same_point))
    return coordinates[keep], hashes[keep], collisions


class DevicePointGeometryCache:
    def __init__(self, points, budget):
        # The common CUDA path keeps all coordinates on device. The lower
        # workspace path preserves the same exact checks if the sort won't fit.
        index_device = "host"
        if points.is_cuda and len(points):
            try:
                coordinates, hashes, collisions = _device_index(points)
                index_device = "cuda"
            except torch.OutOfMemoryError:
                coordinates = None
        else:
            coordinates = None
        if coordinates is None:
            unique = np.unique(keys(points))
            coordinates = torch.from_numpy(unique.view(np.float64).reshape(-1, 3)).to(points.device)
            hashes, order = coordinate_hash(coordinates).sort()
            coordinates = coordinates.index_select(0, order)
            collisions = int((hashes[1:] == hashes[:-1]).sum())
        self.coordinates = coordinates
        self.hashes = hashes
        self.present = torch.zeros(len(coordinates), device=points.device, dtype=torch.bool)
        self.bytes = (
            coordinates.numel() * coordinates.element_size()
            + self.hashes.numel() * 8
            + self.present.numel()
        )
        self.budget = budget
        self.disabled = not len(coordinates) or bool(collisions) or self.bytes > budget
        self.buffers = None
        self.statistics = dict(
            computed=0,
            device_hits=0,
            unknown_coordinate_queries=0,
            hash_collisions=collisions,
            source_points=len(coordinates),
            mode="device",
            index_device=index_device,
        )
        print(
            "Native device point cache",
            dict(self.statistics),
            "index_bytes",
            self.bytes,
            flush=True,
        )

    def get(self, points, build):
        if self.disabled:
            return build(points)
        query = coordinate_hash(points)
        positions = torch.searchsorted(self.hashes, query)
        indices = positions.clamp_max(len(self.hashes) - 1)
        valid = (positions < len(self.hashes)) & (self.hashes[indices] == query)
        valid &= (self.coordinates[indices] == points.detach().double()).all(-1)
        if not bool(valid.all()):
            self.statistics["unknown_coordinate_queries"] += 1
            return build(points)
        if not bool(self.present[indices].all()):
            values = build(points)
            self.statistics["computed"] += 1
            if self.buffers is None:
                size = self.bytes + sum(
                    len(self.coordinates) * v[0].numel() * v.element_size() for v in values
                )
                print(
                    "Native device field cache required bytes",
                    size,
                    "budget",
                    self.budget,
                    flush=True,
                )
                if size > self.budget:
                    self.disabled = True
                    return values
                self.buffers = tuple(
                    torch.empty(
                        (len(self.coordinates), *v.shape[1:]), dtype=v.dtype, device=v.device
                    )
                    for v in values
                )
                self.bytes = size
            for target, value in zip(self.buffers, values, strict=True):
                target.index_copy_(0, indices, value)
            self.present[indices] = True
            return values
        self.statistics["device_hits"] += 1
        return tuple(value.index_select(0, indices) for value in self.buffers)
