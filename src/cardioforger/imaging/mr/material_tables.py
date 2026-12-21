"""Acquisition-owned constant MR lookup tables, with live value-based keys.

Only scalar role/property lookups are reused. Texture fields, material coordinates
and their factors remain live. Each of the two cache slots retains one target
(device/index, dtype, size and exact scalar/mapping signature), so changing a
nested role/assignment dictionary invalidates it without global cache growth.
"""

import struct

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.imaging import parts as mesh_parts

PARAMETERS = ("pd_relative", "t1_ms", "t2_ms")


def _scalar_key(value):
    # Preserve signed zero, float bit patterns and original scalar conversion.
    # Tensor/other scalar types retain the uncached builder (including autograd).
    if type(value) is float:
        return (float, struct.pack("=d", value))
    if type(value) in (int, bool):
        return (type(value), value)
    return None


def _device(device):
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return device


class AcquisitionTables:
    def __init__(self, *, enabled=True):
        self.enabled = enabled
        self._entries = {}

    def _get(self, slot, key, build):
        entry = self._entries.get(slot)
        if entry is None or key != entry[0]:
            entry = key, build()
            self._entries[slot] = entry
        if entry[1].is_cuda:
            # Copies complete before publication, but another current stream
            # may still be reading when a live-value change replaces this slot.
            entry[1].record_stream(torch.cuda.current_stream(entry[1].device))
        return entry[1]

    def signal_volume(self, raster, values, background):
        """Original property lookup/errors, with only the constant table cached."""
        if not self.enabled:
            return raster.property_volume(values, background)
        table = {mesh_parts.BACKGROUND_ID: background, **values}
        signature = tuple((key, _scalar_key(value)) for key, value in table.items())
        if any(value is None for _, value in signature):
            return raster.property_volume(values, background)
        # Retain range and missing-property checks, including unseen part IDs.
        size = max(max(table), int(raster.part_id.max())) + 1
        device, dtype = raster.part_id.device, torch.float32

        def build():
            lut = torch.full((size,), float("nan"), dtype=dtype, device="cpu")
            for key, value in table.items():
                lut[key] = value
            return lut.to(device=device, non_blocking=False)

        lut = self._get("signal", (device, dtype, size, signature), build)
        volume = F.embedding(raster.part_id, lut[:, None]).squeeze(-1)
        if torch.isnan(volume).any():
            present = torch.unique(raster.part_id).tolist()
            missing = [p for p in present if np.isnan(lut[p].item())]
            raise ValueError(f"Voxels with parts lacking values: {missing}")
        return volume

    def parameters(self, ids, assignment, roles, size, device):
        """Three original float64 role tables; no live texture factors are cached."""
        device, dtype = _device(device), torch.float64
        rows = [
            (name, ids[name], part.role, tuple(getattr(roles[part.role], k) for k in PARAMETERS))
            for name, part in assignment.parts.items()
        ]
        signature = tuple(
            (name, ident, role, tuple(_scalar_key(v) for v in values))
            for name, ident, role, values in rows
        )
        supported = all(v is not None for row in signature for v in row[3])

        def build(target):
            tables = [torch.zeros(size, dtype=dtype, device=target) for _ in range(3)]
            for column in range(3):
                for _, ident, _, values in rows:
                    tables[column][ident] = values[column]
            return tuple(tables)

        if not self.enabled or not supported:
            # Preserve original target-device assignment for the reference and
            # unsupported scalars, rather than freezing live tensor values.
            return build(device)
        key = (device, dtype, size, signature)
        tables = self._get(
            "parameters",
            key,
            lambda: torch.stack(build("cpu")).to(device=device, non_blocking=False),
        )
        return tuple(tables.unbind(0))
