"""Byte-budgeted LRU cache of rasterized frames and resampled flow volumes.

A rasterized frame depends only on the frame's source identity, the mesh identity, the
wall bands and ``PROXY_RASTER_POLICY`` (they decide the proxy lumens) and the grid
(origin, spacing, shape, rotation), so those form the key. Cached tensors are shared
between callers and must not be modified in place. The flow velocity volume is keyed by
the flow field's sha256 and the grid. A single entry larger than the budget is returned
but not kept. The cache lives on one device.
"""

import dataclasses
from collections import OrderedDict

from cardioforger.imaging import flow as mr_flow
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.mr.flow_mask import mask_volume
from cardioforger.imaging.volume import rasterize_grid

DEFAULT_BUDGET_BYTES = 2 * 1024**3


def _grid_key(grid):
    return (
        tuple(float(v) for v in grid.origin_m),
        float(grid.spacing_m),
        tuple(grid.shape),
        tuple(grid.rotation),
    )


def raster_key(frame, parts, grid, scene=None, texture=None, track_element_labels=()):
    """Key of a (possibly scene-painted, textured) raster; ``scene`` and ``texture`` add their
    identities, so a painted and an unpainted raster, or two different scenes, never share an
    entry."""
    bands = tuple(sorted((int(k), float(v)) for k, v in parts.wall_band_m.items()))
    policy = mesh_parts.PROXY_RASTER_POLICY
    key = ("raster", policy, frame.source_identity, parts.mesh_identity, bands, _grid_key(grid))
    derived = getattr(parts, "derived", {})  # mesh parts of a test double carry none
    if "native_exclusion" in derived:  # the mesh without a layered model's venous stubs
        key = (*key, ("native_exclusion", derived["native_exclusion"]))
    if track_element_labels:
        key = (*key, ("track_elements", tuple(sorted(set(track_element_labels)))))
    key = key if scene is None else (*key, ("scene", scene.identity))
    return key if texture is None else (*key, ("texture", texture.identity))


def flow_key(frame, grid):
    return ("flow", frame.flow.sha256, _grid_key(grid))


def flow_mask_key(frame, grid):
    return ("flow-mask", frame.flow.sha256, _grid_key(grid))


def _nbytes(*tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


class RasterCache:
    def __init__(
        self,
        device,
        budget_bytes=DEFAULT_BUDGET_BYTES,
        *,
        raster_backend="auto",
        guard_tets=False,
        track_element_labels=(),
    ):
        if budget_bytes < 0:
            raise ValueError("budget_bytes must be non-negative")
        if raster_backend not in ("auto", "torch", "fused"):
            raise ValueError("raster backend must be auto, torch or fused")
        self.track_element_labels = tuple(sorted(set(int(v) for v in track_element_labels)))
        self.raster_backend = raster_backend
        self.guard_tets = bool(guard_tets)
        self.device = str(device)
        self.budget_bytes = int(budget_bytes)
        self._entries = OrderedDict()  # key -> (value, bytes)
        self.hits = self.misses = self.evictions = 0
        self.rasterisations = self.flow_resamples = self.paints = 0
        self.resident_bytes = 0

    def _lookup(self, key):
        entry = self._entries.get(key)
        if entry is None:
            self.misses += 1
            return None
        self._entries.move_to_end(key)
        self.hits += 1
        return entry[0]

    def clear(self):
        """Release resident entries; later requests rasterize again with the same result."""
        self._entries.clear()
        self.resident_bytes = 0

    def _store(self, key, value, size):
        if size > self.budget_bytes:
            return
        self._entries[key] = (value, size)
        self.resident_bytes += size
        while self.resident_bytes > self.budget_bytes:
            _, (_, dropped) = self._entries.popitem(last=False)
            self.resident_bytes -= dropped
            self.evictions += 1

    def get(self, frame, parts, grid, scene=None, texture=None, *, coverage_required=None):
        """The ``RasterVolume`` of ``frame`` on ``grid`` (rasterized on a miss).

        With a ``scene`` the layers are painted once on the miss and the painted volume is
        stored (a hit does not repaint); its ``counts`` gain ``scene_voxels_by_part``. With a
        bound ``texture`` (``scene.texture.BoundTexture``) the textured voxels are evaluated on
        the miss and stored as ``value.texture``. A coverage mask is local to a
        sampling operation, so its raster bypasses the shared cache.
        """
        key = raster_key(frame, parts, grid, scene, texture, self.track_element_labels)
        value = self._lookup(key) if coverage_required is None else None
        if value is None:
            labels = (
                tuple(
                    sorted(
                        set(self.track_element_labels).union(
                            () if texture is None else texture.mesh_labels
                        )
                    )
                )
                or None
            )
            value = rasterize_grid(
                frame,
                parts,
                grid,
                self.device,
                element_labels=labels,
                backend=self.raster_backend,
                guard_tets=self.guard_tets,
            )
            self.rasterisations += 1
            if scene is not None:
                if coverage_required is None:
                    painted, scene_counts = scene.paint(value.part_id, grid, frame)
                else:
                    painted, scene_counts = scene.paint(
                        value.part_id, grid, frame, coverage_required=coverage_required
                    )
                value = dataclasses.replace(
                    value,
                    part_id=painted,
                    native_replacement_labels=scene.native_replacement_labels,
                    layer_owned_myocardium=scene.layer_owned_myocardium,
                    counts={**value.counts, "scene_voxels_by_part": scene_counts},
                )
                self.paints += 1
            size = _nbytes(value.part_id)
            if texture is not None:
                voxels = texture.voxel_fields(value, frame, grid, scene, self.device)
                value = dataclasses.replace(
                    value,
                    elements=value.elements if self.track_element_labels else None,
                    texture=voxels,
                )
                size += voxels.nbytes()
            if value.elements is not None:
                size += _nbytes(*value.elements)
            if coverage_required is None:
                self._store(key, value, size)
        return value

    def velocity(self, frame, grid):
        """Cached ``flow.velocity_volume(frame.flow, grid)`` -> (velocity, has_flow)."""
        key = flow_key(frame, grid)
        value = self._lookup(key)
        if value is None:
            value = mr_flow.velocity_volume(frame.flow, grid, self.device)
            self.flow_resamples += 1
            self._store(key, value, _nbytes(*value))
        return value

    def flow_mask(self, frame, grid):
        """Read-only nearest saved-fluid mask; the full velocity entry can supply it.

        Mask-only storage has its own key, actual byte charge and the same LRU law.
        It cannot be returned as a full velocity entry to another acquisition.
        """
        if flow_key(frame, grid) in self._entries:
            return self.velocity(frame, grid)[1]
        key = flow_mask_key(frame, grid)
        value = self._lookup(key)
        if value is None:
            value = mask_volume(frame.flow, grid, self.device)
            self.flow_resamples += 1
            self._store(key, value, _nbytes(value))
        return value

    def stats(self):
        stats = {
            "hits": self.hits,
            "misses": self.misses,
            "evictions": self.evictions,
            "rasterisations": self.rasterisations,
            "flow_resamples": self.flow_resamples,
            "resident_bytes": self.resident_bytes,
            "budget_bytes": self.budget_bytes,
            "entries": len(self._entries),
        }
        if self.paints:  # unchanged keys for scene-free runs
            stats["scene_paints"] = self.paints
        return stats
