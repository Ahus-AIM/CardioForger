"""A part-id volume with the interface of the echo-view scene query, for the synthetic tests."""

import numpy as np

from cardioforger.components.echo_view_planes import OUTSIDE, class_table


class Volume:
    """Part ids on a regular grid (axes x, y, z of the scene), one volume per phase."""

    def __init__(self, part_id, origin_m, spacing_m, times_s, parts):
        self.part_id = part_id  # (T, nx, ny, nz) uint16
        self.origin = np.asarray(origin_m, float)
        self.spacing = float(spacing_m)
        self.times = np.asarray(times_s, float)
        self.parts = parts
        self.lut = class_table(parts)
        self.shape = part_id.shape[1:]
        self._points = {}

    @property
    def phases(self):
        return len(self.part_id)

    def index(self, points):
        """Integer voxel indices (…, 3) and the in-box mask of world ``points`` (…, 3)."""
        ix = np.floor((np.asarray(points, float) - self.origin) / self.spacing).astype(np.int64)
        ok = ((ix >= 0) & (ix < np.asarray(self.shape))).all(-1)
        return ix, ok

    def ids(self, phase, points):
        """Part ids at world ``points`` (…, 3); OUTSIDE outside the box."""
        ix, ok = self.index(points)
        ix = np.clip(ix, 0, np.asarray(self.shape) - 1)
        out = self.part_id[phase][ix[..., 0], ix[..., 1], ix[..., 2]]
        return np.where(ok, out, OUTSIDE)

    def classes(self, phase, points):
        return self.lut[self.ids(phase, points)]

    def _mask(self, phase, ids):
        ids = (ids,) if np.isscalar(ids) else tuple(ids)
        arr = self.part_id[phase]
        mask = arr == ids[0]
        for i in ids[1:]:
            mask |= arr == i
        return mask

    def voxel_points(self, phase, ids):
        """Centers (N, 3) of the voxels of part ``ids`` (int or tuple) in ``phase`` (cached)."""
        key = (phase, (ids,) if np.isscalar(ids) else tuple(ids))
        if key not in self._points:
            ix = np.argwhere(self._mask(phase, ids))
            self._points[key] = self.origin + (ix + 0.5) * self.spacing
        return self._points[key]

    def count(self, phase, ids):
        return int(self._mask(phase, ids).sum())

    # the interface the heart-box and chest queries of ``echo_view_heart.SceneQuery`` add
    heart_ids = ids

    def heart_classes(self, phase, points):
        return self.lut[self.heart_ids(phase, points)]

    def chest_part(self, select):
        return None
