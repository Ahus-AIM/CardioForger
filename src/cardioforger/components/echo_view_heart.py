"""The heart of a merged scene for the echo-view search, without a painted volume.

The probe planes of the echo views are found on the heart's own data and a few chest queries; the
scene is painted only on the planes of the views (``echo_view_slab``). ``SceneQuery`` answers the
questions of ``echo_view_planes`` (landmarks, plane sections of chambers and valves, the aortic
root, the window rules) from

* the native mesh raster of the heart box at each cine frame (``rasterize_grid`` of the saved state
  nearest to the frame's time: tetrahedra and closed cavity surfaces, no scene layer), opened and
  relabeled exactly as the scene's own pass does it (``open_native_raster``: root wall beyond the
  aortic collar, the blood of the roots);
* the valve shells of the same saved state (the leaflets, sampled on the triangles);
* the vessel tubes of the scene in a ball about the aortic valve (the scene's point query
  ``owners``: no painted raster);
* the scene's point query ``owners`` along candidate beams and on a coarse lattice of the chest for
  the patient axes: lung, bone, liver, air and skin, the sac, the vessels.

The scene is never painted on a volume here. Frames are the saved states (500 Hz) nearest to the
cine times, not interpolated.
"""

import numpy as np

from cardioforger.components import echo_view_planes as ev

BOX_MARGIN_M = 0.040
"""Margin of the heart box about the nodes of the heart's muscle and valve blocks: it holds the
aortic root ball (``echo_view_planes.ROOT_RADIUS_M``) about the valve."""
SPACING_M = 0.001
LEAFLET_SAMPLE_M = 0.0005
CHEST_SPACING_M = 0.002
CHEST_BOX_LOW_M = (-0.14, -0.15, -0.15)
CHEST_BOX_HIGH_M = (0.10, 0.11, 0.13)
"""The chest lattice for the patient axes and the xiphoid: the size of the box the volume path
painted about the heart (240 x 260 x 280 mm), at 2 mm."""


def saved_state_frames(record, parts, times_s):
    """The ``ImagingFrame`` of the saved state nearest to each of ``times_s`` (the beat is saved at
    500 Hz; the frames are not interpolated)."""
    from cardioforger.imaging import frames as imaging_frames

    record_times = np.asarray(record.times, float)
    indices = [int(np.argmin(abs(record_times - t))) for t in times_s]
    return [
        imaging_frames.beat_frame_to_imaging(
            record, i, parts.node_count, parts.mesh_identity, velocities=False
        )
        for i in indices
    ]


def sample_triangles(vertices, triangles, step_m=LEAFLET_SAMPLE_M):
    """Points (N, 3) that cover the triangles with a barycentric lattice of pitch ``step_m``."""
    corners = vertices[triangles]
    edge = np.max(
        [np.linalg.norm(corners[:, i] - corners[:, (i + 1) % 3], axis=1) for i in range(3)], axis=0
    )
    divisions = np.maximum(np.ceil(edge / step_m).astype(int), 1)
    out = []
    for m in np.unique(divisions):
        sel = corners[divisions == m]
        i, j = np.meshgrid(np.arange(m + 1), np.arange(m + 1), indexing="ij")
        keep = (i + j) <= m
        w1, w2 = i[keep] / m, j[keep] / m
        w0 = 1.0 - w1 - w2
        weights = np.stack([w0, w1, w2], 1)  # (P, 3)
        out.append(np.einsum("pk,tkd->tpd", weights, sel).reshape(-1, 3))
    return np.concatenate(out) if out else np.zeros((0, 3))


class SceneQuery:
    """What the view search needs of a merged scene (the interface ``echo_view_planes`` expects of a
    volume): ids at points, voxel sets of a part, counts, the parts table. ``rasters[k]`` is the
    heart box at frame ``k``."""

    def __init__(self, prepared, shell, frames, parts_table, device, a4c_centre_m):
        """``frames``: the ``ImagingFrame`` of every cine frame (``saved_state_frames``)."""
        import torch

        self.prepared, self.shell = prepared, shell
        self.frames = list(frames)
        self.times = np.array([f.time_s for f in self.frames], float)
        self.frame_keys = [f.source_identity for f in self.frames]
        self.parts = parts_table
        self.lut = ev.class_table(parts_table)
        self.spacing = SPACING_M
        self.device = device
        self.layer = next(item for item in prepared.scene.layers if hasattr(item, "_root_lumens"))
        # Moving plane grids are used once. Keeping their coordinates also pins
        # each frame's vessel state, which is outside the tensor cache budget.
        self.layer.static_memo_chunk = 0
        self._torch = torch
        self.origin = None
        centre = np.asarray(a4c_centre_m, float)
        self.chest_box = (centre + CHEST_BOX_LOW_M, centre + CHEST_BOX_HIGH_M)
        self._chest = None
        self._scene = None
        self.rasters = []
        self.envelopes = []
        self.shell_surfaces = []
        self._points = {}
        self._build()

    # ------------------------------------------------------------------------------ building
    def _box(self):
        parts = self.prepared.parts
        cells = parts.cells.cpu().numpy()
        labels = parts.labels.cpu().numpy()
        nodes = np.unique(cells[np.isin(labels, ev.MUSCLE_AND_VALVES)])
        stack = np.stack([f.positions_m[nodes] for f in self.frames])
        low = stack.min((0, 1)) - BOX_MARGIN_M
        high = stack.max((0, 1)) + BOX_MARGIN_M
        low = np.floor(low / SPACING_M) * SPACING_M
        shape = tuple(int(n) for n in np.ceil((high - low) / SPACING_M))
        return low, shape

    def _build(self):
        from cardioforger.imaging.volume import VoxelGrid, rasterize_grid

        torch = self._torch
        low, shape = self._box()
        self.origin = low
        self.shape = shape
        grid = VoxelGrid(tuple(low.tolist()), SPACING_M, shape)
        self.grid = grid
        parts = self.prepared.parts
        with torch.no_grad():
            for frame in self.frames:
                native = rasterize_grid(frame, parts, grid, self.device).part_id
                opened = self.layer.open_native_raster(native, grid, frame)
                raster = opened.cpu().numpy().astype(np.uint16)
                surfaces = self.shell.sample(
                    float(frame.time_s), frame.positions_m, policy="linear"
                )
                self.envelopes.append(self._envelope(native, grid, frame))
                self._paint_leaflets(raster, surfaces)
                self._paint_aortic_tube(raster, frame, surfaces)
                self.rasters.append(raster)
                self.shell_surfaces.append(surfaces)
                del native, opened

    def _envelope(self, native, grid, frame):
        """The heart's envelope of the frame on the heart box (``heart_envelope.envelope``: the
        native heart voxels without the native root lumens, holes filled, eroded by a voxel)."""
        from cardioforger.imaging import parts as mp
        from cardioforger.imaging.scene import heart_envelope as he

        heart = mp.ids_in(native.cpu().numpy(), he.HEART_NATIVE_IDS)
        roots = self.layer.native_root_lumen_volume(grid, frame)
        if roots is not None:
            heart &= ~roots.cpu().numpy().reshape(heart.shape)
        return he.envelope(heart)

    def _voxels(self, points):
        ix = np.floor((points - self.origin) / SPACING_M).astype(np.int64)
        ok = ((ix >= 0) & (ix < np.asarray(self.shape))).all(1)
        return ix[ok]

    def _paint_leaflets(self, raster, surfaces):
        for surface in surfaces:
            if surface.name not in ev.LEAFLETS:
                continue
            ix = self._voxels(sample_triangles(surface.vertices_m, surface.triangles))
            raster[ix[:, 0], ix[:, 1], ix[:, 2]] = ev.LEAFLETS[surface.name]

    def _paint_aortic_tube(self, raster, frame, surfaces):
        """The vessel tubes of the scene (aortic wall and lumen beyond the collar) in the ball of
        ``ROOT_RADIUS_M`` about the aortic valve, where the opened native raster holds nothing: the
        scene's own point query, not a painted raster."""
        aortic = next(s for s in surfaces if s.name == "aortic")
        centre = aortic.vertices_m.mean(0)
        r = ev.ROOT_RADIUS_M + 0.004
        lo = np.floor((centre - r - self.origin) / SPACING_M).astype(int).clip(0)
        hi = np.ceil((centre + r - self.origin) / SPACING_M).astype(int).clip(max=self.shape)
        axes = [np.arange(a, b) for a, b in zip(lo, hi, strict=True)]
        ii = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
        free = raster[ii[:, 0], ii[:, 1], ii[:, 2]] == 0
        ii = ii[free]
        points = self.origin + (ii + 0.5) * SPACING_M
        near = np.linalg.norm(points - centre, axis=1) < r
        ii, points = ii[near], points[near]
        if not len(points):
            return
        owner = self.owner_ids(points, frame)
        keep = np.isin(owner, (3003, 2830))
        raster[ii[keep, 0], ii[keep, 1], ii[keep, 2]] = owner[keep].astype(np.uint16)

    # ----------------------------------------------------------------------- point queries
    def owner_ids(self, points, frame):
        """The scene's part ids at ``points`` (N, 3) for the layered anatomy at ``frame`` (chest,
        sac, vessels, fat: what the scene holds where the native heart holds nothing)."""
        torch = self._torch
        positions = self.layer._frame_positions(frame)
        out = []
        with torch.no_grad():
            for start in range(0, len(points), 1 << 21):
                chunk = torch.as_tensor(points[start : start + (1 << 21)], device=self.device)
                out.append(self.layer.owners(chunk, positions).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.int32)

    def heart_ids(self, phase, points):
        """Part ids of the heart box at ``points`` (…, 3); 0 outside the box and where the box holds
        nothing."""
        points = np.asarray(points, float)
        ix = np.floor((points - self.origin) / SPACING_M).astype(np.int64)
        ok = ((ix >= 0) & (ix < np.asarray(self.shape))).all(-1)
        ix = np.clip(ix, 0, np.asarray(self.shape) - 1)
        out = self.rasters[phase][ix[..., 0], ix[..., 1], ix[..., 2]]
        return np.where(ok, out, 0).astype(np.uint16)

    def chest_ids(self, points):
        """Part ids of the chest alone (skin, bone, lung, liver, ...) at ``points`` (N, 3);
        negative where the chest model holds nothing. Frame independent and cheap: no vessel, sac
        or fat layers, which the view search does not need outside the heart box."""
        torch = self._torch
        out = []
        with torch.no_grad():
            for start in range(0, len(points), 1 << 21):
                chunk = torch.as_tensor(points[start : start + (1 << 21)], device=self.device)
                code = self.layer._chest_class(chunk)
                out.append(self.layer._code_to_part[code.long()].cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.int64)

    def scene_lattice(self):
        """``(origin, uint16 part ids)``: the scene's point query (chest, sac, fat, vessels) on a
        1 mm lattice of ``chest_box`` at end diastole, built once per heart. What the view search
        reads outside the heart box: the window rules (skin, bone, lung, liver) see the scene's
        carved lung and sac, as the volume path's painted box did, while the heart itself comes from
        the per-frame heart box. The layers it holds move little over the beat; the search reads
        them at end diastole."""
        if self._scene is None:
            low, high = (np.asarray(v, float) for v in self.chest_box)
            shape = np.round((high - low) / SPACING_M).astype(int)
            frame = self.frames[
                int(np.argmax([self.count(t, ev.CHAMBERS["LV"]) for t in range(self.phases)]))
            ]
            out = np.zeros(shape, np.uint16)
            axes = [low[a] + (np.arange(shape[a]) + 0.5) * SPACING_M for a in range(3)]
            step = max(1, (1 << 21) // int(shape[1] * shape[2]))
            for i in range(0, shape[0], step):
                block = np.stack(
                    np.meshgrid(axes[0][i : i + step], axes[1], axes[2], indexing="ij"), -1
                ).reshape(-1, 3)
                owned = self.owner_ids(block, frame)
                out[i : i + step] = np.where(owned >= 0, owned, ev.OUTSIDE).reshape(
                    -1, shape[1], shape[2]
                )
            self._scene = (low, out)
        return self._scene

    def ids(self, phase, points):
        """Part ids for the view search at ``points`` (...,3): the heart box where it holds a part,
        else the end-diastolic scene lattice (``scene_lattice``), the chest's own class beyond."""
        points = np.asarray(points, float)
        flat = points.reshape(-1, 3)
        out = self.heart_ids(phase, flat).astype(np.int64)
        need = (out == 0) | (out == 60) | (out == 61)
        if need.any():
            low, lattice = self.scene_lattice()
            rest = flat[need]
            ix = np.floor((rest - low) / SPACING_M).astype(np.int64)
            inside = ((ix >= 0) & (ix < np.asarray(lattice.shape))).all(1)
            got = np.empty(len(rest), np.int64)
            got[inside] = lattice[tuple(ix[inside].T)]
            if (~inside).any():
                chest = self.chest_ids(rest[~inside])
                got[~inside] = np.where(chest >= 0, chest, ev.OUTSIDE)
            out[need] = got
        return out.reshape(points.shape[:-1]).astype(np.uint16)

    def classes(self, phase, points):
        return self.lut[self.ids(phase, points)]

    def heart_classes(self, phase, points):
        return self.lut[self.heart_ids(phase, points)]

    # ----------------------------------------------------------------------- voxel sets
    @property
    def phases(self):
        return len(self.rasters)

    def _mask(self, phase, ids):
        ids = (ids,) if np.isscalar(ids) else tuple(ids)
        arr = self.rasters[phase]
        mask = arr == ids[0]
        for i in ids[1:]:
            mask |= arr == i
        return mask

    def voxel_points(self, phase, ids):
        """Centers (N, 3) of the voxels of part ``ids`` (int or tuple) in the heart box at
        ``phase`` (cached)."""
        key = (phase, (ids,) if np.isscalar(ids) else tuple(ids))
        if key not in self._points:
            ix = np.argwhere(self._mask(phase, ids))
            self._points[key] = self.origin + (ix + 0.5) * SPACING_M
        return self._points[key]

    def count(self, phase, ids):
        return int(self._mask(phase, ids).sum())

    # ------------------------------------------------------------------- the chest lattice
    def chest_lattice(self):
        """``(points, ids)`` of the chest alone (its classes, no heart, sac or vessel) on a 2 mm
        lattice of ``chest_box`` (the box the volume path painted: ``CHEST_BOX_LOW_M`` to
        ``CHEST_BOX_HIGH_M`` about the a4c plane center): what the patient axes and the xiphoid are
        read from. Frame independent."""
        torch = self._torch
        if self._chest is None:
            low, high = (np.asarray(v, float) for v in self.chest_box)
            n = np.round((high - low) / CHEST_SPACING_M).astype(int)
            axes = [low[a] + (np.arange(n[a]) + 0.5) * CHEST_SPACING_M for a in range(3)]
            pts = np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, 3)
            ids = []
            with torch.no_grad():
                for start in range(0, len(pts), 1 << 21):
                    chunk = torch.as_tensor(pts[start : start + (1 << 21)], device=self.device)
                    code = self.layer._chest_class(chunk)
                    ids.append(self.layer._code_to_part[code.long()].cpu().numpy())
            self._chest = (pts, np.concatenate(ids))
        return self._chest

    def chest_part(self, select):
        """``(centroid, part ids, points)`` of the chest lattice voxels of the parts whose name
        satisfies ``select``; ``None`` when there is none."""
        points, ids = self.chest_lattice()
        names = {int(k): v["name"] for k, v in self.parts.items()}
        pids = [p for p in np.unique(ids) if select(names.get(int(p), ""))]
        if not pids:
            return None
        mask = np.isin(ids, pids)
        return points[mask].mean(0), pids, points[mask]
