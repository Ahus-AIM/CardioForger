"""The scene painted on the plane of an echo view only.

An echo view needs the tissue class at the pixels of its fan. ``paint_plane`` paints the merged
scene (the scanner's own painters: native mesh raster, layers, vessels, sac) on an oriented slab of
three voxels (1 mm) whose middle layer is the plane of the view, once for every cine frame (the
saved state nearest to the frame's time). The three voxels let the passes that look at a voxel's
neighbors run (the circuits' margin of the lumens, the sac's content in the heart's envelope, see
``LayeredAnatomyLayer.plane_support``); the labels of the middle layer are the picture's.

Against the painted volume of the same scene the middle layer differs at interface pixels (the
slab's voxel centers lie on the plane, the volume's are axis-aligned neighbors of it).
"""

from pathlib import Path

import numpy as np

from cardioforger.components import echo_view_contract as contract
from cardioforger.components import echo_view_planes as ev

SPACING_M = 0.001
THICKNESS = 3
MARGIN_VOXELS = 2
OPEN_CAVITY_IDS = (*ev.CHAMBERS.values(), 2830, 2831)  # cavities and vessel blood


def middle_with_thin(part_id):
    """Middle layer of the slab, with the thin intraventricular parts of the adjacent layers
    (+-1 mm, inside the elevation beam) projected on it where the middle layer is blood or
    cavity."""
    middle = part_id[:, :, THICKNESS // 2].copy()
    open_ = np.isin(middle, OPEN_CAVITY_IDS)
    for layer in (0, THICKNESS - 1):
        near = part_id[:, :, layer]
        for pid in ev.THIN_IDS:
            middle[open_ & (near == pid)] = pid
    return middle


DRIFT_PERIOD_S = 5.0
DRIFT_ROTATION_DEG = 1.0
DRIFT_TRANSLATION_M = 0.001


def slab_grid(probe):
    """``(VoxelGrid, x0)``: the oriented slab of ``probe`` (voxel axes lateral, depth, elevation;
    the middle layer on the plane) and the lateral coordinate of its first voxel edge."""
    from cardioforger.imaging.volume import VoxelGrid

    sp = SPACING_M
    half = probe.depth_m * np.sin(np.deg2rad(min(probe.sector_deg / 2, 89.0)))
    nx = int(np.ceil(2 * half / sp)) + 2 * MARGIN_VOXELS
    nz = int(np.ceil(probe.depth_m / sp)) + 2 * MARGIN_VOXELS
    x0 = -nx * sp / 2
    z0 = -MARGIN_VOXELS * sp
    rotation = np.stack([probe.lateral, probe.axis, probe.elevation], 1)
    origin = (
        probe.origin + x0 * probe.lateral + z0 * probe.axis - (THICKNESS / 2) * sp * probe.elevation
    )
    grid = VoxelGrid(
        tuple(origin.tolist()), sp, (nx, nz, THICKNESS), tuple(tuple(r) for r in rotation.tolist())
    )
    return grid, x0, z0


def _unit(v):
    return v / np.linalg.norm(v)


def probe_drift(probe, times_s, seed):
    """``(probes, record)``: the probe at every cine time with a slow hand drift (breathing, uneven
    pressure), seeded. A rotation about a random unit axis through the apex by
    ``DRIFT_ROTATION_DEG * sin(2 pi (t + t0) / 5 s + phi_r)`` and a translation along a random unit
    direction by ``DRIFT_TRANSLATION_M * sin(2 pi (t + t0) / 5 s + phi_t)``; ``t0`` in [0, 5) s is a
    random offset so that each view samples a random part of the cycle (the loop jumps at its wrap).
    The record holds the draws and the pose at every frame."""
    rng = np.random.default_rng(seed)
    rot_axis = _unit(rng.normal(size=3))
    direction = _unit(rng.normal(size=3))
    phi_r, phi_t = (float(v) for v in rng.uniform(0, 2 * np.pi, 2))
    t0 = float(rng.uniform(0, DRIFT_PERIOD_S))
    probes, frames = [], []
    kx = np.array(
        [
            [0, -rot_axis[2], rot_axis[1]],
            [rot_axis[2], 0, -rot_axis[0]],
            [-rot_axis[1], rot_axis[0], 0],
        ]
    )
    for t in np.asarray(times_s, float):
        phase = 2 * np.pi * (t + t0) / DRIFT_PERIOD_S
        angle = np.deg2rad(DRIFT_ROTATION_DEG) * np.sin(phase + phi_r)
        shift = DRIFT_TRANSLATION_M * np.sin(phase + phi_t)
        rot = np.eye(3) + np.sin(angle) * kx + (1 - np.cos(angle)) * kx @ kx
        axis = _unit(rot @ probe.axis)
        lateral = rot @ probe.lateral
        lateral = _unit(lateral - axis * (lateral @ axis))
        moved = ev.Probe(
            probe.origin + shift * direction, axis, lateral, probe.depth_m, probe.sector_deg,
            probe.depth_min_m,
        )  # fmt: skip
        probes.append(moved)
        frames.append(
            {
                "t_s": round(float(t), 4),
                "rotation_deg": round(float(np.rad2deg(angle)), 4),
                "translation_mm": round(float(1000 * shift), 4),
                "origin_mm": (1000 * moved.origin).round(3).tolist(),
                "axis": moved.axis.round(5).tolist(),
                "lateral": moved.lateral.round(5).tolist(),
            }
        )
    record = {
        "seed": int(seed),
        "period_s": DRIFT_PERIOD_S,
        "rotation_amplitude_deg": DRIFT_ROTATION_DEG,
        "translation_amplitude_mm": 1000 * DRIFT_TRANSLATION_M,
        "rotation_axis": rot_axis.round(5).tolist(),
        "translation_direction": direction.round(5).tolist(),
        "phase_rotation_rad": round(phi_r, 5),
        "phase_translation_rad": round(phi_t, 5),
        "t0_s": round(t0, 5),
        "frames": frames,
    }
    return probes, record


class PlaneLabels:
    """Part ids on the plane of a view for every frame (``labels``: (T, nx, nz) uint16), with the
    interface of a volume that ``echo_view_mesh.draw_frame`` and ``echo_view_planes.fan_metrics``
    read: ``ids``/``classes`` at points of the plane, the class table, the voxel size."""

    def __init__(self, probe, labels, x0, z0, times_s, parts, probes=None):
        self.probe = probe
        self.probes = list(probes) if probes is not None else [probe] * len(labels)
        self.labels = labels
        self.x0, self.z0 = x0, z0
        self.times = np.asarray(times_s, float)
        self.parts = parts
        self.lut = ev.class_table(parts)
        self.spacing = SPACING_M

    @property
    def phases(self):
        return len(self.labels)

    def ids(self, phase, points):
        probe = self.probes[phase]
        rel = np.asarray(points, float) - probe.origin
        x = rel @ probe.lateral
        z = rel @ probe.axis
        e = rel @ probe.elevation
        ix = np.floor((x - self.x0) / self.spacing).astype(np.int64)
        iz = np.floor((z - self.z0) / self.spacing).astype(np.int64)
        n = self.labels.shape[1:]
        ok = (ix >= 0) & (ix < n[0]) & (iz >= 0) & (iz < n[1]) & (abs(e) <= self.spacing / 2 + 1e-6)
        out = self.labels[phase][np.clip(ix, 0, n[0] - 1), np.clip(iz, 0, n[1] - 1)]
        return np.where(ok, out, ev.OUTSIDE).astype(np.uint16)

    def classes(self, phase, points):
        return self.lut[self.ids(phase, points)]


class PlaneEnvelope:
    """``LayeredAnatomyLayer.plane_support`` of a scene query: the heart's envelope of a frame (the
    native heart voxels, the root lumens left out, holes filled, eroded by a voxel, from the heart
    box of ``echo_view_heart.SceneQuery``) on the voxels of a slab."""

    def __init__(self, query):
        self.query = query

    def envelope(self, grid, frame):
        q = self.query
        k = next(i for i, f in enumerate(q.frames) if f is frame or f.time_s == frame.time_s)
        centres = grid.world_centres(q.device).reshape(-1, 3).cpu().numpy()
        ix = np.floor((centres - q.origin) / q.spacing).astype(np.int64)
        ok = ((ix >= 0) & (ix < np.asarray(q.shape))).all(1)
        inside = np.zeros(len(centres), bool)
        ix = ix[ok]
        inside[ok] = q.envelopes[k][ix[:, 0], ix[:, 1], ix[:, 2]]
        return inside.reshape(grid.shape)


def cache_key(identity, probes, frame_keys, press=None):
    """Use unrounded geometry. The public millimetre record is for display."""
    probes = probes if isinstance(probes, (list, tuple)) else [probes]
    poses = [p.geometry() for p in probes]
    deformation = (
        None if press is None else (press.depth_m, press.skin.tolist(), press.axis.tolist())
    )
    return contract.digest(
        contract.source_digest("plane"), identity, poses, deformation, list(frame_keys)
    )[:20]


def paint_plane(query, probe, folder=None, identity=None, say=print, probes=None, press=None):
    """``PlaneLabels`` of ``probe`` at the frames of ``query`` (read back from ``folder`` when the
    same plane of the same scene and states was painted before); ``probes`` (one per frame) paints
    every frame on its own plane (the drift of a hand-held probe); ``press`` (an
    ``echo_view_press.TissuePress``) deforms the chest about the probe."""
    probes = list(probes) if probes is not None else [probe] * len(query.frames)
    return paint_planes(query, {"view": (probe, probes, press)}, folder, identity, say)["view"]


def paint_planes(query, jobs, folder=None, identity=None, say=print):
    """``{name: PlaneLabels}`` of the planes ``jobs`` = ``{name: (probe, probes, press)}``
    (``press`` an ``echo_view_press.TissuePress`` or None), painted frame
    by frame: every frame's scene state (the vessel scene, the coronary controls, the frame's
    pericardial and accommodation fields, which the layers keep for the last frame) is built once
    and used for the slab of every view before the next frame is taken. A plane whose labels are
    on disk (same scene, states, probes and painter version) is read back and not painted."""
    import torch

    key_of = {n: cache_key(identity, j[1], query.frame_keys, j[2]) for n, j in jobs.items()}
    result, todo = {}, []
    for name, (probe, probes, _) in jobs.items():
        target = None if folder is None else Path(folder) / f"{key_of[name]}.npz"
        if target is not None and target.is_file():
            grid, x0, z0 = slab_grid(probe)
            with np.load(target) as z:
                result[name] = PlaneLabels(
                    probe, z["labels"], x0, z0, query.times, query.parts, probes
                )
        else:
            todo.append(name)
    if not todo:
        return result
    layer, scene, parts, cache = query.layer, query.prepared.scene, query.prepared.parts, None
    cache = query.prepared.cache
    layer.plane_support = PlaneEnvelope(query)
    labels = {name: [] for name in todo}
    try:
        with torch.no_grad():
            for k, frame in enumerate(query.frames):
                for name in todo:
                    grid, _, _ = slab_grid(jobs[name][1][k])
                    none = torch.zeros(grid.shape, dtype=torch.bool, device=query.device)
                    raster = cache.get(frame, parts, grid, scene, coverage_required=none)
                    labels[name].append(
                        middle_with_thin(raster.part_id.cpu().numpy().astype(np.uint16))
                    )
                    del raster
                    cache.clear()
    finally:
        layer.plane_support = None
    for name in todo:
        probe, probes, press = jobs[name]
        stack = np.stack(labels[name])
        if press is not None:
            from cardioforger.components import echo_view_press as ep

            _, x0, z0 = slab_grid(probe)
            ep.deform_labels(query, stack, x0, z0, SPACING_M, probes, press)
        if folder is not None:
            target = Path(folder) / f"{key_of[name]}.npz"
            target.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(target.with_suffix(".tmp.npz"), labels=stack)
            target.with_suffix(".tmp.npz").replace(target)
        _, x0, z0 = slab_grid(probe)
        result[name] = PlaneLabels(probe, stack, x0, z0, query.times, query.parts, probes)
    return result
