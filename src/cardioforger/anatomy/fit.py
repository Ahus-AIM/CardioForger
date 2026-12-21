"""``cardioforger fit-anatomy``: the fast fit that places the simulated heart in a prepared chest.

Inputs: a chest asset (``chest_asset``), the native case, the saved run and the source time of a
heart that is already at its scale. Output: a ``fitted-anatomical-model-v2`` (``model_v2``) and a
fit report with the time of every step. Everything that depends only on the chest is in the asset;
the fit places the heart (``pose_fit``), carries the CT vessels and the yielding chest onto it by
the accommodation of the mediastinum (``accommodation_fit``, ``vessel_layer``), composes the
pericardium through one narrow
call (``pericardial_composition``) and bakes the compatibility volumes from the layered scene
(``layered_scene``).

Coordinates: native metres (``x_m``) -> nominal placement of the asset -> chest millimetres (CT
RAS) -> rigid pose of the position. Fits are in float64 or float32 on one CUDA device.
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import numpy as np

# Owner decision: the NVIDIA kernel compile cache holds 4 GiB (the 1 GiB default
# was full, so kernels were recompiled in every process). Set before anything initializes CUDA; an
# explicit value in the environment wins.
os.environ.setdefault("CUDA_CACHE_MAXSIZE", "4294967296")

import torch

from cardioforger.anatomy import accommodation, pose_checks
from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy import native_ports as npt
from cardioforger.anatomy import pericardium_v2_prepare as P
from cardioforger.anatomy import pose_fit as pf
from cardioforger.anatomy.accommodation import yielding_codes
from cardioforger.anatomy.accommodation_fit import accommodate
from cardioforger.anatomy.accommodation_inputs import accommodation_inputs
from cardioforger.anatomy.accommodation_store import FORMAT as ACCOMMODATION_FORMAT
from cardioforger.anatomy.accommodation_store import load_position, plain, save_position
from cardioforger.anatomy.chest_asset import ChestAsset
from cardioforger.anatomy.fixed_sac import SacField
from cardioforger.anatomy.layered_scene import (
    LayeredScene,
    PericardialLayer,
    Transform,
    WindowOverride,
    grid_clip_box,
    make_vessel_scene,
)
from cardioforger.anatomy.model import _digest
from cardioforger.anatomy.model_v2 import (
    CONTEXT_FORMAT,
    FORMAT,
    context_identity,
)
from cardioforger.anatomy.native_exclusion import EXCLUDED_CODES, NativeExclusion
from cardioforger.anatomy.native_exclusion import VEIN_PORTS as EXCLUDED_VEINS
from cardioforger.anatomy.native_layer import LEAFLET_ORDER, NativeLayer
from cardioforger.anatomy.pericardial_composition import eligibility_codes
from cardioforger.anatomy.swept_envelope import SweptEnvelope
from cardioforger.anatomy.vessel_layer import VesselLayer
from cardioforger.core.hashing import file_sha256

SOURCE_TOLERANCE_S = 1e-8
SWEEP_WINDOW_S = (0.2, 1.0, 0.04)
"""Beat window (start, end, step) of the frames whose heart the ``ct_mr`` pose must keep clear of
the non-yielding obstacles: the window of the moving-frame audit (``moving_audit``)."""
AORTA_COLLAR_MM = 25.0
"""Station (mm above the valve plane along the native root) of the collar where the aortic tube
starts, just above the sinotubular junction; ``None``: the tube starts at the distal ring of the
full native root. Round 6, ``model-r10-*``: with the length rule the full native root gives a tube
of 72 mm turning 149 degrees at a radius of curvature over lumen radius of 0.97 (the patient's
own 1.14), the collar one of 22 mm turning 23 degrees at 1.65."""


class Timer:
    """Wall seconds per named step (CUDA synchronized)."""

    def __init__(self, device):
        self.device, self.seconds, self.start = device, {}, time.perf_counter()

    @contextmanager
    def step(self, name):
        torch.cuda.synchronize(self.device)
        t = time.perf_counter()
        try:
            yield
        finally:
            torch.cuda.synchronize(self.device)
            self.seconds[name] = self.seconds.get(name, 0.0) + time.perf_counter() - t

    def total(self):
        return time.perf_counter() - self.start


def gpu_load():
    """nvidia-smi rows of all GPUs (index, utilisation, memory): the concurrent-load record."""
    try:
        return subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=index,utilization.gpu,memory.used",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=10,
        ).splitlines()
    except Exception as error:
        return [f"unavailable: {error}"]


# ------------------------------------------------------------------------------ native input
def sweep_window(time_s, relative=None):
    """``(start, end, step)`` s of the swept frames: ``SWEEP_WINDOW_S`` (the record's own clock,
    beat 1) by default, or with ``relative = (before, after, step)`` the window around the source
    frame, ``(time_s - before, time_s + after, step)``, which follows the frame of a later beat."""
    if relative is None:
        return SWEEP_WINDOW_S
    before, after, step = (float(v) for v in relative)
    if before < 0 or after <= 0 or step <= 0:
        raise ValueError("The relative sweep window needs before >= 0, after > 0 and step > 0")
    return (time_s - before, time_s + after, step)


class FramePositions:
    """Node positions (float64, metres) of the saved frames of one record, read once each (only the
    ``position`` array: ``BeatRecord.positions``). Callable with a frame index; safe to call from
    the sweep thread and the main thread. The arrays are shared: callers do not modify them."""

    def __init__(self, record):
        self.record, self._frames, self._lock = record, {}, threading.Lock()

    def __call__(self, index):
        index = int(index)
        with self._lock:
            if index not in self._frames:
                self._frames[index] = self.record.positions(index)
            return self._frames[index]


def load_native(case_dir, run_dir, time_s, device, window=SWEEP_WINDOW_S):
    """Case, run, the source frame, ports, geometry and the native layer of one saved frame.

    ``window``: ``(start, end, step)`` s of the frames swept for the clearance (``sweep_window``);
    it has to lie inside the saved record."""
    from cardioforger.core.beat_record import display_arrays
    from cardioforger.imaging.inputs import load_inputs
    from cardioforger.imaging.materials import default_config_path, load_role_assignment

    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    case, record, parts = load_inputs(str(run_dir), str(case_dir), roles, "cpu")
    times = np.asarray(record.times)
    index = int(np.argmin(abs(times - time_s)))
    if abs(times[index] - time_s) > SOURCE_TOLERANCE_S:
        raise ValueError("The fit requires an actual saved frame time")
    # the default window keeps its earlier reading (frames beyond the saved record map to its
    # last frame); a window asked for explicitly must lie inside the record
    if tuple(window) != tuple(SWEEP_WINDOW_S) and (
        window[0] < times[0] - SOURCE_TOLERANCE_S or window[1] > times[-1] + SOURCE_TOLERANCE_S
    ):
        raise ValueError(
            f"The sweep window {tuple(window)} s leaves the saved record "
            f"({times[0]:.3f}-{times[-1]:.3f} s)"
        )
    arrays = display_arrays(record.frame(index), record.static)
    positions = np.asarray(arrays["position"], np.float64)
    # the swept frames are read while the ports, geometry and native layer are built; every later
    # reader of a frame's node positions (tube heart data, accommodation) takes the same cache
    frame_positions = FramePositions(record)
    sweep_index = sorted({int(np.argmin(abs(times - t))) for t in np.arange(
        window[0], window[1] + 1e-9, window[2]
    )} | {index})  # fmt: skip
    pool = ThreadPoolExecutor(1)
    sweep = pool.submit(lambda: [frame_positions(i) for i in sweep_index])
    pool.shutdown(wait=False)
    ports = npt.define_ports_from_parts(parts)
    frames = ports.measure(ports.select(positions)[None], ports.select(positions), device=device)
    port_data = {}
    for j, name in enumerate(ports.names):
        a = frames.at(0, name)
        port_data[name] = {
            "centre_m": a["centre"],
            "axis": a["axis"],
            "axes": a["axes"],
            "radius_lumen_m": a["radius_lumen"],
            "wall_m": a["wall"],
            "ellipticity": float(frames.data["ellipticity"][0, j]),
        }
    mitral = np.asarray(arrays["valve_mitral_position_m"], np.float64).mean(0)
    geometry = pf.NativeGeometry.build(parts, positions, mitral, port_data)
    shells = {
        n: (
            arrays[f"valve_{n}_position_m"],
            arrays[f"valve_{n}_triangles"],
            arrays[f"valve_{n}_triangle_thickness_m"],
        )
        for n in LEAFLET_ORDER
    }
    from cardioforger.imaging import native_vein_roots

    roots = native_vein_roots.roots_of(parts)  # None: the veins are stubs (label 38 and 39)
    rim_centres = {name: port_data[name]["centre_m"] for name in EXCLUDED_VEINS}
    if roots is None:
        excluded = NativeExclusion.build(
            parts.cells.detach().cpu().numpy(), parts.labels.detach().cpu().numpy(), positions,
            rim_centres,
        )  # fmt: skip
    else:  # native vein roots: only the lumen pieces are left out (wall tubes: nothing), the tube
        # wall stays native
        excluded = NativeExclusion.build_roots(
            parts.labels.detach().cpu().numpy(), positions, rim_centres, roots
        )
    layer = NativeLayer(parts, positions, shells, excluded=excluded, device=device)
    return SimpleNamespace(
        case=case, record=record, frame_positions=frame_positions, parts=parts, arrays=arrays,
        index=index,
        time_s=float(times[index]), excluded=excluded,
        ports=ports, frames=frames, geometry=geometry, layer=layer, case_dir=Path(case_dir),
        run_dir=Path(run_dir), positions=positions, sweep=sweep,
        sweep_times_s=[float(times[i]) for i in sweep_index], sweep_window_s=tuple(window),
    )  # fmt: skip


def _cavity_surface(frames, triangles):
    """``(nodes [F, K, 3], triangles [T, 3] local)`` of one closed cavity surface."""
    t = np.asarray(triangles.cpu() if hasattr(triangles, "cpu") else triangles)
    ids, local = np.unique(t.ravel(), return_inverse=True)
    return np.stack([f[ids] for f in frames]), local.reshape(-1, 3)


def envelope_nodes(native):
    """Node ids of the outer surface of the model's heart: the free faces of the rigid-transport
    cells (``pose_fit.RIGID_LABELS``) without the venous stubs that the model leaves out (the
    label-38 plugs)."""
    from cardioforger.anatomy.pose_fit import RIGID_LABELS

    cells = native.parts.cells.detach().cpu().numpy()
    labels = native.parts.labels.detach().cpu().numpy()
    solid = cells[np.isin(labels, RIGID_LABELS) & native.excluded.keep_mask(len(cells))]
    faces = np.concatenate([solid[:, [1, 2, 3]], solid[:, [0, 2, 3]], solid[:, [0, 1, 3]],
                            solid[:, [0, 1, 2]]])  # fmt: skip
    n = len(native.positions)
    key = np.sort(faces, axis=1).astype(np.int64)
    key = (key[:, 0] * n + key[:, 1]) * n + key[:, 2]
    _, inverse, counts = np.unique(key, return_inverse=True, return_counts=True)
    return np.unique(faces[counts[inverse.ravel()] == 1])


def swept_nodes(native):
    """Outer-surface (rigid-transport cells) and epicardial node positions (native metres)
    of the sampled frames of the beat: the nearest approach to an outside obstacle is on the
    surface, so interior nodes add nothing to the swept clearance. ``envelope_m``: the outer
    surface of the model's heart (without the left-out venous stubs); ``rims_m``: the rim loops of
    the arterial ports (the venous stubs are not part of the model; the ports of native vein
    roots are, their roots being part of the heart)."""
    frames = native.sweep.result()
    g = native.geometry
    arterial = [
        n for n in native.ports.names if native.excluded.native_veins or n not in EXCLUDED_VEINS
    ]
    envelope = envelope_nodes(native)
    return {
        "rigid_m": np.stack([f[g.boundary_nodes] for f in frames]),
        "envelope_m": np.stack([f[envelope] for f in frames]),
        "surface_m": np.stack([f[g.surface_nodes] for f in frames]),
        "rims_m": tuple(
            np.stack([f[rim_order(native.ports, name)] for f in frames]) for name in arterial
        ),
        "cavities_m": tuple(
            _cavity_surface(frames, t) for t in native.parts.cavity_triangles.values()
        ),
        "times_s": native.sweep_times_s,
    }


CORONARY_FRAME_TIMES_S = (0.26, 0.42, 0.56, 0.9)
"""Frames (besides the source frame) at which the coronary course is kept clear of the heart."""


def coronary_frames(native):
    """Node positions (torch float64) of the sampled frames nearest ``CORONARY_FRAME_TIMES_S``
    (counted from the start of the sweep window: beat times of the default window)."""
    times = np.asarray(native.sweep_times_s)
    frames = native.sweep.result()
    shift = native.sweep_window_s[0] - SWEEP_WINDOW_S[0]  # zero for the default window
    picked = sorted({int(np.argmin(abs(times - (t + shift)))) for t in CORONARY_FRAME_TIMES_S})
    return tuple(torch.as_tensor(frames[i], dtype=torch.float64) for i in picked)


def rim_order(ports, name):
    """Node ids of one port's rim loop in order, from its directed rim edges."""
    edges = np.asarray(ports.section(name).rim_edges)
    nxt = {int(a): int(b) for a, b in edges}
    start = int(edges[0, 0])
    order, node = [start], nxt[start]
    while node != start:
        if node not in nxt or len(order) > len(edges):
            raise ValueError(f"the rim of port {name} is not one closed loop of edges")
        order.append(node)
        node = nxt[node]
    return np.asarray(order)


def rim_polygon(ports, name, positions_m):
    """Ordered rim loop of one port (native metres), from its directed rim edges."""
    return positions_m[rim_order(ports, name)]


def stubs_in_frame(native, placement):
    """Per port in the chest frame of ``placement``: center, axis, lumen radius (mm), rim polygon,
    in-plane axes and ellipticity."""
    a = placement.matrix / 1000.0
    out = {}
    for name in native.ports.names:
        d = native.geometry.ports[name]
        centre = placement.forward(d["centre_m"][None])[0]
        rot = placement.rotation @ a
        axes = rot @ d["axes"]
        poly = placement.forward(rim_polygon(native.ports, name, native.positions))
        section = native.ports.section(name)
        if section.source == npt.SOURCE_OUTER:  # vein rim on the outer wall: the lumen is inset
            wall = d["wall_m"] * 1000.0
            rel = poly - centre
            plane = rel - (rel @ axes[:, 2])[:, None] * axes[:, 2]
            norm = np.linalg.norm(plane, axis=1, keepdims=True)
            poly = centre + rel - plane * (wall / np.maximum(norm, 1e-9))
        out[name] = {
            "centre_mm": centre,
            "axis": axes[:, 2] / np.linalg.norm(axes[:, 2]),
            "axes": axes,
            "radius_mm": d["radius_lumen_m"] * 1000.0,
            "polygon_mm": poly,
            "ellipticity": d["ellipticity"],
        }
    return out


# ------------------------------------------------------------------------------ rasters
def native_box(native, transform, grid, device, margin=3.0):
    """Index box (lo, hi inclusive) of the native heart in ``transform``'s chest frame."""
    nodes = native.positions[native.geometry.rigid_nodes]
    mm = transform.to_chest(torch.as_tensor(nodes, device=device), device).cpu().numpy()
    h = float(grid["spacing_mm"])
    o = np.asarray(grid["origin_mm"], float)
    last = o + (np.asarray(grid["shape"]) - 1) * h
    if (mm.min(0) < o - 0.5 * h).any() or (mm.max(0) > last + 0.5 * h).any():
        raise ValueError(
            "The native heart leaves the chest grid (nodes from "
            f"{np.round(mm.min(0), 1).tolist()} to {np.round(mm.max(0), 1).tolist()} mm; grid "
            f"{np.round(o, 1).tolist()} to {np.round(last, 1).tolist()} mm): "
            "its raster would be cut at the grid, outside the chest data"
        )
    lo = np.floor((mm.min(0) - margin - o) / h).astype(int)
    hi = np.ceil((mm.max(0) + margin - o) / h).astype(int)
    return np.maximum(lo, 0), np.minimum(hi, np.asarray(grid["shape"]) - 1)


def box_points(grid, lo, hi, device):
    h = float(grid["spacing_mm"])
    o = torch.as_tensor(np.asarray(grid["origin_mm"], np.float64), device=device)
    axes = [
        torch.arange(int(a), int(b) + 1, device=device, dtype=torch.float64)
        for a, b in zip(lo, hi, strict=True)
    ]
    g = torch.stack(torch.meshgrid(*axes, indexing="ij"), -1)
    return (o + g * h).float(), tuple(len(a) for a in axes)


def native_raster(layer, transform, grid, lo, hi, device):
    pts, shape = box_points(grid, lo, hi, device)
    code = layer.classify(transform.to_native(pts.reshape(-1, 3), device))
    return code.reshape(shape)


# ------------------------------------------------------------------------------ the scene
def make_chest(field, position, umap, device):
    class Static:
        def classify(self, p, original=None):
            return field.classify(p, device)

    return umap if position == "us" else Static()


def build_scene(*, chest, native, transform, vessels, envelope_layer, windows, classes, device,
                extra_eligible=()):  # fmt: skip
    return LayeredScene(
        chest=chest, native=native, transform=transform, vessels=vessels,
        pericardium=envelope_layer, windows=windows,
        eligible=[*eligibility_codes(classes), *extra_eligible],
        device=device, classes=classes,
    )  # fmt: skip


def envelope_layer(envelope, grid, device, rigid=None):
    origin = np.asarray(grid["origin_mm"], float) + np.asarray(
        envelope.low if envelope.level_low is None else envelope.level_low
    ) * float(grid["spacing_mm"])
    return PericardialLayer(
        envelope.level_mm, envelope.fluid_weight, origin, float(grid["spacing_mm"]),
        envelope.fluid_scale_mm, envelope.spec.sac_mm, device, rigid=rigid,
        fixed=envelope.fixed,
    )  # fmt: skip


def window_stops(scene, poses, device, step_mm=0.5):
    """First heart contact (native or pericardial layer) along every sector ray of every pose."""
    stops = {}
    contact = torch.tensor(
        [*label_codes.NATIVE_HEART, 2001, 2002, 2003, 2005], dtype=torch.int32, device=device
    )
    for name, pose in poses.items():
        o, ax, la = (np.asarray(pose[k], np.float32) for k in ("origin", "axis", "lateral"))
        half = np.radians(pose["sector_deg"]) / 2
        depth = float(pose["depth_mm"])
        n_rays = int(np.ceil(4 * half * depth / 0.995)) + 1
        angles = torch.linspace(-half, half, n_rays, device=device)
        steps = torch.arange(0.0, depth, step_mm, device=device)
        d = torch.cos(angles)[:, None] * torch.as_tensor(ax, device=device) + torch.sin(angles)[
            :, None
        ] * torch.as_tensor(la, device=device)
        pts = torch.as_tensor(o, device=device) + steps[:, None, None] * d[None]
        codes = scene.classify(pts.reshape(-1, 3)).reshape(len(steps), n_rays)
        hit = torch.isin(codes, contact)
        first = torch.where(
            hit.any(0), hit.float().argmax(0), torch.full((n_rays,), -1, device=device)
        )
        stops[name] = (
            torch.where(
                first >= 0,
                steps[first.clamp_min(0)],
                torch.full_like(steps[0], -1.0).expand(n_rays),
            )
            .cpu()
            .numpy()
        )
    return stops


# ------------------------------------------------------------------------------ bake
BAKE_QUERY_CHUNK = 1 << 22
"""Points per pass of the US map in the bake (a slab of the grid): fewer launches and host syncs."""


def bake_position(
    scene,
    native,
    field_static,
    grid,
    position,
    native_codes,
    native_lo,
    device,
    umap=None,
):
    """The compatibility volume of one position (uint16 numpy), layer by layer.

    Pass 1: chest (+ window override, pericardial layers) per voxel center. Pass 2: vessels by the
    covered voxel fraction at the voxels near any vessel node. Pass 3: the native heart over its
    box (stub blood stays the native passage proxy 1038/1039 that the audit reads); 65535 where
    the chest field has no coverage."""
    shape = tuple(grid["shape"])
    h = float(grid["spacing_mm"])
    origin = torch.as_tensor(np.asarray(grid["origin_mm"], np.float64), device=device)
    out = torch.empty(shape, dtype=torch.int32, device=device)
    jj, kk = torch.meshgrid(
        torch.arange(shape[1], device=device, dtype=torch.float64),
        torch.arange(shape[2], device=device, dtype=torch.float64),
        indexing="ij",
    )
    slab = 8
    for i0 in range(0, shape[0], slab):
        i1 = min(i0 + slab, shape[0])
        ii = torch.arange(i0, i1, device=device, dtype=torch.float64)
        g = torch.stack(
            [
                ii[:, None, None].expand(-1, shape[1], shape[2]),
                jj[None].expand(i1 - i0, -1, -1),
                kk[None].expand(i1 - i0, -1, -1),
            ],
            -1,
        )
        pts = (origin + g * h).float().reshape(-1, 3)
        original = field_static[i0:i1].reshape(-1)
        chest = (
            original
            if umap is None
            else umap.classify(pts, original=original, chunk=BAKE_QUERY_CHUNK)
        )
        out[i0:i1] = scene_layers_no_native(scene, pts, chest.clone()).reshape(
            i1 - i0, shape[1], shape[2]
        )
    if scene.vessels is not None:
        idx, code = scene.vessels.voxel_codes(grid["origin_mm"], shape, h)
        sel = code > 0
        out[idx[sel, 0], idx[sel, 1], idx[sel, 2]] = code[sel]
    lo = native_lo
    nat = native_codes
    carve = getattr(scene.vessels, "carve", None)
    if carve is not None:  # the atrial wall that a venous entry passes through is lumen
        hi = np.asarray(lo) + np.asarray(nat.shape) - 1
        pts, _ = box_points(grid, lo, hi, device)
        nat, _ = carve(pts.reshape(-1, 3), nat.reshape(-1))
        nat = nat.reshape(native_codes.shape)
    sl = tuple(slice(int(a), int(a) + n) for a, n in zip(lo, nat.shape, strict=True))
    region = out[sl]
    region[:] = torch.where(nat > 0, nat, region)
    return out.to(torch.int16).cpu().numpy().view(np.uint16)


def scene_layers_no_native(scene, pts, chest):
    """Chest, probe-window override and pericardial layers of the scene at ``pts`` (no vessels, no
    native heart: the bake adds those by voxel coverage and over their own box)."""
    code = chest
    if scene.windows is not None and scene.window_code is not None and len(scene.lung):
        lung = torch.isin(code, scene.lung)
        if bool(lung.any()):
            idx = torch.nonzero(lung)[:, 0]
            inside = scene.windows.inside(pts[idx], scene.device)
            code[idx[inside]] = scene.window_code
    if scene.pericardium is not None:
        peri = scene.pericardium.classify(pts)
        ok = (peri > 0) & torch.isin(code, scene.eligible)
        code = torch.where(ok, peri, code)
    return code


class VolumeWriter:
    """Writes each baked volume as ``<position>.npy`` on a worker thread the moment it exists and
    hashes the bytes as they are written (the file is not read back), so the write of one position
    overlaps the bake of the next. The file is the one ``np.save`` writes."""

    def __init__(self, output):
        self.output = Path(output).resolve()
        self.pool = ThreadPoolExecutor(max_workers=2)
        self.jobs = {}

    @staticmethod
    def _write(path, array):
        digest = hashlib.sha256()

        class Tee:
            def __init__(self, handle):
                self.handle = handle

            def write(self, data):
                digest.update(data)
                return self.handle.write(data)

        with open(path, "wb") as handle:
            np.lib.format.write_array(Tee(handle), np.ascontiguousarray(array))
        return digest.hexdigest()

    def submit(self, position, array):
        path = self.output / f"{position}.npy"
        self.jobs[position] = (path, self.pool.submit(self._write, path, array))

    def result(self, position):
        """``(path, sha256)`` of a submitted volume (waits for its write)."""
        path, job = self.jobs[position]
        return path, job.result()


# ------------------------------------------------------------------------------ the fit
def _pose_dict(placement):
    meta = placement.rigid_pose().metadata()
    meta["pivot_mm"] = [float(x) for x in placement.pivot]
    return meta


def _grid(asset):
    return asset.grid


def _is_auto(chest_scale):
    return isinstance(chest_scale, str) and chest_scale == "auto"


def _crop(box, shape, margin):
    lo = np.maximum(np.asarray(box[0]) - margin, 0)
    hi = np.minimum(np.asarray(box[1]) + margin, np.asarray(shape) - 1)
    return lo.astype(int), hi.astype(int)


def landmarks_mm(native, placement):
    pos = native.positions
    cells = native.parts.cells.detach().cpu().numpy()
    labels = native.parts.labels.detach().cpu().numpy()
    return {
        "heart centre": placement.forward(pos[native.geometry.rigid_nodes].mean(0)[None])[
            0
        ].tolist(),
        "LV apex (derived)": placement.forward(pf.lv_apex(native.parts, pos)[None])[0].tolist(),
        "aortic root": placement.forward(pos[np.unique(cells[labels == 35])].mean(0)[None])[
            0
        ].tolist(),
    }


POSITIONS_REASON = (
    "the ultrasound position was not fitted (--positions ct_mr); the model is for MR/CT and "
    "every consumer of its ultrasound position refuses by name"
)


def pinned_artery_stations(case_dir, key="artery_stations"):
    """The hand-over stations (mm along the patient's chain, ``{"aortic": ., "pulmonary": .}``)
    that the registry pins for this native case (its entry's ``artery_stations``; with
    ``key="artery_collars_mm"`` the pinned collars), or ``None``: a refit of the registry default
    builds the stored tubes; any other heart chooses its stations by the rules (and the tie-break
    by tier B) of ``vessel_tubes_build.choose_artery`` and the pulmonary collar by
    ``vessel_tubes_build.pulmonary_collar``."""
    import json as _json

    from cardioforger.anatomy.chest_mesh import case_file_fingerprint
    from cardioforger.anatomy.model import DEFAULT_REGISTRY

    fingerprint = case_file_fingerprint(case_dir)
    for entry in _json.loads(DEFAULT_REGISTRY.read_text())["models"]:
        if entry["case_fingerprint"] == fingerprint and entry.get(key):
            return {k: float(v) for k, v in entry[key].items()}
    return None


def fit_anatomy(
    asset_dir,
    case_dir,
    run_dir,
    output,
    *,
    time_s=0.204,
    device="cuda:0",
    inherit_from=None,
    name="s0011-v2-fit",
    template_path=None,
    sweep_relative=None,
    initial_pose="nominal",
    sac_film_mm=None,
    positions=("ct_mr", "us"),
    chest_scale=None,
    log=print,
):
    """Run the whole fit and write the model; returns ``(model_path, report)``.

    ``chest_scale`` (None, a number or ``"auto"``) scales the chest asset by a similarity about
    the CT heart's center around the unscaled heart (``chest_scale``); a given number outside
    [0.80, 1.20] is refused, ``auto`` takes the size-match estimate limited to those bounds and
    records both. The heart is never scaled (heart scale 1.0, the owner's rule).

    The accommodation of the mediastinum (``accommodation_fit``) runs for both positions; the chest
    asset has to carry the patient descriptor (``ChestAsset.patient_directory``).

    ``positions``: ``("ct_mr", "us")`` (default) or ``("ct_mr",)``, which stops after the ct_mr
    position: no ultrasound pose, push, accommodation or volume, and the model records
    ``fitted_positions`` and the reason (``POSITIONS_REASON``). It skips a stage; no gate of the
    stages that run changes. A model without the ultrasound position refuses it by name."""
    positions = tuple(positions)
    if positions not in (("ct_mr", "us"), ("ct_mr",)):
        raise ValueError(f"positions is ('ct_mr', 'us') or ('ct_mr',), not {positions!r}")
    with_us = "us" in positions
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    # the CPU work is small matrices and I/O; many MKL/OpenMP threads only fight other jobs
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    report = {"command_started": time.strftime("%Y-%m-%dT%H:%M:%S"), "device": str(device)}
    report["gpu_load_before"] = gpu_load()  # recorded outside the timed steps
    timer = Timer(device)

    def load_native_step():
        with timer.step("load.native"):
            return load_native(
                case_dir, run_dir, time_s, device, window=sweep_window(time_s, sweep_relative)
            )

    native = load_native_step() if _is_auto(chest_scale) else None
    with timer.step("load.asset"):
        asset = ChestAsset.load(asset_dir)
        asset.patient_directory()  # a clear error at once when the asset cannot be accommodated
        if with_us and not asset.us_qualified:
            raise ValueError(
                f"{asset_dir}: this chest was built from its CT alone and is not qualified for "
                "ultrasound (no us preparation, review or probe windows): fit ct_mr only"
            )
        if initial_pose == "nominal" and not asset.has_nominal_placement:
            raise ValueError(
                f"{asset_dir}: this chest has no nominal placement of the reference heart: "
                "use --initial-pose landmarks"
            )
        similarity, posed_ct_mr = None, None
        if chest_scale is not None:
            from cardioforger.anatomy import chest_scale as cs

            landmarks_json = asset.json("landmarks.json")
            if _is_auto(chest_scale):
                from cardioforger.anatomy import chest_room

                cavities = native.geometry.cavity_centroids_m
                centroids_mm = {k: 1000.0 * v for k, v in cavities.items()}
                with timer.step("chest_room"):
                    similarity, posed_ct_mr = chest_room.choose_similarity(
                        native, asset, landmarks_json, centroids_mm, initial_pose, device,
                        swept_nodes(native), log=log,
                    )  # fmt: skip
            else:
                similarity = cs.given_similarity(chest_scale, landmarks_json)
            asset = asset.with_chest_scale(similarity)
            report["chest_scale"] = similarity.record()
            log(f"chest scale {similarity.scale:.6f} ({json.dumps(similarity.rule)})")
        field = asset.chest_field()
        classes = asset.classes["classes"]
        graph = asset.vessel_graph()
        extras = [
            f["vessel"]
            for f in (graph.provenance.get("fallbacks") or [])
            if f.get("rule") == "pv_extra_vein"
        ]
        if extras:
            raise ValueError(
                f"extra_pulmonary_vein_not_supported: {asset_dir} records pulmonary veins of "
                f"the chest without a stub of the heart ({', '.join(extras)}); how such a vein "
                "ends at the fitted heart's atrial wall is not built (vessel tubes)"
            )
        bodies = asset.vessel_bodies(graph)
        grid = _grid(asset)
    with timer.step("load.field_to_device"):
        field._tensors(device)
        static = pf.static_codes(field, device)
    if native is None:
        native = load_native_step()
    if initial_pose == "landmarks":  # a heart whose native frame is not the asset's
        asset = asset.with_placement(*pf.landmark_placement(native.geometry, asset))
    elif initial_pose != "nominal":
        raise ValueError(f"Unknown initial pose rule {initial_pose!r} (nominal or landmarks)")
    elif similarity is not None:  # the asset's own heart, rigidly, in the scaled chest
        asset = asset.with_placement(*pf.scaled_nominal_placement(native.geometry, asset))
    with timer.step("envelope.frames"):
        swept = swept_nodes(native)
        envelope = SweptEnvelope(
            np.asarray(swept["times_s"]),
            swept["envelope_m"],
            swept["surface_m"],
            swept["rims_m"],
            swept["cavities_m"],
        )
    with timer.step("pose.ct_mr"):
        if posed_ct_mr is not None:  # the room search ran this stage at the chosen scale
            ct, ct_report = posed_ct_mr
            ct_report["reused_from_the_chest_room_search"] = True
        else:
            ct, ct_report = pf.fit_ct_mr(native.geometry, asset, graph, device, swept=swept)
    ct_report["pose_conditions"] = pose_checks.ct_mr_conditions(ct_report)  # a record, no refusal
    if similarity is not None and (similarity.rule or {}).get("kind") == "auto-room":
        from cardioforger.anatomy import chest_room

        chest_room.confirm(similarity, ct_report)
    rot = tr = pivot = us = us_report = umap = us_field = None
    rigid_bones, trials, audits, amplitude, qualification = {}, [], [], None, None
    if with_us:
        with timer.step("pose.us"):
            rot, tr, pivot, us_report = pf.fit_us_pose(
                ct, native.geometry, native.parts, asset, native.layer, device,
                boundary_by_frame_m=swept["rigid_m"],
            )  # fmt: skip
            us_report["pose_conditions"] = pose_checks.us_conditions(us_report)
            us = ct.then(rot, tr, pivot)
    placements = {"ct_mr": ct, **({"us": us} if with_us else {})}
    transforms = {k: Transform.from_placement(v) for k, v in placements.items()}
    # ---- the Gaussian push
    if with_us:
        with timer.step("push.us"):
            from cardioforger.anatomy.chest_field_us import UsChestMap

            apex_us = us.forward(pf.lv_apex(native.parts, native.positions)[None])[0]
            lv_us = us.forward(native.geometry.cavity_centroids_m["LV"][None])[0]
            push = pf.UsPush(asset, field, classes, device, apex_us, lv_us, static)
            us_tf = transforms["us"]

            def heart_hits(points):
                return native.layer.rigid_occupied(us_tf.to_native(points, device))

            shell_sdf = _shell_sdf(asset, field, device)
            trials, audits, selected = [], [], None
            for amplitude in np.arange(pf.MAX_AMPLITUDE_MM, -0.001, -1.0):
                gmap = push.field_for(float(amplitude))
                # the guard coverage is part of the qualification and cheap: an amplitude whose
                # guard already fails fails the qualification whatever the bones do (recorded)
                uncovered = push.guard_uncovered(gmap)
                if uncovered:
                    trials.append(
                        {
                            "amplitude_mm": float(amplitude),
                            "newly_uncovered_guard_points": uncovered,
                            "passed": False,
                            "evaluated": "guard coverage only (qualification fails on it)",
                        }
                    )
                    continue
                poses, moved, scales = push.prepare(gmap, heart_hits)
                q = push.qualify(gmap, poses, moved, heart_hits)
                trials.append({"amplitude_mm": float(amplitude), **q})
                if not q["passed"]:
                    continue
                umap = push.us_map(gmap, poses, UsChestMap)
                audit = pf.exposure_audit(
                    push, gmap, poses, umap, static, float(amplitude), shell_sdf
                )
                audits.append({"amplitude_mm": float(amplitude), **audit})
                if audit["passed"]:
                    selected = (float(amplitude), gmap, poses, scales, q, umap)
                    break
            if selected is None:
                (output / "failed-push.json").write_text(
                    json.dumps(
                        {
                            "trials": trials,
                            "audits": audits,
                            **({} if similarity is None else {"chest_scale": similarity.record()}),
                        },
                        indent=1,
                        default=_json,
                    )
                )
                raise ValueError(
                    "No covered, collision-free Gaussian chest candidate passes the audit; "
                    f"attempts recorded in {output / 'failed-push.json'}"
                )
            amplitude, gmap, poses, scales, qualification, umap = selected
            us_field = {
                "kind": "analytic_gaussian_translation",
                "center_mm": [float(x) for x in push.centre],
                "translation_mm": [float(x) for x in gmap.translation.cpu().numpy()],
                "amplitude_mm": amplitude,
                "sigma_mm": gmap.sigma,
                "equation": "F(x)=x+translation*exp(-|x-center|^2/(2*sigma^2))",
                "global_jacobian_determinant_lower_bound": 1
                - amplitude / (gmap.sigma * np.sqrt(np.e)),
                "skin": "Body and exterior air use the same inverse map; no forward-splat holes.",
            }
            rigid_bones = {
                str(k): {**p.metadata(), "fit_scale": scales[k]} for k, p in poses.items()
            }
    chests = {
        "ct_mr": make_chest(field, "ct_mr", None, device),
        **({"us": umap} if with_us else {}),
    }
    # ---- native rasters, heart distance, vessels
    rasters, vessel_scenes = {}, {}
    with timer.step("vessels.layer"):
        vessel_layer = VesselLayer(graph, bodies, device=device)
    for position in positions:
        tf = transforms[position]
        with timer.step(f"native_raster.{position}"):
            lo, hi = native_box(native, tf, grid, device)
            codes = native_raster(native.layer, tf, grid, lo, hi, device)
            rasters[position] = (lo, hi, codes)
    with timer.step("tubes.sections"):
        from cardioforger.anatomy.vessel_tubes_sections import cached_section_radii

        sections, sections_record = (
            cached_section_radii(asset.directory, graph, bodies, device) if bodies else (None, {})
        )
    with timer.step("tubes.heart_data"):
        from cardioforger.anatomy.vessel_tubes_build import heart_data

        tube_heart = heart_data(native, device)
        from cardioforger.anatomy.vessel_tubes_orphans import cached_orphans

        def orphans(graph_, replaced, tube_vessels):
            return cached_orphans(asset.directory, graph_, bodies, replaced, tube_vessels)

        tube_context = {
            "orphans": orphans if bodies else None,
            "aorta_collar_mm": AORTA_COLLAR_MM,
            "artery_stations": pinned_artery_stations(native.case_dir),
            "artery_collars_mm": pinned_artery_stations(native.case_dir, "artery_collars_mm"),
        }
    with timer.step("accommodation.inputs"):
        inputs = accommodation_inputs(
            asset=asset, native=native, grid=grid, placements=placements,
            transforms=transforms, rasters=rasters, vessel_layer=vessel_layer,
            classes=classes, stubs_in_frame=stubs_in_frame, device=device, heart_data=tube_heart,
            section_radius_mm=sections, tube_context=tube_context,
        )  # fmt: skip
    with timer.step("accommodation"):
        accommodated = {}
        for position in positions:
            accommodated[position] = accommodate(
                position,
                placement=placements[position],
                envelope=envelope,
                chest=chests[position],
                grid=grid,
                device=device,
                inputs=inputs,
            )
            vessel_scenes[position] = accommodated[position].vessels
            chests[position] = accommodated[position].chest
    joins = {p: plain(a.report["join"]) for p, a in accommodated.items()}
    # ---- pericardium (the narrow call; timed on its own)
    ctx_spec = _context_spec(asset, native, name, classes, grid)
    with timer.step("pericardium"):
        sac = SacField.load(case_dir) if SacField.exists(case_dir) else None
        envelopes, composition, peri_summary, template = _pericardium(
            native, asset, placements, rasters, chests, grid, classes, (rot, tr, pivot),
            device, template_path, vessel_scenes, sac, sac_film_mm,
        )  # fmt: skip
    with timer.step("scenes.windows"):
        scenes = {}
        windows = None
        for position in positions:
            lay = envelope_layer(
                envelopes[position], grid, device,
                rigid=None if position == "ct_mr" else (rot, pivot, tr),
            )  # fmt: skip
            scenes[position] = build_scene(
                chest=chests[position], native=native.layer, transform=transforms[position],
                vessels=vessel_scenes[position],
                envelope_layer=lay, windows=None, classes=classes,
                device=device,
            )  # fmt: skip
        if with_us:
            poses_json = asset.json("probe_windows.json")["poses"]
            stops = window_stops(scenes["us"], poses_json, device)
            windows = WindowOverride(poses_json, stops)
            scenes["us"].windows = windows
    with timer.step("bake"):
        volumes, writer = {}, VolumeWriter(output)
        for position in positions:
            lo, hi, codes = rasters[position]
            volumes[position] = bake_position(
                scenes[position], native, static, grid, position, codes, lo, device,
                umap=umap if position == "us" else None,
            )  # fmt: skip
            writer.submit(position, volumes[position])
    with timer.step("write"):
        model_path = write_model(
            output, asset=asset, native=native, grid=grid, classes=classes, placements=placements,
            volumes=volumes, joins=joins, envelopes=envelopes, windows=windows, us_field=us_field,
            rigid_bones=rigid_bones, ctx_spec=ctx_spec, positions=positions, time_s=native.time_s,
            inherit_from=inherit_from,
            peri_summary=peri_summary,
            composition=composition, template=template,
            landmarks=landmarks_mm(native, placements["ct_mr"]), writer=writer,
            accommodated=accommodated, chest_similarity=similarity,
        )  # fmt: skip
    report.update(
        {
            "native_source_frame": {
                "index": native.index,
                "time_s": native.time_s,
                "sweep_window_s": list(native.sweep_window_s),
                "sweep_window_rule": "relative to the source frame"
                if sweep_relative is not None
                else "SWEEP_WINDOW_S of the record's clock (default)",
            },
            "pose_ct_mr": ct_report,
            "accommodation": {p: a.report for p, a in accommodated.items()},
            "swept_envelope": {
                "frames": len(envelope.times_s),
                "nodes": [int(envelope.surface_m.shape[1]), int(envelope.epicardium_m.shape[1])],
                "bytes": int(envelope.surface_m.nbytes + envelope.epicardium_m.nbytes),
            },
            "fitted_positions": list(positions),
            "pose_us": us_report,
            "push": {
                "selected_amplitude_mm": amplitude,
                "qualification": qualification,
                "trials": trials,
                "volume_audits": audits,
                "field": us_field,
            },
            "vessel_bodies": sorted(bodies.bodies) if bodies else [],
            "tube_sections": sections_record,
            "joins": joins,
            "pericardium": peri_summary,
            "windows": None if windows is None else windows.metadata(),
            "seconds": dict(timer.seconds),
            "wall_seconds_in_process": timer.total(),
            "model": str(model_path),
        }
    )
    report["gpu_load_after"] = gpu_load()
    (Path(output) / "fit-report.json").write_text(
        json.dumps(report, indent=1, default=_json) + "\n"
    )
    return model_path, report


def _json(o):
    if hasattr(o, "tolist"):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def _shell_sdf(asset, field, device):
    """Full-resolution signed body-surface distance (positive outside) from the asset lattice."""
    prep = asset.npz("us_prep.npz")
    coarse = torch.as_tensor(prep["surface_sdf_mm"], dtype=torch.float32, device=device)[None, None]
    shape = field.shape
    up = torch.nn.functional.interpolate(
        coarse, scale_factor=int(prep["stride"]), mode="trilinear", align_corners=False
    )
    return up[0, 0, : shape[0], : shape[1], : shape[2]].contiguous()


def _context_spec(asset, native, name, classes, grid):
    info = asset.classes
    case_path = native.case_dir / "case.npz"
    from cardioforger.anatomy.chest_mesh import case_file_fingerprint

    fingerprint = case_file_fingerprint(case_path)
    a, b = asset.placement
    spec = {
        "format": CONTEXT_FORMAT,
        "name": name,
        "case": str(case_path.resolve()),
        "grid": grid,
        "placement": {"matrix": a.tolist(), "offset_mm": b.tolist()},
        "chest_names": info["chest_names"],
        "label_parts": info["label_parts"],
        "label_names": info["label_names"],
        "provenance": "Fast fit (anatomy/fit.py): native case and chest asset pinned by identity",
        "identities": {
            "case_fingerprint": fingerprint,
            "chest_asset_manifest_sha256": file_sha256(asset.directory / "manifest.json"),
            "chest_field_decoded_sha256": asset.manifest["chest_field"]["decoded_sha256"],
        },
    }
    spec["identity"] = context_identity(spec)
    return spec


def _pericardium(
    native,
    asset,
    placements,
    rasters,
    chests,
    grid,
    classes,
    rigid,
    device,
    template_path,
    vessel_scenes,
    sac=None,
    sac_film_mm=None,
):
    """Crops of both positions (native heart over the chest) and the composition call."""
    if native.case.metadata.get("pericardial_sac", {}).get("deformable"):
        raise ValueError(
            "A mechanical pericardial sac replaces the prescribed imaging envelope; "
            "a mechanical-sac anatomical preparation adapter is required"
        )
    from cardioforger.anatomy.pericardial_composition import (
        MARGIN_MM,
        compose_pericardium,
        entry_sleeves,
        tube_sleeves,
    )

    prepared_at = time.perf_counter()
    h = float(grid["spacing_mm"])
    margin = int(np.ceil(MARGIN_MM / h))
    shape = tuple(grid["shape"])
    crops = {}
    for position in rasters:
        lo, hi, codes = rasters[position]
        clo, chi = _crop((lo, hi), shape, margin)
        pts, cshape = box_points(grid, clo, chi, device)
        flat = pts.reshape(-1, 3)
        # the chest as the accommodation left it: the pericardium sits on that tissue
        chest = (
            chests["ct_mr"].classify(flat)
            if position == "ct_mr"
            else chests["us"].classify(flat, chunk=BAKE_QUERY_CHUNK)
        )
        background = chest.reshape(cshape).int()
        # vessels over the chest, the native heart over both: the layers the envelope sits on
        idx, vcode = vessel_scenes[position].voxel_codes(grid["origin_mm"], shape, h)
        rel = idx - torch.as_tensor(clo, device=device)
        ok = ((rel >= 0) & (rel < torch.as_tensor(cshape, device=device))).all(1) & (vcode > 0)
        background[rel[ok, 0], rel[ok, 1], rel[ok, 2]] = vcode[ok]
        off = lo - clo
        box = tuple(slice(int(a), int(a) + n) for a, n in zip(off, codes.shape, strict=True))
        carve = getattr(vessel_scenes[position], "carve", None)
        if carve is not None:  # the native heart as the scene shows it: carved by the vessels
            hi_c = np.asarray(lo) + np.asarray(codes.shape) - 1
            pts_n, _ = box_points(grid, lo, hi_c, device)
            codes, _ = carve(pts_n.reshape(-1, 3), codes.reshape(-1))
            codes = codes.reshape(rasters[position][2].shape)
        background[box] = torch.where(codes > 0, codes, background[box])
        crops[position] = {"low": clo, "background": background.cpu().numpy()}
    if "us" in crops:
        crops["us"]["rigid"] = tuple(rigid)
    template = P.coronary_template(template_path)
    joins = getattr(vessel_scenes["ct_mr"].layer, "joins", None)
    entries = getattr(joins, "entries", None)
    tubes = getattr(getattr(vessel_scenes["ct_mr"].layer, "joins", None), "tubes", None)
    sleeves, sleeve_record = None, {}
    if tubes is not None:  # the tubes: the sac reflects onto each at its own reflection arc
        cells, sleeve_record = tube_sleeves(
            tubes, grid, crops["ct_mr"]["low"], crops["ct_mr"]["background"].shape
        )
        sleeves = list(cells.values())
    elif entries is not None:  # the veins' entry tubes: the sac reflects onto each just outside
        cells, sleeve_record = entry_sleeves(
            entries, grid, crops["ct_mr"]["low"], crops["ct_mr"]["background"].shape
        )
        sleeves = list(cells.values())
    # native vein roots: the roots' lumens are the atria's blood (no label-39 tetrahedra remain)
    heart_parts = (
        native.excluded.parts_without(native.parts)
        if native.excluded.native_veins
        else native.parts
    )
    composing_at = time.perf_counter()
    envelopes, composition, summary = compose_pericardium(
        parts=heart_parts,
        reference_nodes_m=native.case.nodes.double().cpu(),
        positions_m=torch.as_tensor(native.positions, dtype=torch.float64),
        template=template,
        reference=crops["ct_mr"],
        us=crops.get("us"),
        grid=grid,
        classes=classes,
        placement=placements["ct_mr"],
        fat_pattern=asset.fat_pattern(),
        device=device,
        frames_m=coronary_frames(native),
        sleeves=sleeves,
        sac=sac,
        film_mm=sac_film_mm,
    )
    summary["tube_sleeves" if tubes is not None else "entry_sleeves"] = sleeve_record
    summary["seconds_of_the_step"] = {  # the fit's "pericardium" step: where its wall time goes
        "crops_template_sleeves_before_the_composition": composing_at - prepared_at,
        "composition": time.perf_counter() - composing_at,
    }
    return envelopes, composition, summary, template


# ------------------------------------------------------------------------------ the model files
def _recipe_files(inherit_from):
    """The small recipe/material files the inherited model pins, with their digests.

    ``inherit_from`` is the recipes folder in Git (``fit_recipes.py``: names relative to its
    ``inherit.json``, every file checked against its sha256) or a v1 ``model.json`` (absolute
    names, as recorded). The paths returned are absolute."""
    if inherit_from is None:
        return {}, {}
    from cardioforger.anatomy import fit_recipes

    if fit_recipes.is_recipes(inherit_from):
        doc, _ = fit_recipes.load(inherit_from)
    else:
        doc = json.loads(Path(inherit_from).read_text())
    base = Path(inherit_from).resolve().parent
    files = {}
    for name in doc["files"]:
        p = base / name
        if p.suffix == ".json" and p.is_file() and p.stat().st_size < (8 << 20):
            if p.name in ("model.json", "review.json", "heart-pose.json", "regeneration.json"):
                continue
            files[str(p)] = file_sha256(p)
    inherited = {
        k: doc[k]
        for k in ("default_scenes", "attached_detail_specs", "realism_default", "leaflet_imaging")
        if k in doc
    }
    if "default_scenes" in inherited:
        inherited["default_scenes"] = {
            k: str(base / v) for k, v in inherited["default_scenes"].items()
        }
    for scene in inherited.get("default_scenes", {}).values():
        if Path(scene).is_file():
            files[str(scene)] = file_sha256(scene)
            for entry in json.loads(Path(scene).read_text()).get("layers", []):
                spec = entry.get("spec")
                paths = (
                    [spec]
                    if isinstance(spec, str)
                    else [spec.get("materials")]
                    if isinstance(spec, dict)
                    else []
                )
                for q in paths:
                    q = None if not q or q == "@prepared" else Path(scene).parent / q
                    if q is not None and q.is_file():
                        files[str(q)] = file_sha256(q)
    return files, inherited


def _write_scenes(out, sources, tree_file, register, mesh_identity=None, dropped=None):
    """Default scenes of the model: the inherited ones with the v2 coronary tree and the prepared
    anatomy model (as ``pericardium_v2_prepare.prepare`` writes them). A ``native_partition``
    layer is a recipe of cells of one mesh (its ``mesh_identity``): for another mesh it names no
    cell of it and is left out (``dropped`` lists what was)."""
    written = {}
    for position, source in sources.items():
        source = Path(source)
        scene = json.loads(source.read_text())
        kept = []
        for entry in scene["layers"]:
            if entry["layer"] == "native_partition" and mesh_identity is not None:
                recipe = json.loads((source.parent / entry["spec"]).read_text())
                if recipe.get("mesh_identity") != mesh_identity:
                    if dropped is not None:
                        dropped.append(
                            {"position": position, "layer": "native_partition",
                             "recipe_mesh_identity": recipe.get("mesh_identity"),
                             "mesh_identity": mesh_identity}
                        )  # fmt: skip
                    continue
            kept.append(entry)
        scene["layers"] = kept
        for entry in scene["layers"]:
            if entry["layer"] == "anatomy":
                entry["spec"]["model"] = "@prepared"
                if "materials" in entry["spec"]:  # a name beside the source scene, made absolute
                    entry["spec"]["materials"] = str(
                        (source.parent / entry["spec"]["materials"]).resolve()
                    )
            elif entry["layer"] == "coronary_arteries":
                entry["spec"] = str(tree_file)
            elif isinstance(entry.get("spec"), str) and (source.parent / entry["spec"]).exists():
                entry["spec"] = str((source.parent / entry["spec"]).resolve())
        target = out / f"scene-{position}.json"
        target.write_text(json.dumps(scene, indent=2) + "\n")
        register(target)
        written[position] = str(target)
    return written


def write_model(output, *, asset, native, grid, classes, placements, volumes, joins, envelopes,
                windows, us_field, rigid_bones, ctx_spec, time_s, inherit_from, peri_summary,
                landmarks, composition, template, accommodated,
                writer=None, positions=("ct_mr", "us"), chest_similarity=None):  # fmt: skip
    """Write the files and the manifest of ``fitted-anatomical-model-v2``; returns its path."""
    from cardioforger.anatomy.pericardial_composition import (
        BASE_RECIPE,
        RECIPE,
        export_interfaces,
    )

    out = Path(output).resolve()
    files = {}
    pool = ThreadPoolExecutor(
        max_workers=8
    )  # the big arrays are compressed, written and hashed apart
    jobs = []

    def register(path):
        files[str(path)] = file_sha256(path)
        return str(path)

    def later(function, *args):
        jobs.append(pool.submit(function, *args))

    ctx_path = out / "context.json"
    ctx_path.write_text(json.dumps(ctx_spec, indent=1))
    register(ctx_path)
    frame_path = out / "source-frame.npz"

    def write_frame():
        np.savez(frame_path, **{k: np.asarray(v) for k, v in native.arrays.items()})
        register(frame_path)

    later(write_frame)
    excluded_path = out / "native-excluded.npz"

    def write_excluded():
        np.savez(excluded_path, **native.excluded.arrays())
        register(excluded_path)

    later(write_excluded)
    recipe = out / RECIPE.name
    recipe.write_bytes(RECIPE.read_bytes())
    register(recipe)
    # the heart-attached anatomy layer reads the fat prior of the base recipe (as in v1 models)
    base_recipe = out / BASE_RECIPE.name
    base_recipe.write_bytes(BASE_RECIPE.read_bytes())
    register(base_recipe)
    interfaces = out / "pericardial-interfaces.npz"
    interface_triangles = {}

    def write_interfaces():
        interface_triangles.update(
            export_interfaces(envelopes["ct_mr"], grid, placements["ct_mr"], interfaces)
        )
        register(interfaces)

    later(write_interfaces)
    fitted = tuple(positions)
    positions = {}
    for position in fitted:
        entry = {"heart_pose": _pose_dict(placements[position])}
        vol = out / f"{position}.npy"

        def write_volume(position=position, vol=vol):
            if writer is None:
                np.save(vol, volumes[position])
                register(vol)
            else:  # written (and hashed) while the next position was baked
                path, digest = writer.result(position)
                files[str(path)] = digest

        later(write_volume)
        entry["volume"] = str(vol)
        entry["vessel_state"] = {
            "kind": "accommodated",
            "note": "CT vessels carried by the accommodation of the mediastinum onto the placed "
            "heart (graph and bodies of the model's 'vessels', never edited), joined to the "
            "arterial stubs by the elbows and to the atria by the entry tubes of the stored plan "
            "(a model with 'vessel_tubes': by the tubes); the pulmonary veins and both venae cavae "
            "have no wall volume",
            "join": joins[position],
            "wall_model": {
                "surface_wall_systems": list(accommodation.SURFACE_WALL_SYSTEMS),
                "volumetric_wall_systems": [
                    n
                    for n in ("aorta", "pulmonary_artery")
                    if n not in accommodation.SURFACE_WALL_SYSTEMS
                ],
                "note": "a surface-wall system has no wall volume: its lumen boundary is the wall",
            },
        }

        def write_accommodation(position=position):
            json_path, npz_path = save_position(out, position, accommodated[position].built)
            register(json_path)
            register(npz_path)

        later(write_accommodation)
        entry["accommodation"] = {
            "format": ACCOMMODATION_FORMAT,
            "version": accommodation.VERSION,
            "document": str(out / f"accommodation-{position}.json"),
            "arrays": str(out / f"accommodation-{position}.npz"),
        }
        tubes = accommodated[position].built.frames.tubes
        if tubes is not None:
            entry["vessel_tubes"] = {
                "format": "vessel-tubes-v1",
                "note": "the eight vessels at the heart base are elastic centreline tubes solved "
                "over the beat (arrays in the position's accommodation file under 'tubes'); they "
                "replace the CT bodies inside their free region and the elbows and entry tubes",
                "tubes": tubes.names,
                "frames": int(tubes.n_frames),
                "times_s": [float(t) for t in tubes.times_s],
                "wall_model": {
                    "surface_wall_systems": list(accommodation.SURFACE_WALL_SYSTEMS),
                    "volumetric_wall_systems": ["aorta", "pulmonary_artery"],
                    "note": "veins and cavae: zero-thickness walls (the lumen boundary is the "
                    "wall); aorta and pulmonary artery: volumetric wall of the patient's own "
                    "thickness along the tube, clearance between the two systems wall to wall",
                },
                "record": {
                    k: v
                    for k, v in tubes.record.items()
                    if k not in ("vessels", "trees", "frames_s")
                },
                "vessels": tubes.record.get("vessels"),
            }
        env = out / f"{position}-pericardium.npz"

        def write_envelope(position=position, env=env):
            envelopes[position].save(env)
            register(env)

        later(write_envelope)
        entry["pericardium"] = str(env)
        positions[position] = entry
    if "us" in fitted:
        rot = placements["us"].rotation @ placements["ct_mr"].rotation.T
        positions["us"]["pericardium_rigid"] = {
            "note": "the us pose relative to the ct_mr frame: "
            "y -> R (y - pivot) + pivot + translation",
            "rotation": rot.tolist(),
            "pivot_mm": placements["us"].pivot.tolist(),
            "translation_mm": (
                placements["us"].translation - rot @ placements["ct_mr"].translation
            ).tolist(),
        }
        positions["us"]["chest_map"] = {"us_field": us_field, "rigid_bones": rigid_bones}
        win = out / "us-windows.json"
        win.write_text(json.dumps(windows.metadata(), indent=1))
        positions["us"]["probe_windows"] = register(win)
    vessels = {
        "graph": str(asset.directory / "graph"),
        "graph_sha256": asset.manifest["vessel_bodies"]["graph_sha256"]
        if "vessel_bodies" in asset.manifest
        else None,
        "bodies": str(asset.directory / "bodies") if "vessel_bodies" in asset.manifest else None,
        "body_sha256": asset.manifest.get("vessel_bodies", {}).get("systems", {}),
        "ports_without_chest_vessel": sorted(
            {n for n in native.ports.names for j in joins.values() if n not in j}
        ),
        "join": "accommodation: elbows at the arteries, entry tubes at the veins (positions' "
        "'accommodation'); the veins have no wall volume",
    }
    for name in asset.manifest["files"]:
        if name.startswith(("graph/", "bodies/")):
            files[str(asset.directory / name)] = asset.manifest["files"][name]
    recipe_files, inherited = _recipe_files(inherit_from)
    tree_file, tree_recipe = P.write_tree(composition.tree, out, template.context)
    for f in sorted((out / "network").rglob("*")):
        if f.is_file():
            register(f)
    register(tree_file)
    inherited["attached_detail_specs"] = {
        **inherited.get("attached_detail_specs", {}),
        "coronary_arteries": _digest(tree_recipe),
    }
    scene_layers_dropped = []
    scenes = _write_scenes(
        out, inherited.get("default_scenes", {}), tree_file, register,
        native.parts.mesh_identity, scene_layers_dropped,
    )  # fmt: skip
    if scene_layers_dropped:
        inherited["scene_layers_dropped"] = scene_layers_dropped
    if scenes:
        inherited["default_scenes"] = scenes
    for job in jobs:
        job.result()
    pool.shutdown()
    files.update(recipe_files)
    source_digest = files[str(frame_path)]
    doc = {
        "format": FORMAT,
        "context": str(ctx_path),
        "context_identity": ctx_spec["identity"],
        "grid": grid,
        # the simulation's passage and stub proxies are not tissue: a v2 model has no such class
        "classes": {k: v for k, v in classes.items() if int(k) not in EXCLUDED_CODES},
        "positions": positions,
        **(
            {}
            if "us" in fitted
            else {"fitted_positions": list(fitted), "positions_reason": POSITIONS_REASON}
        ),
        "native": {
            "case": ctx_spec["case"],
            "case_sha256": file_sha256(ctx_spec["case"]),
            "run": str(native.run_dir.resolve()),
            "source_frame_index": native.index,
            "time_s": native.time_s,
            "sweep_window_s": list(native.sweep_window_s),
            "placement": {
                "matrix": asset.placement[0].tolist(),
                "offset_mm": asset.placement[1].tolist(),
            },
            "excluded": native.excluded.record(excluded_path),
        },
        "source_frame": {
            "context_identity": ctx_spec["identity"],
            "source_run": str(native.run_dir.resolve()),
            "frame_index": native.index,
            "time_s": native.time_s,
            "source_frame_sha256": source_digest,
        },
        "time_s": native.time_s,
        "landmarks": landmarks,
        "vessels": vessels,
        **({"us_field": us_field} if "us" in fitted else {}),
        "chest_asset": {
            "directory": str(asset.directory),
            "manifest_sha256": file_sha256(asset.directory / "manifest.json"),
            "format": asset.manifest["format"],
        },
        "pericardium": {
            "policy": "normal-envelope-v1",
            "recipe": str(base_recipe),
            "composition_recipe": str(recipe),
            "interfaces": str(interfaces),
            "interface_triangles": interface_triangles,
            "geometry": "One reference level field in the ct_mr frame"
            + ("; exact rigid us pose" if "us" in fitted else ""),
            "composition": peri_summary["policy"],
            "composition_summary": peri_summary,
        },
        "files": files,
        "limits": [
            "Experimental layered model: compatibility volumes are baked from the continuous "
            "scene.",
            "Native cells, cavities and saved leaflets retain dynamic cardiac ownership.",
            "Only ct_mr and us are anatomical positions; visibility is a rendering choice."
            if "us" in fitted
            else "Only the ct_mr position is fitted: " + POSITIONS_REASON,
            "Default scenes, detail specs and the coronary template are inherited from the v1 "
            "model "
            "of the same chest and are not refitted to this heart's scale.",
            "The pericardial/coronary composition is the existing recipe behind a narrow call.",
        ],
        **inherited,
    }
    if chest_similarity is not None:  # absent for an unscaled chest: the document is unchanged
        doc["chest_scale"] = chest_similarity.record()
    doc["identity"] = _digest(doc)
    path = out / "model.json"
    path.write_text(json.dumps(doc, indent=2, allow_nan=False, default=_json) + "\n")
    return path


def us_chest_map(asset, field, classes, us_field, rigid_bones, device):
    """``UsChestMap`` of a stored model (asset bone sets and helper lattice, no volume scan)."""
    from cardioforger.anatomy.chest_field_us import UsChestMap

    prep = asset.npz("us_prep.npz")
    off = prep["bone_offsets"]
    points = {
        int(c): prep["bone_points_mm"][off[i] : off[i + 1]]
        for i, c in enumerate(prep["bone_codes"])
    }
    names = {int(k): v["name"] for k, v in classes.items()}
    return UsChestMap(
        field,
        centre_mm=us_field["center_mm"],
        translation_mm=us_field["translation_mm"],
        sigma_mm=us_field["sigma_mm"],
        bone_poses={int(k): v for k, v in rigid_bones.items()},
        lung_codes=[int(c) for c in prep["lung_codes"]],
        movable_wall_codes=[int(c) for c in prep["wall_codes"]],
        bone_codes=[c for c in points if names[c].startswith("Rib ") or names[c] == "Sternum"],
        device=device,
        bone_points=points,
        helper=(prep["helper_codes"], int(prep["stride"])),
    )


def build_scene_from_model(
    model, position, device, chest=None, parts=None, interior=None, interior_values=None
):
    """The ``LayeredScene`` of a stored v2 model (the source frame the model pins).

    ``parts`` are the native mesh parts when the caller (an imaging session) already holds them;
    the run is then not read again. ``interior`` (``chest_interior.ChestInterior``, ``ct_mr`` only)
    puts the CT/MR material overlay of the chest under the accommodation: the chest classes it
    touches are then read with their overlay codes, the lung codes through the same pull-back as the
    lung class and the wall codes as eligible for the pericardial layers as their class is."""
    from cardioforger.anatomy.pose_fit import Placement
    from cardioforger.imaging.inputs import load_inputs
    from cardioforger.imaging.materials import default_config_path, load_role_assignment

    doc = model.document
    asset = model.chest_asset()
    field = asset.chest_field()
    classes = doc["classes"]
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    if parts is None:
        case_dir = Path(doc["native"]["case"]).parent
        _, _, parts = load_inputs(doc["native"]["run"], str(case_dir), roles, "cpu")
    frame = next(p for p in doc["files"] if Path(p).name == "source-frame.npz")
    with np.load(frame) as z:
        arrays = {k: z[k] for k in z.files}
    shells = {
        n: (
            arrays[f"valve_{n}_position_m"],
            arrays[f"valve_{n}_triangles"],
            arrays[f"valve_{n}_triangle_thickness_m"],
        )
        for n in LEAFLET_ORDER
    }
    native = NativeLayer(
        parts, arrays["position"], shells, excluded=model.native_exclusion(), device=device
    )
    pose = model.pose(position)
    a = np.asarray(doc["native"]["placement"]["matrix"], float)
    b = np.asarray(doc["native"]["placement"]["offset_mm"], float)
    from scipy.spatial.transform import Rotation

    placement = Placement(
        a,
        b,
        pose.pivot_mm,
        Rotation.from_rotvec(pose.rotation_vector_rad).as_matrix(),
        pose.translation_mm,
    )
    entry = doc["positions"][str(position)]
    vessel_layer = model.vessel_layer(device)
    envelope = model.envelope(position)
    rigid = None
    if str(position) == "us":
        r = entry["pericardium_rigid"]
        rigid = (
            np.asarray(r["rotation"], float),
            np.asarray(r["pivot_mm"], float),
            np.asarray(r["translation_mm"], float),
        )
    layer = envelope_layer(envelope, doc["grid"], device, rigid=rigid)
    windows = None
    if str(position) == "us":
        w = json.loads(Path(entry["probe_windows"]).read_text())
        windows = WindowOverride(
            w["poses"], {k: np.asarray(v) for k, v in w["first_contact_mm"].items()}, w["margin_mm"]
        )
        chest = chest or us_chest_map(
            asset,
            field,
            classes,
            entry["chest_map"]["us_field"],
            entry["chest_map"]["rigid_bones"],
            device,
        )
    else:
        chest = chest or make_chest(field, "ct_mr", None, device)
    extra_yielding, extra_eligible = [], []
    if interior is not None:
        interior.require_matches(field.manifest.get("decoded_sha256"), doc["grid"])
        if str(position) == "us":
            raise ValueError("The chest interior overlay is declared for the ct_mr position only")
        from cardioforger.anatomy import chest_interior as _ci

        chest = _ci.InteriorChest(chest, interior, classes, device, values=interior_values)
        for value, (_, family) in _ci.VALUES.items():
            if interior_values is not None and value not in interior_values:
                continue
            if family == _ci.LUNG:
                extra_yielding.append(_ci.code_of(value))
            if family in (_ci.LUNG, _ci.WALL):
                extra_eligible.append(_ci.code_of(value))
    transform = Transform.from_placement(placement)
    frames = None
    if "accommodation" in entry:  # the vessels and the chest as the fit accommodated them
        frames, _ = load_position(
            entry["accommodation"]["document"], entry["accommodation"]["arrays"],
            layer=vessel_layer, transform=transform, source_positions_m=arrays["position"],
            patient_directory=asset.patient_directory(), clip_mm=grid_clip_box(doc["grid"]),
            device=device, patient_similarity=asset.similarity,
        )  # fmt: skip
        vessels = frames.vessel_scene()
        chest = frames.chest(chest, [*yielding_codes(classes), *extra_yielding])
    else:  # a model of the first layered fits: the reference state of the CT vessels
        vessels = make_vessel_scene(
            vessel_layer, vessel_layer.rest_state, doc["grid"]["spacing_mm"],
            grid_clip_box(doc["grid"]),
        )  # fmt: skip
    prepared_organ = model.organ_interior()
    if prepared_organ is not None:
        from cardioforger.anatomy.chest_interior import InteriorChest

        organ, organ_values = prepared_organ
        organ.require_matches(field.manifest.get("decoded_sha256"), doc["grid"])
        # Resolve the winning native source point before refining its material.
        chest = InteriorChest(chest, organ, classes, device, values=organ_values)
    scene = build_scene(
        chest=chest, native=native, transform=transform, vessels=vessels, envelope_layer=layer,
        windows=windows, classes=classes, device=device, extra_eligible=extra_eligible,
    )  # fmt: skip
    scene.accommodation = frames
    return scene


# ------------------------------------------------------------------------------ command line
def add_arguments(parser):
    parser.add_argument("--case", type=Path, required=True, help="native mechanics case directory")
    parser.add_argument("--run", type=Path, required=True, help="saved run (beat record)")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--time-s", type=float, default=0.204, help="source frame time")
    parser.add_argument(
        "--asset",
        type=Path,
        help="chest asset directory (alternative to --chest, which names a registered chest)",
    )
    parser.add_argument(
        "--chest",
        help="prepared chest by name (anatomy/configs/chest_assets.json: its asset and interior "
        "overlay), required unless --asset is given. Not together with --asset",
    )
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--inherit-from",
        type=Path,
        help="recipes folder (inherit.json) or v1 model whose default scenes are inherited "
        "(default: the registry's, bootstrap/fit-recipes-v1)",
    )
    parser.add_argument(
        "--sweep-relative",
        type=float,
        nargs=3,
        metavar=("BEFORE_S", "AFTER_S", "STEP_S"),
        help="swept-clearance window relative to the source frame, "
        "[time-s - BEFORE, time-s + AFTER] every STEP (default: 0.2-1.0 s of the record's clock, "
        "beat 1 of the Karlsruhe reference heart; use it for a later beat of a multi-beat "
        "record). The clearance gates themselves are unchanged; the window is recorded in the "
        "model",
    )
    parser.add_argument(
        "--sac-film-mm",
        type=float,
        help="a case with a fixed pericardial sac (sac_field.npz beside case.json): the drawn "
        "parietal sac lies this far outside the closed heart-and-fat solid, in case units before "
        "the heart scale (default 0.5; the simulation's own offset draws it at the simulation's "
        "surface with the whole gap as serous fluid)",
    )
    parser.add_argument(
        "--positions",
        choices=("both", "ct_mr"),
        default="both",
        help="ct_mr: stop after the ct_mr position (pose, accommodation, pericardium, bake): no "
        "ultrasound pose, push, accommodation or volume; the model records fitted_positions and "
        "the reason and refuses its ultrasound position by name. For the MR/CT-only fixed-sac "
        "mode. No gate of the stages that run changes (default both)",
    )
    parser.add_argument(
        "--initial-pose",
        choices=("nominal", "landmarks"),
        default="nominal",
        help="start of the pose search: the asset's nominal placement of the heart it was built "
        "with (default), or for another heart (another native frame, e.g. a CT-derived mesh) the "
        "rigid map of its four chamber centroids onto the chest's CT heart; the pose gates are "
        "the same. The placement used is recorded in the model",
    )
    parser.add_argument(
        "--chest-scale",
        help="scale the chest, not the heart: a similarity about the CT heart's center by S in "
        "[0.80, 1.20] (a value outside is refused) or 'auto' (RMS chamber-centroid spread of "
        "the simulated heart over the CT heart's, limited to the bounds; the raw estimate and "
        "the limit are recorded). The heart stays at scale 1. Default: the registry's "
        "chest_scale (auto)",
    )
    parser.add_argument("--name", default="fast-fit")
    parser.add_argument(
        "--coronary-template",
        type=Path,
        help="vascular.json of the unlifted coronary template (default: the inherited scene's)",
    )


def _chest_asset(args, defaults):
    """The chest asset of a fit: ``--asset`` or ``--chest`` by name; a fit without either is
    refused (``ChestNotNamed``), the registry's default chest is not taken by omission."""
    from cardioforger.anatomy import chest_registry

    chest = getattr(args, "chest", None)
    if chest is not None and args.asset is not None:
        raise ValueError("--chest and --asset both name a chest asset; give one")
    if chest is None and args.asset is None:
        raise chest_registry.ChestNotNamed("fit-anatomy needs --chest NAME (or --asset DIRECTORY)")
    if chest is not None:
        return chest_registry.asset_path(chest)
    return args.asset


def resolve_inputs(args):
    """The case, run, chest scale, asset and v1 model of a fit, defaults filled in.

    The heart stays at scale 1 and the chest is scaled by the registry's ``chest_scale``
    (``auto``) within [0.80, 1.20] (owner's rule); an explicit
    ``--chest-scale`` replaces the value. A case that was scaled (``heart-scale.json`` beside it)
    is refused by name: no heart is fitted at another scale than 1."""
    from cardioforger.anatomy.merged import require_unscaled_case
    from cardioforger.anatomy.model import default_fit_inputs

    defaults = default_fit_inputs()
    case, run = Path(args.case), Path(args.run)
    require_unscaled_case(case)
    chest_scale = getattr(args, "chest_scale", None)
    if chest_scale is None:
        chest_scale = defaults["chest_scale"]
    return {
        "case": case,
        "run": run,
        "chest_scale": chest_scale,
        "asset": _chest_asset(args, defaults),
        "inherit_from": args.inherit_from or defaults["inherit_from"],
    }


def _chest_scale_argument(text):
    """None, ``"auto"`` or the number given (a malformed value is refused by name)."""
    if text is None or text == "auto":
        return text
    from cardioforger.anatomy.chest_scale import check_chest_scale

    try:
        value = float(text)
    except ValueError as error:
        raise ValueError(f"--chest-scale takes a number or 'auto', not {text!r}") from error
    return check_chest_scale(value)


def main(args):
    inputs = resolve_inputs(args)
    inherit_from = inputs["inherit_from"]
    template_path = args.coronary_template
    if template_path is None and inherit_from is not None:
        recipes = json.loads(Path(inherit_from).read_text())
        if "coronary_template" in recipes:  # the recipes folder in Git
            template_path = Path(inherit_from).parent / recipes["coronary_template"]
        else:  # a v1 model.json
            scene = Path(recipes["default_scenes"]["ct_mr"])
            template_path = scene.parent / "network" / "vascular.json"
    path, report = fit_anatomy(
        inputs["asset"], inputs["case"], inputs["run"], args.output, time_s=args.time_s,
        device=args.device, inherit_from=inherit_from, name=args.name,
        template_path=template_path, sweep_relative=args.sweep_relative,
        initial_pose=args.initial_pose, sac_film_mm=args.sac_film_mm,
        positions=("ct_mr", "us") if args.positions == "both" else ("ct_mr",),
        chest_scale=_chest_scale_argument(inputs["chest_scale"]),
    )  # fmt: skip
    seconds = report["seconds"]
    print(json.dumps({k: round(v, 3) for k, v in seconds.items()}, indent=1))
    print("model", path)
    return 0
