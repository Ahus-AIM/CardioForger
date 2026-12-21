"""Rigid heart poses and the Gaussian chest push, evaluated on the GPU (model v2 fit).

Two positions, one chain. The native heart (metres) reaches the chest frame (CT millimetres)
through the nominal placement of the chest asset (``x_mm = x_m A^T + b``), then through the pose
of the position. ``ct_mr`` fits that pose; ``us`` fits a second rigid pose on top of it and then
the Gaussian push of the chest (``us`` map of ``chest_field_us``). The stored ``heart_pose`` of a
position is the composite of the two rigid maps, in the convention of ``RigidPose`` (about a pivot).

``fit_ct_mr`` minimizes one stated objective (``CtMrObjective``): port mismatch of the native
stub rims against the chest graph ports, chamber-centroid residuals against the CT heart,
CT-envelope excess of the epicardium and penetration of bone, chest wall, diaphragm and organs.

``fit_us_pose`` reproduces ``rigid_contact.fit_rigid_pose`` and ``anatomy_position_fit.search_pose``
(same residual terms, seeds, bounds, acceptance and gates, same attempt record): the CPU
least-squares over dense path samples becomes a batched Levenberg-Marquardt over all seeds with
the same terms, sampled from the bone distance field on the GPU.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import torch
import torch.nn.functional as F
from scipy.spatial.transform import Rotation

from cardioforger.anatomy import labels as label_codes
from cardioforger.anatomy.us_position import RigidPose

RIGID_LABELS = (30, 31, 32, 33, 34, 35, 36, 37, 38, 41, label_codes.EPICARDIAL_FAT_LABEL)
"""Mesh labels of the rigid-transport solid: the heart tissue and, for a heart that carries it, the
simulated epicardial fat (the fat is part of the heart the chest must clear; a mesh without it is
unchanged)."""
EPICARDIAL_LABELS = (30, 31, 32, 33, label_codes.EPICARDIAL_FAT_LABEL)
"""Mesh labels whose free faces make the epicardial (sac side) surface of the heart."""
DEFAULT_APEX_TARGET_MM = 9.0
FALLBACK_APEX_TARGETS_MM = (9.0, 10.0, 11.0, 12.0)
BONE_CLEARANCE_MM = 0.7
PATH_TIMES = (0.2, 0.4, 0.6, 0.8, 1.0)
GAUSSIAN_SIGMA_MM = 150.0
MAX_AMPLITUDE_MM = 30.0
MAX_BONE_MOVE_MM = 30.0
BONE_FACTORS = (1.0, 0.8, 0.6, 0.4, 0.2, 0.0)
SEED_YAWS = (-5.0, -10.0, -15.0, 0.0, 5.0, 10.0, 15.0, -20.0, 20.0)
SCAN_REGION_MM = ((-130.0, -122.0, -106.0), (130.0, 82.0, 132.0))
"""Box (native mm, two corners) of the default scanner region of the moving-frame audit
(``moving_audit.REGION_MM``): the pose keeps it inside the chest data."""
SWEEP_REACH_MM = 12.0
MAX_RESELECT = 4
LOWER = np.array([-30, -30, -30, -20, -30, -25], float)
UPPER = np.array([30, 30, 30, 35, 30, 25], float)


# ---------------------------------------------------------------------------- utilities
def rodrigues(w):
    """Rotation matrices of rotation vectors ``w`` [...,3] (torch, any float dtype; differentiable
    at zero)."""
    a2 = (w * w).sum(-1)
    small = a2 < 1e-12
    angle = torch.sqrt(torch.where(small, torch.ones_like(a2), a2))
    sinc = torch.where(small, 1.0 - a2 / 6.0, torch.sin(angle) / angle)
    cosc = torch.where(small, 0.5 - a2 / 24.0, (1.0 - torch.cos(angle)) / angle**2)
    zero = torch.zeros_like(a2)
    k = torch.stack(
        [zero, -w[..., 2], w[..., 1], w[..., 2], zero, -w[..., 0], -w[..., 1], w[..., 0], zero], -1
    ).reshape(*w.shape[:-1], 3, 3)
    eye = torch.eye(3, dtype=w.dtype, device=w.device).expand_as(k)
    return eye + sinc[..., None, None] * k + cosc[..., None, None] * (k @ k)


class SdfBox:
    """Trilinear scalar field on a regular box (origin of voxel 0, uniform spacing), torch."""

    def __init__(self, values, origin_mm, spacing_mm, device, outside=None):
        self.values = torch.as_tensor(
            values if isinstance(values, torch.Tensor) else np.asarray(values),
            dtype=torch.float32,
            device=device,
        )
        self.origin = torch.as_tensor(
            np.asarray(origin_mm, float), dtype=torch.float32, device=device
        )
        self.spacing = float(spacing_mm)
        self.outside = outside
        n = torch.tensor(self.values.shape, dtype=torch.float32, device=device)
        self._scale = 2.0 / ((n - 1) * self.spacing)

    def __call__(self, points):
        flat = points.reshape(-1, 3).to(torch.float32)
        g = ((flat - self.origin) * self._scale - 1.0).flip(-1)  # (z, y, x) for grid_sample
        out = F.grid_sample(
            self.values[None, None], g.reshape(1, 1, 1, -1, 3),
            mode="bilinear", padding_mode="border", align_corners=True,
        ).reshape(points.shape[:-1])  # fmt: skip
        return out


@dataclass
class Placement:
    """Native metres -> chest millimetres: nominal placement, then one rigid pose.

    ``pose`` maps CT-frame points ``y`` to ``R (y - pivot) + pivot + tau``."""

    matrix: np.ndarray
    offset: np.ndarray
    pivot: np.ndarray = field(default_factory=lambda: np.zeros(3))
    rotation: np.ndarray = field(default_factory=lambda: np.eye(3))
    translation: np.ndarray = field(default_factory=lambda: np.zeros(3))

    def nominal(self, x_m):
        return np.asarray(x_m) @ self.matrix.T + self.offset

    def forward(self, x_m):
        y = self.nominal(x_m)
        return (y - self.pivot) @ self.rotation.T + self.pivot + self.translation

    def inverse(self, p_mm):
        y = (np.asarray(p_mm) - self.pivot - self.translation) @ self.rotation + self.pivot
        return (y - self.offset) @ np.linalg.inv(self.matrix).T

    def rigid_pose(self):
        return RigidPose(
            self.pivot.copy(),
            self.translation.copy(),
            Rotation.from_matrix(self.rotation).as_rotvec(),
        )

    def then(self, rotation, translation, pivot):
        """This placement followed by the rigid map ``p -> R (p - pivot) + pivot + t``."""
        r = rotation @ self.rotation
        t = rotation @ (self.pivot + self.translation - pivot) + pivot + translation - self.pivot
        return Placement(self.matrix, self.offset, self.pivot, r, t)


@dataclass
class NativeGeometry:
    """The source frame's heart as the fit needs it (native metres, float64)."""

    positions_m: np.ndarray
    rigid_nodes: np.ndarray
    surface_nodes: np.ndarray
    cavity_centroids_m: dict
    mitral_m: np.ndarray
    ports: dict
    """Per port: centre_m, axis (unit, away from the heart), radius_lumen_m, wall_m."""
    boundary_nodes: np.ndarray | None = None
    """Nodes on the free faces of the rigid-transport cells (outer surface of the native heart)."""

    @classmethod
    def build(cls, parts, positions_m, mitral_m, port_frames):
        x = np.asarray(positions_m, np.float64)
        cells = parts.cells.detach().cpu().numpy()
        labels = parts.labels.detach().cpu().numpy()
        rigid = np.unique(cells[np.isin(labels, RIGID_LABELS)])
        # epicardial and stub-free outer surface of the myocardium: free faces of labels 30..33
        myo = cells[np.isin(labels, EPICARDIAL_LABELS)]
        faces = np.concatenate(
            [myo[:, [1, 2, 3]], myo[:, [0, 2, 3]], myo[:, [0, 1, 3]], myo[:, [0, 1, 2]]]
        )
        key = np.sort(faces, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        free = faces[counts[inverse.ravel()] == 1]
        on_cavity = np.unique(
            np.concatenate(
                [np.asarray(t.detach().cpu()).ravel() for t in parts.cavity_triangles.values()]
            )
        )
        surface = np.setdiff1d(np.unique(free), on_cavity)
        centroids = {}
        for name, tri in parts.cavity_triangles.items():
            t = np.asarray(tri.detach().cpu())
            a, b, c = x[t[:, 0]], x[t[:, 1]], x[t[:, 2]]
            vol = (a * np.cross(b, c)).sum(1) / 6.0
            centroids[name] = ((a + b + c) / 4.0 * vol[:, None]).sum(0) / vol.sum()
        # the rigid-transport cells: myocardium, valve blocks, stub 38, apposition band. Label
        # 39 (blood-passage stub), the root walls (40) and the curtain (42) are not in the sweep:
        # with every native node the pose solver leaves its basin (41 degrees, 23 mm; recorded in
        # the round-2 evidence), because stub 39 lies in the airway at the nominal placement
        solid = cells[np.isin(labels, RIGID_LABELS)]
        all_faces = np.concatenate(
            [solid[:, [1, 2, 3]], solid[:, [0, 2, 3]], solid[:, [0, 1, 3]], solid[:, [0, 1, 2]]]
        )
        key = np.sort(all_faces, axis=1)
        _, inverse, counts = np.unique(key, axis=0, return_inverse=True, return_counts=True)
        boundary = np.unique(all_faces[counts[inverse.ravel()] == 1])
        return cls(
            x, rigid, surface, centroids, np.asarray(mitral_m, np.float64), port_frames, boundary
        )


def lv_apex(parts, positions_m):
    """``anatomy_volume_review.landmarks``: the LV apex (derived) in the same coordinates."""
    x = np.asarray(positions_m, np.float64)
    cells = parts.cells.detach().cpu().numpy()
    labels = parts.labels.detach().cpu().numpy()
    lv = x[np.unique(np.asarray(parts.cavity_triangles["LV"].detach().cpu()))]
    base = x[np.unique(cells[labels == 37])].mean(0)
    axis = np.linalg.svd(lv - lv.mean(0), full_matrices=False)[2][0]
    axis *= np.sign(axis @ (lv.mean(0) - base))
    return lv[np.argmax((lv - lv.mean(0)) @ axis)]


# ---------------------------------------------------------------------------- ct_mr pose
@dataclass(frozen=True)
class CtMrObjective:
    """Weights (residual scales) of the ``ct_mr`` placement objective. A residual of 1 costs one
    unit; the sum of squares is minimized."""

    port_position_mm: float = 5.0
    port_axis_deg: float = 20.0
    port_huber: float = 3.0
    centroid_mm: float = 6.0
    envelope_margin_mm: float = 4.0
    envelope_scale_mm: float = 4.0
    envelope_weight: float = 3.0
    bone_clearance_mm: float = 1.2  # margin above the 0.7 mm gate: the penalty is soft
    obstacle_clearance_mm: float = 0.5
    sac_margin_mm: float = (
        4.4  # twice the median sac thickness (2.2 mm): the sac is thicker over the swellings
    )
    yielding_scale_mm: float = 0.4
    """Weak preference for less overlap with the yielding set (the accommodation moves it aside):
    root of the mean over the swept native and epicardial nodes of the squared
    ``max(0, -signed distance)/yielding_scale_mm``."""
    scan_region_margin_mm: float = 1.5
    scan_region_scale_mm: float = 0.5
    penetration_scale_mm: float = 0.15
    pose_regulariser: float = 1e-3

    def statement(self):
        return (
            "sum of squares of, per port that has a CT vessel: the lateral offset of the stub rim "
            "from the CT centreline at its nearest point (the match point)/port_position_mm and "
            "|stub axis - centreline tangent there|/(port_axis_deg in rad), each passed through a "
            "pseudo-Huber loss of scale port_huber (vessel_join.CentrelineMatch; the valve-level "
            "port distance is not used); "
            "(native chamber centroid - CT chamber centroid)/centroid_mm for LV, RV, LA, RA; "
            "envelope_weight * rms over the myocardial surface nodes of max(0, CT heart envelope "
            "signed distance - envelope_margin_mm)/envelope_scale_mm; "
            "max(0, bone_clearance - bone distance) and "
            "max(0, obstacle_clearance - distance to the non-yielding obstacles) of the rigid "
            "nodes of the source frame, over penetration_scale_mm; the same hinge for the rigid "
            "nodes of every sampled frame of the beat (swept: native heart over the obstacles) and "
            "max(0, sac_margin - distance to the obstacles) of the epicardial nodes of every "
            "sampled frame (swept: the pericardial layers, sac_margin = typical sac thickness "
            "above the epicardium); the rigid obstacles are bone and the chest wall (lung and fat "
            "yield); the yielding set (diaphragm and the organs under it, trachea with the main "
            "bronchi, oesophagus, descending aorta; the accommodation of the mediastinum moves it "
            "aside) enters only as the rms over the same swept nodes of "
            "max(0, -signed distance)/yielding_scale_mm, a weak preference; "
            "max(0, scan_region_margin - distance to the faces "
            "of the chest data)/scan_region_scale of the eight corners of the default scanner "
            "region (a pose that tilts the scanner region out of the CT crop is not a placement); "
            "a weak pose regulariser"
        )


class CapturedResiduals:
    """``residuals(p)`` replayed as one CUDA graph: the same kernels on the same data, launched
    once instead of as the hundred small operations of the Python function. Valid for as long as
    the function's closed-over data (the selected swept nodes, the switches) stay as they were when
    the graph was captured; a CPU function is returned as it is."""

    WARMUP = 3

    def __init__(self, residuals, p0):
        self.function = residuals
        p0 = p0.detach()
        self.graph = None
        if p0.device.type != "cuda":
            return
        self.pose = p0.clone()
        stream = torch.cuda.Stream(device=p0.device)
        stream.wait_stream(torch.cuda.current_stream(p0.device))
        with torch.no_grad(), torch.cuda.stream(stream):
            for _ in range(self.WARMUP):  # kernels and workspaces are made before the capture
                residuals(self.pose)
        torch.cuda.current_stream(p0.device).wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.no_grad(), torch.cuda.graph(graph):
            self.out = residuals(self.pose)
        self.graph = graph

    def __call__(self, p):
        if self.graph is None:
            return self.function(p)
        self.pose.copy_(p.detach())
        self.graph.replay()
        return self.out.clone()


def _levenberg_marquardt_pose(
    residuals, p0, iterations=150, steps=(2e-4, 2e-4, 2e-4, 0.02, 0.02, 0.02), tolerance=1e-7
):
    """Gauss-Newton with Levenberg damping for the six pose parameters (forward differences),
    restarted (fresh damping) until a restart changes nothing: the hinge terms make a single
    run stop on a damping spike before the minimum. The residuals are captured once as a CUDA
    graph (``CapturedResiduals``): they do not change during the run."""
    total = 0
    residuals = CapturedResiduals(residuals, p0)
    for _ in range(4):
        p, n = _lm_run(residuals, p0, iterations, steps, tolerance)
        total += n
        if n <= 2:
            break
        p0 = p
    return p, total


def _lm_run(residuals, p0, iterations, steps, tolerance):
    p = p0.clone()
    step = torch.as_tensor(steps, dtype=p.dtype, device=p.device)
    r = residuals(p)
    cost = float((r * r).sum())
    lam, done = 1e-2, 0
    for done in range(1, iterations + 1):  # noqa: B007
        columns = []
        for k in range(6):
            q = p.clone()
            q[k] += step[k]
            columns.append((residuals(q) - r) / step[k])
        jt = torch.stack(columns, 0)  # [6, R]: the normal equations as elementwise reductions
        g, h = (
            torch.cat([(jt * r).sum(1), (jt[:, None, :] * jt[None, :, :]).sum(-1).reshape(-1)])
            .cpu()
            .split([6, 36])
        )  # fmt: skip  (one transfer, one wait)
        h = h.reshape(6, 6)
        improved = False
        while lam < 1e10:
            delta = torch.linalg.solve(h + lam * torch.diag(h.diagonal().clamp_min(1e-9)), -g)
            trial = p + delta.to(p.device)
            rt = residuals(trial)
            ct = float((rt * rt).sum())
            if ct < cost:
                gain = cost - ct
                p, r, cost, lam, improved = trial, rt, ct, lam / 3.0, True
                break
            lam *= 4.0
        if not improved or gain < tolerance * (1.0 + cost):
            break
    return p, done


def landmark_placement(geometry, asset):
    """Nominal placement ``(A, b)`` (``x_mm = x_m A^T + b``) of a heart whose native frame is not
    the asset's: the rigid map (unit scale in millimetres) of the four chamber centroids of the
    source frame onto the chamber centroids of the CT heart of the chest (``landmarks.json``), by
    the proper rotation of the least-squares fit (Kabsch). The pose search then starts from it as
    it does from the asset's own nominal placement."""
    landmarks = asset.json("landmarks.json")["ct_heart"]
    names = [n for n in ("LV", "RV", "LA", "RA") if n in geometry.cavity_centroids_m]
    if len(names) < 3 or any(n not in landmarks for n in names):
        raise ValueError("A landmark placement needs three or four chamber centroids in the asset")
    x = np.asarray([geometry.cavity_centroids_m[n] for n in names], float) * 1000.0
    y = np.asarray([landmarks[n]["centroid_mm"] for n in names], float)
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rotation = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return 1000.0 * rotation, yc - rotation @ xc


def scaled_nominal_placement(geometry, asset):
    """Nominal placement ``(A, b)`` of the asset's own heart in a scaled chest (``chest_scale``).

    The asset of a scaled chest states its heart's placement as a similarity (matrix ``s A``); the
    simulated heart is not scaled, so the rigid part ``A`` is kept and the offset fixed so that the
    heart's rigid-node centroid lands where the similarity puts it."""
    similarity = asset.similarity
    if similarity is None:
        return asset.placement
    a_view, b_view = asset.placement
    a = a_view / similarity.scale
    centroid = np.asarray(geometry.positions_m, float)[geometry.rigid_nodes].mean(0)
    return a, a_view @ centroid + b_view - a @ centroid


def fit_ct_mr(geometry, asset, graph, device, objective=None, port_term=None, swept=None):
    """Rigid ``ct_mr`` pose of the native heart in the chest; returns (Placement, report).

    ``swept`` (optional) holds the heart over the beat: ``rigid_m`` [F, N, 3] and ``surface_m``
    [F, M, 3] native-metre positions of the rigid and epicardial nodes at F sampled frames."""
    A, b = asset.placement
    base = Placement(A, b)
    d = torch.device(device)
    f64 = dict(dtype=torch.float64, device=d)
    nominal = lambda x: torch.as_tensor(base.nominal(x), **f64)  # noqa: E731
    X = nominal(geometry.positions_m)
    rigid, surf = X[geometry.rigid_nodes], X[geometry.surface_nodes]
    pivot = rigid.mean(0)
    landmarks = asset.json("landmarks.json")["ct_heart"]
    names = [n for n in ("LV", "RV", "LA", "RA") if n in geometry.cavity_centroids_m]
    cav = torch.stack([nominal(geometry.cavity_centroids_m[n][None])[0] for n in names])
    cav_target = torch.as_tensor(np.array([landmarks[n]["centroid_mm"] for n in names]), **f64)
    port_names = [p.name for p in graph.ports if p.name in geometry.ports]
    port_c = torch.stack([nominal(geometry.ports[n]["centre_m"][None])[0] for n in port_names])
    port_n = torch.as_tensor(
        np.stack(
            [geometry.ports[n]["axis"] @ A.T / np.linalg.norm(A, axis=0)[0] for n in port_names]
        ),
        **f64,
    )
    port_n = port_n / port_n.norm(dim=1, keepdim=True)
    from cardioforger.anatomy.vessel_join import CentrelineMatch

    match = port_term or CentrelineMatch(graph, port_names, d)
    obst = asset.npz("obstacles.npz")
    bone = SdfBox(obst["bone_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
    solid = SdfBox(obst["obstacle_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
    yielding = (
        SdfBox(obst["yielding_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
        if "yielding_sdf_mm" in obst
        else None
    )
    ct = asset.npz("ct_heart.npz")
    envelope = SdfBox(ct["sdf_mm"], ct["origin_mm"], float(ct["spacing_mm"]), d)
    o = objective or CtMrObjective()
    grid = asset.grid
    box_lo = torch.as_tensor(
        np.asarray(grid["origin_mm"], float) - 0.5 * float(grid["spacing_mm"]), **f64
    )
    box_hi = box_lo + torch.as_tensor(np.asarray(grid["shape"], float), **f64) * float(
        grid["spacing_mm"]
    )
    lo_m, hi_m = (np.asarray(c, float) * 1e-3 for c in SCAN_REGION_MM)
    region = nominal(
        asset.from_asset_frame(  # the box is stated in the native frame of the asset's own heart
            np.array(
                [
                    [x, y, z]
                    for x in (lo_m[0], hi_m[0])
                    for y in (lo_m[1], hi_m[1])
                    for z in (lo_m[2], hi_m[2])
                ]
            )
        )
    )
    sweep_rigid = sweep_surface = None
    selection = {}
    prefer = {"yielding": False}  # the weak yielding preference joins after the rigid fit
    if swept is not None:
        sweep_rigid = nominal(np.asarray(swept["rigid_m"]).reshape(-1, 3))
        sweep_surface = nominal(np.asarray(swept["surface_m"]).reshape(-1, 3))
        selection["rigid"], selection["surface"] = sweep_rigid, sweep_surface
        n_swept = float(len(sweep_rigid) + len(sweep_surface)) ** 0.5

    def place(p):
        R = rodrigues(p[:3])
        return lambda y: (y - pivot) @ R.T + pivot + p[3:], R

    def robust(r):
        k = o.port_huber
        return torch.sqrt(2.0 * k * k * (torch.sqrt(1.0 + (r / k) ** 2) - 1.0) + 1e-18)

    def nearest(x):
        """Distance to the nearest obstacle, rigid or yielding."""
        return solid(x) if yielding is None else torch.minimum(solid(x), yielding(x))

    def reselect(p):
        """Swept nodes within ``SWEEP_REACH_MM`` of an obstacle at pose ``p`` (the others cannot
        reach one within the displacement of the stage; checked against all nodes afterwards)."""
        move, _ = place(p)
        selection["rigid"] = sweep_rigid[nearest(move(sweep_rigid)) <= SWEEP_REACH_MM]
        selection["surface"] = sweep_surface[nearest(move(sweep_surface)) <= SWEEP_REACH_MM]

    def unselected_violations(p):
        move, _ = place(p)
        bad = (solid(move(sweep_rigid)) < o.obstacle_clearance_mm).sum()
        bad = bad + (solid(move(sweep_surface)) < o.sac_margin_mm).sum()
        inside = (solid(move(selection["rigid"])) < o.obstacle_clearance_mm).sum()
        inside = inside + (solid(move(selection["surface"])) < o.sac_margin_mm).sum()
        return int(bad - inside)

    def residuals(p, sweep=True, full=False):
        move, R = place(p)
        lateral, tangent, _ = match(move(port_c), port_n @ R.T)
        r = [
            robust(lateral / o.port_position_mm),
            robust((port_n @ R.T - tangent).norm(dim=1) / np.deg2rad(o.port_axis_deg)),
            ((move(cav) - cav_target) / o.centroid_mm).reshape(-1),
            o.envelope_weight
            * (envelope(move(surf)) - o.envelope_margin_mm).clamp_min(0).to(torch.float64)
            / o.envelope_scale_mm
            / float(len(surf)) ** 0.5,
            (o.bone_clearance_mm - bone(move(rigid))).clamp_min(0) / o.penetration_scale_mm,
            (o.obstacle_clearance_mm - solid(move(rigid))).clamp_min(0) / o.penetration_scale_mm,
            o.pose_regulariser * p,
        ]
        if sweep:  # stage 2 only: the stage-1 pose is the unobstructed fit
            r.append(
                (
                    o.scan_region_margin_mm
                    - torch.minimum(move(region) - box_lo, box_hi - move(region)).amin(1)
                ).clamp_min(0)
                / o.scan_region_scale_mm
            )
        if sweep_rigid is not None and sweep:
            nodes = (
                (sweep_rigid, sweep_surface) if full else (selection["rigid"], selection["surface"])
            )
            r += [
                (o.obstacle_clearance_mm - solid(move(nodes[0]))).clamp_min(0)
                / o.penetration_scale_mm,
                (o.sac_margin_mm - solid(move(nodes[1]))).clamp_min(0) / o.penetration_scale_mm,
            ]
            if yielding is not None and prefer["yielding"]:
                # rms over all swept nodes (as the envelope term): the cost is the mean squared
                # overlap depth over the scale, independent of the number of sampled frames
                r += [
                    (-yielding(move(nodes[0]))).clamp_min(0) / o.yielding_scale_mm / n_swept,
                    (-yielding(move(nodes[1]))).clamp_min(0) / o.yielding_scale_mm / n_swept,
                ]
        return torch.cat([x.to(torch.float64) for x in r])

    # stage 1: the objective without the swept terms (L-BFGS from the nominal placement); stage 2:
    # the full objective from that pose by Levenberg-Marquardt over the swept nodes near an
    # obstacle, reselected at the new pose until no unselected node violates (six parameters,
    # finite-difference Jacobian; the ~10^5 hinge terms of the sweep are too stiff for L-BFGS)
    p = torch.zeros(6, requires_grad=True, **f64)
    opt = torch.optim.LBFGS(
        [p],
        lr=1.0,
        max_iter=200,
        line_search_fn="strong_wolfe",
        tolerance_grad=1e-9,
        tolerance_change=1e-12,
    )

    def closure(opt=opt, p=p):
        opt.zero_grad()
        loss = (residuals(p, sweep=False) ** 2).sum()
        loss.backward()
        return loss

    loss0 = float((residuals(p.detach(), sweep=False) ** 2).sum())
    opt.step(closure)
    p = p.detach().clone()
    iterations_1 = int(opt.state[opt._params[0]].get("n_iter", 0))
    stage1 = float((residuals(p, sweep=False) ** 2).sum())
    stage1_full = float((residuals(p, full=True) ** 2).sum())
    iterations, rounds = 0, 0
    candidates = []
    centroid_shift = None
    if sweep_rigid is not None:
        # two stage-2 starts, the stage-1 pose and the nominal placement; the pose is chosen by a
        # stated rule, not by the order of the starts: fewer swept nodes inside the rigid set
        # (clearance / sac margin), then the smaller rms chamber-centroid residual
        for label, start in (("continuation", p), ("nominal", torch.zeros_like(p))):
            q = start
            n_lm = 0
            for rounds_k in range(1, MAX_RESELECT + 1):  # noqa: B007
                reselect(q)
                q, n = _levenberg_marquardt_pose(residuals, q)
                n_lm += n
                if unselected_violations(q) == 0:
                    break
            move_q, _ = place(q)
            violating = int((solid(move_q(sweep_rigid)) < o.obstacle_clearance_mm).sum()) + int(
                (solid(move_q(sweep_surface)) < o.sac_margin_mm).sum()
            )
            centroid_rms = float(((move_q(cav) - cav_target) ** 2).sum(1).mean().sqrt())
            candidates.append(
                {
                    "start": label,
                    "pose": q,
                    "loss": float((residuals(q, full=True) ** 2).sum()),
                    "rigid_violating_nodes": violating,
                    "centroid_rms_mm": centroid_rms,
                    "lm_iterations": n_lm,
                    "selection_rounds": rounds_k,
                    "selection": {k: len(v) for k, v in selection.items()},
                }
            )
        chosen = min(candidates, key=lambda c: (c["rigid_violating_nodes"], c["centroid_rms_mm"]))
        p, iterations, rounds = chosen["pose"], chosen["lm_iterations"], chosen["selection_rounds"]
        unconstrained = p
        if yielding is not None:
            # the yielding set (organs, airway, descending aorta) is accommodated by the warp:
            # from the rigid-only pose a weak preference for less overlap with it
            prefer["yielding"] = True
            for _ in range(MAX_RESELECT):
                reselect(p)
                p, n = _levenberg_marquardt_pose(residuals, p)
                iterations += n
                if unselected_violations(p) == 0:
                    break
        reselect(p)
        move_u, _ = place(unconstrained)
        move_p, _ = place(p)
        centroid_shift = {
            n: float((move_p(cav[i : i + 1])[0] - move_u(cav[i : i + 1])[0]).norm())
            for i, n in enumerate(names)
        }
    best = (float((residuals(p, full=True) ** 2).sum()), p, loss0)
    loss, p, loss0 = best
    move, R = place(p)
    R_np, tau = R.cpu().numpy(), p[3:].cpu().numpy()
    placement = Placement(A, b, pivot.cpu().numpy(), R_np, tau)
    # per-term report
    lateral, tangent, found = match(move(port_c), port_n @ R.T)
    cos = ((port_n @ R.T) * tangent).sum(1).clamp(-1, 1)
    terms = residuals(p, full=True)
    sizes = [
        len(port_names), len(port_names), len(cav) * 3, len(surf), len(rigid), len(rigid), 6,
        len(region),
    ]  # fmt: skip
    term_names = [
        "port_position",
        "port_axis",
        "centroid",
        "envelope",
        "bone",
        "obstacle",
        "regulariser",
        "scan_region_coverage",
    ]
    if sweep_rigid is not None:
        sizes += [len(sweep_rigid), len(sweep_surface)]
        term_names += ["swept_native_obstacle", "swept_sac_obstacle"]
        if yielding is not None:
            sizes += [len(sweep_rigid), len(sweep_surface)]
            term_names += ["swept_native_yielding", "swept_sac_yielding"]
    parts_cost = {}
    for name, chunk in zip(term_names, torch.split(terms, sizes), strict=True):
        parts_cost[name] = float((chunk**2).sum())
    report = {
        "loss_terms": parts_cost,
        "objective": o.statement(),
        "weights": o.__dict__,
        "loss_initial": loss0,
        "loss_stage1_without_swept_terms": stage1,
        "loss_stage1_pose_with_swept_terms": stage1_full,
        "stage1_lm_iterations": iterations_1,
        "swept_lm_iterations": iterations,
        "swept_selection_rounds": rounds,
        "stage2_candidates": [
            {k: (v.tolist() if hasattr(v, "tolist") else v) for k, v in c.items()}
            for c in candidates
        ],
        "centroid_shift_by_yielding_preference_mm": centroid_shift,
        "stage2_rule": "fewer swept nodes inside the rigid set, then smaller rms centroid residual",
        "swept_nodes_selected": [len(selection["rigid"]), len(selection["surface"])]
        if selection
        else None,
        "loss_final": loss,
        "pose_rotation_deg": float(np.rad2deg(p[:3].norm().item())),
        "pose_translation_mm": float(tau @ tau) ** 0.5,
        "port_mismatch": {
            n: {
                "lateral_offset_mm": float(lateral[i]),
                "distance_to_centreline_mm": float(found["distance_to_centreline_mm"][i]),
                "axis_to_tangent_deg": float(torch.rad2deg(torch.arccos(cos[i]))),
                "match_arclength_mm": float(found["arclength_mm"][i]),
                "rim_before_vessel_start": bool(found["at_vessel_start"][i]),
            }
            for i, n in enumerate(port_names)
        },
        "ports_without_graph_port": sorted(set(geometry.ports) - set(port_names)),
        "chamber_centroid_residual_mm": {
            n: float((move(cav[i : i + 1])[0] - cav_target[i]).norm()) for i, n in enumerate(names)
        },
        "envelope_excess_mm_max": float(
            (envelope(move(surf)) - o.envelope_margin_mm).clamp_min(0).max()
        ),
        "min_bone_distance_mm": float(bone(move(rigid)).min()),
        "min_obstacle_distance_mm": float(solid(move(rigid)).min()),
        "scan_region_margin_to_chest_data_mm": float(
            torch.minimum(move(region) - box_lo, box_hi - move(region)).min()
        ),
    }
    if sweep_rigid is not None:
        n_frames = len(swept["rigid_m"])
        native_d = solid(move(sweep_rigid)).reshape(n_frames, -1)
        sac_d = solid(move(sweep_surface)).reshape(n_frames, -1)
        report["swept"] = {
            "frames": n_frames,
            "times_s": [float(t) for t in swept.get("times_s", [])],
            "min_native_obstacle_distance_mm": float(native_d.min()),
            "min_native_obstacle_distance_by_frame_mm": [float(x) for x in native_d.amin(1)],
            "min_epicardial_obstacle_distance_mm": float(sac_d.min()),
            "min_epicardial_obstacle_distance_by_frame_mm": [float(x) for x in sac_d.amin(1)],
            "native_nodes_inside_obstacle": int((native_d < 0).sum()),
            "sac_margin_mm": o.sac_margin_mm,
            "sac_margin_violated_nodes": int((sac_d < o.sac_margin_mm).sum()),
        }
        if yielding is not None:  # to be accommodated by the warp, not a placement fault
            yn = yielding(move(sweep_rigid)).reshape(n_frames, -1)
            ys = yielding(move(sweep_surface)).reshape(n_frames, -1)
            report["swept"]["to_be_accommodated"] = {
                "native_nodes_inside_yielding_set": int((yn < 0).sum()),
                "min_native_yielding_distance_mm": float(yn.min()),
                "epicardial_nodes_inside_yielding_set": int((ys < 0).sum()),
                "min_epicardial_yielding_distance_mm": float(ys.min()),
            }
    return placement, report


# ---------------------------------------------------------------------------- us pose
@dataclass
class UsPoseProblem:
    points: torch.Tensor  # rigid nodes in the ct_mr frame, float64 [N,3]
    surface: torch.Tensor
    apex: torch.Tensor
    mitral: torch.Tensor
    bone: SdfBox
    fixed: SdfBox
    d: torch.Tensor  # mitral to apex unit vector
    across: torch.Tensor
    up: torch.Tensor

    def pose_matrices(self, x, t=1.0):
        """Rotation [B,3,3] and translation [B,3] of parameters ``x`` [B,6] at path time ``t``."""
        x = torch.as_tensor(x)
        R = rodrigues(torch.deg2rad(x[:, :3]) * t)
        tr = t * (x[:, 3:4] * self.d + x[:, 4:5] * self.across + x[:, 5:6] * self.up)
        return R, tr

    def forward(self, pts, x, t=1.0):
        R, tr = self.pose_matrices(x, t)
        return torch.einsum("bij,nj->bni", R, pts - self.mitral) + self.mitral + tr[:, None]


def _us_problem(placement, geometry, parts, asset, device):
    d = torch.device(device)
    f64 = dict(dtype=torch.float64, device=d)
    pts = torch.as_tensor(placement.forward(geometry.positions_m[geometry.rigid_nodes]), **f64)
    surf = torch.as_tensor(placement.forward(geometry.positions_m[geometry.surface_nodes]), **f64)
    apex = torch.as_tensor(placement.forward(lv_apex(parts, geometry.positions_m)[None])[0], **f64)
    mitral = torch.as_tensor(placement.forward(geometry.mitral_m[None])[0], **f64)
    obst = asset.npz("obstacles.npz")
    bone = SdfBox(obst["bone_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
    fixed = SdfBox(obst["fixed_sdf_mm"], obst["origin_mm"], float(obst["spacing_mm"]), d)
    axis = apex - mitral
    axis = axis / axis.norm()
    across = torch.linalg.cross(axis, torch.tensor([0.0, 0.0, 1.0], **f64))
    if across.norm() < 1e-6:
        across = torch.linalg.cross(axis, torch.tensor([0.0, 1.0, 0.0], **f64))
    across = across / across.norm()
    up = torch.linalg.cross(axis, across)
    return UsPoseProblem(pts, surf, apex, mitral, bone, fixed, axis, across, up)


def _us_residual(problem, x, target, band):
    """Residuals [B,K] of ``rigid_contact.fit_rigid_pose`` for parameters ``x`` [B,6]."""
    terms = []
    for t in PATH_TIMES:
        moved = problem.forward(problem.points, x, t)
        terms.append((problem.bone(moved) - BONE_CLEARANCE_MM).to(torch.float64))
    if band is not None:
        moved = problem.forward(problem.surface, x)
        terms.append((problem.fixed(moved).clamp_min(0.0) - band).to(torch.float64))
    c = torch.cat(terms, 1)
    ap = problem.bone(problem.forward(problem.apex[None], x))[:, 0].to(torch.float64)
    reg = torch.cat([x[:, :3] * 0.03, ((x[:, 3] - 20) * 0.03)[:, None], x[:, 4:] * 0.05], 1)
    return torch.cat([c.clamp_max(0) * 100.0, (ap - target)[:, None], reg], 1)


def _levenberg_marquardt(problem, x0, target, band, iterations=60):
    lo = torch.as_tensor(LOWER, dtype=torch.float64, device=x0.device)
    hi = torch.as_tensor(UPPER, dtype=torch.float64, device=x0.device)
    x = x0.clone()
    lam = torch.full((len(x),), 1e-2, dtype=torch.float64, device=x.device)
    r = _us_residual(problem, x, target, band)
    cost = 0.5 * (r**2).sum(1)
    quiet = 0
    for _ in range(iterations):
        # the six finite-difference columns in one batched evaluation
        steps = 1e-3 * x.abs().clamp_min(1.0)
        pert = x[None].repeat(6, 1, 1)
        for k in range(6):
            pert[k, :, k] += steps[:, k]
        rp = _us_residual(problem, pert.reshape(-1, 6), target, band).reshape(6, len(x), -1)
        Jt = ((rp - r[None]) / steps.T[:, :, None]).permute(1, 0, 2).contiguous()  # [B,6,K]
        # the products of a [B,6,K] Jacobian with K ~ 1.5e5 as one elementwise reduction (about 0.6
        # ms; a batched GEMM with a 6 x 6 output takes 30 ms in float64 here); same float64 values
        # up to the order of the sum (relative 3e-14)
        g = (Jt * r[:, None, :]).sum(-1)
        H = (Jt[:, :, None, :] * Jt[:, None, :, :]).sum(-1)
        diag = torch.diag_embed(H.diagonal(dim1=1, dim2=2).clamp_min(1e-9))
        # nine 6x6 systems: the CPU solves them in microseconds, cuSOLVER pays tens of ms per call
        system = (H + lam[:, None, None] * diag).cpu()
        delta = -torch.linalg.solve(system, g.cpu()[..., None])[..., 0].to(g.device)
        xn = torch.minimum(torch.maximum(x + delta, lo), hi)
        rn = _us_residual(problem, xn, target, band)
        cn = 0.5 * (rn**2).sum(1)
        better = cn < cost
        gain = float(torch.where(better, cost - cn, torch.zeros_like(cost)).max())
        x = torch.where(better[:, None], xn, x)
        r = torch.where(better[:, None], rn, r)
        cost = torch.where(better, cn, cost)
        lam = torch.where(better, lam / 3.0, lam * 4.0).clamp(1e-8, 1e8)
        # converged: no seed gained more than 1e-7 of the largest cost for three iterations in a row
        quiet = quiet + 1 if gain < 1e-7 * (1.0 + float(cost.max())) else 0
        if quiet >= 3:
            break
    return x, cost


def all_frames_measures(problem, placement, boundary_by_frame_m, x):
    """Clearances of the pose ``x`` ([1,6]) over every frame, not only the source frame.

    ``boundary_by_frame_m``: [F, M, 3] native-metre positions of the outer surface nodes of the
    rigid solid in each frame. Returns the least bone clearance over the 81 poses of the path and
    all frames, and the least fixed-tissue distance at the final pose over all frames (the two
    gates of ``fit_us_pose`` that read the source frame)."""
    f64 = dict(dtype=torch.float64, device=problem.mitral.device)
    frames = np.asarray(boundary_by_frame_m)
    moved = torch.as_tensor(placement.forward(frames.reshape(-1, 3)), **f64)
    path = torch.linspace(0, 1, 81, **f64)
    bone = torch.stack([problem.bone(problem.forward(moved, x, float(t))).amin() for t in path])
    fixed = problem.fixed(problem.forward(moved, x)).amin()
    return {
        "frames": len(frames),
        "nodes_per_frame": int(frames.shape[1]),
        "min_bone_clearance_over_path_mm": float(bone.min()),
        "min_fixed_distance_mm": float(fixed),
    }


def fit_us_pose(
    placement, geometry, parts, asset, native_layer, device, log=None, boundary_by_frame_m=None
):
    """Rigid ``us`` pose on top of ``placement`` with the v1 search rule and gates.

    Returns (rotation, translation, pivot, report): the pose maps ct_mr-frame points ``y`` to
    ``R (y - pivot) + pivot + translation`` with ``pivot`` the mitral center; ``report`` records
    every attempt (``placement_search``).

    The search and its gates read the source frame. With ``boundary_by_frame_m`` (the outer surface
    nodes of the rigid solid in every frame of the beat, native metres, [F, M, 3]) the report also
    holds ``all_frames``: the same clearances of the selected pose over every frame, for
    ``pose_checks.us_conditions``. They never change the pose and never refuse it."""
    problem = _us_problem(placement, geometry, parts, asset, device)
    d = torch.device(device)
    obst = asset.npz("obstacles.npz")
    spacing = float(obst["spacing_mm"])
    initial = problem.bone(problem.points)
    if float(initial.min()) < BONE_CLEARANCE_MM:
        raise ValueError(
            f"Source heart already violates fit clearance: {float(initial.min()):.2f} mm to bone"
        )
    pivot0 = problem.points[int(initial.argmin())]
    seeds = []
    for yaw in SEED_YAWS:
        angle = torch.tensor([0.0, 0.0, yaw], dtype=torch.float64, device=d)
        r = rodrigues(torch.deg2rad(angle))
        rel = pivot0 - problem.mitral
        v = rel - r @ rel
        seeds.append(
            torch.cat(
                [angle, (v @ problem.d)[None], (v @ problem.across)[None], (v @ problem.up)[None]]
            )
        )
    seeds = torch.stack(seeds)
    attempts = []
    candidates = [(DEFAULT_APEX_TARGET_MM, None), *((t, spacing) for t in FALLBACK_APEX_TARGETS_MM)]
    for target, clearance in candidates:
        x, cost = _levenberg_marquardt(problem, seeds, target, clearance)
        times = torch.linspace(0, 1, 81, device=d)
        minima = torch.stack(
            [problem.bone(problem.forward(problem.points, x, float(t))).amin(1) for t in times]
        ).amin(0)
        ap = problem.bone(problem.forward(problem.apex[None], x))[:, 0].to(torch.float64)
        xs = x
        score = (
            (ap - target) ** 2
            + 0.003 * (xs[:, :3] ** 2).sum(1)
            + 0.005 * (xs[:, 3] - 20) ** 2
            + 0.01 * (xs[:, 4:] ** 2).sum(1)
        )
        seed_rows = [
            {
                "seed_yaw_deg": float(SEED_YAWS[i]),
                "parameters": xs[i].tolist(),
                "qualified": bool(minima[i] >= 0.5),
                "minimum_clearance_mm": float(minima[i]),
                "score": float(score[i]),
                "cost": float(cost[i]),
            }
            for i in range(len(SEED_YAWS))
        ]
        qualified = [i for i in range(3) if seed_rows[i]["qualified"]] or [
            i for i in range(len(SEED_YAWS)) if seed_rows[i]["qualified"]
        ]
        record = {
            "target_apex_bone_distance_mm": target,
            "fixed_band_search_clearance_mm": clearance,
            "seeds": seed_rows,
            "extended_seed_search": not any(seed_rows[i]["qualified"] for i in range(3)),
            "fixed_chest_tissue_clearance_mm": None,
            "rigid_raster_fixed_overlap_voxels": None,
            "verdict": "accepted",
        }
        attempts.append(record)
        if not qualified:
            record["verdict"] = "No rigid candidate met the unrelaxed path clearance"
            continue
        i = min(qualified, key=lambda k: seed_rows[k]["score"])
        record["selected_seed_yaw_deg"] = float(SEED_YAWS[i])
        moved = problem.forward(problem.points, x[i : i + 1])[0]
        fixed_clearance = problem.fixed(moved)
        record["fixed_chest_tissue_clearance_mm"] = float(fixed_clearance.clamp_min(0).min())
        if bool((fixed_clearance <= 0).any()):
            record["verdict"] = (
                "Rigid candidate enters fixed chest-wall tissue; pose withheld: "
                f"{float(-fixed_clearance.min()):.1f} mm deep"
            )
            continue
        R, tr = problem.pose_matrices(x[i : i + 1])
        overlap = raster_overlap_voxels(
            asset, placement, R[0].cpu().numpy(), tr[0].cpu().numpy(), problem.mitral.cpu().numpy(),
            geometry, native_layer, device,
        )  # fmt: skip
        record["rigid_raster_fixed_overlap_voxels"] = overlap
        if overlap:
            record["verdict"] = (
                f"Rigid cardiac raster overlaps fixed chest tissue; pose withheld: {overlap} "
                "fixed voxels"
            )
            continue
        report = {
            "rule": "default search first (bone only); after a band or raster verdict the same "
            "search with the native surface one voxel clear of the fixed band as a final-pose "
            "constraint, at the default apex target then wider ones; the 0.7 mm bone clearance, "
            "8 mm band and raster condition are gated identically at every attempt",
            "solver": "batched Levenberg-Marquardt on the GPU over nine seeds, 60 iterations, "
            "finite-difference Jacobian; v1: scipy least_squares per seed",
            "default_target_mm": DEFAULT_APEX_TARGET_MM,
            "fallback_apex_targets_mm": list(FALLBACK_APEX_TARGETS_MM),
            "fallback_band_clearance_mm": spacing,
            "attempts": attempts,
            "selected_attempt": len(attempts) - 1,
            "default_attempt_selected": len(attempts) == 1,
            "parameters": x[i].tolist(),
            "apex_bone_distance_mm": float(ap[i]),
            "minimum_native_bone_clearance_over_81_poses_mm": float(minima[i]),
        }
        if boundary_by_frame_m is not None:
            report["all_frames"] = all_frames_measures(
                problem, placement, boundary_by_frame_m, x[i : i + 1]
            )
        return R[0].cpu().numpy(), tr[0].cpu().numpy(), problem.mitral.cpu().numpy(), report
    raise ValueError(
        "position search exhausted: "
        + "; ".join(
            f"apex {a['target_apex_bone_distance_mm']:g} mm, "
            f"band {a['fixed_band_search_clearance_mm']}: {a['verdict']}"
            for a in attempts
        )
    )


def raster_overlap_voxels(asset, placement, R, tr, mitral, geometry, native_layer, device):
    """Fixed chest-tissue voxels whose rigid pre-image is native cardiac tissue (the ``us``
    raster gate of ``anatomy_position_fit``), counted with the native layer's exact query
    on the voxel centers of the fixed band near the moved heart."""
    obst = asset.npz("obstacles.npz")
    origin, h = obst["origin_mm"], float(obst["spacing_mm"])
    pts = placement.forward(geometry.positions_m[geometry.rigid_nodes])
    moved = (pts - mitral) @ R.T + mitral + tr
    lo = np.maximum(np.floor((moved.min(0) - 3 - origin) / h).astype(int), 0)
    hi = np.minimum(
        np.ceil((moved.max(0) + 3 - origin) / h).astype(int) + 1, obst["fixed_sdf_mm"].shape
    )
    sl = tuple(slice(a, b) for a, b in zip(lo, hi, strict=True))
    fixed = obst["fixed_sdf_mm"][sl] <= 0
    idx = np.argwhere(fixed) + lo
    if not len(idx):
        return 0
    centres = origin + idx * h
    pre = (centres - tr - mitral) @ R + mitral  # ct_mr frame
    native = placement.inverse(pre)
    code = native_layer.classify(native)
    return int(np.isin(code, label_codes.RIGID_TRANSPORT).sum())


# ---------------------------------------------------------------------------- Gaussian push
class GaussianMap:
    """``gaussian_chest.GaussianChest`` in torch (FP32) with its fixed-point inverse."""

    def __init__(self, centre, translation, sigma, device):
        self.centre = torch.as_tensor(np.asarray(centre, np.float32), device=device)
        self.translation = torch.as_tensor(np.asarray(translation, np.float32), device=device)
        self.sigma = float(sigma)
        amplitude = float(np.linalg.norm(translation))
        if amplitude > MAX_AMPLITUDE_MM + 1e-10:
            raise ValueError("Chest displacement exceeds the authorized 30 mm")
        if amplitude / (self.sigma * np.sqrt(np.e)) >= 0.8:
            raise ValueError("Gaussian gradient is too large for a safely invertible field")

    def forward(self, p):
        r = p - self.centre
        return p + torch.exp(-(r * r).sum(-1) / (2 * self.sigma**2))[:, None] * self.translation

    def inverse(self, p, tolerance=1e-4, limit=128):
        x = p.clone()
        for _ in range(limit):
            r = x - self.centre
            updated = (
                p - torch.exp(-(r * r).sum(-1) / (2 * self.sigma**2))[:, None] * self.translation
            )
            change = float((updated - x).abs().amax())
            x = updated
            if change < tolerance:
                return x
        raise RuntimeError("Gaussian inverse did not converge")


class UsPush:
    """The Gaussian lung/chest push of the ``us`` position for one heart pose."""

    def __init__(self, asset, chest_field, table, device, apex_us_mm, target_us_mm, static):
        self.asset, self.field, self.device = asset, chest_field, torch.device(device)
        self.table, self.static = table, static
        prep = asset.npz("us_prep.npz")
        self.prep = prep
        self.spacing = chest_field.spacing_mm
        d = self.device
        self.lung = [int(c) for c in prep["lung_codes"]]
        self.wall = [int(c) for c in prep["wall_codes"]]
        self.bone_codes = [int(c) for c in prep["bone_codes"]]
        self.names = {int(k): v["name"] for k, v in table.items()}
        pts = prep["interface_points_mm"]
        nearest = np.argmin(np.linalg.norm(pts - apex_us_mm, axis=1))
        self.centre = pts[nearest].astype(np.float64)
        direction = np.asarray(target_us_mm, float) - self.centre
        self.direction = direction / np.linalg.norm(direction)
        self.target = np.asarray(target_us_mm, float)
        off = prep["bone_offsets"]
        self.bone_points = {
            c: torch.as_tensor(prep["bone_points_mm"][off[i] : off[i + 1]], device=d)
            for i, c in enumerate(self.bone_codes)
        }
        self.bone_covered = {
            c: torch.as_tensor(prep["bone_covered"][off[i] : off[i + 1]], device=d)
            for i, c in enumerate(self.bone_codes)
        }
        self.bone_root = {c: prep["bone_roots_mm"][i] for i, c in enumerate(self.bone_codes)}
        self.guard = torch.as_tensor(prep["guard_points_mm"], device=d)
        step = float(prep["air_depth_step_mm"]) if "air_depth_step_mm" in prep else 0.25
        depth = torch.as_tensor(prep["air_depth_q"], device=d).to(torch.float16) * step
        self.air = SdfBox(depth, chest_field.origin_mm, self.spacing, d)
        self.margin = float(prep["coverage_margin_mm"])
        m = int(np.ceil(32 / self.spacing))
        self.roi_lo = np.asarray(prep["source_crop_lo"], int) + m
        self.roi_hi = (
            np.asarray(prep["source_crop_lo"], int) + np.asarray(prep["source_crop_shape"], int) - m
        )
        self.allowed = torch.tensor(
            [0, label_codes.UNKNOWN, *self.lung, *self.wall, *self.bone_codes],
            dtype=torch.int32,
            device=d,
        )

    def nearest(self, points):
        """Stored class code of the voxel nearest each point (0 outside the grid), as v1 samples."""
        f = self.field
        o = torch.as_tensor(np.asarray(f.origin_mm, np.float32), device=points.device)
        i = torch.round((points.float() - o) / f.spacing_mm).long()
        shape = torch.as_tensor(f.shape, device=points.device)
        ok = ((i >= 0) & (i < shape)).all(1)
        i = torch.minimum(i.clamp_min(0), shape - 1)
        return torch.where(
            ok, self.static[i[:, 0], i[:, 1], i[:, 2]], torch.zeros_like(i[:, 0]).int()
        )

    def field_for(self, amplitude, sigma=GAUSSIAN_SIGMA_MM):
        return GaussianMap(self.centre, self.direction * amplitude, sigma, self.device)

    def coverage(self, gmap, points):
        return self.air(gmap.inverse(points))

    def prepare(self, gmap, heart_check=None):
        """Rigid bone poses of the field (``GaussianScene.prepare``): the sternum follows the field
        as a rigid body, ribs rotate about their posterior roots; each is backtracked until its
        moved
        voxels meet only free material, no earlier bone, no heart, and the skin cover."""
        poses, moved_all, scales = {}, {}, {}
        d = self.device
        for code in self.bone_codes:
            pts = self.bone_points[code]
            n = len(pts)
            pick = pts[:: max(1, n // 1024)].double().cpu().numpy()
            if self.names[code] == "Sternum":
                target = (
                    gmap.forward(torch.as_tensor(pick, dtype=torch.float32, device=d))
                    .double()
                    .cpu()
                    .numpy()
                )
                pivot = pick.mean(0)
                rotation, _ = Rotation.align_vectors(target - target.mean(0), pick - pivot)
                translation = target.mean(0) - pivot
            else:
                pivot = self.bone_root[code]
                rel = pick - pivot
                weights = np.linalg.norm(rel, axis=1) + 1
                target = (
                    gmap.forward(torch.as_tensor(pick, dtype=torch.float32, device=d))
                    .double()
                    .cpu()
                    .numpy()
                )
                rotation, _ = Rotation.align_vectors(target - pivot, rel, weights=weights)
                translation = np.zeros(3)
            chosen = None
            rv = rotation.as_rotvec()
            for factor in BONE_FACTORS:
                pose = RigidPose(pivot, translation * factor, rv * factor)
                moved = torch.as_tensor(
                    pose.forward(pts.double().cpu().numpy()), dtype=torch.float32, device=d
                )
                valid = float((moved - pts).norm(dim=1).amax()) <= MAX_BONE_MOVE_MM + 1e-8
                if valid:
                    cls = self.nearest(moved)
                    own = torch.cat(
                        [self.allowed, torch.tensor([code, *poses], dtype=torch.int32, device=d)]
                    )
                    valid = bool(torch.isin(cls, own).all())
                if valid and heart_check is not None:
                    valid = not bool(heart_check(moved).any())
                if valid:
                    for other, other_pose in poses.items():
                        om = moved_all[other]
                        low, high = om.amin(0) - self.spacing, om.amax(0) + self.spacing
                        active = ((moved >= low) & (moved <= high)).all(1)
                        if bool(active.any()):
                            pre = torch.as_tensor(
                                other_pose.inverse(moved[active].double().cpu().numpy()),
                                dtype=torch.float32,
                                device=d,
                            )
                            if bool((self.nearest(pre) == other).any()):
                                valid = False
                                break
                if valid:
                    roi = self.bone_covered[code]
                    valid = bool((self.coverage(gmap, moved[roi]) >= self.spacing * 0.5).all())
                if valid:
                    chosen = (pose, moved, factor)
                    break
            if chosen is None:
                pose = RigidPose(pivot, np.zeros(3), np.zeros(3))
                chosen = (pose, pts.clone(), 0.0)
            poses[code], moved_all[code], scales[code] = chosen
        return poses, moved_all, scales

    def guard_uncovered(self, gmap):
        """Fixed-organ guard points whose skin cover falls below 0.75 voxel (first qualify term)."""
        bad = 0
        for s in range(0, len(self.guard), 1 << 20):
            v = self.coverage(gmap, self.guard[s : s + (1 << 20)])
            bad += int((v < self.spacing * 0.75).sum())
        return bad

    def qualify(self, gmap, poses, moved_all, heart_check=None):
        minimum, bad = float("inf"), 0
        for s in range(0, len(self.guard), 1 << 20):
            v = self.coverage(gmap, self.guard[s : s + (1 << 20)])
            minimum = min(minimum, float(v.amin()))
            bad += int((v < self.spacing * 0.75).sum())
        collisions, heart_hits, max_move, root_move = 0, 0, 0.0, 0.0
        for code, moved in moved_all.items():
            pts = self.bone_points[code]
            max_move = max(max_move, float((moved - pts).norm(dim=1).amax()))
            if self.names[code] != "Sternum":
                root = self.bone_root[code]
                root_move = max(root_move, float(np.linalg.norm(poses[code].forward(root) - root)))
            roi = self.bone_covered[code]
            if bool(roi.any()):
                v = self.coverage(gmap, moved[roi])
                minimum = min(minimum, float(v.amin()))
                bad += int((v < self.spacing * 0.5).sum())
            cls = self.nearest(moved)
            collisions += int((~torch.isin(cls, self.allowed)).sum())
            if heart_check is not None:
                hits = int(heart_check(moved).sum())
                heart_hits += hits
                collisions += hits
        return {
            "newly_uncovered_guard_points": bad,
            "minimum_source_skin_cover_mm": minimum,
            "bone_fixed_material_collisions": collisions,
            "of_which_in_native_heart": heart_hits,
            "maximum_rigid_bone_motion_mm": max_move,
            "posterior_rib_pivot_motion_mm": root_move,
            "skin_coverage_excludes_source_crop_margin_mm": self.margin,
            "passed": bad == 0 and collisions == 0 and max_move <= MAX_BONE_MOVE_MM + 1e-8,
        }

    def us_map(self, gmap, poses, UsChestMap):
        bone_poses = {c: p.metadata() for c, p in poses.items()}
        bone_points = {c: self.bone_points[c].cpu().numpy() for c in self.bone_codes}
        umap = UsChestMap(
            self.field,
            centre_mm=self.centre,
            translation_mm=gmap.translation.cpu().numpy().astype(float),
            sigma_mm=gmap.sigma,
            bone_poses=bone_poses,
            lung_codes=self.lung,
            movable_wall_codes=self.wall,
            bone_codes=self.bone_codes,
            device=self.device,
            bone_points=bone_points,
            helper=(self.prep["helper_codes"], int(self.prep["stride"])),
        )
        return umap


def static_codes(chest_field, device):
    """Dominant class code per voxel on the GPU as int16 (``UNKNOWN`` is -1)."""
    t = chest_field._tensors(device)
    packed = t["packed"].reshape(chest_field.shape)
    index = packed & 0xFF
    weight = (packed >> 8) & 0xFF
    code = t["codes"][index.long()].to(torch.int32)
    return torch.where(weight > 0, code, torch.full_like(code, label_codes.UNKNOWN)).to(torch.int32)


def _cross_dilate(mask):
    out = mask.clone()
    for axis in range(3):
        a = [slice(None)] * 3
        b = [slice(None)] * 3
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        out[tuple(a)] |= mask[tuple(b)]
        out[tuple(b)] |= mask[tuple(a)]
    return out


AUDIT_QUERY_CHUNK = 1 << 22
"""Points per pass of the US map over the skin shell (fewer launches and host syncs)."""


def exposure_audit(push, gmap, poses, umap, static, amplitude, shell_sdf):
    """``anatomy_gaussian_review.audit_volume`` on the GPU, restricted to the skin shell.

    The CPU audit classifies all voxels. Exterior-air contact can only arise within the largest
    displacement of the skin, so the result is classified on the voxels within ``amplitude + 3 mm``
    of the source skin (``shell_sdf``: signed distance to the body surface) and the static field is
    kept elsewhere (never adjacent to a moved contact). Exterior air is every air-coded voxel (the
    CPU audit propagates air from the volume boundary; the two agree on the static field, see the
    evidence record). Contacts use 6-neighbor dilation as ``binary_dilation``; the ROI is the
    source crop of v1 without its margin."""
    d = push.device
    shape = static.shape
    spacing = push.spacing
    shell = shell_sdf.abs() <= amplitude + 3.0
    idx = torch.nonzero(shell)
    points = (
        torch.as_tensor(push.field.origin_mm, dtype=torch.float32, device=d) + idx.float() * spacing
    )
    original = static[idx[:, 0], idx[:, 1], idx[:, 2]]
    result = static.clone()
    with torch.no_grad():
        moved = umap.classify(points, original=original, chunk=AUDIT_QUERY_CHUNK)
    result[idx[:, 0], idx[:, 1], idx[:, 2]] = moved
    air_b, air_r = static == 0, result == 0
    contact_b, contact_r = _cross_dilate(air_b), _cross_dilate(air_r)
    roi = torch.zeros(shape, dtype=torch.bool, device=d)
    lo, hi = push.roi_lo, push.roi_hi
    roi[lo[0] : hi[0], lo[1] : hi[1], lo[2] : hi[2]] = True
    free = torch.isin(static, push.allowed)
    fixed = ~free
    new_fixed = int((contact_r & fixed & ~contact_b & roi).sum())
    changed = int((result[fixed] != static[fixed]).sum())
    moving = 0
    baseline = torch.where(contact_b, static, torch.zeros_like(static))
    groups = [(push.lung, gmap.inverse, None)] + [([c], None, poses[c]) for c in poses]
    for ids, inv, pose in groups:
        mask = contact_r & torch.isin(result, torch.tensor(ids, dtype=torch.int32, device=d)) & roi
        sel = torch.nonzero(mask)
        if not len(sel):
            continue
        p = (
            torch.as_tensor(push.field.origin_mm, dtype=torch.float32, device=d)
            + sel.float() * spacing
        )
        if inv is not None:
            pre = inv(p)
        else:
            pre = torch.as_tensor(
                pose.inverse(p.double().cpu().numpy()), dtype=torch.float32, device=d
            )
        ix = torch.floor(
            (pre - torch.as_tensor(push.field.origin_mm, dtype=torch.float32, device=d)) / spacing
            + 0.5
        ).long()
        shp = torch.tensor(shape, device=d)
        ok = ((ix >= 0) & (ix < shp)).all(1)
        ixc = torch.minimum(ix.clamp_min(0), shp - 1)
        prior = baseline[ixc[:, 0], ixc[:, 1], ixc[:, 2]]
        prior = torch.where(ok, prior, torch.full_like(prior, label_codes.UNKNOWN))
        moving += int((~torch.isin(prior, torch.tensor(ids, dtype=torch.int32, device=d))).sum())
    report = {
        "schema": 1,
        "kind": "model-diagnostic",
        "fixed_material_voxels_changed": changed,
        "new_fixed_organ_external_air_contacts": new_fixed,
        "new_lung_or_rigid_rib_external_air_contacts": moving,
        "classified_shell_voxels": len(idx),
        "excluded_source_crop_margin_mm": push.margin,
        "scope": "Skin shell of the covered CT margin (see exposure_audit); subvoxel contact and "
        "joints remain unqualified.",
    }
    report["passed"] = changed == 0 and new_fixed == 0 and moving == 0
    return report
