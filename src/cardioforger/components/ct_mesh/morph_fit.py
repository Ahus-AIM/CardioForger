"""Registration of a template mesh onto a target wall model (torch, deterministic).

Deformation = similarity initialization, affine refinement, then a stationary velocity field
(sum of trilinear grids of 24/12/6/3 mm, flow integrated with 8 midpoint steps) applied to
the template nodes. The loss has

* data: target signed-distance fields sampled at template nodes of each structure (cavity walls,
  arterial lumens, vein/cava caps, LV epicardium against the outer boundary of the LV complex),
  plus the reverse direction (target wall points to template wall samples), plane terms for the
  valve disks and matched stub caps;
* tetrahedra: volume-weighted shape energy ||F||^2 / J^(2/3) - 3 (zero for similarities) with a
  smooth positive Jacobian, a log-volume term and a barrier, relative to the template's own cells;
* thickness: outer nodes of the synthesised walls keep the distance to the cavity surface behind
  them (fixed closest-point pairs of the template), the LV epicardium follows the image instead;
* smoothness of the velocity field; unmatched stubs are stiffened (near-rigid, no data term).
"""

from __future__ import annotations

import gc
import os
import time
from dataclasses import asdict, dataclass, field, replace

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch

from .morph_target import LPS, Target
from .morph_template import ART_OUT, ART_WALL, CAV, DISKS, Template


@dataclass
class FitConfig:
    levels_mm: tuple = (24.0, 12.0, 6.0, 3.0)
    iters_affine: int = 150
    iters_level: tuple = (150, 150, 150, 200)
    lr_level: tuple = (1.0, 0.6, 0.35, 0.2)
    flow_steps: int = 8
    huber_mm: float = 1.5
    w_forward: float = 1.0
    w_reverse: float = 1.5
    w_epi: float = 3.0
    groove: bool = True  # outer nodes near the valve rings follow the target body boundary
    w_plane: float = 1.0
    w_centre: float = 0.5  # matched cap/outlet centroid to the target cut center (Huber, 3 mm)
    w_thickness: float = 0.5
    w_shape: tuple = (18.0, 18.0, 12.0, 9.0)
    w_shape4: float = 60.0
    w_logvol: float = 2.0
    w_barrier: float = 1.0
    w_quality: float = (
        300.0  # mean-ratio / dihedral / volume / lumped-volume floors vs the template cells
    )
    quality_norm: float = 0.0  # floor penalties: sum over cells / this (0: mean over cells)
    quality_retry_norms: tuple = (
        2000.0,
    )  # stiffer floors for a refit if the contract quality fails
    quality_keep: float = 0.9  # a cell keeps this fraction of its template mean ratio and dihedral
    volume_floor: float = 0.45  # relative cell volume floor (J) and node-lumped volume floor
    w_smooth: float = 2.0
    w_surface: float = (
        10.0  # Laplacian of the displacement on the surface graph (keeps the template's roughness)
    )
    stub_stiffness: float = 20.0
    laa_compliance: float = 1.0  # shape-energy weight of the appendage cells
    w_laa: float = 0.0  # extra forward weight of the appendage wall nodes (LA pool distance)
    stub_compliance: float = (
        1.0  # shape-energy weight of matched stub tubes (veins differ in calibre)
    )
    reverse_points: int = 6000
    margin_mm: float = 30.0
    device: str = "cuda:1"
    stop_after: str = ""  # "" (full fit) or "level0": coarse pre-fit used for the topology matching
    sdf_sigma_mm: tuple = (
        3.0,
        2.0,
        1.0,
        0.5,
    )  # Gaussian blur of the SDFs per level (capture range)
    polish_sigma_mm: float = 0.5
    groove_sigma_mm: float = (
        3.0  # >0: outer groove nodes follow the body blurred at least this much
    )
    # aortic root (annulus to sinotubular junction): strong forward and reverse data terms, a local
    # fine velocity level and an annulus-area term
    root_mm: float = 32.0  # template wall nodes within this height above the aortic disk
    w_root: float = 4.0  # forward weight (0 = off)
    w_root_rev: float = 1.0  # reverse (target wall points -> template samples), relative
    root_huber_mm: float = 0.75
    root_sigma_mm: float = 1.5  # >0: the root terms see the aortic pool blurred at least this much
    root_level_mm: float = 1.5  # local velocity level over the root (0 = none)
    iters_root: int = 150
    lr_root: float = 0.15
    root_box_margin_mm: float = 14.0
    w_annulus: float = 30.0  # (A_disk / A_wanted - 1)^2 of the aortic disk
    annulus_ratio: float = 0.98  # wanted disk area / area of the target aortic lumen section 2 mm
    # above the orifice plane (the from-scratch meshes of 250/375/750 have 0.95-1.03 of the
    # diameter; the orifice contact area itself is a few voxels in some labels)
    annulus_offset_mm: float = 2.0
    w_volume: float = 1000.0  # (V / V_target - 1)^2 of the LV and RV closed pools
    ra_volume: bool = (
        True  # unmatched cava stubs: compliant, the RA pool volume (stubs included) is
    )
    # matched to the label's (needs w_volume > 0)
    w_calibre: float = 50.0
    # unmatched cava stubs keep the calibre of their cap (scaled by the init)
    w_tube: float = 0.0  # end tubes (matched stubs, aortic and pulmonary outlets) follow one
    # similarity transform of the template tube (mean squared residual, mm^2); 0 = off
    w_tube_calibre: float = 0.0  # cap radius of a matched end tube to its target cut radius
    tube_from_level: int = 1  # the tube terms act from this velocity level on
    tube_length_mm: float = 12.0  # arterial outlet tubes: template nodes within this of the plane
    w_end_barrier: float = 0.0  # one-sided end barrier: section area, roundness and cap
    # planarity of the last ``tube_length_mm`` of every end tube (0 = off)
    end_area_frac: float = 0.95  # a ring may not fall below this fraction of the reference area
    end_round_min: float = 0.8  # nor below this ratio of its principal extents
    end_from_level: int = 0  # the barrier acts from the affine stage on when 0 (level index + 1)
    diag_path: str = ""  # write the gradient of every loss term on the end rims here (json)
    diag_level: int = 1
    plan_calibre_from_tube: bool = False  # the vein-plan calibre term pulls caps to the target
    # TUBE radius (analytic end tube of the labels), not the radius of the mouth cut
    end_polish: bool = False  # after the fit: guarded in-plane polish of the end rims
    plane_fit: bool = True  # cap planes act on the best-fit plane (center offset, tilt)
    axial_free_mm: float = 0.0  # >0: a matched cap farther than this (after the similarity) from
    # its target plane is constrained in tilt and lateral position only (the stub may be shorter
    # or longer than the template's)
    w_tib: float = 10.0  # tissue-in-blood: (depth of a tissue node inside any target pool beyond
    # tib_margin_mm)^2, summed over the nodes and divided by tib_norm (0 = off)
    tib_margin_mm: float = 1.0
    tib_norm: float = 1000.0
    w_descending_clearance: float = 0.0
    descending_clearance_mm: float = 2.0
    w_fold: float = 0.0  # hinge on the normal cosine of adjacent cavity-surface triangles
    fold_cos: float = 0.3  # the cosine below which a pair is penalized
    w_lvwall: float = 0.0  # (V_label31 / V_labelled myocardium - 1)^2 of the LV wall cells
    open_rv_mm: float = 0.0  # >0: RV cavity sheets thinner than this are wall for the fit (see
    # Target.fill_thin_cavity); the audit and the metrics keep the labeled pool
    guard: bool = True  # local quality guard of the morphed mesh (morph_clean.guard_quality)
    guard_finite_differences: str = "batched"  # how the guard's L-BFGS-B differences are
    # evaluated (morph_clean.GUARD_FINITE_DIFFERENCES): "batched" all stars of a gradient at once,
    # "stars" one star at a time (same gradient), "full" on the whole patch; part of the identity
    tissue_owned_epicardium: bool = False
    feature_stiffness: float = 0.0  # >0: template cells near the functional features (venous bores,
    # coronary sinus stub; templates that define ``feature_cells``) get this shape weight, so they
    # keep the template's shape and size (rotation allowed) instead of shearing or compressing
    feature_margin_mm: float = 3.0  # cells within each feature's own radius plus this distance
    w_feature: float = 0.0  # >0: nodes of the feature cells of each feature stay one rigid motion
    # of the template (mean squared residual after the best rotation and translation, mm^2): the
    # feature keeps its template shape and size while the surrounding wall fits the patient
    w_tube_length: float = 0.0  # >0: the free vein tubes (template kinds with rings) keep their
    # template length, cap center to the ring where the tube meets the heart ((L / L0 - 1)^2, mean
    # over the tubes): the tubes carry no patient data, so the heart's size must not stretch them
    tube_length_from_level: int = 1  # the tube length term acts from this velocity level on (the
    # coarse levels decide which target cut each stub is matched to; they stay as without the term)
    stub_pose_depth_mm: float = 0.0  # >0: a caval stub the target does not describe (unmatched) and
    # the chamber wall this far behind its ring stay one rigid motion of the template (weight
    # ``w_feature``): the stub keeps its pose and the passage behind its mouth open
    w_ring: float = 0.0  # >0: the nodes of each atrioventricular ring (templates that define
    # ``ring_cell_groups``) stay one similarity motion of the template (mean squared residual,
    # mm^2):
    # the ring keeps its shape and the ventricular rim its position against the orifice disk,
    # which sets the volume of the connector the flow replay builds through the ring
    ring_from_level: int = 1  # the ring term acts from this velocity level on
    outlet_length_mm: float = 0.0  # >0: the pulmonary and aortic outlet tubes this close to their
    # ring join the similarity groups of ``w_ring`` (the tube's end cap keeps the template's shape)
    stub_pose_matched: bool = False  # the matched caval stubs get the same group as the unmatched
    # ones, as a similarity motion (``w_ring``): the target cut still places and sizes the stub
    # but cannot shear or pinch the passage behind its mouth
    stub_pose_veins: bool = False  # ``stub_pose_matched`` also for the four pulmonary vein stubs
    w_outlet_area: float = 0.0  # >0: the end cap of each arterial outlet tube keeps the template's
    # ratio to the area of its valve disk ((A_cap / A_disk / ratio_0 - 1)^2, mean over the two):
    # the prescribed outflow passes the same valve, so the cap size follows the heart's valve
    w_port_size: float = 0.0  # >0: the scale of each similarity group of a vessel the target cuts
    # follows the target's cut ((log scale / target scale)^2, summed): veins and caval stubs from
    # the cut radius, the arterial outlets from the cut radius when the implied cap area is
    # 0.45 to 0.85 of the target's valve disk and else from the template's cap / valve ratio
    port_band: tuple = (0.45, 0.85)
    pulmonary_trunk_mm: float = 0.0  # >0: the pulmonary root (cells within this distance of the
    # root lumen between the valve disk and the ring) joins the pulmonary outlet's similarity group
    pa_ct_size: bool = False  # trial: the pulmonary outlet's cap area follows the CT cut, clipped
    # to 0.45 .. ``pa_cap_over_valve_max`` of the target's pulmonary valve disk (``w_port_size``),
    # while the aortic outlet keeps the template's cap / valve ratio (``w_outlet_area``)
    pa_cap_over_valve_max: float = 1.0
    plan_cap_scale: float = (
        0.0  # > 0: the planned pulmonary cap scale (radius against the template's)
    )
    # never exceeds this (a recorded cap, ``outlet_size``); 0: the plan from the scan only
    w_face_growth: float = (
        0.0  # >0: no chamber wall face may grow past ``face_growth_max`` times its
    )
    # template area (sum of squared relative excess): where the target lies far beyond the template
    # wall the registration otherwise pulls a patch of the wall into a sheet of faces of 30 to 200
    # mm2 (cell volume up to 300 times the template's) that the flow replay leaks through
    face_growth_max: float = 8.0
    w_wall_clearance: float = 0.0  # >0: the walls of the material pairs ``wall_clearance_pairs``
    # may be squeezed but not pass through each other: every surface node keeps at least
    # min(``wall_clearance_g0_mm``, its clearance on the template) to the other wall
    # (morph_clearance)
    wall_clearance_g0_mm: float = 0.5
    wall_clearance_pairs: tuple = ((33, 40),)  # left atrial wall against aortic / pulmonary wall
    wall_clearance_every: int = 20  # the closest faces are looked up again every this many calls
    wall_clearance_from_level: int = 0
    wall_clearance_probes: str = "nodes"  # "nodes" (the surface nodes) | "edges" (plus the midpoint
    # of every surface edge) | "faces" (plus every face centroid): where the walls are sampled
    repair_keep_apart: bool = False  # the post-fit quality guard may not make the boundary surface
    # cross itself (two vessel walls the template keeps about a millimetre apart)
    project_reverse: bool = True  # reverse target points moved from voxel centers to the surface

    # Normally the topology fit inherits these settings. Pin them to 0 and 1
    # to compare full deformations with exactly the same opening assignments.
    prefit_quality_norm: float | None = None
    prefit_ring_from_level: int | None = None

    def topology_prefit(self):
        """Coarse registration only, before vessel matching and stub conditioning."""
        overrides = {}
        if self.prefit_quality_norm is not None:
            overrides["quality_norm"] = self.prefit_quality_norm
        if self.prefit_ring_from_level is not None:
            overrides["ring_from_level"] = self.prefit_ring_from_level
        return replace(self, stop_after="level0", iters_level=(100, 0, 0, 0), **overrides)

    def __post_init__(self):
        from .morph_clean import check_guard_finite_differences

        check_guard_finite_differences(self.guard_finite_differences)  # before the long fit
        norm = self.prefit_quality_norm
        if norm is not None and not 0 <= norm < float("inf"):
            raise ValueError("prefit_quality_norm must be finite and nonnegative")
        # The prefit stops after the first grid. All later start levels are equivalent.
        if self.prefit_ring_from_level not in (None, 0, 1):
            raise ValueError("prefit_ring_from_level must be 0 (active) or 1 (inactive)")

    def as_dict(self):
        config = asdict(self)
        for key in ("prefit_quality_norm", "prefit_ring_from_level"):
            if config[key] is None:  # keep the existing recipe identity
                del config[key]
        return config


def set_deterministic():
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


_SDF_CACHE: dict = {}


def project_to_surface(tgt: Target, name: str, pts_m: np.ndarray) -> np.ndarray:
    """Move voxel-center points (mesh frame, m) of a pool to the voxel-face surface of its mask:
    along the gradient of the signed distance by the signed distance (voxel centers of a boundary
    layer lie half a voxel inside)."""
    # keyed by the field object itself: a target that rewrites a pool (``fill_thin_cavity``) gets a
    # new field, and the cache keeps the old one alive so that its identity cannot be reused
    sd = tgt.sdf(name)
    if _SDF_CACHE.get("field", (None,))[0] is not sd:
        _SDF_CACHE.clear()
        _SDF_CACHE["field"] = (sd, np.gradient(sd))
    sd, g = _SDF_CACHE["field"]
    v = tgt.mesh_to_voxel(pts_m)
    ij = np.clip(np.rint(v).astype(int), 0, np.array(sd.shape) - 1)
    d = sd[tuple(ij.T)]
    gr = np.stack([gi[tuple(ij.T)] for gi in g], 1)
    gr /= np.linalg.norm(gr, axis=1, keepdims=True) + 1e-9
    return tgt.voxel_to_mesh(v - (d / tgt.h)[:, None] * gr)


def aortic_lumen_area(tgt: Target, offset_mm: float = 2.0, radius_mm: float = 35.0) -> float:
    """Area (mm2) of the aortic pool in the slab one voxel thick, ``offset_mm`` above the orifice
    plane along its normal, within ``radius_mm`` of the orifice axis."""
    o = tgt.orifice("aortic")
    c = o["centre_m"] * 1e3
    n = o["normal"] / np.linalg.norm(o["normal"])
    p = tgt.voxel_to_mesh(np.argwhere(tgt.mask("AO"))) * 1e3
    d = (p - c) @ n
    lat = np.linalg.norm((p - c) - d[:, None] * n, axis=1)
    return float(((np.abs(d - offset_mm) <= tgt.h / 2) & (lat < radius_mm)).sum() * tgt.h**2)


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Similarity (s, R, t) with dst ~ s R src + t."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    a, b = src - mu_s, dst - mu_d
    u, d, vt = np.linalg.svd(b.T @ a / len(src))
    s_ = np.eye(3)
    if np.linalg.det(u) * np.linalg.det(vt) < 0:
        s_[2, 2] = -1
    r = u @ s_ @ vt
    var = (a**2).sum() / len(src)
    s = float((d * np.diag(s_)).sum() / var)
    t = mu_d - s * r @ mu_s
    return s, r, t


def landmark_similarity(tpl: Template, tgt: Target):
    """Similarity from the chamber centroids and valve-disk centers (template -> target, mm)."""
    names6 = ("LV", "RV", "LA", "RA", "AO", "PA")
    src, dst = [], []
    for nme in names6:
        src.append(tpl.centroid[nme])
        dst.append(tgt.centroid_m(nme) * 1e3)
    for nme in DISKS:
        o = tgt.orifice(nme)
        if o is not None:
            src.append(tpl.nodes[tpl.node_sets[f"disk_{nme}"]].mean(0))
            dst.append(o["centre_m"] * 1e3)
    src, dst = np.asarray(src), np.asarray(dst)
    s, rmat, tvec = umeyama(src, dst)
    info = {
        "scale": s,
        "landmarks": len(src),
        "landmark_rms_mm_before": float(np.sqrt(((src - dst) ** 2).sum(1).mean())),
        "landmark_rms_mm_after": float(
            np.sqrt(((s * src @ rmat.T + tvec - dst) ** 2).sum(1).mean())
        ),
    }
    return s, rmat, tvec, info


# --------------------------------------------------------------------------------------
# torch helpers
# --------------------------------------------------------------------------------------


def _grid_bounds(shape, device):
    return torch.zeros(3, device=device), torch.tensor(
        [n - 1.0 for n in shape], device=device
    ) - 1e-4


def _gather_trilinear(vol_flat, shape, idx, bounds, *, zero_border=False):
    """Trilinear sample of ``vol_flat`` (C, D*H*W) at voxel coordinates idx (n, 3) (clamped)."""
    _d, h, w = shape
    lo, hi = bounds
    c = torch.minimum(torch.maximum(idx, lo), hi)
    i0 = c.floor()
    f = c - i0
    i0 = i0.long()
    base = (i0[:, 0] * h + i0[:, 1]) * w + i0[:, 2]
    if zero_border and vol_flat.requires_grad:
        # In a local grid both outer layers are fixed at zero. A clamped
        # coordinate therefore samples eight zeros, with zero derivative in
        # every free parameter. Give each such point its own zero so the
        # deterministic backward scatter does not serialize at the corners.
        outside = (c != idx).any(dim=1)
        zeros = torch.arange(len(idx), device=idx.device) + vol_flat.shape[1]
        vol_flat = torch.nn.functional.pad(vol_flat, (0, len(idx)))
    else:
        outside = None
    out = 0.0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                wgt = (
                    (f[:, 0] if dx else 1 - f[:, 0])
                    * (f[:, 1] if dy else 1 - f[:, 1])
                    * (f[:, 2] if dz else 1 - f[:, 2])
                )
                flat = base + ((dx * h + dy) * w + dz)
                if outside is not None:
                    flat = torch.where(outside, zeros, flat)
                out = out + vol_flat[:, flat] * wgt[None]
    return out, idx - c  # value, out-of-box excess (n, 3)


class SDF:
    """A target signed-distance volume on the GPU (mm), sampled at mesh-frame points (mm)."""

    def __init__(self, vol: np.ndarray | torch.Tensor, origin, h, device, centre):
        self.shape = vol.shape
        self.bounds = _grid_bounds(self.shape, device)
        self.flat = torch.as_tensor(vol.reshape(1, -1), dtype=torch.float32, device=device)
        self.origin = torch.as_tensor(origin, dtype=torch.float32, device=device)
        self.h = float(h)
        self.lps = torch.as_tensor(LPS, dtype=torch.float32, device=device)
        self.centre = torch.as_tensor(centre, dtype=torch.float32, device=device)

    def __call__(self, y):
        """y: points relative to ``centre`` in the template mesh frame (mm)."""
        ras = (y + self.centre) * self.lps
        idx = (ras - self.origin) / self.h
        val, excess = _gather_trilinear(self.flat, self.shape, idx, self.bounds)
        return val[0] + torch.linalg.norm(excess * self.h, dim=1)


def _stage_replay(apply, sample, params=()):
    """Capture positions, scalar penalties and optional detached reports for one stage."""
    if sample.is_cuda:
        # Capture must not trace the affine input back to the default stream.
        # The graph owns this buffer and copies in fresh coordinates on replay.
        sample = sample.detach().clone().requires_grad_()
        # Prior graph objects can own CUDA allocations. Collect between
        # stages, never while CUDA is recording their successor.
        gc.collect()
        enabled = gc.isenabled()
        gc.disable()
        try:
            with torch.cuda.device(sample.device):
                # Warmup, capture and replay need separate autograd leaves:
                # make_graphed_callables retains warmup outputs during capture,
                # and the static outputs during replay, across different streams.
                # Detached grids share storage, so replays require no grid copy.
                def inputs():
                    return (
                        sample.detach().requires_grad_(),
                        *(p.detach().requires_grad_(p.requires_grad) for p in params),
                    )

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    warm = inputs()
                    moved, smooth, *_ = apply(*warm)
                    torch.autograd.grad(
                        moved.sum() + sum(smooth), [p for p in warm if p.requires_grad]
                    )
                    del moved, smooth, warm
                apply = torch.cuda.make_graphed_callables(apply, inputs(), num_warmup_iters=0)
        finally:
            if enabled:
                gc.enable()
    return lambda y: apply(y, *params)


class VelocityField(torch.nn.Module):
    """Sum of trilinear velocity grids. A level may live on its own box (``boxes[k]`` = (lo, hi));
    its outermost two grid layers are held at zero so that the field vanishes outside the box."""

    def __init__(self, lo, hi, spacings, device, boxes=None):
        super().__init__()
        self.spacings = list(spacings)
        self.los = []
        self.shapes = []
        self.masks = []
        self.params = torch.nn.ParameterList()
        self.active = []
        boxes = boxes or [None] * len(spacings)
        for s, box in zip(spacings, boxes, strict=True):
            blo, bhi = (lo, hi) if box is None else box
            n = np.ceil((np.asarray(bhi) - np.asarray(blo)) / s).astype(int) + 2
            self.los.append(torch.as_tensor(blo, dtype=torch.float32, device=device))
            self.shapes.append(tuple(int(v) for v in n))
            self.params.append(
                torch.nn.Parameter(
                    torch.zeros(3, int(np.prod(n)), device=device, dtype=torch.float32)
                )
            )
            if box is None:
                self.masks.append(None)
            else:
                m = np.ones(tuple(int(v) for v in n), np.float32)
                for ax in range(3):
                    sl = [slice(None)] * 3
                    sl[ax] = slice(0, 2)
                    m[tuple(sl)] = 0
                    sl[ax] = slice(-2, None)
                    m[tuple(sl)] = 0
                self.masks.append(torch.as_tensor(m.reshape(1, -1), device=device))
            self.active.append(False)
        self.bounds = [_grid_bounds(shape, device) for shape in self.shapes]

    def forward(self, y, params=None):
        v = 0.0
        grids = self.params if params is None else params
        for k, (p, shape, s) in enumerate(zip(grids, self.shapes, self.spacings, strict=True)):
            if not self.active[k]:
                continue
            idx = (y - self.los[k]) / s
            val, _ = _gather_trilinear(
                p if self.masks[k] is None else p * self.masks[k],
                shape,
                idx,
                self.bounds[k],
                zero_border=self.masks[k] is not None,
            )
            v = v + val.T
        return v

    def flow(self, y, steps, params=None):
        dt = 1.0 / steps
        for _ in range(steps):
            k1 = self(y, params)
            y = y + dt * self(y + 0.5 * dt * k1, params)
        return y

    def stage_flow(self, sample, steps, smooth_levels):
        """Capture only the fixed velocity grids of this stage. Keep smoothness inside
        the same backward graph to preserve the order of gradient accumulation."""

        def apply(y, *params):
            return self.flow(y, steps, params), tuple(
                self.smoothness(k, params) for k in smooth_levels
            )

        params = tuple(self.params)
        return _stage_replay(apply, sample, params)

    def smoothness(self, k, params=None):
        p = (self.params if params is None else params)[k]
        if self.masks[k] is not None:
            p = p * self.masks[k]
        p = p.reshape(3, *self.shapes[k])
        s = self.spacings[k]
        tot = 0.0
        for ax in (1, 2, 3):
            tot = tot + ((p.diff(dim=ax) / s) ** 2).mean()
        return tot


def cell_jacobians(y, cells, dm_inv):
    p = y[cells]
    ds = torch.stack([p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]], dim=2)
    f = ds @ dm_inv
    j = torch.linalg.det(f)
    return f, j


def tet_measures(y, cells):
    """Mean ratio and minimum dihedral angle (deg) per cell, and signed volume (torch)."""
    p = y[cells]
    a, b, c, d = p[:, 0], p[:, 1], p[:, 2], p[:, 3]
    vol = ((b - a).cross(c - a, dim=1) * (d - a)).sum(1) / 6.0
    l2 = (
        ((a - b) ** 2).sum(1)
        + ((a - c) ** 2).sum(1)
        + ((a - d) ** 2).sum(1)
        + ((b - c) ** 2).sum(1)
        + ((b - d) ** 2).sum(1)
        + ((c - d) ** 2).sum(1)
    )
    q = 12.0 * (3.0 * vol.abs().clamp_min(1e-12)) ** (2.0 / 3.0) / l2.clamp_min(1e-12)
    normals = []
    for i in range(4):
        u, v, w = [j for j in range(4) if j != i]
        n = (p[:, v] - p[:, u]).cross(p[:, w] - p[:, u], dim=1)
        n = n / n.norm(dim=1, keepdim=True).clamp_min(1e-12)
        flip = ((p[:, i] - p[:, u]) * n).sum(1) > 0
        normals.append(torch.where(flip[:, None], -n, n))
    cosines = []
    cosines.extend(-(normals[i] * normals[j]).sum(1) for i in range(4) for j in range(i + 1, 4))
    cmax = torch.stack(cosines, 1).max(1).values.clamp(-1 + 1e-6, 1 - 1e-6)
    return q, torch.rad2deg(torch.acos(cmax)), vol


def tet_energy(f, j, v0, wc, cfg, eps=0.05):
    jp = 0.5 * (j + torch.sqrt(j * j + 4 * eps * eps))
    es = (f * f).sum((1, 2)) / jp ** (2.0 / 3.0) - 3.0
    wv = v0 * wc
    norm = wv.sum()
    shape = (wv * es).sum() / norm
    shape4 = (wv * es * es).sum() / norm
    logv = (wv * torch.log(jp) ** 2).sum() / norm
    barrier = (wv * (1.0 / jp - 1.0) ** 2).sum() / norm
    return shape, shape4, logv, barrier


def rigid_residual(p_c, q):
    """Mean squared distance (same units as the points) of ``q`` from the best rotation and
    translation of ``p_c`` (template points minus their mean): a feature that keeps its shape
    and size has zero residual. Differentiable in ``q``."""
    q_c = q - q.mean(0)
    u, _s, vh = torch.linalg.svd(p_c.T @ q_c)
    det = torch.sign(torch.linalg.det(vh.T @ u.T))
    one = torch.ones_like(det)
    rot = vh.T @ torch.diag(torch.stack([one, one, det])) @ u.T
    return ((q_c - p_c @ rot.T) ** 2).sum(1).mean()


def similarity_fit(p_c, q):
    """(residual, scale) of ``q`` against the best similarity motion of ``p_c``."""
    q_c = q - q.mean(0)
    u, sv, vh = torch.linalg.svd(p_c.T @ q_c)
    det = torch.sign(torch.linalg.det(vh.T @ u.T))
    one = torch.ones_like(det)
    flip = torch.diag(torch.stack([one, one, det]))
    rot = vh.T @ flip @ u.T
    scale = (sv * torch.stack([one, one, det])).sum() / (p_c**2).sum()
    return ((q_c - scale * (p_c @ rot.T)) ** 2).sum(1).mean(), scale


def huber(x, delta):
    a = x.abs()
    return torch.where(a < delta, 0.5 * a * a, delta * (a - 0.5 * delta))


@dataclass
class FitResult:
    nodes_mm: np.ndarray
    history: list = field(default_factory=list)
    init: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    seconds: float = 0.0
    min_j: float = 0.0
    inverted: int = 0
    rejected_steps: int = 0
    stages: list = field(default_factory=list)


def _vessel_costs(row, cfg):
    """Weighted vessel terms from an already logged sample, with inactive terms absent."""
    keys = ("ring", "port_size", "outlet_area", "face_growth", "tube_length", "wall_clearance")
    return {k: row[k] * getattr(cfg, f"w_{k}") for k in keys if k in row}


def _blur_sdf(sdf, sigma_mm, h, device=None):
    """Gaussian blur of a signed-distance volume (separable convolution on the GPU, 3 sigma)."""
    if sigma_mm <= 0:
        return sdf
    dev = device or "cpu"
    sig = sigma_mm / h
    r = max(1, int(np.ceil(3.0 * sig)))
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, device=dev, dtype=torch.float32) / sig) ** 2)
    k = k / k.sum()
    x = torch.as_tensor(sdf, dtype=torch.float32, device=dev)[None, None]
    for ax in range(3):
        shape = [1, 1, 1, 1, 1]
        shape[2 + ax] = -1
        pad = [0, 0, 0, 0, 0, 0]
        pad[2 * (2 - ax)], pad[2 * (2 - ax) + 1] = r, r
        x = torch.nn.functional.pad(x, pad, mode="replicate")
        x = torch.nn.functional.conv3d(x, k.reshape(shape))
    return x[0, 0]


def _level_sdfs(raw, scales, previous, origin, h, dev, centre):
    """Reuse equal (volume, blur) pairs within and between adjacent levels only."""
    fields = {}
    for name, sigma in scales.values():
        key = name, sigma
        if key in fields:
            continue
        if key in previous:
            fields[key] = previous[key]
        else:
            fields[key] = SDF(_blur_sdf(raw[name], sigma, h, dev), origin, h, dev, centre)
    return fields, {key: fields[pair] for key, pair in scales.items()}


def fit(
    tpl: Template,
    tgt: Target,
    cfg: FitConfig | None = None,
    topology: dict | None = None,
    log=print,
) -> FitResult:
    """Deform ``tpl`` onto ``tgt``. ``topology`` (from ``morph_topology``) names unmatched stubs
    (stiffened, no data term) and gives matched cut planes."""
    cfg = cfg or FitConfig()
    set_deterministic()
    dev = torch.device(cfg.device)
    t_start = time.time()
    topology = topology or {}
    unmatched = set(topology.get("unmatched_template_stubs", []))
    matched_planes = topology.get(
        "matched_planes", {}
    )  # stub name -> (centre_mm, normal) mesh frame

    x0 = tpl.nodes.copy()
    c0 = x0.mean(0)
    y0 = x0 - c0

    # ------------------------------------------------------------- similarity initialization
    s, rmat, tvec, init = landmark_similarity(tpl, tgt)
    log(
        f"similarity init: scale {s:.3f}, landmark rms "
        f"{init['landmark_rms_mm_before']:.1f} -> {init['landmark_rms_mm_after']:.1f} mm"
    )
    # affine parameterisation about c0 in the working frame: y' = A y + b (initialized by the
    # similarity)
    a_init = s * rmat
    b_init = s * rmat @ c0 + tvec - c0

    Y0 = torch.as_tensor(y0, dtype=torch.float32, device=dev)
    A = torch.nn.Parameter(torch.as_tensor(a_init, dtype=torch.float32, device=dev))
    b = torch.nn.Parameter(torch.as_tensor(b_init, dtype=torch.float32, device=dev))
    cells = torch.as_tensor(tpl.cells, device=dev)
    p0 = torch.as_tensor(y0, dtype=torch.float64)[torch.as_tensor(tpl.cells)]
    dm = torch.stack([p0[:, 1] - p0[:, 0], p0[:, 2] - p0[:, 0], p0[:, 3] - p0[:, 0]], dim=2)
    dm_inv = torch.linalg.inv(dm).float().to(dev)
    v0 = (torch.linalg.det(dm).abs() / 6.0).float().to(dev)
    wc = torch.ones(len(tpl.cells), device=dev)
    q0_c, th0_c, vol0_c = tet_measures(Y0, cells)
    q_floor = cfg.quality_keep * q0_c
    th_floor = cfg.quality_keep * th0_c.clamp(max=25.0)
    lump0 = torch.zeros(len(y0), device=dev).index_add_(
        0, cells.reshape(-1), vol0_c.repeat_interleave(4) / 4.0
    )
    # unmatched stubs: stiff cells (all four nodes in the tube)
    stub_nodes_unmatched = np.zeros(len(tpl.nodes), bool)
    for nme in unmatched:
        if nme in tpl.stubs:
            stub_nodes_unmatched[tpl.stubs[nme].nodes] = True
    ext_nodes_template = getattr(tpl, "ext_nodes", None)  # case250 template: tubes beyond the cuts
    if ext_nodes_template is not None:
        stub_nodes_unmatched = stub_nodes_unmatched | ext_nodes_template
    stiff = stub_nodes_unmatched[tpl.cells].all(1)
    wc[torch.as_tensor(stiff, device=dev)] = cfg.stub_stiffness
    for nme in topology.get("compliant_unmatched", []):  # collapsing vein stubs of the plan
        if nme in tpl.stubs:
            cm = np.zeros(len(tpl.nodes), bool)
            cm[tpl.stubs[nme].nodes] = True
            wc[torch.as_tensor(cm[tpl.cells].all(1), device=dev)] = cfg.stub_compliance
    ra_cava_unmatched = bool({"SVC", "IVC"} & unmatched) and cfg.ra_volume and cfg.w_volume > 0
    if ra_cava_unmatched:
        cava = np.zeros(len(tpl.nodes), bool)
        for nme in {"SVC", "IVC"} & unmatched:
            if nme in tpl.stubs:
                cava[tpl.stubs[nme].nodes] = True
        wc[torch.as_tensor(cava[tpl.cells].all(1), device=dev)] = cfg.stub_compliance
    soft_nodes = np.zeros(len(tpl.nodes), bool)
    for nme in matched_planes:
        if nme in tpl.stubs and nme not in unmatched:
            soft_nodes[tpl.stubs[nme].nodes] = True
    soft = soft_nodes[tpl.cells].all(1)
    wc[torch.as_tensor(soft, device=dev)] = cfg.stub_compliance
    if ext_nodes_template is not None:  # case250 template: extension cells stay stiff
        wc[torch.as_tensor(tpl.ext_cells, device=dev)] = cfg.stub_stiffness

    def idx(a):
        return torch.as_tensor(np.asarray(a, np.int64), device=dev)

    feature_cells = getattr(tpl, "feature_cells", None)
    if feature_cells is not None and cfg.feature_stiffness > 0:
        feature = torch.as_tensor(feature_cells(cfg.feature_margin_mm), device=dev)
        wc[feature] = torch.clamp(wc[feature], min=cfg.feature_stiffness)
        log(f"feature cells: {int(feature.sum())} at weight {cfg.feature_stiffness:g}")
    feature_rigid = []  # (node index, template coordinates minus their mean) per feature
    if feature_cells is not None and cfg.w_feature > 0:
        for f_cells in tpl.feature_cell_groups(cfg.feature_margin_mm):
            f_nodes = np.unique(tpl.cells[f_cells])
            p_ = y0[f_nodes] - y0[f_nodes].mean(0)
            feature_rigid.append(
                (idx(f_nodes), torch.as_tensor(p_, dtype=torch.float32, device=dev))
            )
        log(f"feature rigidity: {len(feature_rigid)} features, weight {cfg.w_feature:g}")
    tube_length = []  # (cap node index, ring node index, template length mm) per free vein tube
    rings = getattr(tpl, "rings", None)
    if rings and cfg.w_tube_length > 0:
        from .morph_template import ALL_CAPS

        for name_, sid_ in ALL_CAPS.items():
            cap_ = np.unique(tpl.tris[tpl.ids == sid_])
            if name_ in rings and len(cap_):
                length_ = float(np.linalg.norm(y0[cap_].mean(0) - y0[rings[name_]].mean(0)))
                tube_length.append((idx(cap_), idx(rings[name_]), length_))
        log(
            f"vein tube lengths: {[round(t[2], 1) for t in tube_length]} mm, "
            f"weight {cfg.w_tube_length:g}"
        )
    ring_groups = []  # (node index, template coordinates minus their mean) per AV ring
    ring_names = []
    ring_cells = getattr(tpl, "ring_cell_groups", None)
    if ring_cells is not None and cfg.w_ring > 0:
        names_ = ["mitral", *(["AO", "PA"] if cfg.outlet_length_mm > 0 else [])]
        for name_, r_cells in zip(
            names_, ring_cells(cfg.outlet_length_mm, cfg.pulmonary_trunk_mm), strict=True
        ):
            ring_names.append(name_)
            r_nodes = np.unique(tpl.cells[r_cells])
            ring_groups.append(
                (
                    idx(r_nodes),
                    torch.as_tensor(
                        y0[r_nodes] - y0[r_nodes].mean(0), dtype=torch.float32, device=dev
                    ),
                )
            )
        log(f"ring similarity: {len(ring_groups)} rings, weight {cfg.w_ring:g}")
    outlet_area = []  # (cap triangles, disk triangles, template ratio) per arterial outlet
    if cfg.w_outlet_area > 0 and getattr(tpl, "rings", None):
        for name_, disk_ in (("AO", DISKS["aortic"]), ("PA", DISKS["pulmonary"])):
            if name_ == "PA" and cfg.pa_ct_size:
                continue
            cap_t, disk_t = tpl.tris[tpl.ids == ART_OUT[name_]], tpl.tris[tpl.ids == disk_]
            if not len(cap_t) or not len(disk_t):
                continue

            def area0(t_):
                p_ = y0[t_]
                return float(
                    0.5
                    * np.linalg.norm(
                        np.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0]), axis=1
                    ).sum()
                )

            outlet_area.append((idx(cap_t), idx(disk_t), area0(cap_t) / area0(disk_t)))
        log(
            f"outlet cap / valve area: {[round(t[2], 3) for t in outlet_area]}, "
            f"weight {cfg.w_outlet_area:g}"
        )
    # an unmatched caval stub whose named cut is recorded (``morph_topology.match``): sized from the
    # cut like a matched stub, positioned by the chamber it belongs to
    sized_cava = (
        dict(topology.get("unmatched_sized", {}))
        if cfg.w_port_size > 0 and cfg.stub_pose_matched and cfg.w_ring > 0
        else {}
    )
    stub_pose = getattr(tpl, "stub_pose_cells", None)
    if stub_pose is not None and cfg.stub_pose_depth_mm > 0:
        from .morph_template import ALL_CAPS as ALL_CAPS_

        for name_ in ("SVC", "IVC", *(("PV1", "PV2", "PV3", "PV4") if cfg.stub_pose_veins else ())):
            if name_ not in tpl.stubs:
                continue
            pose_cells = stub_pose(name_, cfg.stub_pose_depth_mm, cfg.feature_margin_mm)
            pose_ = np.unique(tpl.cells[pose_cells])
            q0 = y0[pose_] - y0[pose_].mean(0)
            m_ = topology.get("matches", {}).get(name_)
            sized_ = sized_cava.get(name_)
            if sized_ is not None:
                m_ = sized_
            if (
                (name_ not in unmatched or sized_ is not None)
                and m_ is not None
                and cfg.w_port_size > 0
            ):
                # the CT sets the cross-section of the stub, not its length: the template points
                # are stretched along the tube axis by 1 / s, so a group scale s (tied to the CT cut
                # by ``w_port_size``) leaves the tube's own length (``w_tube_length``) unchanged
                s_ct = float(
                    np.clip(
                        float(m_["target_radius_mm"]) / float(tpl.stubs[name_].radius), 0.5, 2.0
                    )
                )
                cap_c = y0[np.unique(tpl.tris[tpl.ids == ALL_CAPS_[name_]])].mean(0)
                axis_ = y0[tpl.rings[name_]].mean(0) - cap_c
                axis_ = axis_ / np.linalg.norm(axis_)
                q0 = q0 + (1.0 / s_ct - 1.0) * np.outer(q0 @ axis_, axis_)
            template_ = torch.as_tensor(q0, dtype=torch.float32, device=dev)
            if name_ in unmatched and sized_ is None and cfg.w_feature > 0:
                feature_rigid.append((idx(pose_), template_))
                log(f"stub pose rigid: {name_}, {len(pose_)} nodes")
            elif (
                (name_ not in unmatched or sized_ is not None)
                and cfg.stub_pose_matched
                and (cfg.w_ring > 0)
            ):
                ring_groups.append((idx(pose_), template_))
                ring_names.append(name_)
                log(f"stub pose similarity: {name_}, {len(pose_)} nodes")
    face_growth = None  # (wall triangles, template areas) of the four chamber cavity surfaces
    if cfg.w_face_growth > 0 and getattr(tpl, "closure", None) is not None:
        wall_ = np.isin(tpl.ids, (130, 131, 132, 133)) & ~np.asarray(tpl.closure, bool)
        t_ = tpl.tris[wall_]
        p_ = y0[t_]
        a_ = 0.5 * np.linalg.norm(np.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0]), axis=1)
        face_growth = (idx(t_), torch.as_tensor(a_, dtype=torch.float32, device=dev))
        log(f"face growth cap: {len(t_)} wall faces, ratio {cfg.face_growth_max:g}")
    wall_clear = []
    wall_on = [False]
    if cfg.w_wall_clearance > 0:
        from .morph_clearance import PairClearance

        for pair_ in cfg.wall_clearance_pairs:
            wall_clear.append(
                PairClearance(
                    tpl.cells,
                    tpl.labels,
                    pair_,
                    y0,
                    dev,
                    g0_mm=cfg.wall_clearance_g0_mm,
                    every=cfg.wall_clearance_every,
                    probes=cfg.wall_clearance_probes,
                )
            )
            log(
                f"wall clearance {tuple(pair_)} ({cfg.wall_clearance_probes}): "
                + ", ".join(str(d_.counts()) for d_ in wall_clear[-1].directions)
            )
    port_targets = {}  # group index -> target scale of the group
    port_plan = {}
    if cfg.w_port_size > 0 and ring_groups:
        matches_ = topology.get("matches", {})
        for gi_, name_ in enumerate(ring_names):
            if name_ in ("AO", "PA"):
                if cfg.w_outlet_area > 0 and not (name_ == "PA" and cfg.pa_ct_size):
                    continue  # the outlet's size is already tied to its valve disk
                m_ = matches_.get(f"{name_}_outlet")
                disk_name = "aortic" if name_ == "AO" else "pulmonary"
                orifice_ = tgt.orifice(disk_name)
                if m_ is None or orifice_ is None:
                    continue
                cap_t = tpl.tris[tpl.ids == ART_OUT[name_]]
                disk_t = tpl.tris[tpl.ids == DISKS[disk_name]]

                def area0_(t_):
                    p_ = y0[t_]
                    return float(
                        0.5
                        * np.linalg.norm(
                            np.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0]), axis=1
                        ).sum()
                    )

                a_cap0, a_disk0 = area0_(cap_t), area0_(disk_t)
                ring_r0 = float(tpl.ext_report[name_]["ring_radius_mm"])
                s_ct = float(m_["target_radius_mm"]) / ring_r0
                ratio_ct = a_cap0 * s_ct**2 / float(orifice_["area_mm2"])
                lo_, hi_ = cfg.port_band
                s_scan_ = None  # the scale the scan alone asks for (before ``plan_cap_scale``)
                if name_ == "PA" and cfg.pa_ct_size:
                    hi_ = cfg.pa_cap_over_valve_max
                    clipped = min(max(ratio_ct, lo_), hi_)
                    source = "ct_cut" if clipped == ratio_ct else "ct_cut_clipped"
                    s_t = float(np.sqrt(clipped * float(orifice_["area_mm2"]) / a_cap0))
                    if cfg.plan_cap_scale > 0 and s_t > cfg.plan_cap_scale:
                        s_scan_ = s_t
                        s_t = float(cfg.plan_cap_scale)
                        source = "capped_at_plan_cap_scale"
                elif lo_ <= ratio_ct <= hi_:
                    source, s_t = "ct_cut", s_ct
                else:
                    ratio0 = a_cap0 / a_disk0
                    source = "template_ratio_ct_outside_band"
                    s_t = float(np.sqrt(ratio0 * float(orifice_["area_mm2"]) / a_cap0))
                if s_scan_ is None:
                    s_scan_ = s_t
                port_plan[name_] = dict(
                    source=source,
                    planned_from_scan_scale=float(s_scan_),
                    ct_cut_radius_mm=float(m_["target_radius_mm"]),
                    ct_cut_area_mm2=float(np.pi * m_["target_radius_mm"] ** 2),
                    valve_disk_target_mm2=float(orifice_["area_mm2"]),
                    cap_over_valve_ct_unclipped=float(ratio_ct),
                    template_cap_over_valve=float(a_cap0 / a_disk0),
                    target_scale=float(s_t),
                )
                port_targets[gi_] = s_t
            elif (name_ in matches_ or name_ in sized_cava) and name_ in tpl.stubs:
                matches_ = {**sized_cava, **matches_}
                s_t = float(
                    np.clip(
                        float(matches_[name_]["target_radius_mm"]) / float(tpl.stubs[name_].radius),
                        0.5,
                        2.0,
                    )
                )
                port_plan[name_] = dict(
                    source="ct_cut" if name_ not in sized_cava else "ct_cut_unmatched_stub",
                    ct_cut_radius_mm=float(matches_[name_]["target_radius_mm"]),
                    ct_cut_area_mm2=float(np.pi * matches_[name_]["target_radius_mm"] ** 2),
                    target_scale=s_t,
                )
                port_targets[gi_] = s_t
        init["port_size"] = port_plan
        scales_ = {k: round(v["target_scale"], 3) for k, v in port_plan.items()}
        log(f"port size targets (group scale): {scales_}")
    if "LAA" in tpl.stubs and "LAA" not in unmatched:
        laa_nodes = np.zeros(len(tpl.nodes), bool)
        laa_nodes[tpl.stubs["LAA"].nodes] = True
        wc[torch.as_tensor(laa_nodes[tpl.cells].all(1), device=dev)] = cfg.laa_compliance

    # ------------------------------------------------------------------------- data sets
    ns = tpl.node_sets
    forward_sets = {}  # structure -> node index tensor
    for nme in ("LV", "RV", "LA", "RA"):
        forward_sets[nme] = ns[f"wall_{nme}"]
    for nme in ("AO", "PA"):
        forward_sets[nme] = np.union1d(ns[f"wall_{nme}"], ns[f"outlet_{nme}"])
    for cap, ch in (
        ("SVC", "RA"),
        ("IVC", "RA"),
        ("PV1", "LA"),
        ("PV2", "LA"),
        ("PV3", "LA"),
        ("PV4", "LA"),
    ):
        if cap in unmatched:
            continue
        forward_sets[ch] = np.union1d(forward_sets[ch], ns[f"cap_{cap}"])
    # nodes of unmatched stubs carry no data term
    for k in list(forward_sets):
        forward_sets[k] = forward_sets[k][~stub_nodes_unmatched[forward_sets[k]]]
    laa_fwd = None
    if cfg.w_laa > 0 and "LAA" in tpl.stubs and "LAA" not in unmatched:
        laa_wall = np.intersect1d(tpl.stubs["LAA"].nodes, forward_sets["LA"])
        if len(laa_wall):
            forward_sets["LA"] = np.setdiff1d(forward_sets["LA"], laa_wall)
            laa_fwd = idx(laa_wall)
    fwd_idx = {k: idx(v) for k, v in forward_sets.items()}
    epi_nodes = np.union1d(ns["epi_lv"], ns["groove"]) if cfg.groove else ns["epi_lv"]
    epi_idx = idx(epi_nodes[~stub_nodes_unmatched[epi_nodes]])
    if cfg.groove and cfg.groove_sigma_mm > 0:
        # groove nodes (that are not on the LV epicardium) get their own, smoother body field
        g_only = np.setdiff1d(ns["groove"], ns["epi_lv"])
        g_only = g_only[~stub_nodes_unmatched[g_only]]
        l_only = np.setdiff1d(epi_nodes, g_only)
        epi_idx = idx(l_only[~stub_nodes_unmatched[l_only]])
        groove_idx = idx(g_only)
    else:
        groove_idx = None

    # reverse samples: template wall node + triangle centroids per structure
    rev_template = {}
    for nme in ("LV", "RV", "LA", "RA"):
        tr = tpl.rows(CAV[nme], closure=False)
        rev_template[nme] = tr
    for nme in ("AO", "PA"):
        rev_template[nme] = tpl.rows(ART_WALL[nme])
    if (
        ext_nodes_template is not None
    ):  # case250 template: no extension triangle is a reverse sample
        for nme in list(rev_template):
            r_ = rev_template[nme]
            rev_template[nme] = r_[~ext_nodes_template[r_].any(1)]
    from . import tetmesh as T

    owner = T.boundary_face_owner(tpl.cells, tpl.tris)
    lv_epi_rows = (tpl.ids == 160) & (tpl.labels[owner] == 31)
    rev_template["EPI"] = tpl.tris[lv_epi_rows]
    rev_tri = {k: idx(v) for k, v in rev_template.items()}
    rev_nodes = {k: idx(np.unique(v)) for k, v in rev_template.items()}

    # target wall points (mesh frame, mm), fixed subsample
    rev_target = {}
    root_target_full = None
    for nme in ("LV", "RV", "LA", "RA", "AO", "PA"):
        pts_m = tgt.wall_surface_points(nme)
        if cfg.project_reverse:
            pts_m = project_to_surface(tgt, nme, pts_m)
        pts = pts_m * 1e3 - c0
        if nme == "AO":
            root_target_full = pts
        step = max(1, len(pts) // cfg.reverse_points)
        rev_target[nme] = torch.as_tensor(pts[::step], dtype=torch.float32, device=dev)
    for cyl in topology.get("excluded_cylinders", []):
        pool = cyl["pool"]
        if pool in rev_target:
            c = torch.as_tensor(np.asarray(cyl["centre_mm"]) - c0, dtype=torch.float32, device=dev)
            n = torch.as_tensor(cyl["normal"], dtype=torch.float32, device=dev)
            rel = rev_target[pool] - c
            ax = rel @ n
            lat = torch.linalg.norm(rel - ax[:, None] * n, dim=1)
            inside = (ax > -20.0) & (ax < 4.0) & (lat < cyl["radius_mm"] + 5.0)
            rev_target[pool] = rev_target[pool][~inside]
    body = tgt.mask("BODY")
    import scipy.ndimage as ndi

    if cfg.tissue_owned_epicardium:
        from .morph_eval import face_points

        pts_m = face_points(tgt.mask("LV_TISSUE_OWNER"), ~body, tgt) * 1e-3
    else:
        tl = tgt.mask("TISSUE_LV")
        air_adj = ndi.binary_dilation(~body, structure=ndi.generate_binary_structure(3, 1))
        epi_vox = np.argwhere(tl & air_adj)
        pts_m = tgt.voxel_to_mesh(epi_vox)
        if cfg.project_reverse:
            pts_m = project_to_surface(tgt, "BODY", pts_m)
    pts = pts_m * 1e3 - c0
    step = max(1, len(pts) // cfg.reverse_points)
    if len(pts):
        rev_target["EPI"] = torch.as_tensor(pts[::step], dtype=torch.float32, device=dev)

    # SDFs on GPU (blurred per level)
    sdf_names = {
        "LV": "LV",
        "RV": "RV",
        "LA": "LA",
        "RA": "RA",
        "AO": "AO",
        "PA": "PA",
        "EPI": "BODY",
    }
    raw = {k: tgt.sdf(v) for k, v in sdf_names.items()}
    if cfg.w_descending_clearance > 0:
        from .labels import Canon
        from .morph_target import signed_distance

        # The ordinary AO target is the short aortic root. Its disconnected CT
        # component is not part of that fit, but it is occupied space for the heart.
        aortic_components, _ = ndi.label(tgt.canon == int(Canon.AORTA))
        sizes = np.bincount(aortic_components.ravel())
        sizes[np.unique(aortic_components[tgt.mask("AO")])] = 0
        sizes[0] = 0
        if sizes.max() == 0:
            raise ValueError("No separate descending aorta in the canonical CT labels")
        descended = aortic_components == np.argmax(sizes)
        raw["DESCENDING"] = signed_distance(descended, tgt.h)

    fields = {}

    def build_sdfs(sigma):
        nonlocal fields
        scales = {key: (key, sigma) for key in raw}
        if root_idx is not None and cfg.root_sigma_mm > 0:
            scales["AOROOT"] = ("AO", max(sigma, cfg.root_sigma_mm))
        if groove_idx is not None:
            scales["GROOVE"] = ("EPI", max(sigma, cfg.groove_sigma_mm))
        fields, out = _level_sdfs(raw, scales, fields, tgt.origin, tgt.h, dev, c0)
        return out

    # planes: valve disks (target orifice planes) and matched caps
    planes = []
    for nme in DISKS:
        o = tgt.orifice(nme)
        if o is None:
            continue
        planes.append(
            (idx(ns[f"disk_{nme}"]), o["centre_m"] * 1e3 - c0, o["normal"], f"disk_{nme}")
        )
    axial_free = set()
    if cfg.axial_free_mm > 0:
        axial_free = {
            nme
            for nme, m_ in topology.get("matches", {}).items()
            if m_.get("distance_after_similarity_mm", 0.0) > cfg.axial_free_mm
        }
    for nme, (cen, nrm) in matched_planes.items():
        if nme in tpl.stubs:
            planes.append(
                (
                    idx(tpl.stubs[nme].cap_nodes),
                    np.asarray(cen) - c0,
                    np.asarray(nrm),
                    f"cap_{nme}" + ("*" if nme in axial_free else ""),
                )
            )
        elif nme in ("AO", "PA"):
            planes.append(
                (
                    idx(ns[f"outlet_{nme}"]),
                    np.asarray(cen) - c0,
                    np.asarray(nrm),
                    f"outlet_{nme}" + ("*" if f"{nme}_outlet" in axial_free else ""),
                )
            )
    plane_t = [
        (
            i,
            torch.as_tensor(c, dtype=torch.float32, device=dev),
            torch.as_tensor(n, dtype=torch.float32, device=dev),
            nm,
        )
        for i, c, n, nm in planes
    ]

    # tissue-in-blood: every node that is neither on a valve disk nor a vessel cap/outlet (those
    # sit on pool boundaries); stub tubes are included: a stub never has wall inside a pool
    tib_idx = None
    if cfg.w_tib > 0:
        skip = np.zeros(len(tpl.nodes), bool)
        for sid in (171, 172, 173, 174, 176, 177, 181, 182, 183, 184, 185, 186):
            skip[np.unique(tpl.tris[tpl.ids == sid])] = True
        used = np.zeros(len(tpl.nodes), bool)
        used[tpl.cells.ravel()] = True
        tib_idx = idx(np.flatnonzero(used & ~skip))

    # thickness pairs
    pr = tpl.pairs
    keep = ~np.isin(pr["node"], epi_nodes) & ~stub_nodes_unmatched[pr["node"]]
    th_node = idx(pr["node"][keep])
    th_tri = idx(tpl.tris[pr["tri"][keep]])
    th_w = torch.as_tensor(pr["w"][keep], dtype=torch.float32, device=dev)
    th_t0 = torch.as_tensor(pr["thickness"][keep], dtype=torch.float32, device=dev)

    # surface graph of every surface row (cavities, disks, caps, epicardium): displacement fairing
    e = np.concatenate([tpl.tris[:, [0, 1]], tpl.tris[:, [1, 2]], tpl.tris[:, [2, 0]]])
    e = np.unique(np.sort(e, axis=1), axis=0)
    e = np.concatenate([e, e[:, ::-1]])
    lap_i = idx(e[:, 0])
    lap_j = idx(e[:, 1])
    deg = torch.zeros(len(y0), device=dev).index_add_(0, lap_i, torch.ones(len(e), device=dev))
    surf_nodes = idx(np.unique(tpl.tris))
    y_ref = torch.as_tensor(y0 @ a_init.T + b_init, dtype=torch.float32, device=dev)

    def surface_fairing(y):
        u = y - y_ref
        nb = torch.zeros_like(u).index_add_(0, lap_i, u[lap_j])
        lap = u - nb / deg.clamp_min(1.0)[:, None]
        return (lap[surf_nodes] ** 2).sum(1).mean()

    # aortic root: template nodes from the annulus to ``root_mm`` above it, the target wall points
    # of the same stretch (dense, every one), the annulus area and the ventricular volumes
    root_idx = root_tri = root_target = None
    if cfg.w_root > 0:
        from .morph_template import triangle_area_normal

        disk_n = ns["disk_aortic"]
        r173 = tpl.rows(173, closure=False)
        a173, n173 = triangle_area_normal(tpl.nodes, r173)
        cd = tpl.nodes[disk_n].mean(0)
        nd = (n173 * a173[:, None]).sum(0)
        nd /= np.linalg.norm(nd)
        if (tpl.nodes[ns["wall_AO"]].mean(0) - cd) @ nd < 0:
            nd = -nd
        s_t = (tpl.nodes - cd) @ nd
        wall = ns["wall_AO"]
        if ext_nodes_template is not None:
            wall = wall[~ext_nodes_template[wall]]
        rnodes = np.union1d(wall[s_t[wall] <= cfg.root_mm], disk_n)
        rrows = tpl.rows(175)
        in_root = np.zeros(len(tpl.nodes), bool)
        in_root[rnodes] = True
        rrows = rrows[in_root[rrows].all(1)]
        root_idx = idx(rnodes)
        root_tri = idx(rrows)
        o_ao = tgt.orifice("aortic")
        if o_ao is not None and root_target_full is not None:
            c_o = o_ao["centre_m"] * 1e3 - c0
            n_o = o_ao["normal"] / np.linalg.norm(o_ao["normal"])
            s_o = (root_target_full - c_o) @ n_o
            keep_o = (s_o >= -3.0) & (s_o <= cfg.root_mm * s + 4.0)
            root_target = torch.as_tensor(root_target_full[keep_o], dtype=torch.float32, device=dev)
            if len(root_target) > 4 * cfg.reverse_points:
                root_target = root_target[:: len(root_target) // (4 * cfg.reverse_points) + 1]
        log(
            f"root: {len(rnodes)} template nodes, "
            f"{0 if root_target is None else len(root_target)} target wall points"
        )
    annulus_tri = None
    a_wanted = 0.0
    if cfg.w_annulus > 0 and cfg.annulus_ratio > 0 and tgt.orifice("aortic") is not None:
        lumen_a = aortic_lumen_area(tgt, cfg.annulus_offset_mm)
        if lumen_a > 100.0:
            annulus_tri = idx(tpl.rows(173, closure=False))
            a_wanted = cfg.annulus_ratio * lumen_a
            log(f"annulus: wanted disk area {a_wanted:.0f} mm2 (lumen section {lumen_a:.0f} mm2)")
    calibre = []  # (cap node index tensor, template rms radius of the cap, mm)
    if ra_cava_unmatched and cfg.w_calibre > 0:
        for nme in {"SVC", "IVC"} & unmatched - set(sized_cava):
            cn = tpl.stubs[nme].cap_nodes
            if len(cn) > 3:
                c_ = tpl.nodes[cn].mean(0)
                r_ = float(np.sqrt(((tpl.nodes[cn] - c_) ** 2).sum(1).mean()))
                calibre.append((idx(cn), r_ * s))
    # vein stubs of the plan: planned lumen radius of the placed slots, collapse of the others
    plan_cal = dict(topology.get("stub_calibre_mm", {}))
    collapse_f = float(topology.get("collapse_factor", 0.5))
    for nme in topology.get("compliant_unmatched", []):
        if nme in tpl.stubs:
            plan_cal[nme] = -collapse_f  # negative: a factor on the template calibre
    if cfg.plan_calibre_from_tube:
        tcuts_p = tgt.meta.get("cuts", [])
        for nme_p, r_p in list(plan_cal.items()):
            m_p = topology.get("matches", {}).get(nme_p)
            if r_p > 0 and m_p and m_p.get("cut_index") is not None:
                ta_p = (tcuts_p[m_p["cut_index"]].get("tube") or {}).get("tube_area_mm2")
                if ta_p:
                    plan_cal[nme_p] = float(np.sqrt(ta_p / np.pi))
    for nme, r_ in plan_cal.items():
        if nme not in tpl.stubs or cfg.w_calibre <= 0:
            continue
        cn = tpl.stubs[nme].cap_nodes
        if len(cn) <= 3:
            continue
        c_ = tpl.nodes[cn].mean(0)
        r_rms0 = float(np.sqrt(((tpl.nodes[cn] - c_) ** 2).sum(1).mean()))
        if r_ < 0:
            calibre.append((idx(cn), r_rms0 * s * -r_))
        else:
            calibre.append((idx(cn), r_ * r_rms0 / max(tpl.stubs[nme].radius, 1e-6)))
    tube_sets = []  # (node index tensor, template positions (working frame), name)
    if cfg.w_tube > 0 or cfg.w_tube_calibre > 0:
        matches = topology.get("matches", {})
        for nme, st in tpl.stubs.items():
            if nme in unmatched or nme == "LAA" or nme not in matches:
                continue
            tube_sets.append((nme, st.nodes, st.cap_nodes, matches[nme]))
        for nme in ("AO", "PA"):
            key = f"{nme}_outlet"
            if key not in matches or f"outlet_{nme}" not in ns:
                continue
            cap = np.asarray(ns[f"outlet_{nme}"])
            cc = tpl.nodes[cap].mean(0)
            _u, _sv, vt = np.linalg.svd(tpl.nodes[cap] - cc)
            ax = vt[2]
            rel = tpl.nodes - cc
            ax_d = rel @ ax
            lat = np.linalg.norm(rel - np.outer(ax_d, ax), axis=1)
            r_cap = float(np.sqrt(((tpl.nodes[cap] - cc) ** 2).sum(1).mean()))
            used_n = np.zeros(len(tpl.nodes), bool)
            used_n[tpl.cells.ravel()] = True
            sel = used_n & (np.abs(ax_d) <= cfg.tube_length_mm) & (lat <= 1.4 * r_cap + 3.5)
            tube_sets.append((nme, np.flatnonzero(sel), cap, matches[key]))
    tube_t = []
    tcuts_ = tgt.meta.get("cuts", [])
    for nme, nodes_, cap_, m_ in tube_sets:
        ci_ = m_.get("cut_index")
        ta_ = (tcuts_[ci_].get("tube") or {}).get("tube_area_mm2") if ci_ is not None else None
        r_t_ = float(np.sqrt(ta_ / np.pi)) if ta_ else float(m_["target_radius_mm"])
        tube_t.append(
            (
                nme,
                idx(nodes_),
                torch.as_tensor(y0[nodes_], dtype=torch.float32, device=dev),
                idx(cap_),
                r_t_,
            )
        )
    if tube_t:
        log("end tubes: " + ", ".join(f"{t[0]} ({len(t[1])} nodes)" for t in tube_t))
    # one-sided end barrier: rings of lumen nodes in the last tube_length_mm of every end
    barrier_t = []  # (name, [(ring node tensor, area ref)], cap index tensor)
    end_sets = {}
    if cfg.w_end_barrier > 0 or cfg.diag_path:
        matches_ = topology.get("matches", {})
        lumen_ids = (130, 131, 132, 133, 175, 178)
        lum = np.unique(tpl.tris[np.isin(tpl.ids, lumen_ids) & ~tpl.closure])
        tcuts = tgt.meta.get("cuts", [])
        cand = []
        for nme, st in tpl.stubs.items():
            if nme != "LAA" and nme not in unmatched:
                cand.append((nme, st.nodes, st.cap_nodes, matches_.get(nme)))
        for nme in ("AO", "PA"):
            if f"outlet_{nme}" in ns:
                cap = np.asarray(ns[f"outlet_{nme}"])
                cand.append((nme, None, cap, matches_.get(f"{nme}_outlet")))
        for nme, nodes_, cap_, m_ in cand:
            if len(cap_) < 6:
                continue
            cc = tpl.nodes[cap_].mean(0)
            if nodes_ is None:
                near = np.flatnonzero(
                    np.linalg.norm(tpl.nodes - cc, axis=1) < 1.5 * cfg.tube_length_mm
                )
                nodes_ = near
            pool_ = np.intersect1d(nodes_, lum)
            rel = tpl.nodes[pool_] - cc
            close = np.linalg.norm(rel, axis=1) <= 1.6 * cfg.tube_length_mm
            pool_, rel = pool_[close], rel[close]
            if len(pool_) < 20:
                continue
            _u, _sv, vt = np.linalg.svd(rel - rel.mean(0), full_matrices=False)
            ax = vt[0] if (vt[0] @ rel.mean(0)) >= 0 else -vt[0]
            ax_d = rel @ ax
            lat = np.linalg.norm(rel - np.outer(ax_d, ax), axis=1)
            r_cap = float(np.sqrt(((tpl.nodes[cap_] - cc) ** 2).sum(1).mean()))
            keep = (ax_d >= -0.5) & (ax_d <= cfg.tube_length_mm) & (lat <= 1.5 * r_cap + 1.0)
            pool_, ax_d = pool_[keep], ax_d[keep]
            rings = []
            a_t = float(np.pi * r_cap**2)
            ref_kind = "template"
            if m_ is not None:
                ci = m_.get("cut_index")
                tube_ok = (
                    ci is not None
                    and ci < len(tcuts)
                    and float((tcuts[ci].get("tube") or {}).get("length_mm") or 0.0) > 0.0
                    and m_.get("distance_after_similarity_mm", 99.0) <= 15.0
                )
                if tube_ok:
                    tube_area = (tcuts[ci].get("tube") or {}).get("tube_area_mm2")
                    a_t = float(tube_area or np.pi * m_["target_radius_mm"] ** 2)
                    ref_kind = "target"
            if ref_kind == "template":
                a_t *= s * s  # the template tube under the global similarity scale
            for k0 in np.arange(0.0, cfg.tube_length_mm - 1.0, 2.5):
                sel = pool_[(ax_d >= k0) & (ax_d < k0 + 2.5)]
                if len(sel) >= 8:
                    rings.append(idx(sel))
            barrier_t.append((nme, rings, idx(cap_), a_t, ref_kind))
            end_sets[nme] = (cap_, rings)
    if barrier_t:
        log(
            "end barrier: "
            + ", ".join(f"{b[0]} {len(b[1])} rings ref {b[3]:.0f} mm2 ({b[4]})" for b in barrier_t)
        )
    tube_on = [False]
    tube_length_on = [False]
    ring_on = [False]
    barrier_on = [cfg.end_from_level == 0]
    fold_pairs = None
    if cfg.w_fold > 0:
        from . import morph_clean as _MC

        pr = _MC.surface_pairs(tpl.tris, tpl.ids, tpl.closure, sids=(130, 131, 132, 133))
        if len(pr):
            fold_pairs = (idx(tpl.tris[pr[:, 0]]), idx(tpl.tris[pr[:, 1]]))
    lvwall_c = lvwall_target = None
    if cfg.w_lvwall > 0:
        from . import labels as _L

        lvwall_c = torch.as_tensor(tpl.labels == 31, device=dev)
        lvwall_target = float((tgt.canon == int(_L.Canon.LV_MYO)).sum() * tgt.h**3)
    vol_tris, vol_target = {}, {}
    if cfg.w_volume > 0:
        for nme in ("LV", "RV", *(("RA",) if ra_cava_unmatched else ())):
            vol_tris[nme] = idx(tpl.cavity_closed_surface(nme))
            vol_target[nme] = float(tgt.mask(nme).sum() * tgt.h**3)

    # velocity field bbox
    y_sim = y0 @ a_init.T + b_init
    lo = y_sim.min(0) - cfg.margin_mm
    hi = y_sim.max(0) + cfg.margin_mm
    spacings = list(cfg.levels_mm)
    boxes = [None] * len(spacings)
    if root_idx is not None and cfg.root_level_mm > 0:
        r_sim = y_sim[rnodes]
        spacings.append(cfg.root_level_mm)
        boxes.append((r_sim.min(0) - cfg.root_box_margin_mm, r_sim.max(0) + cfg.root_box_margin_mm))
    vf = VelocityField(lo, hi, spacings, dev, boxes)

    def deform(flow: bool, steps=None):
        ya = Y0 @ A.T + b
        return vf.flow(ya, steps or cfg.flow_steps) if flow else ya

    def reverse_loss(y, key, tri_idx, nodes_idx, sdfs=None):
        tgt_pts = rev_target[key]
        if tgt_pts is None or len(tgt_pts) == 0:
            return y.sum() * 0
        pt = y[tri_idx[:, 0]] + y[tri_idx[:, 1]] + y[tri_idx[:, 2]]
        samples = torch.cat([y[nodes_idx], pt / 3.0], 0)
        # template side restricted to nodes that carry data (unmatched stubs excluded)
        d = torch.cdist(tgt_pts, samples)
        dm_, _ = d.min(dim=1)
        return huber(dm_.clamp(max=10.0), cfg.huber_mm).mean()

    # ------------------------------------------------------------------- optimization loops
    history = []
    stages = []
    rejected = 0

    def data_loss(y, sdfs):
        terms = {}
        fl = 0.0
        for k, ii in fwd_idx.items():
            sd = sdfs[k](y[ii])
            terms[f"fwd_{k}"] = huber(sd, cfg.huber_mm).mean()
            fl = fl + terms[f"fwd_{k}"]
        if laa_fwd is not None:  # the appendage keeps its share of the LA term, scaled by w_laa
            terms["fwd_LAA"] = huber(sdfs["LA"](y[laa_fwd]), cfg.huber_mm).mean()
            fl = fl + cfg.w_laa * terms["fwd_LAA"]
        terms["fwd_EPI"] = huber(sdfs["EPI"](y[epi_idx]), cfg.huber_mm).mean()
        loss = cfg.w_forward * fl + cfg.w_epi * terms["fwd_EPI"]
        if groove_idx is not None:
            terms["fwd_GROOVE"] = huber(sdfs["GROOVE"](y[groove_idx]), cfg.huber_mm).mean()
            loss = loss + cfg.w_epi * terms["fwd_GROOVE"]
        if tib_idx is not None:
            yt = y[tib_idx]
            deep = torch.stack([-sdfs[k](yt) for k in ("LV", "RV", "LA", "RA", "AO", "PA")]).amax(0)
            terms["tib"] = (torch.relu(deep - cfg.tib_margin_mm) ** 2).sum() / cfg.tib_norm
            loss = loss + cfg.w_tib * terms["tib"]
        if "DESCENDING" in sdfs:
            depth = torch.relu(cfg.descending_clearance_mm - sdfs["DESCENDING"](y))
            terms["descending_clearance"] = depth.square().sum() / cfg.tib_norm
            loss = loss + cfg.w_descending_clearance * terms["descending_clearance"]
        rl = 0.0
        for k in rev_target:
            terms[f"rev_{k}"] = reverse_loss(y, k, rev_tri[k], rev_nodes[k])
            rl = rl + terms[f"rev_{k}"]
        loss = loss + cfg.w_reverse * rl
        pl = 0.0
        for i, c, n, nm_ in plane_t:
            rel_ = y[i] - c
            dd = rel_ @ n
            if cfg.plane_fit and nm_.startswith(("cap_", "outlet_")):
                # best-fit plane of the cap: center offset along the target normal and tilt
                # (slopes of dd over the in-plane coordinates, as a displacement at the rim)
                helper = (torch.arange(3, device=y.device) == torch.argmin(n.abs())).float()
                e1 = torch.linalg.cross(n, helper)
                e1 = e1 / e1.norm()
                e2 = torch.linalg.cross(n, e1)
                uu = rel_ @ e1
                vv = rel_ @ e2
                uu = uu - uu.mean()
                vv = vv - vv.mean()
                dz = dd - dd.mean()
                rad2 = (uu * uu + vv * vv).mean()
                g11, g12, g22 = (uu * uu).mean(), (uu * vv).mean(), (vv * vv).mean()
                det = (g11 * g22 - g12 * g12).clamp_min(1e-6 * rad2 * rad2 + 1e-9)
                b1, b2 = (uu * dz).mean(), (vv * dz).mean()
                s1 = (g22 * b1 - g12 * b2) / det
                s2 = (g11 * b2 - g12 * b1) / det
                slope_sq = s1 * s1 + s2 * s2
                d0 = dd.mean()
                if nm_.endswith("*"):
                    d0 = d0 * 0.0
                pl = pl + d0 * d0 + slope_sq * rad2
                continue
            if nm_.endswith("*"):  # axial position free: tilt only
                dd = dd - dd.mean()
            pl = pl + (dd * dd).mean()
        terms["plane"] = pl
        loss = loss + cfg.w_plane * pl
        cl = 0.0
        for i, c, n_, nm in plane_t:
            if nm.startswith(("cap_", "outlet_")):
                off = y[i].mean(0) - c
                if nm.endswith("*"):  # lateral offset only
                    off = off - (off @ n_) * n_
                cl = cl + huber(torch.linalg.norm(off), 3.0)
        terms["centre"] = cl if torch.is_tensor(cl) else y.sum() * 0
        loss = loss + cfg.w_centre * terms["centre"]
        if root_idx is not None:
            sd_r = sdfs["AOROOT" if cfg.root_sigma_mm > 0 else "AO"](y[root_idx])
            terms["root_fwd"] = huber(sd_r, cfg.root_huber_mm).mean()
            rl_ = terms["root_fwd"]
            if root_target is not None and len(root_target):
                pt = y[root_tri[:, 0]] + y[root_tri[:, 1]] + y[root_tri[:, 2]]
                samples = torch.cat([y[root_idx], pt / 3.0], 0)
                # The float32 matrix products can round differently when reversed.
                # Transposing one result changes some nearest distances.
                dmin_, _ = torch.cdist(root_target, samples).min(dim=1)
                dmin2, _ = torch.cdist(samples, root_target).min(dim=1)
                terms["root_rev"] = huber(dmin_.clamp(max=10.0), cfg.root_huber_mm).mean()
                terms["root_cham"] = huber(dmin2.clamp(max=10.0), cfg.root_huber_mm).mean()
                rl_ = rl_ + cfg.w_root_rev * (terms["root_rev"] + terms["root_cham"])
            loss = loss + cfg.w_root * rl_
        return loss, terms

    def stage_data_loss(sdfs):
        # Diagnostics need gradients of individual terms. In normal fits their
        # values are only logged. Keep later, changing correspondences eager.
        capture = Y0.is_cuda and not cfg.diag_path and bool(plane_t)

        def apply(y):
            loss, terms = data_loss(y, sdfs)
            if capture:
                # Pass the later losses through this identity so their gradient
                # seeds the data backward in the original accumulation order.
                y = y.view_as(y)
                terms = {key: v.detach() for key, v in terms.items()}
            return y, (loss,), terms

        return _stage_replay(apply, Y0) if capture else apply

    def evaluate(y, stage_data, w_shape):
        y, (loss,), terms = stage_data(y)
        if annulus_tri is not None:
            ya_, yb_, yc_ = y[annulus_tri[:, 0]], y[annulus_tri[:, 1]], y[annulus_tri[:, 2]]
            area_ = 0.5 * torch.linalg.norm(torch.cross(yb_ - ya_, yc_ - ya_, dim=1), dim=1).sum()
            terms["annulus"] = (area_ / a_wanted - 1.0) ** 2
            loss = loss + cfg.w_annulus * terms["annulus"]
        for cn_, r0_ in calibre:
            xc_ = y[cn_]
            r_now = torch.sqrt(((xc_ - xc_.mean(0)) ** 2).sum(1).mean())
            terms["calibre"] = terms.get("calibre", 0.0) + (r_now / r0_ - 1.0) ** 2
            loss = loss + cfg.w_calibre * (r_now / r0_ - 1.0) ** 2
        if tube_on[0]:
            tr_all = 0.0
            for _nm, ii_, x_, cap_i, r_tgt in tube_t:
                y_k = y[ii_]
                mu_y = y_k.mean(0)
                mu_x = x_.mean(0)
                with torch.no_grad():  # alternating Procrustes: similarity from the current nodes
                    cov = (y_k - mu_y).T @ (x_ - mu_x) / len(y_k)
                    u_, sv_, vh_ = torch.linalg.svd(cov)
                    d_ = torch.ones(3, device=y.device)
                    d_[2] = torch.sign(torch.linalg.det(u_ @ vh_))
                    r_m = u_ @ torch.diag(d_) @ vh_
                    sc_ = (sv_ * d_).sum() / ((x_ - mu_x) ** 2).sum(1).mean()
                fit_k = sc_ * (x_ - mu_x) @ r_m.T + mu_y
                tr_all = tr_all + ((y_k - fit_k) ** 2).sum(1).mean()
                if cfg.w_tube_calibre > 0:
                    xc_ = y[cap_i]
                    r_now = torch.sqrt(((xc_ - xc_.mean(0)) ** 2).sum(1).mean())
                    terms["tube_cal"] = terms.get("tube_cal", 0.0) + (r_now / r_tgt - 1.0) ** 2
                    loss = loss + cfg.w_tube_calibre * (r_now / r_tgt - 1.0) ** 2
            terms["tube"] = tr_all
            loss = loss + cfg.w_tube * tr_all
        if barrier_on[0] and barrier_t:
            pen_b = 0.0
            for _nm, rings_, cap_i, a_ref, _kind in barrier_t:
                for r_i in rings_:
                    pts = y[r_i]
                    d_ = pts - pts.mean(0)
                    cov3 = d_.T @ d_ / len(pts)
                    ev = torch.linalg.eigvalsh(cov3)  # ascending; the two largest span the section
                    area_r = 2.0 * np.pi * torch.sqrt(ev[2].clamp_min(1e-9) * ev[1].clamp_min(1e-9))
                    ratio_r = torch.sqrt(ev[1].clamp_min(1e-9) / ev[2].clamp_min(1e-9))
                    pen_b = pen_b + torch.relu(cfg.end_area_frac - area_r / a_ref) ** 2
                    pen_b = pen_b + torch.relu(cfg.end_round_min - ratio_r) ** 2
                cp = y[cap_i]
                dc = cp - cp.mean(0)
                with torch.no_grad():
                    nrm = torch.linalg.eigh(dc.T @ dc)[1][:, 0]
                pen_b = pen_b + ((dc @ nrm) ** 2).mean() / 4.0
            terms["end_barrier"] = pen_b
            loss = loss + cfg.w_end_barrier * pen_b
        for nme_, tr_ in vol_tris.items():
            pa_, pb_, pc_ = y[tr_[:, 0]], y[tr_[:, 1]], y[tr_[:, 2]]
            v_ = (pa_ * torch.cross(pb_, pc_, dim=1)).sum() / 6.0
            terms[f"vol_{nme_}"] = (v_ / vol_target[nme_] - 1.0) ** 2
            loss = loss + cfg.w_volume * terms[f"vol_{nme_}"]
        q = (y[th_node] - (th_w[:, :, None] * y[th_tri]).sum(1)) if len(th_node) else None
        if q is not None:
            thk = torch.linalg.norm(q, dim=1)
            terms["thickness"] = ((thk - th_t0) ** 2).mean()
            loss = loss + cfg.w_thickness * terms["thickness"]
        f, j = cell_jacobians(y, cells, dm_inv)
        sh, sh4, lv, bar = tet_energy(f, j, v0, wc, cfg)
        terms.update(shape=sh, shape4=sh4, logvol=lv, barrier=bar)
        if lvwall_c is not None and lvwall_target > 0:
            terms["lvwall"] = ((j * v0)[lvwall_c].sum() / lvwall_target - 1.0) ** 2
            loss = loss + cfg.w_lvwall * terms["lvwall"]
        if fold_pairs is not None:
            ta_, tb_ = fold_pairs
            na_ = torch.cross(y[ta_[:, 1]] - y[ta_[:, 0]], y[ta_[:, 2]] - y[ta_[:, 0]], dim=1)
            nb_ = torch.cross(y[tb_[:, 1]] - y[tb_[:, 0]], y[tb_[:, 2]] - y[tb_[:, 0]], dim=1)
            cosv = (na_ * nb_).sum(1) / (na_.norm(dim=1) * nb_.norm(dim=1)).clamp_min(1e-12)
            terms["fold"] = (torch.relu(cfg.fold_cos - cosv) ** 2).sum() / len(cosv) * 100.0
            loss = loss + cfg.w_fold * terms["fold"]
        if feature_rigid:
            residual = 0.0
            for f_idx, p_c in feature_rigid:
                residual = residual + rigid_residual(p_c, y[f_idx])
            terms["feature"] = residual / len(feature_rigid)
            loss = loss + cfg.w_feature * terms["feature"]
        if ring_groups and ring_on[0]:
            fits_ = [similarity_fit(p_c, y[r_idx]) for r_idx, p_c in ring_groups]
            terms["ring"] = sum(f_[0] for f_ in fits_)
            loss = loss + cfg.w_ring * terms["ring"]
            if port_targets:
                terms["port_size"] = sum(
                    torch.log(fits_[gi_][1] / s_t_) ** 2 for gi_, s_t_ in port_targets.items()
                )
                loss = loss + cfg.w_port_size * terms["port_size"]
        if outlet_area and ring_on[0]:

            def surface_area(t_):
                p_ = y[t_]
                return (
                    0.5
                    * torch.linalg.norm(
                        torch.cross(p_[:, 1] - p_[:, 0], p_[:, 2] - p_[:, 0], dim=1), dim=1
                    ).sum()
                )

            terms["outlet_area"] = sum(
                (surface_area(cap_) / surface_area(disk_) / ratio_ - 1.0) ** 2
                for cap_, disk_, ratio_ in outlet_area
            ) / len(outlet_area)
            loss = loss + cfg.w_outlet_area * terms["outlet_area"]
        if face_growth is not None and ring_on[0]:
            t_g, a_g = face_growth
            p_g = y[t_g]
            ratio_g = (
                0.5
                * torch.linalg.norm(
                    torch.cross(p_g[:, 1] - p_g[:, 0], p_g[:, 2] - p_g[:, 0], dim=1), dim=1
                )
                / a_g
            )
            excess_g = torch.relu(ratio_g - cfg.face_growth_max) / cfg.face_growth_max
            terms["face_growth"] = (excess_g**2).sum()
            loss = loss + cfg.w_face_growth * terms["face_growth"]
        if wall_clear and wall_on[0]:
            terms["wall_clearance"] = sum(pc_.penalty(y) for pc_ in wall_clear)
            loss = loss + cfg.w_wall_clearance * terms["wall_clearance"]
        if tube_length and tube_length_on[0]:
            ratio_ = torch.stack(
                [
                    torch.linalg.norm(y[cap_i_].mean(0) - y[ring_i_].mean(0)) / length_ - 1.0
                    for cap_i_, ring_i_, length_ in tube_length
                ]
            )
            terms["tube_length"] = (ratio_**2).mean()
            loss = loss + cfg.w_tube_length * terms["tube_length"]
        terms["surf_fair"] = surface_fairing(y)
        loss = loss + cfg.w_surface * terms["surf_fair"]
        q_c, th_c, vol_c = tet_measures(y, cells)
        lump = torch.zeros(len(y), device=y.device).index_add_(
            0, cells.reshape(-1), vol_c.repeat_interleave(4) / 4.0
        )
        qn = float(cfg.quality_norm)

        def _pen(x_):
            return x_.mean() if qn <= 0 else x_.sum() / qn

        pen_q = _pen(torch.relu(q_floor - q_c) ** 2)
        pen_th = _pen((torch.relu(th_floor - th_c) / 10.0).pow(2))
        pen_j = _pen(torch.relu(cfg.volume_floor - vol_c / vol0_c) ** 2)
        pen_l = _pen(torch.relu(cfg.volume_floor - lump / lump0) ** 2)
        terms.update(pen_q=pen_q, pen_th=pen_th, pen_j=pen_j, pen_l=pen_l)
        loss = loss + cfg.w_quality * (pen_q + pen_th + pen_j + pen_l)
        loss = (
            loss
            + w_shape * sh
            + cfg.w_shape4 * sh4 * (w_shape / cfg.w_shape[-1])
            + cfg.w_logvol * lv
            + cfg.w_barrier * bar
        )
        return loss, terms, j

    diag_state = {"level": -1, "done": set()}

    def _write_diag(y, terms, w_shape):
        import json as _json

        w = {
            "plane": cfg.w_plane,
            "centre": cfg.w_centre,
            "tib": cfg.w_tib,
            "descending_clearance": cfg.w_descending_clearance,
            "thickness": cfg.w_thickness,
        }
        w.update({"calibre": cfg.w_calibre, "annulus": cfg.w_annulus, "lvwall": cfg.w_lvwall})
        w.update(
            {"tube": cfg.w_tube, "tube_cal": cfg.w_tube_calibre, "end_barrier": cfg.w_end_barrier}
        )
        w.update({"shape": w_shape, "shape4": cfg.w_shape4 * (w_shape / cfg.w_shape[-1])})
        w.update({"logvol": cfg.w_logvol, "barrier": cfg.w_barrier, "surf_fair": cfg.w_surface})
        w.update(
            {
                "feature": cfg.w_feature,
                "tube_length": cfg.w_tube_length,
                "ring": cfg.w_ring,
                "outlet_area": cfg.w_outlet_area,
                "port_size": cfg.w_port_size,
                "face_growth": cfg.w_face_growth,
                "wall_clearance": cfg.w_wall_clearance,
            }
        )
        w.update({"pen_q": cfg.w_quality, "pen_th": cfg.w_quality, "pen_j": cfg.w_quality})
        w.update({"pen_l": cfg.w_quality, "fold": cfg.w_fold})
        w.update({"fwd_EPI": cfg.w_forward * 0 + cfg.w_epi, "fwd_GROOVE": cfg.w_epi})
        w.update({"fwd_LAA": cfg.w_forward * cfg.w_laa})
        w.update({"root_fwd": cfg.w_root, "root_rev": cfg.w_root * cfg.w_root_rev})
        w.update({"root_cham": cfg.w_root * cfg.w_root_rev})
        for k_ in terms:
            if k_.startswith("fwd_") and k_ not in w:
                w[k_] = cfg.w_forward
            if k_.startswith("rev_"):
                w[k_] = cfg.w_reverse
            if k_.startswith("vol_"):
                w[k_] = cfg.w_volume
        sets = {}
        for nme, (cap_, rings_) in end_sets.items():
            sets[nme] = {"cap_rim": idx(cap_)}
            if rings_:
                sets[nme]["rings"] = torch.cat(rings_)
        out = {}
        for k_, v_ in terms.items():
            if not torch.is_tensor(v_) or not v_.requires_grad or k_ not in w:
                continue
            g = torch.autograd.grad(w[k_] * v_, y, retain_graph=True, allow_unused=True)[0]
            if g is None:
                continue
            for nme, groups in sets.items():
                cap_i = groups["cap_rim"]
                pc = y[cap_i].detach()
                cen = pc.mean(0)
                nrm = torch.linalg.eigh((pc - cen).T @ (pc - cen))[1][:, 0]
                for gname, ii in groups.items():
                    rel = y[ii].detach() - cen
                    lat = rel - (rel @ nrm)[:, None] * nrm
                    e_r = lat / lat.norm(dim=1, keepdim=True).clamp_min(1e-6)
                    gi = g[ii]
                    out.setdefault(nme, {}).setdefault(gname, {})[k_] = {
                        "inward": float((gi * e_r).sum()),
                        "axial": float((gi @ nrm).sum()),
                        "abs": float(gi.norm(dim=1).sum()),
                    }
        areas = {}
        for nme, groups in sets.items():
            pc = y[groups["cap_rim"]].detach()
            ev = torch.linalg.eigvalsh((pc - pc.mean(0)).T @ (pc - pc.mean(0)) / len(pc))
            areas[nme] = float(2.0 * np.pi * torch.sqrt(ev[2] * ev[1]))
        path_ = cfg.diag_path.replace(".json", f"_L{diag_state['level']}.json")
        with open(path_, "w") as fh:
            _json.dump(
                {"level": diag_state["level"], "weights": w, "forces": out, "cap_area_mm2": areas},
                fh,
                indent=1,
            )

    def run_stage(name, params, n_iter, lr, flow, sdfs, w_shape, smooth_levels=(), lr_scales=None):
        nonlocal rejected
        started = time.perf_counter()
        rejected_before = rejected
        stage = {"stage": name, "iterations": n_iter, "first_rejection": None}
        scales = lr_scales or [1.0] * len(params)
        opt = torch.optim.Adam(
            [{"params": [p], "lr": lr * sc} for p, sc in zip(params, scales, strict=True)]
        )
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=n_iter, eta_min=0.0)
        last_ok = [p.detach().clone() for p in params]
        stage_flow = vf.stage_flow(Y0, cfg.flow_steps, smooth_levels) if flow else None
        stage_data = stage_data_loss(sdfs)
        for it in range(n_iter):
            opt.zero_grad(set_to_none=True)
            y = deform(False)
            smooth = ()
            if stage_flow is not None:
                y, smooth = stage_flow(y)
            loss, terms, j = evaluate(y, stage_data, w_shape)
            for penalty in smooth:
                loss = loss + cfg.w_smooth * penalty
            jmin = float(j.detach().min())
            at_diag = cfg.diag_path and flow and it == 8
            at_diag = at_diag and cfg.diag_level in (-1, diag_state["level"])
            if at_diag and diag_state["level"] not in diag_state["done"]:
                diag_state["done"].add(diag_state["level"])
                _write_diag(y, terms, w_shape)
            if (jmin <= 1e-3 or not torch.isfinite(loss)) and it > 0:
                if stage["first_rejection"] is None:
                    detail = {"iteration": it, "reason": "nonfinite_loss"}
                    if jmin <= 1e-3:
                        cell = int(j.detach().argmin())
                        detail.update(
                            reason="jacobian", min_j=jmin, cell=cell, label=int(tpl.labels[cell])
                        )
                    stage["first_rejection"] = detail
                    log(f"{name} first rejection {detail}")
                # reject: restore, halve the step size, repeat
                with torch.no_grad():
                    for p, q in zip(params, last_ok, strict=True):
                        p.copy_(q)
                rejected += 1
                for g in opt.param_groups:
                    g["lr"] = g["lr"] * 0.5
                opt.state.clear()
                continue
            last_ok = [p.detach().clone() for p in params]
            loss.backward()
            opt.step()
            sched.step()
            if cfg.diag_path and end_sets and (it % 25 == 0 or it == n_iter - 1):
                with torch.no_grad():
                    ar = {}
                    for nme_, (cap_, _r) in end_sets.items():
                        pc_ = y[idx(cap_)]
                        ev_ = torch.linalg.eigvalsh(
                            (pc_ - pc_.mean(0)).T @ (pc_ - pc_.mean(0)) / len(pc_)
                        )
                        ar[nme_] = float(2.0 * np.pi * torch.sqrt(ev_[2] * ev_[1]))
                log("  caps " + " ".join(f"{k} {v:.0f}" for k, v in ar.items()))
            if it % 25 == 0 or it == n_iter - 1:
                rec = {"stage": name, "iter": it, "loss": float(loss.detach()), "min_j": jmin}
                rec.update(
                    {
                        k: float(v.detach()) if torch.is_tensor(v) else float(v)
                        for k, v in terms.items()
                    }
                )
                history.append(rec)
                if it == 0:
                    stage.update(start_loss=rec["loss"], start_vessel_costs=_vessel_costs(rec, cfg))
                log(
                    f"{name} {it:4d} loss {rec['loss']:8.4f} minJ {jmin:6.3f} "
                    + " ".join(
                        f"{k} {rec[k]:.3f}"
                        for k in terms
                        if k.startswith(
                            ("fwd", "shape", "plane", "thick", "root", "annulus", "vol_", "tib")
                        )
                        and k != "shape4"
                    )
                )
        with torch.no_grad():
            _, j_end = cell_jacobians(deform(flow), cells, dm_inv)
            final_j = float(j_end.min())
            if final_j <= 1e-3:
                for p, q in zip(params, last_ok, strict=True):
                    p.copy_(q)

        stage.update(
            rejected_steps=rejected - rejected_before,
            last_trial_min_j=final_j,
            last_step_reverted=final_j <= 1e-3,
            seconds=time.perf_counter() - started,
        )
        stages.append(stage)

    # stage 0: affine
    sdfs = build_sdfs(cfg.sdf_sigma_mm[0])
    run_stage(
        "affine",
        [A, b],
        cfg.iters_affine,
        0.5,
        False,
        sdfs,
        cfg.w_shape[0] * 3.0,
        lr_scales=[0.004, 1.0],
    )
    # velocity levels
    for k, (n_iter, lr, ws, sg) in enumerate(
        zip(cfg.iters_level, cfg.lr_level, cfg.w_shape, cfg.sdf_sigma_mm, strict=True)
    ):
        sdfs = build_sdfs(sg)
        for kk in range(len(vf.params)):
            vf.params[kk].requires_grad_(kk == k)
        vf.active[k] = True
        tube_on[0] = bool(tube_t) and k >= cfg.tube_from_level
        tube_length_on[0] = k >= cfg.tube_length_from_level
        ring_on[0] = k >= cfg.ring_from_level
        wall_on[0] = k >= cfg.wall_clearance_from_level
        barrier_on[0] = cfg.end_from_level <= k + 1
        diag_state["level"] = k
        run_stage(
            f"level{k}_{cfg.levels_mm[k]:g}mm",
            [vf.params[k]],
            n_iter,
            lr,
            True,
            sdfs,
            ws,
            smooth_levels=(k,),
        )
        if cfg.stop_after == f"level{k}":
            break
    # local fine level over the aortic root
    if root_idx is not None and cfg.root_level_mm > 0 and not cfg.stop_after:
        kr = len(cfg.levels_mm)
        sdfs = build_sdfs(cfg.sdf_sigma_mm[-1])
        for kk in range(len(vf.params)):
            vf.params[kk].requires_grad_(kk == kr)
        vf.active[kr] = True
        run_stage(
            f"root_{cfg.root_level_mm:g}mm",
            [vf.params[kr]],
            cfg.iters_root,
            cfg.lr_root,
            True,
            sdfs,
            cfg.w_shape[-1],
            smooth_levels=(kr,),
        )
    # final polish: all levels, finest SDF
    if cfg.stop_after:
        return _finish(deform, cells, dm_inv, c0, init, cfg, history, rejected, t_start, stages)
    sdfs = build_sdfs(cfg.polish_sigma_mm)
    for kk in range(len(vf.params)):
        vf.params[kk].requires_grad_(True)
    run_stage(
        "polish",
        [*vf.params, A, b],
        100,
        0.05,
        True,
        sdfs,
        cfg.w_shape[-1],
        lr_scales=[1.0] * len(vf.params) + [0.004, 1.0],
    )

    if wall_clear:
        with torch.no_grad():
            init["wall_clearance"] = {
                f"{pc_.pair[0]}/{pc_.pair[1]}": pc_.report(deform(True)) for pc_ in wall_clear
            }
    return _finish(deform, cells, dm_inv, c0, init, cfg, history, rejected, t_start, stages)


def _finish(deform, cells, dm_inv, c0, init, cfg, history, rejected, t_start, stages):
    with torch.no_grad():
        y = deform(True)
        _f, j = cell_jacobians(y, cells, dm_inv)
        nodes = y.double().cpu().numpy() + c0
    return FitResult(
        nodes_mm=nodes,
        history=history,
        init=init,
        config=cfg.as_dict(),
        seconds=time.time() - t_start,
        min_j=float(j.min()),
        inverted=int((j <= 0).sum()),
        rejected_steps=rejected,
        stages=stages,
    )
