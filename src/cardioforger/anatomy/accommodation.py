"""Accommodation warp: a smooth fold-free map of the patient's mediastinum onto a simulated heart.

The simulated heart is not the patient's heart, so no rigid placement makes the CT vessels meet
its openings. This module builds one diffeomorphism ``Phi`` of chest space (CT frame, mm) for one
placed heart: ``Phi`` carries every point of the patient's anatomy to the place it has in the model
and ``Psi = Phi^-1`` answers, for a point of the model, where its tissue comes from in the CT.
Both are stored on one lattice (about 2 mm, a box around the heart) as displacements that vanish
at the box faces; outside the box the map is the identity.

Construction (``build``): the composition of many small smooth steps, as in
``pericardial_transport``. Each step is a content displacement ``d`` (the regularized velocity:
Gaussian smoothing of the raw forces, then multiplied by a smooth rigidity mask and a taper, with a
largest norm well below the smoothing length), so ``id + d`` is a diffeomorphism and so is the
composition. Forward and inverse are updated together without optimization: ``Phi' = (id + d) o
Phi`` samples ``d`` at ``Phi(p)``; ``Psi' = Psi o (id + d)^-1`` with ``(id + d)^-1`` by fixed point
(a contraction because the step is small).

The raw forces of a step, evaluated on the model lattice where the patient content currently lies
(``Psi(x)`` is looked up in the patient's fields):

* shape: per matched pair, the demons force ``(T - S) grad T`` of the warped patient signed distance
  ``T = SDF_patient(Psi(x))`` towards the simulated one ``S`` (band weighted, capped);
* landmarks: the images ``Phi(p_i)`` of patient points are pulled onto their targets ``q_i`` by a
  Gaussian extension of the residuals (ostium centers and rings, centerline stations, tube
  directions as pairs of points along the tube);
* non-penetration: where the warped protected content (vessels, airway, oesophagus, ...) lies
  within a margin of the heart's swept volume it is pushed along the outward gradient, except in
  the declared openings (the stub lumens).

Rigidity: the step is multiplied by a smooth mask that is zero at rigid tissue. Taper: zero beyond
the decay distance from the heart. Because the mask and taper multiply the *step*, ``Phi`` is
still a composition of diffeomorphisms.

Audit limits (hard): minimum Jacobian determinant of ``Phi`` above 0.2 and largest principal
stretch below 3. ``Accommodation.audit`` records them; nothing hides a fold.

Consumers: ``AccommodatedVesselLayer`` (the ``VesselLayer`` interface, through ``Psi`` with
the level-set distance divided by the local gradient norm so that wall thickness keeps its value in
mm), ``AccommodatedChest`` (the ``ChestField`` classification of the yielding classes through
``Psi``), ``Accommodation.warp_graph`` (node positions pushed forward, radius by the local
in-section stretch) and ``FrameField`` (the per-frame second field).
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F

from cardioforger.anatomy.device_constants import device_constant
from cardioforger.anatomy.heart_motion import _blur, _gaussian_kernel

VERSION = "accommodation-v1"
BIG = 1.0e8


# ------------------------------------------------------------------------------ settings
@dataclass(frozen=True)
class AccommodationSettings:
    """Weights and numerics of one static map (every value is part of the record)."""

    spacing_mm: float = 3.0
    margin_mm: float = 44.0  # lattice box beyond the union of the two hearts
    steps: int = 40  # largest number of composed steps
    step_mm: float = 0.8  # largest displacement of one step (well below the smoothing length)
    smoothing_mm: float = 8.0  # Gaussian sigma of the regularized step
    inverse_iterations: int = 10
    band_mm: float = 14.0  # structure force weight exp(-(min|T|,|S| / band)^2)
    structure_cap_mm: float = 8.0
    force_cap_mm: float = 8.0  # smoothed force at which a step is the largest (step_mm)
    landmark_sigma_mm: float = 8.0
    landmark_regulariser: float = 1.0
    landmark_gain: float = 1.0
    shape_weight: float = 0.5
    landmark_weight: float = 3.0
    collision_weight: float = 1.5
    collision_margin_mm: float = 1.0
    opening_margin_mm: float = 1.5
    rigid_margin_mm: float = 1.5  # the map is exactly the identity up to this far from rigid tissue
    rigid_ramp_mm: float = 4.0  # ... and the step is full this much farther out (yielding side)
    taper_inner_mm: float = 8.0  # full strength up to this distance from the heart
    taper_outer_mm: float = 36.0  # zero from this distance
    stop_mm: float = 0.02  # stop when the largest raw force falls below this
    min_jacobian: float = 0.2  # audit limits (hard)
    max_stretch: float = 3.0
    hidden_min_jacobian: float = 0.05  # inside the swept heart the patient's tissue is not seen
    hidden_max_stretch: float = 6.0
    guard_smoothing_mm: float = 6.0
    guard_passes: int = 4
    brake_full: float = 0.9  # a step is cut back where it would use more of the limits

    def __post_init__(self):
        values = asdict(self)
        if not all(math.isfinite(v) for v in values.values()):
            raise ValueError("Finite accommodation settings required")
        if not 0.5 <= self.spacing_mm <= 8.0:
            raise ValueError("Accommodation lattice spacing 0.5-8 mm")
        if self.step_mm > 0.25 * self.smoothing_mm or self.smoothing_mm < self.spacing_mm:
            raise ValueError("Each step must stay well below the smoothing length")
        if self.taper_outer_mm <= self.taper_inner_mm or self.steps < 1:
            raise ValueError("Inconsistent taper or step count")

    def to_dict(self):
        return asdict(self)


# --------------------------------------------------------------------------- lattice and fields
@dataclass(frozen=True)
class Lattice:
    """Regular node lattice: node (i, j, k) lies at ``origin + spacing * (i, j, k)`` (mm)."""

    origin: tuple
    spacing: float
    shape: tuple

    @classmethod
    def around(cls, low, high, spacing, margin):
        low = np.asarray(low, np.float64) - margin
        high = np.asarray(high, np.float64) + margin
        shape = tuple(int(n) for n in np.ceil((high - low) / spacing) + 1)
        return cls(tuple(float(v) for v in low), float(spacing), shape)

    @property
    def count(self):
        return math.prod(self.shape)

    @property
    def high(self):
        return np.asarray(self.origin) + (np.asarray(self.shape) - 1) * self.spacing

    def nodes(self, device):
        idx = [torch.arange(n, device=device, dtype=torch.float64) for n in self.shape]
        g = torch.stack(torch.meshgrid(*idx, indexing="ij"), -1)
        o = torch.as_tensor(self.origin, device=device, dtype=torch.float64)
        return (o + g * self.spacing).float()

    def grid(self, points):
        """``grid_sample`` coordinates (1, 1, 1, N, 3), (z, y, x) order, of points (N, 3)."""
        o = device_constant(self, "origin", self.origin, points.device, torch.float64)
        n = device_constant(self, "shape", self.shape, points.device, torch.float64)
        q = (points.double() - o) / self.spacing
        return (2 * q / (n - 1) - 1)[:, [2, 1, 0]].float().reshape(1, 1, 1, -1, 3)

    def sample(self, values, points, padding="zeros"):
        """Trilinear sample of ``values`` (C, nx, ny, nz) at points (N, 3): (N, C) float32."""
        out = F.grid_sample(
            values[None],
            self.grid(points),
            mode="bilinear",
            padding_mode=padding,
            align_corners=True,
        )
        return out.reshape(values.shape[0], -1).T


class GridField:
    """A scalar field (an SDF, mm) on its own regular grid, sampled trilinearly at any point.

    Outside the grid the nearest border value plus the distance to the box is returned (a
    conservative extension of a signed distance)."""

    def __init__(self, values, origin, spacing, device="cuda:0"):
        v = torch.as_tensor(values, device=device, dtype=torch.float32)
        if v.ndim != 3:
            raise ValueError("A grid field is a scalar volume")
        self.values = v.contiguous()
        self.origin = tuple(float(x) for x in np.asarray(origin, np.float64))
        self.spacing = float(spacing)
        self.device = torch.device(device)
        self.lattice = Lattice(self.origin, self.spacing, tuple(v.shape))

    def sample(self, points):
        pts = torch.as_tensor(points, device=self.device)
        if (
            getattr(self, "_bounds", None) is None
        ):  # made once: sampling may run inside a CUDA graph
            self._bounds = (
                torch.as_tensor(self.origin, device=self.device, dtype=torch.float32),
                torch.as_tensor(self.lattice.high, device=self.device, dtype=torch.float32),
            )
        lo, hi = self._bounds
        clamped = torch.minimum(torch.maximum(pts.float(), lo), hi)
        value = self.lattice.sample(self.values[None], clamped, "border")[:, 0]
        return value + (pts.float() - clamped).norm(dim=-1)


def _edt_axis(f2, h, chunk_elements=1 << 26):
    n = f2.shape[-1]
    idx = torch.arange(n, device=f2.device, dtype=torch.float32) * h
    d2 = (idx[:, None] - idx[None, :]) ** 2
    flat = f2.reshape(-1, n)
    out = torch.empty_like(flat)
    lines = max(1, chunk_elements // (n * n))
    for s in range(0, len(flat), lines):
        out[s : s + lines] = (flat[s : s + lines, None, :] + d2[None]).amin(-1)
    return out.reshape(f2.shape)


def squared_distance_to(mask, h):
    """Squared distance (mm^2) from every voxel center to the nearest ``True`` voxel center."""
    f = torch.where(mask, 0.0, BIG).float()
    for axis in range(3):
        f = _edt_axis(f.movedim(axis, -1).contiguous(), h).movedim(-1, axis)
    return f


def signed_distance(mask, h, smooth=0.7):
    """Signed distance (mm, negative inside) of a boolean volume on a grid of spacing ``h``.

    The boundary lies half a voxel from the centers, the staircase is removed by a Gaussian of
    ``smooth`` voxels. Volumes without a ``True`` or ``False`` voxel give a large constant."""
    mask = mask.bool()
    if not bool(mask.any()):
        return torch.full(mask.shape, 1e3, device=mask.device)
    if bool(mask.all()):
        return torch.full(mask.shape, -1e3, device=mask.device)
    outside = squared_distance_to(mask, h).sqrt() - 0.5 * h
    inside = squared_distance_to(~mask, h).sqrt() - 0.5 * h
    sdf = torch.where(mask, -inside, outside)
    if smooth > 0:
        kernel = _gaussian_kernel(smooth, device=sdf.device, dtype=torch.float32)
        sdf = _blur(sdf[None], kernel)[0] / _blur(torch.ones_like(sdf)[None], kernel)[0]
    return sdf


def smoothstep(x):
    x = x.clamp(0.0, 1.0)
    return x * x * (3 - 2 * x)


def gradient(volume, h):
    """Central-difference gradient of a (nx, ny, nz) volume: (3, nx, ny, nz) per mm."""
    return torch.stack(torch.gradient(volume, spacing=h, dim=(0, 1, 2)))


def displacement_jacobian(disp, h):
    """``I + grad D`` of a (3, nx, ny, nz) displacement: (3, 3, nx, ny, nz), ``J[i,j]=dx_i/dp_j``"""
    rows = [torch.stack(torch.gradient(disp[i], spacing=h, dim=(0, 1, 2))) for i in range(3)]
    jac = torch.stack(rows)
    return jac + torch.eye(3, device=disp.device).reshape(3, 3, 1, 1, 1)


def determinant(j):
    return (
        j[0, 0] * (j[1, 1] * j[2, 2] - j[1, 2] * j[2, 1])
        - j[0, 1] * (j[1, 0] * j[2, 2] - j[1, 2] * j[2, 0])
        + j[0, 2] * (j[1, 0] * j[2, 1] - j[1, 1] * j[2, 0])
    )


def principal_stretches(j):
    """Smallest and largest singular value of a (3, 3, ...) Jacobian field (closed form of the
    eigenvalues of the symmetric ``J^T J``, in float64)."""
    a = j.double().reshape(3, 3, -1).permute(2, 0, 1)
    m = a.transpose(1, 2) @ a
    q = (m[:, 0, 0] + m[:, 1, 1] + m[:, 2, 2]) / 3
    p2 = (
        (m[:, 0, 0] - q) ** 2
        + (m[:, 1, 1] - q) ** 2
        + (m[:, 2, 2] - q) ** 2
        + 2 * (m[:, 0, 1] ** 2 + m[:, 0, 2] ** 2 + m[:, 1, 2] ** 2)
    )
    p = (p2 / 6).sqrt().clamp_min(1e-30)
    b = (m - q[:, None, None] * torch.eye(3, device=j.device, dtype=m.dtype)) / p[:, None, None]
    r = (determinant(b.permute(1, 2, 0)) / 2).clamp(-1, 1)
    phi = torch.acos(r) / 3
    e1 = q + 2 * p * torch.cos(phi)
    e3 = q + 2 * p * torch.cos(phi + 2 * math.pi / 3)
    iso = p2 < 1e-24
    e1, e3 = torch.where(iso, q, e1), torch.where(iso, q, e3)
    shape = j.shape[2:]
    return e3.clamp_min(0).sqrt().float().reshape(shape), e1.clamp_min(0).sqrt().float().reshape(
        shape
    )


# ---------------------------------------------------------------------------------- the problem
@dataclass
class Landmarks:
    """Patient points ``p`` that must land on ``q`` (CT frame, mm), with weights and names."""

    p: np.ndarray
    q: np.ndarray
    weight: np.ndarray
    group: list

    @classmethod
    def empty(cls):
        return cls(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros(0), [])

    def __len__(self):
        return len(self.p)

    def extend(self, p, q, weight, group):
        p, q = np.atleast_2d(np.asarray(p, float)), np.atleast_2d(np.asarray(q, float))
        w = np.broadcast_to(np.asarray(weight, float), (len(p),))
        return Landmarks(
            np.concatenate([self.p, p]),
            np.concatenate([self.q, q]),
            np.concatenate([self.weight, w]),
            self.group + [group] * len(p),
        )


@dataclass
class Problem:
    """Everything one static map needs, on any grids (they are resampled onto the lattice).

    ``patient`` and ``target`` map structure names to ``GridField`` signed distances (negative
    inside) in the patient's CT frame and in the model frame; ``pairs`` lists (patient name,
    target name, weight). ``protected``: patient SDF of the content that must stay out of the
    heart (vessels, airway, oesophagus); ``obstacle``: SDF (positive outside) of the swept
    volume of the simulated heart; ``openings``: SDF (negative inside) of the stub lumens where the
    protected content may enter; ``rigid``: distance (mm) from rigid tissue (0 on it);
    ``heart_distance``: distance (mm) from the heart for the taper."""

    lattice: Lattice
    patient: dict
    target: dict
    pairs: list
    landmarks: Landmarks
    protected: GridField | None = None
    obstacle: GridField | None = None
    openings: GridField | None = None
    rigid: GridField | None = None
    heart_distance: GridField | None = None


def _worst_and_p99(values):
    values = values.detach().cpu().numpy()
    return float(values.max()), float(np.percentile(values, 99))


# ---------------------------------------------------------------------------------- the map
class Accommodation:
    """The diffeomorphism ``Phi`` (patient -> model) with its inverse, on one lattice."""

    def __init__(self, lattice, forward, inverse, settings, audit=None, device="cuda:0"):
        for name, field_ in (("forward", forward), ("inverse", inverse)):
            if not bool(torch.isfinite(field_).all()):  # NaN passes every limit comparison
                raise ValueError(f"The accommodation {name} displacement field is non-finite")
        self.lattice = lattice
        self.forward_field = forward  # (3, nx, ny, nz): Phi(p) = p + F(p)
        self.inverse_field = inverse  # (3, nx, ny, nz): Psi(x) = x + B(x)
        self.settings = settings
        self.audit = audit or {}
        self.device = torch.device(device)
        self.visible_cells = None

    # ------------------------------------------------------------------ point maps
    def forward(self, points):
        """Model position of patient points (N, 3) float32 (identity outside the box)."""
        p = torch.as_tensor(points, device=self.device, dtype=torch.float32).reshape(-1, 3)
        return p + self.lattice.sample(self.forward_field, p)

    def inverse(self, points):
        """Patient position of the tissue found at model points (N, 3): ``Psi``."""
        x = torch.as_tensor(points, device=self.device, dtype=torch.float32).reshape(-1, 3)
        return x + self.lattice.sample(self.inverse_field, x)

    def forward_jacobian(self, points, step_mm=0.5):
        p = torch.as_tensor(points, device=self.device, dtype=torch.float32).reshape(-1, 3)
        cols = []
        for a in range(3):
            e = torch.zeros(3, device=self.device)
            e[a] = step_mm
            cols.append((self.forward(p + e) - self.forward(p - e)) / (2 * step_mm))
        return torch.stack(cols, -1)

    # --------------------------------------------------------------------------- audits
    def regularity(self, region=None):
        """Jacobian determinant and principal stretches of ``Phi`` and ``Psi`` on the lattice.

        ``region``: optional boolean (nx, ny, nz) restricting the statistics (default: the cells
        where the map is not the identity)."""
        h = self.lattice.spacing
        out = {}
        moving = (self.forward_field.abs().amax(0) > 1e-4) | (
            self.inverse_field.abs().amax(0) > 1e-4
        )
        moving = region if region is not None else moving
        idx = torch.nonzero(moving)
        sel = (idx[:, 0], idx[:, 1], idx[:, 2])
        for name, field_ in (("phi", self.forward_field), ("psi", self.inverse_field)):
            j = displacement_jacobian(field_, h)
            if not len(idx):
                out[name] = {"cells": 0}
                continue
            det = determinant(j)[sel]
            lo, hi = principal_stretches(j[(slice(None), slice(None), *sel)][..., None, None])
            out[name] = {
                "min_determinant": float(det.min()),
                "max_determinant": float(det.max()),
                "max_principal_stretch": float(hi.max()),
                "min_principal_stretch": float(lo.min()),
                "cells": len(idx),
                "folded_cells": int((det <= 0).sum()),
            }
        out["max_displacement_mm"] = float(self.forward_field.norm(dim=0).max())
        if self.visible_cells is not None:  # the hard limits apply to the rendered tissue
            vis = self.visible_cells
            j = displacement_jacobian(self.forward_field, h)
            det = determinant(j)
            idx = torch.nonzero(vis & moving)
            sel = (idx[:, 0], idx[:, 1], idx[:, 2])
            if len(idx):
                _, hi = principal_stretches(j[(slice(None), slice(None), *sel)][..., None, None])
                out["visible"] = {
                    "min_determinant": float(det[sel].min()),
                    "max_principal_stretch": float(hi.max()),
                    "cells": len(idx),
                    "folded_cells": int((det[sel] <= 0).sum()),
                }
            else:  # no rendered tissue moves: nothing to measure (as for phi and psi above)
                out["visible"] = {"cells": 0}
        return out

    def round_trip(self, points):
        """``|Phi(Psi(x)) - x|`` (mm) at model points; the forward/inverse consistency."""
        x = torch.as_tensor(points, device=self.device, dtype=torch.float32).reshape(-1, 3)
        return (self.forward(self.inverse(x)) - x).norm(dim=1)

    def limit_flags(self):
        """Named flags of the stated limits and the round trip, with the measured values.

        Nothing is refused: the fit record carries these so that a cohort table shows them. The
        hard limits apply to the rendered (``visible``) tissue; a measure that does not exist
        (no visible cells recorded, no moving cell) reads ``None`` (unknown), never a pass.
        ``round_trip_*_mm``: ``|Phi(Psi(x)) - x|`` at the model lattice nodes where the map moves
        and whose patient image lies in a visible cell (the rendered tissue); ``..._all_moving_*``
        the same over every moving node, the swept heart included."""
        s = self.settings
        visible = (self.audit.get("regularity") or {}).get("visible") or {}
        det, stretch = visible.get("min_determinant"), visible.get("max_principal_stretch")
        moving = self.inverse_field.abs().amax(0) > 1e-4
        worst = p99 = worst_all = p99_all = None
        if bool(moving.any()):
            with torch.no_grad():
                nodes = self.lattice.nodes(self.device)[moving]
                trip = self.round_trip(nodes)
                worst_all, p99_all = _worst_and_p99(trip)
                if self.visible_cells is not None:
                    seen = self.lattice.sample(
                        self.visible_cells[None].float(), self.inverse(nodes)
                    )
                    shown = trip[seen[:, 0] > 0.5]
                    if len(shown):
                        worst, p99 = _worst_and_p99(shown)
        return {
            "min_jacobian_limit": s.min_jacobian,
            "max_stretch_limit": s.max_stretch,
            "visible_min_determinant": det,
            "visible_max_principal_stretch": stretch,
            "jacobian_below_limit": None if det is None else bool(det < s.min_jacobian),
            "stretch_above_limit": None if stretch is None else bool(stretch > s.max_stretch),
            "round_trip_worst_mm": worst,
            "round_trip_p99_mm": p99,
            "round_trip_all_moving_worst_mm": worst_all,
            "round_trip_all_moving_p99_mm": p99_all,
        }

    def box(self):
        return np.asarray(self.lattice.origin), self.lattice.high

    # ----------------------------------------------------------------------------- graph
    def warp_graph(self, graph):
        """The vessel graph with node positions pushed forward and radii scaled by the local
        in-section stretch (the square root of the area scale of the plane normal to the vessel)."""
        from cardioforger.anatomy.vessel_layer import reference_tangents

        pos = torch.as_tensor(np.array(graph.position_mm), device=self.device, dtype=torch.float32)
        tangent = torch.as_tensor(
            reference_tangents(graph), device=self.device, dtype=torch.float32
        )
        j = self.forward_jacobian(pos)  # (N, 3, 3), J[:, i, j] = dx_i / dp_j
        det = torch.linalg.det(j)
        along = (j @ tangent[..., None])[..., 0].norm(dim=1)  # stretch along the vessel
        area = det / along.clamp_min(1e-6)  # stretch of the section area
        scale = area.clamp_min(1e-6).sqrt()
        return graph.replace(
            position_mm=(pos + self.lattice.sample(self.forward_field, pos))
            .cpu()
            .numpy()
            .astype(np.float32),
            radius_mm=(torch.as_tensor(np.array(graph.radius_mm), device=self.device) * scale)
            .cpu()
            .numpy()
            .astype(np.float32),
        )

    def metadata(self):
        return {
            "version": VERSION,
            "settings": self.settings.to_dict(),
            "lattice": {
                "origin_mm": list(self.lattice.origin),
                "spacing_mm": self.lattice.spacing,
                "shape": list(self.lattice.shape),
            },
            "audit": dict(self.audit),
        }


# --------------------------------------------------------------------------------- the builder
class _Builder:
    def __init__(self, problem, settings, device):
        self.s, self.pr, self.device = settings, problem, torch.device(device)
        self.lat = problem.lattice
        lat = self.lat
        self.h = lat.spacing
        self.nodes = lat.nodes(self.device)  # (nx, ny, nz, 3)
        self.flat = self.nodes.reshape(-1, 3)
        shape = lat.shape

        def onto(field_):
            return field_.sample(self.flat).reshape(shape)

        self.patient = torch.stack([onto(problem.patient[n]) for n in self._patient_names()])
        self.target = torch.stack([onto(problem.target[n]) for n in self._target_names()])
        self.pair_weights = torch.as_tensor(
            [w for _, _, w in problem.pairs], device=self.device, dtype=torch.float32
        )
        self.protected = None if problem.protected is None else onto(problem.protected)
        self.obstacle = None if problem.obstacle is None else onto(problem.obstacle)
        self.opening = (
            None
            if problem.openings is None
            else smoothstep(
                (settings.opening_margin_mm - onto(problem.openings)) / settings.opening_margin_mm
            )
        )
        s = settings
        mask = torch.ones(shape, device=self.device)
        self.frozen = torch.zeros(shape, dtype=torch.bool, device=self.device)
        if problem.rigid is not None:
            rigid = onto(problem.rigid)
            mask = smoothstep((rigid - s.rigid_margin_mm) / s.rigid_ramp_mm)
            self.frozen = rigid <= s.rigid_margin_mm
        taper = torch.ones(shape, device=self.device)
        if problem.heart_distance is not None:
            d = onto(problem.heart_distance)
            taper = smoothstep((s.taper_outer_mm - d) / (s.taper_outer_mm - s.taper_inner_mm))
        edge = torch.ones(shape, device=self.device)
        for axis, n in enumerate(shape):  # the step vanishes on the box faces
            ramp = torch.minimum(torch.arange(n), n - 1 - torch.arange(n)).to(self.device)
            ramp = smoothstep(ramp.float() / 3.0)
            edge = edge * ramp.reshape([-1 if a == axis else 1 for a in range(3)])
        self.gate = (mask * taper * edge)[None]
        self.kernel = _gaussian_kernel(
            s.smoothing_mm / self.h, device=self.device, dtype=torch.float32
        )
        lm = problem.landmarks
        self.lm_p = torch.as_tensor(lm.p, device=self.device, dtype=torch.float32)
        self.lm_q = torch.as_tensor(lm.q, device=self.device, dtype=torch.float32)
        self.lm_w = torch.as_tensor(lm.weight, device=self.device, dtype=torch.float32)
        self.forward = torch.zeros((3, *shape), device=self.device)
        self.inverse = torch.zeros((3, *shape), device=self.device)

    def _patient_names(self):
        return list(dict.fromkeys(a for a, _, _ in self.pr.pairs))

    def _target_names(self):
        return list(dict.fromkeys(b for _, b, _ in self.pr.pairs))

    # ------------------------------------------------------------------------- forces
    def _structure_force(self, psi):
        """Demons force of every pair on the lattice: (3, nx, ny, nz) and its weight."""
        s, shape = self.s, self.lat.shape
        names_p, names_t = self._patient_names(), self._target_names()
        sampled = self.lat.sample(self.patient, psi)  # (N, P)
        num = torch.zeros((3, *shape), device=self.device)
        den = torch.zeros(shape, device=self.device)
        for k, (a, b, _) in enumerate(self.pr.pairs):
            t = sampled[:, names_p.index(a)].reshape(shape)
            tgt = self.target[names_t.index(b)]
            band = smoothstep(
                1.6 - torch.maximum(t.abs(), tgt.abs()) / s.band_mm
            )  # both surfaces near
            diff = (t - tgt).clamp(-s.structure_cap_mm, s.structure_cap_mm)
            n = gradient(t, self.h)
            n = n / n.norm(dim=0, keepdim=True).clamp_min(1e-3)
            w = band * self.pair_weights[k]
            num += w * diff * n
            den += w
        return num / den.clamp_min(1.0)

    def _landmark_force(self):
        """Gaussian extension of the residuals of the images of the landmarks."""
        s, shape = self.s, self.lat.shape
        if not len(self.lm_p):
            return torch.zeros((3, *shape), device=self.device), 0.0, 0.0
        image = self.lm_p + self.lat.sample(self.forward, self.lm_p)
        resid = self.lm_q - image
        inv2 = 1.0 / (2 * s.landmark_sigma_mm**2)
        num = torch.zeros((len(self.flat), 3), device=self.device)
        den = torch.zeros(len(self.flat), device=self.device)
        for a in range(0, len(self.flat), 1 << 19):
            x = self.flat[a : a + (1 << 19)]
            g = torch.exp(-((x[:, None, :] - image[None]) ** 2).sum(-1) * inv2) * self.lm_w
            den[a : a + len(x)] = g.sum(1)
            num[a : a + len(x)] = g @ resid
        force = num / (den + s.landmark_regulariser)[:, None]
        norm = resid.norm(dim=1)
        return force.T.reshape(3, *shape), float(norm.max()), float(norm.mean())

    def _collision_force(self, psi):
        """Push warped protected content out of the swept heart volume (except at openings)."""
        s, shape = self.s, self.lat.shape
        if self.protected is None or self.obstacle is None:
            return torch.zeros((3, *shape), device=self.device), 0.0
        content = self.lat.sample(self.protected[None], psi)[:, 0].reshape(shape)
        inside = smoothstep(-content / 2.0 + 0.5)  # patient content (and a 1 mm rim)
        violation = (s.collision_margin_mm - self.obstacle).clamp_min(0.0)
        n = gradient(self.obstacle, self.h)
        n = n / n.norm(dim=0, keepdim=True).clamp_min(1e-3)
        weight = inside
        if self.opening is not None:
            weight = weight * (1 - self.opening)
        force, peak = weight * violation * n, float((weight * violation).max())
        return force, peak

    # --------------------------------------------------------------------------- step
    def step(self):
        s = self.s
        psi = (self.flat + self.inverse.reshape(3, -1).T).contiguous()
        f_shape = self._structure_force(psi)
        f_lm, lm_max, lm_mean = self._landmark_force()
        f_col, col_max = self._collision_force(psi)
        raw = (
            s.shape_weight * f_shape
            + s.landmark_weight * s.landmark_gain * f_lm
            + s.collision_weight * f_col
        )
        d = _blur(raw, self.kernel) * self.gate
        # a force of ``force_cap_mm`` moves content ``step_mm`` per step; weaker forces move it
        # proportionally less, so every constraint converges at the same relative rate
        norm = d.norm(dim=0, keepdim=True).clamp_min(1e-9)
        d = d * (s.step_mm / s.force_cap_mm) * (norm.clamp(max=s.force_cap_mm) / norm)
        peak = float(d.norm(dim=0).max())
        d = d * self._guard(d, psi)
        self._compose(d)
        return {
            "raw_max_mm": float(raw.norm(dim=0).max()),
            "step_max_mm": min(peak, s.step_mm),
            "landmark_max_mm": lm_max,
            "landmark_mean_mm": lm_mean,
            "collision_max_mm": col_max,
            **getattr(self, "guard_info", {}),
        }

    def visible(self):
        """Patient cells (nx, ny, nz) whose image lies outside the swept volume of the simulated
        heart: the tissue that is rendered. Inside it the native heart has priority, so the limits
        are relaxed there (they still keep the map invertible)."""
        if self.obstacle is None:
            return torch.ones(self.lat.shape, dtype=torch.bool, device=self.device)
        image = (self.flat + self.forward.reshape(3, -1).T).contiguous()
        value = self.lat.sample(self.obstacle[None], image, "border")[:, 0]
        return (value > -self.s.collision_margin_mm).reshape(self.lat.shape)

    def _use(self, jac, visible):
        """Share of the limits used by every cell of a Jacobian field: the larger of
        ``max stretch / limit`` and ``limit / determinant`` (the limits of ``visible`` cells are
        the hard ones, the others the relaxed ones); and the largest stretch of visible cells."""
        s = self.s
        det = determinant(jac)
        lim_det = torch.where(visible, s.min_jacobian, s.hidden_min_jacobian)
        use = lim_det / det.clamp_min(1e-6)
        dev = (jac - torch.eye(3, device=self.device).reshape(3, 3, 1, 1, 1)).pow(2).sum((0, 1))
        busy = torch.nonzero(dev > 0.04)
        top = 0.0
        if len(busy):
            sel = (busy[:, 0], busy[:, 1], busy[:, 2])
            _, hi = principal_stretches(jac[(slice(None), slice(None), *sel)][..., None, None])
            hi = hi.reshape(-1)
            lim_s = torch.where(visible[sel], s.max_stretch, s.hidden_max_stretch)
            use[sel] = torch.maximum(use[sel], hi / lim_s)
            top = float(hi[visible[sel]].max()) if bool(visible[sel].any()) else 0.0
        return use, float(det[visible].min()) if bool(visible.any()) else 1.0, top

    def _guard(self, d, psi):
        """Damping (nx, ny, nz) of the step ``d`` where it would use up the regularity limits.

        The Jacobian of ``(id + d) o Phi`` is predicted to first order for every cell of the
        patient lattice; where the predicted share of the limits passes ``brake_full`` the step
        is cut back to the part that still fits (zero where the map is already there). The cut is
        mapped to the model lattice through ``Psi`` and spread by a Gaussian so that a place that
        cannot give more stops smoothly while the rest of the map goes on; the cut changes the
        step's own gradient, so the prediction is repeated on the cut step. If a cell still
        passes the limits the whole step fades out (never reached when the cut works)."""
        s, shape = self.s, self.lat.shape
        eye = torch.eye(3, device=self.device).reshape(3, 3, 1, 1, 1)
        jac = displacement_jacobian(self.forward, self.h)
        vis = self.visible()
        use, dmin, top = self._use(jac, vis)
        image = (self.flat + self.forward.reshape(3, -1).T).contiguous()
        kernel = _gaussian_kernel(
            s.guard_smoothing_mm / (2 * self.h), device=self.device, dtype=torch.float32
        )
        factor = torch.ones(shape, device=self.device)
        worst_new = 0.0
        for _ in range(s.guard_passes):
            cut_d = d * factor
            g = self.lat.sample(
                (displacement_jacobian(cut_d, self.h) - eye).reshape(9, *shape), image
            )
            new = torch.einsum("ik...,kj...->ij...", g.T.reshape(3, 3, *shape) + eye, jac)
            use_new, _, _ = self._use(new, vis)
            worst_new = float(use_new.max())
            grow = use_new - use
            cut = torch.where(
                (use_new > s.brake_full) & (grow > 0),
                ((s.brake_full - use) / grow.clamp_min(1e-9)).clamp(0, 1),
                torch.ones_like(use),
            )
            if float(cut.min()) >= 1:
                break
            at_x = self.lat.sample((1 - cut)[None], psi)[:, 0].reshape(shape)
            radius = max(1, round(s.guard_smoothing_mm / self.h))
            grown = F.max_pool3d(at_x[None, None], 2 * radius + 1, stride=1, padding=radius)[0]
            freeze = _blur(grown, kernel)[0].clamp(0, 1)  # dilated, then smoothed
            factor = factor * (1 - torch.maximum(at_x, freeze))
        self.guard_info = {
            "min_determinant": dmin,
            "max_stretch": top,
            "use": float(use.max()),
            "predicted_use": worst_new,
        }
        brake = 1.0 - float(smoothstep(torch.tensor((worst_new - 0.97) / 0.03)))
        self.guard_info["brake"] = brake
        return brake * factor

    def _compose(self, d):
        """``Phi' = (id + d) o Phi`` and ``Psi' = Psi o (id + d)^-1`` on the lattice."""
        lat, shape = self.lat, self.lat.shape
        p = self.flat
        image = (p + self.forward.reshape(3, -1).T).contiguous()
        self.forward = self.forward + lat.sample(d, image).T.reshape(3, *shape)
        e = torch.zeros_like(p)
        for _ in range(self.s.inverse_iterations):  # e(x) = -d(x + e(x))
            e = -lat.sample(d, (p + e).contiguous())
        moved = (p + e).contiguous()
        b = lat.sample(self.inverse, moved)
        self.inverse = (e + b).T.reshape(3, *shape).contiguous()
        # rigid tissue and its margin stay exactly where they are (the step is zero there; this
        # removes the interpolation noise of the composition)
        self.forward = self.forward.masked_fill(self.frozen[None], 0.0)
        self.inverse = self.inverse.masked_fill(self.frozen[None], 0.0)

    def run(self):
        log, t0 = [], time.perf_counter()
        for k in range(self.s.steps):
            info = self.step()
            info["step"] = k
            log.append(info)
            if info["raw_max_mm"] < self.s.stop_mm or info.get("brake", 1.0) < 0.05:
                break
        torch.cuda.synchronize(self.device)
        return log, time.perf_counter() - t0


def build(problem, settings=None, device="cuda:0"):
    """Static map of one problem: an ``Accommodation`` with its build log and regularity audit."""
    settings = settings or AccommodationSettings()
    builder = _Builder(problem, settings, device)
    log, seconds = builder.run()
    acc = Accommodation(problem.lattice, builder.forward, builder.inverse, settings, device=device)
    acc.visible_cells = builder.visible()
    acc.log = log
    acc.audit = {"build_seconds": seconds, "steps_used": len(log), "regularity": acc.regularity()}
    acc.log = log
    return acc


# ------------------------------------------------------------------------------ consumers
SURFACE_WALL_SYSTEMS = ("pulmonary_vein", "ivc", "svc")
"""Vessel systems whose wall is not a volume: the pulmonary veins and both venae cavae are thin
walled, so their wall is the lumen body's own boundary (no wall shell is painted). The aorta and
the pulmonary artery keep volumetric walls."""
LUMEN_PRIORITY = ("aorta", "pulmonary_artery", "pulmonary_vein", "ivc", "svc")
"""Order in which vessel lumens keep their shape where two systems meet: a later system gives up
the lumen that comes within ``LUMEN_GAP_MM`` (or the earlier system's wall, when thicker) of an
earlier one. The systems with volumetric walls come first."""
LUMEN_GAP_MM = 1.0
GRADIENT_STEP_MM = 0.4
GRADIENT_LIMITS = (0.25, 4.0)
GRADIENT_FADE = (0.5, 0.75)  # fractions of the reach over which the correction fades out


def separate_lumens(dist, wall, reach, gap_mm=LUMEN_GAP_MM):
    """``dist`` (M, S) with the lumens of different systems kept apart: where a lumen of a system
    comes closer than the wall of an earlier system in ``LUMEN_PRIORITY`` (at least ``gap_mm``) to
    that system's lumen, it is given up (the earlier system keeps its shape), so material -- the
    wall of the earlier system, or soft tissue where it has none -- separates the lumens by
    construction. Returns the new ``dist`` and, per system column, the lumen cells given up (S,)
    as a tensor of counts."""
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    if dist.shape[1] != len(SYSTEMS):  # a layer without the per-system channels
        return dist, torch.zeros(dist.shape[1], device=dist.device)
    cols = [SYSTEMS.index(n) for n in LUMEN_PRIORITY]
    dist = dist.clone()
    given = torch.zeros(len(SYSTEMS), device=dist.device)
    for j, b in enumerate(cols):
        for a in cols[:j]:
            keep_out = torch.clamp(wall[:, a], min=gap_mm) - dist[:, a]  # > 0 within the gap
            new = torch.maximum(dist[:, b], keep_out)
            given[b] += ((dist[:, b] < 0) & (new >= 0)).sum()
            dist[:, b] = new.clamp(max=reach)
    return dist, given


def _system_names():
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    return SYSTEMS


def _surface_columns():
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    return [SYSTEMS.index(name) for name in SURFACE_WALL_SYSTEMS]


class AccommodatedVesselLayer:
    """The ``VesselLayer`` interface (``distance``, ``classify``, ``voxel_coverage``, ``surface``,
    ``graph``, ``reach_mm``) of the patient's vessels carried by the map.

    The signed distance of a query point is the layer's distance at ``Psi(x)`` (through ``pull``,
    the per-frame pull-back, first when given). A level set of the warped field has gradient norm
    ``|J_Psi^T n|`` instead of 1, so the distance is divided by the local gradient norm of the
    warped field (central differences of the warped distance, only where a lumen or wall is
    within reach); the declared wall thickness in mm then bounds the wall band exactly at the
    surface and to first order away from it. ``graph`` holds the pushed-forward nodes and radii."""

    def __init__(self, layer, accommodation, state=None, pull=None, graph=None, joins=None):
        self.layer, self.map, self.base_state, self.pull = layer, accommodation, state, pull
        self.joins = joins  # ``accommodation_join.JoinedPorts`` of the frame (clip and collars)
        self.device, self.reach_mm = layer.device, layer.reach_mm
        self.graph = graph if graph is not None else accommodation.warp_graph(layer.graph)
        self.bodies = layer.bodies

    @property
    def rest_state(self):
        return None

    def _source(self, points):
        x = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        if self.pull is not None:
            x = self.pull(x)
        return self.map.inverse(x).contiguous()

    def distance(self, points, state=None):
        from cardioforger.anatomy.vessel_layer import LayerResult

        x = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        y = self._source(x)
        r = self.layer.distance(y, self.base_state)
        dist = r.distance.clone()
        # The gradient correction applies only where the distance is unsaturated: a central
        # difference across the saturation edge of the band is not a gradient, and dividing by it
        # would pull distant points into the wall. It fades out between half and three quarters
        # of the reach, and a point with a saturated neighbor keeps its raw distance.
        near = torch.nonzero((dist < GRADIENT_FADE[1] * self.reach_mm).any(1))[:, 0]
        if len(near):
            xs, d0 = x[near], dist[near]
            grads, saturated = [], torch.zeros_like(d0, dtype=torch.bool)
            for a in range(3):
                e = torch.zeros(3, device=self.device)
                e[a] = GRADIENT_STEP_MM
                hi = self.layer.distance(self._source(xs + e), self.base_state).distance
                lo = self.layer.distance(self._source(xs - e), self.base_state).distance
                saturated |= (hi >= self.reach_mm - 1e-3) | (lo >= self.reach_mm - 1e-3)
                grads.append((hi - lo) / (2 * GRADIENT_STEP_MM))
            norm = torch.stack(grads, -1).norm(dim=-1).clamp(*GRADIENT_LIMITS)
            lo_, hi_ = GRADIENT_FADE[0] * self.reach_mm, GRADIENT_FADE[1] * self.reach_mm
            keep = smoothstep(((d0 - lo_) / (hi_ - lo_)).clamp(0, 1))
            keep = torch.where(
                saturated | (d0 >= self.reach_mm - 1e-3), torch.ones_like(keep), keep
            )
            dist[near] = (d0 / norm) * (1 - keep) + d0 * keep
        wall = r.wall_mm.clone()
        if wall.shape[1] == len(_system_names()):  # the per-system channels of a vessel layer
            wall[:, _surface_columns()] = 0.0
        dist = dist.clamp(max=self.reach_mm)
        if self.joins is not None:
            dist, wall = self.joins.apply(x, y, dist, wall, self.reach_mm)
        dist, _ = separate_lumens(dist, wall, self.reach_mm)
        return LayerResult(dist, wall, r.segment)

    def classify(self, points, state=None):
        from cardioforger.anatomy.vessel_sdf import classify, separate_circuits

        def plain(q):
            r_ = self.distance(q)
            return classify(r_.distance, r_.wall_mm)

        points = torch.as_tensor(points, device=self.device, dtype=torch.float32).reshape(-1, 3)
        code, system = plain(points)
        return separate_circuits(plain, points, code, system)

    def voxel_coverage(self, centres, spacing_mm, state=None, subsamples=4, chunk_points=8_000_000):
        from cardioforger.anatomy.vessel_graph import SYSTEMS
        from cardioforger.anatomy.vessel_sdf import voxel_coverage

        class Adapter:
            device, n_systems = self.device, len(SYSTEMS)
            classify = staticmethod(lambda p: self.classify(p))

        return voxel_coverage(Adapter, centres, spacing_mm, subsamples, chunk_points)

    def surface(self, system, level="lumen", state=None, spacing_mm=0.5):
        from cardioforger.anatomy.vessel_graph import SYSTEMS
        from cardioforger.anatomy.vessel_surface import extract_field_surface

        if level not in ("lumen", "wall"):
            raise ValueError("level must be 'lumen' or 'wall'")
        s = SYSTEMS.index(system)

        def field_(points):
            r = self.distance(points)
            d = r.distance[:, s]
            return d if level == "lumen" else d - r.wall_mm[:, s]

        graph = self.graph
        if s in self.layer.bodies:
            data = self.layer.bodies[s]
            scale = graph.radius_mm / np.maximum(self.layer.graph.radius_mm, 1e-6)
            radius = graph.radius_mm.astype(np.float64).copy()
            radius[data.body_nodes] = np.maximum(
                radius[data.body_nodes], data.surface_mm * scale[data.body_nodes]
            )
            graph = graph.replace(radius_mm=radius)
        return extract_field_surface(graph, system, field_, spacing_mm, self.device)


class AccommodatedVesselScene:
    """The ``layered_scene.VesselScene`` interface of an ``AccommodatedVesselLayer``: ``classify``,
    ``distance``, ``bounds``, ``voxel_codes``, ``graph`` (the warped one)."""

    BODY_MARGIN_MM = 6.0

    def __init__(self, layer, spacing_mm, clip_mm=None):
        from cardioforger.anatomy.layered_scene import VesselScene

        self.layer = layer
        self.state = self  # the identity of this frame's vessels (the scanner caches by it)
        self.graph, self.device = layer.graph, layer.device
        self._scene = VesselScene(layer, None, spacing_mm, clip_mm)
        self._scene.bounds = self.bounds
        if layer.joins is not None:  # the collars and entries are not on the nodes of the graph
            self._scene.extra_boxes = layer.joins.boxes()
        self.clip_mm = self._scene.clip_mm  # the data box (``grid_clip_box``): no vessel beyond

    def classify(self, points):
        codes, system = self.layer.classify(points)
        if self.clip_mm is not None:
            lo, hi = self.clip_mm
            inside = ((points >= lo) & (points <= hi)).all(-1)
            codes = torch.where(inside, codes, torch.zeros_like(codes))
        return codes, system

    def distance(self, points):
        return self.layer.distance(points)

    def bounds(self):
        g = self.graph
        r = float((g.radius_mm + g.wall_mm).max()) + self.BODY_MARGIN_MM
        slack = 2.0 * self.layer.map.settings.step_mm  # per-frame field moves the box a little
        lo = g.position_mm.min(0) - r - slack
        hi = g.position_mm.max(0) + r + slack
        if self.layer.joins is not None:
            jlo, jhi = self.layer.joins.bounds_mm()
            lo, hi = np.minimum(lo, jlo), np.maximum(hi, jhi)
        lo = torch.as_tensor(lo, dtype=torch.float32, device=self.device)
        hi = torch.as_tensor(hi, dtype=torch.float32, device=self.device)
        if self.clip_mm is not None:
            lo, hi = torch.maximum(lo, self.clip_mm[0]), torch.minimum(hi, self.clip_mm[1])
        return lo, hi

    def voxel_codes(self, origin_mm, shape, spacing_mm):
        return self._scene.voxel_codes(origin_mm, shape, spacing_mm)

    def patch_mask(self, points):
        """Chest points where a venous entry carves the atrial wall (bool)."""
        if self.layer.joins is None:
            return torch.zeros(len(points), dtype=torch.bool, device=self.device)
        return self.layer.joins.patch_mask(points)

    def patch_root_mask(self, points):
        """Chest points where the native root (wall, cavity blood) is not the tissue: beyond the
        collar of a shortened artery and inside an artery tube (bool)."""
        joins = self.layer.joins
        if joins is None or not hasattr(joins, "patch_root_mask"):
            return torch.zeros(len(points), dtype=torch.bool, device=self.device)
        return joins.patch_root_mask(points)

    def patch_wall_mask(self, points):
        """Chest points where an artery tube replaces the native root wall (bool)."""
        joins = self.layer.joins
        if joins is None or not hasattr(joins, "patch_wall_mask"):
            return torch.zeros(len(points), dtype=torch.bool, device=self.device)
        return joins.patch_wall_mask(points)

    def carve(self, points, native_codes):
        """``native_codes`` at ``points`` with the atrial wall that a venous entry passes through
        replaced by 0 (that wall is lumen of the entry), and the carved cells (bool)."""
        if self.layer.joins is None:
            return native_codes, torch.zeros(len(points), dtype=torch.bool, device=self.device)
        return self.layer.joins.carve(points, native_codes)


YIELDING_NAMES = ("Mediastinum", "Visceral fat", "Trachea", "Esophagus")
YIELDING_ORGANS = ("Liver", "Spleen", "Stomach", "Diaphragm", "Pancreas", "Kidney R", "Kidney L")


def yielding_codes(classes):
    """Class codes of the chest field that yield to the map: lung, mediastinal and visceral fat,
    the airway, the oesophagus, the diaphragm and the organs under it (bone, cartilage, chest-wall
    muscle and skin, the pose's rigid set, stay)."""
    return sorted(
        int(k)
        for k, v in classes.items()
        if v.get("category") == "lung"
        or v["name"] in YIELDING_NAMES
        or v["name"].startswith(YIELDING_ORGANS)
    )


class AccommodatedChest:
    """``ChestField.classify`` of the yielding classes through ``Psi``.

    ``classify(points)`` is the chest class at the point itself, replaced by the class at
    ``Psi(point)`` when both are yielding classes: a rigid class never moves, nothing yielding
    becomes rigid (the map is the identity at rigid tissue, so the two agree there). The chest
    object may be a ``ChestField`` or the ``us`` map; ``pull``: optional per-frame pull-back."""

    def __init__(self, chest, accommodation, yielding, device="cuda:0", pull=None):
        self.chest, self.map, self.pull = chest, accommodation, pull
        self.device = torch.device(device)
        self.yielding = torch.as_tensor(sorted(yielding), dtype=torch.int32, device=self.device)

    def classify(self, points, *args, **kwargs):
        here, _, _, _ = self._ownership(points, *args, **kwargs)
        return here if isinstance(points, torch.Tensor) else here.cpu().numpy().astype(np.uint16)

    def classify_with_material(self, points, refine_material, *args, **kwargs):
        """Refine at the winning source coordinate after selecting the unrefined host."""
        here, x, y, remapped = self._ownership(points, *args, **kwargs)
        selected = x.clone()
        selected[remapped] = y[remapped]
        transported = getattr(self.chest, "classify_with_material", None)
        values = (
            refine_material(here, selected)
            if transported is None
            else transported(selected, refine_material, *args, **kwargs)
        )
        return (
            values if isinstance(points, torch.Tensor) else values.cpu().numpy().astype(np.uint16)
        )

    def _ownership(self, points, *args, **kwargs):
        x = torch.as_tensor(points).to(device=self.device, dtype=torch.float32).reshape(-1, 3)
        here = self._call(x, *args, **kwargs)
        y = x if self.pull is None else self.pull(x)
        y = self.map.inverse(y).contiguous()
        moved = (y - x).norm(dim=1) > 1e-4
        index = torch.nonzero(moved & torch.isin(here, self.yielding))[:, 0]
        if len(index):
            there = self._call(y[index], *args, **kwargs)
            take = torch.isin(there, self.yielding)
            index = index[take]
            here[index] = there[take]
        return here, x, y, index

    def _call(self, points, *args, **kwargs):
        out = self.chest.classify(points, *args, **kwargs)
        if isinstance(out, tuple):
            out = out[0]
        return torch.as_tensor(out, device=self.device).to(torch.int32)

    def __getattr__(self, name):  # the other chest-field members (surface, leading, ...)
        return getattr(self.chest, name)


# ------------------------------------------------------------------------------ per-frame field
FRAME_BAND_MM = (0.0, 32.0)
FRAME_SHELL_MM = (30.0, 34.0)


def frame_anchors(heart_distance, rigid_distance, lattice, device, spacing_mm=1.5, reach_mm=36.0):
    """Zero-displacement anchor points (chest mm) of the per-frame field: a shell 30 to 34 mm
    outside the simulated heart (the field decays there) and the rigid tissue (bone, chest wall,
    diaphragm, organs) within ``reach_mm`` of the heart (the field vanishes at it)."""
    lo = torch.as_tensor(lattice.origin, device=device, dtype=torch.float64)
    n = [math.floor((lattice.shape[a] - 1) * lattice.spacing / spacing_mm) + 1 for a in range(3)]
    idx = [torch.arange(k, device=device, dtype=torch.float64) for k in n]
    pts = (
        lo + torch.stack(torch.meshgrid(*idx, indexing="ij"), -1).reshape(-1, 3) * spacing_mm
    ).float()
    hd = heart_distance.sample(pts)
    shell = (hd >= FRAME_SHELL_MM[0]) & (hd < FRAME_SHELL_MM[1])
    rigid = (rigid_distance.sample(pts) <= 1.0) & (hd < reach_mm)
    return pts[shell | rigid]


class FrameField:
    """The second small field: the displacement of the native boundary from the source frame.

    Built with ``PericardialTransport``'s construction (the normalized Gaussian extension of the
    driver displacement, ``steps`` composed small steps, pull-back sampled directly, forward map by
    Newton steps) on the drivers plus zero-displacement anchors (see ``frame_anchors``) so that the
    field decays within about 30 mm of the heart and vanishes at rigid tissue. It acts after the
    static map: a point of frame ``t`` is pulled back to the source frame, then through ``Psi``.
    Everything is closed form per frame (no optimization).

    ``rigid`` (a ``GridField`` of the distance in chest mm from the rigid tissue) makes the frame
    map the exact identity up to ``rigid_margin_mm`` from rigid tissue (the displacement is
    multiplied by a smoothstep that is zero there and one ``rigid_ramp_mm`` farther out).

    ``source_positions_m``: all native node positions of the pinned source frame (metres);
    ``driver_ids``: the outer native vertices; ``anchors_chest_mm``: anchor points; ``transform``:
    the position's ``Transform`` (native metres <-> chest mm)."""

    def __init__(self, source_positions_m, driver_ids, anchors_chest_mm, level_chest_mm, transform,
                 device="cuda:0", spec=None, rigid=None, rigid_margin_mm=1.5,
                 rigid_ramp_mm=4.0):  # fmt: skip
        from cardioforger.anatomy.pericardial_transport import (
            PericardialTransport,
            TransportSpec,
        )

        self.device = torch.device(device)
        self.transform = transform
        self.rigid, self.rigid_margin, self.rigid_ramp = rigid, rigid_margin_mm, rigid_ramp_mm
        self.driver_ids = np.asarray(driver_ids)
        anchors = (
            transform.to_native(anchors_chest_mm.to(self.device), self.device)
            .double()
            .cpu()
            .numpy()
        )
        self.anchors = anchors
        source = np.concatenate(
            [np.asarray(source_positions_m, np.float64)[self.driver_ids], anchors]
        )
        self.spec = spec or TransportSpec(
            band_lower_mm=FRAME_BAND_MM[0], band_upper_mm=FRAME_BAND_MM[1]
        )

        def level(points_m):
            return level_chest_mm(transform.to_chest(points_m.float(), self.device))

        self.transport = PericardialTransport(
            source, np.arange(len(source)), level, self.spec, self.device
        )

    def _augment(self, positions_m):
        pos = np.asarray(positions_m, np.float64)
        return np.concatenate([pos[self.driver_ids], self.anchors])

    def at(self, positions_m):
        """A ``FrameMap`` of the frame whose native node positions are ``positions_m``."""
        aug = self._augment(positions_m)
        self.transport.field(aug)  # builds (and audits) the frame once; cached by content
        return FrameMap(self, aug)

    def mask(self, points_mm):
        """Weight (M,) of the displacement at chest points: zero up to the margin from rigid."""
        if self.rigid is None:
            return None
        rigid = self.rigid.sample(points_mm)
        return smoothstep((rigid - self.rigid_margin) / self.rigid_ramp)

    def audit(self):
        return dict(self.transport.audit)


class FrameMap:
    """Pull-back and forward map of one frame in chest millimetres."""

    def __init__(self, frame_field, augmented):
        self.owner, self.positions = frame_field, augmented

    def pull_back(self, points_mm):
        """Source-frame chest points of current-frame chest points (identity off the support)."""
        dev, t = self.owner.device, self.owner.transform
        x = torch.as_tensor(points_mm, device=dev, dtype=torch.float32).reshape(-1, 3)
        native = t.to_native(x, dev).double()
        pulled = t.to_chest(self.owner.transport.pull_back(native, self.positions).float(), dev)
        w = self.owner.mask(x)
        return pulled if w is None else x + w[:, None] * (pulled - x)

    def forward(self, points_mm):
        """Current-frame chest points of source-frame material points."""
        dev, t = self.owner.device, self.owner.transform
        x = torch.as_tensor(points_mm, device=dev, dtype=torch.float32).reshape(-1, 3)
        native = t.to_native(x, dev).double()
        moved = t.to_chest(self.owner.transport.forward(native, self.positions).float(), dev)
        w = self.owner.mask(x)
        return moved if w is None else x + w[:, None] * (moved - x)


class ChestMillimetres:
    """``Transform`` stand-in for a field built directly in chest millimetres (native-metre
    arrays hold chest millimetres divided by 1000): used for the transport between two positions."""

    @staticmethod
    def to_native(points, device):
        return points.double() / 1000.0

    @staticmethod
    def to_chest(points, device):
        return (points.double() * 1000.0).float()


class StageMap:
    """A static map used as one more stage of the per-frame chain: ``pull_back`` is its inverse
    (model to patient), ``forward`` its forward map."""

    def __init__(self, accommodation):
        self.map = accommodation

    def pull_back(self, points):
        return self.map.inverse(points)

    def forward(self, points):
        return self.map.forward(points)


class AccommodationFrames:
    """What the scanner layer needs: the vessel scene and chest classifier of the source frame or
    of any frame, from one static map, an optional transport to the position and one per-frame
    field.

    ``vessel_scene(positions)``: the layer queries the patient's vessels at
    ``Psi(P^-1(G_t^-1(x)))`` (``G_t`` the frame map, ``P`` the position transport); without
    ``positions`` (or without a frame field) the source-frame scene. With ``joins`` (a
    ``JoinPlan``), ``rims`` (a ``RimProvider``) and ``entries`` (an
    ``accommodation_entry.EntryProvider``) each frame's vessel layer is clipped at its openings and
    finished by the elbows of that frame's arterial rims and the entry tubes of its veins."""

    def __init__(self, accommodation, vessel_layer, spacing_mm, frame_field=None, joins=None,
                 rims=None, pose=None, stage=None, clip_mm=None, entries=None,
                 tubes=None):  # fmt: skip
        self.map, self.layer, self.spacing = accommodation, vessel_layer, spacing_mm
        self.clip_mm = clip_mm  # the data box (``layered_scene.grid_clip_box``) of the vessels
        self.frames, self.joins, self.rims, self.pose = frame_field, joins, rims, pose
        self.entries = entries
        self.tubes = tubes  # ``vessel_tubes_scene.TubeSet``: the vessels at the heart base
        self.stage = None if stage is None else StageMap(stage)
        self._graph = accommodation.warp_graph(vessel_layer.graph)
        self._cache = {}

    def _maps(self, positions, with_stage=False):
        frame = None if positions is None or self.frames is None else self.frames.at(positions)
        maps = [m for m in (self.stage if with_stage else None, self.pose, frame) if m is not None]
        if not maps:
            return None, None

        def forward(points):
            for m in maps:
                points = m.forward(points)
            return points

        def pull_back(points):
            for m in reversed(maps):
                points = m.pull_back(points)
            return points

        return pull_back, forward

    def vessel_scene(self, positions=None):
        base = "static"
        if positions is not None and self.frames is not None:
            self.frames.at(positions)
            base = self.frames.transport._last_key[1]
        weights = None
        key = base
        if self.tubes is not None:
            f0, f1, w = (0, 0, 0.0) if positions is None else self.tubes.weights(positions)
            weights = (f0, f1, round(w * 20) / 20)
            key = (base, weights)
        if key not in self._cache:
            pull, forward = self._maps(positions if base != "static" else None)
            graph = self._graph
            if forward is not None:
                moved = forward(torch.as_tensor(graph.position_mm, device=self.map.device))
                graph = graph.replace(position_mm=moved.cpu().numpy().astype(np.float32))
            joined = None
            if self.tubes is not None:
                from cardioforger.anatomy.vessel_tubes_scene import TubeJoins

                joined = TubeJoins(
                    self.tubes, weights, self.layer.graph, self.map.device, self.layer.reach_mm
                )
            elif self.joins is not None:
                from cardioforger.anatomy.accommodation_join import JoinedPorts

                at = positions if base != "static" else None
                joined = JoinedPorts(
                    self.joins, self.rims.at(at), forward, self.map.device,
                    entry_frames=self.entries.at(at) if self.joins.entries else None,
                )  # fmt: skip
            layer = AccommodatedVesselLayer(
                self.layer, self.map, pull=pull, graph=graph, joins=joined
            )
            self._cache[key] = AccommodatedVesselScene(layer, self.spacing, self.clip_mm)
            while len(self._cache) > 4:
                self._cache.pop(
                    next(k for k in self._cache if k != "static" and k != ("static", (0, 0, 0.0)))
                )
        return self._cache[key]

    def chest(self, chest, yielding, positions=None):
        pull, _ = self._maps(positions, with_stage=True)
        return AccommodatedChest(chest, self.map, yielding, self.map.device, pull)
