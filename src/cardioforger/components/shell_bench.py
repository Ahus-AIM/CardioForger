"""Pressure-driven shell valve bench: published-geometry leaflets in a tube.

Runs batched cases of ``leaflet_shell.LeafletShell`` on a valve template under a
prescribed transvalvular pressure history and records the orifice (rays along
the valve axis that pass no leaflet triangle), the contact band and the leaflet
geometry for rendering. Modes:

  hold   constant pressure per case, to a quasi-steady state (quick checks)
  cycle  forward half-sine then reverse plateau, repeated (screening)
  flow   two-way lumped flow: a prescribed upstream chamber pressure, a two-element
         Windkessel downstream, and flow through the measured leaflet orifice
         (Bernoulli loss plus inertance); the leaflets carry the resulting
         chamber pressure difference, so a closed valve blocks the flow

In hold and cycle modes flow does not feed back on the pressure; see
leaflet_shell for model limits.
"""

import argparse
import json
import math
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.leaflet_shell import BenchOptions, LeafletShell, ShellMaterial
from cardioforger.components.shell_regularize import (
    regularize_template,
    template_quality,
    weld_coincident,
)
from cardioforger.components.valve_templates import (
    SWANSON_CLARK,
    aortic_template,
    mitral_template,
)

MMHG = 133.322387415
MATERIALS = {
    # Lee-Sacks isotropic fits; bending modulus from 3-point bending (Merryman 2006).
    "aortic": ShellMaterial(c0_pa=67e3, c1_pa=13e3, c2=35.0, bending_modulus_pa=150e3),
    "mitral": ShellMaterial(c0_pa=200e3, c1_pa=2968.4e3, c2=0.2661, bending_modulus_pa=150e3),
}


def _side(e0, e1, p):
    """Signed area of (e0, e1, p) in the plane: which side of edge e0->e1 p lies on."""
    return (e1[..., 0] - e0[..., 0]) * (p[..., 1] - e0[..., 1]) - (e1[..., 1] - e0[..., 1]) * (
        p[..., 0] - e0[..., 0]
    )


class Orifice:
    """Open area: grid rays along +z inside the annulus that pass no leaflet tissue.

    A ray is blocked inside a triangle's projection or within half a tissue
    thickness of a projected leaflet edge: touching leaflets keep their
    mid-surfaces one thickness apart, which is contact, not a gap.
    """

    def __init__(self, shell, radius_m, resolution=160, *, frame=None, center=None):
        self.shell = shell
        self.measurement_frame = self.measurement_center = None
        if frame is not None or center is not None:
            self.measurement_frame, self.measurement_center = self._validate_frame(
                np.eye(3) if frame is None else frame,
                np.zeros(3) if center is None else center,
            )
        axis = np.linspace(-radius_m, radius_m, resolution)
        gx, gy = np.meshgrid(axis, axis)
        inside = gx**2 + gy**2 <= radius_m**2
        # The lumen ends at the projected attachment line (root wall beyond it):
        # per angle bin, the smallest radius of an attached vertex.
        attached = self._project(shell.X64[shell.fixed]).cpu().numpy()
        bins = 72
        angle = np.arctan2(attached[:, 1], attached[:, 0])
        index = ((angle + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        limit = np.full(bins, radius_m)
        filled = np.zeros(bins, bool)
        filled[index] = True
        np.minimum.at(limit, index, np.hypot(attached[:, 0], attached[:, 1]))
        # Bins without an attached vertex take the circular interpolation of neighbors.
        centres = np.arange(bins)
        limit = np.interp(
            centres,
            np.concatenate([centres[filled] - bins, centres[filled], centres[filled] + bins]),
            np.tile(limit[filled], 3),
        )
        point_bin = ((np.arctan2(gy, gx) + np.pi) / (2 * np.pi) * bins).astype(int) % bins
        inside &= np.hypot(gx, gy) <= limit[point_bin]
        device = shell.device
        self.points = torch.tensor(
            np.stack((gx[inside], gy[inside]), 1), dtype=torch.float32, device=device
        )
        self.cell_area = (axis[1] - axis[0]) ** 2
        tri = shell.tri
        edges = torch.cat([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]).sort(1).values
        self.edges = torch.unique(edges, dim=0)
        self.half_thickness = (
            0.25
            * (
                shell.vertex_thickness[self.edges[:, 0]] + shell.vertex_thickness[self.edges[:, 1]]
            ).float()
        )

    def _validate_frame(self, frame, center):
        frame = torch.as_tensor(frame, dtype=torch.float64, device=self.shell.device)
        center = torch.as_tensor(center, dtype=torch.float64, device=self.shell.device)
        if frame.shape != (3, 3) or center.shape != (3,):
            raise ValueError("Annular measurement frame/center require shapes (3,3)/(3,)")
        valid = (
            torch.isfinite(frame).all()
            & torch.isfinite(center).all()
            & ((frame @ frame.T - torch.eye(3, device=frame.device)).abs().max() < 1e-8)
            & ((torch.linalg.det(frame) - 1).abs() < 1e-8)
        )
        if not bool(valid):
            raise ValueError("Annular measurement frame must be finite and orthonormal")
        return frame.detach().clone(), center.detach().clone()

    def set_measurement_frame(self, frame, center):
        """Update the annular pose; the reference ray footprint is retained.

        World coordinates are never altered. Axial projected aperture is a
        geometric surrogate, including in a bent root, not hydraulic EOA.
        """
        if self.measurement_frame is None:
            raise RuntimeError("Construct an explicit annular measurement frame first")
        frame, center = self._validate_frame(frame, center)
        self.measurement_frame.copy_(frame)
        self.measurement_center.copy_(center)

    def _project(self, x):
        if self.measurement_frame is None:
            return x[..., :2]
        return ((x - self.measurement_center) @ self.measurement_frame.T)[..., :2]

    @torch.no_grad()
    def area(self, x, chunk=2048):
        rays = self._ray_inputs(x)
        if x.is_cuda:
            return self._fused_open_count(*rays) * self.cell_area
        return self._open_count(*rays, chunk) * self.cell_area

    def _ray_inputs(self, x):
        """Projected float32 triangle corners and thickened edges (start, direction)."""
        a, b, c = (self._project(corner).float()[:, None] for corner in self.shell._corners(x))
        u = self._project(x.index_select(1, self.edges[:, 0])).float()[:, None]
        w = self._project(x.index_select(1, self.edges[:, 1])).float()[:, None]
        return a, b, c, u, w - u

    def _open_count(self, a, b, c, u, d, chunk=2048):
        """Open grid points by the chunked Torch ray test (CPU path and test reference)."""
        open_count = torch.zeros(a.shape[0], dtype=torch.float64, device=a.device)
        for start in range(0, len(self.points), chunk):
            p = self.points[start : start + chunk][None, :, None, :]
            s0, s1, s2 = _side(a, b, p), _side(b, c, p), _side(c, a, p)
            hit = ((s0 >= 0) & (s1 >= 0) & (s2 >= 0)) | ((s0 <= 0) & (s1 <= 0) & (s2 <= 0))
            blocked = hit.any(-1)
            t = (((p - u) * d).sum(-1) / d.square().sum(-1).clamp_min(1e-20)).clamp(0, 1)
            near = ((u + t[..., None] * d - p).norm(dim=-1) < self.half_thickness).any(-1)
            open_count += (~(blocked | near)).sum(-1).double()
        return open_count

    def _fused_open_count(self, a, b, c, u, d):
        """The same ray test in one kernel per shell on CUDA (exact open count).

        Same float32 operations per ray and edge as ``_open_count``; the count is an exact
        integer sum, so the area equals the Torch loop's. Execution only.
        """
        import cupy

        kernel = _fused_orifice_kernel(a.device.index)
        counts = torch.zeros(a.shape[0], dtype=torch.int32, device=a.device)
        stream = torch.cuda.current_stream(a.device)
        points = self.points.contiguous()
        threads = 128
        with cupy.cuda.Device(a.device.index), cupy.cuda.ExternalStream(stream.cuda_stream):
            for index in range(a.shape[0]):
                arguments = [
                    points,
                    len(points),
                    *(t[index, 0].contiguous() for t in (a, b, c)),
                    a.shape[2],
                    u[index, 0].contiguous(),
                    d[index, 0].contiguous(),
                    self.half_thickness.contiguous(),
                    len(self.half_thickness),
                    _FUSED_ORIFICE_NORM_FMA,
                    counts[index : index + 1],
                ]
                kernel(
                    ((len(points) + threads - 1) // threads,),
                    (threads,),
                    tuple(
                        cupy.from_dlpack(v) if isinstance(v, torch.Tensor) else cupy.int32(v)
                        for v in arguments
                    ),
                )
        return counts.double()


# 2-norm of two float32 components as Torch's CUDA norm reduction computes it: both
# squares rounded, then one rounded sum (verified bitwise on 12M random vectors; the
# fused multiply-add forms differ in about 8% of cases).
_FUSED_ORIFICE_NORM_FMA = 0
_FUSED_ORIFICE_KERNELS = {}


def _fused_orifice_kernel(device_index):
    if device_index not in _FUSED_ORIFICE_KERNELS:
        import cupy

        with cupy.cuda.Device(device_index):
            module = cupy.RawModule(
                code=(Path(__file__).parent / "shell_orifice_fused.cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            _FUSED_ORIFICE_KERNELS[device_index] = module.get_function("orifice_open_count")
    return _FUSED_ORIFICE_KERNELS[device_index]


def contact_summary(shell, x):
    """Area of leaflet surface within one contact distance of another leaflet."""
    with torch.no_grad():
        shell.update_contact_candidates(x)
        batch, count, k = shell.candidates.shape
        corner_ids = shell.tri.index_select(0, shell.candidates.flatten()).view(batch, count, k, 3)
        flat = x.reshape(-1, 3).to(shell.dtype)
        corners = flat.index_select(0, (corner_ids + shell.batch_offset[..., None]).flatten())
        corners = corners.view(batch, count, k, 3, 3)
        centroid = corners.mean(-2)
        distance = (x[:, :, None, :].to(shell.dtype) - centroid).norm(dim=-1)
        distance = distance.masked_fill(~shell.candidate_valid, float("inf")).min(-1).values
        touching = distance <= 1.5 * shell.contact_distance
        area = (shell.nodal_area[None] * touching).sum(-1)
        z = x[..., 2].to(shell.dtype)
        zt = torch.where(touching, z, torch.full_like(z, float("nan")))
        height = (
            torch.nan_to_num(zt, nan=-1e9).max(-1).values
            - torch.nan_to_num(zt, nan=1e9).min(-1).values
        )
        return area.double(), torch.where(touching.any(-1), height, 0).double()


def cycle_pressure(t, args, target):
    """Case pressures: target[0]-signed forward half-sine, then the reverse plateau.

    In cycle mode each case's ``pressures`` pair is (forward peak, reverse plateau),
    given as consecutive values in --pressures-mmhg.
    """
    forward, reverse = target[0::2], target[1::2]
    phase = t % args.period_s
    if phase < args.forward_s:
        return forward * math.sin(math.pi * phase / args.forward_s)
    back = phase - args.forward_s
    rest = args.period_s - args.forward_s
    ramp = min(args.reverse_ramp_s, rest / 2)
    if back < ramp:
        weight = 0.5 * (1 - math.cos(math.pi * back / ramp))
    elif back > rest - ramp:
        weight = 0.5 * (1 - math.cos(math.pi * (rest - back) / ramp))
    else:
        weight = 1.0
    return reverse * weight


class LumpedFlow:
    """Lumped flow through the leaflet orifice between two chambers (one per case).

    Upstream pressure is prescribed (``upstream``); downstream is a two-element
    Windkessel (compliance ``c_m3_per_pa`` and outflow resistance
    ``r_pa_s_per_m3`` to a zero reference). Flow Q obeys

        L dQ/dt = (p_up - p_down) - rho / (2 (Cd A)^2) Q |Q|,

    with A the measured leaflet orifice floored at ``leak_m2``. The quadratic loss
    is treated semi-implicitly so a nearly closed valve is stable at any step.
    Units: SI throughout; the leaflets carry p_up - p_down.
    """

    def __init__(
        self,
        cases,
        *,
        rho=1059.9,
        discharge=0.7,
        inertance_kg_m4=5.9e4,
        c_m3_per_pa=1.5e-6 / MMHG,
        r_pa_s_per_m3=1.14 * MMHG / 1e-6,
        leak_m2=0.3e-6,
        p_down_pa=80.0 * MMHG,
    ):
        self.rho, self.discharge, self.inertance = rho, discharge, inertance_kg_m4
        self.c, self.r, self.leak = c_m3_per_pa, r_pa_s_per_m3, leak_m2
        self.q = np.zeros(cases)
        self.p_down = np.full(cases, p_down_pa)
        self.forward_m3 = np.zeros(cases)
        self.backward_m3 = np.zeros(cases)

    def step(self, dt, p_up, area_m2, p_down=None):
        """Advance one step; ``p_down`` prescribes the downstream pressure instead."""
        area = np.maximum(np.asarray(area_m2, dtype=float), self.leak)
        k = self.rho / (2 * (self.discharge * area) ** 2)
        if p_down is not None:
            self.p_down = np.full_like(self.p_down, p_down)
        drive = p_up - self.p_down
        explicit = self.q + dt * drive / self.inertance
        self.q = explicit / (1 + dt * k * np.abs(self.q) / self.inertance)
        if p_down is None:
            self.p_down += dt * (self.q - self.p_down / self.r) / self.c
        self.forward_m3 += dt * np.maximum(self.q, 0)
        self.backward_m3 += dt * np.maximum(-self.q, 0)
        return p_up - self.p_down


def upstream_pressure(t, args):
    """Prescribed upstream chamber pressure: diastolic level plus a systolic half-sine."""
    phase = (t - args.systole_start_s) % args.period_s
    if 0 <= phase < args.systole_s:
        return (
            args.upstream_diastolic_mmhg
            + (args.upstream_peak_mmhg - args.upstream_diastolic_mmhg)
            * math.sin(math.pi * phase / args.systole_s)
        ) * MMHG
    return args.upstream_diastolic_mmhg * MMHG


# Named bench settings. v2 ( shape review): aortic free edge reaching the
# center horizontally 4 mm higher, stress-free cusp middles 1 mm past the center, own
# commissure posts, contact friction/normal damping for both valves, and the doubled
# explicit step (holds and beats unchanged at 2 us; stab-* holds).
PRESETS = {
    "v1": {},
    "v2": {
        "free_edge_centre_exponent": 2.0,
        "free_edge_centre_lift_m": 4e-3,
        "free_edge_bow_m": 3.5e-3,
        "centre_reach_m": 1e-3,
        "split_posts": True,
        "contact_friction_per_s": 5e4,
        "contact_normal_damping_per_s": 5e4,
        "dt_s": 2e-6,
    },
}
# Experimental geometry fork: aortic v2 is unchanged; the mitral reference
# becomes a smooth graph over convex half-annular charts, without corrugations.
PRESETS["v3"] = {**PRESETS["v2"], "mitral_regularized_chart": True, "scallop_m": 0.0}
# Experimental mesh forks of v2 (same construction, material, thickness and step):
# v2w welds the reference-coincident post/band-end vertices within each leaflet;
# v2r additionally removes needle triangles (short-edge collapse onto existing
# vertices and coplanar flips; shell_regularize). New geometry identities: shell
# histories of v2 do not resume into them (use --shell-valve-state restart).
PRESETS["v2w"] = {**PRESETS["v2"], "weld_coincident": True}
PRESETS["v2r"] = {**PRESETS["v2w"], "regularize_edge_m": 1.2e-3}
# experimental forks of v2r, new shell histories:
# v2r-phys raises the bending modulus from the 150 kPa three-point-bending value
# (Merryman 2006) to 1 MPa, the low end of a physical E = 1-10 MPa at the preset
# thickness (D = E h^3 / 12 (1 - nu^2): x6.67), with the discrete-hinge bending law,
# which unlike the vertex mean-curvature law resists mesh-scale creases.
# v2r-phys-sc adds same-leaflet vertex-triangle self-contact beyond one edge ring.
PRESETS["v2r-phys"] = {**PRESETS["v2r"], "bending_law": "hinge", "bending_factor": 1e6 / 150e3}
PRESETS["v2r-phys-sc"] = {**PRESETS["v2r-phys"], "self_contact": True, "self_contact_rings": 1}
# v2r-phys-sc0: self-contact against every non-incident triangle (no ring beyond the
# vertex's own triangles), which also stops creases next to the attached row.
PRESETS["v2r-phys-sc0"] = {**PRESETS["v2r-phys-sc"], "self_contact_rings": 0}
# v2r-img: imaging preset, v2r-phys-sc with a 1.25x effective bending thickness
# (rigidity x1.95): smoother sails at 0.3 mm image resolution.
PRESETS["v2r-img"] = {**PRESETS["v2r-phys-sc"], "bending_thickness_factor": 1.25}
# v2r-img-ch ( chordal review): v2r-img with a tethered closed mitral
# reference and physical chordae, and a shallower aortic pocket. Mitral: no scallop
# corrugation and a slightly ventricular belly (billow -0.1) instead of the atrial
# dome, coaptation line 6.5 mm deeper with a 4 mm band (closed tips ~10 mm below the
# annulus), papillary tips 22 mm deep, marginal chords EA 5.45 N (E 40 MPa, 12 groups
# x 0.5 mm2 over the 44 free-edge chords) and 2 x 2 anterior strut chords EA 10 N,
# all just taut in the closed reference; the strain-stiffening term of the mitral law
# (c1) x300 with c0 and bending unchanged (x30 with the coupled recipe's
# --shell-mitral-modulus-factor 0.1): compliant opening, stiff systolic membrane.
# Aortic: pocket depth 2.5 mm (was 5 mm), diastolic belly sag 2.1 mm below the nadir.
PRESETS["v2r-img-ch"] = {
    **PRESETS["v2r-img"],
    "billow": -0.1,
    "scallop_m": 0.0,
    "mitral_coaptation_depth_m": 6.5e-3,
    "mitral_coaptation_band_m": 4.0e-3,
    "papillary_depth_m": 22e-3,
    "mitral_strut_chords": 2,
    "chord_marginal_ea_n": 5.45,
    "chord_strut_ea_n": 10.0,
    "mitral_c1_factor": 300.0,
    "pocket_depth_m": 2.5e-3,
}
# v2r-img-ch2 (opening review): v2r-img-ch with the papillary tips deeper and more
# lateral (26 mm, 0.7 x half-width: chords 15-22 mm, slack when the leaflets open),
# 3 + 3 anterior and 2 + 2 posterior belly (strut/secondary) chords at 0.6 of the
# belly, and a milder strain-stiffening term (c1 x15): opening ~345 mm2 at 3 mmHg on
# the bench against ~230 for v2r-img-ch, closure billow <= 2 mm from the saddle.
PRESETS["v2r-img-ch2"] = {
    **PRESETS["v2r-img-ch"],
    "papillary_depth_m": 26e-3,
    "papillary_x_ratio": 0.7,
    "mitral_strut_chords": 3,
    "mitral_posterior_strut_chords": 2,
    "mitral_strut_row_fraction": 0.6,
    "mitral_c1_factor": 15.0,
}
# v2r-img-ch3 (membrane-locking review): v2r-img-ch2 with the Lee-Sacks law back at
# its fitted c1 plus a locking term (equibiaxial stretch 1.08, 100 MPa) so the leaflet
# opens freely and stops stretching in systole; 3 mm scallops lengthen the free edges
# (posterior leaflet hangs closer to the inflow axis), coaptation line 8 mm deeper to
# keep the coaptation 5+ mm below the hinge line; aortic one-sided root wall r(z), the
# placeholder normal root x1.11 with a 1 mm keep-out margin.
PRESETS["v2r-img-ch3"] = {
    **PRESETS["v2r-img-ch2"],
    "mitral_c1_factor": 1.0,
    "mitral_lock_stretch": 1.08,
    "mitral_lock_k_pa": 100e6,
    "scallop_m": 3e-3,
    "mitral_commissure_taper": 0.15,
    "mitral_coaptation_depth_m": 8e-3,
    "aortic_root_profile": "normal",
    "aortic_root_margin_m": 1e-3,
}
# v2r-img-ch4 (relaxed-shape review): v2r-img-ch3 with a funnel stress-free mitral
# reference: each leaflet column hangs straight from the saddle annulus at 28 deg from
# the annulus normal with its closed arc length (anterior ~23, posterior ~14 mm), flat
# bodies (no curl when open); chord rest lengths stay the closed distances. No
# scallops (closure from the open funnel folds them onto themselves) and the coaptation
# line 6.5 mm deep: opening ~510 mm2 at 3 mmHg, closure 120 mmHg (60 ms ramp) with
# saddle billow <= 1.7 mm, coaptation 6.8 mm below the hinge line, 0 crossings.
PRESETS["v2r-img-ch4"] = {
    **PRESETS["v2r-img-ch3"],
    "mitral_stress_free": "funnel",
    "mitral_funnel_angle_deg": 28.0,
    "scallop_m": 0.0,
    "mitral_coaptation_depth_m": 6.5e-3,
}


PRESETS["v2r-img-ch4-root5"] = {
    **PRESETS["v2r-img-ch4"],
    "annulus_radius_m": 12.4e-3,
    "aortic_root_profile": "main-root5",
    "aortic_root_margin_m": 0.0,
}


PRESETS["v2r-img-ch4-root5-ec"] = {
    **PRESETS["v2r-img-ch4-root5"],
    "mitral_edge_contact": True,
    "mitral_edge_self_contact": True,
    "mitral_chord_contact": True,
}


PRESETS["v2r-img-ch4-root5-ec-mvr0-avr0"] = {
    **PRESETS["v2r-img-ch4-root5-ec"],
    "mitral_self_contact_rings": 0,
    "aortic_self_contact_rings": 0,
}


# Explicit TV contact experiment: retain the MV edge-contact physics and
# opt the TV into the same contact sets. Existing presets keep their TV identities.
PRESETS["v2r-img-ch4-root5-tv-ec-v1"] = {
    **PRESETS["v2r-img-ch4-root5-ec"],
    "tricuspid_edge_contact": True,
    "tricuspid_edge_self_contact": True,
    "tricuspid_chord_contact": True,
}


# Combined v2 only extends MV self-edge coverage; TV retains its v1 contact law.
PRESETS["v2r-img-ch4-root5-mvtv-ec-v2"] = {
    **PRESETS["v2r-img-ch4-root5-tv-ec-v1"],
    "mitral_edge_self_contact_rings": 0,
}

# Separate TV edge-neighbor coverage fork after the intrinsic-reference opening
# witness. Vertex, reference/start-near and shared-endpoint exclusions remain.
PRESETS["v2r-img-ch4-root5-mvtv-ec-v3"] = {
    **PRESETS["v2r-img-ch4-root5-mvtv-ec-v2"],
    "tricuspid_edge_self_contact_rings": 0,
}


PRESETS["v2r-img-ch4-root5-shallow"] = {
    **PRESETS["v2r-img-ch4-root5"],
    "pocket_depth_m": 0.0,
    "aortic_axial_height_scale": 0.5,
}


def material(valve, args):
    """The valve's tissue law with the bending modulus scaled by ``--bending-factor``."""
    base = MATERIALS[valve]
    material = replace(base, bending_modulus_pa=base.bending_modulus_pa * args.bending_factor)
    # membrane-only stiffening of the mitral law (c0, c1; bending unchanged).
    membrane = getattr(args, "mitral_membrane_factor", 1.0)
    if valve == "mitral" and membrane != 1.0:
        material = replace(material, c0_pa=base.c0_pa * membrane, c1_pa=base.c1_pa * membrane)
    # Exponential (strain-stiffening) term only: compliant toe, stiff at systolic strain.
    stiffening = getattr(args, "mitral_c1_factor", 1.0)
    if valve == "mitral" and stiffening != 1.0:
        material = replace(material, c1_pa=material.c1_pa * stiffening)
    c2 = getattr(args, "mitral_c2", None)
    if valve == "mitral" and c2 is not None:
        material = replace(material, c2=c2)
    cap = getattr(args, "mitral_tangent_cap_pa", None)
    if valve == "mitral" and cap is not None:
        material = replace(material, tangent_cap_pa=cap)
    return material


def mitral_template_kwargs(args):
    """Keyword arguments of ``mitral_template`` for parsed bench ``args``."""
    kwargs = dict(
        thickness_m=args.thickness_m,
        chord_slack=args.chord_slack,
        billow=args.billow,
        scallop_m=args.scallop_m,
        commissure_taper=args.mitral_commissure_taper,
        regularized_chart=args.mitral_regularized_chart,
        anterior_span_deg=180.0 if args.mitral_regularized_chart else 120.0,
        post_inset_m=0.0 if args.mitral_regularized_chart else 2e-3,
    )
    # chordal options, passed only when changed (original template otherwise).
    optional = {
        "coaptation_depth_m": ("mitral_coaptation_depth_m", 0.0),
        "coaptation_m": ("mitral_coaptation_band_m", 5.0e-3),
        "papillary_depth_m": ("papillary_depth_m", 17.0e-3),
        "papillary_x_ratio": ("papillary_x_ratio", 0.55),
        "papillary_y_ratio": ("papillary_y_ratio", -0.1),
        "strut_chords_per_side": ("mitral_strut_chords", 0),
        "strut_row_fraction": ("mitral_strut_row_fraction", 0.7),
        "posterior_strut_chords_per_side": ("mitral_posterior_strut_chords", 0),
        "stress_free": ("mitral_stress_free", "closed"),
        "funnel_angle_deg": ("mitral_funnel_angle_deg", 28.0),
        "funnel_heights_m": ("mitral_funnel_heights_m", None),
        "annulus_polar": ("mitral_annulus_polar", None),
        "annulus_centre_m": ("mitral_annulus_centre_m", (0.0, 0.0)),
    }
    for key, (name, default) in optional.items():
        value = getattr(args, name, default)
        if value != default:
            kwargs[key] = value
    return kwargs


def aortic_template_kwargs(args):
    """Keyword arguments of ``aortic_template`` for parsed bench ``args``."""
    kwargs = dict(
        free_edge_extra_m=args.free_edge_extra_m,
        thickness_m=args.thickness_m,
        ratios={"leaflet_height": args.leaflet_height_ratio},
        radial=args.radial,
        across=args.across,
        free_edge_bow_m=args.free_edge_bow_m,
        pocket_depth_m=args.pocket_depth_m,
        nodule_scale=args.nodule_scale,
        nodule_width=args.nodule_width,
        free_edge_centre_exponent=args.free_edge_centre_exponent,
        free_edge_centre_lift_m=args.free_edge_centre_lift_m,
        centre_reach_m=args.centre_reach_m,
        split_posts=args.split_posts,
        axial_height_scale=getattr(args, "aortic_axial_height_scale", 1.0),
    )
    return kwargs


def template_mesh(valve, args, *, refine=4):
    """The valve's template mesh for ``args``, with the optional mesh regularization.

    ``--weld-coincident`` merges reference-coincident vertices within each leaflet
    (the collapsed commissure/post columns of the structured templates).
    ``--regularize-edge-m`` instead rebuilds each welded leaflet with near-uniform
    triangles of that edge length, choosing vertices of the same template sampled
    ``refine`` times finer (``shell_regularize.remesh_uniform``); the chordae, their
    anchors and rest lengths are the default template's. Defaults are unchanged.
    """
    if valve == "mitral":
        kwargs = mitral_template_kwargs(args)
        mesh, info = mitral_template(args.mitral_area_m2, **kwargs)
    else:
        kwargs = aortic_template_kwargs(args)
        mesh, info = aortic_template(args.annulus_radius_m, **kwargs)
    weld = getattr(args, "weld_coincident", False)
    edge = getattr(args, "regularize_edge_m", None)
    if edge:
        if valve == "mitral":
            fine, _ = mitral_template(
                args.mitral_area_m2,
                **kwargs,
                rows=12 * refine,
                band_rows=4 * refine,
                anterior_across=18 * refine,
                posterior_across=28 * refine,
            )
        else:
            fine, _ = aortic_template(
                args.annulus_radius_m,
                **{**kwargs, "radial": args.radial * refine, "across": args.across * refine},
            )
        mesh, report = regularize_template(mesh, fine, edge)
        info["mesh_regularization"] = report
    elif weld:
        before = template_quality(mesh)
        mesh, report = weld_coincident(mesh)
        info["mesh_regularization"] = {
            "before": before,
            "weld": report,
            "after": template_quality(mesh),
        }
    refit = getattr(args, "aortic_attachment_refit", None)
    if valve == "aortic" and refit is not None:
        from cardioforger.valves.shell_annular_refit import (
            load_annular_refit,
            refit_annular_height,
        )

        spec = load_annular_refit(refit)
        if not math.isclose(spec["nominal_diameter_m"], 2 * args.annulus_radius_m, abs_tol=1e-12):
            raise ValueError("Annular refit nominal diameter differs from the shell template")
        mesh.vertices = refit_annular_height(mesh.vertices, spec)
        if mesh.start_vertices is not None:
            mesh.start_vertices = refit_annular_height(mesh.start_vertices, spec)
        info["annular_refit"] = spec
    return mesh, info


def extension_options(args):
    """opt-in BenchOptions fields from parsed args (defaults: original model)."""
    return dict(
        bending_law=getattr(args, "bending_law", "mean_curvature"),
        bending_thickness_factor=getattr(args, "bending_thickness_factor", 1.0),
        self_contact=getattr(args, "self_contact", False),
        self_contact_rings=getattr(args, "self_contact_rings", 2),
        self_contact_candidates=getattr(args, "self_contact_candidates", 24),
        chord_marginal_ea_n=getattr(args, "chord_marginal_ea_n", 0.0),
        chord_strut_ea_n=getattr(args, "chord_strut_ea_n", 0.0),
        bending_rest=getattr(args, "bending_rest", "reference"),
    )


def valve_extension_options(args, valve):
    """``extension_options`` with the valve's same-leaflet exclusion override
    ``<valve>_self_contact_rings`` (a preset key), when the preset declares one."""
    options = extension_options(args)
    rings = getattr(args, f"{valve}_self_contact_rings", None)
    if rings is not None:
        options["self_contact_rings"] = int(rings)
    return options


def mitral_contact_options(args):
    """Mitral edge-edge, same-leaflet edge-edge and chord-leaflet contact (opt-in)."""
    if not getattr(args, "mitral_edge_contact", False):
        return {}
    options = {
        "edge_contact": True,
        "edge_self_contact": bool(getattr(args, "mitral_edge_self_contact", False)),
        "chord_contact": bool(getattr(args, "mitral_chord_contact", False)),
    }
    rings = getattr(args, "mitral_edge_self_contact_rings", None)
    if rings is not None:
        options["edge_self_contact_rings"] = rings
    return options


def mitral_lock_options(args):
    """Membrane locking term for the mitral law: stretch -> invariant threshold."""
    k = getattr(args, "mitral_lock_k_pa", 0.0)
    if not k:
        return {}
    lam = args.mitral_lock_stretch  # equibiaxial in-plane stretch at which the term starts
    return {"membrane_lock_q": 2 * lam * lam + lam**-4 - 3, "membrane_lock_k_pa": k}


def aortic_wall_profile(args):
    """((z, r), ...) one-sided aortic root wall in the template frame, or None.

    ``--aortic-root-profile normal`` is the placeholder normal root scaled by
    ``--aortic-root-scale``: annulus 25.5 mm diameter at z = 0, sinus 35.5 mm at half
    the cusp (commissure) height, sinotubular junction 31 mm at the commissures.
    """
    kind = getattr(args, "aortic_root_profile", None)
    if kind is None:
        return None
    m = getattr(args, "aortic_root_margin_m", 0.0)  # keep-out clearance inside the wall
    if kind == "main-root5":
        # z and r in the local shell frame. The lower segment continues the
        # requested slope below the hinge; above z=3.25 mm the 16 mm cap is
        # stricter than the low-root bound and continues through the STJ.
        return tuple((z, r - m) for z, r in ((-0.005, 0.0094), (0.00325, 0.016), (0.03, 0.016)))
    if kind != "normal":
        # JSON file: {"profile_m": [[z, r], ...]} in the template frame (z along the axis
        # from the template center, r the inner wall radius), e.g. from the remodeled root.
        table = np.asarray(json.loads(Path(kind).read_text())["profile_m"], dtype=float)
        if (
            table.ndim != 2
            or table.shape[1] != 2
            or len(table) < 2
            or not np.isfinite(table).all()
            or np.any(np.diff(table[:, 0]) <= 0)
            or np.any(table[:, 1] - m <= 0)
        ):
            raise ValueError("Aortic wall profile needs ordered finite heights and positive radii")
        return tuple((float(z), float(r) - m) for z, r in table)
    s = args.aortic_root_scale * 0.5e-3
    h = SWANSON_CLARK["commissure_height"] * args.annulus_radius_m
    return tuple((z, r - m) for z, r in _normal_root(s, h))


def _normal_root(s, h):
    return (
        (-5e-3, 25.5 * s),
        (0.0, 25.5 * s),
        (0.5 * h, 35.5 * s),
        (h, 31.0 * s),
        (h + 10e-3, 31.0 * s),
    )


def build(valve, args, factors):
    mesh, info = template_mesh(valve, args)
    if valve == "mitral":
        options = BenchOptions(
            thickness_m=args.thickness_m,
            dt_s=args.dt_s,
            damping_per_s=args.damping_per_s,
            chord_stiffness_n_per_m=500.0,
            edge_viscosity_per_s=args.edge_viscosity_per_s,
            **mitral_lock_options(args),
            contact_friction_per_s=args.contact_friction_per_s,
            contact_normal_damping_per_s=args.contact_normal_damping_per_s,
            **valve_extension_options(args, "mitral"),
            **mitral_contact_options(args),
        )
        shell = LeafletShell(
            mesh,
            material(valve, args),
            options,
            device=args.device,
            batch=len(factors),
            modulus_factors=factors,
        )
        info["orifice_radius_m"] = info["intercommissural_m"] / 2
        return shell, mesh, info
    options = BenchOptions(
        thickness_m=args.thickness_m,
        dt_s=args.dt_s,
        damping_per_s=args.damping_per_s,
        edge_viscosity_per_s=args.edge_viscosity_per_s,
        contact_friction_per_s=args.contact_friction_per_s,
        contact_normal_damping_per_s=args.contact_normal_damping_per_s,
        wall_radius_m=args.wall_ratio * args.annulus_radius_m,
        wall_profile=aortic_wall_profile(args),
        **valve_extension_options(args, valve),
    )
    shell = LeafletShell(
        mesh,
        material(valve, args),
        options,
        device=args.device,
        batch=len(factors),
        modulus_factors=factors,
    )
    return shell, mesh, info


def make_runner(shell, steps_per_replay, executor="graph"):
    """(run, x, v, pressure) of the chosen substep executor."""
    if executor == "fused":
        from cardioforger.components.fused_shell import fused_runner

        return fused_runner(shell, steps_per_replay)
    if executor == "kernels":
        from cardioforger.components.fused_shell import graph_kernel_runner

        return graph_kernel_runner(shell, steps_per_replay)
    if executor != "graph":
        raise ValueError("Shell executor must be graph, fused or kernels")
    return shell.graph_runner(steps_per_replay)


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--valve", choices=("aortic", "mitral"), default="aortic")
    parser.add_argument("--mitral-area-m2", type=float, default=825e-6)
    parser.add_argument("--chord-slack", type=float, default=0.0)
    # chordal apparatus (defaults: original template and uniform 500 N/m chords).
    parser.add_argument("--mitral-coaptation-depth-m", type=float, default=0.0)
    parser.add_argument("--mitral-coaptation-band-m", type=float, default=5.0e-3)
    parser.add_argument("--papillary-depth-m", type=float, default=17.0e-3)
    parser.add_argument("--papillary-x-ratio", type=float, default=0.55)
    parser.add_argument("--papillary-y-ratio", type=float, default=-0.1)
    parser.add_argument("--mitral-strut-chords", type=int, default=0)
    parser.add_argument("--mitral-strut-row-fraction", type=float, default=0.7)
    parser.add_argument("--mitral-posterior-strut-chords", type=int, default=0)
    parser.add_argument("--mitral-stress-free", choices=("closed", "funnel"), default="closed")
    parser.add_argument("--mitral-funnel-angle-deg", type=float, default=28.0)
    parser.add_argument("--mitral-funnel-heights-m", type=float, nargs=2, default=None)
    parser.add_argument("--chord-marginal-ea-n", type=float, default=0.0)
    parser.add_argument("--chord-strut-ea-n", type=float, default=0.0)
    parser.add_argument("--mitral-membrane-factor", type=float, default=1.0)
    parser.add_argument("--mitral-c1-factor", type=float, default=1.0)
    parser.add_argument("--bending-rest", choices=("reference", "flat"), default="reference")
    parser.add_argument("--mitral-lock-k-pa", type=float, default=0.0)
    parser.add_argument("--mitral-lock-stretch", type=float, default=1.12)
    parser.add_argument(
        "--aortic-root-profile",
        default=None,
        help="one-sided aortic root wall: 'normal', 'main-root5', or a JSON file with profile_m",
    )
    parser.add_argument(
        "--aortic-attachment-refit",
        type=Path,
        help="explicit JSON native-annular reference-shape fork (new shell history required)",
    )
    parser.add_argument("--aortic-root-scale", type=float, default=1.11)
    parser.add_argument("--aortic-root-margin-m", type=float, default=0.0)
    parser.add_argument("--mitral-c2", type=float, default=None)
    parser.add_argument("--mitral-tangent-cap-pa", type=float, default=None)
    parser.add_argument("--billow", type=float, default=0.25)
    parser.add_argument("--scallop-m", type=float, default=7.0e-3)
    parser.add_argument("--mitral-regularized-chart", action="store_true")
    parser.add_argument(
        "--mitral-commissure-taper",
        type=float,
        default=0.0,
        help="mitral: blend band, scallops and billow to zero over this span fraction",
    )
    parser.add_argument("--mode", choices=("hold", "cycle", "flow"), default="hold")
    flow = parser.add_argument_group("flow mode")
    flow.add_argument("--upstream-peak-mmhg", type=float, default=125.0)
    flow.add_argument("--upstream-diastolic-mmhg", type=float, default=5.0)
    flow.add_argument("--downstream-start-mmhg", type=float, default=80.0)
    flow.add_argument("--systole-s", type=float, default=0.32)
    flow.add_argument("--systole-start-s", type=float, default=0.05)
    flow.add_argument("--discharge", type=float, default=0.7)
    flow.add_argument("--inertance-kg-m4", type=float, default=5.9e4)
    flow.add_argument("--compliance-ml-per-mmhg", type=float, default=1.5)
    flow.add_argument("--resistance-mmhg-s-per-ml", type=float, default=1.14)
    flow.add_argument("--leak-m2", type=float, default=0.3e-6)
    flow.add_argument("--orifice-every", type=int, default=10, help="replays per orifice update")
    flow.add_argument(
        "--atrial-mmhg",
        type=float,
        help="mitral flow mode: constant upstream atrial pressure; the systolic pulse "
        "then prescribes the downstream (ventricular) pressure instead of a Windkessel",
    )
    parser.add_argument("--pressures-mmhg", type=float, nargs="+", default=[8.0, -80.0])
    parser.add_argument("--modulus-factors", type=float, nargs="+")
    parser.add_argument("--duration-s", type=float, default=0.05)
    parser.add_argument("--annulus-radius-m", type=float, default=13.08e-3)
    parser.add_argument("--free-edge-extra-m", type=float, default=0.0)
    parser.add_argument("--leaflet-height-ratio", type=float, default=1.4)
    parser.add_argument("--free-edge-bow-m", type=float, default=3.5e-3)
    parser.add_argument("--pocket-depth-m", type=float, default=5.0e-3)
    parser.add_argument(
        "--aortic-axial-height-scale",
        type=float,
        default=1.0,
        help=(
            "physical aortic template Z scale in (0,1], before remeshing/native refit; XY unchanged"
        ),
    )
    parser.add_argument(
        "--free-edge-centre-exponent",
        type=float,
        default=1.0,
        help="aortic free-edge height ~ |s|**p from the center (1: straight V to the center)",
    )
    parser.add_argument("--free-edge-centre-lift-m", type=float, default=0.0)
    parser.add_argument(
        "--centre-reach-m",
        type=float,
        default=0.0,
        help="aortic stress-free cusp middles reach this far past the center (start unchanged)",
    )
    parser.add_argument(
        "--contact-friction-per-s",
        type=float,
        default=0.0,
        help="viscous friction rate of touching leaflet pairs (tangential relative velocity)",
    )
    parser.add_argument("--contact-normal-damping-per-s", type=float, default=0.0)
    parser.add_argument(
        "--split-posts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="aortic: each cusp keeps its own commissure post, one thickness apart",
    )
    parser.add_argument(
        "--bending-factor",
        type=float,
        default=1.0,
        help="scale of the bending modulus (regularizes mesh-scale creases)",
    )
    parser.add_argument(
        "--bending-law",
        choices=("mean_curvature", "hinge", "both"),
        default="mean_curvature",
        help="leaflet bending energy (mean_curvature is the original law)",
    )
    parser.add_argument(
        "--bending-thickness-factor",
        type=float,
        default=1.0,
        help="effective bending thickness h_eff/h (rigidity scales with its cube)",
    )
    parser.add_argument(
        "--self-contact",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="same-leaflet vertex-triangle contact beyond --self-contact-rings hops",
    )
    parser.add_argument("--self-contact-rings", type=int, default=2)
    parser.add_argument(
        "--mitral-edge-contact",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="mitral edge-edge contact between leaflets (closes the edge-first gap of "
        "the vertex-triangle contact)",
    )
    parser.add_argument(
        "--mitral-edge-self-contact",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --mitral-edge-contact and --self-contact: also same-leaflet edges "
        "beyond --self-contact-rings",
    )
    parser.add_argument(
        "--mitral-chord-contact",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --mitral-edge-contact: chord segments against the leaflet edges",
    )
    parser.add_argument(
        "--executor",
        choices=("graph", "fused", "kernels"),
        default="graph",
        help="execution of the substeps: captured autograd CUDA graph (original), one "
        "single-block fused CUDA kernel per replay block, or grid-wide phase kernels "
        "captured as one CUDA graph (fused_shell); not a physical identity",
    )
    parser.add_argument("--self-contact-candidates", type=int, default=24)
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS),
        default="v1",
        help="named settings applied as defaults (explicit options still win); v1 is the "
        "recorded bench, v2 the flat-center reaching aortic cusps with friction",
    )
    parser.add_argument(
        "--weld-coincident",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="merge reference-coincident vertices within each leaflet (template posts)",
    )
    parser.add_argument(
        "--regularize-edge-m",
        type=float,
        help="also collapse edges shorter than half this length and flip needle triangles",
    )
    parser.add_argument("--nodule-scale", type=float, default=4.0)
    parser.add_argument("--nodule-width", type=float, default=0.3)
    parser.add_argument("--radial", type=int, default=16)
    parser.add_argument("--across", type=int, default=24)
    parser.add_argument(
        "--thickness-m", type=float, help="belly thickness; default aortic 0.45 mm, mitral 0.4 mm"
    )
    parser.add_argument("--wall-ratio", type=float, default=1.3)
    parser.add_argument("--dt-s", type=float, default=1e-6)
    parser.add_argument("--damping-per-s", type=float, default=50.0)
    parser.add_argument("--edge-viscosity-per-s", type=float, default=2.0e4)
    parser.add_argument("--steps-per-replay", type=int, default=50)
    parser.add_argument("--frames", type=int, default=50)
    parser.add_argument("--forward-s", type=float, default=0.3)
    parser.add_argument("--period-s", type=float, default=0.8)
    parser.add_argument("--reverse-ramp-s", type=float, default=0.03)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--output", type=Path, required=True)
    return parser


def parse_with_preset(argv):
    """Parse ``argv`` with the chosen preset's values as defaults."""
    parser = build_parser()
    preset = parser.parse_known_args(argv)[0].preset
    parser.set_defaults(**PRESETS[preset])
    return parser.parse_args(argv)


def default_args(valve, device, preset="v1"):
    """Bench defaults for one valve (thickness filled in as main does)."""
    args = parse_with_preset(
        ["--valve", valve, "--device", device, "--output", "unused", "--preset", preset]
    )
    args.thickness_m = 0.4e-3 if valve == "mitral" else 0.45e-3
    return args


def main():
    args = parse_with_preset(sys.argv[1:])
    if args.thickness_m is None:
        args.thickness_m = 0.4e-3 if args.valve == "mitral" else 0.45e-3
    args.output.mkdir(parents=True, exist_ok=True)
    # One batch case per (pressure, modulus factor) in hold mode; in cycle mode the
    # two pressures are the forward peak and reverse plateau shared by every factor.
    factors_in = args.modulus_factors or [1.0]
    if args.mode == "cycle":
        if len(args.pressures_mmhg) != 2:
            raise ValueError("cycle mode takes one forward and one reverse pressure")
        forward, reverse = args.pressures_mmhg
        factors = factors_in
        pressures = [f"{forward:+g}/{reverse:+g}"] * len(factors)
        target_values = [forward, reverse] * len(factors)
    elif args.mode == "flow":
        factors = factors_in
        pressures = [f"{args.upstream_peak_mmhg:+g}/wk{args.downstream_start_mmhg:g}"] * len(
            factors
        )
        target_values = [0.0] * len(factors)
    else:
        pressures = [p for p in args.pressures_mmhg for _ in factors_in]
        factors = [f for _ in args.pressures_mmhg for f in factors_in]
        target_values = pressures
    shell, mesh, info = build(args.valve, args, factors)
    orifice = Orifice(shell, info.get("orifice_radius_m", args.annulus_radius_m))
    run, x, v, pressure = make_runner(shell, args.steps_per_replay, args.executor)
    target = torch.tensor(target_values, dtype=torch.float64, device=shell.device) * MMHG
    replay_s = args.dt_s * args.steps_per_replay
    replays = math.ceil(args.duration_s / replay_s)
    every = max(1, replays // args.frames)
    ramp = 0.01  # s, smooth pressure application from rest
    lumped = None
    if args.mode == "flow":
        lumped = LumpedFlow(
            len(factors),
            discharge=args.discharge,
            inertance_kg_m4=args.inertance_kg_m4,
            c_m3_per_pa=args.compliance_ml_per_mmhg * 1e-6 / MMHG,
            r_pa_s_per_m3=args.resistance_mmhg_s_per_ml * MMHG / 1e-6,
            leak_m2=args.leak_m2,
            p_down_pa=args.downstream_start_mmhg * MMHG,
        )
        area_now = orifice.area(x).cpu().numpy()
    frames, series = [], []
    start = time.perf_counter()
    for r in range(1, replays + 1):
        t = r * replay_s
        if args.mode == "hold":
            weight = 0.5 * (1 - math.cos(math.pi * min(t / ramp, 1.0)))
            pressure.copy_(target * weight)
        elif args.mode == "flow":
            if r % args.orifice_every == 0:
                area_now = orifice.area(x).cpu().numpy()
            if args.atrial_mmhg is None:
                load = lumped.step(replay_s, upstream_pressure(t, args), area_now)
            else:
                load = lumped.step(
                    replay_s, args.atrial_mmhg * MMHG, area_now, p_down=upstream_pressure(t, args)
                )
            weight = 0.5 * (1 - math.cos(math.pi * min(t / ramp, 1.0)))
            pressure.copy_(torch.as_tensor(load * weight, dtype=torch.float64))
        else:
            pressure.copy_(cycle_pressure(t, args, target))
        run()
        if r % every == 0 or r == replays:
            finite = bool(torch.isfinite(x).all())
            area = orifice.area(x)
            contact_area, band = contact_summary(shell, x)
            ke = shell.kinetic_energy(v)
            row = [
                t,
                *area.tolist(),
                *contact_area.tolist(),
                *band.tolist(),
                *ke.tolist(),
                *pressure.tolist(),
            ]
            if lumped is not None:
                p_up = (
                    upstream_pressure(t, args)
                    if args.atrial_mmhg is None
                    else args.atrial_mmhg * MMHG
                )
                row += [*lumped.q.tolist(), p_up, *lumped.p_down.tolist()]
            series.append(row)
            frames.append(x.float().cpu().numpy())
            if not finite:
                break
    torch.cuda.synchronize(shell.device)
    wall = time.perf_counter() - start
    series = np.array(series)
    n = len(pressures)
    cases = []
    for i, (p, f) in enumerate(zip(pressures, factors, strict=True)):
        disp = (x[i] - shell.X_start64).norm(dim=-1)
        cases.append(
            {
                "pressure_mmhg": p,
                "modulus_factor": f,
                "finite": bool(torch.isfinite(x[i]).all()),
                "orifice_mm2": float(series[-1, 1 + i] * 1e6),
                "contact_area_mm2": float(series[-1, 1 + n + i] * 1e6),
                "contact_band_height_mm": float(series[-1, 1 + 2 * n + i] * 1e3),
                "kinetic_energy_j": float(series[-1, 1 + 3 * n + i]),
                "max_displacement_mm": float(disp.max() * 1e3),
            }
        )
        if lumped is not None:
            q = series[:, 1 + 5 * n + i]
            forward, backward = lumped.forward_m3[i], lumped.backward_m3[i]
            cases[-1].update(
                {
                    "forward_ml": float(forward * 1e6),
                    "backward_ml": float(backward * 1e6),
                    "regurgitant_fraction": float(backward / max(forward, 1e-12)),
                    "peak_flow_ml_s": float(q.max() * 1e6),
                    "peak_backflow_ml_s": float(-q.min() * 1e6),
                    "peak_orifice_mm2": float(series[:, 1 + i].max() * 1e6),
                    "downstream_end_mmhg": float(lumped.p_down[i] / MMHG),
                }
            )
    summary = {
        "valve": args.valve,
        "template": info,
        "args": {k: str(value) for k, value in vars(args).items()},
        "material": asdict(shell.material),
        "options": asdict(shell.options),
        "mesh": {"vertices": len(mesh.vertices), "triangles": len(mesh.triangles)},
        "wall_seconds": wall,
        "simulated_s": float(series[-1, 0]),
        "cases": cases,
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    np.savez_compressed(
        args.output / "frames.npz",
        frames=np.array(frames),
        series=series,
        triangles=mesh.triangles,
        leaflet=mesh.leaflet_of_triangle,
        reference=mesh.vertices,
        start=mesh.start_vertices if mesh.start_vertices is not None else mesh.vertices,
        pressures_mmhg=np.array(pressures),
        factors=np.array(factors),
    )
    print(json.dumps({"wall_seconds": round(wall, 1), "cases": cases}, indent=1))


if __name__ == "__main__":
    main()
