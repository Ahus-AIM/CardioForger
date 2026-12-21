"""Plane-based B-mode for the echo-view pipeline.

Render saved maps with this module. The full-scene scanner in imaging.us.fast
shares CoherentPSF but prepares its own moving mesh and acoustic sources.
Here each painted plane supplies the tissue IDs and fiber angles. A seeded
cloud follows the estimated tissue motion. The renderer integrates material
paths, projects diffuse and surface pressure sources onto each steered
acquisition, then combines the sectors and applies the display effects.
See docs/echo-view-differentiable.md for fixed-view controls.
"""

import argparse
import contextlib
import json
import math
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F
from scipy.fft import next_fast_len

from cardioforger.components import echo_view_contract as contract
from cardioforger.components.echo_view_contract import POLAR_BEAM_DEG, REFERENCE_PHASES
from cardioforger.components.echo_view_contract import maps_digest as maps_digest
from cardioforger.components.echo_view_planes import MAX_VIEW_DEPTH_M
from cardioforger.components.echo_view_us_layers import AIR_DB_CM, FAT_OVERRIDE, SKIN_SKIP_M

NP_PER_DB = math.log(10) / 20.0  # Np per dB (amplitude)
RECEIVER_FLOOR_SCALE = 0.25
AXIAL_PULSE_SCALE = 0.7  # axial PSF sigma 0.38 -> 0.27 mm: the owner's finer radial speckle
INTERFACE_ENERGY_NORM = AXIAL_PULSE_SCALE**0.5
"""Gain of the interface echoes (specular sheets of gas and bone, bone surface sources): a shorter
pulse of the same spectral level carries ``1 / AXIAL_PULSE_SCALE`` times the energy, so the echo
amplitude of a thin interface is scaled with its square root: the integrated energy of a line
stays that of the reference pulse and only its thickness follows the pulse."""
BONE_SOURCE_PULSE_REFIT = 0.68
"""The bone surface sources (gradients of the impedance) answer the shorter pulse more strongly
than its energy gain (+10 dB at the p99 of the rib edge, +1.5 dB energy): their gain was refitted so
that the rib echo lies halfway between the former pulse and the shorter one (owner)."""
SOUND_SPEED_M_S = 1540.0  # soft tissue, for the wavelength of the element directivity
REVERB_FACE_REFLECTANCE = 0.3  # R_p: power reflectance of the probe face (lens, matching layers)
REVERB_ORDERS = 12  # copies per interface (the n-th has fallen by (rho R_p)^n)
REVERB_MIN_GAIN = 1e-5  # copies weaker than this (power, 50 dB) are dropped
REVERB_SOURCE_DEPTH_M = 0.05  # the chest wall: interfaces down to here are sources of copies
REVERB_SOURCES = 4  # per beam: the first gas or bone interface and the strongest steps before it
REVERB_MIN_RHO = 1e-3  # weaker steps of the impedance in the chest wall are not sources
"""Receiver noise of the fast variant relative to the preset (-6 dB): the deep subcostal field then
has a signal-to-noise ratio of +17 dB at 14-18 cm (the preset floor gave +4 to +7 dB: noise)."""
# the depth gain of the fast variant: one law for every view, the sonographer's TGC as an
# attenuation compensation. A base gain plus, along every beam, the excess of the two-way loss of
# the tissue over the reference medium (the medium the calibration is flat for), accumulated over
# the soft tissue and bone it crosses (gas adds none), at most 4 dB/cm: the gain never falls with
# depth, is flat in blood (no excess), and rises through the chest wall and the liver.
TGC_BASE_DB = 14.6  # base gain (dB) at the apex
TGC_MAX_DB_PER_CM = 4.0  # the steepest slope of a depth gain control


HAZE_DB = -21.0  # clutter-like background scatterers below the myocardial rms (all tissues, blood)
NOISE_SEED_STRIDE = 4  # preserve the acquisition seed sequence across sector counts
SUB_RAMP_DEG = 4.0  # feather width between two acquisitions (the seam sits midway)
CLOUD_MARGIN_RAD = 0.30  # extra angular extent of the cloud (kernel tails, tissue motion)
CLOUD_MARGIN_M = 0.02  # extra depth of the cloud
BIN_M = 0.002  # radial bin of the cloud generation
SLAB_WIDTHS = 1.0  # slab half thickness in 1/e widths: beam weight below -26 dB beyond
FLOW_PIXEL_M = 0.001  # finest demons level
FLOW_LEVELS = (4, 2, 1)
FLOW_ITERATIONS = (60, 40, 30)
FIELD_SMOOTH_M = 0.0007  # smoothing of the impedance before its gradient
DB_RANGE_TICKS = (0, -20, -40, -55)
DENSE_GROUPS = (
    ("myocardium",),
    ("blood",),
    ("fat", "pericardial_surface", "serous_fluid"),
    ("lung", "air"),
    ("valve", "vessel_wall", "vessel_unknown", "connective", "closure_unknown", "surround_unknown"),
)


# ------------------------------------------------------------------------------ acoustic tables
@dataclass
class Acoustics:
    """Per part-id lookup tables (65536) of the production roles, on the host."""

    alpha1: np.ndarray  # Np/m at the transmit frequency
    alpha2: np.ndarray  # Np/m at the harmonic receive frequency
    rms: np.ndarray  # diffuse_rms_relative
    log_z: np.ndarray  # ln(density * speed) of the role
    speed: np.ndarray  # sound speed (m/s) of the role
    myocardium: np.ndarray  # bool
    blood: np.ndarray  # bool
    no_interface: np.ndarray  # bool: lung, air (and ids that are not in the volume)
    air: np.ndarray  # bool: alpha at or above AIR_DB_CM (gas); with lung the start of a path
    bone: np.ndarray  # bool: the bone role of acoustic_materials
    myo_rms: float  # diffuse_rms_relative of the myocardium
    role_by_id: dict
    reference_np_m: tuple  # (ref1, ref2) Np/m of the protocol's reference medium
    sources: dict


def build_acoustics(parts, protocol_dict, transmit_hz, receive_hz, fat_override=FAT_OVERRIDE):
    from cardioforger.components import echo_view_us_layers as ul

    table = ul.acoustic_tables(parts, transmit_hz, fat_override=fat_override)
    # The calibrated plane scanner receives the second harmonic.
    if receive_hz != 2 * transmit_hz:
        raise ValueError("Plane B-mode requires second harmonic receive")
    to_np = 100.0 * NP_PER_DB
    n = len(table.rms)
    myo, blood, skip, air, bone = (np.zeros(n, bool) for _ in range(5))
    role_by_id = {}
    for row in table.rows:
        pid, role = row["id"], row["role"]
        role_by_id[pid] = row["us_role"]
        myo[pid] = role == "myocardium"
        blood[pid] = role == "blood"
        skip[pid] = role in ("lung", "air")
        bone[pid] = row["us_role"] == "bone"
        air[pid] = row["alpha_db_cm_at_f"] >= AIR_DB_CM
    law = protocol_dict["medium"]
    power = law.get("attenuation_power", 1.0)
    ref = tuple(
        law["attenuation_db_cm_mhz"] * (f / 1e6) ** power * to_np for f in (transmit_hz, receive_hz)
    )
    rms = table.rms.copy()
    myo_rms = float(rms[myo].max())
    rms[blood] = 0.0  # blood has no scatterers of its own: the weak background layer fills it
    return Acoustics(
        (table.alpha_db_cm * to_np).astype(np.float32),
        (table.alpha_return_db_cm * to_np).astype(np.float32),
        rms,
        table.log_z,
        table.speed,
        myo,
        blood,
        skip,
        air,
        bone,
        myo_rms,
        role_by_id,
        ref,
        {
            "tables": table.sources,
            "rows": len(table.rows),
            "fat_override_db_cm_mhz_exponent": fat_override,
        },
    )


def myocardial_mean_factor(anisotropy_db=21.3, model="yociss_fei_2021"):
    """Amplitude factor of the myocardium averaged (intensity) over uniformly distributed
    fibre/beam angles: the production law, as the fibers are not in the plane maps."""
    from cardioforger.imaging.us.anisotropy import anisotropy_factor

    c = torch.linspace(-1, 1, 4001, dtype=torch.float64)
    one = torch.stack([c, torch.zeros_like(c), (1 - c.square()).sqrt()], 1)
    beam = torch.tensor([[1.0, 0.0, 0.0]], dtype=torch.float64).expand_as(one)
    g = anisotropy_factor(one, beam, anisotropy_db, model)
    return float(g.square().mean().sqrt())


def gauss(x, sigma):
    """Separable Gaussian smoothing over the last two axes (replicate borders); sigma in pixels."""
    if sigma <= 0:
        return x
    n = max(1, math.ceil(3 * sigma))
    k = torch.exp(-0.5 * (torch.arange(-n, n + 1, device=x.device, dtype=x.dtype) / sigma) ** 2)
    k = k / k.sum()
    shape = x.shape
    y = x.reshape(-1, 1, *shape[-2:])
    y = F.conv2d(F.pad(y, (n, n, 0, 0), mode="replicate"), k.view(1, 1, 1, -1))
    y = F.conv2d(F.pad(y, (0, 0, n, n), mode="replicate"), k.view(1, 1, -1, 1))
    return y.reshape(shape)


def oriented_noise(white, angle, along_px, across_px, bank=12):
    """Unit-variance smooth noise (1, 1, H, W) whose correlation is elongated along ``angle``
    (H, W; radians in the image, from the x axis toward z): ``white`` filtered by anisotropic
    Gaussians (sigma ``along_px`` along, ``across_px`` across) at ``bank`` orientations, blended
    between the two nearest orientations of every pixel."""
    n = math.ceil(3 * max(along_px, across_px))
    ax = torch.arange(-n, n + 1, device=white.device, dtype=white.dtype)
    zz, xx = torch.meshgrid(ax, ax, indexing="ij")
    step = math.pi / bank
    kernels = []
    for k in range(bank):
        c, s_ = math.cos(k * step), math.sin(k * step)
        u, v = xx * c + zz * s_, -xx * s_ + zz * c
        kernel = torch.exp(-0.5 * ((u / along_px) ** 2 + (v / across_px) ** 2))
        kernel = kernel / kernel.square().sum().sqrt()
        kernels.append(kernel)
    # Correlate the whole bank with one transform of the padded noise.
    # The top-left H x W are valid samples, so circular wrap never reaches them.
    padded = F.pad(white, (n, n, n, n), mode="replicate")
    shape = tuple(next_fast_len(size, real=True) for size in padded.shape[-2:])
    signal = torch.fft.rfft2(padded[0], s=shape)
    filters = torch.fft.rfft2(torch.stack(kernels), s=shape)
    h, w = angle.shape
    stack = torch.fft.irfft2(signal * filters.conj(), s=shape)[:, :h, :w]
    pos = (angle % math.pi) / step
    lo = pos.floor().long() % bank
    hi = (lo + 1) % bank
    w_hi = pos - pos.floor()
    w_lo = 1 - w_hi
    pick = lambda idx: stack.gather(0, idx[None])[0]  # noqa: E731
    out = (w_lo * pick(lo) + w_hi * pick(hi)) / (w_lo**2 + w_hi**2).sqrt()
    return out[None, None]


def gradient(x):
    """Central differences (per pixel) of (..., H, W): returns (d/dx, d/dz)."""
    p = F.pad(x.reshape(-1, 1, *x.shape[-2:]), (1, 1, 1, 1), mode="replicate")
    gx = (p[..., 1:-1, 2:] - p[..., 1:-1, :-2]) / 2
    gz = (p[..., 2:, 1:-1] - p[..., :-2, 1:-1]) / 2
    return gx.reshape(x.shape), gz.reshape(x.shape)


def warp(image, flow):
    """``image(x + flow)``: image (B, C, H, W), flow (B, 2, H, W) (dx, dz) in pixels."""
    _b, _c, h, w = image.shape
    xs = torch.arange(w, device=image.device, dtype=image.dtype)[None, None]
    zs = torch.arange(h, device=image.device, dtype=image.dtype)[None, :, None]
    gx = (2 * (xs + flow[:, 0]) + 1) / w - 1
    gz = (2 * (zs + flow[:, 1]) + 1) / h - 1
    grid = torch.stack([gx, gz], -1)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="border", align_corners=False)


def demons(fixed, moving, levels=FLOW_LEVELS, iterations=FLOW_ITERATIONS, fluid=1.0, diffusion=1.5):
    """Flows ``v`` (B, 2, H, W, pixels) with ``moving(x + v(x)) ~ fixed(x)`` of every pair of the
    batches ``fixed``, ``moving`` (B, C, H, W): multi-channel demons (Thirion update with the
    gradient of the warped moving image, Gaussian-regularized) over a coarse-to-fine pyramid. The
    pairs are independent; they run as one batch."""
    batch, _c, h, w = fixed.shape
    flow = None
    for level, steps in zip(levels, iterations, strict=True):
        size = (max(8, math.ceil(h / level)), max(8, math.ceil(w / level)))
        f = F.interpolate(fixed, size=size, mode="area")
        m = F.interpolate(moving, size=size, mode="area")
        if flow is None:
            flow = torch.zeros(batch, 2, *size, device=fixed.device, dtype=fixed.dtype)
        else:
            old = flow.shape[-2:]
            flow = F.interpolate(flow, size=size, mode="bilinear", align_corners=False)
            flow = flow * torch.tensor(
                [size[1] / old[1], size[0] / old[0]], device=flow.device, dtype=flow.dtype
            ).view(1, 2, 1, 1)
        for _ in range(steps):
            warped = warp(m, flow)
            diff = warped - f
            gx, gz = gradient(warped)
            denominator = (gx.square() + gz.square() + diff.square()).sum(1) + 1e-6
            update = (
                -torch.stack([(diff * gx).sum(1), (diff * gz).sum(1)], 1) / denominator[:, None]
            )
            update = gauss(update, fluid)
            flow = gauss(flow + update, diffusion)
    return flow


def sample_field(field, x, z, x_left, z_top, width_m, height_m):
    """Bilinear samples of ``field`` (C, H, W) at the metre positions (x, z) (N,) -> (C, N)."""
    gx = 2 * (x - x_left) / width_m - 1
    gz = 2 * (z - z_top) / height_m - 1
    grid = torch.stack([gx, gz], -1)[None, None]
    out = F.grid_sample(
        field[None], grid, mode="bilinear", padding_mode="border", align_corners=False
    )
    return out[0, :, 0]


# ------------------------------------------------------------------------------ tissue motion
class Motion:
    """Lagrangian in-plane displacement of the first phase over the beat.

    ``features`` (T, C, H, W) are the smoothed role images of the phases on the image grid;
    ``displacement(t)`` is the displacement (metres, (2, H1, W1)) at phase ``t`` of the material
    points that lie on the coarse grid at phase 0, ``jacobian(t)`` the area change.
    """

    def __init__(self, features, x_left, z_top, width_m, height_m, closed=True, micro=None):
        t_count, _c, h, w = features.shape
        self.x_left, self.z_top, self.width_m, self.height_m = x_left, z_top, width_m, height_m
        size = (max(8, math.ceil(h * (height_m / h) / FLOW_PIXEL_M)),
                max(8, math.ceil(w * (width_m / w) / FLOW_PIXEL_M)))  # fmt: skip
        coarse = F.interpolate(features, size=size, mode="area")
        self.size = size
        self.pixel = (width_m / size[1], height_m / size[0])
        dev = features.device
        xs = (
            x_left + (torch.arange(size[1], device=dev, dtype=features.dtype) + 0.5) * self.pixel[0]
        )
        zs = z_top + (torch.arange(size[0], device=dev, dtype=features.dtype) + 0.5) * self.pixel[1]
        gz_, gx_ = torch.meshgrid(zs, xs, indexing="ij")
        position = torch.stack([gx_, gz_])  # (2, H1, W1) reference positions
        current = position.clone()
        track = [torch.zeros_like(position)]
        steps = t_count if closed else t_count - 1
        # the flow between every phase and the next, in pixels: moving(x+v) ~ fixed
        flows = demons(coarse[:steps], coarse[(torch.arange(steps) + 1) % t_count])
        for t in range(steps):
            v = flows[t]
            vm = torch.stack([v[0] * self.pixel[0], v[1] * self.pixel[1]])
            moved = sample_field(
                vm, current[0].reshape(-1), current[1].reshape(-1), x_left, z_top, width_m, height_m
            ).reshape(2, *size)
            current = current + moved
            track.append(current - position)
        if closed:  # the beat closes: spread the end residual linearly over the phases
            residual = track[-1]
            track = [u - residual * (t / t_count) for t, u in enumerate(track[:-1])]
        self.track = torch.stack(track)  # (T, 2, H1, W1)
        if micro is not None and micro[0] > 0:
            # slow random micro-motion of every tissue (probe contact, breathing, muscle tone): a
            # spatially smooth field (4 mm) that follows an AR(1) process in the frame index
            amp, rho, seed = micro
            rho = rho ** (REFERENCE_PHASES / t_count)
            gen = torch.Generator(device=dev).manual_seed(seed)
            noise = torch.randn(t_count, 2, *size, device=dev, generator=gen)
            noise = gauss(noise, 4e-3 / self.pixel[0])
            noise = noise / noise.std().clamp_min(1e-9)
            walk, cur = [], noise[0]
            for t in range(t_count):
                cur = noise[t] if t == 0 else rho * cur + math.sqrt(1 - rho * rho) * noise[t]
                walk.append(cur)
            self.track = self.track + amp * torch.stack(walk)
        self.position = position
        # The derivative and smoothing are spatial. Evaluate all phases together.
        ux, uz = self.track.unbind(1)
        dx, dz = self.pixel
        ax, az = gradient(ux)
        bx, bz = gradient(uz)
        j = (1 + ax / dx) * (1 + bz / dz) - (az / dz) * (bx / dx)
        self._jacobian = gauss(j.clamp(0.4, 2.5)[:, None], 1.5)

    def displacement(self, t):
        return self.track[t]

    def jacobian(self, t):
        return self._jacobian[t]

    def at(self, t, x, z):
        """Displacement (2, N) and Jacobian (N,) at the phase-0 positions (x, z)."""
        args = (x, z, self.x_left, self.z_top, self.width_m, self.height_m)
        d = sample_field(self.track[t], *args)
        j = sample_field(self.jacobian(t), *args)[0]
        return d, j


def role_features(ids, group_of, device):
    """(T, C, H, W) smoothed one-hot images of the role groups of the id images (T, H, W)."""
    g = group_of[ids]  # (T, H, W) group index (-1: none)
    c = len(DENSE_GROUPS)
    onehot = (g[:, None] == torch.arange(c, device=device)[None, :, None, None]).float()
    return gauss(onehot, 1.0)


# ------------------------------------------------------------------------------ the chief-ray path
def slab_recurrence(decay, segment):
    """``b[k] = b[k - 1] decay[k] + segment[k]`` along the first axis from ``b[-1] = 0`` (the
    ordered slab recurrence of ``integrate_segments``) as a scan: the affine maps ``b -> decay b +
    segment`` of the samples are composed in ``log2(n)`` doubling steps."""
    a, b = decay, segment
    shift = 1
    while shift < len(a):
        a, b = (
            torch.cat([a[:shift], a[shift:] * a[:-shift]]),
            torch.cat([b[:shift], a[shift:] * b[:-shift] + b[shift:]]),
        )
        shift *= 2
    return b


def path_log_factor(
    alpha1,
    alpha2,
    air,
    x,
    z,
    extent,
    depth_m,
    half_rad,
    ref,
    skip_m,
    step_m,
):
    """Sample a single point set. A frame shares one path sampler across its source sets."""
    sample = path_sampler(alpha1, alpha2, air, extent, depth_m, half_rad, ref, skip_m, step_m)
    return sample(x, z)


def path_sampler(alpha1, alpha2, air, extent, depth_m, half_rad, ref, skip_m, step_m):
    """Log of the production chief-ray material factor of the points (x, z) (tensors, metres).

    ``alpha1``/``alpha2`` (H, W) Np/m on the image pixels (fundamental, harmonic), ``air`` (H, W)
    bool (gas: lung and air), ``extent`` = (x_left, z_top, width_m, height_m) of the image, ``ref``
    the (ref1, ref2) Np/m of the reference medium. Polar lines from the apex, samples every
    ``step_m`` (midpoint rule), nothing before the first sample that is not gas (coupled probe, so
    diffuse tissue and every sheet start their path at the same sample) nor inside ``skip_m``; the
    value is that of ``MaterialPathAttenuation._factors`` for the harmonic receive:
    ``(ref2 L - A2) + 2 (ref1 L - A1) + ln(B / B_ref)``."""
    x_left, z_top, width_m, height_m = extent
    dev = alpha1.device
    n_r = math.ceil(depth_m / step_m)
    n_t = math.ceil(2 * half_rad * depth_m / step_m) + 1
    r = (torch.arange(n_r, device=dev, dtype=torch.float32) + 0.5) * step_m
    theta = torch.linspace(-half_rad, half_rad, n_t, device=dev)
    rr, tt = torch.meshgrid(r, theta, indexing="ij")  # (n_r, n_t)
    px, pz = (rr * tt.sin()).reshape(-1), (rr * tt.cos()).reshape(-1)
    s = sample_field(torch.stack([alpha1, alpha2]), px, pz, x_left, z_top, width_m, height_m)
    s = s.reshape(2, n_r, n_t)
    ix = ((px - x_left) / width_m * air.shape[1]).long().clamp(0, air.shape[1] - 1)
    iz = ((pz - z_top) / height_m * air.shape[0]).long().clamp(0, air.shape[0] - 1)
    tissue = (~air[iz, ix]).reshape(n_r, n_t)
    keep = (torch.cumsum(tissue.int(), 0) > 0) & (rr >= skip_m)  # coupled probe: no air before skin
    a1, a2 = (torch.where(keep, v, torch.zeros_like(v)) for v in s)
    length = keep.float() * step_m
    big_a1 = torch.cumsum(a1 * step_m, 0) - 0.5 * a1 * step_m
    big_a2 = torch.cumsum(a2 * step_m, 0) - 0.5 * a2 * step_m
    d = a2 - 2 * a1
    small = d.abs() < 1e-9
    safe = torch.where(small, torch.ones_like(d), d)
    segment = torch.where(small, length, -torch.expm1(-d * length) / safe)
    decay = torch.exp(-d * length)
    cum = torch.stack([big_a1, big_a2, slab_recurrence(decay, segment)])

    def sample(x, z):
        radius, angle = torch.hypot(x, z), torch.atan2(x, z)
        gi = (radius / step_m - 0.5).clamp(0, n_r - 1)
        gj = ((angle + half_rad) / (2 * half_rad) * (n_t - 1)).clamp(0, n_t - 1)
        grid = torch.stack([2 * gj / (n_t - 1) - 1, 2 * gi / (n_r - 1) - 1], -1)[None, None]
        out = F.grid_sample(
            cum[None], grid, mode="bilinear", padding_mode="border", align_corners=True
        )
        pa1, pa2, pb = out[0, :, 0].unbind(0)
        path = (radius - skip_m).clamp_min(0)
        ref1, ref2 = ref
        log_factor = (ref2 * path - pa2) + 2 * (ref1 * path - pa1)
        dref = ref2 - 2 * ref1
        bref = path if abs(dref) < 1e-9 else -torch.expm1(-dref * path) / dref
        ratio = torch.where(path > 0, pb / bref.clamp_min(1e-12), torch.ones_like(pb))
        build = torch.log(
            ratio.clamp_min(1e-30)
        )  # harmonic build-up of the medium re the reference
        return log_factor + build  # the production factor

    return sample


# ------------------------------------------------------------------------------ the scatterer cloud
def make_cloud(pool, psf, half_rad, depth_m, density_per_mm3, seed, device):
    """Scatterers of the elevation slab: positions (x, z) in the plane (metres), elevation y, and
    the fixed unit-normal draws. Uniform in the fan (with the motion margin) and in the slab of
    half thickness ``SLAB_WIDTHS`` 1/e beam widths at their depth; the beam weight itself is applied
    by the production deposit."""
    rng = np.random.default_rng(seed)
    theta_half = min(half_rad + CLOUD_MARGIN_RAD, math.pi / 2 - 0.05)
    edges = np.arange(0.001, depth_m + CLOUD_MARGIN_M + BIN_M, BIN_M)
    mid = 0.5 * (edges[:-1] + edges[1:])
    z = torch.as_tensor(mid, dtype=torch.float32, device=device)
    width = torch.maximum(psf.elevation.width(z), psf.receive_elevation.width(z)).cpu().numpy()
    half_slab = SLAB_WIDTHS * width
    volume_mm3 = 2 * theta_half * mid * BIN_M * 1e6 * (2 * half_slab * 1e3)
    counts = rng.poisson(density_per_mm3 * volume_mm3)
    return pool.submit(_sample_cloud, rng, counts, edges, theta_half, half_slab)


def _sample_cloud(rng, counts, edges, theta_half, half_slab):
    r_low, r_high = np.repeat(edges[:-1], counts), np.repeat(edges[1:], counts)
    r = np.sqrt(rng.random(counts.sum()) * (r_high**2 - r_low**2) + r_low**2)
    theta = (2 * rng.random(len(r)) - 1) * theta_half
    y = (2 * rng.random(len(r)) - 1) * np.repeat(half_slab, counts)
    draw = rng.standard_normal(len(r))
    return r * np.sin(theta), r * np.cos(theta), y, draw


class PlaneOwner:
    """The material owner of one frame as ``lung_clutter.build`` reads it: ``part_ids`` at probe
    positions (of an acquisition rotated by ``angle`` about the apex) and ``role_by_id``."""

    def __init__(self, ids, extent, role_by_id, angle=0.0):
        self.ids, self.extent, self.role_by_id, self.angle = ids, extent, role_by_id, angle
        self._lung_clutter_context = {}

    def part_ids(self, pixels):
        c, s = math.cos(self.angle), math.sin(self.angle)
        xr, zr = pixels[:, 0], pixels[:, 2]
        x, z = xr * c + zr * s, -xr * s + zr * c
        return nearest_ids(self.ids, x, z, self.extent)


def nearest_ids(ids, x, z, extent):
    x_left, z_top, width_m, height_m = extent
    h, w = ids.shape
    ix = ((x - x_left) / width_m * w).floor().long().clamp(0, w - 1)
    iz = ((z - z_top) / height_m * h).floor().long().clamp(0, h - 1)
    return ids[iz, ix]


def smoothstep(v):
    v = v.clamp(0, 1)
    return v * v * (3 - 2 * v)


def sub_sectors(sector_deg, acquisition_deg):
    """Rotation angles (degrees) of the acquisitions that cover a fan of ``sector_deg``."""
    if sector_deg <= acquisition_deg:
        return [0.0]
    reach = sector_deg / 2 - (acquisition_deg / 2 - SUB_RAMP_DEG / 2 - 2.0)
    return [-reach, reach]


# ------------------------------------------------------------------------------ the renderer
class DepthBeyondBank(ValueError):
    """A view is deeper than the PSF kernel bank (``MAX_VIEW_DEPTH_M``): its far band would be
    filled with noise, not imaged."""


def display_level(envelope, grids, exposure, gain_db, extra_gain_db, range_db):
    """Sample one acquisition on the display grid, then apply the unclipped dB law.

    Frames share the same sampling grid and are treated as channels.
    """
    amplitude = sum(
        F.grid_sample(envelope[None], grid, align_corners=True)[0] for grid in grids
    ) / len(grids)
    db = 20 * torch.log10(amplitude.clamp_min(1e-12) / exposure) + gain_db
    return 1 + (db + extra_gain_db) / range_db


class Renderer:
    """Production coherent-PSF formation on plane scenes; one scanner for all views and hearts."""

    def __init__(self, device="cuda:0", seed=1, interfaces=False):
        from cardioforger.components import echo_view_us_layers as ul
        from cardioforger.imaging.us import fast, noise
        from cardioforger.imaging.us.coherent_psf import CoherentPSF
        from cardioforger.imaging.us.engine import USEngine
        from cardioforger.imaging.us.protocol import USProtocol
        from cardioforger.imaging.us.psf_calibration import ensure_bank

        self.config, protocol, _ = ul.merged_preset()
        # the bank supports up to 22 cm; the pulse is AXIAL_PULSE_SCALE of the preset's duration
        # (a broader band, a shorter axial PSF)
        array = dict(protocol["array"])
        array["fractional_bandwidth"] = array["fractional_bandwidth"] / AXIAL_PULSE_SCALE
        protocol = dict(protocol, depth_m=MAX_VIEW_DEPTH_M, array=array)
        self.protocol_dict = protocol
        self.p = p = USProtocol.from_dict(protocol)
        fast.validate_protocol(p)
        self.device, self.seed, self.noise = torch.device(device), seed, noise
        self.engine = USEngine(p, device, defer_beamformer=True)
        bank, digest = ensure_bank(p, None)
        self.bank, self.digest = bank, digest
        self.psf = CoherentPSF(bank, p, device=device)
        self.supersample = 4  # sub-pixel samples of the polar image per display pixel
        self.coupling = False  # the production probe-coupling echo (gel/skin rings), off by default
        self.coupling_scale = 1.0
        self.coupling_rings = False  # gel/epidermis/dermis boundary rings of the production field
        self.clip = True
        self.extra_gain_db = 0.0
        self.rms_bilinear = True
        self.range_db = 55.0  # display range (the clinical scanners of the survey: 55 dB)
        self.law = dict(toe=0.15, knee=0.80)  # soft toe and shoulder of the gray law
        self.micro_mm, self.micro_rho = 0.08, 0.8  # random micro-motion of all tissue
        self.lateral_extra_mm = (
            (20, 40, 75, 120),
            (1.6, 1.07, 1.19, 1.9),
        )  # extra lateral PSF sigma (mm) at range (mm)
        self.speckle_filter = (
            0.3,
            0.5,
            1.0,
        )  # (sigma_mm, k_neg, dark_gain): light speckle reduction
        self.dark_level = 0.3  # linear level below which a region counts as dark (blood)
        self.pleura = dict(
            slide_mm=8.0,  # lung sliding: amplitude (mm) of the slide of the visceral pleura
            slide_period_s=4.0,  # ... and the respiratory period
            grain_mm=0.5,  # correlation length of the pleural roughness (reflectivity grain)
            grain_sigma=0.8,  # ln amplitude sigma of that roughness
            pulse_mm=1.5,  # lung pulse: displacement of the pleura at the heart, along its normal
            reach_mm=15.0,  # ... falling with this distance from the heart
        )
        # reverberation behind gas and bone interfaces (add_shadow_fill): copies of the profile in
        # front of the interface, each round trip keeping rho * R_p (no fitted constant)
        self.shadow_fill = dict(face_reflectance=REVERB_FACE_REFLECTANCE)
        self.near_fill = 112 / 255  # level of the speckle that fills the rows in front of near_m
        self.near_fill_mm, self.near_fill_rho = 0.45, 0.8
        self.near_fill_spread = (
            1.3  # of the log-Rayleigh spread: the speckle filter later takes its dark side
        )
        self.near_fill_m = (
            0.005,
            0.008,
        )  # full fill to here, feathered to the rendered rows by there
        self.use_tails = False  # the production lung clutter and chest-wall haze of the preset
        self.rms_set = {}  # diffuse rms set (not scaled) by role or part-name fragment
        self.strand_fibre = False  # fibers of papillary muscles and trabeculae along their axis
        self.strand_smooth_mm, self.strand_window_mm = 0.6, 2.5
        self.lateral_max_lines = (
            8.0  # widest extra lateral blur (lines): sigma_mm / (range x line step)
        )
        self.texture = {
            # fat: lobules and septa in layers parallel to the skin (sigma of ln rms, correlation
            # along and across the layer, mm; fitted to the speckle variance, axial correlation
            # and mean gray of the real subcostal near field)
            "Subcutaneous": (1.0, 2.0, 0.3),
            "wall_fat": (1.0, 2.0, 0.3),
            "muscle": (0.65, 2.0, 0.3),  # striations along the skeletal muscle layer
            "Liver": (
                0.6,
                1.0,
            ),  # lobular strength variation of the liver (sigma of ln, correlation mm)
            # the wall: strength variation elongated along the wall (fibers run along it): sigma of
            # ln rms, correlation sigma along and across (mm), mean power kept
            "myocardium": (0.5, 5.0, 1.2),
        }  # acoustic role -> (sigma of ln rms, correlation length mm): lobular texture
        self.rms_smooth_mm = (
            0.6  # Gaussian smoothing of the scatterer-strength map (label sharpness)
        )
        self.rms_scale = {
            # 0.4 x 0.175 = 0.07, the mean diffuse rms of the myocardium (0.25 x 0.5 x 0.56), for
            # the vessel wall and the leaflets
            "valve": 0.175,
            # The painted leaflets carry the connective role, separate from the valve mesh.
            "leaflet": 0.30,
            "vessel_wall": 0.175,
            # the outer tissue is not darker than the myocardium: epicardial fat and the connective
            # tissue of the mediastinum a little brighter, the pericardium (collagen) the brightest
            "epicardial_fat": 1.5,
            "Mediastinum": 1.5,
            "scene:pericardium": 3.0,
            "papillary": 0.45,
            "myocardium": 0.50,  # isotropic mean gray of the wall at that of the other soft tissue
        }  # diffuse rms factor by acoustic role or part-name fragment (study lever)
        self.muscle_rms_scale = 0.32  # skeletal muscle only, excluding papillary muscle
        self.valve_rms_boost = (
            1.0  # diffuse rms of the valve parts (leaflets, chordae) relative to their role
        )
        self.blood_noise = (
            None  # (level at 6 cm, level slope per cm, sigma mm): receiver-like noise
        )
        # mean power of the dark-region signal (coherent clutter, receiver noise) at the base gain
        # as a display level (1 = 0 dB), None: off; set so that dark regions read the 43-51 gray of
        # real clips at every depth
        self.floor_level = 0.12
        # coherent share of that power (Rician K = 6.7), fitted: the detail std of the dark
        # regions of real clips is 6-8 gray (13 for noise alone)
        self.noise_coherent_share = 0.87
        self.tissue_target = 100 / 255  # displayed tissue level the shadow fill is read at
        # specular boundary echoes of gas (lung, air) and bone surfaces, A-line reverberations
        self.spec = dict(
            gain=454.0,  # amplitude per unit |R| of the sheet (x INTERFACE_ENERGY_NORM: 380)
            profile_mm=0.15,  # Gaussian sigma across the sheet: pulse-limited (wavelength 0.39 mm)
            smooth_mm=2.75,  # Gaussian smoothing of the mask the surface and its normal come from
            smooth_frames=1.0,  # ... and over the beat (cyclic; frames of a 24-frame beat)
            valve_kind=0, valve_smooth_mm=0.4,  # leaflet/chordae sheet: smoothed-mask ridge
            valve_thickness_mm=1.0,  # a layer of this thickness in blood (faces of opposite sign)
            valve_roughness_um=20.0,  # rms roughness of the leaflet surface: diffuse share
            valve_gain=0.18,  # sheet amplitude fitted to thin-line brightness in EchoXFlow
            valve_curvature_mm=8.0,  # curvature radius of the leaflet: width of the lobe
            factor_offset_mm=0.3,  # path loss taken this far on the probe side of the surface
            grid_mm=0.12,  # sub-pixel spacing of the coherent sources over the surface
            theta0_deg=20.0, diffuse=0.4,  # |R| [(1 - d) exp(-(theta/theta0)^2) + d cos(theta)]
            bone_scale=0.25,  # of the bone echo (keeps the shadow dark)
            reverb_ratio=0.35, reverb_orders=1,  # A-line copies at 2x .. Nx the range; 1: off
        )  # fmt: skip
        self.tag = None  # output suffix override
        self.myo_density = None  # scatterers/mm3 of the myocardium (None: the preset's)
        # the receiver floor of the preset (-46 dB) times RECEIVER_FLOOR_SCALE; its complex Gaussian
        # noise is textured
        self.floor = noise.polar_sigma(self.engine, p.noise_floor_db) * RECEIVER_FLOOR_SCALE
        self.post = (
            noise.polar_post_gain_sigma(self.engine, p.noise_floor_post_gain_db)
            * RECEIVER_FLOOR_SCALE
        )
        self.anisotropy_db = 21.3
        self.myo_factor = myocardial_mean_factor(self.anisotropy_db)
        self.density = float(p.scatterers_per_mm3)
        # the interface sources (-gain 1/2 grad ln Z) are off by default for now (owner)
        self.interface_gain = float(p.surfaces.interface_gain) * float(p.realism.pressure_boundary)
        # the bone surface sources only (interfaces off) are toned down: at full gain the surface
        # leaks sidelobes into the shadow
        self.gain = (
            self.interface_gain * INTERFACE_ENERGY_NORM * BONE_SOURCE_PULSE_REFIT
        )  # the surface sources of bone (all tissues with interfaces=True)
        self.interfaces = interfaces  # False: the sources of the bone surfaces only
        self.haze_db = HAZE_DB

    # ---- per heart: tables on the device
    def set_acoustics(self, parts, fat_override=FAT_OVERRIDE):
        p = self.p
        a = build_acoustics(
            parts, self.protocol_dict, p.center_frequency_hz, p.receive_frequency_hz, fat_override
        )
        d = self.device
        self.parts_sha256 = contract.digest({str(k): v for k, v in parts.items()})
        self.fat_override = fat_override
        self.acoustics = a
        self.soft_log_z = float(a.log_z[a.myocardium][0])
        zs = math.exp(self.soft_log_z)
        zb = math.exp(float(a.log_z[a.bone][0])) if a.bone.any() else zs
        self.bone_reflection = (zb - zs) / (zb + zs)  # the amplitude reflection coefficient of bone
        self.tab = SimpleNamespace(
            alpha1=torch.as_tensor(a.alpha1, device=d),
            alpha2=torch.as_tensor(a.alpha2, device=d),
            rms=torch.as_tensor(a.rms, device=d),
            log_z=torch.as_tensor(a.log_z, device=d),
            myo=torch.as_tensor(a.myocardium, device=d),
            blood=torch.as_tensor(a.blood, device=d),
            skip=torch.as_tensor(a.no_interface, device=d),
            air=torch.as_tensor(a.air, device=d),
            bone=torch.as_tensor(a.bone, device=d),
        )
        self.tab.gas = self.tab.skip | self.tab.air  # lung and air: not the coupled start of a path
        valve = np.zeros_like(
            a.bone, dtype=bool
        )  # leaflets and chordae: the thin fibrous valve parts
        for key, row in parts.items():
            if row.get("role") == "valve" or any(w in row["name"] for w in ("leaflet", "chordae")):
                valve[int(key)] = True
        self.has_valves = bool(valve.any())
        self.tab.valve = torch.as_tensor(valve, device=d)
        roles = np.array([a.role_by_id.get(i) for i in range(len(valve))], dtype=object)
        z_valve, z_blood = (float(a.log_z[roles == name].mean()) for name in ("valve", "blood"))
        self.valve_reflectance = (
            math.tanh(0.5 * abs(z_valve - z_blood)) if self.has_valves else 0.0
        )  # |R| valve tissue against blood
        self.valve_speed = float(a.speed[roles == "valve"].mean()) if self.has_valves else 0.0
        self.tab.rms = torch.where(
            self.tab.valve, self.tab.rms * self.valve_rms_boost, self.tab.rms
        )  # fibrous leaflets scatter more
        for pid, role in a.role_by_id.items():
            if role == "muscle":
                self.tab.rms[pid] *= self.muscle_rms_scale
        for key, value in self.rms_set.items():
            for pid, row in parts.items():
                if a.role_by_id.get(int(pid)) == key or key in row["name"]:
                    self.tab.rms[int(pid)] = value
        for key, factor in self.rms_scale.items():  # role name or part-name fragment -> factor
            for pid, row in parts.items():
                if a.role_by_id.get(int(pid)) == key or key in row["name"]:
                    self.tab.rms[int(pid)] *= factor
        group = np.full(len(valve), -1, np.int64)
        for gi, roles in enumerate(DENSE_GROUPS):
            for row_id, role in a.role_by_id.items():
                if role in roles:
                    group[row_id] = gi
        self.group_of = torch.as_tensor(group, device=d)
        self.strand_ids = {
            int(pid): row["name"]
            for pid, row in parts.items()
            if a.role_by_id.get(int(pid)) == "myocardium"
            and any(w in row["name"] for w in ("papillary", "trabecul", "moderator"))
        }
        self.tex_sigma = {}  # correlation length (mm) -> sigma of ln rms by part id
        for key, (sigma, *corr) in self.texture.items():
            corr = corr[0] if len(corr) == 1 else tuple(corr)  # (along, across): oriented
            table = self.tex_sigma.setdefault(corr, torch.zeros_like(self.tab.rms))
            for pid, row in parts.items():
                if a.role_by_id.get(int(pid)) == key or (key != "muscle" and key in row["name"]):
                    table[int(pid)] = sigma

    def wall_direction(self, ids, sigma_by_id, pixel):
        """Angle (rad, in the image from the x axis toward z) of the long axis of the tissue of a
        section: the structure tensor of its smoothed mask gives the direction across the wall
        (the gradient of the mask); the long axis is perpendicular to it (the fibers run along
        the wall)."""
        m = sigma_by_id[ids].float()[None]
        gx, gz = gradient(gauss(m, 1.5 / (pixel * 1e3)))
        sj = 3.0 / (pixel * 1e3)
        jxx, jzz, jxz = (gauss(a, sj) for a in (gx * gx, gz * gz, gx * gz))
        across = 0.5 * torch.atan2(2 * jxz, jxx - jzz)  # direction of the gradient
        return (across + math.pi / 2)[0]

    def strand_fibres(self, fibre, ids, X, Z, pixel):
        """Fiber angle to the beam (deg) of the myocardial strands that carry no mesh fiber
        (papillary muscles, trabeculae): the fibers run along the strand axis. The axis is read from
        the plane section: the structure tensor of the strand mask gives the in-plane direction
        ``u`` and the coherence ``e`` (a long section: axis in the plane; a round one: axis out of
        the plane); with the beam ``b`` the cosine of the angle is ``e |u . b|``."""
        d = self.device
        strand = torch.zeros_like(self.tab.myo)
        for pid in self.strand_ids:
            strand[pid] = True
        m = strand[ids].float()
        sg = self.strand_smooth_mm / (pixel * 1e3)
        sj = self.strand_window_mm / (pixel * 1e3)
        sm = gauss(m, sg)
        gx, gz = gradient(sm)
        jxx, jzz, jxz = (gauss(a, sj) for a in (gx * gx, gz * gz, gx * gz))
        tr, det = jxx + jzz, jxx * jzz - jxz**2
        disc = (tr**2 / 4 - det).clamp_min(0).sqrt()
        l1, l2 = tr / 2 + disc, tr / 2 - disc
        coherence = ((l1 - l2) / (l1 + l2).clamp_min(1e-12)).clamp(0, 1)
        phi = 0.5 * torch.atan2(2 * jxz, jxx - jzz)  # direction of the gradient (across the strand)
        ux, uz = -torch.sin(phi), torch.cos(phi)  # the strand axis
        xs, zs = (torch.as_tensor(v, device=d, dtype=torch.float32) for v in (X, Z))
        r = torch.hypot(xs, zs).clamp_min(1e-6)
        cos_beam = (ux * xs / r + uz * zs / r).abs()
        angle = torch.rad2deg(torch.acos((coherence * cos_beam).clamp(0, 1)))
        fill = (m > 0.5) & ~torch.isfinite(fibre)
        return torch.where(fill, angle, fibre)

    # ---- one view
    def prepare_view(self, ids_np, probe, X, Z, pixel, seed, fibre=None):
        if probe.depth_m > MAX_VIEW_DEPTH_M + 1e-6:
            raise DepthBeyondBank(
                f"view depth {1000 * probe.depth_m:.0f} mm exceeds the PSF bank limit "
                f"{1000 * MAX_VIEW_DEPTH_M:.0f} mm (the view pose rule clamps to it)"
            )
        d = self.device
        ids = torch.as_tensor(ids_np, device=d).long()  # (T, H, W)
        h, w = ids.shape[1:]
        # the first 5 mm under the probe (skin, gel, coupling) are soft tissue, not lung or air:
        # the commonest soft id there, fixed over the beat
        near = torch.as_tensor(np.hypot(X, Z) < SKIN_SKIP_M, device=d)[None].expand_as(ids)
        soft_near = near & ~self.tab.air[ids]
        if soft_near.any():
            ids = torch.where(
                near & self.tab.air[ids], torch.bincount(ids[soft_near]).argmax(), ids
            )
        x_left, z_top = float(X[0, 0] - pixel / 2), float(Z[0, 0] - pixel / 2)
        extent = (x_left, z_top, w * pixel, h * pixel)
        half = math.radians(min(probe.sector_deg / 2, 89.0))
        view = SimpleNamespace(ids=ids, extent=extent, pixel=pixel, half=half, probe=probe)
        view.fibre = None if fibre is None else torch.as_tensor(fibre, device=d).float()
        if self.strand_fibre and view.fibre is not None:
            view.fibre = self.strand_fibres(view.fibre, ids, X, Z, pixel)
        # Sampling uses a private NumPy generator and is independent of tissue motion.
        # Upload on the caller's stream so consumers always see the finished cloud.
        with ThreadPoolExecutor(max_workers=1) as pool:
            cloud = make_cloud(
                pool, self.psf, half, min(probe.depth_m, self.p.depth_m), self.density, seed, d
            )
            feats = role_features(ids, self.group_of, d)
            view.motion = Motion(feats, *extent, micro=(self.micro_mm * 1e-3, self.micro_rho, seed))
            cx, cz, cy, draw = (
                torch.as_tensor(v, device=d, dtype=torch.float32) for v in cloud.result()
            )
        view.cloud = SimpleNamespace(x=cx, z=cz, y=cy, draw=draw, count=len(draw))
        view.seed = seed
        view.dt = 0.02  # frame interval (s), set by the driver
        if self.pleura["slide_mm"] or self.pleura["pulse_mm"]:
            gen = torch.Generator(device=d).manual_seed(seed + 31)
            white = torch.randn(1, 1, *ids.shape[1:], device=d, generator=gen)
            grain = gauss(white, self.pleura["grain_mm"] / (pixel * 1e3))
            view.pleura_grain = ((grain - grain.mean()) / grain.std())[0]
            heart = (
                self.tab.myo[ids] | self.tab.blood[ids]
            ).float()  # cardiac phase from the heart area
            area = heart.sum((1, 2))
            view.pulse_phase = 2 * (area - area.min()) / (area.max() - area.min()).clamp_min(1) - 1
            hw = gauss(heart.mean(0, keepdim=True), self.pleura["reach_mm"] / (pixel * 1e3))[0]
            view.pulse_weight = (hw / hw.max().clamp_min(1e-6)).clamp(0, 1)
        view.cloud.u = torch.rand(
            view.cloud.count, device=d, generator=torch.Generator(device=d).manual_seed(seed + 7)
        )
        view.grid = (X, Z)
        view.tex = {}  # unit-variance smooth random fields at the reference scatterer positions
        for corr in sorted(self.tex_sigma, key=str):
            key = corr if np.isscalar(corr) else corr[0] + 7 * corr[1]
            rng = torch.Generator(device=d).manual_seed(seed + 11 + int(key * 100))
            white = torch.randn(1, 1, *ids.shape[1:], device=d, generator=rng)
            if np.isscalar(corr):
                sm = gauss(white, corr / (pixel * 1e3))
            else:
                angle = self.wall_direction(ids[0], self.tex_sigma[corr] > 0, pixel)
                sm = oriented_noise(white, angle, corr[0] / (pixel * 1e3), corr[1] / (pixel * 1e3))
            sm = (sm - sm.mean()) / sm.std()
            view.tex[corr] = sample_field(sm[0], view.cloud.x, view.cloud.z, *extent)[0]
        view.grid = (X, Z)
        # display geometry: polar sample coordinates of the image pixels for every acquisition
        xs, zs = (
            torch.as_tensor(X, device=d, dtype=torch.float32),
            torch.as_tensor(Z, device=d, dtype=torch.float32),
        )
        view.steering = {}
        view.angles = [
            math.radians(a) for a in sub_sectors(probe.sector_deg, self.p.sector_angle_deg)
        ]
        view.display = []
        sub_half = math.radians(self.p.sector_angle_deg / 2)
        ramp = math.radians(SUB_RAMP_DEG)
        theta_view = torch.atan2(xs, zs)
        for k, alpha in enumerate(view.angles):
            c, s = math.cos(alpha), math.sin(alpha)
            xr, zr = xs * c - zs * s, xs * s + zs * c
            theta, radius = torch.atan2(xr, zr), torch.hypot(xr, zr)
            weight = (theta.abs() <= sub_half).float() * (radius <= self.p.depth_m)
            if len(view.angles) > 1:  # seam midway between the two axes, a narrow feather
                other = view.angles[1 - k]
                lead = (theta_view - other).abs() - (theta_view - alpha).abs()
                weight = weight * smoothstep(0.5 + lead / (2 * ramp))
            subs = []
            n = self.supersample
            for i in range(n):
                for j in range(n):  # sub-pixel samples: the lines converge towards the apex
                    dx, dz = ((j + 0.5) / n - 0.5) * pixel, ((i + 0.5) / n - 0.5) * pixel
                    xr2, zr2 = (xs + dx) * c - (zs + dz) * s, (xs + dx) * s + (zs + dz) * c
                    th2, rad2 = torch.atan2(xr2, zr2), torch.hypot(xr2, zr2)
                    gx = th2 / math.radians(self.p.sector_angle_deg / 2)
                    gy = (rad2 - self.r_start) / (self.p.depth_m - self.r_start) * 2 - 1
                    subs.append(torch.stack([gx, gy], -1)[None])
            view.display.append((subs, weight))
        return view

    def interface_field(self, ids, pixel):
        """(2, H, W) in-plane gradient of the smoothed ln Z (1/mm); lung and air carry none."""
        t = self.tab
        lz = t.log_z[ids]
        if (
            not self.interfaces
        ):  # only the bone surfaces carry sources, the soft tissue is one medium
            lz = torch.where(t.bone[ids], lz, self.soft_log_z)
        soft = (~t.skip[ids]).float()
        wide = 10.0
        fill = gauss((lz * soft)[None], wide)[0] / gauss(soft[None], wide)[0].clamp_min(1e-4)
        lz = torch.where(soft > 0, lz, fill)
        gx, gz = gradient(gauss(lz[None], FIELD_SMOOTH_M / pixel)[0])
        return torch.stack([gx, gz]) / (pixel * 1e3)

    @property
    def r_start(self):
        """Include any probe-surface rows in front of the acquired samples."""
        return self.p.near_m - self.lead_rows * self.radial_step

    @property
    def radial_step(self):
        return (self.p.depth_m - self.p.near_m) / (len(self.engine.polar_depth) - 1)

    @property
    def lead_rows(self):
        return round(self.p.near_m / self.radial_step) if self.coupling else 0

    def _display(self, envelope, view, k):
        """Apply optional probe coupling and project the log-compressed polar envelope."""
        p = self.p
        if self.coupling:
            from cardioforger.imaging.us.coupling import apply, power

            n = self.lead_rows
            if not hasattr(view, "coupling"):
                radial = self.engine.polar_depth
                lead = self.r_start + self.radial_step * torch.arange(
                    n, device=radial.device, dtype=radial.dtype
                )
                radial = torch.cat([lead[:, None].expand(-1, radial.shape[1]), radial])
                field = power(
                    radial,
                    envelope.shape[-1],
                    p.sector_angle_deg,
                    seed=p.coupling_seed,
                    rings=self.coupling_rings,
                )
                view.coupling = radial, field
            radial, field = view.coupling
            envelope = apply(
                F.pad(envelope, (0, 0, n, 0)),
                radial,
                p.sector_angle_deg,
                p.exposure_reference,
                p.coupling_strength * self.coupling_scale,
                field=field,
            )
        subs, weight = view.display[k]
        level = display_level(
            envelope[None], subs, p.exposure_reference, p.gain_db, self.extra_gain_db, self.range_db
        )[0]
        return (self.grey_law(level) if self.clip else level), weight

    def grey_law(self, level):
        """Gray in [0, 1] of the linear level (1 = 0 dB, 1 - 1/range_db per dB): linear, with a
        cubic toe below ``toe`` and a tanh shoulder above ``knee`` (the log-compressed top of the
        clinical maps)."""
        toe, knee = self.law["toe"], self.law["knee"]
        s_ = (level / toe).clamp(0, 1)
        low = toe * (2 * s_**2 - s_**3)
        h = 1 - knee
        high = knee + h * torch.tanh(((level - knee) / h).clamp_min(0))
        return torch.where(level < toe, low, torch.where(level > knee, high, level))

    def _steering_plan(self, field, alpha):
        """Build steering once per view angle for a polar field turned by ``alpha``
        from the array normal: the lateral beam width grows with 1 / cos(theta) (the extra
        Gaussian, in quadrature to the width of the normal beam) and the element directivity
        weights the round trip, ``(sinc(w sin(theta) / lambda) cos(theta))`` at the transmit and at
        the receive frequency (element width ``w`` = pitch). The receiver noise is added later."""
        p = self.p
        rows, lines = field.shape
        step = math.radians(p.sector_angle_deg) / (lines - 1)
        theta = alpha + (torch.arange(lines, device=field.device) - (lines - 1) / 2) * step
        cos_t = torch.cos(theta).clamp_min(0.05)
        r = torch.linspace(p.near_m, p.depth_m, rows, device=field.device)
        a, b, c = SPECKLE_LATERAL_MM
        base_mm = torch.clamp(a + b * r * 100, max=c) / 1.177  # sigma of the normal beam (mm)
        extra_mm = base_mm[:, None] * (1 / cos_t.square() - 1).sqrt()[None]
        weight = torch.ones_like(cos_t)
        for hz in (p.center_frequency_hz, p.receive_frequency_hz):
            weight = (
                weight * torch.sinc(p.pitch_m * torch.sin(theta) * hz / SOUND_SPEED_M_S) * cos_t
            )
        knots, values = self.lateral_extra_mm
        sigma_mm = torch.as_tensor(
            np.interp((r * 1e3).cpu().numpy(), knots, values),
            device=field.device,
            dtype=torch.float32,
        )
        sigma_mm = sigma_mm.clamp_min(0.05)[:, None].expand(rows, lines)
        sigma_mm = (sigma_mm.square() + extra_mm.square()).sqrt()
        sigma = (sigma_mm * 1e-3 / (r.clamp_min(1e-3) * step)[:, None]).clamp(
            0.05, self.lateral_max_lines
        )
        levels = [0.05, 0.6, 1.2, 2.4, 4.0, 8.0, 16.0, 32.0]
        levels = [v for v in levels if v < self.lateral_max_lines] + [self.lateral_max_lines]
        kernels = []
        for sg in levels:
            if sg < 0.1:
                kernels.append(None)
                continue
            n = max(1, math.ceil(3 * sg))
            k = torch.exp(-0.5 * (torch.arange(-n, n + 1, device=field.device) / sg) ** 2)
            k = (k / k.sum()).to(field.real.dtype)
            kernels.append(k.view(1, 1, -1))
        lv = torch.as_tensor(levels, device=field.device)
        idx = torch.bucketize(sigma, lv).clamp(1, len(levels) - 1)
        lo, hi = lv[idx - 1], lv[idx]
        w = ((sigma - lo) / (hi - lo)).clamp(0, 1)
        rr = torch.arange(rows, device=field.device)[:, None]
        ll = torch.arange(lines, device=field.device)[None]

        def apply(iq):
            both = torch.view_as_real(iq).permute(2, 0, 1).reshape(2 * rows, 1, lines)
            stack = []
            for kernel in kernels:
                if kernel is None:
                    stack.append(iq)
                    continue
                out = F.conv1d(both, kernel, padding=kernel.shape[-1] // 2)
                stack.append(
                    torch.view_as_complex(out.reshape(2, rows, lines).permute(1, 2, 0).contiguous())
                )
            stack = torch.stack(stack)
            blurred = stack[idx - 1, rr, ll] * (1 - w) + stack[idx, rr, ll] * w
            return blurred * weight.to(iq.real.dtype)[None]

        return apply

    @contextlib.contextmanager
    def tails(self, on):
        """Lung clutter and chest-wall haze of the protocol on or (``on=False``) off."""
        p, saved = self.engine.protocol, {}
        if not on:
            for key in ("lung_clutter_strength", "chest_wall_haze_strength"):
                saved[key] = getattr(p, key)
                object.__setattr__(p, key, 0.0)
        try:
            yield
        finally:
            for key, value in saved.items():
                object.__setattr__(p, key, value)

    def spec_masks(self, view, kind):
        """Smoothed gas / bone masks (T, H, W) of the view: Gaussian of ``smooth_mm`` in space and
        ``smooth_frames`` (frames, cyclic over the beat) in time, so the surface is smooth and does
        not stair or flicker from frame to frame."""
        key = (kind, self.spec["smooth_mm"], self.spec["smooth_frames"])
        cache = view.__dict__.setdefault("spec_cache", {})
        if key not in cache:
            mask = (self.tab.skip if kind == "gas" else self.tab.bone)[view.ids].float()
            m = gauss(mask, self.spec["smooth_mm"] / (view.pixel * 1e3))
            sf = self.spec["smooth_frames"] * view.ids.shape[0] / REFERENCE_PHASES
            if sf > 0:
                n = max(1, math.ceil(3 * sf))
                acc = torch.zeros_like(m)
                norm = 0.0
                for k in range(-n, n + 1):
                    w = math.exp(-0.5 * (k / sf) ** 2)
                    acc = acc + w * torch.roll(m, k, dims=0)
                    norm += w
                m = acc / norm
            cache[key] = m
        return cache[key]

    @staticmethod
    def _sheet_points(view, mask, off):
        """Place identical subpixel samples on selected valve and interface pixels."""
        iz, ix = mask.nonzero(as_tuple=True)
        if not len(ix):
            return None
        n = len(off)
        px = view.extent[0] + (ix.float() + 0.5) * view.pixel
        pz = view.extent[1] + (iz.float() + 0.5) * view.pixel
        sx = (px[:, None, None] + off[None, :, None]).expand(-1, n, n).reshape(-1)
        sz = (pz[:, None, None] + off[None, None, :]).expand(-1, n, n).reshape(-1)
        return sx, sz

    def _sheet_width_mm(self, z):
        z = z.clamp_min(1e-3)
        return torch.maximum(self.psf.elevation.width(z), self.psf.receive_elevation.width(z)) * 1e3

    def valve_sheet(self, view, t, off):
        """Specular sheet of the thin valve parts (leaflets, chordae): a ridge of the smoothed valve
        mask, so the sheet stays on the leaflet center whatever its thickness. The normal is the
        eigenvector of the most negative Hessian eigenvalue, the offset from the ridge a Newton
        step. The leaflet is a layer of ``valve_thickness_mm`` in blood: two pulse-limited faces of
        opposite sign (r (1 - exp(-2ikh)) at normal incidence) at the amplitude of the gas boundary
        (``gain`` per unit |R|) times the reflectance of valve tissue against blood from the
        impedance table (|R| = tanh(|ln Z_valve - ln Z_blood| / 2)), the spreading of a surface
        curved across the plane (radius ``valve_curvature_mm``) and the angle law of a rough, curved
        surface (below), with the unsigned cosine (a leaflet reflects from both sides)."""
        sp, n = self.spec, len(off)
        pixel_mm = view.pixel * 1e3
        sig, half_h = sp["profile_mm"], 0.5 * sp["valve_thickness_mm"]
        m = gauss(self.tab.valve[view.ids[t]].float()[None], sp["valve_smooth_mm"] / pixel_mm)
        gx, gz = gradient(m)
        hxx, hxz = gradient(gx)
        _, hzz = gradient(gz)
        points = self._sheet_points(view, m[0] > 0.02, off)
        if points is None:
            return None
        sx, sz = points
        f = sample_field(
            torch.stack([m[0], gx[0], gz[0], hxx[0], hxz[0], hzz[0]]), sx, sz, *view.extent
        )
        scale = 1 / pixel_mm  # per mm
        g1, g2, a, b, c = (
            f[1] * scale,
            f[2] * scale,
            f[3] * scale**2,
            f[4] * scale**2,
            f[5] * scale**2,
        )
        mean, diff = 0.5 * (a + c), torch.hypot(0.5 * (a - c), b)
        lam = mean - diff  # most negative eigenvalue: across the ridge
        nx, nz = b, lam - a  # its eigenvector, (b, lam - a)
        norm = torch.hypot(nx, nz).clamp_min(1e-12)
        nx, nz = nx / norm, nz / norm
        flat = norm < 1e-9  # a == lam and b == 0: take the x axis
        nx, nz = (
            torch.where(flat, torch.ones_like(nx), nx),
            torch.where(flat, torch.zeros_like(nz), nz),
        )
        dist = -(g1 * nx + g2 * nz) / lam.clamp(max=-1e-6)  # mm from the ridge center
        rad = torch.hypot(sx, sz).clamp_min(1e-6)
        cos = (nx * sx + nz * sz).div(rad).abs()
        theta = torch.acos(cos.clamp(0, 1))
        # the angle law of a rough, curved surface: the coherent (specular) share exp(-(2 k s
        # cos)^2) of a surface of rms roughness s (Rayleigh criterion; k at the receive frequency in
        # the leaflet) in a lobe of the diffraction width lambda / (pi w0) of the beam of lateral
        # width w at that range in quadrature with the spread w / R of the normal over a surface of
        # curvature radius R; the rest is diffuse (cos)
        lam_mm = self.valve_speed / float(self.p.receive_frequency_hz) * 1e3
        aperture_mm = self.p.elements * self.p.pitch_m * 1e3
        beam_mm = 1.2 * lam_mm * rad * 1e3 / aperture_mm  # lateral FWHM of the focused beam, mm
        theta0 = torch.hypot(
            lam_mm / (math.pi * beam_mm / 1.177), beam_mm / sp["valve_curvature_mm"]
        )
        coherent = torch.exp(-((4 * math.pi / lam_mm * sp["valve_roughness_um"] * 1e-3 * cos) ** 2))
        law = coherent * torch.exp(-((theta / theta0) ** 2)) + (1 - coherent) * cos

        # the leaflet is a layer of blood-valve-blood: its faces reflect with opposite sign
        # (r(1 - exp(-2ikh)) at normal incidence), each pulse-limited like the other sheets
        def face(offset):
            return torch.exp(-0.5 * ((dist - offset) / sig) ** 2) / (sig * math.sqrt(2 * math.pi))

        profile = face(half_h) - face(-half_h)
        on = (lam < -1e-4) & (dist.abs() < half_h + 3 * sig) & (f[0] > 0.02)
        width = self._sheet_width_mm(sz)
        # the leaflet is curved across the image plane as well: a cylinder of radius R reflects the
        # diverging beam of range z back with the amplitude factor 1 / sqrt(1 + 2 z / R)
        spread = 1 / torch.sqrt(1 + 2 * rad * 1e3 / sp["valve_curvature_mm"])
        amp = (
            sp["gain"] * sp["valve_gain"] * self.valve_reflectance * profile * law * spread
            * (pixel_mm / n) ** 2 * math.sqrt(math.pi) * width
        )  # fmt: skip
        sel = on.nonzero().flatten()
        return (
            sx[sel],
            sz[sel],
            amp[sel],
            sx[sel],
            sz[sel],
            torch.full_like(sel, sp["valve_kind"]),
        )

    def specular_rows(self, view, t, logf_fn):
        """Extra source rows of the frame: ``(x, y, z, amplitude, kind, factor)`` tensors on the
        image frame. The specular sheet on every probe-facing gas (lung, air) and bone boundary: a
        deterministic, dense sub-pixel sampling of the smooth surface (the normal is the gradient of
        the smoothed mask, the profile a Gaussian across it of ``profile_mm`` sigma) in the image
        plane, each source carrying its area share of the elevation-integrated amplitude, so the
        sheet is a coherent continuous line and only the diffuse tissue is random. Optionally the
        A-line reverberation copies (``reverb_ratio`` per repeat)."""
        sp, d = self.spec, self.device
        pixel_mm = view.pixel * 1e3
        n = max(1, math.ceil(pixel_mm / sp["grid_mm"]))
        off = ((torch.arange(n, device=d, dtype=torch.float32) + 0.5) / n - 0.5) * view.pixel
        theta0 = math.radians(sp["theta0_deg"])
        sigma = sp["profile_mm"]
        cols = []
        pl = self.pleura
        for kindname, reflect in (("gas", -1.0), ("bone", self.bone_reflection * sp["bone_scale"])):
            m = self.spec_masks(view, kindname)[t][None]
            gx, gz = gradient(m)
            mag = torch.hypot(gx, gz)[0] / pixel_mm  # per mm
            dist_px = (m[0] - 0.5) / mag.clamp_min(1e-9)
            band = (mag > 0.05) & (dist_px.abs() < 4 * sigma + 1.5 * pixel_mm)
            points = self._sheet_points(view, band, off)
            if points is None:
                continue
            sx, sz = points
            f = sample_field(torch.stack([m[0], gx[0], gz[0]]), sx, sz, *view.extent)
            mg = torch.hypot(f[1], f[2]).clamp_min(1e-9)
            nx, nz = f[1] / mg, f[2] / mg  # unit normal into the gas / bone
            grain = None
            if kindname == "gas" and (pl["slide_mm"] or pl["pulse_mm"]):
                if pl[
                    "pulse_mm"
                ]:  # the lung edge is pushed by the beating heart (along the normal)
                    w = sample_field(view.pulse_weight[None], sx, sz, *view.extent)[0]
                    push = pl["pulse_mm"] * 1e-3 * view.pulse_phase[t] * w
                    sx, sz = sx + nx * push, sz + nz * push
                if pl[
                    "slide_mm"
                ]:  # the visceral pleura slides along the parietal one: the grain moves
                    phase = 2 * math.pi * t * view.dt / pl["slide_period_s"]
                    shift = pl["slide_mm"] * 1e-3 * math.sin(phase)
                    gf = view.pleura_grain
                    tx, tz = -nz, nx
                    gval = sample_field(gf, sx + tx * shift, sz + tz * shift, *view.extent)[0]
                    grain = torch.exp(pl["grain_sigma"] * gval - pl["grain_sigma"] ** 2)
            rad = torch.hypot(sx, sz).clamp_min(1e-6)
            cos = nx * sx / rad + nz * sz / rad
            dist = (f[0] - 0.5) / (mg / pixel_mm)  # mm from the half-level surface
            profile = torch.exp(-0.5 * (dist / sigma) ** 2) / (sigma * math.sqrt(2 * math.pi))
            theta = torch.acos(cos.clamp(-1, 1))
            law = (1 - sp["diffuse"]) * torch.exp(-((theta / theta0) ** 2)) + sp["diffuse"] * cos
            on = (cos > 0) & (mg / pixel_mm > 0.05) & (dist.abs() < 4 * sigma)
            width = self._sheet_width_mm(sz)
            amp = (
                reflect
                * sp["gain"]
                * INTERFACE_ENERGY_NORM
                * profile
                * law
                * (pixel_mm / n) ** 2
                * math.sqrt(math.pi)
                * width
            )
            if grain is not None:
                amp = amp * grain
            sel = on.nonzero().flatten()
            back = (dist[sel] + sp["factor_offset_mm"]) * 1e-3  # to the probe side of the surface
            cols.append(
                (
                    sx[sel],
                    sz[sel],
                    amp[sel],
                    sx[sel] - nx[sel] * back,
                    sz[sel] - nz[sel] * back,
                    torch.full_like(sel, 2),
                )
            )
        if self.has_valves:
            valve = self.valve_sheet(view, t, off)
            if valve is not None:
                cols.append(valve)
        if not cols:
            return None
        sx, sz, amp, fx, fz, knd = (torch.cat(c) for c in zip(*cols, strict=False))
        # the loss along the path to the surface itself (soft side), not into the gas or bone
        lf = logf_fn(fx, fz).clamp(-40.0, 0.0)  # extra round trips only lose
        direct = (sx, torch.zeros_like(sx), sz, amp, knd, lf.exp())
        orders = int(sp["reverb_orders"])
        if orders <= 1:
            return direct
        rows = [direct]
        rng = torch.hypot(sx, sz)
        for k in range(2, orders + 1):
            ok = (k * rng < min(view.probe.depth_m, self.p.depth_m)).nonzero().flatten()
            rows.append(
                (
                    k * sx[ok],
                    torch.zeros_like(sx[ok]),
                    k * sz[ok],
                    amp[ok] * sp["reverb_ratio"] ** (k - 1),
                    torch.full_like(ok, 2),
                    (k * lf[ok]).exp(),
                )
            )
        return tuple(torch.cat(c) for c in zip(*rows, strict=False))

    @torch.no_grad()
    def _frame_sources(self, view, t, rms_tables):
        """Move the cloud and apply tissue and path factors once, before steering.
        Return just the source rows so temporary per-scatterer arrays can be released."""
        p, a, tab, d = self.p, self.acoustics, self.tab, self.device
        cloud, ids = view.cloud, view.ids[t]
        du, jac = view.motion.at(t, cloud.x, cloud.z)
        x, z = cloud.x + du[0], cloud.z + du[1]
        owner_ids = nearest_ids(ids, x, z, view.extent)
        gen = torch.Generator(device=d).manual_seed(view.seed * 1000 + t)
        fresh = torch.randn(cloud.count, device=d, generator=gen)
        is_blood = tab.blood[owner_ids]
        is_myo = tab.myo[owner_ids]
        draw = torch.where(is_blood, fresh, cloud.draw)
        density = x.new_tensor(self.density)
        thin = None
        if self.myo_density is not None:  # sparser myocardial scatterers, the same mean power
            density = torch.where(is_myo, torch.full_like(x, self.myo_density), density)
            thin = ~is_myo | (cloud.u < self.myo_density / self.density)
        if self.rms_bilinear:  # no jump of the scatterer strength when it crosses a label pixel
            rmap = rms_tables[:, ids].float()
            if self.rms_smooth_mm > 0:
                rmap = gauss(rmap, self.rms_smooth_mm / (view.pixel * 1e3))
            rms = sample_field(rmap, x, z, *view.extent)
        else:
            rms = rms_tables[:, owner_ids]
        texture = 1.0
        if self.tex_sigma:  # lobular strength variation of chest-wall tissue (mean 1)
            lognorm = torch.zeros_like(x)
            for corr, sigma_by_id in self.tex_sigma.items():
                sigma = sigma_by_id[owner_ids]
                lognorm = (
                    lognorm + sigma * view.tex[corr] - sigma**2
                )  # mean power of the cloud kept
            texture = lognorm.exp()
            rms = rms * texture
        amplitude = rms * draw / density.sqrt() * jac.sqrt()
        if thin is not None:
            amplitude = torch.where(thin, amplitude, torch.zeros_like(amplitude))
        factor_myo = self.myo_factor
        if view.fibre is not None:  # the fiber of the mesh element, carried to this frame
            angle = nearest_ids(view.fibre[t], x, z, view.extent)
            known = torch.isfinite(angle)
            c2 = torch.cos(torch.deg2rad(angle.nan_to_num(0.0))).square().clamp(0, 1)
            loss = (14.2 - 14.2 * (1 - c2).pow(3) + 7.1 * c2.pow(3)) / 21.3  # yociss_fei_2021
            factor_myo = torch.where(known, 10 ** (-(self.anisotropy_db / 20) * loss), factor_myo)
        amplitude = torch.where(is_myo, amplitude * factor_myo, amplitude)
        amplitude, *diffuse = amplitude.unbind()
        # weak incoherent background scatterers everywhere (blood has none of its own), redrawn;
        # added to the amplitude below, after the path factor is known
        haze = a.myo_rms * 10 ** (self.haze_db / 20) / math.sqrt(self.density)
        fresh2 = torch.randn(cloud.count, device=d, generator=gen)
        # (the background scatterers follow the strength texture of their tissue)
        haze_amplitude = torch.where(tab.air[owner_ids], 0.0, haze * texture * fresh2)
        # chief-ray material factor of the production harmonic path
        sample_path = path_sampler(
            tab.alpha1[ids], tab.alpha2[ids], tab.gas[ids], view.extent,
            min(view.probe.depth_m, p.depth_m) + CLOUD_MARGIN_M,
            min(view.half + CLOUD_MARGIN_RAD, math.pi / 2 - 0.05),
            a.reference_np_m, 0.0, view.pixel,
        )  # fmt: skip
        log_factor = sample_path(x, z)
        factor = log_factor.clamp(-40.0, 20.0).exp()  # a bone shadow is black, not NaN
        # the haze is clutter formed in the near field, not backscatter of the depth it appears at:
        # it takes the losses of the path (a shadow stays dark) but not the gain over the reference
        # medium that a long path through blood gives to the echo behind it
        amplitude = (
            amplitude
            + haze_amplitude * (log_factor.clamp(-40.0, 0.0) - log_factor.clamp(-40.0, 20.0)).exp()
        )
        grad = sample_field(self.interface_field(ids, view.pixel), x, z, *view.extent)  # (2, N)
        wx = -self.gain * 0.5 * grad[0] / self.density
        wz = -self.gain * 0.5 * grad[1] / self.density
        extra = self.specular_rows(view, t, sample_path)
        kind = is_myo.long()
        rows = x, cloud.y, z, amplitude, kind, factor, wx, wz
        if extra is not None:
            zero = torch.zeros_like(extra[0])
            rows = tuple(torch.cat(pair) for pair in zip(rows, (*extra, zero, zero), strict=True))
        # Isolated diffuse responses share motion and path losses. Haze, directed
        # reflections and specular sheets occur only in the ordinary signal.
        sources = [rows]
        for values in diffuse:
            i = values.nonzero().flatten()
            zero = x.new_zeros(len(i))
            sources.append((x[i], cloud.y[i], z[i], values[i], kind[i], factor[i], zero, zero))
        return sources

    def _steered_field(self, view, ids, sources, alpha):
        """Project diffuse and surface sources into one steered acquisition."""
        x, y, z, amplitude, kind, factor, wx, wz = sources
        c, s = math.cos(alpha), math.sin(alpha)
        xr, zr = x * c - z * s, x * s + z * c
        near = (torch.atan2(xr, zr).abs() < math.radians(self.p.sector_angle_deg / 2) + 0.15) & (
            zr > 0
        )
        keep = near.nonzero().flatten()
        wx, wz = wx[keep], wz[keep]
        owner = PlaneOwner(ids, view.extent, self.acoustics.role_by_id, alpha)
        frame = SimpleNamespace(
            q=torch.stack([xr[keep], y[keep], zr[keep]], -1),
            mask=kind[keep],
            source_A=amplitude[keep],
            source_W=torch.stack([wx * c - wz * s, torch.zeros_like(wx), wx * s + wz * c], -1),
            operator=SimpleNamespace(shadow_provider=owner),
            engine=self.engine,
        )
        rows_f = factor[keep]
        field, _ = self.psf.coherent_field(frame, source_factor=rows_f)
        return field, owner

    def _acquire(self, view, t, k, sources, noise):
        alpha = view.angles[k]
        field, owner = self._steered_field(view, view.ids[t], sources, alpha)
        if k not in view.steering:
            view.steering[k] = self._steering_plan(field, alpha)
        field = view.steering[k](field)
        with self.tails(self.use_tails):
            return self.psf.envelope_from_field(field, self.engine, owner, noise_iq=noise)

    def acquisitions(self, view, t, rms_tables):
        """Yield the ordinary acquisition and any requested diffuse responses per angle."""
        base, *diffuse = self._frame_sources(view, t, rms_tables)
        for k in range(len(view.angles)):
            gen = self.noise.frame_generator(self.seed, t * NOISE_SEED_STRIDE + k, self.device)
            noise = self.noise.polar(self.engine, gen, self.floor)
            noise = noise + self.noise.polar(self.engine, gen, self.post)
            polar, envelope, _ = self._acquire(view, t, k, base, noise)
            responses = [self._acquire(view, t, k, rows, 0.0)[0] for rows in diffuse]
            yield polar, envelope, noise, responses

    def render_frame(self, view, t):
        grey = torch.zeros_like(view.ids[t], dtype=torch.float32)
        total = torch.zeros_like(grey)
        for k, (_, envelope, _, _) in enumerate(self.acquisitions(view, t, self.tab.rms[None])):
            g, weight = self._display(envelope, view, k)
            grey += g * weight
            total += weight
        return torch.where(total > 0, grey / total.clamp_min(1e-6), torch.zeros_like(grey))


# ------------------------------------------------------------------------------ pictures
def compose_bmode(grey, mask, size, db_width):
    """RGB frames (T, H, W, 3) on the canvas of the label movie: the same image position, the
    fan outline (``mask``, the fan of the maps' grid) as background outside, one small dB scale at
    the lower left, no other text."""
    from PIL import Image, ImageDraw

    from cardioforger.components import echo_view_anatomy as ea

    margin, header = 12, 46
    canvas_w, canvas_h = size
    height = mask.shape[0]
    bar_w, bar_h = 180, 8
    y0 = header + height + 14
    ramp = np.repeat(np.linspace(0, 255, bar_w).astype(np.uint8)[None], bar_h, 0)
    bar = np.stack([ramp] * 3, -1)
    out = []
    for g in grey:
        picture = np.repeat((np.clip(g, 0, 1) * 255).astype(np.uint8)[..., None], 3, -1)
        picture[~mask] = ea.BACKGROUND
        image = Image.new("RGB", (canvas_w, canvas_h), ea.BACKGROUND)
        image.paste(Image.fromarray(picture), (margin, header))
        image.paste(Image.fromarray(bar), (margin, y0))
        d = ImageDraw.Draw(image)
        for tick in DB_RANGE_TICKS:
            x = margin + (tick / db_width + 1) * (bar_w - 1)
            d.line((x, y0 + bar_h, x, y0 + bar_h + 3), fill=(177, 191, 207))
            d.text((x, y0 + bar_h + 3), f"{tick}", (237, 243, 251), font=ea.font(10), anchor="ma")
        d.text((margin + bar_w + 8, y0 - 3), "dB", (177, 191, 207), font=ea.font(11))
        out.append(np.asarray(image))
    return np.stack(out)


# ------------------------------------------------------------------------------ driver
# the speckle of the ring-down fill: sigma of the field along the beam (tissue gray ACF HWHM 0.45)
SPECKLE_AXIAL_MM = 0.27
# HWHM of the tissue gray ACF across the beams, a + b z_cm up to c (mm)
SPECKLE_LATERAL_MM = (0.55, 0.11, 1.9)


# ------------------------------------------------------------------------------ finishing a beat
# The finishing of a beat (attenuation-compensating depth gain, aberration clutter, ring-down fill,
# near-field and dark-region fills, speckle filter, gray law) runs on the device on whole beats. The
# helpers are the ``scipy.ndimage`` operations it needs on tensors (Gaussian filters with reflected
# borders, ``map_coordinates`` at fixed coordinates); the random fields are the numpy streams of the
# seed of each stage (the draws of the frames in order), drawn on worker threads while the device
# works.
FINISH_CHUNK = 8  # frames finished at a time (bounds the device memory of the stages)


def reflect_index(n, radius, device):
    """Source indices of the border extension ``d c b a | a b c d | d c b a`` of ``n`` samples by
    ``radius`` on both sides (``scipy.ndimage`` mode "reflect")."""
    index = torch.arange(-radius, n + radius, device=device)
    m = torch.remainder(index, 2 * n)
    return torch.where(m < n, m, 2 * n - 1 - m)


def gaussian_bank(x, sigmas, dim, truncate=4.0):
    """``scipy.ndimage.gaussian_filter1d(x, s, axis=dim)`` for every ``s`` of ``sigmas`` at once
    (reflected borders, kernel cut at ``truncate`` sigma): ``(len(sigmas), *x.shape)``."""
    dim = dim % x.ndim
    radii = [int(truncate * s + 0.5) for s in sigmas]
    reach = max(radii)
    kernels = torch.zeros(len(sigmas), 2 * reach + 1, dtype=torch.float64)
    for i, (s, r) in enumerate(zip(sigmas, radii, strict=True)):
        k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float64) / s) ** 2) if r else None
        kernels[i, reach - r : reach + r + 1] = k / k.sum() if r else 1.0
    x = x.movedim(dim, -1)
    lead, n = x.shape[:-1], x.shape[-1]
    padded = x.reshape(-1, 1, n).index_select(-1, reflect_index(n, reach, x.device))
    y = F.conv1d(padded, kernels.to(device=x.device, dtype=x.dtype)[:, None])  # (N, S, n)
    return y.reshape(*lead, len(sigmas), n).movedim(-2, 0).movedim(-1, dim + 1)


def gaussian_filter(x, sigmas, dims=(-2, -1)):
    """``scipy.ndimage.gaussian_filter`` over the axes ``dims`` (one sigma each)."""
    for sigma, dim in zip(sigmas, dims, strict=True):
        if sigma > 1e-15:
            x = gaussian_bank(x, [sigma], dim)[0]
    return x


class Resampler:
    """``scipy.ndimage.map_coordinates(field, [rows, cols], order=1, mode="nearest")`` at fixed
    coordinates for any number of fields ``(..., h, w)`` of that shape: ``(..., *rows.shape)``."""

    def __init__(self, rows, cols, shape, device):
        h, w = shape
        r, c = (
            torch.as_tensor(v, dtype=torch.float64, device=device).clamp(0, n - 1)
            for v, n in ((rows, h), (cols, w))
        )
        i0, j0 = r.floor().clamp(max=max(h - 2, 0)), c.floor().clamp(max=max(w - 2, 0))
        fr, fc = r - i0, c - j0
        i0, j0 = i0.long(), j0.long()
        i1, j1 = (i0 + 1).clamp(max=h - 1), (j0 + 1).clamp(max=w - 1)
        self.shape = tuple(r.shape)
        self.index = torch.stack([i0 * w + j0, i0 * w + j1, i1 * w + j0, i1 * w + j1]).reshape(
            4, -1
        )
        self.weight = torch.stack(
            [(1 - fr) * (1 - fc), (1 - fr) * fc, fr * (1 - fc), fr * fc]
        ).reshape(4, -1)

    def __call__(self, field):
        flat = field.flatten(-2).double()
        out = sum(flat[..., self.index[k]] * self.weight[k] for k in range(4))
        return out.reshape(*field.shape[:-2], *self.shape).to(field.dtype)


def nearest_index(rows, cols, shape, device):
    """Flat indices of ``map_coordinates(..., order=0, mode="nearest")``: the pixel nearest to
    every (row, col)."""
    h, w = shape
    r = torch.as_tensor(np.asarray(rows, np.float64), device=device).clamp(0, h - 1)
    c = torch.as_tensor(np.asarray(cols, np.float64), device=device).clamp(0, w - 1)
    return ((r + 0.5).floor().long() * w + (c + 0.5).floor().long()).reshape(-1)


def polar_speckle_grain(zmax, half_deg):
    """Complex Gaussian noise on a polar grid with the correlation of the tissue speckle: the axial
    pulse width and the lateral beam width of every depth (rows of the beams widen with depth, so
    the grain is elongated along the arcs in the far field). ``form(white)`` takes standard normal
    fields ``(B, rows, beams)`` (rows = range, columns = beams) and returns the unit-power
    components of that grain; the grid steps are ``dr`` (m) and ``dth`` (rad), ``shape`` the
    field."""
    dr, dth = 0.0002, math.radians(0.3)
    nr = int(zmax / dr) + 2
    nb = 2 * int(math.radians(half_deg) / dth) + 3
    z_cm = np.arange(nr) * dr * 100
    a, b, c = SPECKLE_LATERAL_MM
    sigma_mm = np.minimum(a + b * z_cm, c) / 1.177
    sigma_b = np.clip(sigma_mm * 1e-3 / (np.maximum(z_cm * 1e-2, 1e-3) * dth), 0.3, 12.0)
    levels = np.unique(np.round(np.geomspace(sigma_b.min(), sigma_b.max(), 7), 3))
    pos = np.interp(sigma_b, levels, np.arange(len(levels)))
    lo = np.clip(np.floor(pos).astype(int), 0, max(len(levels) - 2, 0))
    w = pos - lo

    def form(white):
        white = gaussian_bank(white, [SPECKLE_AXIAL_MM * 1e-3 / dr], 1)[0]
        stack = gaussian_bank(white, [float(s_) for s_ in levels], 2)  # (levels, B, rows, beams)
        if len(levels) == 1:
            out = stack[0]
        else:
            below = torch.as_tensor(lo, device=white.device)[None, None, :, None]
            below = below.expand(1, *white.shape[:2], white.shape[2])
            weight = torch.as_tensor(w, device=white.device, dtype=white.dtype)[None, :, None]
            out = (1 - weight) * stack.gather(0, below)[0] + weight * stack.gather(0, below + 1)[0]
        return out / torch.sqrt(out.square().mean(-1, keepdim=True) + 1e-30)

    return SimpleNamespace(form=form, dr=dr, dth=dth, shape=(nr, nb))


ABERRATION_FOCI_M = (0.04, 0.08, 0.12, 0.16, 0.20)  # true depths at which the kernel is formed
ABERRATION_PAD = 2048  # samples of the zero-padded aperture spectrum


def apodization_window(name, normalized, tukey_alpha):
    """Weights of ``apodization.window`` for a numpy array."""
    from cardioforger.imaging.us import apodization

    return apodization.window(name, torch.as_tensor(normalized), tukey_alpha).numpy()


def aberration_kernels(renderer, travel, wall_depth, foci, nb, dtheta):
    """Side-lobe kernels (frames, len(foci), nb, nb) of the two-way beam through the aberrating
    chest wall minus those of the ideal array: ``K[k, b, b']`` is the power (relative to the ideal
    main lobe) that a source in the direction of beam b' sends into beam b at focus ``foci[k]``,
    and ``loss[k, b]`` the fraction of the main-lobe energy that leaves the main lobe (``K``
    outside it, summed, over the main-lobe sum of the ideal beam). ``travel[:, b]`` is the extra
    one-way travel time (s) of the wall of beam b against the reference speed, ``wall_depth[:, b]``
    its thickness (m), of every frame (tensors on the device). The ray of the element at ``x`` to
    the focus crosses the wall at the beam angle offset ``x (1 - z_w / F) / z_w`` (the beams next
    to beam b carry the wall of that ray), obliquely (``1 / cos`` of its angle): the delay screen
    of the aperture. Transmit (rectangular, ``center_frequency_hz``) and receive
    (``receive_apodization``, ``receive_frequency_hz``) see the same delays; the dynamic receive
    aperture is ``receive_f_number``."""
    p, dev = renderer.p, travel.device
    c0 = p.speed_of_sound_m_s
    n_el, pitch, pad = p.elements, p.pitch_m, ABERRATION_PAD
    x = (np.arange(n_el) - (n_el - 1) / 2) * pitch
    f_tx = p.transmit_f_number if p.transmit_f_number > 0 else p.receive_f_number
    foci = np.asarray(foci, float)
    k_count = len(foci)
    beam = np.arange(nb)
    u = np.sin((beam[:, None] - beam[None, :]) * dtheta)  # b - b'
    to = lambda v: torch.as_tensor(np.asarray(v), device=dev, dtype=torch.float64)  # noqa: E731
    ways = []
    for freq, f_number, window in (
        (p.center_frequency_hz, f_tx, "rectangular"),
        (p.receive_frequency_hz, p.receive_f_number, p.receive_apodization),
    ):
        half = np.maximum(np.minimum(foci / (2 * f_number), n_el * pitch / 2), pitch)
        w = np.stack(
            [
                apodization_window(window, np.abs(x) / h, p.receive_tukey_alpha) * (np.abs(x) <= h)
                for h in half
            ]
        )
        lam = c0 / freq
        # the bins of the shifted spectrum are ``u_f = (m - pad / 2) lam / (pad pitch)``; the
        # kernel reads it at sin(b - b') (linear, zero outside): bins and weights of the pairs
        position = u / (lam / (pad * pitch)) + pad / 2
        valid = (u >= -pad / 2 * lam / (pad * pitch)) & (u <= (pad / 2 - 1) * lam / (pad * pitch))
        below = np.clip(np.floor(position).astype(int), 0, pad - 2)
        ways.append(
            SimpleNamespace(
                freq=freq,
                w=to(w),
                scale=to(np.maximum(w.sum(1), 1e-12)),
                null=lam / half,
                valid=torch.as_tensor(valid, device=dev),
                frac=to(position - below),
                lo=torch.as_tensor((below + pad // 2) % pad, device=dev),  # unshifted FFT bins
                hi=torch.as_tensor((below + 1 + pad // 2) % pad, device=dev),
            )
        )
    t_count = travel.shape[0]
    zw = wall_depth.clamp_min(1e-3)  # (T, nb)
    focus = to(foci)
    xt = to(x)
    # the beam angle of the ray of every element: (T, K, nb, n_el)
    offset = (
        xt[None, None, None, :]
        * (1 - (zw[:, None, :, None] / focus[None, :, None, None]).clamp_max(0.95))
        / zw[:, None, :, None]
        / dtheta
    )
    index = (to(beam)[None, None, :, None] + offset).clamp(0, nb - 1)
    i0 = index.floor().clamp(max=nb - 2)
    frac = index - i0
    i0 = i0.long().reshape(t_count, -1)
    along = travel.gather(1, i0) * (1 - frac.reshape(t_count, -1))
    along = along + travel.gather(1, i0 + 1) * frac.reshape(t_count, -1)
    phi = torch.as_tensor(np.arctan(x[None] / foci[:, None]), device=dev)  # (K, n_el)
    tau = along.reshape(index.shape) / torch.cos(phi)[None, :, None, :]
    tau = tau - tau.mean(-1, keepdim=True)
    kernels = torch.ones(t_count, k_count, nb, nb, dtype=torch.float64, device=dev)
    s0 = torch.ones(k_count, nb, nb, dtype=torch.float64, device=dev)
    for way in ways:
        screen = torch.polar(way.w[None, :, None, :].expand_as(tau), 2 * math.pi * way.freq * tau)
        power = (torch.fft.fft(screen, n=pad, dim=-1).abs() / way.scale[None, :, None, None]) ** 2
        ideal = (torch.fft.fft(way.w, n=pad, dim=-1).abs() / way.scale[:, None]) ** 2  # (K, pad)

        def read(spectrum, lo=way.lo, hi=way.hi, frac=way.frac, valid=way.valid):
            if spectrum.ndim == 4:  # (T, K, nb, pad): the bins of beam b read for every b'
                shape = (*spectrum.shape[:2], nb, nb)
                got_lo = spectrum.gather(3, lo.expand(shape))
                got_hi = spectrum.gather(3, hi.expand(shape))
            else:  # (K, pad): the same bins for every beam
                got_lo, got_hi = spectrum[:, lo], spectrum[:, hi]
            return torch.where(valid, (1 - frac) * got_lo + frac * got_hi, 0.0)

        kernels = kernels * read(power)
        s0 = s0 * read(ideal)
        null = to(way.null)  # the null of the receive window: the last one set
    outside = to(np.abs(u))[None] > null[:, None, None]  # (K, nb, nb)
    kernels = torch.where(outside[None], (kernels - s0[None]).clamp_min(0.0), 0.0)
    loss = kernels.sum(-1) / (s0 * ~outside).sum(-1).clamp_min(1e-12)[None]
    return kernels, loss.clamp_max(0.9)


def finish_context(renderer, probe, X, Z):
    """What the finishing stages of a beat share: the polar grid of the stages (steps of 0.5 mm,
    beams of 0.5 deg), the grain of the speckle fields, and the fixed resamplers between the polar
    fields and the image (the coordinates are formed in the precision of the maps)."""
    dev = renderer.device
    pixel = float(X[0, 1] - X[0, 0])
    radius = np.hypot(X, Z)
    fan = probe.fan_mask(X, Z) & (radius > 0.002)
    step = 0.0005
    zmax = float(radius[fan].max())
    nr = int(zmax / step) + 1
    half = float(np.degrees(np.arctan2(np.abs(X[fan]), Z[fan])).max())
    nb = 2 * int(half / 0.5) + 1
    ang = np.linspace(-np.radians(half), np.radians(half), nb)
    dtheta = float(np.diff(ang).mean())
    rr = np.arange(nr) * step
    rows = (rr[None] * np.cos(ang)[:, None] - float(Z[0, 0])) / pixel
    cols = (rr[None] * np.sin(ang)[:, None] - float(X[0, 0])) / pixel
    bi = (np.arctan2(X, Z) + np.radians(half)) / dtheta
    grain = polar_speckle_grain(zmax, half)
    shape = X.shape
    return SimpleNamespace(
        device=dev, pixel=pixel, radius=radius, fan=fan, step=step, nr=nr, nb=nb, dtheta=dtheta,
        shape=shape,
        fan_t=torch.as_tensor(fan, device=dev),
        radius_t=torch.as_tensor(radius, device=dev),
        to_polar=Resampler(rows, cols, shape, dev),  # image fields -> (beams, range)
        nearest=nearest_index(rows, cols, shape, dev),
        in_fan=nearest_values(fan, rows, cols, dev),
        to_image=Resampler(bi, radius / step, (nb, nr), dev),  # (beams, range) -> image
        grain=grain,
        grain_to_image=Resampler(
            radius / grain.dr, (np.arctan2(X, Z) + np.radians(half)) / grain.dth, grain.shape, dev
        ),
    )  # fmt: skip


def nearest_values(mask, rows, cols, device):
    """``map_coordinates(mask, [rows, cols], order=0) > 0`` (zero outside the image) of a boolean
    image."""
    h, w = mask.shape
    r, c = np.asarray(rows, np.float64), np.asarray(cols, np.float64)
    inside = (r >= 0) & (r <= h - 1) & (c >= 0) & (c <= w - 1)
    picked = mask[np.clip(np.floor(r + 0.5).astype(int), 0, h - 1),
                  np.clip(np.floor(c + 0.5).astype(int), 0, w - 1)]  # fmt: skip
    return torch.as_tensor(inside & picked, device=device)


class NoiseDraws:
    """The numpy normal streams of the stages of ``finish_beat``, drawn on worker threads (numpy
    releases the GIL): ``draw(name, seed, shape)`` starts the draw of ``rng(seed)``'s
    ``standard_normal(shape)`` (the successive draws of the frames, in order), ``get(name)`` waits
    for it."""

    def __init__(self):
        self.pool, self.jobs = ThreadPoolExecutor(max_workers=4), {}

    def draw(self, name, seed, shape):
        self.jobs[name] = self.pool.submit(
            lambda: np.random.default_rng(seed).standard_normal(shape).astype(np.float32)
        )

    def get(self, name, device, lo, hi):
        """Frames ``lo:hi`` of the draw ``name`` on the device (float32)."""
        return torch.as_tensor(self.jobs[name].result()[lo:hi], device=device)

    def close(self):
        self.pool.shutdown(wait=True)


def speckle_fields(ctx, white):
    """Grain components ``(frames, 2, rows, beams)`` of the standard normal fields ``white`` of the
    same shape."""
    n = ctx.grain.form(white.reshape(-1, *ctx.grain.shape))
    return n.reshape(white.shape)


def grain_power(ctx, white):
    noise = speckle_fields(ctx, white)
    return ctx.grain_to_image(0.5 * (noise[:, 0] ** 2 + noise[:, 1] ** 2))


def aberration_tables(renderer, ctx):
    """Ray boundaries, delay per metre and focal interpolation, shared across the beat."""
    dev, nr = ctx.device, ctx.nr
    tab = renderer.tab
    stop = tab.bone | tab.skip | tab.air | tab.myo | tab.blood
    c0 = renderer.p.speed_of_sound_m_s
    delay = (
        1.0 / torch.as_tensor(renderer.acoustics.speed, device=dev, dtype=torch.float64) - 1 / c0
    )
    foci = np.asarray(ABERRATION_FOCI_M)
    true_depth = np.arange(nr) * ctx.step
    weights = np.zeros((len(foci), nr))
    for k in range(len(foci)):  # linear weights between the foci
        e = np.zeros(len(foci))
        e[k] = 1.0
        weights[k] = np.interp(true_depth, foci, e)
    return stop, delay, foci, torch.as_tensor(weights, device=dev)


def aberration_optics(renderer, ids, ctx, tables, info=None):
    """Fixed chest-wall kernels for a chunk of label maps."""
    dev, nb, nr = ctx.device, ctx.nb, ctx.nr
    stop, delay, foci, weights = tables
    n = len(ids)
    idm = ids.flatten(1)[:, ctx.nearest].reshape(n, nb, nr).long()
    blocked = stop[idm][:, :, 2:]  # the wall ends at the first heart/gas/bone
    end = torch.where(
        blocked.any(2), blocked.to(torch.uint8).argmax(2) + 2, torch.full_like(idm[..., 0], nr)
    )
    inside = torch.arange(nr, device=dev)[None, None, :] < end[..., None]
    travel = (inside * delay[idm]).sum(2) * ctx.step
    kernels, loss = aberration_kernels(renderer, travel, end * ctx.step, foci, nb, ctx.dtheta)
    if info is not None:
        info.extend(
            zip(loss[:, 2].median(-1).values.tolist(), travel.median(-1).values.tolist(),
                strict=True)
        )  # fmt: skip
    return kernels, loss, weights


def aberrated_level(power, r_db, ctx, optics, grain, strength=1.0):
    kernels, loss, weights = optics
    prof = ctx.to_polar(power).double()
    prof = torch.where(ctx.in_fan, prof, 0.0)
    clutter = torch.einsum("tkbr,kr->tbr", kernels @ prof[:, None], weights)
    keep = torch.einsum("tkb,tbr,kr->tbr", loss, prof, weights)
    lost = ctx.to_image(keep)
    diffuse = ctx.to_image(clutter)
    total = (power - strength * lost + strength * diffuse * grain).clamp_min(1e-24)
    total = torch.where(ctx.fan_t, total, power)
    return 1 + 10 * torch.log10(total) / r_db


def add_aberration_clutter(renderer, level, ctx, optics, grain, strength=1.0):
    """Clutter of the aberrating chest wall. The tissues of the wall (the layers of the plane
    down to the first myocardium, blood, gas or bone along the beam) have their own sound speeds
    (fat 1450, muscle 1580 m/s ...), so the delay of the wall varies across the aperture with
    the local thickness of the layers: a phase screen derived from the maps. The beam through it
    keeps less energy in its main lobe and has a raised side-lobe floor
    (``aberration_kernels``). The energy that leaves the main lobe of every direction arrives in
    the other directions of the same range, so ``P' = P (1 - loss) + K P`` over the beams (mean
    power kept), added as a speckle field formed like the tissue speckle, drawn anew in every
    frame (the sources, the heart walls, move; real dark regions decorrelate within 40 ms, the
    correlation of their fine detail is 0.05-0.09 against 0.4-0.5 for a grain fixed to the probe).
    It lifts the dark
    regions (lung, cavities) with the echo of the bright structures and follows the pose through
    the tissue in front of the probe."""
    power = 10 ** ((level - 1) * renderer.range_db / 10)
    return aberrated_level(power, renderer.range_db, ctx, optics, grain, strength).to(level.dtype)


def shadow_plan(renderer, ids, ctx):
    """What the ring-down fill takes from the maps alone, per frame and beam: ``rho`` (frames,
    beams, range), the step ``tanh(dlnZ / 2)^2`` of the impedance at every sample (0 at the first),
    and ``first`` (frames, beams), the sample of the first gas or bone interface (-1: none)."""
    tab = renderer.tab
    t_count = len(ids)
    idm = ids.flatten(1)[:, ctx.nearest].reshape(t_count, ctx.nb, ctx.nr).long()
    blocked = (tab.bone | tab.skip | tab.air)[idm]
    lz = tab.log_z[idm]
    ahead = torch.cat([torch.ones_like(blocked[..., :1]), blocked[..., :-1]], 2)
    first = blocked & ~ahead
    rho = torch.tanh(0.5 * (lz - torch.cat([lz[..., :1], lz[..., :-1]], 2)).abs()) ** 2
    rho[..., 0] = 0.0
    rho = rho.double()
    index = torch.where(first.any(2), first.to(torch.uint8).argmax(2), -1)
    return SimpleNamespace(rho=rho, first=index)


def shadow_averaging(renderer, ctx, first):
    """Beams the receive aperture averages per frame (numpy ``first`` (frames, beams) of
    ``shadow_plan``; 0: the frame has no source of copies)."""
    aperture = renderer.p.elements * renderer.p.pitch_m
    counts = []
    for row in first:
        row = row[row > 1]
        counts.append(
            max(1, round(aperture / (float(np.median(row)) * ctx.step * ctx.dtheta)))
            if len(row)
            else 0
        )
    return counts


def echo_paths(rho, last, r_p, step):
    """Gain, support and input range of each reverberation order on every beam."""
    nr, dev = rho.shape[-1], rho.device
    index = torch.arange(nr, device=dev)
    depth_ok = (index * step < REVERB_SOURCE_DEPTH_M) & (index > 1)
    has = last > 1
    # the sources of a beam: its first gas or bone interface and the strongest steps before it
    # (equal steps: the later sample first)
    wall = depth_ok & (rho > REVERB_MIN_RHO) & (index < last[..., None]) & has[..., None]
    score, step_at = torch.where(wall, rho + index * 1e-12, -1.0).topk(REVERB_SOURCES - 1, dim=2)
    source = torch.cat([last.clamp_min(0)[..., None], step_at], 2)  # (c, beams, sources)
    usable = torch.cat([has[..., None], score > 0], 2)
    weight = rho.gather(2, source) * r_p
    for n in range(1, REVERB_ORDERS + 1):
        gain = weight**n
        start = n * source
        ok = usable & (gain >= REVERB_MIN_GAIN) & (start < nr)
        s = index - start[..., None]  # sample of the profile at every depth of the copy
        keep = ok[..., None] & (s >= 0) & (s <= source[..., None])
        yield gain, keep, s


@dataclass
class Shadow:
    """Sparse copies of the chest-wall profile. Store only valid echo paths."""

    widths: list
    src: torch.Tensor
    dst: torch.Tensor
    gain: torch.Tensor
    speckle: torch.Tensor

    @classmethod
    def build(cls, renderer, state, frames):
        if state.plan is None:
            return None
        ctx = state.ctx
        widths = state.averaging[frames]
        if not any(widths):
            return None
        plan = state.plan
        rho = plan.rho[frames]
        r_p = renderer.shadow_fill["face_reflectance"]
        src, dst, gains = [], [], []
        for gain, keep, delay in echo_paths(rho, plan.first[frames], r_p, ctx.step):
            t, b, a, dest = keep.nonzero(as_tuple=True)
            offset = (t * ctx.nb + b) * ctx.nr
            src.append(offset + delay[t, b, a, dest])
            dst.append(offset + dest)
            gains.append(gain[t, b, a])
        lo = sum(map(bool, state.averaging[: frames.start]))
        active = [i for i, n in enumerate(widths) if n]
        white = state.draws.get("shadow", ctx.device, lo, lo + len(active))
        grain = torch.zeros_like(state.tgc_db[frames])
        grain[active] = grain_power(ctx, white)
        return cls(widths, torch.cat(src), torch.cat(dst), torch.cat(gains), grain)


def add_shadow_fill(renderer, level, ctx, shadow, strength=1.0):
    """Reverberation behind the strong interfaces of a beam. The sound that an interface at true
    depth ``a`` throws back to the probe face is reflected
    there and runs the same way again: everything the beam showed in front of the interface (the
    echo of the chest wall and the echo of the interface itself) comes back once more ``a``
    deeper, then ``2 a`` deeper and so on. Each round trip keeps the power fraction
    ``rho * R_p`` (``rho = tanh(dlnZ / 2)^2``, nearly 1 for gas and bone and 1e-3 to 1e-2 for the
    soft layers of the chest wall; ``R_p`` the power reflectance of the probe face,
    ``shadow_fill["face_reflectance"]``), so the copy n of the profile ``P(s)`` in front of the
    interface is ``(rho R_p)^n P(z - n a)``. The two-way attenuation of the extra path is that of
    tissue at the depth of the copy and is removed by the depth gain, so the copies are formed from
    the displayed power (after the gain, before any display law); the copies are averaged over the
    beams of the receive aperture, so the interface becomes a smeared curve (A-lines arcing across
    the beams) and the chest-wall echo a haze. The sources are the first gas or bone interface of a
    beam and the steps of the chest wall in front of it down to ``REVERB_SOURCE_DEPTH_M`` (at most
    ``REVERB_SOURCES`` of them). The haze is read as the power of an exponentially distributed
    speckle field formed like the tissue speckle (complex noise on the polar grid with the axial
    pulse width and the lateral beam width of the depth, ``SPECKLE_AXIAL_MM``,
    ``SPECKLE_LATERAL_MM``) drawn anew in every frame: the haze is the copy of the echo that the
    tissue in front of the lung forms, and that tissue (heart wall, pericardium, the chest wall
    with breathing) moves several speckle widths in a frame (5-10 cm/s against 0.4-0.5 mm per
    32 ms), so the grain decorrelates within a frame, as the fine detail of the dark regions of
    real clips does (correlation 0.05-0.09 at 40 ms). Every frame forms the copies from the
    interfaces and the echo of that frame."""
    r_db = renderer.range_db
    power = 10 ** ((level - 1) * r_db / 10)
    pref = 10 ** ((renderer.tissue_target - 1) * r_db / 10)
    prof = torch.where(ctx.in_fan, ctx.to_polar(power), pref).double()
    copies = torch.zeros_like(prof).flatten()
    copies.scatter_add_(0, shadow.dst, shadow.gain * prof.flatten()[shadow.src])
    field = []
    for row, width in zip(copies.reshape_as(prof), shadow.widths, strict=True):
        if not width:
            field.append(row)
        else:
            pad = (width // 2, width - 1 - width // 2)
            padded = F.pad(row.t()[None], pad, mode="replicate")
            field.append(F.avg_pool1d(padded, width, stride=1)[0].t())
    total = torch.where(
        ctx.fan_t, power + strength * ctx.to_image(torch.stack(field)) * shadow.speckle, power
    )
    new = (1 + 10 * torch.log10(total.clamp_min(1e-24)) / r_db).to(level.dtype)
    return torch.stack([new[i] if n else level[i] for i, n in enumerate(shadow.widths)])


def near_fields(renderer, state):
    """The formed field's tissue echo in the first 5 mm (skin, subcutis) lies 30-40 dB under the
    receiver floor (the flattening saturates there): fill the rows with fully developed speckle at
    the level of the first centimetre (complex Gaussian field, correlated over ``near_fill_mm``, a
    fraction ``rho`` kept per frame), feathered into the rendered rows by ``near_fill_m``."""
    ctx, draws = state.ctx, state.draws
    near, r_db = renderer.near_fill_m, renderer.range_db
    sel = torch.as_tensor(ctx.fan & (ctx.radius < near[1]), device=ctx.device)
    count = int(sel.sum())
    if not count:
        return None
    level = torch.empty_like(state.tgc_db)
    feather = torch.as_tensor(
        np.clip((near[1] - ctx.radius) / (near[1] - near[0]), 0, 1), device=ctx.device
    ).float()
    sg = renderer.near_fill_mm / (1e3 * ctx.pixel)
    rho = renderer.near_fill_rho
    feather = torch.where(sel, feather, 0)
    previous = None
    for lo in range(0, len(level), FINISH_CHUNK):
        hi = min(lo + FINISH_CHUNK, len(level))
        fresh = gaussian_filter(draws.get("near", ctx.device, lo, hi), (sg, sg))
        for t in range(lo, hi):
            new = fresh[t - lo]  # the two components of the frame
            previous = new if previous is None else rho * previous + math.sqrt(1 - rho**2) * new
            amp = torch.hypot(previous[0], previous[1])
            amp = amp / torch.sqrt((amp.square() * sel).sum() / count)
            fill = (
                renderer.near_fill
                + renderer.near_fill_spread * (20 * torch.log10(amp.clamp_min(1e-6)) + 2.5) / r_db
            )
            level[t] = feather * fill
    return level, 1 - feather


def floor_speckle(ctx, white, share):
    field = ctx.grain_to_image(speckle_fields(ctx, white))
    return (math.sqrt(share) + math.sqrt((1 - share) / 2) * field[:, 0]) ** 2 + (
        (1 - share) / 2
    ) * field[:, 1] ** 2


def add_dark_floor(level, tgc_db, floor_level, r_db, speckle):
    """Receiver noise and quasi-static clutter of dark regions: the power ``floor_level`` (display
    level at the base gain) is raised by the same excess depth gain as the echo of the beam (none
    behind gas, more behind lossy tissue) and formed as a Rician field on the tissue speckle
    grain: the share ``noise_coherent_share`` of it is quasi-static (coherent clutter), the rest is
    receiver noise, a complex Gaussian process redrawn in every frame."""
    # Strong near-field fills can exceed the linear power range of float32.
    # Sum in log power, preserving the existing minimum power of 1e-24.
    scale = math.log(10) * r_db / 10
    signal = (level - 1) * scale
    floor = (floor_level + (tgc_db - TGC_BASE_DB) / r_db - 1) * scale
    total = torch.logaddexp(signal, floor + speckle.log())
    return 1 + total.clamp_min(math.log(1e-24)) / scale


def add_receiver_noise(renderer, level, ctx, draws):
    """Receiver-like noise, narrower-correlated than the PSF speckle: complex Gaussian of rms
    amplitude (level units at 6 cm, slope per cm) on the detected amplitude."""
    r_db = renderer.range_db
    n0, n_slope, n_sigma = renderer.blood_noise
    rms = 10 ** ((n0 + n_slope * (ctx.radius_t - 0.06) * 100 - 1) * r_db / 20)
    sig = n_sigma * 1e-3 / ctx.pixel
    for lo in range(0, len(level), FINISH_CHUNK):
        hi = min(lo + FINISH_CHUNK, len(level))
        n = gaussian_filter(draws.get("blood", ctx.device, lo, hi), (sig, 1.6 * sig))
        norm = 1 / torch.sqrt((n[:, 0] ** 2 + n[:, 1] ** 2).mean((-2, -1), keepdim=True) / 2)
        amp = 10 ** ((level[lo:hi] - 1) * r_db / 20)
        mix = torch.hypot(amp + rms * norm * n[:, 0], rms * norm * n[:, 1])
        level[lo:hi] = 1 + 20 * torch.log10(mix.clamp_min(1e-12)) / r_db
    return level


def display_grey(renderer, level, ctx):
    """Finish the detected image and apply the scanner gray law once."""
    if renderer.speckle_filter is not None:
        level = smooth_speckle(renderer, level, ctx)
    return Renderer.grey_law(renderer, level)


def smooth_speckle(renderer, level, ctx):
    """Light speckle reduction of the detected image: the dark excursions (nulls) of the detail
    above a Gaussian low-pass are reduced by ``k_neg`` (positive skew), and all excursions in dark
    regions (blood) by ``dark_gain``."""
    sigma_mm, k_neg, dark_gain = renderer.speckle_filter
    sg = sigma_mm * 1e-3 / ctx.pixel
    low = gaussian_filter(level, (sg, sg))
    dark = gaussian_filter((low < renderer.dark_level).to(level.dtype), (2 * sg, 2 * sg))
    d = level - low
    d = torch.where(d > 0, d, d * k_neg) * (1 - (1 - dark_gain) * dark)
    return low + d


def attenuation_compensation_db(renderer, ids, probe, X, Z):
    """Depth gain (T, H, W) in dB (a tensor on the device) of the scanner's compensation of the
    attenuation: a function of range only, the same for every beam, ``TGC_BASE_DB`` + the
    cumulative excess two-way loss ``2 a1 + a2 - (2 ref1 + ref2)`` (>= 0, 8.686 dB/Np, at most
    ``TGC_MAX_DB_PER_CM``) per range sample, taken as the median over the beams of the sector of
    the tissue samples (gas excluded; midpoint rule, steps of one pixel) of the frame of the
    moving anatomy, as an automatic gain control estimates it from the image averaged over the
    sector. A beam through less attenuating tissue (blood) is not compensated less: the
    enhancement behind a cavity stays."""
    tab, d = renderer.tab, renderer.device
    ref1, ref2 = renderer.acoustics.reference_np_m
    pixel = float(X[0, 1] - X[0, 0])
    h, w = X.shape
    extent = (float(X[0, 0] - pixel / 2), float(Z[0, 0] - pixel / 2), w * pixel, h * pixel)
    half = math.radians(min(probe.sector_deg / 2, 89.0))
    depth = probe.depth_m + CLOUD_MARGIN_M
    n_r = math.ceil(depth / pixel)
    n_t = math.ceil(2 * half * depth / pixel) + 1
    r = (torch.arange(n_r, device=d, dtype=torch.float32) + 0.5) * pixel
    theta = torch.linspace(-half, half, n_t, device=d)
    rr, tt = torch.meshgrid(r, theta, indexing="ij")
    px, pz = (rr * tt.sin()).reshape(-1), (rr * tt.cos()).reshape(-1)
    iz = ((pz - extent[1]) / extent[3] * h).long().clamp(0, h - 1)
    ix = ((px - extent[0]) / extent[2] * w).long().clamp(0, w - 1)
    x_t, z_t = (torch.as_tensor(v, device=d, dtype=torch.float32).reshape(-1) for v in (X, Z))
    gi = (torch.hypot(x_t, z_t) / pixel - 0.5).clamp(0, n_r - 1)
    lo = gi.floor().long().clamp(0, n_r - 2)
    frac = gi - lo
    cap = TGC_MAX_DB_PER_CM * 100.0  # dB/m
    if isinstance(ids, np.ndarray):
        ids = torch.as_tensor(ids.astype(np.int32), device=d)
    out = torch.empty(ids.shape, dtype=torch.float32, device=d)
    for t in range(len(ids)):
        ids_t = ids[t].long()
        s = sample_field(torch.stack([tab.alpha1[ids_t], tab.alpha2[ids_t]]), px, pz, *extent)
        s = s.reshape(2, n_r, n_t)
        gas = tab.gas[ids_t][iz, ix].reshape(n_r, n_t)
        excess = (2 * s[0] + s[1] - (2 * ref1 + ref2)).clamp_min(0.0)
        step = (8.686 * excess).clamp_max(cap) * pixel
        step = torch.nanmedian(torch.where(gas, torch.full_like(step, float("nan")), step), dim=1)[
            0
        ]
        step = step.nan_to_num(0.0)  # a range with gas on every beam adds none
        cum = torch.cumsum(step, 0) - 0.5 * step
        g = cum[lo] * (1 - frac) + cum[lo + 1] * frac
        out[t] = g.reshape(h, w)
    return TGC_BASE_DB + out


def start_finish(renderer, ids, probe, X, Z):
    """What the finishing of a beat takes from the maps alone, started before the frames are
    rendered: the shared grids, the numpy noise streams of the stages (on worker threads), the
    depth gain and the sources of the ring-down fill. Pass it to :func:`finish_beat`."""
    ctx = finish_context(renderer, probe, X, Z)
    t_count = len(ids)
    ids = torch.as_tensor(ids, device=renderer.device).int()
    gs = ctx.grain.shape
    state = SimpleNamespace(ctx=ctx, ids=ids, draws=NoiseDraws(), plan=None)
    draws = state.draws
    try:
        seed = (renderer.shadow_fill or {}).get("seed", 5)
        draws.draw("aberration", seed + 1, (t_count, 2, *gs))
        if renderer.floor_level is not None:
            draws.draw("floor", 11, (t_count, 2, *gs))
        if renderer.near_fill is not None:
            draws.draw("near", 5, (t_count, 2, *ctx.shape))
        if renderer.blood_noise is not None:
            draws.draw("blood", 7, (t_count, 2, *ctx.shape))
        # the attenuation-compensating depth gain, no image statistic
        state.tgc_db = attenuation_compensation_db(renderer, ids, probe, X, Z)
        if renderer.shadow_fill is not None:
            state.plan = shadow_plan(renderer, ids, ctx)
            state.averaging = shadow_averaging(renderer, ctx, state.plan.first.cpu().numpy())
            draws.draw("shadow", seed, (sum(map(bool, state.averaging)), 2, *gs))
    except BaseException:
        draws.close()
        raise
    return state


def interface_source(renderer, ctx):
    """Classify the scanner's acoustic roles once. One coarse scattering screen
    per acquisition keeps neighboring beams and successive frames correlated.
    """
    kind = torch.zeros_like(renderer.tab.bone, dtype=torch.int8)
    for name, code in (("air", -1), ("lung", 1)):
        kind[[i for i, role in renderer.acoustics.role_by_id.items() if role == name]] = code
    kind[renderer.tab.bone] = 2
    rng = torch.Generator().manual_seed(getattr(renderer, "seed", 1))
    size = (
        1,
        1,
        1 + round(ctx.nb * ctx.dtheta / math.radians(1.5)),
        1 + round(ctx.nr * ctx.step / 0.004),
    )
    texture = torch.rand(size, generator=rng, device="cpu").to(kind.device)
    return kind, F.interpolate(texture, (ctx.nb, ctx.nr), mode="bilinear", align_corners=True)[0, 0]


def interface_fields(ids, ctx, source, f_number):
    """Moving occlusion and directional pleural return, each on [0, 1].

    Keep the first tissue to lung or bone transition in each ray. Coupling air
    and missing samples are not reflectors. The local 2-D normal follows from
    tan(incidence) = |dr/dtheta| / r for the front r(theta).
    """
    device = ids.device
    kind, texture = source
    ray = ids.flatten(1)[:, ctx.nearest].reshape(len(ids), ctx.nb, ctx.nr).long()
    material = kind[ray]
    blocked = material > 0
    entry = blocked & F.pad((material == 0)[..., :-1] & ctx.in_fan[..., :-1], (1, 0))
    entry &= ctx.in_fan
    first = entry.byte().argmax(-1)
    hit = entry.any(-1)
    bone = (material.gather(2, first[..., None]).squeeze(-1) == 2) & hit
    lung = hit & ~bone
    # Finite interaction length: an isolated partial-volume sample must not
    # light an entire ray. Only the first continuous chord contributes.
    indices = torch.arange(ctx.nr, device=device)
    stop = (indices > first[..., None]) & (material != material.gather(2, first[..., None]))
    last = torch.where(stop.any(-1), stop.byte().argmax(-1), ctx.nr)
    length = ((last - first) * ctx.step).clamp(max=0.010)
    coupling = -torch.expm1(-length / 0.003)
    r = first.float() * ctx.step
    radius = torch.arange(ctx.nr, device=device) * ctx.step
    # Estimate the tilt from a few adjacent beams. Use only samples from the
    # lung interface. A depth jump suppresses the specular response.
    span = max(1, round(math.radians(2) / ctx.dtheta))
    k = 2 * span + 1

    def average(x):
        return F.avg_pool1d(x[:, None].float(), k, 1, span, count_include_pad=False)[:, 0]

    smooth = average(r * lung) / average(lung).clamp_min(1 / k)

    def side(offset):
        a = F.pad(smooth, (span, span), mode="replicate")
        other = a[:, span + offset : span + offset + ctx.nb]
        return torch.where(other > 0, other, smooth)

    slope = (side(span) - side(-span)) / (2 * span * ctx.dtheta * smooth.clamp_min(ctx.step))
    # A specular reflection leaves at twice the surface tilt. Use a soft
    # receive-aperture response, not an anatomical critical angle.
    aperture = math.atan(0.5 / f_number)
    incidence = torch.atan(slope)
    direct = torch.exp(-0.5 * (2 * incidence / aperture).square())
    # Sample the fixed screen where the front moves. Bilinear interpolation
    # avoids blinking as the interface crosses a lattice point.
    depth = (smooth / ctx.step).clamp(0, ctx.nr - 1)
    low = depth.long()
    strip = texture.expand(len(ids), -1, -1)

    def sample(j):
        return strip.gather(-1, j[..., None]).squeeze(-1)

    scatter = torch.lerp(sample(low), sample((low + 1).clamp_max(ctx.nr - 1)), depth - low)
    direct = direct * (0.15 + 0.85 * scatter)
    behind = radius - r[..., None]
    # Feather over the pulse and beam footprint. Bone has stronger occlusion.
    onset = (behind / (3 * ctx.step)).clamp(0, 1)
    shade = onset * (coupling * (bone.float() + 0.55 * lung.float()))[..., None]
    streak = onset * (direct * lung * coupling)[..., None] * torch.exp(-behind.clamp_min(0) / 0.12)

    def field(x):
        soft = F.avg_pool1d(x.transpose(1, 2), 3, 1, 1, count_include_pad=False).transpose(1, 2)
        return (ctx.to_image(soft) * ctx.fan_t).clamp(0, 1).half()

    return torch.stack([field(shade), field(streak)], 1)


@dataclass
class FinishChunk:
    """Fixed inputs to the same nonlinear stages for fresh and repeated renders."""

    tgc: torch.Tensor
    optics: tuple
    grain: torch.Tensor
    shadow: Shadow | None
    near: tuple | None
    floor: torch.Tensor | None

    interfaces: torch.Tensor | None = None

    def apply(
        self,
        renderer,
        level,
        ctx,
        floor_level,
        slope_db_cm=0.0,
        *,
        aberration=1.0,
        reverberation=1.0,
        near_field=1.0,
        shadow_db=0.0,
        pleural_db=0.0,
    ):
        tgc = self.tgc + slope_db_cm * (100 * ctx.radius_t).float()
        level = add_aberration_clutter(
            renderer, level + tgc / renderer.range_db, ctx, self.optics, self.grain, aberration
        )
        if self.shadow is not None:
            level = add_shadow_fill(renderer, level, ctx, self.shadow, reverberation)
        if self.near is not None:
            fill, retain = self.near
            filled = fill + retain * level
            level = filled + (near_field - 1.0) * (filled - level)
        if self.floor is not None:
            level = add_dark_floor(level, tgc, floor_level, renderer.range_db, self.floor)
        if self.interfaces is not None:
            # Display-domain envelope of the clutter and tissue together. Leave
            # the underlying receiver draws and the part labels untouched.
            shade, streak = self.interfaces.float().unbind(1)
            level = level + (pleural_db * streak - shadow_db * shade) / renderer.range_db
        return level


def finish_chunks(renderer, state, chunk, info=None, *, posterior=False):
    """Prepare one bounded block at a time. Near-field motion spans the entire beat."""
    ctx, draws = state.ctx, state.draws
    source = interface_source(renderer, ctx) if posterior else None
    near = near_fields(renderer, state) if renderer.near_fill is not None else None
    tables = aberration_tables(renderer, ctx)
    for lo in range(0, len(state.ids), chunk):
        hi = min(lo + chunk, len(state.ids))
        frames = slice(lo, hi)
        optics = aberration_optics(renderer, state.ids[frames], ctx, tables, info)
        grain = grain_power(ctx, draws.get("aberration", ctx.device, lo, hi))
        shadow = Shadow.build(renderer, state, frames)
        floor = None
        if renderer.floor_level is not None:
            white = draws.get("floor", ctx.device, lo, hi)
            floor = floor_speckle(ctx, white, renderer.noise_coherent_share)
        blend = (near[0][frames], near[1]) if near is not None else None
        fields = (
            interface_fields(state.ids[frames], ctx, source, renderer.p.receive_f_number)
            if posterior
            else None
        )
        yield frames, FinishChunk(state.tgc_db[frames], optics, grain, shadow, blend, floor, fields)


def finish_beat(renderer, level, state):
    """Gray (T, H, W) in [0, 1] (a tensor on the device) of the unclipped linear levels of a beat:
    the depth gain (the attenuation-compensating law ``attenuation_compensation_db``), the
    aberration clutter, the ring-down fill behind gas and bone, the near-field fill, the display
    floors, an optional light smoothing of the detected image, then the gray law. ``state`` is the
    :func:`start_finish` of the beat. Returns ``(gray, info)``; ``info`` holds the masks of the
    soft tissue and blood (tensors) and the range."""
    ctx, ids, draws, tab = state.ctx, state.ids, state.draws, renderer.tab
    level = torch.as_tensor(level, device=renderer.device, dtype=torch.float32)
    try:
        info = []
        level = torch.cat(
            [
                block.apply(renderer, level[frames], ctx, renderer.floor_level)
                for frames, block in finish_chunks(renderer, state, FINISH_CHUNK, info)
            ]
        )
        renderer.aberration_info = info
        if renderer.blood_noise is not None:
            level = add_receiver_noise(renderer, level, ctx, draws)
    finally:
        draws.close()
    grey = display_grey(renderer, level, ctx)
    ids_long = ids.long()
    blood = ctx.fan_t[None] & tab.blood[ids_long]
    soft = ctx.fan_t[None] & ~tab.blood[ids_long] & ~tab.air[ids_long]
    return grey, dict(gain_db=0.0, soft=soft, blood=blood, radius=ctx.radius_t)


class Polar:
    """Shared polar export grid. The sampled end depth may vary at fixed output shape."""

    def __init__(self, x, z, pixel, probe, device, beam_deg=POLAR_BEAM_DEG):
        from scipy.ndimage import distance_transform_edt

        x0, z0 = float(x[0]), float(z[0])
        X, Z = np.meshgrid(x, z)
        radius = np.hypot(X, Z)
        inside = (
            (radius <= probe.depth_m)
            & (radius >= probe.depth_min_m)
            & (np.arctan2(np.abs(X), Z) <= math.radians(probe.sector_deg) / 2)
        )
        row, col = distance_transform_edt(~inside, return_distances=False, return_indices=True)
        self.nearest = torch.as_tensor(row * len(x) + col, device=device, dtype=torch.long)
        self.start, self.end = probe.depth_min_m, probe.depth_m
        grid = contract.polar_grid(self.end, probe.sector_deg, pixel, beam_deg, self.start)
        self.angles = grid.angles
        self.index = torch.arange(grid.nr, device=device, dtype=torch.float64)[:, None]
        self.direction = torch.as_tensor(
            np.stack([np.cos(self.angles), np.sin(self.angles)], -1), device=device
        )
        self.origin = torch.tensor([z0, x0], dtype=torch.float64, device=device)
        self.pixel = pixel

    def __call__(self, grey, depth_m):
        dr = (depth_m - self.start) / (len(self.index) - 1)
        radius = self.start + self.index * dr
        grid = (radius[..., None] * self.direction - self.origin) / self.pixel
        sample = Resampler(*grid.unbind(-1), grey.shape[-2:], grey.device)
        # Redirect the four corners before gathering. No full-size padded copy of the beat.
        sample.index = self.nearest.flatten()[sample.index]
        return sample(grey)


def polar_cine(
    grey, x_m, z_m, depth_m, sector_deg, beam_deg=POLAR_BEAM_DEG, depth_min_m=0.0, pixel=None
):
    """Native polar uint8 cine ``(T, radial, beam)`` of the finished display gray ``(T, H, W)`` in
    [0, 1] (gray law applied): bilinear samples of the image at the polar grid of the clinical
    export, radial ``r_i = r0 + i dr`` (``r0`` = ``depth_min_m``, ``dr = (depth - r0) / (nr - 1)``,
    ``nr = round((depth - r0) / pixel) + 1``) and beam angles ``-w/2 + k dtheta``
    (``nb = round(sector / beam_deg) + 1``), apex at x = z = 0, +x lateral.
    The display gray outside the fan (``Probe.fan_mask``: beyond the sector edges, the apex corner,
    the far edge) is not an image: it is replaced by the nearest in-fan pixel before sampling, and
    samples beyond the pixel grid take its edge, so the first radial sample (the apex) and the
    outermost beams are image values, never zero or an edge spike of the background.
    No re-rendering: only this sampling and the 8-bit rounding. Returns ``(cine, geometry)``."""
    pixel = float(x_m[1] - x_m[0]) if pixel is None else float(pixel)
    grey = torch.as_tensor(grey, dtype=torch.float32)
    probe = SimpleNamespace(depth_m=depth_m, depth_min_m=depth_min_m, sector_deg=sector_deg)
    polar = Polar(x_m, z_m, pixel, probe, grey.device, beam_deg)
    cine = torch.round(polar(grey, depth_m).clamp(0, 1) * 255).to(torch.uint8)
    return cine.cpu().numpy(), dict(
        radial_spacing_m=(depth_m - depth_min_m) / (len(polar.index) - 1),
        depth_start_m=depth_min_m,
        depth_end_m=depth_m,
        beam_angles_rad=polar.angles,
        sector_rad=math.radians(sector_deg),
        pixel_m=pixel,
    )


def _plain(value):
    if isinstance(value, (bool, int, float, str)) or value is None:
        return True
    if isinstance(value, (list, tuple)):
        return all(_plain(v) for v in value)
    if isinstance(value, dict):
        return all(isinstance(k, str) and _plain(v) for k, v in value.items())
    return False


def settings_digest(renderer):
    """Include calibrated settings and effective tissue and noise amplitudes."""
    plain = {
        k: v
        for k, v in vars(renderer).items()
        if not k.startswith("_") and k != "clip" and _plain(v)
    }
    arrays = [renderer.floor, renderer.post, renderer.tab.rms]
    return contract.digest(
        plain,
        [
            contract.array_digest(x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x)
            for x in arrays
        ],
    )


def current_cine(path, renderer, heart, name, row, maps, times):
    """Incomplete, incompatible or stale files must be rendered again."""
    from zipfile import BadZipFile

    if not path.is_file():
        return False
    key = contract.inputs(heart, name, row, maps, times, renderer.parts_sha256)
    grid = contract.view_grid(row, maps)
    try:
        with np.load(path) as z:
            contract.check_polar(
                z, heart, name, times, key, grid, renderer.tag or "bmode", settings_digest(renderer)
            )
    except (ValueError, KeyError, OSError, EOFError, BadZipFile):
        return False
    return True


def save_polar_cine(path, grey, x_m, z_m, probe, times_s, renderer, heart, view, pixel, input_hash):
    """``--save-polar``: the polar cine and everything the echo-dataset writer needs, one npz,
    written atomically with a digest of the inputs, settings and output."""
    cine, geometry = polar_cine(
        grey, x_m, z_m, probe.depth_m, probe.sector_deg, depth_min_m=probe.depth_min_m, pixel=pixel
    )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    settings = settings_digest(renderer)
    display = dict(
        renderer=contract.RENDERER,
        heart=heart,
        view=view,
        tag=renderer.tag or "bmode",
        range_db=renderer.range_db,
        law=renderer.law,
        floor_level=renderer.floor_level,
        speckle_filter=renderer.speckle_filter,
        transmit_hz=float(renderer.p.center_frequency_hz),
        receive_hz=float(renderer.p.receive_frequency_hz),
        grey="uint8 = round(255 * grey law of the level)",
    )
    provenance = contract.digest(input_hash, settings, display, contract.array_digest(cine))
    with open(temporary, "wb") as handle:
        np.savez_compressed(
            handle,
            provenance=provenance,
            settings_sha256=settings,
            grey=cine,
            times_s=np.asarray(times_s, float),
            display=json.dumps(display),
            **geometry,
        )
    temporary.replace(path)


def write_summary(path, summary):
    """The per-heart summary json; views run by other processes (``--views`` chunks) are kept."""
    import fcntl

    path = Path(path)
    with open(path.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old = json.loads(path.read_text()) if path.is_file() else {}
        path.write_text(json.dumps({**old, **summary}, indent=1) + "\n")


def summary_header(renderer):
    """The settings part of the per-heart B-mode summary."""
    return {
        "fat_override_db_cm_mhz_exponent": renderer.fat_override,
        "interface_gain": renderer.gain,
        "specular_and_reverberation": renderer.spec,
        "muscle_rms_scale": renderer.muscle_rms_scale,
        "rms_scale": renderer.rms_scale,
        "texture": renderer.texture,
        "bone_reflection": renderer.bone_reflection,
        "display": {
            "range_db": renderer.range_db,
            "law": renderer.law,
            "tissue_target_grey": round(renderer.tissue_target * 255),
        },
        "micro_motion_mm_rho": [renderer.micro_mm, renderer.micro_rho],
        "lateral_extra_sigma_mm_at_20_100mm": renderer.lateral_extra_mm,
        "haze_db": renderer.haze_db,
        "speckle_filter": renderer.speckle_filter,
        "floor_level": renderer.floor_level,
    }


def load_maps(path):
    """The arrays of ``maps/HEART/VIEW.npz`` that :func:`render_view` takes."""
    with np.load(path) as z:
        return contract.read_maps(z)


def median(values):
    """Median of a tensor (the mean of the two middle values of an even count, as numpy's)."""
    ordered = values.flatten().sort().values
    n = len(ordered)
    return 0.5 * (ordered[(n - 1) // 2] + ordered[n // 2])


@contextlib.contextmanager
def prepare_beat(renderer, heart, name, probe, maps, times_s, variant=None):
    """Prepare motion, sources and seeded finish draws for either use of the same view."""
    from cardioforger.components.echo_view_planes import view_seed

    ids = maps["classes"]
    X, Z = np.meshgrid(maps["x_m"], maps["z_m"])
    seed = view_seed(heart, name, variant) % 1_000_000
    view = renderer.prepare_view(
        ids, probe, X, Z, float(maps["pixel_m"]), seed, maps["fibre_angle_deg"]
    )
    view.dt = float(np.median(np.diff(times_s))) if len(times_s) > 1 else 0.02
    state = start_finish(renderer, ids, probe, X, Z)
    try:
        yield view, state
    finally:
        state.draws.close()


def render_view(
    renderer,
    heart,
    name,
    view_record,
    maps,
    times_s,
    es,
    out,
    review=True,
    save_polar=False,
):
    """The B-mode of one view from its maps (``maps``: the arrays of ``maps/HEART/VIEW.npz``, read
    back or straight from the render) and its record (probe, canvas): the polar cine
    (``save_polar``), the movie and poster (``review``); returns its summary row. ``variant`` (a
    pose between views, ``echo_view_planes.between_variant``) names the view whose seed it takes
    (``echo_view_planes.view_seed``)."""
    from PIL import Image

    from cardioforger.components import echo_view_anatomy as ea
    from cardioforger.components import echo_view_us_layers as ul

    out = Path(out)
    suffix = renderer.tag or "bmode"
    if save_polar:
        digest = contract.inputs(heart, name, view_record, maps, times_s, renderer.parts_sha256)
    started = time.perf_counter()
    ids, fibre = maps["classes"], maps["fibre_angle_deg"]
    x_m, z_m, pixel = maps["x_m"], maps["z_m"], float(maps["pixel_m"])
    probe = ul.probe_of(view_record)
    size = tuple(view_record["canvas_px"]) if review else None
    with prepare_beat(renderer, heart, name, probe, maps, times_s, view_record.get("variant")) as (
        view,
        finishing,
    ):
        prepared = time.perf_counter()
        clip = renderer.clip
        try:
            renderer.clip = False  # apply the gray law only after finishing the beat
            level = torch.stack([renderer.render_frame(view, t) for t in range(len(ids))])
        finally:
            renderer.clip = clip
        grey, info = finish_beat(renderer, level, finishing)
    if save_polar:
        save_polar_cine(
            out / "polar" / heart / f"{name}.{suffix}.npz",
            grey, x_m, z_m, probe, times_s, renderer, heart, name, pixel, digest,
        )  # fmt: skip
    gain_db, soft, blood, radius = info["gain_db"], info["soft"], info["blood"], info["radius"]
    bands = {}  # median soft-tissue gray of every 1 cm band of range, all frames pooled
    for a in np.arange(0.01, probe.depth_m, 0.01):
        sel = soft & ((radius >= a) & (radius < a + 0.01))[None]
        if int(sel.sum()) >= 200:
            bands[round(float(a) * 100)] = round(float(median(grey[sel])), 3)
    if review:
        folder = out / "mp4" / heart
        folder.mkdir(parents=True, exist_ok=True)
        grey_np = grey.cpu().numpy()
        rgb = compose_bmode(grey_np, probe.fan_mask(*view.grid), size, renderer.range_db)
        fps = round(1.0 / float(np.median(np.diff(times_s))))  # the frame rate of the maps
        ea.encode_mp4(rgb, folder / f"{name}.{suffix}.mp4", fps=fps)
        Image.fromarray(rgb[es]).save(folder / f"{name}.{suffix}.png")
    myocardium = [k for k, v in renderer.acoustics.role_by_id.items() if v == "myocardium"]
    row = {
        "seconds": round(time.perf_counter() - started, 1),
        "prepare_s": round(prepared - started, 1),
        "scatterers": view.cloud.count,
        "acquisitions": len(view.angles),
        "gain_db_applied": round(gain_db, 1),
        "median_grey_soft_tissue": round(float(median(grey[soft])), 3),
        "median_grey_blood": round(float(median(grey[blood])), 3) if blood.any() else None,
        "median_grey_soft_tissue_per_1cm_band_all_frames": bands,
        "fibre_known_fraction_myocardium_es": float(
            np.isfinite(fibre[es][np.isin(ids[es], myocardium)]).mean()
        ),
    }
    print(f"{heart} {name}: {row}", flush=True)
    del view
    torch.cuda.empty_cache()
    return row


def run_heart_maps(
    heart,
    planes,
    out,
    views=None,
    renderer=None,
    device="cuda:0",
    save_polar=False,
    review=True,
):
    """The plane-only route: ``PLANES/maps/HEART/VIEW.npz`` (ids ``classes``, fiber angle to the
    beam) and ``PLANES/views/HEART.json`` (probes), movies written to
    ``OUT/mp4/HEART`` (``review``; without it the polar cine and the summary only)."""
    from cardioforger.components import echo_view_anatomy as ea

    planes, out = Path(planes), Path(out)
    record = ea.load_heart(planes, heart)
    parts = json.loads((planes / "maps" / heart / "parts.json").read_text())["parts"]
    renderer = renderer or Renderer(device)
    renderer.set_acoustics(parts)
    summary = summary_header(renderer)
    for name in views or record["views"]:
        view_record = record["views"][name]
        maps_path = planes / "maps" / heart / f"{name}.npz"
        if view_record.get("status") != "built" or not maps_path.is_file():
            continue
        summary[name] = render_view(
            renderer, heart, name, view_record, load_maps(maps_path), record["times_s"],
            record["landmarks"]["es"], out, review, save_polar,
        )  # fmt: skip
    write_summary(out / f"{renderer.tag or 'bmode'}_{heart}.json", summary)
    return summary


OPEN_MAPS = ("rms_scale", "rms_set", "texture")
"""Renderer settings that map a role or part name to a value: a configuration may add names."""


def configure(renderer, overrides):
    """Set the renderer settings of a configuration (``{attribute: value}``, the attribute's own
    units, e.g. levels as fractions, not grey/255): every key must be an existing setting; a dict
    setting is updated key by key (only known keys, except :data:`OPEN_MAPS`); a JSON list becomes
    a tuple where the default is one. Returns the renderer."""
    for key, value in overrides.items():
        if key.startswith("_") or not hasattr(renderer, key):
            raise KeyError(f"unknown renderer setting {key!r}")
        current = getattr(renderer, key)
        if callable(current) or isinstance(current, torch.Tensor):
            raise KeyError(f"{key!r} is not a setting")
        if isinstance(current, dict):
            if not isinstance(value, dict):
                raise TypeError(f"{key!r} takes a mapping")
            unknown = set(value) - set(current)
            if unknown and key not in OPEN_MAPS:
                raise KeyError(f"unknown keys of {key!r}: {sorted(unknown)}")
            for k, v in value.items():
                current[k] = tuple(v) if isinstance(v, list) else v
        else:
            if isinstance(value, list):
                value = tuple(tuple(v) if isinstance(v, list) else v for v in value)
            setattr(renderer, key, value)
    return renderer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("hearts", nargs="+")
    parser.add_argument(
        "--out", required=True, help="the echo-view run folder (views/, maps/, mp4/)"
    )
    parser.add_argument("--views", nargs="*")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--config",
        type=Path,
        help="JSON {setting: value} of renderer settings that differ from the defaults (quick-loop "
        "studies; the pipeline runs the defaults)",
    )
    parser.add_argument("--tag", help="output suffix instead of bmode")
    parser.add_argument(
        "--interfaces",
        action="store_true",
        help="switch the soft-tissue interface sources on (default: bone surfaces only)",
    )
    parser.add_argument("--planes", help="folder of the plane maps and views/ (default: --out)")
    parser.add_argument(
        "--no-review", action="store_true", help="no movies or posters: the polar cine and summary"
    )
    parser.add_argument(
        "--save-polar",
        action="store_true",
        help="also save the native polar uint8 cine OUT/polar/HEART/VIEW.SUFFIX.npz",
    )
    args = parser.parse_args(argv)
    if (args.config or args.interfaces) and args.tag in (None, "", "bmode"):
        parser.error("use a distinct --tag for custom settings to protect the default cines")
    renderer = Renderer(args.device, interfaces=args.interfaces)
    renderer.tag = args.tag
    if args.config:
        configure(renderer, json.loads(args.config.read_text()))
        renderer.tag = args.tag
    for heart in args.hearts:
        run_heart_maps(
            heart,
            args.planes or args.out,
            args.out,
            args.views,
            renderer,
            save_polar=args.save_polar,
            review=not args.no_review,
        )


if __name__ == "__main__":
    main()
