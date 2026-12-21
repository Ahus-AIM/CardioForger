"""Lagrangian blood magnetisation: particles advected by saved flow, Bloch bSSFP per particle.

Wired into ``MRRenderer`` (``blood_model = "lagrangian"``): the renderer's time-marching engine
(``lagrangian``) steps particles with ``advance`` and ``BSSFPSequence`` (its particle-major
reference streams ``pulse_stream`` per chunk) and accumulates ``deposit_into`` images per
readout, which replace the signal of blood voxels that carry flow. Phase contrast reads the
per-particle velocity at the readout instant.

Pipeline: ``seed_particles`` -> ``advect`` (RK2 through cell-centered saved fields) ->
``bloch_bssfp`` (slab-gated alternating-phase RF, T1/T2 relaxation, signal at TE) -> ``deposit``.

Modeled: per-particle Bloch rotation and relaxation, excitation only while a particle is inside
the slab (box profile, as in ``slice.sample_slab``), advection by saved velocity fields.
Off-resonance enters as a per-particle precession by a field map sampled at the particle
position at the pulse time (held over the TR). Not modeled: gradients and real k-space encoding
of moving spins, inflow re-seeding at open boundaries here (particles that leave the fluid mask
stop, and are counted; the time-marching engine of ``lagrangian`` re-seeds depleted fluid),
sub-grid turbulent motion, diffusion, slice-profile imperfection.

Conventions: SI units for positions and times, milliseconds for T1, T2, TR, TE (as in
``signal.py``). Volumes are indexed [x, y, z] with ``origin_m`` the lower corner of cell (0, 0, 0).
"""

import itertools
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from cardioforger.imaging.mr import signal as signal_module

DEFAULT_BUDGET_BYTES = 256 * 2**20


def _device(device):
    return torch.device(device)


@dataclass(frozen=True)
class SeedInfo:
    count: int
    density_per_voxel: float
    density_per_m3: float
    seed: int


@dataclass(frozen=True)
class Advection:
    trajectories: torch.Tensor  # (T, P, 3) float32, metres
    inside: torch.Tensor  # (T, P) bool; False once a particle has left the fluid domain
    stopped_count: int  # particles that left the domain (host read at the boundary)
    velocities: torch.Tensor | None = None  # (T, P, 3) m/s along the path, zero once stopped
    visible: torch.Tensor | None = None  # (T, P) bool: inside and in that time's own fluid mask


def seed_particles(mask, origin_m, spacing_m, density_per_voxel, seed, device):
    """Uniform random positions inside ``mask`` (nx, ny, nz bool) -> ((P, 3) float32, SeedInfo).

    P = round(density_per_voxel * fluid voxels); a fluid voxel is chosen uniformly (with
    replacement) and the position is uniform inside it, so the expected density is uniform.
    """
    if not density_per_voxel > 0 or not spacing_m > 0:
        raise ValueError("density_per_voxel and spacing_m must be positive")
    device = _device(device)
    mask = torch.as_tensor(mask, device=device).bool()
    if mask.ndim != 3:
        raise ValueError("mask must be (nx, ny, nz)")
    cells = mask.nonzero()
    count = round(density_per_voxel * cells.shape[0])
    if count < 1:
        raise ValueError("mask and density yield no particles")
    gen = torch.Generator(device=device).manual_seed(int(seed))
    pick = torch.randint(0, cells.shape[0], (count,), generator=gen, device=device)
    offset = torch.rand((count, 3), generator=gen, device=device)
    low = torch.as_tensor(origin_m, dtype=torch.float32, device=device)
    positions = low + (cells[pick].float() + offset) * spacing_m
    info = SeedInfo(count, float(density_per_voxel), density_per_voxel / spacing_m**3, int(seed))
    return positions, info


def mac_to_centres(velocity):
    """Staggered (3, nx, ny, nz) lower-face velocity -> cell centers (average of two faces).

    Component i of cell k is 0.5 (v[k] + v[k+1]) along axis i; the last cell has no upper face
    and keeps its lower-face value.
    """
    velocity = torch.as_tensor(velocity)
    out = torch.empty_like(velocity)
    for i in range(3):
        v = velocity[i]
        upper = torch.cat((v.narrow(i, 1, v.shape[i] - 1), v.narrow(i, v.shape[i] - 1, 1)), i)
        out[i] = 0.5 * (v + upper)
    return out


def _frame_getter(velocity_at, count):
    if callable(velocity_at):
        return velocity_at
    if velocity_at.shape[0] != count:
        raise ValueError("velocity tensor length must equal len(times_s)")
    return lambda t: velocity_at[t]


def _sample(field, positions, low, size, *, backend="auto"):
    """Trilinear sample of field (1, 3, nx, ny, nz) at positions (P, 3) -> (P, 3).

    CUDA fuses only grid coordinates; ``backend="torch"`` retains their reference.
    Interpolation always uses the original Torch grid sampler.
    """
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("sample backend must be auto, torch or fused")
    eligible = (
        positions.is_cuda
        and positions.ndim == 2
        and positions.shape[1] == 3
        and positions.is_contiguous()
        and low.shape == size.shape == (3,)
        and low.is_contiguous()
        and size.is_contiguous()
        and all(
            t.dtype == torch.float32 and t.device == positions.device and not t.requires_grad
            for t in (field, positions, low, size)
        )
    )
    if backend == "fused" and not eligible:
        raise ValueError(
            "fused grid needs contiguous CUDA float32 positions and geometry without autograd"
        )
    if backend != "torch" and eligible:
        from cardioforger.imaging.mr import particle_cuda

        grid = particle_cuda.sample_grid(positions, low, size)
    else:
        grid = ((positions - low) * (2.0 / size) - 1.0).flip(-1)[None, None, None]
    out = F.grid_sample(field, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    return out[0, :, 0, 0].T


def _in_mask(positions, mask, low, spacing_m):
    idx = torch.floor((positions - low) / spacing_m).long()
    shape = torch.tensor(mask.shape, device=positions.device)
    ok = ((idx >= 0) & (idx < shape)).all(-1)
    clipped = torch.minimum(idx.clamp(min=0), shape - 1)
    return ok & mask[clipped[:, 0], clipped[:, 1], clipped[:, 2]]


def advance(
    pos,
    alive,
    f0,
    f1,
    dt,
    substeps,
    mask,
    low,
    size,
    spacing_m,
    *,
    backend="auto",
    fuse_interval=True,
):
    """RK2 (midpoint) steps over one saved interval: ``substeps`` steps of ``dt`` through the
    fields ``f0`` -> ``f1`` (1, 3, nx, ny, nz), linear in time. A particle whose step ends
    outside ``mask`` keeps its position and is no longer ``alive``. Returns ``(pos, alive)``.

    ``fuse_interval=False`` retains the original AUTO operator schedule. Explicit
    ``backend="torch"``/``"fused"`` retain their original coordinate-only modes.
    """
    if backend == "auto" and fuse_interval:
        from cardioforger.imaging.mr import advection_cuda

        if advection_cuda.eligible(pos, alive, f0, f1, dt, substeps, mask, low, size, spacing_m):
            return advection_cuda.advance(pos, alive, f0, f1, dt, mask, low, size, spacing_m)

    def vel(x, frac):
        return (1 - frac) * _sample(f0, x, low, size, backend=backend) + frac * _sample(
            f1, x, low, size, backend=backend
        )

    for s in range(substeps):
        a = s / substeps
        k1 = vel(pos, a)
        k2 = vel(pos + 0.5 * dt * k1, a + 0.5 / substeps)
        new = pos + dt * k2
        alive = alive & _in_mask(new, mask, low, spacing_m)
        pos = torch.where(alive[:, None], new, pos)
    return pos, alive


def advect(
    positions,
    velocity_at,
    times_s,
    *,
    origin_m,
    spacing_m,
    mask,
    substeps,
    return_velocity=False,
    mask_at=None,
):
    """RK2 (midpoint) advection through cell-centered fields saved at ``times_s``.

    ``velocity_at`` is a (T, 3, nx, ny, nz) tensor or a callable ``t -> (3, nx, ny, nz)``
    called once per saved index in increasing order. The field is linearly interpolated in time
    within each saved interval (``substeps`` midpoint steps per interval) and trilinearly in
    space; velocity is zero outside ``mask``. A particle whose step ends outside the mask (or
    grid) keeps its last inside position for the rest of the run and is counted. No
    re-seeding: inflow boundaries are not replenished. ``return_velocity`` also records the field
    velocity at each particle position at every saved time (``Advection.velocities``).
    ``mask_at`` (``t -> (nx, ny, nz)`` bool, the fluid mask of saved field ``t``) also records
    ``Advection.visible``: the particle is inside and in that field's own fluid domain, i.e. it
    is blood at that time (a moving wall can cover a particle that the union mask still holds).
    """
    times = [float(t) for t in times_s]
    count = len(times)
    if count < 2 or any(b <= a for a, b in itertools.pairwise(times)):
        raise ValueError("times_s must have at least two strictly increasing entries")
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be an integer >= 1")
    device = positions.device
    mask = torch.as_tensor(mask, device=device).bool()
    low = torch.as_tensor(origin_m, dtype=torch.float32, device=device)
    size = torch.tensor(mask.shape, dtype=torch.float32, device=device) * spacing_m
    maskf = mask.float()
    get = _frame_getter(velocity_at, count)

    def load(t):
        field = torch.as_tensor(get(t), device=device, dtype=torch.float32)
        return (field * maskf)[None]

    pos = positions.to(device=device, dtype=torch.float32).clone()
    alive = _in_mask(pos, mask, low, spacing_m)
    trajectories = [pos.clone()]
    history = [alive.clone()]

    def seen(i):
        own = torch.as_tensor(mask_at(i), device=device).bool()
        return alive & _in_mask(pos, own, low, spacing_m)

    shown = [seen(0)] if mask_at is not None else None
    f0 = load(0)
    speeds = [_sample(f0, pos, low, size) * alive[:, None]] if return_velocity else None
    for i in range(count - 1):
        f1 = load(i + 1)
        dt = (times[i + 1] - times[i]) / substeps
        pos, alive = advance(pos, alive, f0, f1, dt, substeps, mask, low, size, spacing_m)
        trajectories.append(pos.clone())
        history.append(alive.clone())
        if mask_at is not None:
            shown.append(seen(i + 1))
        if return_velocity:
            speeds.append(_sample(f1, pos, low, size) * alive[:, None])
        f0 = f1
    inside = torch.stack(history)
    velocities = torch.stack(speeds) if return_velocity else None
    visible = torch.stack(shown) if mask_at is not None else None
    return Advection(
        torch.stack(trajectories), inside, int((~inside[-1]).sum()), velocities, visible
    )


def _relax(m, e1, e2, m0):
    """Free relaxation: transverse * E2, longitudinal toward M0. m (P, 3), e* broadcast (P,)."""
    return torch.stack((m[:, 0] * e2, m[:, 1] * e2, m0 + (m[:, 2] - m0) * e1), -1)


def _rf(m, cos_a, sin_a, excited):
    """Right-handed rotation about x by the signed angle for particles with ``excited``."""
    y = m[:, 1] * cos_a - m[:, 2] * sin_a
    z = m[:, 1] * sin_a + m[:, 2] * cos_a
    return torch.stack(
        (m[:, 0], torch.where(excited, y, m[:, 1]), torch.where(excited, z, m[:, 2])), -1
    )


def _precess(m, theta):
    """Rotate the transverse magnetisation about z by ``theta`` radians (off-resonance)."""
    c, s = torch.cos(theta), torch.sin(theta)
    return torch.stack((c * m[:, 0] - s * m[:, 1], s * m[:, 0] + c * m[:, 1], m[:, 2]), -1)


def _timeline(times, start_time_s, tr_ms, offset_ms, count, first):
    """Interval index and fraction of the times start + (first + k) TR + offset, clamped."""
    tp = start_time_s + (torch.arange(count, dtype=torch.float64, device=times.device) + first) * (
        tr_ms * 1e-3
    )
    tp = (tp + offset_ms * 1e-3).clamp(times[0], times[-1])
    lo = (torch.searchsorted(times, tp, right=True) - 1).clamp(0, times.numel() - 2)
    return lo, ((tp - times[lo]) / (times[lo + 1] - times[lo])).float()


def pulse_stream(
    trajectories,
    times_s,
    sl,
    *,
    plane,
    slice_thickness_m,
    tr_ms,
    te_ms,
    flip_deg,
    readouts,
    start_time_s,
    pd,
    t1_ms,
    t2_ms,
    catalysation=0,
    off_resonance_hz=None,
    initial="fresh",
    velocities=None,
    readout_positions=False,
    excitation_model=None,
):
    """Generator over readouts k = 0..readouts-1 for the particles ``sl`` of ``trajectories``.

    Yields ``(k, x, signal, v)``: ``x`` the particle positions at the readout instant
    (pulse + TE, linearly interpolated; ``None`` unless ``readout_positions``), ``signal`` the
    complex64 (P,) demodulated signal and ``v`` the (P, 3) velocity at the readout instant
    (interpolated ``velocities`` or ``None``). The physics is documented in ``bloch_bssfp``;
    ``off_resonance_hz`` is ``None`` or a callable ``positions (P, 3) -> (P,)`` Hz evaluated at
    the pulse-time position and held over the TR. ``initial`` is "fresh" (M = (0, 0, pd)) or
    "steady_state_in_slab" (particles in the slab at the first pulse start from the exact
    bSSFP steady state). No host reads.
    """
    device = trajectories.device
    times = torch.as_tensor(times_s, dtype=torch.float64, device=device)
    pulses = readouts + catalysation
    lo, frac = _timeline(times, start_time_s, tr_ms, 0.0, pulses, -catalysation)
    lo_r, frac_r = _timeline(times, start_time_s, tr_ms, te_ms, readouts, 0)
    # small interpolation tables read once before the loop (no host read inside it)
    lo, frac, lo_r, frac_r = lo.tolist(), frac.tolist(), lo_r.tolist(), frac_r.tolist()
    count = sl.stop - sl.start

    def per_particle(value):
        t = torch.as_tensor(value, dtype=torch.float32, device=device)
        return t[sl] if t.ndim else t.expand(count)

    def at(k, table_lo, table_frac, source):
        a, b = source[table_lo[k], sl], source[table_lo[k] + 1, sl]
        return a + table_frac[k] * (b - a)

    sequence = BSSFPSequence(
        plane=plane,
        slice_thickness_m=slice_thickness_m,
        tr_ms=tr_ms,
        te_ms=te_ms,
        flip_deg=flip_deg,
        catalysation=catalysation,
        pd=per_particle(pd),
        t1_ms=per_particle(t1_ms),
        t2_ms=per_particle(t2_ms),
        off_resonance_hz=off_resonance_hz,
        excitation_model=excitation_model,
        start_time_s=start_time_s,
        device=device,
    )
    m = sequence.initial(at(0, lo, frac, trajectories), 0, initial)
    for k in range(pulses):
        m, df = sequence.excite(m, at(k, lo, frac, trajectories), k)
        if k >= catalysation:
            r = k - catalysation
            xr = at(r, lo_r, frac_r, trajectories) if readout_positions else None
            vr = at(r, lo_r, frac_r, velocities) if velocities is not None else None
            yield r, xr, sequence.signal(m, k), vr
        m = sequence.recover(m, df)


class BSSFPSequence:
    """bSSFP pulses of a particle set, each split at the readout (TE).

    Pulse k (k = 0 the first, catalysation pulse included) rotates by (-1)^(k - catalysation)
    flip about x the particles inside the slab at ``x``; ``excite`` relaxes to TE (and
    precesses off resonance), ``signal`` demodulates, ``recover`` relaxes to the next pulse.
    ``pd``, ``t1_ms``, ``t2_ms`` are float32 (P,) or 0-d tensors; ``initial`` gives the start
    state of particles entering before pulse k. Shared by ``pulse_stream`` (particle-major)
    and the time-marching engine of ``lagrangian``, so both apply the same arithmetic.
    Uniform on-resonance initial states reuse one exact solution.
    ``cache_initial=False`` or ``backend="torch"`` retains the full per-particle solve.
    """

    def __init__(
        self,
        *,
        plane,
        slice_thickness_m,
        tr_ms,
        te_ms,
        flip_deg,
        catalysation,
        pd,
        t1_ms,
        t2_ms,
        off_resonance_hz,
        device,
        excitation_model=None,
        start_time_s=0.0,
        backend="auto",
        cache_initial=True,
    ):
        if backend not in ("auto", "torch", "fused"):
            raise ValueError("Bloch backend must be auto, torch or fused")
        self.backend = backend
        self.cache_initial = cache_initial
        self._initial_cache = (None, None)
        self.centre = torch.tensor(plane.center_m, dtype=torch.float32, device=device)
        self.normal = torch.tensor(plane.normal, dtype=torch.float32, device=device)
        self.half = 0.5 * slice_thickness_m
        angle = torch.deg2rad(torch.tensor(float(flip_deg), dtype=torch.float64))
        self.cos_a, self.sin_a = float(torch.cos(angle)), float(torch.sin(angle))
        self.tr_ms, self.te_ms, self.flip_deg = tr_ms, te_ms, flip_deg
        self.catalysation = catalysation
        self.m0, self.t1, self.t2 = pd, t1_ms, t2_ms
        self.e1_te, self.e2_te = torch.exp(-te_ms / t1_ms), torch.exp(-te_ms / t2_ms)
        self.e1_r = torch.exp(-(tr_ms - te_ms) / t1_ms)
        self.e2_r = torch.exp(-(tr_ms - te_ms) / t2_ms)
        self.off_resonance_hz = off_resonance_hz
        self.two_pi = 2.0 * torch.pi * 1e-3
        self.excitation_model = excitation_model
        self.start_time_s = start_time_s

    def _field_time(self, k):
        if self.off_resonance_hz is not None and hasattr(self.off_resonance_hz, "at_time"):
            self.off_resonance_hz.at_time(
                self.start_time_s + (k - self.catalysation) * self.tr_ms * 1e-3
            )

    def sign(self, k):
        return 1.0 if (k - self.catalysation) % 2 == 0 else -1.0

    def in_slab(self, x):
        return ((x - self.centre) @ self.normal).abs() <= self.half

    def initial(self, x, k, initial):
        """Magnetisation just before pulse ``k`` of particles at ``x`` (P, 3): (0, 0, pd), or
        with ``initial = "steady_state_in_slab"`` the exact bSSFP steady state for those in the
        slab (phase of pulse ``k``)."""
        m0, t1, t2 = (v.expand(x.shape[0]) for v in (self.m0, self.t1, self.t2))
        m = torch.stack((torch.zeros_like(m0), torch.zeros_like(m0), m0), -1)
        if initial == "fresh":
            return m
        if initial != "steady_state_in_slab":
            raise ValueError("initial must be 'fresh' or 'steady_state_in_slab'")
        self._field_time(k)
        uniform = (
            self.cache_initial
            and self.backend != "torch"
            and self.off_resonance_hz is None
            and self.excitation_model is None
            and all(
                not v.requires_grad
                and v.device == x.device
                and (v.ndim == 0 or (v.ndim == 1 and v.stride(0) == 0))
                for v in (self.m0, self.t1, self.t2)
            )
        )
        if uniform:
            if not len(x):
                return m
            key = (
                self.tr_ms,
                self.flip_deg,
                self.two_pi,
                *((id(v), v._version) for v in (self.m0, self.t1, self.t2)),
            )
            if key != self._initial_cache[0]:
                values = [v.reshape(-1)[:1] for v in (self.m0, self.t1, self.t2)]
                steady = self._initial_steady(*values, torch.zeros_like(values[0]), self.flip_deg)
                self._initial_cache = key, steady
            mx, my, mz = self._initial_cache[1]
        else:
            f0 = (
                self.off_resonance_hz(x)
                if self.off_resonance_hz is not None
                else torch.zeros_like(m0)
            )
            flip = self.flip_deg if self.excitation_model is None else self.excitation_model(x)
            mx, my, mz = self._initial_steady(m0, t1, t2, f0, flip)
        sign0 = self.sign(k)
        steady = torch.stack((sign0 * mx, sign0 * my, mz), -1)
        return torch.where(self.in_slab(x)[:, None], steady, m)

    def _initial_steady(self, m0, t1, t2, f0, flip):
        """Unchanged FP64 solve and FP32 recovery, before the pulse-phase sign."""
        tr_ms = self.tr_ms
        plus = signal_module.bssfp_steady_state_vector(m0, t1, t2, tr_ms, flip, f0)
        plus = plus.to(torch.float32)
        e1_tr, e2_tr = torch.exp(-tr_ms / t1), torch.exp(-tr_ms / t2)
        theta = self.two_pi * f0 * tr_ms
        mx, my = plus[:, 0] * e2_tr, plus[:, 1] * e2_tr
        mx, my = (
            -(torch.cos(theta) * mx - torch.sin(theta) * my),
            -(torch.sin(theta) * mx + torch.cos(theta) * my),
        )
        mz = m0 + (plus[:, 2] - m0) * e1_tr
        return mx, my, mz

    def excite(self, m, x, k):
        """Pulse ``k`` at positions ``x``, then relaxation to TE; returns ``(m, df)``."""
        self._field_time(k)
        ca, sa = self.cos_a, self.sin_a
        if self.excitation_model is not None:
            angle = torch.deg2rad(self.excitation_model(x))
            ca, sa = torch.cos(angle), torch.sin(angle)
        excited = self.in_slab(x)
        from cardioforger.imaging.mr import particle_cuda

        fused = self.excitation_model is None and particle_cuda.eligible_bloch(
            m, self.e1_te, self.e2_te, self.m0
        )
        if self.backend == "fused" and not fused:
            raise ValueError("fused Bloch needs CUDA float32 without autograd or excitation model")
        if self.backend != "torch" and fused:
            m = particle_cuda.relax(
                m, self.e1_te, self.e2_te, self.m0, excited=excited, ca=ca, sa=self.sign(k) * sa
            )
        else:
            m = _rf(m, ca, self.sign(k) * sa, excited)
            m = _relax(m, self.e1_te, self.e2_te, self.m0)
        df = None if self.off_resonance_hz is None else self.off_resonance_hz(x)
        if df is not None:
            m = _precess(m, self.two_pi * df * self.te_ms)
        return m, df

    def signal(self, m, k):
        """Demodulated complex64 (P,) signal at TE of pulse ``k``."""
        sign = self.sign(k)
        return torch.complex(-sign * m[:, 1], sign * m[:, 0])

    def recover(self, m, df):
        """Relaxation (and precession) from TE to the next pulse."""
        from cardioforger.imaging.mr import particle_cuda

        fused = particle_cuda.eligible_bloch(m, self.e1_r, self.e2_r, self.m0)
        if self.backend == "fused" and not fused:
            raise ValueError("fused Bloch needs CUDA float32 without autograd")
        if self.backend != "torch" and fused:
            m = particle_cuda.relax(m, self.e1_r, self.e2_r, self.m0)
        else:
            m = _relax(m, self.e1_r, self.e2_r, self.m0)
        if df is not None:
            m = _precess(m, self.two_pi * df * (self.tr_ms - self.te_ms))
        return m


def bloch_bssfp(
    trajectories,
    times_s,
    *,
    plane,
    slice_thickness_m,
    tr_ms,
    te_ms,
    flip_deg,
    readouts,
    start_time_s,
    pd,
    t1_ms,
    t2_ms,
    catalysation=0,
    budget_bytes=DEFAULT_BUDGET_BYTES,
    off_resonance_hz=None,
    initial="fresh",
):
    """Complex bSSFP signal (R, P) of particles moving along ``trajectories`` (T, P, 3).

    Pulse k (k = -catalysation .. readouts-1) occurs at start_time_s + k TR, rotates by
    (-1)^k flip about x for particles with |(x - center) . normal| <= thickness/2 at that time
    (position linearly interpolated between saved times, clamped outside their range), then the
    magnetisation relaxes to TE (read: transverse signal), then to TR. Gradients are not
    modeled; off-resonance (optional ``off_resonance_hz``: callable positions -> Hz) is a
    precession about z during each interval. Start: M = (0, 0, pd) or, with
    ``initial = "steady_state_in_slab"``, the exact steady state for particles in the slab at
    the first pulse. The alternating RF phase is demodulated (-1)^k and a fixed +90 degree phase
    is applied so the static on-resonance steady state is real and positive and equals
    ``signal.bssfp_steady_state`` for particles that stay in the slab. ``pd``, ``t1_ms``,
    ``t2_ms`` are floats or (P,) tensors. Particles are processed in chunks that fit
    ``budget_bytes`` (results do not depend on the chunking).
    """
    if not 0 < te_ms < tr_ms or readouts < 1 or catalysation < 0:
        raise ValueError("require 0 < te_ms < tr_ms, readouts >= 1, catalysation >= 0")
    device = trajectories.device
    if len(times_s) != trajectories.shape[0] or len(times_s) < 2:
        raise ValueError("times_s must match the trajectory length (>= 2)")
    particles = trajectories.shape[1]
    bytes_per = 4 * 40 + 8 * readouts
    chunk = max(1, int(budget_bytes) // bytes_per)
    out = torch.empty((readouts, particles), dtype=torch.complex64, device=device)
    for start in range(0, particles, chunk):
        sl = slice(start, min(start + chunk, particles))
        stream = pulse_stream(
            trajectories,
            times_s,
            sl,
            plane=plane,
            slice_thickness_m=slice_thickness_m,
            tr_ms=tr_ms,
            te_ms=te_ms,
            flip_deg=flip_deg,
            readouts=readouts,
            start_time_s=start_time_s,
            pd=pd,
            t1_ms=t1_ms,
            t2_ms=t2_ms,
            catalysation=catalysation,
            off_resonance_hz=off_resonance_hz,
            initial=initial,
        )
        for k, _, signal, _ in stream:
            out[k, sl] = signal
    return out


def deposit(signal, positions, plane, protocol, device, *, density_per_m3):
    """Bilinear deposition of particle signals (P,) complex into the (ny, nx) image plane.

    Pixel (row, col) has center at plane coordinates (v, u) = ((row - (ny-1)/2) dv,
    (col - (nx-1)/2) du), u along ``readout_axis``, v along ``phase_axis``, as in
    ``slice.slab_points``. Particles with |w| > thickness/2 (w along ``normal``) deposit
    nothing. Normalization: image = sum(weight * signal) / (density_per_m3 * du dv * thickness),
    i.e. the signal divided by the expected number of slab particles per pixel, so a uniform
    cloud of density rho of identical particles gives their common signal in every pixel (the
    slab-mean voxel image), up to Poisson noise ~ 1/sqrt(rho du dv thickness) and a half-weight
    falloff within one pixel of the field-of-view edge.
    """
    if not density_per_m3 > 0:
        raise ValueError("density_per_m3 must be positive")
    device = _device(device)
    ny, nx = protocol.matrix
    dv, du = protocol.fov_m[0] / ny, protocol.fov_m[1] / nx
    unit = {"dtype": torch.float32, "device": device}
    rel = positions.to(device=device, dtype=torch.float32) - torch.tensor(plane.center_m, **unit)
    u = rel @ torch.tensor(plane.readout_axis, **unit)
    v = rel @ torch.tensor(plane.phase_axis, **unit)
    w = rel @ torch.tensor(plane.normal, **unit)
    keep = w.abs() <= 0.5 * protocol.slice_thickness_m
    col = u / du + (nx - 1) / 2
    row = v / dv + (ny - 1) / 2
    c0, r0 = torch.floor(col), torch.floor(row)
    fc, fr = col - c0, row - r0
    sig = torch.view_as_real(signal.to(device=device, dtype=torch.complex64))
    flat = torch.zeros((ny * nx, 2), dtype=torch.float32, device=device)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        weight = (fr if dr else 1 - fr) * (fc if dc else 1 - fc)
        r, c = r0.long() + dr, c0.long() + dc
        ok = keep & (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        index = (r.clamp(0, ny - 1) * nx + c.clamp(0, nx - 1))[ok]
        flat.index_add_(0, index, sig[ok] * weight[ok, None])
    norm = density_per_m3 * du * dv * protocol.slice_thickness_m
    return torch.view_as_complex(flat.contiguous()).reshape(ny, nx) / norm


class DepositGeometry:
    """Plane coordinates of particles for ``deposit_into`` (built once per device/protocol)."""

    def __init__(self, plane, protocol, device):
        unit = {"dtype": torch.float32, "device": _device(device)}
        self.ny, self.nx = protocol.matrix
        self.dv, self.du = protocol.fov_m[0] / self.ny, protocol.fov_m[1] / self.nx
        self.half = 0.5 * protocol.slice_thickness_m
        self.centre = torch.tensor(plane.center_m, **unit)
        self.axes = torch.tensor([plane.readout_axis, plane.phase_axis, plane.normal], **unit)
        self.thickness = protocol.slice_thickness_m

    def norm(self, density_per_m3):
        if not density_per_m3 > 0:
            raise ValueError("density_per_m3 must be positive")
        return density_per_m3 * self.du * self.dv * self.thickness


@dataclass(frozen=True)
class DepositStencil:
    """One readout's bilinear support, shared by exclusion and both encodings.

    This is local scratch, not a trajectory cache: it rejects changed positions or
    geometry. Particles outside the support still carry their physical history.
    """

    positions: torch.Tensor
    position_version: int
    geometry_signature: tuple
    keep: torch.Tensor
    c0: torch.Tensor
    r0: torch.Tensor
    fc: torch.Tensor
    fr: torch.Tensor

    def support(self):
        ny, nx = self.geometry_signature[:2]
        return self.keep & (self.r0 >= -1) & (self.r0 < ny) & (self.c0 >= -1) & (self.c0 < nx)

    def validate_positions(self, positions):
        if self.positions is not positions or self.position_version != positions._version:
            raise ValueError("deposit stencil belongs to different positions or geometry")

    def validate(self, positions, geometry):
        self.validate_positions(positions)
        if self.geometry_signature != _deposit_signature(geometry):
            raise ValueError("deposit stencil belongs to different positions or geometry")


def _deposit_signature(g):
    return (
        g.ny,
        g.nx,
        g.dv,
        g.du,
        g.half,
        id(g.centre),
        g.centre._version,
        id(g.axes),
        g.axes._version,
    )


def prepare_deposit(positions, geometry):
    """Original plane mapping, evaluated once for one readout."""
    g = geometry
    coords = (positions.to(torch.float32) - g.centre) @ g.axes.T
    keep = coords[:, 2].abs() <= g.half
    col = coords[:, 0] / g.du + (g.nx - 1) / 2
    row = coords[:, 1] / g.dv + (g.ny - 1) / 2
    c0, r0 = torch.floor(col), torch.floor(row)
    return DepositStencil(
        positions,
        positions._version,
        _deposit_signature(g),
        keep,
        c0.long(),
        r0.long(),
        col - c0,
        row - r0,
    )


def deposit_into(
    flat, signal, positions, geometry, *, weight=None, count=None, stencil=None, backend="auto"
):
    """Accumulate bilinear deposits of ``signal`` (P,) complex into ``flat`` (ny*nx, 2) float32.

    Same mapping as ``deposit`` but without boolean indexing (no host synchronization): out of
    slab or out of plane particles get zero weight. ``weight`` (P,) scales each particle (for
    example 0 for particles that are not blood at this time); ``count`` (ny*nx,) float32, when
    given, accumulates the kernel weights themselves (the local particle count, for a mean).
    The caller normalizes (``geometry.norm`` for a density, or by ``count``). CUDA
    uses one allocation-free scatter kernel; ``backend="torch"`` retains the
    reference. CPU, autograd and noncontiguous outputs use the Torch path.
    """
    if backend not in ("auto", "torch", "fused"):
        raise ValueError("deposit backend must be auto, torch or fused")
    g = geometry
    if stencil is None:
        stencil = prepare_deposit(positions, geometry)
    else:
        stencil.validate(positions, geometry)
    tensors = (flat, signal, positions, stencil.fc, stencil.fr) + (
        () if weight is None else (weight,)
    )
    if count is not None:
        tensors += (count,)
    eligible = (
        flat.is_cuda
        and flat.shape == (g.ny * g.nx, 2)
        and signal.shape == (len(positions),)
        and (weight is None or weight.shape == (len(positions),))
        and flat.dtype == torch.float32
        and flat.is_contiguous()
        and (
            count is None
            or (
                count.shape == (g.ny * g.nx,)
                and count.dtype == torch.float32
                and count.is_contiguous()
            )
        )
        and all(t.device == flat.device and not t.requires_grad for t in tensors)
    )
    if backend == "fused" and not eligible:
        raise ValueError("fused deposit needs contiguous CUDA float32 outputs and no autograd")
    if backend != "torch" and eligible:
        from cardioforger.imaging.mr import particle_cuda

        particle_cuda.deposit(flat, signal, stencil, weight, count)
        return
    keep, c0, r0, fc, fr = stencil.keep, stencil.c0, stencil.r0, stencil.fc, stencil.fr
    sig = torch.view_as_real(signal.to(torch.complex64))
    scale = keep.float() if weight is None else keep * weight.to(torch.float32)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        kernel = (fr if dr else 1 - fr) * (fc if dc else 1 - fc)
        r, c = r0 + dr, c0 + dc
        ok = (r >= 0) & (r < g.ny) & (c >= 0) & (c < g.nx)
        index = r.clamp(0, g.ny - 1) * g.nx + c.clamp(0, g.nx - 1)
        w = kernel * ok * scale
        flat.index_add_(0, index, sig * w[:, None])
        if count is not None:
            count.index_add_(0, index, w)
