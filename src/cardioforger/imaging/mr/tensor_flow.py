"""Differentiable MR flow laws and fixed-support particle history reference.

Continuous values are recomputed on every call; this module holds no autograd
cache. Boolean fluid/solid membership, census births, first-pulse identities,
nearest-frame visibility and interpolation/deposition cells are piecewise
branches, not differentiated anatomy or particle creation. Callers must retain
their source histories and regenerate branch decisions after a branch crossing.
All numerical operations stay on the inputs' device (including CUDA).

Units match ``flow``, ``mr.spins`` and ``mr.lagrangian``: metres, seconds,
velocities in m/s, relaxation/TR/TE in ms, RF degrees and frequency in Hz.
The original implementations remain the independent execution references.
"""

from dataclasses import dataclass
from functools import lru_cache

import torch
import torch.nn.functional as F


def eulerian_flow_factors(
    signal,
    velocity,
    has_flow,
    plane_normal,
    *,
    spacing_m,
    slice_thickness_m,
    t_inflow_s,
    v_dephase_m_s,
    fresh_signal,
):
    """Original illustrative inflow/dephasing laws with tensor controls.

    ``velocity`` is world-component-first (3, nx, ny, nz); each spatial
    dimension must have >=2 cells. ``has_flow`` is an explicit boolean branch.
    Squared spread is evaluated directly, avoiding sqrt(0)'s undefined gradient
    in stationary/constant fields. This is algebraically the original law.
    """
    if velocity.ndim != 4 or velocity.shape[0] != 3 or min(velocity.shape[1:]) < 2:
        raise ValueError("velocity must have shape (3, nx, ny, nz), each dimension >=2")
    normal_velocity = torch.einsum("c,cxyz->xyz", plane_normal, velocity)
    fraction = (normal_velocity.abs() * t_inflow_s / slice_thickness_m).clamp(0, 1)
    replaced = signal + (fresh_signal - signal) * fraction
    # Differences per voxel already equal spacing * physical gradient. This
    # also avoids a tensor spacing having to enter torch.gradient's API.
    squared_spread = sum(g.square() for v in velocity for g in torch.gradient(v))
    return torch.where(has_flow, replaced * torch.exp(-squared_spread / v_dephase_m_s**2), signal)


def phase_contrast(velocity, encoding_axis, venc_m_s):
    """Instantaneous pi (v.axis)/venc; velocity is (..., 3), axis is (3,)."""
    return torch.pi * (velocity @ encoding_axis) / venc_m_s


def encode_phase(signal, phase):
    """Apply the first-moment phase without changing the reference signal."""
    return signal * torch.complex(torch.cos(phase), torch.sin(phase))


def sample_velocity(field, positions, origin_m, spacing_m):
    """Trilinear cell-centered field (C,nx,ny,nz) -> (P,C), zero padding.

    ``origin_m`` is the lower corner of source cell zero, as in spins._sample;
    saved FlowField.origin_m instead denotes its *center* and needs half a cell
    subtracted by the adapter. Positions, fields, origin and spacing can all
    carry gradients. No nearest-neighbor fluid mask is implicitly invented.
    """
    if field.ndim != 4 or positions.ndim != 2 or positions.shape[-1] != 3:
        raise ValueError("field must be (C,nx,ny,nz) and positions (P,3)")
    size = positions.new_tensor(field.shape[1:]) * spacing_m
    grid = ((positions - origin_m) * (2 / size) - 1).flip(-1)[None, None, None]
    sampled = F.grid_sample(
        field[None], grid, mode="bilinear", padding_mode="zeros", align_corners=False
    )
    return sampled[0, :, 0, 0].T


def fluid_membership(positions, mask, origin_m, spacing_m):
    """Explicit piecewise nearest-cell mask branch, matching spins._in_mask."""
    cell = torch.floor((positions - origin_m) / spacing_m).long()
    shape = torch.tensor(mask.shape, device=positions.device)
    inside = ((cell >= 0) & (cell < shape)).all(-1)
    clipped = torch.minimum(cell.clamp_min(0), shape - 1)
    return inside & mask[clipped[:, 0], clipped[:, 1], clipped[:, 2]]


@dataclass(frozen=True)
class ParticleHistory:
    """Fixed-capacity history with all census identities retained explicitly.

    ``birth_frame`` is the saved frame where each particle first exists, with
    initial/newborn positions supplied in the original ``positions`` array.
    Slots before birth are padding, never blood. ``step_alive`` stores every
    RK2 survival branch (interval,substep,particle), before end-frame births.
    ``visible`` includes the frame's own fluid mask; extra scene-solid exclusion
    belongs in the readout contributor mask, not the advected velocity field.
    """

    trajectories: torch.Tensor
    alive: torch.Tensor
    visible: torch.Tensor
    velocities: torch.Tensor
    step_alive: torch.Tensor
    birth_frame: torch.Tensor


def advect_particles(
    positions,
    fields,
    times_s,
    *,
    origin_m,
    spacing_m,
    union_mask,
    frame_masks=None,
    substeps=1,
    birth_frame=None,
    survival_branches=None,
):
    """Full midpoint RK2 through every saved interval, linear time interpolation.

    Input ``fields`` is (T,3,nx,ny,nz), with original union-mask zeroing. A stopped
    particle keeps its last inside position. Explicit ``birth_frame`` permits
    replay of an externally recorded census/reseed history in fixed slots;
    discrete creation/counts/random draws are never differentiated. No implicit
    reseeding, compaction, time resampling or synthetic velocity is performed.

    Optional ``survival_branches`` replays a recorded (T-1,S,P) bool history for
    local fixed-branch derivatives. The caller is responsible for checking that
    a changed state remains in that branch region; omitting it recomputes all
    membership decisions and returns the resulting branches for inspection.
    """
    if isinstance(substeps, bool) or not isinstance(substeps, int) or substeps < 1:
        raise ValueError("substeps must be a positive integer")
    if fields.ndim != 5 or fields.shape[0] != len(times_s) or len(times_s) < 2:
        raise ValueError("fields must be (T,3,nx,ny,nz) matching at least two saved times")
    if bool((times_s[1:] <= times_s[:-1]).any()):
        raise ValueError("saved times must be strictly increasing")
    count, particles = fields.shape[0], positions.shape[0]
    if birth_frame is None:
        birth_frame = torch.zeros(particles, dtype=torch.long, device=positions.device)
    if birth_frame.shape != (particles,) or birth_frame.dtype != torch.long:
        raise ValueError("birth_frame must be an int64 particle vector")
    if bool(((birth_frame < 0) | (birth_frame >= count)).any()):
        raise ValueError("birth_frame must identify a supplied saved frame")
    if survival_branches is not None and survival_branches.shape != (
        count - 1,
        substeps,
        particles,
    ):
        raise ValueError("survival_branches must be (T-1,substeps,P)")
    if frame_masks is None:
        frame_masks = union_mask[None].expand(count, *union_mask.shape)
    pos = positions
    alive = (birth_frame == 0) & fluid_membership(pos, union_mask, origin_m, spacing_m)
    tracks, alive_history, visible, speeds, branches = [], [], [], [], []
    fields = fields * union_mask

    def record(frame, field):
        tracks.append(pos)
        alive_history.append(alive)
        visible.append(alive & fluid_membership(pos, frame_masks[frame], origin_m, spacing_m))
        speeds.append(sample_velocity(field, pos, origin_m, spacing_m) * alive[:, None])

    record(0, fields[0])
    for interval in range(count - 1):
        dt = (times_s[interval + 1] - times_s[interval]) / substeps
        f0, f1 = fields[interval], fields[interval + 1]

        def velocity(x, fraction, f0=f0, f1=f1):
            return (1 - fraction) * sample_velocity(f0, x, origin_m, spacing_m) + (
                fraction * sample_velocity(f1, x, origin_m, spacing_m)
            )

        interval_branches = []
        for step in range(substeps):
            fraction = step / substeps
            k1 = velocity(pos, fraction)
            k2 = velocity(pos + 0.5 * dt * k1, fraction + 0.5 / substeps)
            new = pos + dt * k2
            decision = (
                fluid_membership(new, union_mask, origin_m, spacing_m)
                if survival_branches is None
                else survival_branches[interval, step]
            )
            alive = alive & decision
            pos = torch.where(alive[:, None], new, pos)
            interval_branches.append(alive)
        branches.append(torch.stack(interval_branches))
        born = birth_frame == interval + 1
        # New slots retain their explicitly supplied starting positions.
        alive = alive | (born & fluid_membership(pos, union_mask, origin_m, spacing_m))
        record(interval + 1, f1)
    return ParticleHistory(
        torch.stack(tracks),
        torch.stack(alive_history),
        torch.stack(visible),
        torch.stack(speeds),
        torch.stack(branches),
        birth_frame,
    )


def interpolate_history(history, times_s, query_times_s):
    """Linear saved-history interpolation with differentiable time weights.

    Interval identities from searchsorted are piecewise constant. A query outside
    the saved history is an error.
    """
    if len(times_s) < 2 or history.shape[0] != len(times_s):
        raise ValueError("history must match at least two saved times")
    if bool((times_s[1:] <= times_s[:-1]).any()):
        raise ValueError("saved times must be strictly increasing")
    if bool(((query_times_s < times_s[0]) | (query_times_s > times_s[-1])).any()):
        raise ValueError("query lies outside the supplied saved history")
    query = query_times_s
    index = (torch.searchsorted(times_s.contiguous(), query.contiguous(), right=True) - 1).clamp(
        0, len(times_s) - 2
    )
    fraction = (query - times_s[index]) / (times_s[index + 1] - times_s[index])
    weight = fraction.to(history.dtype).reshape(*fraction.shape, *((1,) * (history.ndim - 1)))
    return history[index] + weight * (history[index + 1] - history[index])


def _relax(m, pd, t1_ms, t2_ms, duration_ms, frequency_hz):
    # The original sequence evaluates/reuses these coefficients in the spin
    # state's precision. Cast explicitly, retaining gradients, so FP64 timing
    # controls preserve their input values until TR-TE is formed.
    pd, t1_ms, t2_ms, duration_ms, frequency_hz = (
        torch.as_tensor(v, dtype=m.dtype, device=m.device)
        for v in (pd, t1_ms, t2_ms, duration_ms, frequency_hz)
    )
    e1, e2 = torch.exp(-duration_ms / t1_ms), torch.exp(-duration_ms / t2_ms)
    theta = ((2 * torch.pi * 1e-3) * frequency_hz) * duration_ms
    cosine, sine = torch.cos(theta), torch.sin(theta)
    x, y = m[..., 0] * e2, m[..., 1] * e2
    return torch.stack(
        (cosine * x - sine * y, sine * x + cosine * y, pd + (m[..., 2] - pd) * e1), -1
    )


def fresh_magnetization(pd, particles):
    """Explicit fresh/new-spin state (0,0,PD); PD remains differentiable."""
    m0 = pd.expand(particles)
    return torch.stack((torch.zeros_like(m0), torch.zeros_like(m0), m0), -1)


def steady_magnetization(pd, t1_ms, t2_ms, tr_ms, flip_deg, frequency_hz, *, phase_sign=1):
    """Pre-pulse alternating-RF steady state, differentiable in all controls.

    This uses the unchanged independent matrix equation from signal.py, then
    its original one-TR recovery and demodulation, matching BSSFPSequence.initial.
    Plane gating is deliberately external so inherited/fresh/steady newborn
    states are explicit in the census record.
    """
    from cardioforger.imaging.mr.signal import bssfp_steady_state_vector

    plus = bssfp_steady_state_vector(pd, t1_ms, t2_ms, tr_ms, flip_deg, frequency_hz).to(pd.dtype)
    before = _relax(plus, pd, t1_ms, t2_ms, tr_ms, frequency_hz)
    return torch.stack(
        (-phase_sign * before[..., 0], -phase_sign * before[..., 1], before[..., 2]), -1
    )


@dataclass(frozen=True)
class BlochHistory:
    """Every pulse state is retained; readouts exclude only catalysation pulses."""

    signal: torch.Tensor
    final_state: torch.Tensor
    pulse_states: torch.Tensor
    active: torch.Tensor


def bloch_pulse_train(
    pulse_positions,
    *,
    initial_state,
    pd,
    t1_ms,
    t2_ms,
    tr_ms,
    te_ms,
    flip_deg,
    frequency_hz,
    excited,
    catalysation=0,
    first_pulse=None,
    excitation_scale=None,
    execution="torch",
    block_pulses=16,
):
    """Complete alternating-phase RF/Bloch train on explicit pulse positions.

    ``pulse_positions`` is (K,P,3). ``frequency_hz`` is scalar, (P,), or (K,P),
    sampled by the caller at *each pulse's current positions* and held over TR.
    ``excited`` is (K,P) slab/solid membership. Continuous B1/slice excitation is
    ``excitation_scale`` (broadcastable to K,P); exact box-profile membership
    remains explicit. ``first_pulse`` (P int64) records each census birth's first
    RF pulse. ``initial_state`` (P,3) holds supplied fresh, steady or inherited
    states and is inserted exactly at that pulse. Dead-particle visibility must
    be applied on readout/deposition, preserving their existing Bloch history.

    ``execution='compiled'`` opts into an Inductor-compiled real-valued
    recurrence, retaining the Torch execution reference and every pulse. The
    compiled callable caches code only, never parameter values or a prior
    autograd graph. Bounded blocks (default 16 pulses) carry the magnetisation
    and full gradient graph across every block. Shape/block specialization and
    compilation are setup costs to report separately; block scheduling remains
    in the iteration. No <=10 ms complete-workflow claim is implied.

    ``execution='compiled_coefficients'`` additionally forms the fresh dynamic
    relaxation/RF/precession coefficients before the block loop. Expanded per-particle controls keep
    shared-parameter reductions outside the compiled recurrence; every coefficient retains its full
    autograd graph. FP64 is the compiled fixture precision; FP32 native-history equality is not
    covered. Original production defaults are unchanged.

    ``execution='fused_coefficients'`` uses one full-history CUDA forward and
    reverse recurrence instead of compiled blocks. Every pulse signal, echo
    state, final state and coefficient/state VJP is retained. Incoming states
    are saved for the reverse pass, avoiding inverse relaxation near zero
    decay. Higher-order backward recomputes the Torch map. ``block_pulses``
    only affects the compiled variants; no pulse count is reduced.
    """
    pulses, particles = pulse_positions.shape[:2]
    if catalysation < 0 or catalysation >= pulses:
        raise ValueError("catalysation must leave at least one readout")
    if initial_state.shape != (particles, 3) or excited.shape != (pulses, particles):
        raise ValueError("initial_state must be (P,3) and excited must be (K,P)")
    if first_pulse is None:
        first_pulse = torch.zeros(particles, dtype=torch.long, device=pulse_positions.device)
    if first_pulse.shape != (particles,) or first_pulse.dtype != torch.long:
        raise ValueError("first_pulse must be an int64 particle vector")
    if bool((first_pulse < 0).any()):
        raise ValueError("first_pulse must be nonnegative (including catalysation)")
    if execution not in ("torch", "compiled", "compiled_coefficients", "fused_coefficients"):
        raise ValueError("Unsupported Bloch execution mode")
    arguments = (initial_state, pd, t1_ms, t2_ms, tr_ms, te_ms)
    if execution == "torch":
        signal_ri, state, states, active = _bloch_real(
            *arguments,
            flip_deg,
            frequency_hz,
            excited,
            first_pulse,
            excitation_scale,
            catalysation,
        )
    elif execution == "fused_coefficients":
        from cardioforger.imaging.mr.tensor_bloch_cuda import fused_bloch

        frequency = torch.broadcast_to(frequency_hz, (pulses, particles))
        flip = torch.broadcast_to(flip_deg, (pulses, particles))
        scale = (
            None
            if excitation_scale is None
            else torch.broadcast_to(excitation_scale, (pulses, particles))
        )
        shared, spatial = _bloch_coefficients(
            initial_state, pd, t1_ms, t2_ms, tr_ms, te_ms, flip, frequency, scale
        )
        signal_ri, state, states, active = fused_bloch(
            (initial_state, *shared, *spatial), excited, first_pulse, catalysation
        )
        signal_ri = signal_ri[catalysation:]
    else:
        if isinstance(block_pulses, bool) or not isinstance(block_pulses, int) or block_pulses < 1:
            raise ValueError("block_pulses must be a positive integer")
        coefficient_mode = execution == "compiled_coefficients"
        kernel = _compiled_coefficient_bloch() if coefficient_mode else _compiled_bloch()
        frequency = torch.broadcast_to(frequency_hz, (pulses, particles))
        flip = torch.broadcast_to(flip_deg, (pulses, particles))
        scale = (
            None
            if excitation_scale is None
            else torch.broadcast_to(excitation_scale, (pulses, particles))
        )
        offsets = torch.arange(pulses, dtype=torch.long, device=initial_state.device)
        coefficients = (
            _bloch_coefficients(
                initial_state, pd, t1_ms, t2_ms, tr_ms, te_ms, flip, frequency, scale
            )
            if coefficient_mode
            else None
        )
        state = torch.zeros_like(initial_state)
        all_signals, all_states, all_active = [], [], []
        for start in range(0, pulses, block_pulses):
            stop = min(start + block_pulses, pulses)
            if coefficient_mode:
                shared, spatial = coefficients
                block_signal, state, block_states, block_active = kernel(
                    initial_state,
                    state,
                    *shared,
                    *(v[start:stop] for v in spatial),
                    excited[start:stop],
                    first_pulse,
                    offsets[start],
                    catalysation,
                )
            else:
                block_signal, state, block_states, block_active = kernel(
                    *arguments,
                    flip[start:stop],
                    frequency[start:stop],
                    excited[start:stop],
                    first_pulse,
                    None if scale is None else scale[start:stop],
                    catalysation,
                    state,
                    offsets[start],
                    True,
                )
            all_signals.append(block_signal)
            all_states.append(block_states)
            all_active.append(block_active)
        signal_ri = torch.cat(all_signals)[catalysation:]
        states, active = torch.cat(all_states), torch.cat(all_active)
    return BlochHistory(torch.complex(signal_ri[..., 0], signal_ri[..., 1]), state, states, active)


@lru_cache(maxsize=1)
def _compiled_bloch():
    return torch.compile(_bloch_real, fullgraph=True, dynamic=False)


@lru_cache(maxsize=1)
def _compiled_coefficient_bloch():
    return torch.compile(_bloch_coefficient_block, fullgraph=True, dynamic=False)


def _bloch_coefficients(state, pd, t1_ms, t2_ms, tr_ms, te_ms, flip, frequency, scale):
    """Fresh graph; move shared-control reductions outside the pulse recurrence."""
    pd, t1, t2, te, remaining, frequency = (
        torch.as_tensor(v, dtype=state.dtype, device=state.device)
        for v in (pd, t1_ms, t2_ms, te_ms, tr_ms - te_ms, frequency)
    )
    particles = state.shape[0]
    shared = tuple(
        v.expand(particles)
        for v in (
            pd,
            torch.exp(-te / t1),
            torch.exp(-te / t2),
            torch.exp(-remaining / t1),
            torch.exp(-remaining / t2),
        )
    )
    angle = torch.deg2rad(flip.to(torch.float64) if scale is None else flip * scale)
    theta_te = ((2 * torch.pi * 1e-3) * frequency) * te
    theta_r = ((2 * torch.pi * 1e-3) * frequency) * remaining
    spatial = tuple(
        v.to(state.dtype)
        for v in (
            torch.cos(angle),
            torch.sin(angle),
            torch.cos(theta_te),
            torch.sin(theta_te),
            torch.cos(theta_r),
            torch.sin(theta_r),
        )
    )
    return shared, spatial


def _coefficient_relax(state, pd, e1, e2, cosine, sine):
    x, y, z = state.unbind(-1)
    x, y = x * e2, y * e2
    return torch.stack((cosine * x - sine * y, sine * x + cosine * y, pd + (z - pd) * e1), -1)


def _bloch_coefficient_block(
    initial_state,
    state,
    pd,
    e1_te,
    e2_te,
    e1_r,
    e2_r,
    rf_cos,
    rf_sin,
    te_cos,
    te_sin,
    r_cos,
    r_sin,
    excited,
    first_pulse,
    pulse_offset,
    catalysation,
):
    """Only per-particle arithmetic inside a bounded block; full carried adjoint."""
    signals, states, active_history = [], [], []
    for pulse in range(excited.shape[0]):
        number = pulse + pulse_offset
        state = torch.where((first_pulse == number)[:, None], initial_state, state)
        active = first_pulse <= number
        sign = 1 - 2 * ((number - catalysation) % 2)
        x, y, z = state.unbind(-1)
        rotated = torch.stack(
            (
                x,
                y * rf_cos[pulse] - z * sign * rf_sin[pulse],
                y * sign * rf_sin[pulse] + z * rf_cos[pulse],
            ),
            -1,
        )
        state = torch.where((excited[pulse] & active)[:, None], rotated, state)
        echo = _coefficient_relax(state, pd, e1_te, e2_te, te_cos[pulse], te_sin[pulse])
        state = torch.where(active[:, None], echo, state)
        states.append(state)
        active_history.append(active)
        signals.append(torch.stack((-sign * state[:, 1], sign * state[:, 0]), -1) * active[:, None])
        recovered = _coefficient_relax(state, pd, e1_r, e2_r, r_cos[pulse], r_sin[pulse])
        state = torch.where(active[:, None], recovered, state)
    return torch.stack(signals), state, torch.stack(states), torch.stack(active_history)


def _bloch_real(
    initial_state,
    pd,
    t1_ms,
    t2_ms,
    tr_ms,
    te_ms,
    flip_deg,
    frequency_hz,
    excited,
    first_pulse,
    excitation_scale,
    catalysation,
    carried_state=None,
    pulse_offset=0,
    output_all=False,
):
    """Pure real recurrence; suitable for AOTAutograd and pointwise fusion."""
    pulses, particles = excited.shape
    frequency = torch.broadcast_to(frequency_hz, (pulses, particles))
    flip = torch.broadcast_to(flip_deg, (pulses, particles))
    if excitation_scale is None:
        # Older constant flip uses a host-FP64 trigonometric coefficient. Do
        # the same on-device, with the tensor gradient retained through casts.
        angle = torch.deg2rad(flip.to(torch.float64))
    else:
        angle = torch.deg2rad(flip * excitation_scale)
    cosine = torch.cos(angle).to(initial_state.dtype)
    sine = torch.sin(angle).to(initial_state.dtype)
    state = torch.zeros_like(initial_state) if carried_state is None else carried_state
    signals, states, active_history = [], [], []
    for pulse in range(pulses):
        pulse_number = pulse + pulse_offset
        state = torch.where((first_pulse == pulse_number)[:, None], initial_state, state)
        active = first_pulse <= pulse_number
        sign = (
            1 - 2 * ((pulse_number - catalysation) % 2)
            if output_all
            else (1 if (pulse - catalysation) % 2 == 0 else -1)
        )
        x, y, z = state.unbind(-1)
        rotated = torch.stack(
            (
                x,
                y * cosine[pulse] - z * sign * sine[pulse],
                y * sign * sine[pulse] + z * cosine[pulse],
            ),
            -1,
        )
        state = torch.where((excited[pulse] & active)[:, None], rotated, state)
        at_echo = _relax(state, pd, t1_ms, t2_ms, te_ms, frequency[pulse])
        state = torch.where(active[:, None], at_echo, state)
        states.append(state)
        active_history.append(active)
        if output_all or pulse >= catalysation:
            signals.append(
                torch.stack((-sign * state[:, 1], sign * state[:, 0]), -1) * active[:, None]
            )
        recovered = _relax(state, pd, t1_ms, t2_ms, tr_ms - te_ms, frequency[pulse])
        state = torch.where(active[:, None], recovered, state)
    return torch.stack(signals), state, torch.stack(states), torch.stack(active_history)


def bilinear_deposit(
    signal,
    positions,
    *,
    centre_m,
    axes,
    fov_m,
    matrix,
    slice_thickness_m,
    contributor_mask=None,
    particle_weight=None,
):
    """Unnormalized signal and kernel count, matching spins.deposit_into.

    ``axes`` rows are readout, phase, normal. Coordinates/FOV/pose and continuous
    particle weights remain differentiable inside the bilinear support branch.
    The exact box slab gate and contributor mask (alive, own-fluid, solid
    exclusion, census birth) remain explicit discontinuous decisions. All
    particles must still retain history even when they contribute no image.
    """
    ny, nx = matrix
    coords = (positions - centre_m) @ axes.T
    keep = coords[:, 2].abs() <= 0.5 * slice_thickness_m
    if contributor_mask is not None:
        keep = keep & contributor_mask
    scale = keep.to(positions.dtype)
    if particle_weight is not None:
        scale = scale * particle_weight
    col = coords[:, 0] / (fov_m[1] / nx) + (nx - 1) / 2
    row = coords[:, 1] / (fov_m[0] / ny) + (ny - 1) / 2
    c0, r0 = torch.floor(col), torch.floor(row)
    fc, fr = col - c0, row - r0
    flat = signal.new_zeros(ny * nx)
    count = positions.new_zeros(ny * nx)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        r, c = r0.long() + dr, c0.long() + dc
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        index = r.clamp(0, ny - 1) * nx + c.clamp(0, nx - 1)
        weight = (fr if dr else 1 - fr) * (fc if dc else 1 - fc) * inside * scale
        flat = flat.index_add(0, index, signal * weight)
        count = count.index_add(0, index, weight)
    return flat.reshape(ny, nx), count.reshape(ny, nx)


def blood_image(deposited_signal, count, blood_fraction, voxel_blood_signal, *, prior=1.0):
    """Original W(S+c0 e)/(C+c0) particle/voxel law with its blood threshold.

    ``voxel_blood_signal`` already contains W. Scalars/arrays broadcast; callers
    provide an encoding axis if needed. No data-dependent quantities are cached.
    """
    tiny = torch.finfo(blood_fraction.dtype).tiny
    per_unit = voxel_blood_signal / blood_fraction.clamp_min(tiny) * (blood_fraction > 1e-6)
    return blood_fraction * (deposited_signal + prior * per_unit) / (count + prior)


def bilinear_deposit_readouts(
    signal,
    positions,
    *,
    centre_m,
    axes,
    fov_m,
    matrix,
    slice_thickness_m,
    contributor_mask=None,
    execution="torch",
):
    """Batch the original four scatter stencils across all readouts/encodings.

    ``signal`` is (E,R,P), positions (R,P,3), contributor_mask (R,P). The
    signal/geometry equations are identical to ``bilinear_deposit``; flattening
    readout identities into destination indices removes Python readout loops.
    Both encodings share every geometric weight and count. Accumulation order
    within an image is still particle-major for each of the four stencils;
    CUDA atomic scheduling remains subject to its original round-off policy.
    ``execution='compiled'`` uses an opt-in real-valued Inductor map with
    explicit three-term coordinate dot products and the same four stencils;
    its count and full continuous geometry adjoints are retained.
    """
    encodings, readouts, particles = signal.shape
    if positions.shape != (readouts, particles, 3):
        raise ValueError("positions must be (R,P,3), matching signal (E,R,P)")
    ny, nx = matrix
    if execution not in ("torch", "compiled"):
        raise ValueError("Batched deposition execution must be 'torch' or 'compiled'")
    if execution == "compiled":
        if contributor_mask is None:
            contributor_mask = torch.ones(
                (readouts, particles), dtype=torch.bool, device=positions.device
            )
        real, count = _compiled_deposit_readouts()(
            torch.view_as_real(signal),
            positions,
            centre_m,
            axes,
            fov_m,
            slice_thickness_m,
            contributor_mask,
            ny,
            nx,
        )
        return torch.view_as_complex(real), count
    coords = (positions - centre_m) @ axes.T
    keep = coords[..., 2].abs() <= 0.5 * slice_thickness_m
    if contributor_mask is not None:
        keep = keep & contributor_mask
    col = coords[..., 0] / (fov_m[1] / nx) + (nx - 1) / 2
    row = coords[..., 1] / (fov_m[0] / ny) + (ny - 1) / 2
    c0, r0 = torch.floor(col), torch.floor(row)
    fc, fr = col - c0, row - r0
    readout_offset = torch.arange(readouts, device=positions.device)[:, None] * (ny * nx)
    flat = signal.new_zeros((readouts * ny * nx, encodings))
    count = positions.new_zeros(readouts * ny * nx)
    values = signal.permute(1, 2, 0).reshape(readouts * particles, encodings)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        r, c = r0.long() + dr, c0.long() + dc
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        index = (readout_offset + r.clamp(0, ny - 1) * nx + c.clamp(0, nx - 1)).reshape(-1)
        weight = ((fr if dr else 1 - fr) * (fc if dc else 1 - fc) * keep * inside).reshape(-1)
        flat = flat.index_add(0, index, values * weight[:, None])
        count = count.index_add(0, index, weight)
    return (
        flat.reshape(readouts, ny, nx, encodings).permute(3, 0, 1, 2),
        count.reshape(readouts, ny, nx),
    )


@lru_cache(maxsize=1)
def _compiled_deposit_readouts():
    return torch.compile(_deposit_readouts_real, fullgraph=True, dynamic=False)


def _deposit_readouts_real(signal, positions, centre, axes, fov, thickness, contributors, ny, nx):
    """Pure real four-stencil map, avoiding narrow Nx3 BLAS transforms.

    Same dot products and bilinear deposition as the Torch reference. The
    explicit three-term coordinate dots let Inductor fuse coordinate/weight
    arithmetic and its adjoint; this does not change the physical support.
    """
    encodings, readouts, particles, _ = signal.shape
    x, y, z = (positions - centre).unbind(-1)
    u = x * axes[0, 0] + y * axes[0, 1] + z * axes[0, 2]
    v = x * axes[1, 0] + y * axes[1, 1] + z * axes[1, 2]
    w = x * axes[2, 0] + y * axes[2, 1] + z * axes[2, 2]
    keep = (w.abs() <= 0.5 * thickness) & contributors
    col = u / (fov[1] / nx) + (nx - 1) / 2
    row = v / (fov[0] / ny) + (ny - 1) / 2
    c0, r0 = torch.floor(col), torch.floor(row)
    fc, fr = col - c0, row - r0
    offset = torch.arange(readouts, device=positions.device)[:, None] * (ny * nx)
    flat = signal.new_zeros((readouts * ny * nx, encodings * 2))
    count = positions.new_zeros(readouts * ny * nx)
    values = signal.permute(1, 2, 0, 3).reshape(readouts * particles, encodings * 2)
    for dr, dc in ((0, 0), (0, 1), (1, 0), (1, 1)):
        r, c = r0.long() + dr, c0.long() + dc
        inside = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
        index = (offset + r.clamp(0, ny - 1) * nx + c.clamp(0, nx - 1)).reshape(-1)
        weight = ((fr if dr else 1 - fr) * (fc if dc else 1 - fc) * keep * inside).reshape(-1)
        flat = flat.index_add(0, index, values * weight[:, None])
        count = count.index_add(0, index, weight)
    return (
        flat.reshape(readouts, ny, nx, encodings, 2).permute(3, 0, 1, 2, 4),
        count.reshape(readouts, ny, nx),
    )


@lru_cache(maxsize=1)
def _compiled_particle_projections():
    return torch.compile(_particle_projections, fullgraph=True, dynamic=False)


def _particle_projections(pulse_positions, centre, normal, thickness, velocity, axis, venc):
    """Real three-term pulse/encoding dots, retaining original box and PC laws."""
    x, y, z = (pulse_positions - centre).unbind(-1)
    distance = x * normal[0] + y * normal[1] + z * normal[2]
    excited = distance.abs() <= 0.5 * thickness
    if axis is None:
        return excited, None
    vx, vy, vz = velocity.unbind(-1)
    phase = torch.pi * (vx * axis[0] + vy * axis[1] + vz * axis[2]) / venc
    return excited, phase


@dataclass(frozen=True)
class LagrangianReadouts:
    """Reference and optionally PC-encoded particle sums, with full Bloch history."""

    deposited_signal: torch.Tensor  # (E,R,ny,nx), unnormalized
    count: torch.Tensor  # (R,ny,nx)
    readout_positions: torch.Tensor
    readout_velocities: torch.Tensor
    contributor_mask: torch.Tensor
    bloch: BlochHistory


def lagrangian_readouts(
    history,
    times_s,
    *,
    start_time_s,
    readouts,
    tr_ms,
    te_ms,
    flip_deg,
    pd,
    t1_ms,
    t2_ms,
    initial_state,
    centre_m,
    axes,
    fov_m,
    matrix,
    slice_thickness_m,
    catalysation=0,
    first_pulse=None,
    frequency_at=None,
    excitation_at=None,
    solid_at=None,
    encoding_axis=None,
    venc_m_s=None,
    execution="torch",
    block_pulses=16,
    deposition="reference",
    projection="torch",
):
    """Full history -> RF pulses -> TE sampling -> deposition reference.

    Functions ``frequency_at``/``excitation_at`` receive (K,P,3) pulse positions
    and (K,) physical pulse times; they must return tensor frequencies in Hz /
    multiplicative flip scales with no detached numerical cache. ``solid_at``
    receives (R,P,3) readout positions and (R,) nearest saved frame indices and
    returns a bool (R,P) solid occupancy. Own-fluid/solid/nearest-frame branches
    are exposed in the result; their discontinuities are not differentiated.

    A fixed census with any birth_frame >0 requires explicit first_pulse and
    newborn initial_state. The caller retains census/random-draw provenance.
    Full time-major compaction is unnecessary in fixed slots, but no pulse,
    motion, magnetisation history or readout is removed. This sequential Torch
    implementation is the correctness/gradient reference, not a timing claim.
    ``deposition='batched'`` opts into the equivalent four-stencil batch across
    all readouts/encodings; ``'reference'`` retains individual readout deposits.
    ``'compiled'`` additionally fuses the real coordinate/stencil arithmetic.
    ``projection='compiled'`` fuses explicit pulse-normal and PC-encoding dot
    products; ``'torch'`` retains the matrix-vector execution reference.
    """
    if readouts < 1:
        raise ValueError("readouts must be positive")
    if first_pulse is None and bool((history.birth_frame > 0).any()):
        raise ValueError("census births require explicit first_pulse and newborn initial_state")
    pulses = readouts + catalysation
    pulse_time = start_time_s + (
        torch.arange(pulses, device=times_s.device, dtype=times_s.dtype) - catalysation
    ) * (tr_ms * 1e-3)
    readout_time = (
        start_time_s
        + torch.arange(readouts, device=times_s.device, dtype=times_s.dtype) * (tr_ms * 1e-3)
        + te_ms * 1e-3
    )
    if first_pulse is not None:
        # Slots that have not yet reached their first RF pulse remain inactive.
        # Every actual newborn's first pulse must follow its recorded census.
        birth_time = times_s[history.birth_frame]
        first_time = start_time_s + (first_pulse - catalysation) * (tr_ms * 1e-3)
        newborn = history.birth_frame > 0
        if bool((newborn & (first_time < birth_time)).any()):
            raise ValueError("newborn first_pulse precedes its recorded census birth")
    pulse_pos = interpolate_history(history.trajectories, times_s, pulse_time)
    readout_pos = interpolate_history(history.trajectories, times_s, readout_time)
    velocity = interpolate_history(history.velocities, times_s, readout_time)
    frequency = (
        pulse_pos.new_zeros(()) if frequency_at is None else frequency_at(pulse_pos, pulse_time)
    )
    excitation = None if excitation_at is None else excitation_at(pulse_pos, pulse_time)
    if projection not in ("torch", "compiled"):
        raise ValueError("projection must be 'torch' or 'compiled'")
    if projection == "compiled":
        excited, phase = _compiled_particle_projections()(
            pulse_pos,
            centre_m,
            axes[2],
            slice_thickness_m,
            velocity,
            encoding_axis,
            venc_m_s,
        )
    else:
        excited = ((pulse_pos - centre_m) @ axes[2]).abs() <= 0.5 * slice_thickness_m
    bloch = bloch_pulse_train(
        pulse_pos,
        initial_state=initial_state,
        pd=pd,
        t1_ms=t1_ms,
        t2_ms=t2_ms,
        tr_ms=tr_ms,
        te_ms=te_ms,
        flip_deg=flip_deg,
        frequency_hz=frequency,
        excited=excited,
        catalysation=catalysation,
        first_pulse=first_pulse,
        excitation_scale=excitation,
        execution=execution,
        block_pulses=block_pulses,
    )
    nearest = (times_s[None] - readout_time[:, None]).abs().argmin(-1)
    contributor = history.visible[nearest] & bloch.active[catalysation:]
    if solid_at is not None:
        contributor = contributor & ~solid_at(readout_pos, nearest)
    if projection == "torch":
        phase = None if encoding_axis is None else phase_contrast(velocity, encoding_axis, venc_m_s)
    if deposition not in ("reference", "batched", "compiled"):
        raise ValueError("deposition must be 'reference', 'batched' or 'compiled'")
    if deposition != "reference":
        signals = [bloch.signal]
        if phase is not None:
            signals.append(encode_phase(bloch.signal, phase))
        images, count = bilinear_deposit_readouts(
            torch.stack(signals),
            readout_pos,
            centre_m=centre_m,
            axes=axes,
            fov_m=fov_m,
            matrix=matrix,
            slice_thickness_m=slice_thickness_m,
            contributor_mask=contributor,
            execution="compiled" if deposition == "compiled" else "torch",
        )
        return LagrangianReadouts(images, count, readout_pos, velocity, contributor, bloch)
    reference, encoded, counts = [], [], []
    for r in range(readouts):
        geometry = dict(
            centre_m=centre_m,
            axes=axes,
            fov_m=fov_m,
            matrix=matrix,
            slice_thickness_m=slice_thickness_m,
            contributor_mask=contributor[r],
        )
        image, count = bilinear_deposit(bloch.signal[r], readout_pos[r], **geometry)
        reference.append(image)
        counts.append(count)
        if phase is not None:
            image_enc, _ = bilinear_deposit(
                encode_phase(bloch.signal[r], phase[r]), readout_pos[r], **geometry
            )
            encoded.append(image_enc)
    signals = [torch.stack(reference)]
    if phase is not None:
        signals.append(torch.stack(encoded))
    return LagrangianReadouts(
        torch.stack(signals), torch.stack(counts), readout_pos, velocity, contributor, bloch
    )
