"""Differentiable rectangular gradient moments in SI, with explicit phase sign.

Positive gamma and exp(+i phi) are used, matching positive off-resonance rotation.
For x(t)=x_ref+v*(t-t_ref), phi=gamma*(M0 dot x_ref+M1 dot v).
These moments do not replace the RF rotations or carry a steady-state assumption.
"""

import math

import torch

from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T

GAMMA_RAD_PER_T_S = 2 * math.pi * GAMMA_HZ_PER_T


def rectangular_gradient_moments(amplitudes_t_m, starts_s, ends_s, *, reference_time_s=0.0):
    """Return (M0 [T s/m], M1 [T s²/m]) for rectangular events (...,event,xyz).

    Event times broadcast against amplitude leading dimensions. Tensor amplitudes
    and times retain gradients; the caller owns pulse overlap and hardware limits.
    """
    amplitude = torch.as_tensor(amplitudes_t_m)
    if not amplitude.is_floating_point():
        amplitude = amplitude.to(torch.get_default_dtype())
    starts = torch.as_tensor(starts_s, dtype=amplitude.dtype, device=amplitude.device)
    ends = torch.as_tensor(ends_s, dtype=amplitude.dtype, device=amplitude.device)
    if amplitude.ndim < 2 or amplitude.shape[-1] != 3:
        raise ValueError("gradient amplitudes must have shape (..., events, 3)")
    if (
        not torch.isfinite(amplitude).all()
        or not torch.isfinite(starts).all()
        or not torch.isfinite(ends).all()
    ):
        raise ValueError("gradient events must be finite")
    if torch.any(ends < starts):
        raise ValueError("gradient event ends precede starts")
    duration = ends - starts
    first = duration * ((starts + ends) * 0.5 - reference_time_s)
    return (amplitude * duration[..., None]).sum(-2), (amplitude * first[..., None]).sum(-2)


def gradient_phase_rad(position_m, velocity_m_s, moment0_t_s_m, moment1_t_s2_m):
    """Phase at an echo for positions/velocities referenced to the moment origin."""
    return GAMMA_RAD_PER_T_S * (
        (position_m * moment0_t_s_m).sum(-1) + (velocity_m_s * moment1_t_s2_m).sum(-1)
    )


def balanced_cartesian_gradient_events(
    ky_cycles_m,
    readout_cycles_m,
    *,
    tr_s=0.003,
    te_s=0.0015,
    readout_duration_s=0.001,
    axes_world=None,
):
    """Ideal rectangular balanced Cartesian TR, not a calibrated scanner waveform.

    Returns amplitudes (5,3), starts (5,), ends (5,) in scanner-clock seconds.
    Axes rows are readout, phase and slice unit vectors in world coordinates.
    Prephasing and rewinding occupy half the free interval on each side of the
    readout; remaining gaps are zero. No slice-selection gradient is invented.
    At TE, M0=(0,ky/gamma_Hz,0); at TR all zeroth moments vanish. The full train's
    nonzero first moments retain velocity sensitivity despite static balancing.
    Rectangular edges omit slew-rate/ramp effects and diffusion attenuation.
    """
    if not 0 < readout_duration_s < tr_s or not 0 < te_s < tr_s:
        raise ValueError("readout and TE must lie within TR")
    before = te_s - readout_duration_s / 2
    after = tr_s - te_s - readout_duration_s / 2
    if min(before, after) <= 0:
        raise ValueError("readout leaves no room for prephase/rewind")
    ky = torch.as_tensor(ky_cycles_m)
    if not ky.is_floating_point():
        ky = ky.to(torch.get_default_dtype())
    if ky.ndim != 0:
        raise ValueError("ky must be scalar for one TR")
    read = torch.as_tensor(readout_cycles_m, dtype=ky.dtype, device=ky.device)
    axes = (
        torch.eye(3, dtype=ky.dtype, device=ky.device)
        if axes_world is None
        else torch.as_tensor(axes_world, dtype=ky.dtype, device=ky.device)
    )
    if axes.shape != (3, 3) or not torch.allclose(
        axes @ axes.T, torch.eye(3, dtype=ky.dtype, device=ky.device), atol=1e-5
    ):
        raise ValueError("axes_world must be an orthonormal (3,3) matrix")
    read_area = read / GAMMA_HZ_PER_T
    phase_area = ky / GAMMA_HZ_PER_T
    zero = torch.zeros_like(ky)
    pre = torch.stack((-read_area / before, 2 * phase_area / before, zero))
    acquisition = torch.stack((read_area / readout_duration_s, zero, zero))
    rewind = torch.stack((-read_area / after, -2 * phase_area / after, zero))
    amplitudes = torch.stack((pre, pre * 0, acquisition, pre * 0, rewind)) @ axes
    starts = ky.new_tensor([0, before / 2, before, before + readout_duration_s, tr_s - after / 2])
    ends = ky.new_tensor([before / 2, before, before + readout_duration_s, tr_s - after / 2, tr_s])
    return amplitudes, starts, ends
