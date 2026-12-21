"""Phase-contrast velocity encoding (first-moment phase) and velocity-map recovery.

Per spin or voxel the encoded acquisition has phase ``pi v_e / venc`` (``v_e`` the velocity
component along the encoding axis) relative to a zero-moment reference acquisition, so static
tissue has zero phase difference. The velocity map is ``phase_difference / pi * venc``, wrapped
to (-venc, venc]: speeds beyond venc alias. Instantaneous velocity at the readout instant; no
gradient waveforms, acceleration or displacement during the encoding.
"""

import torch

FORMULA = (
    "phase_enc = pi v_e / venc per spin at the readout instant, reference 0; "
    "phase difference = arg(I_enc conj(I_ref)); v = phase / pi * venc (aliases beyond +-venc)"
)


def encoding_axis(spec, plane):
    return torch.tensor(spec.axis(plane), dtype=torch.float32)


def particle_phase(velocity, axis, venc_m_s):
    """pi (v . axis) / venc for particle velocities (P, 3)."""
    return torch.pi * (velocity @ axis.to(velocity.device, velocity.dtype)) / venc_m_s


def voxel_phase(velocity, axis, venc_m_s):
    """pi (v . axis) / venc for a component-first velocity volume (3, nx, ny, nz)."""
    component = torch.einsum("c,cxyz->xyz", axis.to(velocity.device, velocity.dtype), velocity)
    return torch.pi * component / venc_m_s


def velocity_map(enc_image, ref_image, venc_m_s):
    """(phase difference in rad, velocity m/s) from complex encoded and reference images."""
    phase = torch.angle(enc_image * torch.conj(ref_image))
    return phase, phase / torch.pi * venc_m_s
