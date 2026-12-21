"""Analytic receive-coil array: sensitivities, per-channel noise, combination, acceleration seam.

Coils sit on a ring in the slab plane around its center (``ring_radius_m``, equally spaced from
``ring_start_deg`` measured from the readout axis toward the phase axis). Sensitivities are
evaluated on the slab pixel centers of the central plane (through-plane variation ignored) and
scaled so that the root-sum-of-squares profile equals 1 at the pixel nearest the plane center.

``gaussian``: real exp(-d^2 / 2 sigma^2) lobes. ``loop``: circular loop of radius a lying in the
plane spanned by the ring tangent and the slice normal (axis pointing at the ring center), field
from numerical Biot-Savart (96 segments, softened by 0.1 mm); complex receive sensitivity
(B_1 - i B_2) / sqrt(2) with B_1, B_2 the field components along two axes perpendicular to
``b0_axis``. These are mathematical profiles, not a measured or electromagnetically solved array.
Parallel imaging: ``acceleration`` keeps every R-th line (plus ``acs_lines`` central lines) and
``parallel_reconstruction`` only zero-fills; SENSE and GRAPPA are NOT implemented.
"""

import numpy as np
import torch

SEGMENTS = 96
SOFTENING_M = 1e-4
RECONSTRUCTION_WARNING = (
    "Accelerated acquisition is reconstructed by zero-filling the missing lines (aliased "
    "images); SENSE/GRAPPA reconstruction is not implemented."
)


def _pixel_points(plane, protocol, device):
    ny, nx = protocol.matrix
    unit = {"dtype": torch.float64, "device": device}
    u = (torch.arange(nx, **unit) - (nx - 1) / 2) * (protocol.fov_m[1] / nx)
    v = (torch.arange(ny, **unit) - (ny - 1) / 2) * (protocol.fov_m[0] / ny)
    centre = torch.tensor(plane.center_m, **unit)
    readout = torch.tensor(plane.readout_axis, **unit)
    phase = torch.tensor(plane.phase_axis, **unit)
    return centre + v[:, None, None] * phase + u[None, :, None] * readout, (ny, nx)


def _biot_savart(points, centre, axis, tangent, normal, radius, b0):
    unit = {"dtype": torch.float64, "device": points.device}
    psi = torch.arange(SEGMENTS, **unit) * (2 * torch.pi / SEGMENTS)
    ring = (
        centre
        + radius * torch.cos(psi)[:, None] * tangent
        + radius * torch.sin(psi)[:, None] * normal
    )
    dl = (-torch.sin(psi)[:, None] * tangent + torch.cos(psi)[:, None] * normal) * (
        radius * 2 * torch.pi / SEGMENTS
    )
    r = points.reshape(-1, 1, 3) - ring[None]
    dist2 = (r * r).sum(-1) + SOFTENING_M**2
    field = torch.cross(dl[None].expand_as(r), r, dim=-1) / dist2[..., None].pow(1.5)
    field = field.sum(1)
    helper = torch.tensor([1.0, 0.0, 0.0], **unit)
    if abs(float(b0 @ helper)) > 0.9:
        helper = torch.tensor([0.0, 1.0, 0.0], **unit)
    e1 = torch.cross(b0, helper, dim=0)
    e1 = e1 / e1.norm()
    e2 = torch.cross(b0, e1, dim=0)
    return torch.complex(field @ e1, -(field @ e2)) / np.sqrt(2.0)


def sensitivities(spec, plane, protocol, device):
    """Complex64 sensitivities (C, ny, nx) of the declared array."""
    device = torch.device(device)
    points, (ny, nx) = _pixel_points(plane, protocol, device)
    unit = {"dtype": torch.float64, "device": device}
    centre = torch.tensor(plane.center_m, **unit)
    readout = torch.tensor(plane.readout_axis, **unit)
    phase = torch.tensor(plane.phase_axis, **unit)
    normal = torch.tensor(plane.normal, **unit)
    b0 = torch.tensor(spec.b0_axis, **unit)
    maps = []
    for index in range(spec.count):
        if spec.geometry == "uniform":
            maps.append(torch.ones((ny, nx), dtype=torch.complex128, device=device))
            continue
        angle = np.deg2rad(spec.ring_start_deg) + 2 * np.pi * index / spec.count
        radial = float(np.cos(angle)) * readout + float(np.sin(angle)) * phase
        position = centre + spec.ring_radius_m * radial
        if spec.geometry == "gaussian":
            d2 = ((points - position) ** 2).sum(-1)
            maps.append(torch.exp(-d2 / (2 * spec.sigma_m**2)).to(torch.complex128))
        else:
            tangent = float(-np.sin(angle)) * readout + float(np.cos(angle)) * phase
            field = _biot_savart(points, position, -radial, tangent, normal, spec.loop_radius_m, b0)
            maps.append(field.reshape(ny, nx))
    sens = torch.stack(maps)
    if spec.geometry != "uniform":
        rss = sens.abs().pow(2).sum(0).sqrt()
        reference = rss[ny // 2, nx // 2]
        if not float(reference) > 0:
            raise ValueError("coil sensitivities vanish at the plane centre")
        sens = sens / reference
    return compress_receive_shading(sens, spec.shading_correction).to(torch.complex64)


def compress_receive_shading(sens, strength=0.0):
    """Apply s / RSS(s)**strength before acquisition, preserving complex phase.

    Zero retains the analytic reference; one gives unit RSS wherever nonzero.
    This changes the receive gain model, not the reconstructed image or noise:
    independent channel noise is still added at its declared acquisition scale.
    Strength can be a scalar tensor; no graph is detached. Zero maps remain zero.
    """
    if not isinstance(strength, torch.Tensor) and strength == 0:
        return sens
    rss = sens.abs().square().sum(0).sqrt().clamp_min(torch.finfo(sens.real.dtype).tiny)
    return sens / rss.pow(strength)


def line_mask(spec, ny):
    """Acquired phase-encode lines (bool, ny) in acquisition order."""
    lines = np.arange(ny)
    keep = lines % spec.acceleration == 0
    if spec.acs_lines:
        first = ny // 2 - spec.acs_lines // 2
        keep |= (lines >= first) & (lines < first + spec.acs_lines)
    return keep


def combine_rss(images):
    """Root-sum-of-squares over the leading channel axis (magnitude)."""
    return images.abs().pow(2).sum(0).sqrt()


def combine_roemer(images, sens):
    """Phase-preserving sensitivity-weighted combination sum_c conj(s_c) I_c / sqrt(sum |s_c|^2).

    ``images`` (C, ..., ny, nx), ``sens`` (C, ny, nx); a uniform phantom gives the RSS value.
    """
    shape = (sens.shape[0],) + (1,) * (images.ndim - 3) + sens.shape[1:]
    s = sens.reshape(shape)
    norm = s.abs().pow(2).sum(0).sqrt().clamp_min(torch.finfo(torch.float32).tiny)
    return (torch.conj(s) * images).sum(0) / norm


def parallel_reconstruction(images, sens, method="zero_fill"):
    """Placeholder seam for SENSE/GRAPPA: only zero-filled (aliased) combination is available."""
    if method != "zero_fill":
        raise NotImplementedError(f"{method!r}: only zero-filling is implemented")
    return combine_rss(images)
