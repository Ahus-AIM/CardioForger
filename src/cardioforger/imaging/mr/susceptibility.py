"""First-order FFT susceptibility field, Lorentz-corrected dipole, SI contrasts.

Salomir et al. (2003), doi:10.1002/cmr.b.10083. Kernel D(k)=1/3-(k.b0)^2/|k|^2,
D(0)=0; f=gamma/(2pi)*B0*IFFT(D*FFT(chi_ppm*1e-6)). Axes follow the grid,
not image display order. Zero padding reduces periodic replicas, does not remove
finite-box truncation. This models off-resonance response, not geometric displacement.
"""

import math

import torch
import torch.nn.functional as F

from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T
from cardioforger.imaging.mr.susceptibility_roles import effective_role_ppm


def dipole_field_hz(chi_ppm, spacing_m, field_t, b0_axis=(0, 0, 1), padding_factor=2):
    """Field on an orthogonal xyz grid, with zero reference outside and centered padding."""
    if chi_ppm.ndim != 3 or spacing_m <= 0 or field_t <= 0 or padding_factor < 1:
        raise ValueError("require 3D susceptibility, positive spacing/field and padding >=1")
    if not torch.isfinite(chi_ppm).all():
        raise ValueError("susceptibility must be finite")
    axis = torch.as_tensor(b0_axis, dtype=torch.float64, device=chi_ppm.device)
    if axis.shape != (3,) or not torch.isfinite(axis).all() or not axis.norm() > 0:
        raise ValueError("b0_axis must be finite and nonzero")
    axis = axis / axis.norm()
    shape = tuple(int(n * padding_factor) for n in chi_ppm.shape)
    low = tuple((p - n) // 2 for p, n in zip(shape, chi_ppm.shape, strict=True))
    crop = tuple(slice(start, start + n) for start, n in zip(low, chi_ppm.shape, strict=True))
    padded = torch.zeros(shape, dtype=chi_ppm.dtype, device=chi_ppm.device)
    padded[crop] = chi_ppm * 1e-6
    axes = [torch.fft.fftfreq(n, d=spacing_m, device=chi_ppm.device) for n in shape]
    k = torch.meshgrid(*axes, indexing="ij")
    k2 = sum(v * v for v in k)
    projection = sum(v * axis[i] for i, v in enumerate(k))
    kernel = torch.where(k2 > 0, 1 / 3 - projection**2 / k2.clamp_min(1e-30), 0.0)
    field = torch.fft.ifftn(torch.fft.fftn(padded) * kernel).real
    return (field[crop] * (GAMMA_HZ_PER_T * field_t)).to(chi_ppm.dtype)


class SceneField:
    """One-entry moving raster field cache; sampling uses the same oriented grid as anatomy."""

    def __init__(self, job, spec):
        self.job, self.spec = job, spec
        self.key = None
        self.values = None
        self.builds = 0

    def update(self, raster):
        key = (raster.frame_source_identity, raster.time_s)
        if key == self.key:
            return
        job, spec = self.job, self.spec
        assignment = job.prepared.materials.assignment
        role_ppm = effective_role_ppm(job, spec)
        table = {job.ids[n]: role_ppm.get(p.role, 0.0) for n, p in assignment.parts.items()}
        chi = raster.property_volume(table, role_ppm.get(job.renderer.background_role, 0.0))
        if getattr(job, "leaflet_slab", None) is not None:
            frame = job.frame_by_identity[(raster.frame_source_identity, raster.time_s)]
            chi = job.leaflet_slab.susceptibility_source(
                frame,
                chi,
                job.leaflet_slab.default_leaflet_chi(spec),
                transverse_order=job.renderer.leaflet_transverse_order,
            )
        factor = spec.coarse_factor
        shape = tuple(math.ceil(n / factor) for n in chi.shape)
        # Equal-volume cells span the original box. Adaptive pooling is not a uniform
        # metric for nondivisible dimensions; pad with the exterior zero contrast instead.
        padded_shape = tuple(n * factor for n in shape)
        pad = tuple(
            v
            for n, p in reversed(list(zip(chi.shape, padded_shape, strict=True)))
            for v in (0, p - n)
        )
        coarse = F.avg_pool3d(F.pad(chi[None, None], pad), factor, factor)[0, 0]
        grid_axis = torch.tensor(job.grid.rotation, dtype=torch.float64)
        axis = tuple((torch.tensor(spec.b0_axis, dtype=torch.float64) @ grid_axis).tolist())
        self.values = dipole_field_hz(
            coarse, job.grid.spacing_m * factor, job.protocol.field_t, axis, spec.padding_factor
        )[None, None]
        self.key, self.builds = key, self.builds + 1
        self.spacing = job.grid.spacing_m * factor
        self.size = torch.tensor(shape, dtype=torch.float64, device=chi.device) * self.spacing

    def at_time(self, time_s):
        job = self.job
        frame = min(job.frames, key=lambda f: abs(f.time_s - time_s))
        raster = job.prepared.cache.get(
            frame,
            job.parts,
            job.grid,
            getattr(job, "raster_scene", job.prepared.scene),
            getattr(job, "raster_texture", job.prepared.texture),
        )
        self.update(raster)

    def __call__(self, points):
        if self.values is None:
            raise RuntimeError("susceptibility field has no geometry at this time")
        coords = (self.job.grid.to_grid(points) * (2 / self.size) - 1).flip(-1)
        sampled = F.grid_sample(
            self.values, coords.float().reshape(1, 1, 1, -1, 3), align_corners=False
        )
        return sampled.reshape(points.shape[:-1]).to(points.dtype)
