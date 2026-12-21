"""Optional MR realism layers of ``MRRenderer``: Lagrangian blood, phase contrast, coils, B0.

``Extensions`` is built for one ``MRJob``. ``active`` is False for the plain protocol; the
renderer then runs its original code path unchanged (bit-identical to earlier output). The
class holds everything that depends on the blocks of the protocol so the renderer only calls
small hooks: ``magnitude_op``, ``sample``, ``offres_volume``, ``remove_flow_blood``,
``encode_voxels`` and ``finish``.
"""

import warnings

import numpy as np
import torch

from cardioforger.imaging.mr import coils as mr_coils
from cardioforger.imaging.mr import kspace as mr_kspace
from cardioforger.imaging.mr import lagrangian as mr_lagrangian
from cardioforger.imaging.mr import offres as mr_offres
from cardioforger.imaging.mr import pc as mr_pc
from cardioforger.imaging.mr import signal as mr_signal
from cardioforger.imaging.mr import slice as mr_slice
from cardioforger.imaging.mr.effects import GAMMA_HZ_PER_T, ExcitationModel
from cardioforger.imaging.mr.susceptibility import SceneField
from cardioforger.imaging.mr.timing import validate_history


class Extensions:
    def __init__(self, job, *, cache_slab=True):
        protocol, device = job.protocol, job.device
        self.job, self.protocol, self.device = job, protocol, device
        self.cache_slab = cache_slab
        self._slab_sampler = None
        self.lagrangian = protocol.blood_model == "lagrangian"
        self.pc = protocol.pc
        self.coils = None if protocol.coils is None or protocol.coils.trivial else protocol.coils
        off = protocol.off_resonance
        self.field = None
        if off is not None and not off.is_zero:
            self.field = mr_offres.FieldModel(off, job.plane, device)
        self.history = validate_history(protocol, job.frames)
        self.chemical = protocol.chemical_shift is not None and protocol.chemical_shift.enabled
        self.susceptibility = None
        if protocol.susceptibility is not None and not protocol.susceptibility.is_zero:
            self.susceptibility = SceneField(job, protocol.susceptibility)
        self.excitation = None
        if protocol.excitation is not None and not protocol.excitation.is_identity:
            self.excitation = ExcitationModel(
                protocol.excitation,
                job.plane,
                protocol.slice_thickness_m,
                protocol.flip_deg,
                device,
            )
        self.voxel_effects = bool(
            self.field or self.chemical or self.susceptibility or self.excitation
        )
        self.active = bool(
            self.lagrangian or self.pc or self.coils or self.voxel_effects or self.history
        )
        self.stats = {}
        self.axis = None if self.pc is None else mr_pc.encoding_axis(self.pc, job.plane)
        self.field_volume = None
        self.tables = None
        self.fresh_volume = None

    # -- voxel signal ---------------------------------------------------------------------
    def _role_tables(self):
        job = self.job
        roles = job.prepared.materials.properties.roles
        assignment = job.prepared.materials.assignment
        ids = job.ids
        out = {}
        for key in ("pd_relative", "t1_ms", "t2_ms"):
            table = {
                ids[n]: float(getattr(roles[p.role], key)) for n, p in assignment.parts.items()
            }
            out[key] = (table, float(getattr(roles[job.renderer.background_role], key)))
        return out

    def offres_volume(self, raster, static_volume):
        """Complex64 off-resonance bSSFP signal volume (replaces the static real volume)."""
        if not self.voxel_effects:
            return static_volume
        job = self.job
        if self.tables is None:
            self.tables = self._role_tables()
            centres = job.grid.world_centres(self.device)
            self.field_volume = (
                self.field(centres)
                if self.field is not None
                else torch.zeros(job.grid.shape, device=self.device)
            )
            self.centres = centres
            del centres
        pd, t1, t2 = (
            raster.property_volume(*self.tables[k]) for k in ("pd_relative", "t1_ms", "t2_ms")
        )
        if raster.texture is not None:  # material-coordinate texture (scene.texture)
            for volume, value in zip((pd, t1, t2), job.textured_parameters(raster), strict=True):
                volume.view(-1)[raster.texture.index] = value.to(volume.dtype)
        frequency = self.field_volume
        if self.susceptibility is not None:
            self.susceptibility.update(raster)
            frequency = frequency + self.susceptibility(self.centres)
        if self.chemical:
            roles = job.prepared.materials.properties.roles
            assignment = job.prepared.materials.assignment
            shifts = {
                job.ids[n]: float(roles[p.role].chemical_shift_ppm or 0)
                * 1e-6
                * GAMMA_HZ_PER_T
                * self.protocol.field_t
                for n, p in assignment.parts.items()
            }
            background = (
                float(roles[job.renderer.background_role].chemical_shift_ppm or 0)
                * 1e-6
                * GAMMA_HZ_PER_T
                * self.protocol.field_t
            )
            frequency = frequency + raster.property_volume(shifts, background)
        flip = self.protocol.flip_deg if self.excitation is None else self.excitation(self.centres)
        if self.excitation is not None and self.protocol.flow is not None:
            blood_pd = job.prepared.materials.properties.roles["blood"].pd_relative
            self.fresh_volume = blood_pd * torch.sin(torch.deg2rad(flip))
        out = mr_signal.bssfp_off_resonance(
            pd,
            t1,
            t2,
            self.protocol.tr_ms,
            self.protocol.te_ms,
            flip,
            frequency,
        )
        return out.to(torch.complex64)

    def particle_field(self):
        """Combine prescribed and geometry-derived B0 exactly once for blood spins."""
        blood = self.job.prepared.materials.properties.roles["blood"]
        offset = (
            (float(blood.chemical_shift_ppm or 0) * 1e-6 * GAMMA_HZ_PER_T * self.protocol.field_t)
            if self.chemical
            else 0.0
        )
        if self.susceptibility is None and offset == 0:
            return self.field
        owner = self

        class Combined:
            def at_time(self, time_s):
                if owner.susceptibility is not None:
                    owner.susceptibility.at_time(time_s)

            def __call__(self, points):
                value = torch.zeros(points.shape[:-1], device=points.device, dtype=points.dtype)
                if owner.susceptibility is not None:
                    value = value + owner.susceptibility(points)
                value = value + offset
                return value if owner.field is None else value + owner.field(points)

        return Combined()

    @staticmethod
    def magnitude_op(volume, function):
        """Apply a real-signal ``function`` to a (possibly complex) volume, keeping its phase."""
        if not volume.is_complex():
            return function(volume)
        magnitude = volume.abs()
        scaled = function(magnitude)
        return volume * (scaled / magnitude.clamp_min(torch.finfo(torch.float32).tiny))

    def remove_flow_blood(self, volume, remove):
        """Zero the voxels whose signal the particles replace (Lagrangian blood)."""
        if not self.lagrangian:
            return volume
        return torch.where(
            remove, torch.zeros((), dtype=volume.dtype, device=volume.device), volume
        )

    def blood_images(self, volume, velocity, flow_blood):
        """Slab images of the blood that particles replace: ``(W, S, S_encoded or None)``.

        ``W`` is the slab-mean fraction of flow-carrying blood voxels in each pixel and ``S``
        the slab image of their voxel signal (the Eulerian blood signal), both from this frame's
        raster; ``S_encoded`` is ``S`` with the phase-contrast phase of the voxel velocity.
        """
        zero = torch.zeros((), dtype=volume.dtype, device=volume.device)
        blood = torch.where(flow_blood, volume, zero)
        encoded = None
        if self.pc is not None:
            phase = mr_pc.voxel_phase(velocity, self.axis, self.pc.venc_m_s) * flow_blood
            encoded = self.sample(
                blood.to(torch.complex64) * torch.complex(torch.cos(phase), torch.sin(phase))
            )
        return self.sample(flow_blood.float()), self.sample(blood), encoded

    def encode_voxels(self, volume, velocity, flow_blood):
        """Encoded-acquisition volume exp(i pi v_e / venc) * S of Eulerian phase contrast."""
        if self.pc is None or self.lagrangian:
            return None
        phase = mr_pc.voxel_phase(velocity, self.axis, self.pc.venc_m_s) * flow_blood
        return volume.to(torch.complex64) * torch.complex(torch.cos(phase), torch.sin(phase))

    def sample(self, volume):
        """Slab image of a real or complex volume (real in, real out: the original path)."""
        job = self.job
        args = (job.grid, job.plane, job.protocol, job.device)
        if self.cache_slab and self._slab_sampler is None:
            self._slab_sampler = mr_slice.SlabSampler(*args)

        def sample(value):
            if self._slab_sampler is not None:
                return self._slab_sampler(value)
            return mr_slice.sample_slab(value, *args)

        if not volume.is_complex():
            return sample(volume)
        return torch.complex(sample(volume.real.contiguous()), sample(volume.imag.contiguous()))

    # -- acquisition ----------------------------------------------------------------------
    def finish(self, job):
        """k-space, magnitude cine and extra arrays; returns ``(kspace, cine, arrays, meta)``."""
        protocol, device = job.protocol, job.device
        ny = protocol.matrix[0]
        encodings = 2 if self.pc is not None else 1
        static = [torch.stack(job.images)]
        if self.pc is not None:
            static.append(
                torch.stack(job.images_enc) if job.images_enc[0] is not None else static[0]
            )
        particle = coverage = None
        meta = {}
        if self.history is not None:
            meta["acquisition"] = self.history
        if self.chemical:
            meta["chemical_shift"] = {
                "gamma_hz_per_t": GAMMA_HZ_PER_T,
                "model": (
                    "role chemical_shift_ppm * 1e-6 * gamma * B0; single fat peak; "
                    "complex signal combined before magnitude; no spatial displacement"
                ),
            }
        if self.susceptibility is not None:
            meta["susceptibility"] = {
                **protocol.susceptibility.to_dict(),
                "field_builds": self.susceptibility.builds,
                "model": (
                    "FFT Lorentz dipole 1/3-(k.b0)^2/k^2; DC=0; ppm SI contrasts; "
                    "zero-padded finite raster; unresolved exterior anatomy"
                ),
                "reference": "https://doi.org/10.1002/cmr.b.10083",
            }
        if self.excitation is not None:
            meta["excitation"] = {
                **protocol.excitation.to_dict(),
                "model": (
                    "local flip = prescribed flip * bounded B1 * peak-normalized slice RF "
                    "profile; same slab-volume normalization; no T2star factor"
                ),
            }
        if self.lagrangian:
            blood = job.prepared.materials.properties.roles["blood"]
            particle, readout_per_line, stats = mr_lagrangian.run(
                job,
                protocol.lagrangian,
                (float(blood.pd_relative), float(blood.t1_ms), float(blood.t2_ms)),
                self.particle_field(),
            )
            stats["stopped_particles"] = int(stats.pop("stopped_tensor"))  # export-side read
            stats["visible_fraction"] = float(stats.pop("visible_fraction_tensor"))
            stats["voxel_fallback_fraction"] = float(stats.pop("voxel_fallback_fraction_tensor"))
            coverage = stats.pop("coverage_tensor")
            meta["lagrangian"] = {**protocol.lagrangian.to_dict(), **stats}
        if self.susceptibility is not None:
            meta["susceptibility"]["field_builds"] = self.susceptibility.builds
        sens = None
        if protocol.coils is not None:
            sens = mr_coils.sensitivities(protocol.coils, job.plane, protocol, device)
        channels = 1 if sens is None else sens.shape[0]
        phases = protocol.phases
        kspace = torch.zeros(
            (encodings, channels, phases, ny, protocol.matrix[1]),
            dtype=torch.complex64,
            device=device,
        )
        for e in range(encodings):
            for c in range(channels):
                weight = 1 if sens is None else sens[c]
                kspace[e, c] = mr_kspace.assemble(static[e] * weight, job.position, protocol)
                if particle is not None:
                    kspace[e, c] += mr_kspace.assemble(
                        particle[e] * weight, readout_per_line, protocol
                    )
        kspace = mr_kspace.add_noise(kspace, job.sigma, job.renderer.seed)
        if protocol.coils is not None and protocol.coils.acceleration > 1:
            keep = mr_coils.line_mask(protocol.coils, ny)
            by_row = np.empty(ny, dtype=bool)
            by_row[mr_kspace.line_rows(ny)] = keep
            kspace = kspace * torch.as_tensor(by_row, device=device)[:, None]
            warnings.warn(mr_coils.RECONSTRUCTION_WARNING, stacklevel=2)
            meta["parallel_imaging"] = {
                "acceleration": protocol.coils.acceleration,
                "acs_lines": protocol.coils.acs_lines,
                "acquired_lines": int(keep.sum()),
                "reconstruction": "zero_fill",
                "warning": mr_coils.RECONSTRUCTION_WARNING,
            }
        images = torch.fft.ifft2(kspace, norm="ortho")  # (E, C, phases, ny, nx)
        if channels == 1:
            combined = images[:, 0]
        elif self.pc is not None:
            combined = torch.stack([mr_coils.combine_roemer(images[e], sens) for e in range(2)])
        else:
            combined = torch.stack([mr_coils.combine_rss(images[e]) for e in range(encodings)])
        arrays = {}
        if self.pc is not None:
            phase, velocity = mr_pc.velocity_map(combined[1], combined[0], self.pc.venc_m_s)
            arrays = {"phase_difference_rad": phase, "velocity_m_s": velocity}
            cine = combined[0].abs()
            meta["phase_contrast"] = {
                **self.pc.to_dict(),
                "formula": mr_pc.FORMULA,
                "blood_model": protocol.blood_model,
            }
        else:
            cine = combined[0].abs()
        if protocol.coils is not None:
            meta["coils"] = {
                **protocol.coils.to_dict(),
                "channels": channels,
                "combination": "phase-contrast: sum conj(s) I / sqrt(sum |s|^2); "
                "otherwise root-sum-of-squares",
            }
        if self.field is not None:
            meta["off_resonance"] = {
                **self.field.metadata(),
                "signal": mr_signal.OFF_RESONANCE_FORMULA,
            }
        if self.pc is None:
            kspace = kspace[0]
        if protocol.coils is None:
            kspace = kspace[0] if self.pc is None else kspace[:, 0]
        if coverage is not None:
            arrays["blood_particle_coverage"] = coverage
        return kspace, cine, arrays, meta
