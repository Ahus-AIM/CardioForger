"""Experimental space-varying coherent image formation from newly moved sources.

The only persistent image-formation cache contains scanner unit-point kernels.
The ordinary path does not reuse cardiac RF/IQ/envelope or geometry-dependent
attenuation. Explicit source-field capture/replay is a separate fixed-acquisition
calibration experiment; its nominal propagation weights remain frozen.
"""

import json
import math
from functools import cached_property
from pathlib import Path

import numpy as np
import torch
from scipy.fft import next_fast_len
from torch.nn import functional as F

from .elevation import create_profile
from .psf_calibration import SCANNER_KEYS, scanner_signature, signature


def _source_batch_rows(points, source_factor):
    """Bound temporary storage for no-gradient, preweighted volume sources.

    Keep reference chunking for differentiable/operator modes. The budget respects
    both physical free memory and the runner's per-process allocator limit; cached
    allocator blocks are reusable. Reserve another 512 MiB for concurrent kernels.
    """
    from torch.utils._python_dispatch import _get_current_dispatch_mode

    base = 262144
    if (
        type(points) is not torch.Tensor
        or type(source_factor) is not torch.Tensor
        or not points.is_cuda
        or source_factor.device != points.device
        or points.layout != torch.strided
        or source_factor.layout != torch.strided
        or points.requires_grad
        or source_factor.requires_grad
        or torch.is_grad_enabled()
        or torch.are_deterministic_algorithms_enabled()
        or _get_current_dispatch_mode() is not None
        or torch._C._is_torch_function_mode_enabled()
        or torch._C._are_functorch_transforms_active()
        or torch.compiler.is_compiling()
    ):
        return base
    allocated = torch.cuda.memory_allocated(points.device)
    reserved = torch.cuda.memory_reserved(points.device)
    free, total = torch.cuda.mem_get_info(points.device)
    limit = total * torch.cuda.get_per_process_memory_fraction(points.device)
    available = min(limit - allocated, free + reserved - allocated)
    # Live projection, interpolation and screened phase temporaries use less than
    # 512 bytes/source in the FP32 volume path. Keep the cap bounded.
    budget_rows = int((available - 512 * 1024**2) // 512)
    return min(16777216, max(base, budget_rows))


def linear_knots(values, knots):
    """Continuous partition of unity, with clamped exterior interpolation."""
    high = torch.searchsorted(knots, values.contiguous()).clamp(1, len(knots) - 1)
    low = high - 1
    fraction = ((values - knots[low]) / (knots[high] - knots[low])).clamp(0, 1)
    return low, high, fraction


class CoherentPSF:
    """Approximate native kernels applied to fresh scalar and directed sources.

    Approximations: locally interpolated PSF, finite kernel support, a chief-ray
    material path and directed-source projection. Every source family can
    participate. Off-plane sensitivity and propagation phase use moved positions.
    """

    def __init__(
        self,
        directory,
        protocol,
        device="cuda:0",
        radial_samples=4096,
        lines=384,
        source_margin_angle_deg=0.0,
    ):
        directory = Path(directory)
        metadata = json.loads((directory / "metadata.json").read_text())
        if metadata["status"] != "complete":
            raise ValueError("Point-response calibration is incomplete")
        if protocol.harmonic != 2 or protocol.realism.myocardial_delay != 0:
            raise NotImplementedError("This PSF experiment requires harmonic2 and no speed delays")
        self.protocol, self.device = protocol, torch.device(device)
        original, declared = signature(metadata["protocol"]), scanner_signature(protocol)
        for key in SCANNER_KEYS:
            if original[key] != declared[key]:
                raise ValueError(f"Scanner PSF cache differs in {key}")
        with np.load(directory / "point-kernels.npz") as data:
            kernels = torch.from_numpy(data["kernels"].copy())
            self.depths = torch.tensor(data["depths_m"].copy(), device=device, dtype=torch.float32)
            self.angles = torch.tensor(
                data["angles_rad"].copy(), device=device, dtype=torch.float32
            )
            old_dr = float(data["axial_step_m"])
            old_da = float(data["angular_step_rad"])
        kinds = ("diffuse", "myocardial", "pressure")
        self.components = len(kinds)
        self.depth_count, self.angle_count = len(self.depths), len(self.angles)
        if self.depth_count < 2 or self.angle_count < 2:
            raise ValueError("Linear PSF interpolation requires at least two knots per axis")
        if kernels.ndim != 5 or kernels.shape[:3] != (
            self.components,
            self.depth_count,
            self.angle_count,
        ):
            raise ValueError("Inconsistent PSF components or knot counts")
        for knots in (self.depths, self.angles):
            if knots.ndim != 1 or not bool(torch.isfinite(knots).all() & (knots.diff() > 0).all()):
                raise ValueError("PSF knots must be finite and strictly increasing")
        centre = kernels[..., kernels.shape[-2] // 2, kernels.shape[-1] // 2].abs()
        if not bool(torch.isfinite(kernels).all()) or not bool((centre > 0).all()):
            raise ValueError("Calibrated point kernels must have finite nonzero centres")
        self.log_gain = centre.log().reshape(-1).to(device)
        kernels = kernels / centre[..., None, None]
        for index, kind in enumerate(kinds):
            points = [row for row in metadata.get("reports", []) if row["kind"] == kind]
            if points:
                reference = min(
                    points, key=lambda row: (row["radial_m"] - 0.10) ** 2 + row["angle_rad"] ** 2
                )
                phase = reference["phase_removed_rad"]
                kernels[index] *= complex(math.cos(phase), math.sin(phase))
        self.levels = self.components * self.depth_count * self.angle_count
        self.rows, self.lines = radial_samples, lines
        self.dr = (protocol.depth_m - protocol.near_m) / (radial_samples - 1)
        self.da = math.radians(protocol.sector_angle_deg) / (lines - 1)
        self.half_r = math.ceil((kernels.shape[-2] // 2) * old_dr / self.dr)
        self.half_a = math.ceil((kernels.shape[-1] // 2) * old_da / self.da)
        kr = torch.arange(-self.half_r, self.half_r + 1) * self.dr
        ka = torch.arange(-self.half_a, self.half_a + 1) * self.da
        rr, aa = torch.meshgrid(kr, ka, indexing="ij")
        grid = torch.stack(
            (aa / ((kernels.shape[-1] // 2) * old_da), rr / ((kernels.shape[-2] // 2) * old_dr)),
            -1,
        )
        packed = torch.view_as_real(kernels.reshape(self.levels, *kernels.shape[-2:]))
        packed = packed.permute(0, 3, 1, 2).contiguous()
        resampled = F.grid_sample(
            packed, grid[None].expand(self.levels, -1, -1, -1), align_corners=True
        )
        kernel = torch.view_as_complex(resampled.permute(0, 2, 3, 1).contiguous()).to(device)
        if not math.isfinite(source_margin_angle_deg) or source_margin_angle_deg < 0:
            raise ValueError("Source-field angular margin must be finite and nonnegative")
        self.field_pad_a = self.half_a + math.ceil(math.radians(source_margin_angle_deg) / self.da)
        self.height, self.width = radial_samples + 2 * self.half_r, lines + 2 * self.field_pad_a
        self.formation_width = lines + 2 * self.half_a
        # Only the valid convolution is retained. With an FFT at least as large
        # as the source window, wraparound affects only the first kernel_size - 1
        # samples of each axis, exactly the border discarded by form_source_field.
        self.fft_shape = (next_fast_len(self.height), next_fast_len(self.formation_width))
        self._kernels = kernel
        self.r0 = protocol.near_m - self.half_r * self.dr
        self.a0 = -math.radians(protocol.sector_angle_deg) / 2 - self.field_pad_a * self.da
        self.elevation = create_profile(protocol)
        self.receive_elevation = create_profile(protocol, 2)
        self.wavenumber = 2 * math.pi * protocol.receive_frequency_hz / protocol.speed_of_sound_m_s
        self._bands = list(self._depth_bands())
        self.metadata = dict(
            kind="model_diagnostic_moving_coherent_psf",
            approval="pending manual approval",
            calibration=str(directory),
            cached_scanner_fft_bytes=sum(k.nbytes for _, _, _, k in self._bands),
            geometry_dependent_image_cache=False,
            source_field_margin_angle_deg=source_margin_angle_deg,
            formation_support=(
                f"All {self.levels} channels sampled on full chart; nominal source window suffices "
                "exactly for retained output under the finite canonical PSF support"
            ),
            rasterized_source_rows_scope="geometrically eligible rows before exact-zero culling",
            source_support_culling="exact floating-point zero after declared elevation sensitivity",
            approximations=[
                "Space-varying native point-response kernel interpolation",
                "Finite calibrated support and coherent source rasterization",
                "Chief-ray material attenuation/buildup instead of every element path",
                "Directed pressure source projection onto the chief ray",
            ],
        )

    @cached_property
    def kernel_fft(self):
        """Arbitrary calibration fields can move sources outside their original bands."""
        spectra = torch.fft.fft2(self._kernels, s=self.fft_shape)
        self.metadata["cached_scanner_fft_bytes"] += spectra.nbytes
        return spectra

    def _depth_bands(self):
        """A linear depth knot has support only between its two neighbors.

        Include the adjacent splat row and guard for FP32 bin rounding. The first
        and last knots extend to the chart edges because interpolation clamps.
        """
        kernels = self._kernels.unflatten(0, (-1, self.depth_count, self.angle_count))
        bins = ((self.depths - self.r0) / self.dr).tolist()
        for i in range(self.depth_count):
            lo = max(0, math.floor(bins[i - 1]) - 1) if i else 0
            hi = min(self.height, math.ceil(bins[i + 1]) + 2) if i + 1 < len(bins) else self.height
            if hi <= lo:
                continue
            # Retain the radial tails for overlap-add. Angular wrap is discarded.
            size = next_fast_len(hi - lo + 2 * self.half_r), self.fft_shape[1]
            yield i, lo, hi, torch.fft.fft2(kernels[:, i], s=size)

    @staticmethod
    def _spectrum(block, kernels):
        """Sum the channel products before the inverse transform."""
        return (torch.fft.fft2(block, s=kernels.shape[-2:]) * kernels).sum(
            dim=tuple(range(block.ndim - 2))
        )

    def _coordinates(self, xyz):
        p = self.protocol
        r = xyz.norm(dim=1)
        angle = torch.atan2(xyz[:, 0], xyz[:, 2])
        rb = (r - self.r0) / self.dr
        # Extra source support changes the canvas, not the nominal source
        # interpolation fractions. Reusing the native origin avoids FP32
        # roundoff changes throughout the sector when padding is added.
        nominal_a0 = -math.radians(p.sector_angle_deg) / 2 - self.half_a * self.da
        extra_a = self.field_pad_a - self.half_a
        ab = (angle - nominal_a0) / self.da
        keep = (
            (rb >= 0) & (rb < self.height - 1) & (ab >= -extra_a) & (ab < self.width - 1 - extra_a)
        )
        return (r, angle, rb, ab), keep

    def _beam(self, xyz, r, elevation_scale):
        p = self.protocol
        elevation_depth = r if p.elevation_profile == "gaussian_matrix" else xyz[:, 2]
        width_tx = self.elevation.width(elevation_depth)
        width_rx = self.receive_elevation.width(elevation_depth)
        if elevation_scale != 1.0:
            width_tx = width_tx * elevation_scale
            width_rx = width_rx * elevation_scale
        return torch.exp(-2 * (xyz[:, 1] / width_tx).square() - (xyz[:, 1] / width_rx).square())

    def _phase(self, xyz, r, screen):
        p = self.protocol
        phase = -2 * self.wavenumber * r
        if screen is not None:
            phase = (
                phase
                - 4 * math.pi * p.receive_frequency_hz * screen.delay(xyz, xyz.new_zeros(1))[:, 0]
            )
        return phase

    def _deposit_weighted(self, density, frame, factor, elevation_scale):
        """Share the geometry of diffuse and directed sources with known path factors."""
        from .source_deposit_cuda import weighted

        counts = []
        start = 0
        for xyz in frame.q.split(_source_batch_rows(frame.q, factor)):
            rows = slice(start, start + len(xyz))
            start += len(xyz)
            coords, keep = self._coordinates(xyz)
            r = coords[0]
            keep &= xyz[:, 2] > 0
            amplitude = frame.source_A[rows]
            chief = -xyz / r[:, None].clamp_min(1e-12)
            pressure = (frame.source_W[rows] * chief).sum(1)
            counts.append((keep & (amplitude != 0)).sum() + (keep & (pressure != 0)).sum())
            beam = self._beam(xyz, r, elevation_scale)
            phase = self._phase(xyz, r, frame.engine.delay_screen)
            weighted(
                self,
                density,
                keep,
                coords,
                beam,
                phase,
                amplitude,
                pressure,
                frame.mask[rows].long(),
                factor[rows],
            )
        return int(sum(counts))

    def _deposit(
        self,
        density,
        q,
        amplitude,
        kind,
        provider,
        screen,
        counts,
        elevation_scale=1.0,
        source_factor=None,
    ):
        p = self.protocol
        active = (amplitude != 0) & (q[:, 2] > 0)
        indices = active.nonzero().flatten()
        for batch in indices.split(_source_batch_rows(q, source_factor)):
            xyz = q[batch].float()
            (r, angle, rb, ab), keep = self._coordinates(xyz)
            extra_a = self.field_pad_a - self.half_a
            rows = keep.nonzero().flatten()
            xyz, r, angle, rb, ab = (v.index_select(0, rows) for v in (xyz, r, angle, rb, ab))
            selected = batch.index_select(0, rows)
            if not len(selected):
                continue
            counts.append(len(selected))
            value = amplitude[selected].float()
            value = value * self._beam(xyz, r, elevation_scale)
            # Far-off-plane Gaussian weights often underflow exactly to zero.
            # Avoid path/phase/atomic work for those rows without truncating any
            # nonzero response or changing the source cloud/material geometry.
            nonzero = value != 0
            rows = nonzero.nonzero().flatten()
            xyz, r, angle, rb, ab = (v.index_select(0, rows) for v in (xyz, r, angle, rb, ab))
            selected, value = selected.index_select(0, rows), value.index_select(0, rows)
            if not len(selected):
                continue
            if provider is not None and source_factor is None:
                transmit = provider.at_frequency(p.center_frequency_hz)
                pair = provider.paired_factors(transmit, xyz, xyz.new_empty(0))
                if pair is None:
                    raise ValueError("Chief-ray source attenuation requires canonical providers")
                receive_factor, transmit_factor = pair
                value = (
                    value * receive_factor[:, 0].float() * transmit_factor[:, 0].float().square()
                )
            phase = self._phase(xyz, r, screen)
            dl, dh, df = linear_knots(r, self.depths)
            al, ah, af = linear_knots(angle, self.angles)
            ri, nominal_ai = rb.floor().long(), ab.floor().long()
            rf, afraction = rb - ri, ab - nominal_ai
            ai = nominal_ai + extra_a
            component = kind[selected] if isinstance(kind, torch.Tensor) else kind
            log_gain = torch.zeros_like(r)
            for di, dw in ((dl, 1 - df), (dh, df)):
                for angular, aw in ((al, 1 - af), (ah, af)):
                    level = (component * self.depth_count + di) * self.angle_count + angular
                    log_gain += self.log_gain[level] * dw * aw
            coefficient = torch.complex(phase.cos(), phase.sin()) * value * log_gain.exp()
            if source_factor is not None:
                coefficient = coefficient * source_factor[selected]
            from .source_deposit_cuda import deposit, eligible

            bins = dl, dh, df, al, ah, af, ri, ai, rf, afraction
            if eligible(density, coefficient, *bins):
                deposit(
                    density,
                    coefficient,
                    component,
                    *bins,
                    self.height,
                    self.width,
                    self.depth_count,
                    self.angle_count,
                )
                continue
            for di, dw in ((dl, 1 - df), (dh, df)):
                for angular, aw in ((al, 1 - af), (ah, af)):
                    level = (component * self.depth_count + di) * self.angle_count + angular
                    for dr, rw in ((0, 1 - rf), (1, rf)):
                        for da, aweight in ((0, 1 - afraction), (1, afraction)):
                            offset = (
                                level * self.height * self.width + (ri + dr) * self.width + ai + da
                            )
                            density.index_add_(0, offset, coefficient * dw * aw * rw * aweight)

    @torch.no_grad()
    def source_field(self, frame, *, elevation_scale=1.0, source_factor=None):
        """Capture all canonical complex source-density channels before PSF convolution.

        Material ownership, path attenuation, phase, elevation and pressure
        projection are evaluated canonically here and frozen in this field.
        This is not a raw material map or a differentiable physical probe.

        A supplied per-source factor belongs to this current prepared geometry.
        Volumetric callers share the chief-ray attenuation across beam directions;
        the ordinary 2D path continues to evaluate its canonical provider here.
        """
        if not math.isfinite(elevation_scale) or not 0.7 <= elevation_scale <= 1.5:
            raise ValueError("Elevation scale must be finite and within 0.7-1.5")
        p = self.protocol
        if source_factor is not None and (
            source_factor.shape != frame.source_A.shape
            or not bool(torch.isfinite(source_factor).all())
        ):
            raise ValueError("One finite material factor per source row required")
        density = torch.zeros(
            self.levels * self.height * self.width, dtype=torch.complex64, device=self.device
        )
        q = frame.q
        mask = frame.mask.to(torch.int64)
        if frame.mask.dtype != torch.bool and not bool(
            ((mask >= 0) & (mask < self.components)).all()
        ):
            raise ValueError("Unknown coherent source component")
        provider = frame.operator.shadow_provider
        if p.realism.receive_shadow and provider is None:
            raise ValueError("Fresh material attenuation is required for each anatomy state")
        screen = frame.engine.delay_screen
        from .source_deposit_cuda import supports_weighted

        counts = []
        if self.log_gain.dtype == torch.float32 and supports_weighted(
            density, frame, source_factor
        ):
            counts.append(self._deposit_weighted(density, frame, source_factor, elevation_scale))
        else:
            self._deposit(
                density,
                q,
                frame.source_A,
                mask,
                provider,
                screen,
                counts,
                elevation_scale,
                source_factor,
            )
            if frame.source_W is not None:
                chief = -q / q.norm(dim=1, keepdim=True).clamp_min(1e-12)
                pressure = (frame.source_W * chief).sum(1)
                self._deposit(
                    density,
                    q,
                    pressure,
                    2,
                    provider,
                    screen,
                    counts,
                    elevation_scale,
                    source_factor,
                )
        return density.reshape(self.levels, self.height, self.width), {
            **self.metadata,
            "rasterized_source_rows": sum(counts),
            "field_contract": (
                "All source-density channels; nominal acquisition/material/phase weights frozen"
            ),
        }

    def form_source_field(
        self, density, *, transform=None, checkpoint_chunks=False, native_reference=None
    ):
        """Apply the canonical PSF kernels to a full-channel source field.

        Optional interpolation occurs before convolution. It calibrates field
        coordinates with frozen nominal path/kernel-channel assignments; it
        does not move the physical probe or differentiate material ownership.
        """
        if density.shape != (self.levels, self.height, self.width) or not density.is_complex():
            raise ValueError("Source field must preserve every canonical complex channel/grid")
        if native_reference is not None:
            expected = (self.levels, self.height, self.formation_width)
            if (
                native_reference.shape != expected
                or native_reference.dtype != density.dtype
                or native_reference.device != density.device
                or transform is None
                or not hasattr(transform, "anchored")
            ):
                raise ValueError("Anchored calibration needs all36 matching native source channels")
        # Convolution is linear across source channels: reduce their frequency
        # products before one inverse FFT, retaining every kernel and channel.
        spectrum = torch.zeros(self.fft_shape, dtype=density.dtype, device=density.device)
        for first in range(0, self.levels, 4):
            end = min(first + 4, self.levels)

            def convolve(block, kernels, reference):
                # Interpolate before restricting support. Every source outside
                # this window has zero influence on the retained output under
                # the finite kernel. Thus extra chart support remains available
                # to nonzero pullbacks, while identity uses the native FFT grid.
                if reference is not None:
                    block = transform.anchored(block, reference)
                else:
                    block = block if transform is None else transform(block)
                    extra_a = self.field_pad_a - self.half_a
                    block = block[..., extra_a : extra_a + self.formation_width]
                return self._spectrum(block, kernels)

            if checkpoint_chunks and transform is not None and torch.is_grad_enabled():
                from torch.utils.checkpoint import checkpoint

                spectrum = spectrum + checkpoint(
                    convolve,
                    density[first:end],
                    self.kernel_fft[first:end],
                    native_reference[first:end] if native_reference is not None else None,
                    use_reentrant=False,
                )
            else:
                spectrum = spectrum + convolve(
                    density[first:end],
                    self.kernel_fft[first:end],
                    native_reference[first:end] if native_reference is not None else None,
                )
        full = torch.fft.ifft2(spectrum)
        return full[2 * self.half_r : self.height, 2 * self.half_a : self.formation_width]

    @torch.no_grad()
    def coherent_field(self, frame, *, elevation_scale=1.0, source_factor=None):
        """Ordinary fresh canonical formation, retaining its fixed numerical policy."""
        density, metadata = self.source_field(
            frame, elevation_scale=elevation_scale, source_factor=source_factor
        )
        # Fresh sources have known compact support. After arbitrary transforms
        # form_source_field instead needs the complete chart for every channel.
        density = density.unflatten(0, (-1, self.depth_count, self.angle_count))
        margin = self.field_pad_a - self.half_a
        out = density.new_zeros((self.height, self.lines))
        for i, lo, hi, kernels in self._bands:
            block = density[:, i, :, lo:hi, margin : margin + self.formation_width]
            full = torch.fft.ifft2(self._spectrum(block, kernels))
            stop = min(self.height, hi + 2 * self.half_r)
            out[lo:stop] += full[: stop - lo, 2 * self.half_a : self.formation_width]
        return out[2 * self.half_r :], metadata

    def envelope_from_field(self, field, engine, provider, *, noise_iq):
        """Apply receiver and tails, leaving display to the caller."""
        p = self.protocol
        if p.receive_noise_db is not None and noise_iq is None:
            raise ValueError("Enabled native receiver noise must be supplied explicitly")
        packed = torch.view_as_real(field).permute(2, 0, 1)[None].contiguous()
        packed = F.interpolate(
            packed, size=(p.samples_axial, p.lines), mode="bilinear", align_corners=True
        )
        baseband = torch.view_as_complex(packed[0].permute(1, 2, 0).contiguous())
        radius = torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=self.device)
        polar = baseband * torch.exp(2j * self.wavenumber * radius[:, None])
        from .lung_clutter import apply as lung_clutter

        polar, clutter = lung_clutter(polar, engine, provider)
        if noise_iq is not None:
            polar = polar + noise_iq
        if not bool(torch.isfinite(polar).all()):
            raise ValueError("Nonfinite moving-source PSF output")
        return polar, engine.envelope(polar), clutter

    def render_formed_field(self, field, engine, provider, *, noise_iq, gain_db=6):
        """Canonical post-PSF stages, with receiver, tails, gain and display intact."""
        polar, envelope, clutter = self.envelope_from_field(
            field, engine, provider, noise_iq=noise_iq
        )
        image = engine.bmode(envelope, self.protocol.exposure_reference, gain_db=gain_db)
        return polar, envelope, image, clutter

    def render(self, frame, *, noise_iq, gain_db=6, elevation_scale=1.0):
        """Consume newly prepared native source geometry; no prior-frame cache lookup."""
        if not math.isfinite(elevation_scale) or not 0.7 <= elevation_scale <= 1.5:
            raise ValueError("Elevation scale must be finite and within 0.7-1.5")
        engine = frame.engine
        p = self.protocol
        if p.receive_noise_db is not None and noise_iq is None:
            raise ValueError("Enabled native receiver noise must be supplied explicitly")
        with torch.no_grad():
            field, formation = self.coherent_field(frame, elevation_scale=elevation_scale)
            polar, envelope, image, clutter = self.render_formed_field(
                field, engine, frame.operator.shadow_provider, noise_iq=noise_iq, gain_db=gain_db
            )
        return (
            polar,
            envelope,
            image,
            {**formation, "lung_clutter": clutter},
        )
