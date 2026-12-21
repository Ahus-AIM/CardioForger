"""Scene-gated returns, receiver noise and coupling on coherent 3D scanner grids.

The effects extend the existing appearance priors into elevation; they are not
resolved multipath or a calibrated matrix receiver. No image normalization.
"""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from . import noise
from .elevation import create_profile
from .lung_clutter import CHEST_WALL, LUNG


@dataclass(frozen=True)
class ClutterMotion:
    """Slow apparent-range drift of delayed returns, not physical probe motion."""

    amplitude_m: float
    period_s: float
    reference_time_s: float

    def __post_init__(self):
        if (
            any(
                isinstance(value, bool) or not math.isfinite(value)
                for value in (self.amplitude_m, self.period_s, self.reference_time_s)
            )
            or self.amplitude_m < 0
            or self.period_s <= 0
        ):
            raise ValueError(
                "Clutter motion requires finite nonnegative amplitude and positive period"
            )

    def offset(self, time_s):
        if time_s is None or not math.isfinite(time_s):
            raise ValueError("Clutter motion requires an explicit finite frame time")
        return self.amplitude_m * math.sin(
            2 * math.pi * (time_s - self.reference_time_s) / self.period_s
        )


def filter_axis(values, weights, axis, *, causal=False):
    """Zero-extended complex FIR, with independent real/imaginary channels."""
    v = values.movedim(axis, -1).contiguous()
    packed = torch.view_as_real(v).movedim(-1, -2).reshape(-1, 1, v.shape[-1])
    n = len(weights)
    pad = (n - 1, 0) if causal else (n // 2, n // 2)
    result = F.conv1d(F.pad(packed, pad), weights.flip(0)[None, None])
    result = result.reshape(*v.shape[:-1], 2, v.shape[-1]).movedim(-2, -1).contiguous()
    return torch.view_as_complex(result).movedim(-1, axis)


def spread(values, sigma, axis):
    """Sampled physical Gaussian spread with analytic unit input-noise energy."""
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("Positive finite Gaussian spread required")
    half = max(1, math.ceil(3 * sigma))
    x = torch.arange(-half, half + 1, device=values.device, dtype=values.real.dtype)
    weights = torch.exp(-0.5 * (x / sigma).square())
    weights /= weights.square().sum().sqrt()
    return filter_axis(values, weights, axis)


class VolumeReceiver:
    def __init__(
        self,
        protocol,
        spec,
        *,
        reference_protocol=None,
        device="cuda:0",
        clutter_motion=None,
        receiver_controls=None,
    ):
        self.protocol, self.spec, self.device = protocol, spec, device
        self.receiver_controls = receiver_controls
        if receiver_controls is not None:
            from .volume_appearance import validate_controls

            validate_controls(receiver_controls)
        self.reference = protocol if reference_protocol is None else reference_protocol
        p, ref = protocol, self.reference
        self.dr = (p.depth_m - p.near_m) / (p.samples_axial - 1)
        self.da = math.radians(p.sector_angle_deg) / (p.lines - 1)
        self.de = math.radians(spec.elevation_span_deg) / (spec.elevation_lines - 1)
        self.reference_da = math.radians(ref.sector_angle_deg) / (ref.lines - 1)
        self.reference_dr = (ref.depth_m - ref.near_m) / (ref.samples_axial - 1)
        r = torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=device)
        a = torch.linspace(-1, 1, p.lines, device=device) * math.radians(p.sector_angle_deg) / 2
        e = (
            torch.linspace(-1, 1, spec.elevation_lines, device=device)
            * math.radians(spec.elevation_span_deg)
            / 2
        )
        rr, aa, ee = torch.meshgrid(r, a, e, indexing="ij")
        if spec.geometry == "sector_stack":
            direction = torch.stack((aa.sin(), aa.cos() * ee.sin(), aa.cos() * ee.cos()), -1)
        else:
            direction = torch.stack((aa.tan(), ee.tan(), torch.ones_like(aa)), -1)
            direction /= direction.norm(dim=-1, keepdim=True)
        self.pixels = rr[..., None] * direction
        self.radius, self.azimuth, self.elevation = r, a, e
        self.carrier = torch.exp(4j * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s * r)[
            :, None, None
        ]
        self.kernels = {}
        self.coupling_power = None
        self.clutter_motion = None if clutter_motion is None else ClutterMotion(**clutter_motion)
        self.motion_transfer = None

    def drift_spectrum(self, spectrum, time_s):
        """Reuse the existing padded FFT; shift only the complex delayed-return field."""
        motion = self.clutter_motion
        if motion is None or not motion.amplitude_m:
            return 0.0
        offset = motion.offset(time_s)
        if not offset:
            return offset
        key = (len(spectrum), offset)
        if self.motion_transfer is None or self.motion_transfer[0] != key:
            frequency = torch.fft.fftfreq(len(spectrum), self.dr, device=spectrum.device)
            self.motion_transfer = (
                key,
                torch.exp(-2j * math.pi * offset * frequency)[:, None, None],
            )
        spectrum.mul_(self.motion_transfer[1])
        return offset

    def _kernel(self, gate):
        if gate.version in self.kernels:
            return self.kernels[gate.version]
        p = self.protocol
        generator = torch.Generator(device=self.device).manual_seed(
            p.lung_clutter_seed + gate.seed_offset
        )
        white = torch.randn(
            self.pixels.shape[:-1], dtype=torch.complex64, device=self.device, generator=generator
        )
        for axis, sigma in enumerate(
            (
                0.70710678 * self.reference_dr / self.dr,
                0.70710678 * self.reference_da / self.da,
                0.70710678 * self.reference_da / self.de,
            )
        ):
            white = spread(white, sigma, axis)
        delays = torch.arange(p.samples_axial, device=self.device) * self.dr
        taper = torch.exp(-delays / getattr(p, gate.decay)) / (1 + delays / 0.02)
        taper *= delays >= 0.0015
        kernel = white * taper[:, None, None]
        kernel /= kernel.abs().square().sum(0, keepdim=True).sqrt().clamp_min(1e-12)
        kernel *= torch.exp(-4j * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s * delays)[
            :, None, None
        ]
        n = 1 << (2 * p.samples_axial - 2).bit_length()
        value = (torch.fft.fft(kernel, n=n, dim=0), n)
        self.kernels[gate.version] = value
        return value

    def tail(self, polar, provider, gate, ids, *, time_s=None):
        p = self.protocol
        anchor_ids = [key for key, role in provider.role_by_id.items() if role in gate.anchor_roles]
        anchor = torch.isin(ids, ids.new_tensor(anchor_ids))
        present = anchor.any(0)
        first = anchor.to(torch.int32).argmax(0)
        delta = self.radius[:, None, None] - self.radius[first][None]
        low, high = gate.window_m
        window = (delta >= low) & (delta <= high) & present[None]
        if gate.centre_m is not None:
            window = window * torch.exp(-0.5 * ((delta - gate.centre_m) / gate.sigma_m).square())
        else:
            window = window * torch.sigmoid((high - gate.sigma_m - delta) / gate.sigma_m)
        behind = torch.sigmoid((delta - 0.0015) / 0.001) * present[None] * (delta > 0)
        seed = polar * self.carrier.conj() * window
        angular_sigma = (
            math.sqrt(0.5) if gate.angular_sigma_lines is None else gate.angular_sigma_lines
        ) * self.reference_da
        seed = spread(spread(seed, angular_sigma / self.da, 1), angular_sigma / self.de, 2)
        kernel, n = self._kernel(gate)
        spectrum = torch.fft.fft(seed, n=n, dim=0) * kernel
        offset = self.drift_spectrum(spectrum, time_s)
        tail = torch.fft.ifft(spectrum, dim=0)[: len(polar)]
        record = {
            "version": gate.version + "_volume_v1",
            "strength": getattr(p, gate.strength),
            "gated_rays": int(present.sum()),
            "rays": present.numel(),
            "angular_sigma_rad": angular_sigma,
            "decay_m": getattr(p, gate.decay),
            "sequence": "fixed 3D scanner kernel, freshly queried current material gates",
        }
        if self.clutter_motion is not None:
            record.update(
                apparent_range_shift_m=offset,
                sequence=("coherent kernel with sinusoidal range drift; fresh material gates"),
                physical_probe_motion=False,
            )
        return tail * behind * self.carrier, record

    def receiver_noise(self, engine, seed, frame_index):
        p = self.protocol
        if p.noise_floor_db is None and p.receive_noise_db is not None:
            raise ValueError("Volume receiver requires explicit polar noise-floor calibration")
        result = self.pixels.new_zeros(self.pixels.shape[:-1], dtype=torch.complex64)
        generator = noise.frame_generator(seed, frame_index, self.device)
        if p.noise_floor_db is not None:
            result = result + noise.polar_sigma(engine, p.noise_floor_db) * self._noise_draw(
                generator
            )
        if p.noise_floor_post_gain_db is not None:
            sigma = noise.polar_post_gain_sigma(engine, p.noise_floor_post_gain_db)
            result = result + sigma[:, :, None] * self._noise_draw(generator)
        return result

    def _noise_draw(self, generator):
        p = self.protocol
        shape = (p.samples_axial, 2 * p.lines, 2 * self.spec.elevation_lines)
        white = torch.randn(shape, dtype=torch.complex64, device=self.device, generator=generator)
        offset = torch.fft.fftfreq(shape[0], self.dr, device=self.device) * p.speed_of_sound_m_s / 2
        width = (
            p.receive_frequency_hz
            * p.receive_fractional_bandwidth
            / (2 * math.sqrt(2 * math.log(2)))
        )
        band = torch.exp(-0.5 * (offset / width).square())
        band /= band.square().mean().sqrt()
        lateral = noise.receive_transfer(p, self.device, shape[1])
        nu = torch.fft.fftfreq(shape[2], self.de, device=self.device)
        lens_width = create_profile(p, 2).width(self.radius)
        if not bool(torch.isfinite(lens_width).all()):
            raise ValueError("Volumetric receiver noise requires a finite elevation lens")
        sigma = lens_width / self.radius.clamp_min(1e-6)
        elev = torch.exp(-(math.pi * sigma[:, None] * nu[None]).square())
        elev /= elev.square().mean(1, keepdim=True).sqrt().clamp_min(1e-12)
        # First filter range; depth-dependent receive transfers belong to
        # physical rows, not to radial frequency bins.
        axial = torch.fft.ifft(torch.fft.fft(white, dim=0) * band[:, None, None], dim=0)
        spectrum = torch.fft.fftn(axial, dim=(1, 2)) * lateral[:, :, None] * elev[:, None, :]
        shaped = torch.fft.ifftn(spectrum, dim=(1, 2))[:, : p.lines, : self.spec.elevation_lines]
        return shaped * self.carrier

    def coupling(self, envelope):
        p = self.protocol
        if not p.coupling_strength:
            return envelope
        if self.coupling_power is None:
            generator = torch.Generator(device=self.device).manual_seed(p.coupling_seed)
            white = torch.randn(
                envelope.shape, device=self.device, dtype=torch.complex64, generator=generator
            )
            count = max(2, min(len(envelope), round(0.004 / self.dr)))
            weights = torch.exp(-torch.arange(count, device=self.device) * self.dr / 0.0008)
            weights /= weights.square().sum().sqrt()
            grain = filter_axis(white, weights, 0, causal=True).abs()
            z = self.pixels[..., 2]
            patch = (
                0.65
                + 0.35
                * (7 * self.azimuth[None, :, None] + 3 * self.elevation[None, None, :] + z / 0.002)
                .sin()
                .square()
            )
            ring = sum(
                amplitude * torch.exp(-((z - boundary) / 0.00035).square())
                for boundary, amplitude in ((0.0015, 0.10), (0.002, 0.07), (0.0045, 0.05))
            )
            clutter = 0.025 * torch.exp(-z / 0.007) * patch * grain
            self.coupling_power = (ring * (0.5 + 0.5 * grain) + clutter).square()
        return (
            envelope.square()
            + (p.exposure_reference * p.coupling_strength) ** 2 * self.coupling_power
        ).sqrt()

    @torch.no_grad()
    def apply(self, polar, engine, provider, *, seed, frame_index, time_s=None):
        p = self.protocol
        if polar.shape != self.pixels.shape[:-1] or not torch.is_complex(polar):
            raise ValueError("Complex polar volume matching the native scanner grid required")
        gates = [gate for gate in (LUNG, CHEST_WALL) if getattr(p, gate.strength)]
        result, records, components = polar, {}, {}
        if gates:
            if provider is None or not hasattr(provider, "role_by_id"):
                raise ValueError("Enabled volume returns require canonical material ownership")
            ids = provider.part_ids(self.pixels.reshape(-1, 3)).reshape(polar.shape)
            for gate in gates:
                tail, record = self.tail(polar, provider, gate, ids, time_s=time_s)
                result = result + getattr(p, gate.strength) * tail
                records[gate.strength] = record
                components[gate.strength] = getattr(p, gate.strength) * tail
        components["receiver_noise"] = self.receiver_noise(engine, seed, frame_index)
        result = result + components["receiver_noise"]
        if self.receiver_controls is not None:
            from .volume_appearance import controlled_iq

            zero = torch.zeros_like(polar)
            result = controlled_iq(
                polar,
                components.get("lung_clutter_strength", zero),
                components.get("chest_wall_haze_strength", zero),
                components["receiver_noise"],
                self.radius,
                self.carrier,
                self.receiver_controls["values"],
            )
        components["depth_gain"] = engine.envelope(torch.ones_like(polar[:, :, 0]))
        if provider is not None:
            components["tissue_class_ids"] = provider.part_ids(self.pixels.reshape(-1, 3)).reshape(
                polar.shape
            )
        envelope = result.abs() * components["depth_gain"][..., None]
        envelope = self.coupling(envelope)
        if not bool(torch.isfinite(envelope).all()):
            raise ValueError("Nonfinite volume receiver output")
        return (
            envelope,
            {
                "version": (
                    "coherent_volume_receiver_v1"
                    if self.receiver_controls is None
                    else "coherent_volume_receiver_controlled_v1"
                ),
                **(
                    {"receiver_controls": self.receiver_controls}
                    if self.receiver_controls is not None
                    else {}
                ),
                "returns": records,
                "noise_floor_db": p.noise_floor_db,
                "noise_floor_post_gain_db": p.noise_floor_post_gain_db,
                "coupling_strength": p.coupling_strength,
                "coupling": "fixed seeded 3D extension, after depth gain before volume crop/log",
                "noise": (
                    "per-frame independent 3D realization with axial "
                    "and two angular receive transfers"
                ),
                "reference_radial_step_m": self.reference_dr,
                "reference_angular_step_rad": self.reference_da,
                "image_normalization": False,
            },
            components,
        )
