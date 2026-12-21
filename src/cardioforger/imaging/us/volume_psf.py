"""Stream a coherent 3D point-response volume from one prepared source state.

Native-calibrated range/azimuth responses are extended with the declared lens
elevation sensitivity. This is a volume PSF approximation, not matrix-channel RF.
"""

import math
from types import SimpleNamespace

import torch
from torch.nn import functional as F


class _Screen:
    def __init__(self, screen, rotation):
        self.screen, self.rotation = screen, rotation

    def delay(self, points, elements):
        return self.screen.delay(points @ self.rotation.to(points), elements)


class CoherentPSFVolume:
    def __init__(self, psf, spec):
        self.psf, self.spec = psf, spec
        p = psf.protocol
        if (
            abs(p.sector_angle_deg - spec.azimuth_span_deg) > 1e-9
            or p.near_m > spec.near_m
            or p.depth_m < spec.far_m
            or p.lines < spec.azimuth_lines
        ):
            raise ValueError("Volume grid must lie inside its declared scanner range/azimuth")
        self.metadata = {
            "method": "coherent_psf_volume",
            "approximate": True,
            "elevation_response": "TX-squared/RX lens response steered through common 3D sources",
            "coordinate_system": spec.geometry + ", radial distance from probe",
            "formation": (
                "one source state and one chief-ray material factor per volume; "
                "streamed elevation outputs"
            ),
            "native_equivalence": False,
            "cached_cardiac_images": False,
            "internal_radial_samples": psf.rows,
            "internal_azimuth_lines": psf.lines,
            "axial_angular_resampling": "complex baseband, antialiased before output sampling",
        }
        if p.elevation_profile == "gaussian_matrix":
            self.metadata.update(
                elevation_response="Focused Gaussian TX squared and dynamic finite-aperture RX",
                elevation_transmit=psf.elevation.describe(),
                elevation_receive=psf.receive_elevation.describe(),
                elevation_limits=(
                    "Paraxial separable main lobes; no matrix-channel RF, grating lobes, "
                    "element directivity or steering foreshortening in elevation"
                ),
            )

    @torch.no_grad()
    def material_factors(self, frame):
        """Fresh chief-ray path factors, shared only within this source geometry."""
        provider = frame.operator.shadow_provider
        q = frame.q
        factors = q.new_ones(len(q), dtype=torch.float32)
        if provider is None:
            if self.psf.protocol.realism.receive_shadow:
                raise ValueError("Volume requires current canonical material paths")
            return factors
        transmit = provider.at_frequency(self.psf.protocol.center_frequency_hz)
        active = frame.source_A != 0
        if frame.source_W is not None:
            active = active | (frame.source_W != 0).any(1)
        # A source behind the central plane can still enter a steered beam's
        # finite response; do not silently give it unit material transmission.
        active = active & (q.square().sum(1) > 0)
        for indices in active.nonzero().flatten().split(262144):
            xyz = q[indices].float()
            pair = provider.paired_factors(transmit, xyz, xyz.new_empty(0))
            if pair is None:
                raise ValueError("Volume path factors require a canonical paired provider")
            rx, tx = pair
            factors[indices] = rx[:, 0].float() * tx[:, 0].float().square()
        if not bool(torch.isfinite(factors).all()):
            raise ValueError("Nonfinite volume material factors")
        return factors

    @torch.no_grad()
    def polar(self, frame):
        """Complex native-range volume before receiver effects, gain and output crop.

        Every output direction sees the same moving scatterers. Current volumes
        stack sector fans using in-plane azimuth and fan elevation. The initial
        archived gnomonic acquisition retains its explicit coordinate map.
        """
        psf, spec = self.psf, self.spec
        p = psf.protocol
        factors = self.material_factors(frame)
        device = frame.q.device
        azimuth = (
            torch.linspace(-1, 1, p.lines, device=device) * math.radians(spec.azimuth_span_deg) / 2
        )
        elevation = (
            torch.linspace(-1, 1, spec.elevation_lines, device=device)
            * math.radians(spec.elevation_span_deg)
            / 2
        )
        radial = torch.linspace(-1, 1, p.samples_axial, device=device)
        radius = torch.linspace(p.near_m, p.depth_m, p.samples_axial, device=device)
        carrier = torch.exp(2j * psf.wavenumber * radius[:, None])
        planes, records = [], []
        for angle in elevation:
            c, s = angle.cos(), angle.sin()
            rotation = torch.eye(3, device=device, dtype=frame.q.dtype)
            rotation[1, 1], rotation[1, 2] = c, -s
            rotation[2, 1], rotation[2, 2] = s, c
            screen = frame.engine.delay_screen
            projected = SimpleNamespace(
                q=frame.q @ rotation.T,
                source_A=frame.source_A,
                source_W=None if frame.source_W is None else frame.source_W @ rotation.T,
                mask=frame.mask,
                operator=frame.operator,
                engine=SimpleNamespace(
                    delay_screen=None if screen is None else _Screen(screen, rotation)
                ),
            )
            field, record = psf.coherent_field(projected, source_factor=factors)
            packed = torch.view_as_real(field).permute(2, 0, 1)[None].contiguous()
            # Retain sufficient axial resolution through coherent formation;
            # low-pass baseband before reducing its sample count.
            packed = F.interpolate(
                packed,
                size=(p.samples_axial, p.lines),
                mode="bilinear",
                align_corners=True,
                antialias=True,
            )
            plane_angle = (
                azimuth if spec.geometry == "sector_stack" else torch.atan(torch.tan(azimuth) * c)
            )
            grid = torch.stack(
                (
                    plane_angle[None].expand(p.samples_axial, -1)
                    / (math.radians(p.sector_angle_deg) / 2),
                    radial[:, None].expand(-1, p.lines),
                ),
                -1,
            )
            packed = F.grid_sample(packed, grid[None], align_corners=True)
            baseband = torch.view_as_complex(packed[0].permute(1, 2, 0).contiguous())
            planes.append(baseband * carrier)
            records.append(record["rasterized_source_rows"])
            del projected, field, packed
        return torch.stack(planes, dim=-1), {
            **self.metadata,
            "source_rows": len(frame.q),
            "deposited_rows_per_elevation": records,
            "cached_scanner_fft_bytes": psf.metadata["cached_scanner_fft_bytes"],
        }


def crop_range(values, protocol, spec):
    """Interpolate linear envelopes on the output radial grid, after receiver processing."""
    if values.shape != (protocol.samples_axial, protocol.lines, spec.elevation_lines):
        raise ValueError("Unexpected native volume shape")
    if protocol.near_m > spec.near_m or protocol.depth_m < spec.far_m:
        raise ValueError("Cannot extrapolate volume range")
    if protocol.lines < spec.azimuth_lines:
        raise ValueError("Cannot upsample a coarser scanner angular grid")
    if protocol.lines != spec.azimuth_lines:
        values = F.interpolate(
            values.permute(2, 0, 1)[:, None],
            size=(len(values), spec.azimuth_lines),
            mode="bilinear",
            align_corners=True,
            antialias=True,
        )[:, 0].permute(1, 2, 0)
    radius = torch.linspace(spec.near_m, spec.far_m, spec.radial_samples, device=values.device)
    index = (radius - protocol.near_m) / (protocol.depth_m - protocol.near_m) * (len(values) - 1)
    low = index.floor().long().clamp(0, len(values) - 1)
    high = (low + 1).clamp_max(len(values) - 1)
    fraction = (index - low).clamp(0, 1)[:, None, None]
    return values[low] * (1 - fraction) + values[high] * fraction
