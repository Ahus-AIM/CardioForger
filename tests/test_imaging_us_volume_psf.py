"""Coherent volume checks against planar and analytic point-response references."""

import math
from types import SimpleNamespace

import pytest
import torch
from test_imaging_us_coherent_psf import setup_psf, source

from cardioforger.imaging.us.volume_protocol import VolumeSpec
from cardioforger.imaging.us.volume_psf import CoherentPSFVolume, crop_range


def volume(psf, **changes):
    p = psf.protocol
    return CoherentPSFVolume(
        psf,
        VolumeSpec(
            p.near_m,
            p.depth_m,
            radial_samples=p.samples_axial,
            azimuth_lines=p.lines,
            elevation_lines=5,
            azimuth_span_deg=p.sector_angle_deg,
            elevation_span_deg=4,
            **changes,
        ),
    )


def test_center_plane_reproduces_complex_planar_point_response(tmp_path):
    psf, engine = setup_psf(tmp_path)
    frame = source(engine, 0.05)
    reference = psf.render(frame, noise_iq=None)[0]
    polar, _ = volume(psf).polar(frame)
    torch.testing.assert_close(polar[:, :, 2], reference, atol=2e-6, rtol=2e-6)


def test_elevation_point_response_matches_gaussian_lens_law(tmp_path):
    psf, engine = setup_psf(tmp_path, elevation_focus_m=0.05)
    r = 0.05
    polar, _ = volume(psf).polar(source(engine, r))
    observed = polar.abs().amax((0, 1))
    angle = torch.linspace(-2, 2, 5) * math.pi / 180
    z = r * angle.cos()
    # Independent closed-form Gaussian widths, including harmonic receive waist.
    p = psf.protocol

    def width(waist, wavelength):
        rayleigh = math.pi * waist**2 / wavelength
        return waist * torch.sqrt(1 + ((z - p.elevation_focus_m) / rayleigh) ** 2)

    tx = width(p.elevation_waist_m, p.speed_of_sound_m_s / p.center_frequency_hz)
    rx = width(p.elevation_waist_m / 2, p.speed_of_sound_m_s / p.receive_frequency_hz)
    expected = torch.exp(-2 * (r * angle.sin() / tx) ** 2 - (r * angle.sin() / rx) ** 2)
    torch.testing.assert_close(observed / observed[2], expected, atol=5e-6, rtol=5e-5)


def test_material_factors_are_current_and_shared_across_directions(tmp_path):
    psf, engine = setup_psf(tmp_path)
    frame = source(engine, 0.05)

    class Provider:
        calls = 0
        gain = 0.5

        def at_frequency(self, _frequency):
            return self

        def paired_factors(self, other, points, elements):
            self.calls += 1
            return points.new_ones(len(points), 1), points.new_full((len(points), 1), self.gain)

    provider = Provider()
    baseline, _ = volume(psf).polar(frame)
    frame.operator = SimpleNamespace(shadow_provider=provider)
    first, _ = volume(psf).polar(frame)
    assert provider.calls == 1
    torch.testing.assert_close(first, baseline * 0.25)
    provider.gain = 0.25
    second, _ = volume(psf).polar(frame)
    assert provider.calls == 2
    torch.testing.assert_close(second, baseline * 0.0625)


def test_radial_directed_sources_rotate_with_coordinates(tmp_path):
    psf, engine = setup_psf(tmp_path)
    scalar, _ = volume(psf).polar(source(engine, 0.05))
    directed, _ = volume(psf).polar(source(engine, 0.05, pressure=True))
    torch.testing.assert_close(scalar, directed, atol=2e-6, rtol=2e-6)


def test_crop_is_linear_in_range_after_foreground_formation(tmp_path):
    psf, _ = setup_psf(tmp_path)
    p = psf.protocol
    spec = VolumeSpec(
        p.near_m + 0.01,
        p.depth_m - 0.01,
        radial_samples=11,
        azimuth_lines=p.lines,
        elevation_lines=5,
    )
    r = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    field = (3 + 5 * r[:, None, None]).expand(-1, p.lines, 5)
    result = crop_range(field, p, spec)
    expected = (3 + 5 * torch.linspace(spec.near_m, spec.far_m, 11))[:, None, None].expand_as(
        result
    )
    torch.testing.assert_close(result, expected)


def test_missing_or_incompatible_material_factors_fail(tmp_path):
    psf, engine = setup_psf(tmp_path)
    frame = source(engine, 0.05)
    with pytest.raises(ValueError, match="factor per source"):
        psf.coherent_field(frame, source_factor=torch.ones(2))
    with pytest.raises(ValueError, match="factor per source"):
        psf.coherent_field(frame, source_factor=torch.tensor([float("nan")]))
