"""Matrix-elevation main lobes against independent aperture and point-source oracles."""

import json
import math
from dataclasses import replace

import numpy as np
import pytest
import torch
from test_imaging_us import small_protocol
from test_imaging_us_coherent_psf import setup_psf, source

from cardioforger.imaging.us.coherent_psf import CoherentPSF
from cardioforger.imaging.us.elevation import create_profile
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.protocol import USProtocol
from cardioforger.imaging.us.realism import USRealism
from cardioforger.imaging.us.realism_propagation import PropagationOperator


def matrix_protocol(**changes):
    return small_protocol(
        imaging="tissue_harmonic",
        sampling_rate_hz=20e6,
        elevation_profile="gaussian_matrix",
        elevation_focus_m=0.12,
        elevation_waist_m=0.008,
        elevation_aperture_m=0.0144,
        **changes,
    )


@pytest.mark.parametrize("apodization", ["hanning"])
@pytest.mark.parametrize("depth", [0.01, 0.04, 0.12])
def test_receive_main_lobe_matches_direct_continuous_aperture_integral(apodization, depth):
    p = matrix_protocol(receive_apodization=apodization)
    profile = create_profile(p, 2)
    diameter = min(p.elevation_aperture_m, depth / p.receive_f_number)
    # Numeric aperture quadrature, independent of the production second-moment formula.
    element = np.linspace(-diameter / 2, diameter / 2, 20001)
    weights = np.ones_like(element)
    if apodization == "hanning":
        weights = 0.5 + 0.5 * np.cos(2 * np.pi * element / diameter)
    variance = np.trapezoid(weights * element**2, element) / np.trapezoid(weights, element)
    wavelength = p.speed_of_sound_m_s / p.receive_frequency_hz
    width = wavelength * depth / (np.sqrt(2) * np.pi * np.sqrt(variance))
    assert float(profile.width(torch.tensor(depth, dtype=torch.float64))) == pytest.approx(
        width, rel=1e-8
    )
    y = np.linspace(0, 0.6 * width, 13)
    phase = (2 * np.pi / wavelength) * y[:, None] * element[None] / depth
    exact = np.trapezoid(weights * np.exp(1j * phase), element, axis=1) / np.trapezoid(
        weights, element
    )
    gaussian = profile.response(
        torch.from_numpy(y), torch.tensor(depth, dtype=torch.float64)
    ).numpy()
    np.testing.assert_allclose(gaussian, np.abs(exact), atol=0.012, rtol=0)


def test_expanding_aperture_then_diffraction_and_harmonic_scaling():
    p = matrix_protocol()
    profile = create_profile(p, 2)
    width = profile.width(torch.tensor([0.002, 0.01, 0.04, 0.08, 0.12]))
    assert width[0] == pytest.approx(float(width[1]))
    assert width[3] == pytest.approx(2 * float(width[2]))
    assert width[4] == pytest.approx(3 * float(width[2]))
    fixed = create_profile(replace(p, receive_dynamic_aperture=False), 2)
    assert fixed.width(torch.tensor(0.01)) < profile.width(torch.tensor(0.01))


def test_native_transmit_and_receive_elevation_use_radial_focus_coordinate():
    p = matrix_protocol()
    engine = USEngine(p, "cpu")
    radius, offset = 0.08, 0.003
    in_plane = math.sqrt(radius**2 - offset**2)
    q = torch.tensor(
        [[0, offset, in_plane], [in_plane * math.sin(0.3), offset, in_plane * math.cos(0.3)]]
    )
    observed = engine.transmit_path_and_gain(0, q)[2]
    tx = create_profile(p)
    rx = create_profile(p, 2)
    expected = tx.response(q[:, 1], q.norm(dim=1)).square() * rx.response(q[:, 1], q.norm(dim=1))
    torch.testing.assert_close(observed, expected, rtol=2e-6, atol=2e-7)
    torch.testing.assert_close(observed[0], observed[1], rtol=2e-6, atol=2e-7)


def test_coherent_offplane_point_matches_independent_two_way_width_law(tmp_path):
    original, _ = setup_psf(tmp_path, elevation_focus_m=0.05)
    p = replace(
        original.protocol,
        elevation_profile="gaussian_matrix",
        elevation_aperture_m=0.003,
        elevation_waist_m=0.01,
    )
    (tmp_path / "metadata.json").write_text(
        json.dumps({"status": "complete", "protocol": p.to_dict()})
    )
    psf = CoherentPSF(tmp_path, p, "cpu", 17, 17)
    engine = USEngine(p, "cpu")
    radius, offset = 0.05, 0.008
    central = psf.coherent_field(source(engine, radius))[0].abs().max()
    off = source(engine, radius)
    off.q = torch.tensor([[0, offset, math.sqrt(radius**2 - offset**2)]])
    observed = psf.coherent_field(off)[0].abs().max() / central
    wavelength = p.speed_of_sound_m_s / p.receive_frequency_hz
    variance = p.elevation_aperture_m**2 * (1 / 12 - 1 / (2 * math.pi**2))
    receive_width = wavelength * radius / (math.sqrt(2) * math.pi * math.sqrt(variance))
    expected = math.exp(-2 * (offset / p.elevation_waist_m) ** 2 - (offset / receive_width) ** 2)
    assert float(observed) == pytest.approx(expected, rel=2e-4)


@pytest.mark.parametrize(
    "changes",
    [
        {"elevation_aperture_m": 0},
        {"elevation_aperture_m": -0.01},
        {"elevation_aperture_m": float("nan")},
        {"elevation_focus_m": 0},
        {"imaging": "fundamental"},
        {"receive_apodization": "tukey"},
        {"receive_apodization": "rectangular"},
    ],
)
def test_unqualified_matrix_requests_fail_before_rendering(changes):
    p = matrix_protocol()
    with pytest.raises(ValueError):
        replace(p, **changes)


def test_matrix_protocol_roundtrip_and_legacy_omission():
    p = matrix_protocol()
    assert USProtocol.from_dict(p.to_dict()).identity() == p.identity()
    legacy = small_protocol()
    assert "elevation_aperture_m" not in legacy.to_dict()["array"]
    with pytest.raises(ValueError, match="only to gaussian_matrix"):
        replace(legacy, elevation_aperture_m=0.012)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA matrix-profile parity")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrix_profiles_keep_cuda_device_dtype_and_cpu_parity(dtype):
    p = matrix_protocol()
    y = torch.linspace(-0.025, 0.025, 201, dtype=dtype)
    radius = torch.linspace(0.001, 0.22, 201, dtype=dtype)
    for harmonic in (1, 2):
        profile = create_profile(p, harmonic)
        expected = profile.response(y, radius)
        actual = profile.response(y.cuda(), radius.cuda())
        assert actual.device.type == "cuda" and actual.dtype == dtype
        torch.testing.assert_close(actual.cpu(), expected, atol=2e-6, rtol=2e-5)


def test_native_support_keeps_an_offaxis_point_visible_at_its_radial_focus():
    p = replace(
        matrix_protocol(
            realism=USRealism(physical_transmit=1),
            attenuation_model="power_law",
            spectrum_support="full",
        ),
        elevation_waist_m=0.0015,
        depth_m=0.18,
    )
    engine = USEngine(p, "cpu")
    radius, z, y = 0.14, 0.121, 0.0072
    points = torch.tensor([[math.sqrt(radius**2 - z**2 - y**2), y, z]])
    # The axial lens surrogate would discard this point below its support floor.
    axial = engine.elevation.response(points[:, 1], points[:, 2]).square()
    radial = engine.elevation.response(points[:, 1], points.norm(dim=1)).square()
    assert axial.item() < 1e-6 < radial.item()
    frame = PropagationOperator(engine).prepare_frame(points, torch.ones(1))
    assert len(frame.scalar[0]) == 1
