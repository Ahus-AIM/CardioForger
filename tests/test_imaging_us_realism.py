"""Transmit schemes, receive beamforming, elevation, attenuation and interface gains.

Synthetic, small, CPU and CUDA (CUDA cases skip explicitly when it is unavailable).
"""

import dataclasses
import json
import math

import pytest
import torch
from imaging_support import devices
from test_imaging_us import DEFAULT, small_protocol

from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.us import beamform, elevation, transmit
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.protocol import USProtocol, USSurfaces, load_protocol

POINT = torch.ones(1)


def focused(**changes):
    values = {
        "scheme": "focused",
        "elements": 32,
        "lines": 96,
        "transmits": 96,
        "samples_axial": 160,
        "depth_m": 0.09,
        "sector_angle_deg": 60.0,
        "transmit_span_deg": 60.0,
        "focus_depth_m": 0.05,
        "transmit_apodization": "hanning",
    }
    values.update(changes)
    return small_protocol(**values)


def point_at(depth, angle_deg=0.0, device="cpu"):
    a = math.radians(angle_deg)
    return torch.tensor([[depth * math.sin(a), 0.0, depth * math.cos(a)]], device=device)


def lateral_profile(engine, depth, device, half_rows=3):
    """Row-energy (root of the summed squares over rows around ``depth``) of the envelope along
    the lines, normalized; independent of where the pulse falls between range samples."""
    p = engine.protocol
    envelope = engine.image(point_at(depth, device=device), POINT.to(device)).abs()
    row = int(((engine.polar_depth[:, 0] - depth).abs()).argmin())
    profile = envelope[row - half_rows : row + half_rows + 1].square().sum(0).sqrt()
    return (profile / profile.max()).cpu(), p


def width_6db_mm(profile, protocol, depth):
    """-6 dB (half amplitude) lateral width, linearly interpolated between lines."""
    angle = torch.linspace(-1, 1, protocol.lines) * math.radians(protocol.sector_angle_deg) / 2
    x = (depth * torch.sin(angle)).double()
    values = profile.double()
    peak = int(values.argmax())
    edges = []
    for step in (-1, 1):
        i = peak
        while 0 <= i + step < len(values) and values[i + step] >= 0.5:
            i += step
        j = i + step
        fraction = (values[i] - 0.5) / (values[i] - values[j])
        edges.append(float(x[i] + fraction * (x[j] - x[i])))
    return (edges[1] - edges[0]) * 1e3


def first_sidelobe_db(profile):
    """Level (dB) of the first local maximum beyond the first null on either side."""
    centre = int(profile.argmax())
    levels = []
    for step in (1, -1):
        i = centre
        while 0 <= i + step < len(profile) and profile[i + step] <= profile[i]:
            i += step
        j = i
        while 0 <= j + step < len(profile) and profile[j + step] >= profile[j]:
            j += step
        levels.append(20 * math.log10(max(float(profile[j]), 1e-9)))
    return max(levels)


# ---------------------------------------------------------------- registries and protocol


def test_registries_and_default_identity():
    assert tuple(transmit.SCHEMES) == ("diverging_wave", "focused", "plane_wave")
    assert set(beamform.BEAMFORMERS) == {"delay_and_sum", "minimum_variance", "coherence_factor"}
    protocol = load_protocol(DEFAULT)
    # Defaults of the new optional keys are not written back: the file keeps its identity.
    assert protocol.to_dict() == json.loads(DEFAULT.read_text())
    assert USProtocol.from_dict(protocol.to_dict()).identity() == protocol.identity()


def test_optional_blocks_round_trip():
    values = json.loads(DEFAULT.read_text())
    values["transmit"].update(
        scheme="focused",
        transmits=40,
        transmit_span_deg=80.0,
        focus_depth_m=0.09,
        f_number=2.0,
        apodization="tukey",
        tukey_alpha=0.3,
    )
    values["receive"] = {
        "beamformer": "delay_and_sum",
        "apodization": "tukey",
        "tukey_alpha": 0.4,
        "dynamic_aperture": False,
    }
    values["medium"].update(attenuation_model="power_law", attenuation_power=1.2)
    values["array"]["elevation_profile"] = "uniform"
    values["surfaces"].update(epicardium_gain=60.0, endocardium_gain=400.0)
    protocol = USProtocol.from_dict(values)
    assert protocol.focus_depth_m == 0.09
    assert protocol.receive_apodization == "tukey" and not protocol.receive_dynamic_aperture
    assert protocol.surfaces.endocardium_gain == 400.0
    assert USProtocol.from_dict(protocol.to_dict()) == protocol
    assert protocol.identity() != load_protocol(DEFAULT).identity()


@pytest.mark.parametrize(
    ("edit", "match"),
    [
        ({"transmit": {"scheme": "focused"}}, "focus_depth_m"),
        ({"transmit": {"scheme": "focused", "focus_depth_m": 0.5}}, "focus_depth_m"),
        ({"transmit": {"scheme": "focused", "focus_depth_m": 0.05, "transmits": 500}}, "lines"),
        ({"transmit": {"focus_depth_m": 0.05}}, "focused scheme only"),
        ({"transmit": {"apodization": "blackman"}}, "apodization"),
        ({"transmit": {"scheme": "plane_wave", "transmit_span_deg": 120.0}}, "exceed the sector"),
        ({"receive": {"apodization": "kaiser"}}, "apodization"),
        ({"receive": {"beamformer": "capon"}}, "beamformer"),
        ({"receive": {"compounding_weights": [1.0, 1.0]}}, "one weight per transmit"),
        ({"receive": {"compounding_weights": [0.0] * 5}}, "not all be zero"),
        ({"receive": {"tukey_alpha": 0.0}}, "tukey_alpha"),
        ({"medium": {"attenuation_model": "magic"}}, "attenuation_model"),
        ({"medium": {"attenuation_power": 0.0}}, "attenuation_power"),
        ({"array": {"elevation_profile": "sinc"}}, "elevation_profile"),
        ({"surfaces": {"endocardium_gain": -1.0}}, "endocardium_gain"),
        ({"surfaces": {"unknown_gain": 1.0}}, "unknown"),
    ],
)
def test_optional_protocol_validation(edit, match):
    values = json.loads(DEFAULT.read_text())
    for section, entries in edit.items():
        values.setdefault(section, {}).update(entries)
    with pytest.raises(ValueError, match=match):
        USProtocol.from_dict(values)


@pytest.mark.parametrize("device", devices())
def test_adaptive_beamformers_are_seams(device):
    protocol = small_protocol(beamformer="minimum_variance")
    with pytest.raises(NotImplementedError, match="not implemented"):
        USEngine(protocol, device)


# ---------------------------------------------------------------- transmit schemes


@pytest.mark.parametrize("device", devices())
def test_focused_delays_align_at_the_focus_and_rf_peaks_there(device):
    protocol = focused(lines=49, transmits=49)
    engine = USEngine(protocol, device)
    scheme, tx = engine.scheme, 24  # straight ahead
    delay, apod = scheme.delays_and_apodization(tx)
    distance = (engine.elements - scheme.focus_f[tx]).norm(dim=-1)
    active = apod > 0
    arrival = (delay + distance / protocol.speed_of_sound_m_s)[active]
    assert float(arrival.max() - arrival.min()) < 1e-9  # every element reaches the focus together
    assert float(delay.min()) == pytest.approx(0, abs=1e-12)  # first firing element is time zero
    point = point_at(0.05, device=device)
    rf = engine.simulate_transmit(tx, point, POINT.to(device))
    receive = (point - engine.elements).norm(dim=-1)
    expected = (float(distance[active].max()) + receive) / protocol.speed_of_sound_m_s
    peak = rf.abs().argmax(-1).float() / protocol.sampling_rate_hz
    assert float((peak - expected).abs().max()) * protocol.sampling_rate_hz <= 1.0


@pytest.mark.parametrize("device", devices())
def test_focused_lateral_psf_is_narrower_than_diverging_at_the_focus(device):
    common = {"lines": 96, "samples_axial": 160, "elements": 32, "depth_m": 0.09}
    widths = {}
    for name, protocol in (
        ("diverging", small_protocol(transmits=3, sector_angle_deg=60.0, **common)),
        ("focused", focused()),
    ):
        profile, _ = lateral_profile(USEngine(protocol, device), 0.05, device)
        widths[name] = width_6db_mm(profile, protocol, 0.05)
    assert widths["focused"] < 0.9 * widths["diverging"]


@pytest.mark.parametrize("device", devices())
def test_focused_beam_amplitude_peaks_at_the_focus_and_is_laterally_narrow(device):
    engine = USEngine(focused(lines=49, transmits=49), device)
    depth = torch.linspace(0.02, 0.085, 27, device=device)
    on_axis = torch.stack((torch.zeros_like(depth), torch.zeros_like(depth), depth), -1)
    gain = engine.scheme.path_and_gain(24, on_axis)[1]
    # the 1/r spreading of the field is compensated: the coherent gain peaks at the focus
    assert abs(float(depth[(gain * depth).argmax()]) - 0.05) < 0.004
    x = torch.linspace(-0.01, 0.01, 41, device=device)
    across = torch.stack((x, torch.zeros_like(x), torch.full_like(x, 0.05)), -1)
    lateral = engine.scheme.path_and_gain(24, across)[1]
    assert abs(float(x[lateral.argmax()])) < 5e-4
    assert float(lateral[0]) < 0.1 * float(lateral.max())


@pytest.mark.parametrize("device", devices())
def test_fewer_focused_transmits_interpolate_receive_lines(device):
    protocol = focused(transmits=12)
    engine = USEngine(protocol, device)
    # Line weights of the beams add to one on every pixel of the sector.
    total = sum(engine.scheme.compounding_weight(t, engine.pixels) for t in range(12))
    assert torch.allclose(total, torch.ones_like(total), atol=1e-5)
    # Each beam reaches only its neighboring lines, so the plan covers few pixels.
    covered = [
        sum(0 if ids is None else len(ids) for ids, *_ in chunks)
        for chunks in engine.beamformer.plan
    ]
    assert max(covered) < 0.2 * len(engine.pixels)
    angle = math.degrees(engine.scheme.angle[6])  # on a beam; between beams the line is blended
    image = engine.image(point_at(0.05, angle, device), POINT.to(device)).abs().cpu()
    _row, col = divmod(int(image.argmax()), protocol.lines)
    measured = math.degrees(math.radians(protocol.sector_angle_deg) * (col / 95 - 0.5))
    assert abs(measured - angle) < 0.8


@pytest.mark.parametrize("device", devices())
def test_plane_wave_point_target_and_delay_model(device):
    protocol = small_protocol(
        scheme="plane_wave",
        transmits=5,
        transmit_span_deg=24.0,
        elements=64,
        lines=96,
        samples_axial=160,
        sector_angle_deg=60.0,
        transmit_apodization="tukey",
    )
    engine = USEngine(protocol, device)
    scheme = engine.scheme
    for tx in range(5):
        delay, apod = scheme.delays_and_apodization(tx)
        direction = scheme.direction[tx].float()
        along = engine.elements @ direction
        # the front is planar: element delay times c equals the projected position offset
        assert torch.allclose(delay * protocol.speed_of_sound_m_s, along - along.min(), atol=1e-6)
        assert float(apod.min()) >= 0
    point = point_at(0.04, 8.0, device)
    image = engine.image(point, POINT.to(device)).abs().cpu()
    row, col = divmod(int(image.argmax()), protocol.lines)
    radius = protocol.near_m + (protocol.depth_m - protocol.near_m) * row / 159
    angle = math.degrees(math.radians(60.0) * (col / 95 - 0.5))
    assert abs(radius - 0.04) < 1e-3 and abs(angle - 8.0) < 1.0


def speckle_statistics(angles, span, device):
    protocol = small_protocol(
        scheme="plane_wave",
        transmits=angles,
        transmit_span_deg=span,
        elements=96,
        lines=96,
        samples_axial=256,
        sector_angle_deg=40.0,
        depth_m=0.07,
        transmit_apodization="tukey",
    )
    engine = USEngine(protocol, device)
    generator = torch.Generator().manual_seed(3)
    count = 20000
    scale = torch.tensor([0.03, 0.004, 0.04])
    points = torch.rand(count, 3, generator=generator) * scale + torch.tensor(
        [-0.015, -0.002, 0.02]
    )
    amplitude = torch.randn(count, generator=generator)
    envelope = engine.envelope(engine.image(points.to(device), amplitude.to(device))).cpu()
    envelope = envelope / envelope[:, 20:76].mean(1, keepdim=True)
    region = envelope[60:150, 20:76]
    centred = region - region.mean(1, keepdim=True)
    correlation = torch.fft.ifft(torch.fft.fft(centred, dim=1).abs() ** 2, dim=1).real.mean(0)
    correlation = correlation / correlation[0]
    k = int((correlation < 0.5).nonzero()[0])
    grain = k - 1 + float((correlation[k - 1] - 0.5) / (correlation[k - 1] - correlation[k]))
    return float(region.mean() / region.std()), grain


@pytest.mark.parametrize("device", devices())
def test_plane_wave_compounding_keeps_rayleigh_speckle_and_shrinks_the_grain(device):
    # Coherent compounding does not lower the single-pixel speckle contrast (still Rayleigh,
    # SNR about 1.9); it narrows the lateral speckle grain (synthetic transmit focusing).
    snr_single, grain_single = speckle_statistics(1, 0.0, device)
    snr_wide, grain_wide = speckle_statistics(5, 40.0, device)
    assert 1.6 < snr_single < 2.3 and 1.6 < snr_wide < 2.3
    assert grain_wide < 0.8 * grain_single


# ---------------------------------------------------------------- receive beamforming


@pytest.mark.parametrize("device", devices())
def test_receive_apodization_lowers_the_first_sidelobe(device):
    levels = {}
    for window in ("rectangular", "tukey", "hanning"):
        protocol = small_protocol(
            transmits=3,
            elements=32,
            lines=200,
            samples_axial=96,
            sector_angle_deg=30.0,
            depth_m=0.09,
            fractional_bandwidth=0.1,  # narrowband: clean nulls and side lobes
            receive_apodization=window,
            receive_dynamic_aperture=False,
        )
        profile, _ = lateral_profile(USEngine(protocol, device), 0.045, device)
        levels[window] = first_sidelobe_db(profile)
    assert levels["tukey"] < levels["rectangular"] - 3
    assert levels["hanning"] < levels["rectangular"] - 8
    assert levels["hanning"] < levels["tukey"]


@pytest.mark.parametrize("device", devices())
def test_dynamic_receive_f_number_grows_with_depth(device):
    protocol = small_protocol(elements=64, receive_f_number=1.5)
    engine = USEngine(protocol, device)
    depth = torch.linspace(0.005, 0.09, 18, device=device)
    along = torch.ones_like(depth)
    half = beamform.half_aperture(engine.protocol, depth, along)
    full = protocol.elements * protocol.pitch_m / 2
    assert bool((half[1:] >= half[:-1]).all())
    growing = depth / (2 * protocol.receive_f_number) < full
    assert bool(torch.allclose(half[growing], (depth / 3).clamp_min(protocol.pitch_m)[growing]))
    assert float(half[-1]) == pytest.approx(full)
    pixels = torch.tensor([[0, 0, 0.008], [0, 0, 0.02], [0, 0, 0.06]], device=device)
    active = (engine.beamformer.aperture(pixels) > 1e-6).sum(0)
    assert int(active[0]) < int(active[1]) < int(active[2])
    fixed = USEngine(dataclasses.replace(protocol, receive_dynamic_aperture=False), device)
    assert (fixed.beamformer.aperture(pixels) > 1e-6).sum(0).unique().numel() == 1


@pytest.mark.parametrize("device", devices())
def test_compounding_weights_are_applied_per_transmit(device):
    base = small_protocol(transmits=3)
    generator = torch.Generator().manual_seed(5)
    points = (torch.rand(300, 3, generator=generator) * 0.03 + torch.tensor([-0.015, 0, 0.03])).to(
        device
    )
    amplitude = torch.randn(300, generator=generator).to(device)
    reference = USEngine(base, device)
    rf = [reference.simulate_transmit(t, points, amplitude) for t in range(3)]
    images = [reference.beamform(t, rf[t]) for t in range(3)]
    weighted = USEngine(dataclasses.replace(base, compounding_weights=(1.0, 0.0, 0.5)), device)
    got = sum(weighted.beamform(t, rf[t]) for t in range(3))
    assert torch.allclose(
        got, images[0] + 0.5 * images[2], atol=1e-6 * float(images[0].abs().max())
    )


# ---------------------------------------------------------------- elevation


def test_elevation_profile_is_gaussian_at_the_focus_and_widens_beyond():
    protocol = small_protocol(elevation_focus_m=0.06, elevation_waist_m=0.002)
    profile = elevation.create_profile(protocol)
    y = torch.linspace(-0.006, 0.006, 25)
    at_focus = profile.response(y, torch.full_like(y, 0.06))
    assert torch.allclose(at_focus, torch.exp(-((y / 0.002) ** 2)), atol=1e-6)
    z = torch.linspace(0.06, 0.15, 10)
    width = profile.width(z)
    assert bool((width[1:] > width[:-1]).all()) and float(width[0]) == pytest.approx(0.002)
    near = profile.width(torch.tensor([0.06 - 0.03, 0.06 + 0.03]))
    assert torch.allclose(near[0], near[1])  # symmetric about the focus
    assert float(profile.slice_fwhm(torch.tensor(0.12))) > 1.5 * float(
        profile.slice_fwhm(torch.tensor(0.06))
    )
    # The beam is narrowest at the focus: a fixed out-of-plane offset is weaker there.
    off = torch.tensor([0.003])
    assert float(profile.response(off, torch.tensor([0.06]))) < float(
        profile.response(off, torch.tensor([0.0]))
    )


@pytest.mark.parametrize("device", devices())
def test_default_elevation_matches_the_original_expression(device):
    protocol = small_protocol(elevation_focus_m=0.08, elevation_waist_m=0.002)
    engine = USEngine(protocol, device)
    y = torch.linspace(-0.004, 0.004, 9, device=device)
    z = torch.linspace(0.02, 0.1, 9, device=device)
    rayleigh = math.pi * 0.002**2 / (protocol.speed_of_sound_m_s / protocol.center_frequency_hz)
    width = (1 + ((z - 0.08) / rayleigh).square()).sqrt()
    original = width.rsqrt() * torch.exp(-(y / (0.002 * width)).square())
    assert torch.equal(engine.elevation_response(y, z), original)
    uniform = USEngine(dataclasses.replace(protocol, elevation_profile="uniform"), device)
    assert bool((uniform.elevation_response(y, z) == 1).all())


# ---------------------------------------------------------------- attenuation


def reference_case():
    protocol = small_protocol(elevation_focus_m=0.05, attenuation_db_cm_mhz=0.7)
    generator = torch.Generator().manual_seed(11)
    scale = torch.tensor([0.05, 0.006, 0.05])
    points = torch.rand(400, 3, generator=generator) * scale + torch.tensor([-0.025, -0.003, 0.02])
    return protocol, points, torch.randn(400, generator=generator)


def spectral_centroid(engine, depth, device):
    rf = engine.simulate_transmit(0, point_at(depth, device=device), POINT.to(device))
    element = rf[rf.shape[0] // 2]
    spectrum = torch.fft.fft(element).abs()[: engine.samples // 2]
    freq = torch.arange(engine.samples // 2, device=device) * (
        engine.protocol.sampling_rate_hz / engine.samples
    )
    return float((spectrum * freq).sum() / spectrum.sum())


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("power", [1.0, 2.0])
def test_power_law_attenuation_downshifts_the_centre_frequency(device, power):
    base = small_protocol(transmits=1, depth_m=0.12, attenuation_db_cm_mhz=0.4)
    f0 = base.center_frequency_hz
    base = dataclasses.replace(base, attenuation_power=power)
    plain = USEngine(base, device)
    shifting = USEngine(dataclasses.replace(base, attenuation_model="power_law"), device)
    shallow, deep = 0.02, 0.10
    f_ref = spectral_centroid(plain, shallow, device)  # the pulse's own centroid
    assert f_ref == pytest.approx(f0, rel=1e-2)
    assert spectral_centroid(plain, deep, device) == pytest.approx(f_ref, rel=2e-3)
    low = spectral_centroid(shifting, shallow, device)
    high = spectral_centroid(shifting, deep, device)
    assert high < low < f_ref
    # closed form of the linearized law: center f0 - alpha'(f0) sigma^2 d, d about 2 * depth
    sigma = f0 * base.fractional_bandwidth / (2 * math.sqrt(2 * math.log(2)))
    slope = shifting.alpha_slope_np_m_hz
    for depth, measured in ((shallow, low), (deep, high)):
        predicted = f_ref - slope * sigma**2 * 2 * depth
        assert measured == pytest.approx(predicted, abs=0.15 * (f_ref - predicted))
    # the exponent enters through alpha(f0) and alpha': larger y gives the larger downshift
    assert shifting.alpha_np_m == pytest.approx(
        math.log(10) / 20 * 0.4 * 100 * (f0 / 1e6) ** power, rel=1e-12
    )


@pytest.mark.parametrize("device", devices())
def test_power_law_keeps_the_centre_frequency_amplitude_law(device):
    # At the shallowest depth the downshift is negligible and the amplitude is the
    # centre-frequency attenuation, so both models agree there.
    base = small_protocol(transmits=1, attenuation_db_cm_mhz=0.5)
    plain = USEngine(base, device)
    shifting = USEngine(dataclasses.replace(base, attenuation_model="power_law"), device)
    point = point_at(0.015, device=device)
    a = plain.simulate_transmit(0, point, POINT.to(device)).abs().max()
    b = shifting.simulate_transmit(0, point, POINT.to(device)).abs().max()
    assert float(b / a) == pytest.approx(1.0, rel=0.05)
    description = shifting.describe()["attenuation"]
    assert description["model"] == "power_law" and description["classes"] >= 2


# ---------------------------------------------------------------- per-interface gains


def test_interface_gains_default_to_the_single_gain():
    generic = USSurfaces(enabled=True, interface_gain=100.0)
    for family in ("epicardium", "endocardium:LV", "endocardium:RA", "pericardium"):
        assert generic.gain_for(family) == 100.0
    assert "epicardium_gain" not in generic.to_dict()
    tuned = USSurfaces(
        enabled=True, interface_gain=100.0, epicardium_gain=40.0, endocardium_gain=700.0
    )
    assert tuned.gain_for("epicardium") == 40.0
    assert tuned.gain_for("endocardium:LV") == tuned.gain_for("endocardium:RV") == 700.0
    assert tuned.gain_for("pericardium") == 100.0  # scene interfaces keep the generic gain
    only_endo = USSurfaces(enabled=True, interface_gain=100.0, endocardium_gain=5.0)
    assert only_endo.gain_for("epicardium") == 100.0
    protocol = dataclasses.replace(load_protocol(DEFAULT), surfaces=tuned)
    assert USProtocol.from_dict(protocol.to_dict()).surfaces == tuned


def test_focused_cine_config_fits_the_frame_interval():
    protocol = load_protocol(default_config_path("us_phased_array_focused.json"))
    assert protocol.scheme == "focused" and protocol.transmits <= protocol.lines
    assert protocol.transmits * protocol.pulse_repetition_interval_s < protocol.frame_interval_s
    assert protocol.receive_apodization == "hanning" and protocol.attenuation_model == "power_law"


def test_gaussian_wavefront_is_continuous_and_matches_the_virtual_source_far_away():
    protocol = small_protocol(
        scheme="focused",
        transmits=3,
        focus_depth_m=0.05,
        sector_angle_deg=60.0,
        transmit_span_deg=30.0,
        focus_model="gaussian_wavefront",
    )
    gaussian = transmit.create_scheme(protocol, torch.linspace(-0.0045, 0.0045, 32), "cpu")
    virtual = transmit.create_scheme(
        dataclasses.replace(protocol, focus_model="virtual_source"),
        torch.linspace(-0.0045, 0.0045, 32),
        "cpu",
    )
    lateral = 0.003
    eps = 1e-5  # just before and just beyond the focal plane on the middle beam, off axis
    points = torch.tensor([[lateral, 0.0, 0.05 - eps], [lateral, 0.0, 0.05 + eps]])
    g, _ = gaussian.path_and_gain(1, points)
    v, _ = virtual.path_and_gain(1, points)
    assert abs(float(g[1] - g[0])) < 1e-4  # continuous (the step is 2 eps along the axis)
    assert float(v[1] - v[0]) == pytest.approx(2 * lateral, rel=0.01)  # the old jump
    far = torch.tensor([[0.004, 0.0, 0.5]])  # 9 Rayleigh ranges beyond the focus
    assert float(gaussian.path_and_gain(1, far)[0]) == pytest.approx(
        float(virtual.path_and_gain(1, far)[0]), abs=1e-5
    )
    on_axis = torch.tensor([[0.0, 0.0, 0.02], [0.0, 0.0, 0.08]])
    assert torch.allclose(
        gaussian.path_and_gain(1, on_axis)[0], virtual.path_and_gain(1, on_axis)[0]
    )
    with pytest.raises(ValueError, match="focused"):
        small_protocol(focus_model="gaussian_wavefront")


# ---------------------------------------------------------------- tissue harmonic imaging


def test_imaging_mode_round_trip_and_validation():
    protocol = load_protocol(DEFAULT)
    assert protocol.imaging == "fundamental" and protocol.harmonic == 1
    assert protocol.receive_frequency_hz == protocol.center_frequency_hz
    assert protocol.receive_fractional_bandwidth == protocol.fractional_bandwidth
    values = json.loads(DEFAULT.read_text())
    values["transmit"]["imaging"] = "fundamental"  # the default is not written back
    assert USProtocol.from_dict(values).identity() == protocol.identity()
    values["transmit"]["imaging"] = "tissue_harmonic"
    harmonic = USProtocol.from_dict(values)
    assert harmonic.identity() != protocol.identity()
    assert harmonic.to_dict()["transmit"]["imaging"] == "tissue_harmonic"
    assert harmonic.receive_frequency_hz == 2 * protocol.center_frequency_hz
    assert harmonic.receive_fractional_bandwidth == pytest.approx(0.6 / math.sqrt(2))
    values["transmit"]["imaging"] = "subharmonic"
    with pytest.raises(ValueError, match="imaging"):
        USProtocol.from_dict(values)
    values["transmit"]["imaging"] = "tissue_harmonic"
    values["array"]["sampling_rate_hz"] = 18e6  # 3.6 samples per 5 MHz period
    with pytest.raises(ValueError, match="tissue_harmonic needs sampling_rate_hz"):
        USProtocol.from_dict(values)


def test_fundamental_focused_output_is_unchanged():
    """Golden values of the focused, power-law, elevation-lens engine recorded before the
    imaging mode was added (Torch reference on the CPU); explicit ``fundamental`` is the same."""
    protocol = focused(
        attenuation_model="power_law",
        elevation_focus_m=0.05,
        elevation_waist_m=0.002,
        focus_model="gaussian_wavefront",
        transmits=24,
        lines=48,
    )
    generator = torch.Generator().manual_seed(11)
    points = torch.rand(400, 3, generator=generator) * torch.tensor(
        [0.05, 0.006, 0.07]
    ) + torch.tensor([-0.025, -0.003, 0.015])
    amplitude = torch.randn(400, generator=generator)
    image = USEngine(protocol, "cpu").image(points, amplitude)
    explicit = USEngine(dataclasses.replace(protocol, imaging="fundamental"), "cpu")
    assert torch.equal(explicit.image(points, amplitude), image)
    image = image.abs()
    assert float(image.sum()) == pytest.approx(40.266075134277344, rel=1e-6)
    for (row, col), value in {
        (60, 20): 0.06501579284667969,
        (100, 24): 0.00097403529798612,
        (140, 30): 0.003939501009881496,
    }.items():
        assert float(image[row, col]) == pytest.approx(value, rel=1e-5)


@pytest.mark.parametrize("device", devices())
def test_harmonic_receives_at_twice_the_transmit_frequency(device):
    base = small_protocol(transmits=1, depth_m=0.12, attenuation_db_cm_mhz=0.4)
    harmonic = USEngine(dataclasses.replace(base, imaging="tissue_harmonic"), device)
    f0 = base.center_frequency_hz
    assert spectral_centroid(harmonic, 0.03, device) == pytest.approx(2 * f0, rel=1e-2)
    described = harmonic.describe()
    assert described["pulse"]["center_frequency_hz"] == 2 * f0
    assert described["imaging"]["mode"] == "tissue_harmonic"
    assert described["imaging"]["build_up_excess_np_m"] == pytest.approx(0.0, abs=1e-9)


def test_harmonic_build_up_is_the_quasi_linear_transmit_leg():
    """G(r) exp(-alpha(2 f0) r) = (exp(-2 alpha(f0) r) - exp(-alpha(2 f0) r)) / (D r_ref): linear
    growth for a linear law, the general solution for y != 1 (D = alpha(2 f0) - 2 alpha(f0))."""
    r = torch.linspace(0.0, 0.15, 7, dtype=torch.float64)
    linear = USEngine(small_protocol(imaging="tissue_harmonic"), "cpu")
    assert torch.allclose(linear.harmonic_build_up(r), r / transmit.REFERENCE_DISTANCE_M)
    engine = USEngine(small_protocol(imaging="tissue_harmonic", attenuation_power=1.5), "cpu")
    a1 = math.log(10) / 20 * 50 * 2.5**1.5  # 0.5 dB/cm/MHz^1.5 at 2.5 MHz, Np/m
    a2 = math.log(10) / 20 * 50 * 5.0**1.5
    assert engine.alpha_np_m == pytest.approx(a2, rel=1e-12)
    leg = engine.harmonic_build_up(r) * torch.exp(-a2 * r)
    expected = (torch.exp(-2 * a1 * r) - torch.exp(-a2 * r)) / (
        (a2 - 2 * a1) * transmit.REFERENCE_DISTANCE_M
    )
    assert torch.allclose(leg, expected, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("device", devices())
def test_harmonic_narrows_the_lateral_psf_and_lowers_the_off_axis_level(device):
    """Squared transmit field and 2 f0 receive: about 1.5-1.9x narrower main lobe at the focus,
    and a much lower level a few beam widths off axis."""
    # the Gaussian-beam wavefront: the virtual-source jump distorts the PSF at the focal plane
    base = focused(focus_model="gaussian_wavefront")
    profiles = {}
    for mode in ("fundamental", "tissue_harmonic"):
        engine = USEngine(dataclasses.replace(base, imaging=mode), device)
        profiles[mode], protocol = lateral_profile(engine, 0.05, device)
    widths = {m: width_6db_mm(p, protocol, 0.05) for m, p in profiles.items()}
    assert 1.5 < widths["fundamental"] / widths["tissue_harmonic"] < 1.9
    angle = torch.linspace(-1, 1, protocol.lines) * math.radians(protocol.sector_angle_deg) / 2
    off_axis = (0.05 * torch.sin(angle)).abs() > 1.5 * widths["fundamental"] * 1e-3
    level = {m: float(p[off_axis].max()) for m, p in profiles.items()}
    assert level["tissue_harmonic"] < 0.1 * level["fundamental"]
