import math
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from test_imaging_us import small_protocol
from torch.nn import functional as F

from cardioforger.imaging.us import depth_gain, noise
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.lung_clutter import CHEST_WALL, VERSION, apply, build
from cardioforger.imaging.us.psf_calibration import scanner_signature


def fixture():
    p = small_protocol(samples_axial=128, lines=17, depth_m=0.12)
    p = replace(
        p,
        realism=replace(
            p.realism, physical_transmit=1, receive_shadow=1, temporal_mode="frame_snapshot"
        ),
        lung_clutter_strength=0.6,
    )
    radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    pixels = torch.zeros(p.samples_axial, p.lines, 3)
    pixels[..., 2] = radial[:, None]
    pixels[..., 0] = torch.linspace(-0.02, 0.02, p.lines)[None]

    class Provider:
        def __init__(self):
            self.role_by_id = {1: "myocardium", 2: "lung"}
            self.queries = 0

        def part_ids(self, q):
            self.queries += 1
            return torch.where((q[:, 2] > 0.05) & (q[:, 0] >= 0), 2, 1)

    return p, pixels.reshape(-1, 3), Provider()


def test_lung_tail_is_causal_linear_and_absent_without_reflector_signal():
    p, pixels, provider = fixture()
    context = build(p, provider, pixels)
    signal = torch.zeros(p.samples_axial, p.lines, dtype=torch.complex64)
    radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    signal[int((radial - 0.048).abs().argmin()), 12] = 1
    result = context(signal, p.lung_clutter_strength)
    assert (result - signal)[60:].abs().max() > 0
    before_lung = torch.linspace(p.near_m, p.depth_m, p.samples_axial) <= 0.05
    torch.testing.assert_close(result[before_lung], signal[before_lung], atol=1e-7, rtol=0)
    assert torch.equal(result[:, :8], signal[:, :8])  # rays without lung
    assert torch.equal(context(torch.zeros_like(signal), 1), torch.zeros_like(signal))
    torch.testing.assert_close(
        context(2j * signal, 0.6), 2j * context(signal, 0.6), atol=1e-6, rtol=1e-5
    )
    assert torch.equal(context(signal, 0), signal)
    # A late source cannot wrap into the front of the acquisition through FFT convolution.
    late = signal.clone().zero_()
    late[-1, 12] = 1
    assert torch.equal(context(late, 1), late)


def test_same_scanner_kernel_replays_and_source_gradients_remain_finite():
    p, pixels, provider = fixture()
    engine = SimpleNamespace(protocol=p, pixels=pixels)
    signal = torch.randn(p.samples_axial, p.lines, dtype=torch.complex64, requires_grad=True)
    first, _ = apply(signal, engine, provider)
    second, _ = apply(signal, engine, provider)
    assert torch.equal(first, second)
    assert provider.queries == 1
    gradient = torch.autograd.grad(first.abs().square().mean(), signal)[0]
    assert torch.isfinite(gradient).all()
    # Another geometry/provider must query its own material gate.
    changed = type(provider)()
    apply(signal, engine, changed)
    assert changed.queries == 1
    # Changed decay at the same geometry must rebuild its scanner-dependent kernel.
    engine.protocol = replace(p, lung_clutter_decay_m=0.05)
    apply(signal, engine, provider)
    assert provider.queries == 2


def test_live_tail_controls_match_the_configured_clutter():
    p, pixels, provider = fixture()
    engine = SimpleNamespace(protocol=p, pixels=pixels)
    generator = torch.Generator().manual_seed(5)
    signal = torch.randn(p.samples_axial, p.lines, dtype=torch.complex64, generator=generator)
    strength = torch.tensor(0.4, requires_grad=True)
    decay = torch.tensor(0.015, requires_grad=True)
    controls = {"lung_clutter_strength": strength, "lung_clutter_decay_m": decay}
    actual, _ = apply(signal, engine, provider, controls)
    engine.protocol = replace(p, lung_clutter_strength=0.4, lung_clutter_decay_m=0.015)
    expected, _ = apply(signal, engine, provider)
    torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-7)
    gradients = torch.autograd.grad(actual.abs().square().mean(), (strength, decay))
    assert all(torch.isfinite(value) and value != 0 for value in gradients)


def test_point_calibration_ignores_scene_clutter_but_retains_elevation_focus():
    p, _, _ = fixture()
    assert scanner_signature(p) == scanner_signature(replace(p, lung_clutter_strength=0))
    assert scanner_signature(p) != scanner_signature(replace(p, elevation_focus_m=0.12))
    assert "lung_clutter_strength" in p.to_dict()["receive"]
    assert "lung_clutter_strength" not in replace(p, lung_clutter_strength=0).to_dict().get(
        "receive", {}
    )
    with pytest.raises(ValueError, match="Lung clutter"):
        replace(p, realism=replace(p.realism, receive_shadow=0))
    with pytest.raises(ValueError, match="material ownership"):
        build(p, None, torch.zeros(128 * 17, 3))


def test_tail_spans_full_depth_and_records_its_operator_version():
    p, pixels, provider = fixture()
    p = replace(p, depth_m=0.25, samples_axial=256)
    radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    pixels = pixels.reshape(128, 17, 3)[:1].expand(256, 17, 3).clone()
    pixels[..., 2] = radial[:, None]
    context = build(p, provider, pixels.reshape(-1, 3))
    assert context.metadata["version"] == VERSION == "lung_interface_iq_tail_v2_full_depth"
    assert context.metadata["maximum_extra_range_m"] == pytest.approx(p.depth_m - p.near_m)
    assert context.fft_rows == 512
    signal = torch.zeros(p.samples_axial, p.lines, dtype=torch.complex64)
    signal[int((radial - 0.048).abs().argmin()), 12] = 1
    added = context(signal, 1.0) - signal
    # v1 stopped 80 mm past the entry; the full-depth kernel reaches the deepest row.
    assert added[radial > 0.05 + 0.15, 12].abs().max() > 0


def test_first_80mm_of_the_tail_match_the_capped_v1_reference():
    p, pixels, provider = fixture()
    context = build(p, provider, pixels)
    spacing = (p.depth_m - p.near_m) / (p.samples_axial - 1)
    count = max(2, math.ceil(0.08 / spacing) + 1)
    delays = torch.arange(count) * spacing
    generator = torch.Generator().manual_seed(p.lung_clutter_seed)
    draw = torch.randn(1, 2, count, p.lines, generator=generator)
    smooth = draw.new_tensor([0.25, 0.5, 0.25])
    smooth = smooth[:, None] * smooth[None]
    draw = F.conv2d(F.pad(draw, (1, 1, 1, 1)), smooth[None, None].expand(2, 1, 3, 3), groups=2)
    kernel = torch.view_as_complex(draw[0].permute(1, 2, 0).contiguous())
    taper = torch.exp(-delays / p.lung_clutter_decay_m) / (1 + delays / 0.02) * (delays >= 0.0015)
    kernel = kernel * taper[:, None]
    kernel /= kernel.abs().square().sum(0, keepdim=True).sqrt()
    k = 2 * math.pi * p.receive_frequency_hz / p.speed_of_sound_m_s
    kernel = kernel * torch.exp(-2j * k * delays[:, None])
    current = torch.fft.ifft(context.kernel_fft, dim=0)[: count - 1]
    torch.testing.assert_close(current, kernel[: count - 1], atol=2e-3, rtol=0.02)


def test_chest_wall_haze_seeds_only_near_field_echoes_behind_the_first_heart_entry():
    p = replace(fixture()[0], chest_wall_haze_strength=0.1, lung_clutter_strength=0.0)
    radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    pixels = torch.zeros(p.samples_axial, p.lines, 3)
    pixels[..., 2] = radial[:, None]
    pixels[..., 0] = torch.linspace(-0.02, 0.02, p.lines)[None]

    class ChestWall:
        def __init__(self):
            self.role_by_id = dict(enumerate(("fat", "muscle", "pericardial_surface", "blood"), 1))
            self.role_by_id[5] = "lung"

        def part_ids(self, q):
            z, x = q[:, 2], q[:, 0]
            ids = torch.where(z < 0.015, 1, torch.where(z < 0.03, 2, torch.where(z < 0.032, 3, 4)))
            return torch.where(x < -0.01, torch.where(z < 0.03, 2, 5), ids)  # no heart there

    context = build(p, ChestWall(), pixels.reshape(-1, 3), gate=CHEST_WALL)
    assert context.metadata["version"] == "chest_wall_iq_haze_v2_no_bone_seed"
    assert context.metadata["seed"] == p.lung_clutter_seed + 1
    signal = torch.zeros(p.samples_axial, p.lines, dtype=torch.complex64)
    row = int((radial - 0.02).abs().argmin())
    signal[row, 4:] = 1  # muscle interface echo on every ray
    added = context.tail(signal, 0.1)
    assert torch.equal(added[radial <= 0.03], torch.zeros_like(added[radial <= 0.03]))
    assert added[radial > 0.04, 10].abs().max() > 0
    without_heart = pixels[0, :, 0] < -0.01
    assert torch.equal(added[:, without_heart], torch.zeros_like(added[:, without_heart]))
    # Diffuse, not radial: one bright chest-wall line spreads its haze over neighbors.
    single = torch.zeros_like(signal)
    single[row, 10] = 1
    spread = context.tail(single, 0.1)[radial > 0.04].abs().square().sum(0)
    assert context.metadata["angular_sigma_lines"] == 8.0
    assert float(spread[15]) > 0.1 * float(spread[10])
    # Echoes deeper than the pericardial entry (cavity) do not seed the haze.
    deep = torch.zeros_like(signal)
    deep[int((radial - 0.06).abs().argmin()), 10] = 1
    assert torch.equal(context.tail(deep, 0.1), torch.zeros_like(deep))
    # The chest-wall instance is weaker than the lung instance at equal input.
    engine = SimpleNamespace(protocol=p, pixels=pixels.reshape(-1, 3))
    result, metadata = apply(signal, engine, ChestWall())
    torch.testing.assert_close(result, signal + added)
    assert (
        metadata["version"] == "chest_wall_iq_haze_v2_no_bone_seed" and metadata["strength"] == 0.1
    )


def test_polar_noise_is_seeded_level_scaled_and_enters_before_depth_gain(monkeypatch):
    p = small_protocol(depth_gain="geometric", tgc_db_per_cm=-1.5, noise_floor_db=-60.0)
    engine = USEngine(p, "cpu")
    monkeypatch.setattr(noise.depth_gain, "tissue_reference_intensity", lambda _: 4.0)
    sigma = noise.polar_sigma(engine, p.noise_floor_db)
    assert sigma == pytest.approx(2e-3)
    first = noise.polar(engine, noise.frame_generator(7, 3, "cpu"), sigma)
    again = noise.polar(engine, noise.frame_generator(7, 3, "cpu"), sigma)
    other = noise.polar(engine, noise.frame_generator(7, 4, "cpu"), sigma)
    assert torch.equal(first, again) and not torch.equal(first, other)
    assert torch.equal(
        noise.polar(engine, noise.frame_generator(7, 3, "cpu"), 0.0), torch.zeros_like(first)
    )
    draws = [noise.polar(engine, noise.frame_generator(1, k, "cpu"), 1.0) for k in range(40)]
    many = torch.stack(draws)
    power = many.abs().square().mean((0, 2))
    assert float(power.mean()) == pytest.approx(1.0, rel=0.03)  # unit variance, flat before gain
    assert float(power[-20:].mean() / power[:20].mean()) == pytest.approx(1.0, rel=0.1)
    # Added on the IQ grid, the noise passes depth gain and TGC like echoes.
    shown = torch.stack([engine.envelope(x).square() for x in many]).mean((0, 2))
    gain = (engine.polar_depth[:, 0] / 0.05).square() * 10 ** (-1.5 * engine.polar_depth[:, 0] * 5)
    torch.testing.assert_close(shown / gain.square(), power, rtol=1e-4, atol=1e-6)
    assert float(shown[-10:].mean()) > 10 * float(shown[:10].mean())


def test_post_gain_noise_floor_is_flat_on_the_display_and_meets_the_thermal_floor_at_5cm(
    monkeypatch,
):
    p = small_protocol(
        depth_gain="geometric",
        tgc_db_per_cm=-1.5,
        noise_floor_db=-60.0,
        noise_floor_post_gain_db=-60.0,
    )
    engine = USEngine(p, "cpu")
    monkeypatch.setattr(noise.depth_gain, "tissue_reference_intensity", lambda _: 4.0)
    column = noise.polar_post_gain_sigma(engine, p.noise_floor_post_gain_db)
    assert column.shape == (p.samples_axial, 1)
    row = int((engine.polar_depth[:, 0] - 0.05).abs().argmin())
    # Equal levels: equal amplitude at the 5 cm reference, 1 / gain(r) elsewhere.
    assert float(column[row, 0]) == pytest.approx(noise.polar_sigma(engine, -60.0), rel=1e-5)
    gain = (engine.polar_depth[:, 0] / 0.05).square() * 10 ** (-1.5 * engine.polar_depth[:, 0] * 5)
    torch.testing.assert_close(column[:, 0] * gain / gain[row], torch.full_like(gain, 2e-3))
    draws = [
        noise.polar(engine, noise.frame_generator(1, k, "cpu"), column / column[row])
        for k in range(40)
    ]
    shown = torch.stack([engine.envelope(x).square() for x in draws]).mean((0, 2))
    assert float(shown[-10:].mean() / shown[:10].mean()) == pytest.approx(1.0, rel=0.1)
    # Off by default, outside the earlier identities and the calibration keys.
    base = small_protocol()
    assert base.noise_floor_post_gain_db is None
    assert "noise_floor_post_gain_db" not in base.to_dict().get("receive", {})
    assert p.to_dict()["receive"]["noise_floor_post_gain_db"] == -60.0
    assert scanner_signature(p) == scanner_signature(base)


@pytest.mark.parametrize(("window", "factor"), [("hanning", 2.0), ("rectangular", 1.207)])
def test_polar_noise_lateral_kernel_is_the_one_way_receive_beam(window, factor):
    # Full 9.6 mm aperture beyond 14.4 mm (f-number 1.5), growing with depth before it.
    p = small_protocol(lines=128, samples_axial=64, near_m=0.004, depth_m=0.06)
    p = replace(p, receive_apodization=window)
    pitch = math.radians(p.sector_angle_deg) / (p.lines - 1)
    nu = torch.fft.fftfreq(2 * p.lines, pitch, dtype=torch.float64)
    transfer = noise.receive_transfer(p, "cpu", 2 * p.lines).double()
    theta = torch.linspace(0, 0.2, 4001, dtype=torch.float64)
    beam = (transfer[:, None] * torch.exp(2j * math.pi * nu * theta[:, None])).sum(-1).abs()
    fwhm = 2 * theta[(beam < 0.5 * beam[:, :1]).double().argmax(1)]
    radius = torch.linspace(p.near_m, p.depth_m, p.samples_axial, dtype=torch.float64)
    aperture = torch.minimum(radius / p.receive_f_number, torch.tensor(p.elements * p.pitch_m))
    expected = factor * p.speed_of_sound_m_s / p.receive_frequency_hz / aperture
    rows = radius > 0.01  # the aperture spans enough line-frequency bins
    torch.testing.assert_close(fwhm[rows], expected[rows], rtol=0.03, atol=0)
    torch.testing.assert_close(transfer.square().mean(1), torch.ones(p.samples_axial).double())


def test_polar_noise_is_independent_between_frames():
    p = small_protocol(noise_floor_db=-60.0)
    engine = SimpleNamespace(protocol=p, device="cpu")
    a, b = (noise.polar(engine, noise.frame_generator(3, k, "cpu"), 1.0) for k in (5, 6))
    assert float((a * b.conj()).mean().abs()) < 0.05
    assert float(a.abs().square().mean()) == pytest.approx(1.0, rel=0.1)


def test_scene_effects_leave_phantom_and_point_calibration_identities_unchanged():
    p, _, _ = fixture()
    effects = replace(p, chest_wall_haze_strength=0.1, noise_floor_db=-62.0)
    assert scanner_signature(effects) == scanner_signature(p)
    key = depth_gain.calibration_key
    assert key(SimpleNamespace(protocol=effects, device="cpu")) == key(
        SimpleNamespace(protocol=p, device="cpu")
    )
    assert "noise_floor_db" not in p.to_dict().get("receive", {})


def test_chest_wall_haze_is_not_seeded_by_bone_echoes():
    p = replace(fixture()[0], chest_wall_haze_strength=0.1, lung_clutter_strength=0.0)
    radial = torch.linspace(p.near_m, p.depth_m, p.samples_axial)
    pixels = torch.zeros(p.samples_axial, p.lines, 3)
    pixels[..., 2] = radial[:, None]
    pixels[..., 0] = torch.linspace(-0.02, 0.02, p.lines)[None]

    class Ribs:
        def __init__(self):
            self.role_by_id = dict(enumerate(("muscle", "pericardial_surface", "blood"), 1))
            self.role_by_id[4] = "bone_cortex"

        def part_ids(self, q):
            z, x = q[:, 2], q[:, 0]
            ids = torch.where(z < 0.03, 1, torch.where(z < 0.032, 2, 3))
            rib = (z > 0.018) & (z < 0.021) & (x > 0)  # a rib on the right half of the rays
            return torch.where(rib, 4, ids)

    context = build(p, Ribs(), pixels.reshape(-1, 3), gate=CHEST_WALL)
    assert context.metadata["exclude_roles"] == list(CHEST_WALL.exclude_roles)
    rib_row = int((radial - 0.0195).abs().argmin())
    muscle_row = int((radial - 0.01).abs().argmin())
    for line, seeds in ((14, False), (4, True)):  # a rib line seeds nothing, a free line does
        signal = torch.zeros(p.samples_axial, p.lines, dtype=torch.complex64)
        signal[rib_row, line] = 1
        assert bool(context.tail(signal, 0.1).abs().max() > 0) is seeds
    signal = torch.zeros(p.samples_axial, p.lines, dtype=torch.complex64)
    signal[muscle_row, 14] = 1  # soft tissue above the rib on a rib line still seeds
    assert float(context.tail(signal, 0.1).abs().max()) > 0
