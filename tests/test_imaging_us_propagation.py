"""Mechanism controls for optional US delays, causal echoes and solid exclusion."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from imaging_support import devices
from test_imaging_us import small_protocol

from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.propagation import (
    DelayScreen,
    USAberration,
    USReverberation,
    reverberate,
)
from cardioforger.imaging.us.protocol import USProtocol
from cardioforger.imaging.us.renderer import exclude_solid_blood


@pytest.mark.parametrize("device", devices())
def test_disabled_rf_and_protocol_identity(device):
    p = small_protocol(transmits=1)
    old_dict = p.to_dict()
    assert "aberration" not in old_dict and "reverberation" not in old_dict
    off = replace(p, aberration=USAberration(), reverberation=USReverberation())
    assert off.identity() == p.identity()
    q = torch.tensor([[0.001, 0, 0.05]], device=device)
    a = torch.ones(1, device=device)
    first = USEngine(p, device, deposit="torch").simulate_transmit(0, q, a)
    second = USEngine(off, device, deposit="torch").simulate_transmit(0, q, a)
    assert torch.equal(first, second)
    assert reverberate(first, USReverberation(), p.sampling_rate_hz) is first


def test_protocol_roundtrip_and_validation():
    p = small_protocol(
        aberration=USAberration(delay_rms_s=60e-9, seed=13),
        reverberation=USReverberation(strength=0.2, harmonic_ratio=0.7),
    )
    assert USProtocol.from_dict(p.to_dict()).identity() == p.identity()
    for factory, kwargs in (
        (USAberration, {"delay_rms_s": -1}),
        (USAberration, {"delay_rms_s": 1e-6}),
        (USAberration, {"seed": True}),
        (USAberration, {"correlation_m": 0}),
        (USReverberation, {"strength": 1.1}),
        (USReverberation, {"decay": -0.1}),
        (USReverberation, {"echoes": 9}),
        (USReverberation, {"echoes": True}),
        (USReverberation, {"delay_s": float("nan")}),
        (USReverberation, {"harmonic_ratio": 1.1}),
    ):
        with pytest.raises(ValueError):
            factory(**kwargs)
    with pytest.raises(ValueError, match="precede"):
        replace(p, aberration=USAberration(delay_rms_s=30e-9, screen_depth_m=p.near_m))
    with pytest.raises(ValueError, match="one channel sample"):
        replace(p, reverberation=USReverberation(strength=0.3, delay_s=1e-12))
    invalid = p.to_dict()
    invalid["aberration"]["imaginary_knob"] = 1
    with pytest.raises(ValueError):
        USProtocol.from_dict(invalid)


@pytest.mark.parametrize("device", devices())
def test_screen_ray_geometry_consistency_and_bound(device):
    config = USAberration(delay_rms_s=90e-9, seed=17)
    screen = DelayScreen(config, device)
    points = torch.tensor([[0.004, 0, 0.04], [0.008, 0, 0.08]], device=device)
    centre = torch.zeros(1, device=device)
    delay = screen.delay(points, centre)
    # Same screen crossing on the same ray, even as a target moves along that ray.
    assert torch.equal(delay[0], delay[1])
    # The center receive ray equals the chief transmit ray: the two-way delay is twice it.
    elements = torch.tensor([-0.01, 0, 0.01], device=device)
    receive = screen.delay(points, elements)
    assert torch.equal(receive[:, 1:2], delay)
    assert not torch.equal(receive[:, 0], receive[:, 2])
    assert torch.equal(
        screen.delay(points, centre), DelayScreen(config, device).delay(points, centre)
    )
    assert not torch.equal(
        delay, DelayScreen(replace(config, seed=18), device).delay(points, centre)
    )
    x = torch.linspace(-0.1, 0.1, 10001, device=device)
    values = screen.at(x)
    assert values.abs().max() <= 3 * config.delay_rms_s
    assert (values[1:] - values[:-1]).square().mean() < values.square().mean() / 100
    before = torch.tensor([[0.01, 0, config.screen_depth_m / 2]], device=device)
    assert torch.count_nonzero(screen.delay(before, elements)) == 0


@pytest.mark.parametrize("device", devices())
def test_reverberation_causality_energy_and_harmonic_prior(device):
    impulse = torch.zeros(2, 64, device=device)
    impulse[:, 7] = 2
    config = USReverberation(strength=0.4, delay_s=3e-6, decay=0.5, echoes=3, harmonic_ratio=0.25)
    result = reverberate(impulse, config, 1e6)
    expected = impulse.clone()
    expected[:, 10], expected[:, 13], expected[:, 16] = 0.4, 0.2, 0.1
    torch.testing.assert_close(result, expected, atol=0, rtol=0)
    assert torch.equal(impulse[:, 7], torch.full((2,), 2.0, device=device))
    assert torch.count_nonzero(result[:, :7]) == 0
    harmonic = reverberate(impulse, config, 1e6, harmonic=2)
    torch.testing.assert_close(harmonic - impulse, (result - impulse) * 0.25)
    random = torch.randn(3, 128, device=device, generator=torch.Generator(device).manual_seed(7))
    output = reverberate(random, config, 1e6)
    assert output.square().sum() <= (1 + config.strength) ** 2 * random.square().sum()
    last = torch.zeros_like(impulse)
    last[:, -1] = 1
    assert torch.equal(last, reverberate(last, config, 1e6))  # no circular wrap
    assert torch.count_nonzero(reverberate(torch.zeros_like(impulse), config, 1e6)) == 0


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("imaging", ["fundamental", "tissue_harmonic"])
def test_effects_change_channel_signal_and_empty_scene_stays_zero(device, imaging):
    p = small_protocol(transmits=1, imaging=imaging, sampling_rate_hz=40e6)
    q = torch.tensor([[-0.003, 0, 0.04], [0.002, 0, 0.06]], device=device)
    a = torch.tensor([1.0, -0.7], device=device)
    base = USEngine(p, device, deposit="torch").simulate_transmit(0, q, a)
    for config in (
        replace(p, aberration=USAberration(delay_rms_s=90e-9)),
        replace(p, reverberation=USReverberation(strength=0.4)),
    ):
        engine = USEngine(config, device, deposit="torch")
        result = engine.simulate_transmit(0, q, a)
        assert torch.isfinite(result).all() and not torch.equal(result, base)
        assert torch.count_nonzero(engine.simulate_transmit(0, q, a * 0)) == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("imaging", ["fundamental", "tissue_harmonic"])
@pytest.mark.parametrize("attenuation", ["centre_frequency", "power_law"])
def test_fused_propagation_matches_torch(imaging, attenuation):
    p = small_protocol(
        transmits=1,
        imaging=imaging,
        sampling_rate_hz=40e6,
        attenuation_model=attenuation,
        aberration=USAberration(delay_rms_s=60e-9, seed=19),
        reverberation=USReverberation(strength=0.3),
    )
    q = torch.rand((129, 3), device="cuda:0", generator=torch.Generator("cuda:0").manual_seed(13))
    q = (q - 0.5) * 0.02
    q[:, 2] += 0.05
    a = torch.linspace(-1, 1, len(q), device=q.device)
    reference = USEngine(p, "cuda:0", deposit="torch").simulate_transmit(0, q, a)
    result = USEngine(p, "cuda:0", deposit="fused").simulate_transmit(0, q, a)
    # The opt-in float64 arrival accumulation must meet the initial strict
    # pointwise criterion as well as the original engine's global RF bound.
    torch.testing.assert_close(result, reference, atol=3e-6 * reference.abs().max(), rtol=1e-3)
    assert (result - reference).abs().max() <= 1e-4 * reference.abs().max()
    assert (result - reference).norm() / reference.norm() < 1e-4


@pytest.mark.parametrize("device", devices())
def test_solid_exclusion_only_blood_moving_frame_and_disabled_identity(device):
    amplitude = torch.tensor([7.0, 3.0, 5.0, 11.0], device=device)
    blood = torch.tensor([[0.01, 0, 0], [0.04, 0, 0]], device=device)
    scene = SimpleNamespace(has_solid_occupancy=True)
    scene.solid_occupancy = lambda points, frame: points[:, 0] <= frame.time_s
    result, count = exclude_solid_blood(amplitude, blood, 1, scene, SimpleNamespace(time_s=0.02))
    assert result.tolist() == [7, 0, 5, 11] and count.item() == 1
    assert amplitude.tolist() == [7, 3, 5, 11]
    result2, count2 = exclude_solid_blood(amplitude, blood, 1, scene, SimpleNamespace(time_s=0.05))
    assert result2.tolist() == [7, 0, 0, 11] and count2.item() == 2
    assert exclude_solid_blood(amplitude, blood, 1, None, None)[0] is amplitude
    scene.has_solid_occupancy = False
    assert exclude_solid_blood(amplitude, blood, 1, scene, None)[0] is amplitude


@pytest.mark.parametrize("device", devices())
def test_two_way_phase_delay_sign_and_unchanged_geometric_loss(device):
    """A constant known one-way delay moves the channel centroid twice that amount.

    Cubic interpolation preserves zeroth/first impulse moments; attenuation must use
    geometric path, not the equivalent delay length through the phase screen.
    """
    p = small_protocol(elements=1, transmits=1, scheme="plane_wave", transmit_span_deg=0)
    engine = USEngine(p, device, deposit="torch")
    q = torch.tensor([[0, 0, 0.04]], device=device)
    a = torch.ones(1, device=device)
    before = engine._deposit_torch(0, q, a)
    delay_s = 0.75 / p.sampling_rate_hz
    engine.delay_screen = SimpleNamespace(
        delay=lambda points, elements: points.new_full((len(points), len(elements)), delay_s)
    )
    after = engine._deposit_torch(0, q, a)
    sample = torch.arange(len(before), device=device)
    centroid_before = (sample * before).sum() / before.sum()
    centroid_after = (sample * after).sum() / after.sum()
    torch.testing.assert_close(
        centroid_after - centroid_before, after.new_tensor(1.5), atol=2e-4, rtol=0
    )
    torch.testing.assert_close(after.sum(), before.sum(), atol=1e-7, rtol=0)


@pytest.mark.parametrize("device", devices())
def test_consumer_matches_moving_solid_scene(device):
    import numpy as np
    from imaging_support import CavityShellLayer, make_frame
    from test_imaging_texture import hollow

    from cardioforger.imaging.scene.layer import Scene

    parts, vertices = hollow(device)
    scene = Scene([CavityShellLayer(parts, vertices)])
    # Avoid equidistant cube faces, where the painter's nearest-triangle material
    # frame is not unique. A fixed non-grid cloud exercises the consumer contract.
    points = (
        0.031
        + 0.018
        * torch.rand((512, 3), dtype=torch.float64, generator=torch.Generator().manual_seed(19))
    ).to(device)
    frame = make_frame(vertices, 0)
    mask = scene.solid_occupancy(points, frame)
    assert mask.any() and (~mask).any()
    amplitude = torch.ones(len(points) + 2, device=device)
    output, count = exclude_solid_blood(amplitude, points, 1, scene, frame)
    assert torch.count_nonzero(output[1:-1][mask]) == 0
    assert torch.equal(output[1:-1][~mask], amplitude[1:-1][~mask])
    assert output[0] == 1 and output[-1] == 1 and count == mask.sum()
    shift = np.array([0.08, -0.025, 0.011])
    moved = make_frame(vertices + shift, 0.1)
    moved_output, moved_count = exclude_solid_blood(
        amplitude, points + torch.tensor(shift, device=device), 1, scene, moved
    )
    assert torch.equal(output, moved_output) and count == moved_count


@pytest.mark.parametrize("device", devices())
def test_renderer_applies_current_mask_before_channel_deposition(device, monkeypatch):
    from imaging_support import make_frame
    from test_imaging_us import roles_and_materials, us_mesh, us_parts

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.us.protocol import USProbe
    from cardioforger.imaging.us.renderer import USRenderer

    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    protocol = small_protocol(
        elements=8,
        transmits=1,
        frames=2,
        scatterers_per_mm3=0.01,
        blood_scatterers_per_mm3=0.01,
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
    )
    protocol = replace(protocol, surfaces=replace(protocol.surfaces, enabled=False))
    frames = [make_frame(positions, t) for t in (0, 0.004, 0.008)]
    renderer = USRenderer(seed=13, deposit="torch")
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), protocol, device, frames[0])
    prepared.imaging_scene = SimpleNamespace(
        has_solid_occupancy=True,
        layers=[],
        metadata=lambda: {},
        solid_occupancy=lambda points, frame: torch.full(
            (len(points),), frame.time_s == 0, dtype=torch.bool, device=points.device
        ),
    )
    tissue_count = prepared.scene["tissue"].count
    blood_count = prepared.scene["blood"].count
    assert blood_count > 0
    seen = []
    original = prepared.engine.simulate_transmit

    def capture(tx, points, amplitude):
        seen.append(amplitude[tissue_count : tissue_count + blood_count].clone())
        return original(tx, points, amplitude)

    monkeypatch.setattr(prepared.engine, "simulate_transmit", capture)
    result = renderer.render(prepared, frames)
    assert len(seen) == 2 and torch.count_nonzero(seen[0]) == 0
    assert torch.equal(seen[1], prepared.scene["blood"].amplitude)
    exclusion = result.metadata()["scatterers"]["solid_exclusion"]
    assert exclusion["excluded_blood_per_transmit"] == [blood_count, 0]
