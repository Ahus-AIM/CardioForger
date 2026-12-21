"""Material-specific channel color; independent flat path and source-role controls."""

from dataclasses import replace
from types import SimpleNamespace as NS

import numpy as np
import pytest
import torch
from imaging_support import devices
from test_imaging_us import small_protocol

from cardioforger.imaging.us import depth_gain, noise
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.myocardial_spectrum import source_mask
from cardioforger.imaging.us.protocol import USProtocol


def test_protocol_default_identity_and_enabled_roundtrip():
    p = small_protocol()
    values = p.to_dict()
    values.setdefault("scattering", {})["myocardial_backscatter_power"] = 0
    assert USProtocol.from_dict(values).identity() == p.identity()
    assert "myocardial_backscatter_power" not in p.to_dict().get("scattering", {})
    enabled = replace(p, myocardial_backscatter_power=3.9)
    assert USProtocol.from_dict(enabled.to_dict()).identity() == enabled.identity() != p.identity()


@pytest.mark.parametrize("value", [-1, float("nan"), float("inf"), True, "3.9"])
def test_invalid_power_rejected(value):
    with pytest.raises(ValueError, match="myocardial_backscatter_power"):
        replace(small_protocol(), myocardial_backscatter_power=value)


def test_harmonic_spectral_combination_preserves_material_power():
    p = replace(small_protocol(), myocardial_backscatter_power=3.9)
    harmonic = replace(p, imaging="tissue_harmonic")
    assert harmonic.myocardial_backscatter_power == 3.9
    assert harmonic.receive_frequency_hz == 2 * p.center_frequency_hz
    assert USProtocol.from_dict(harmonic.to_dict()).identity() == harmonic.identity()


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("attenuation", ["centre_frequency", "power_law"])
@pytest.mark.parametrize("support", ["reference", "full"])
@pytest.mark.parametrize("imaging", ["fundamental", "tissue_harmonic"])
def test_colour_matches_independent_channel_fft_and_flat_bypass(
    device, attenuation, support, imaging
):
    p = small_protocol(
        elements=8,
        transmits=1,
        lines=3,
        samples_axial=16,
        attenuation_model=attenuation,
        spectrum_support=support,
        imaging=imaging,
    )
    ref = USEngine(p, device, deposit="auto")
    enabled = USEngine(replace(p, myocardial_backscatter_power=3.9), device, deposit="auto")
    points = torch.tensor([[0.0, 0.0, 0.03], [0.001, 0.0, 0.045], [-0.002, 0.0, 0.06]])
    points = points.to(device)
    amplitude = torch.tensor([1.0, -0.7, 0.4], device=device)
    mask = torch.tensor([True, False, True], device=device)
    baseline = ref.simulate_transmit(0, points, amplitude)
    # Ungrouped calibration and zero-power execution retain the exact original RF.
    assert torch.equal(enabled.simulate_transmit(0, points, amplitude), baseline)
    assert torch.equal(ref.simulate_transmit(0, points, amplitude, myocardial_mask=mask), baseline)
    assert torch.equal(
        enabled.simulate_transmit(0, points, amplitude, myocardial_mask=torch.zeros_like(mask)),
        baseline,
    )
    myocardial = ref.simulate_transmit(0, points[mask], amplitude[mask]).cpu().numpy()
    frequency = np.fft.fftfreq(ref.samples, 1 / p.sampling_rate_hz)
    positive = np.arange(ref.samples) <= ref.samples // 2
    H = np.zeros(ref.samples)
    H[positive] = (abs(frequency[positive]) / p.center_frequency_hz) ** 1.95
    expected = baseline.cpu().numpy() + np.fft.ifft(np.fft.fft(myocardial) * H) - myocardial
    actual = enabled.simulate_transmit(0, points, amplitude, myocardial_mask=mask).cpu().numpy()
    assert np.linalg.norm(actual - expected) / np.linalg.norm(expected) < 1e-5
    assert H[0] == 0 and H[round(p.center_frequency_hz * ref.samples / p.sampling_rate_hz)] == 1
    assert np.isfinite(actual).all()


@pytest.mark.parametrize("mask", [torch.ones(3), torch.ones(2, dtype=torch.bool), [True] * 3])
def test_mask_layout_rejected(mask):
    p = small_protocol(
        myocardial_backscatter_power=3.9, elements=8, transmits=1, lines=3, samples_axial=16
    )
    e = USEngine(p, "cpu", deposit="torch")
    with pytest.raises(ValueError, match="Myocardial mask"):
        e.simulate_transmit(0, torch.zeros(3, 3), torch.ones(3), myocardial_mask=mask)


def test_mask_uses_material_roles_and_kept_rows_without_texture():
    assignment = {
        "30": NS(role="fat"),
        "31": NS(role="myocardium"),
        "32": NS(role="myocardium"),
        "scene:trabeculae": NS(role="myocardium"),
    }
    state = dict(
        tissue=NS(element=torch.tensor([1, 0, 2])),
        blood=NS(count=2),
        layer_clouds=[
            (NS(part_id=torch.tensor([2501, 2001, 2501])), torch.tensor([2, 1]), torch.ones(2))
        ],
        surfaces=NS(count=3),
        amplitude=torch.ones(10),
    )
    prepared = NS(
        scene=state,
        device="cpu",
        materials=NS(assignment=NS(parts=assignment)),
        parts=NS(labels=torch.tensor([30, 31, 32])),
        imaging_scene=NS(material_role_overrides={32: "connective"}),
    )
    assert source_mask(prepared).tolist() == [
        True,
        False,
        False,
        False,
        False,
        True,
        False,
        False,
        False,
        False,
    ]
    state["amplitude"] = torch.ones(9)
    with pytest.raises(ValueError, match="row order"):
        source_mask(prepared)


def test_source_flag_reuses_exact_phantom_and_noise_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(depth_gain, "_CACHE", {})
    monkeypatch.setattr(noise, "_CACHE", {})
    # An empty on-disk calibration cache: this test counts in-process calibrations, and a
    # pinned file from an earlier run on this machine would otherwise be served instead.
    monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", str(tmp_path))
    p = small_protocol()
    a = NS(protocol=p, device="cpu")
    b = NS(
        protocol=replace(
            p, myocardial_backscatter_power=3.9, scene_material_ownership="replace_surround"
        ),
        device="cpu",
    )
    assert depth_gain.calibration_key(a) == depth_gain.calibration_key(b) == (p.identity(), "cpu")
    calls = []
    monkeypatch.setattr(
        depth_gain,
        "_calibrate",
        lambda engine: calls.append(engine) or (torch.ones(p.samples_axial), {"same": True}, 7.0),
    )
    first = depth_gain.phantom_depth_gain(a)
    second = depth_gain.phantom_depth_gain(b)
    assert first[0] is second[0] and first[1] is second[1] and calls == [a]
    # Actual support changes still have an independent calibration identity.
    changed = NS(protocol=replace(b.protocol, spectrum_support="full"), device="cpu")
    assert depth_gain.calibration_key(changed) != depth_gain.calibration_key(a)


def test_moving_renderer_passes_stable_material_mask_without_changing_clocks():
    from imaging_support import make_frame
    from test_imaging_us import us_mesh
    from test_imaging_us_motion import protocol, render_frames

    positions = us_mesh()[0]
    frames = [
        make_frame(positions + np.array([0.0, 0.0, 0.01 * t]), t) for t in [0.0, 0.004, 0.008]
    ]
    p = protocol(motion_sampling="linear_saved_state", spectrum_support="full")
    seen = []

    def capture(prepared):
        expected = prepared.scene["myocardial_mask"].clone()
        original = prepared.engine.simulate_transmit

        def transmit(tx, points, amplitude, **kwargs):
            if "myocardial_mask" in kwargs:
                mask = kwargs["myocardial_mask"]
                assert len(mask) == len(amplitude) == len(points)
                assert torch.equal(mask, expected)
                assert bool(mask[: prepared.scene["tissue"].count].all())
                assert not bool(mask[prepared.scene["tissue"].count :].any())
                seen.append(tx)
            return original(tx, points, amplitude, **kwargs)

        prepared.engine.simulate_transmit = transmit

    reference = render_frames(p, frames)
    candidate = render_frames(replace(p, myocardial_backscatter_power=3.9), frames, mutate=capture)
    assert seen == list(range(p.transmits))
    np.testing.assert_array_equal(candidate.transmit_times_s, reference.transmit_times_s)
    np.testing.assert_array_equal(candidate.frame_index, reference.frame_index)
    assert bool(torch.isfinite(candidate.envelope).all())
    assert candidate.metadata()["scatterers"]["myocardial_spectrum"]["BSC_power"] == 3.9
