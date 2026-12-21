"""Scene ownership cannot recalibrate an otherwise unchanged uniform phantom."""

from dataclasses import replace
from types import SimpleNamespace as NS

import torch
from test_imaging_us import small_protocol

from cardioforger.imaging.us import depth_gain, noise


def test_scene_ownership_is_canonicalized_and_default_key_is_preserved():
    original = small_protocol()
    old_key = (original.identity(), "cpu")
    candidate = replace(original, scene_material_ownership="replace_surround")
    assert original.identity() != candidate.identity()
    assert depth_gain.calibration_key(NS(protocol=original, device="cpu")) == old_key
    assert depth_gain.calibration_key(NS(protocol=candidate, device="cpu")) == old_key
    for change in [
        dict(center_frequency_hz=original.center_frequency_hz * 1.1),
        dict(attenuation_db_cm_mhz=0.7),
        dict(receive_low_frequency_rolloff_hz=1e6),
        dict(scene_fibre_anisotropy=not original.scene_fibre_anisotropy),
    ]:
        changed = replace(candidate, **change)
        assert depth_gain.calibration_key(NS(protocol=changed, device="cpu")) != old_key
        assert depth_gain.calibration_key(NS(protocol=changed, device="cpu")) == (
            replace(changed, scene_material_ownership="legacy").identity(),
            "cpu",
        )
    assert depth_gain.calibration_key(NS(protocol=candidate, device="cuda:0")) == (
        original.identity(),
        "cuda:0",
    )


def test_depth_and_noise_calibration_reuse_same_objects_across_source_flags(monkeypatch, tmp_path):
    monkeypatch.setenv("CARDIAC_US_DEPTH_GAIN_CACHE_DIRECTORY", str(tmp_path))
    monkeypatch.setattr(depth_gain, "_CACHE", {})
    monkeypatch.setattr(noise, "_CACHE", {})
    monkeypatch.setattr(noise, "CALIBRATION_FRAMES", 1)
    calls = []

    def calibrate(engine):
        calls.append(depth_gain.calibration_key(engine))
        return (
            torch.full((engine.protocol.samples_axial,), float(len(calls))),
            {"call": len(calls)},
            7.0,
        )

    monkeypatch.setattr(depth_gain, "_calibrate", calibrate)

    class Engine:
        def __init__(self, protocol):
            self.protocol, self.device, self.scheme = protocol, "cpu", NS(count=1)
            self.draws = 0

        def receive_noise(self, generator):
            self.draws += 1
            return torch.ones(
                (self.protocol.samples_axial, self.protocol.lines), dtype=torch.complex64
            )

        def beamform(self, tx, rf):
            return rf

        def envelope(self, polar, *, tgc):
            assert tgc is False
            return polar.abs()

    p = small_protocol(samples_axial=8, lines=3)
    reference = Engine(p)
    candidate = Engine(
        replace(p, scene_material_ownership="replace_surround", myocardial_backscatter_power=3.9)
    )
    old_gain, old_info = depth_gain.phantom_depth_gain(reference)
    old_noise = noise.calibration(reference)
    new_gain, new_info = depth_gain.phantom_depth_gain(candidate)
    new_noise = noise.calibration(candidate)
    assert new_gain is old_gain and new_info is old_info
    assert new_noise is old_noise
    assert noise.channel_sigma(candidate, -85) == noise.channel_sigma(reference, -85)
    assert len(calls) == 1 and reference.draws == 1 and candidate.draws == 0
    # A real receiver change still performs both calibrations independently.
    changed = Engine(replace(candidate.protocol, receive_low_frequency_rolloff_hz=1e6))
    assert depth_gain.phantom_depth_gain(changed)[0] is not old_gain
    assert noise.calibration(changed) is not old_noise
    assert len(calls) == 2 and changed.draws == 1


def test_world_probe_pose_and_display_reference_do_not_recalibrate_uniform_phantom():
    from cardioforger.imaging.us.protocol import USProbe

    p = small_protocol()
    key = depth_gain.calibration_key(NS(protocol=p, device="cpu"))
    for origin in [(0.0, 0.0, 0.0), (0.1, 0.2, 0.3)]:
        pose = USProbe(origin, (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
        changed = replace(p, probe=pose, exposure_reference=0.08)
        assert changed.identity() != p.identity()
        assert depth_gain.calibration_key(NS(protocol=changed, device="cpu")) == key


def test_display_and_surface_controls_share_the_uniform_volume_phantom():
    p = small_protocol()
    changed = replace(
        p,
        gain_db=4.0,
        dynamic_range_db=85.0,
        tgc_db_per_cm=-1.5,
        coupling_strength=0.5,
        chest_muscle_texture=0.5,
        realism=replace(p.realism, pressure_boundary=0.5, pericardial_outer_layer=0.5),
    )
    assert p.identity() != changed.identity()
    assert depth_gain.calibration_key(NS(protocol=changed, device="cpu")) == (
        depth_gain.calibration_key(NS(protocol=p, device="cpu"))
    )
    # Temporal channel echoes act on the phantom signal as well as the scene.
    echoed = replace(changed, reverberation=replace(changed.reverberation, strength=0.2))
    assert depth_gain.calibration_key(NS(protocol=echoed, device="cpu")) != (
        depth_gain.calibration_key(NS(protocol=p, device="cpu"))
    )


def test_provisional_engine_can_defer_phantom_until_record_is_selected(monkeypatch):
    from cardioforger.imaging.us.engine import USEngine

    calls = []

    def calibrate(engine):
        calls.append(engine.samples)
        return torch.ones(engine.protocol.samples_axial), {"samples": engine.samples}

    monkeypatch.setattr(depth_gain, "phantom_depth_gain", calibrate)
    protocol = small_protocol(depth_gain="phantom")
    provisional = USEngine(protocol, "cpu", defer_depth_gain=True)
    assert calls == []
    selected = USEngine(
        protocol,
        "cpu",
        minimum_record_duration_s=2 * provisional.samples / protocol.sampling_rate_hz,
    )
    assert calls == [selected.samples]
    assert selected.samples == 2 * provisional.samples
    assert selected.depth_gain_info["samples"] == selected.samples
    assert torch.equal(selected.depth_gain, torch.ones(protocol.samples_axial))
    assert calls == [selected.samples]
