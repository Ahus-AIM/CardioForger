"""Persistent vessel-blood sources in the prepared anatomy and their US amplitudes."""

from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from anatomy_model_support import model_fixture, scene_spec

from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.scene.layer import LayerScatterers
from cardioforger.imaging.us import fast
from cardioforger.imaging.us.renderer import USRenderer, _require_monotonic_blood

BLOOD = 2830


def blood_layer(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    ids = layer._ids.clone()
    ids[3:7, 3:7, 3:7] = BLOOD  # 64 one-millimetre voxels of non-heart vessel blood
    layer._ids = ids
    return layer


def test_vessel_blood_count_follows_declared_density_and_volume(tmp_path, monkeypatch):
    layer = blood_layer(tmp_path, monkeypatch)
    assert not layer._heart[3:7, 3:7, 3:7].any()
    for density, low, high in ((1.0, 64, 64), (3.0, 192, 192), (2.5, 128, 192)):
        cloud = layer.scatterers(1e-3, 5, blood_density_per_mm3=density)
        meta = cloud.sampling_metadata
        assert meta["occupied_reference_voxels"] == 64
        assert meta["reference_volume_mm3"] == pytest.approx(64.0, rel=1e-9)
        added = len(cloud.part_id) - cloud.additional_source_start
        assert added == meta["active_sources"] and low <= added <= high
        assert meta["counts_by_part_id"][str(BLOOD)] == added
        # Expected count within 4 binomial standard deviations of density * volume.
        assert abs(added - density * 64) <= 4 * np.sqrt(64 * 0.25) + 1e-9
        assert layer.metadata()["vessel_blood_sampling"] is meta
        # Every added point sits in vessel blood, never in the native heart.
        points = cloud.move(None)[cloud.additional_source_start :]
        assert (layer._query(points, strict=False) == BLOOD).all()
        assert not layer._query(points, heart=True, strict=False).any()


def test_pre_existing_sources_keep_their_order_positions_and_identities(tmp_path, monkeypatch):
    layer = blood_layer(tmp_path, monkeypatch)
    plain = layer.scatterers(0.05, 5)
    assert "vessel_blood_sampling" not in layer.metadata()  # earlier metadata unchanged
    first = layer.scatterers(0.05, 5, blood_density_per_mm3=2.0)
    again = layer.scatterers(0.05, 5, blood_density_per_mm3=2.0)
    split = first.additional_source_start
    assert split == len(plain.part_id)
    assert torch.equal(first.part_id[:split], plain.part_id)
    torch.testing.assert_close(first.move(None)[:split], plain.move(None))
    torch.testing.assert_close(again.move(None), first.move(None))
    old_blood = plain.part_id == BLOOD
    assert old_blood.any()
    scale = first.amplitude_scale
    assert (scale[:split][old_blood] == 0).all() and (scale[:split][~old_blood] == 1).all()
    expected = np.sqrt(plain.effective_density_per_mm3 / 2.0)
    torch.testing.assert_close(scale[split:], torch.full_like(scale[split:], expected))
    assert first.sampling_metadata["replaced_sparse_blood_sources"] == int(old_blood.sum())


def fake_prepared(blood_density):
    names = ("scene:fitted_chest:Soft tissue (body)", "scene:fitted_chest_left_blood")
    roles = {"soft": SimpleNamespace(diffuse_rms_relative=0.3)}
    roles["blood"] = SimpleNamespace(diffuse_rms_relative=0.01)
    assignment = {names[0]: SimpleNamespace(role="soft"), names[1]: SimpleNamespace(role="blood")}
    return SimpleNamespace(
        protocol=SimpleNamespace(scatterers_per_mm3=0.5, blood_scatterers_per_mm3=blood_density),
        device="cpu",
        materials=SimpleNamespace(
            properties=SimpleNamespace(roles=roles),
            assignment=SimpleNamespace(parts=assignment),
        ),
    ), names


class FakeScene:
    """Three soft-tissue sources, one sparse blood source, plus optional dense blood."""

    def __init__(self, names):
        self.part_names = names

    def scatterers(self, density, seed, *, blood_density_per_mm3=None):
        soft = mp.part_ids()[self.part_names[0]]
        ids = torch.tensor([soft, BLOOD, soft, soft], dtype=torch.int32)
        scale = split = None
        if blood_density_per_mm3 is not None:
            split = len(ids)
            ids = torch.cat((ids, torch.full((5,), 2830, dtype=torch.int32)))
            scale = torch.tensor([1, 0, 1, 1, 0.5, 0.5, 0.5, 0.5, 0.5], dtype=torch.float64)
        cloud = LayerScatterers(
            ids, {}, seed, lambda frame: None, amplitude_scale=scale, additional_source_start=split
        )
        cloud.effective_density_per_mm3 = 0.25
        return [cloud]


def test_renderer_amplitudes_keep_existing_stream_and_use_separate_blood_stream():
    prepared, names = fake_prepared(1.0)
    renderer = USRenderer(7, deposit="torch")
    scene = FakeScene(names)
    ((_, kept, amplitude),) = renderer._layer_scatterers(prepared, scene, None)

    class Historical(FakeScene):
        def scatterers(self, density, seed, *, blood_density_per_mm3=None):
            return super().scatterers(density, seed)

    ((_, old_kept, old_amplitude),) = renderer._layer_scatterers(prepared, Historical(names), None)
    # Pre-existing tissue sources keep their stream-3 draws; the sparse blood point is replaced.
    assert old_kept.tolist() == [0, 1, 2, 3] and kept.tolist() == [0, 2, 3, 4, 5, 6, 7, 8]
    torch.testing.assert_close(amplitude[:3], old_amplitude[[0, 2, 3]])
    ((_, _, repeat),) = renderer._layer_scatterers(prepared, scene, None)
    torch.testing.assert_close(repeat, amplitude)
    noise = torch.randn(
        5, dtype=torch.float64, generator=torch.Generator().manual_seed(7 * 1000 + 100003)
    )
    torch.testing.assert_close(amplitude[3:], (noise * 0.01 / 0.5 * 0.5).float())


def test_resumed_fast_blood_history_cannot_run_backwards():
    _require_monotonic_blood({"time_s": 0.2}, 0.2)
    _require_monotonic_blood({"time_s": 0.2}, 0.24)
    with pytest.raises(ValueError, match="monotonically"):
        _require_monotonic_blood({"time_s": 0.2}, 0.19)


@dataclass(frozen=True)
class _Protocol:
    frames: int = 3
    start_time_s: float = 0.2
    frame_interval_s: float = 0.04
    pulse_repetition_interval_s: float = 1e-4
    transmits: int = 2
    receive_noise_db: float | None = None
    noise_floor_db: float | None = None
    noise_floor_post_gain_db: float | None = None
    psf_bank: object = None
    gain_db: float = 0.0
    snapshot_clock: str = "requested"


def test_fast_sequence_shares_one_blood_history_and_clears_it(monkeypatch):
    from cardioforger.imaging.us import record_support

    monkeypatch.setattr(fast, "validate_protocol", lambda p: None)
    monkeypatch.setattr(record_support, "ensure_scene_record", lambda prepared, frames: None)
    monkeypatch.setattr(fast, "ensure_bank", lambda p, bank: ("bank", "digest"))
    psf = SimpleNamespace(render=lambda source, **kwargs: (None, 0, 0, {}))
    monkeypatch.setattr(fast, "CoherentPSF", lambda *a, **k: psf)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda *a: None)
    layer = SimpleNamespace(anatomy_identity="x", attenuation_policy="material_paths")
    prepared = SimpleNamespace(
        protocol=_Protocol(),
        imaging_scene=SimpleNamespace(layers=[layer]),
        scene={},
        engine=None,
        device="cpu",
    )
    seen = []

    class Stop(Exception):
        pass

    def render(prepared_, window, *, sources_only):
        history = prepared_.scene["_fast_blood_sequence"]
        assert sources_only
        seen.append((history, dict(history), prepared_.protocol.start_time_s))
        history["time_s"] = prepared_.protocol.start_time_s  # what the renderer stores
        if len(seen) == 2:
            raise Stop
        return SimpleNamespace(q=())

    renderer = SimpleNamespace(max_frames=None, render=render, seed=7)
    frames = [SimpleNamespace(time_s=t) for t in np.arange(0.0, 0.5, 0.002)]
    with pytest.raises(Stop):
        fast.render(renderer, prepared, frames)
    # Frame 0 starts from an empty history; frame 1 resumes the same object at a later clock.
    assert seen[0][1] == {} and seen[1][0] is seen[0][0]
    assert seen[1][1]["time_s"] == pytest.approx(0.2) and seen[1][2] == pytest.approx(0.24)
    assert "_fast_blood_sequence" not in prepared.scene  # never reused across acquisitions
    assert prepared.protocol == _Protocol()
