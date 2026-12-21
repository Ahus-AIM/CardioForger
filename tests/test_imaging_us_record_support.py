"""Whole-scene RF bounds retain sources and original attenuation knots."""

from types import SimpleNamespace

import pytest
import torch
from test_imaging_us_realism_propagation import Payload, engine

from cardioforger.imaging.us import record_support
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.realism_propagation import PropagationOperator
from cardioforger.imaging.us.record_support import ensure_scene_record


def test_record_extension_preserves_original_spectral_knots_and_display():
    old = engine()
    new = USEngine(
        old.protocol,
        "cpu",
        minimum_record_duration_s=1.5 * old.samples / old.protocol.sampling_rate_hz,
    )
    assert new.samples == 2 * old.samples
    assert new.classes == 2 * (old.classes - 1) + 1
    torch.testing.assert_close(
        new.class_shift_hz[: old.classes], old.class_shift_hz, rtol=2e-15, atol=0
    )
    torch.testing.assert_close(
        new.class_pulse[: old.classes, ::2], old.class_pulse, rtol=2e-15, atol=0
    )
    assert new.protocol is old.protocol
    assert new.cartesian_extent_m == old.cartesian_extent_m
    assert torch.equal(new.pixels, old.pixels)


def test_whole_scene_support_includes_far_volume_and_preserves_sources():
    old = engine()
    far = old.samples / old.protocol.sampling_rate_hz * old.protocol.speed_of_sound_m_s
    points = torch.tensor([[0.0, 0.0, far], [0.0, 0.0, 0.04]])
    cloud = SimpleNamespace(move=lambda frame: points)
    scene = {
        "probe": SimpleNamespace(origin_m=(0.0, 0.0, 0.0)),
        "layer_clouds": [(cloud, torch.arange(2), torch.ones(2))],
    }
    prepared = SimpleNamespace(protocol=old.protocol, scene=scene, engine=old, imaging_scene=None)
    # Explicit physical endpoint for this tiny reference protocol.
    from dataclasses import replace

    prepared.protocol = replace(
        old.protocol, realism=replace(old.protocol.realism, physical_transmit=1)
    )
    frame = SimpleNamespace(positions_m=torch.tensor([[0.0, 0.0, 0.03]]))
    result = ensure_scene_record(prepared, [frame])
    assert result.samples > old.samples
    assert (
        result.samples / result.protocol.sampling_rate_hz
        > 2 * far / result.protocol.speed_of_sound_m_s
    )
    assert scene["layer_clouds"][0][0] is cloud
    assert torch.equal(cloud.move(frame), points)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA PhysicalFMC record bounds oracle")
def test_far_pressure_arrival_fails_fixed_record_and_matches_continuous_oracle_after_extension():
    old = engine("cuda:0")
    rate = old.protocol.sampling_rate_hz
    depth = 0.55 * old.samples / rate * old.protocol.speed_of_sound_m_s
    q = torch.tensor([[0.0, 0.0, depth]], device="cuda:0")
    a = torch.zeros(1, device="cuda:0")
    w = torch.tensor([[0.0, 0.0, 1.0]], device="cuda:0")
    with pytest.raises(RuntimeError, match="out_of_record_arrivals=") as failure:
        PropagationOperator(old, SimpleNamespace(physical_transmit=1)).prepare_frame(
            q, a, pressure_boundary=Payload(w)
        )
    assert failure.value.scanner_diagnostics["nonfinite_failures"] == 0
    new = USEngine(old.protocol, "cuda:0", minimum_record_duration_s=2 * old.samples / rate)
    actual = (
        PropagationOperator(new, SimpleNamespace(physical_transmit=1))
        .prepare_frame(q, a, pressure_boundary=Payload(w))
        .FMC
    )
    cpu = USEngine(old.protocol, "cpu", minimum_record_duration_s=2 * old.samples / rate)
    expected = (
        PropagationOperator(cpu, SimpleNamespace(physical_transmit=1))
        .prepare_frame(q.cpu(), a.cpu(), pressure_boundary=Payload(w.cpu()))
        .FMC
    )
    assert torch.isfinite(actual).all()
    error = (actual.cpu() - expected).norm() / expected.norm()
    assert error < 1e-4


def prepared(monkeypatch, device):
    monkeypatch.setattr(record_support, "USEngine", lambda *a, **kw: SimpleNamespace())
    protocol = SimpleNamespace(
        realism=SimpleNamespace(physical_transmit=1),
        speed_of_sound_m_s=1540.0,
        aberration=SimpleNamespace(delay_rms_s=0.0),
        reverberation=SimpleNamespace(echoes=0, delay_s=0.0),
        center_frequency_hz=2e6,
        sampling_rate_hz=1e6,
    )
    old = SimpleNamespace(
        device=device,
        samples=1,
        deposit="torch",
        receive_accumulation="float32",
        fmc_geometry_execution="torch",
        protocol=protocol,
        element_x=torch.tensor([0.0], device=device),
        scheme=SimpleNamespace(
            count=1, delays_and_apodization=lambda _: (torch.tensor([0.0], device=device), None)
        ),
    )
    return SimpleNamespace(
        protocol=protocol,
        engine=old,
        scene={"probe": SimpleNamespace(origin_m=(0.0, 0.0, 0.0)), "layer_clouds": []},
        imaging_scene=None,
    )


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_identical_cloud_and_interface_checked_once_without_changing_radius(monkeypatch, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA exact coordinate reuse")
    p = prepared(monkeypatch, device)
    points = torch.tensor([[0.0, 0.0, 0.3], [0.0, 0.0, 0.5]], dtype=torch.float64, device=device)
    surface = torch.tensor([[0.0, 0.0, 0.7]], dtype=torch.float64, device=device)
    mask = torch.tensor([0, 1], device=device)
    p.scene["layer_clouds"] = [(SimpleNamespace(move=lambda frame: points), mask, None)]
    p.imaging_scene = SimpleNamespace(interfaces=lambda frame: [SimpleNamespace(positions=surface)])
    frames = [
        SimpleNamespace(
            positions_m=torch.tensor([[0.0, 0.0, z]], dtype=torch.float64, device=device)
        )
        for z in [0.1, 0.2, 0.8]
    ]
    calls = []
    original = torch.Tensor.norm

    def counted(self, *args, **kwargs):
        calls.append(len(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "norm", counted)
    result = record_support.ensure_scene_record(p, frames)
    assert len(calls) == 5  # Three moving endpoints, one static cloud, one static surface.
    assert result.scene_record_support["source_radius_m"] == 0.8
    expected = 2 * 0.8 / 1540 + 8 / 2e6 + 12 / 1e6
    assert result.scene_record_support["required_duration_s"] == expected


def test_in_place_coordinate_and_selection_updates_are_rechecked(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    points = torch.tensor([[0.0, 0.0, 0.1], [0.0, 0.0, 0.8]], dtype=torch.float64)
    mask = torch.tensor([0])

    def move(frame):
        if frame.index == 1:
            mask[0] = 1
        if frame.index == 2:
            points[1, 2] = 1.2
        return points

    p.scene["layer_clouds"] = [(SimpleNamespace(move=move), mask, None)]
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros(1, 3)) for i in range(3)]
    result = record_support.ensure_scene_record(p, frames)
    assert result.scene_record_support["source_radius_m"] == 1.2


def test_in_place_nonfinite_update_is_not_hidden(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    points = torch.tensor([[0.0, 0.0, 0.1]])

    def move(frame):
        if frame.index:
            points[0, 2] = float("nan")
        return points

    p.scene["layer_clouds"] = [(SimpleNamespace(move=move), torch.tensor([0]), None)]
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros(1, 3)) for i in range(2)]
    with pytest.raises(ValueError, match="Nonfinite"):
        record_support.ensure_scene_record(p, frames)


@pytest.mark.parametrize("outlier", [0.95, float("inf"), float("nan")])
def test_batched_interfaces_keep_each_packet_in_range_check(monkeypatch, outlier):
    p = prepared(monkeypatch, "cpu")
    monkeypatch.setattr(record_support, "_POINT_BATCH", 2)
    surfaces = [
        SimpleNamespace(positions=torch.tensor([[x, 0, 0]], dtype=torch.float64))
        for x in (0.2, 0.3, outlier, 0.4)
    ]
    p.imaging_scene = SimpleNamespace(interfaces=lambda frame: surfaces)
    frames = [SimpleNamespace(positions_m=torch.zeros(1, 3))]
    if not torch.isfinite(surfaces[2].positions).all():
        with pytest.raises(ValueError, match="Nonfinite"):
            ensure_scene_record(p, frames)
    else:
        assert ensure_scene_record(p, frames).scene_record_support["source_radius_m"] == outlier


def test_certified_families_skip_only_after_exact_attainment(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    calls = []
    motion_calls = []
    motion = SimpleNamespace(forward_reach_m=lambda value: motion_calls.append(value) or 0.01)
    far = SimpleNamespace(move=lambda frame: torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float64))

    def cloud(name):
        def move(frame):
            calls.append((name, frame.index))
            return torch.tensor([[0.0, 0.0, 0.3]], dtype=torch.float64)

        def bound(frames, origin, selection=None, *, motion_reach):
            assert len(frames) == 1 and selection is kept
            return 0.3 + motion_reach(motion)

        return SimpleNamespace(move=move, rf_record_radius_bound=bound)

    kept = torch.tensor([0])
    p.scene["layer_clouds"] = [
        (far, kept, None),
        (cloud("a"), kept, None),
        (cloud("b"), kept, None),
    ]
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros(1, 3)) for i in range(3)]
    result = ensure_scene_record(p, frames)
    assert calls == [("a", 0), ("b", 0)]
    assert len(motion_calls) == 2  # One audited reach shared per remaining endpoint.
    assert result.scene_record_support["source_radius_m"] == 0.8
    assert result.scene_record_support["saved_endpoints"] == 3
    assert p.rf_record_diagnostics["pruned_cloud_endpoints"] == 4


@pytest.mark.parametrize("bound", [None, float("nan"), float("inf"), -0.1, 2.0])
def test_uncertified_or_insufficient_bounds_keep_exact_traversal(monkeypatch, bound):
    p = prepared(monkeypatch, "cpu")
    calls = []

    def move(frame):
        calls.append(frame.index)
        return torch.tensor([[0.0, 0.0, 0.2 + frame.index * 0.4]], dtype=torch.float64)

    cloud = SimpleNamespace(move=move, rf_record_radius_bound=lambda *a, **k: bound)
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)]
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros(1, 3)) for i in range(3)]
    result = ensure_scene_record(p, frames)
    assert calls == [0, 1, 2]
    assert result.scene_record_support["source_radius_m"] == 1.0
    assert p.rf_record_diagnostics["pruned_cloud_endpoints"] == 0


def test_scene_layer_pruning_keeps_unsupported_later_outliers(monkeypatch):
    from cardioforger.imaging.scene.layer import Scene

    p = prepared(monkeypatch, "cpu")
    calls = []

    def interfaces(name, z):
        def at(frame):
            calls.append((name, frame.index))
            point = torch.tensor([[0.0, 0.0, z(frame.index)]], dtype=torch.float64)
            return [SimpleNamespace(positions=point)]

        return at

    unknown = SimpleNamespace(
        name="unknown", identity="u", interfaces=interfaces("u", lambda i: 0.8 + 0.1 * i)
    )
    certified = SimpleNamespace(
        name="certified",
        identity="c",
        interfaces=interfaces("c", lambda i: 0.3),
        rf_record_radius_bound=lambda *a, **k: 0.4,
    )
    p.imaging_scene = Scene([unknown, certified])
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros(1, 3)) for i in range(3)]
    result = ensure_scene_record(p, frames)
    assert calls == [("u", 0), ("c", 0), ("u", 1), ("u", 2)]
    assert result.scene_record_support["source_radius_m"] == 1.0
    assert p.rf_record_diagnostics["pruned_interface_layer_endpoints"] == 2


def test_existing_record_keeps_normal_return_metadata(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    old = p.engine
    old.samples = 1000000
    frames = [SimpleNamespace(positions_m=torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float64))]
    result = ensure_scene_record(p, frames)
    assert result is old
    assert getattr(result, "scene_record_support", None) is None
    assert p.rf_record_diagnostics["source_radius_m"] == 0.8
    assert p.rf_record_diagnostics["existing_samples"] == 1000000


@pytest.mark.parametrize("certificate", [None, 0.3])
def test_whole_family_certificate_shared_only_within_endpoint(monkeypatch, certificate):
    p = prepared(monkeypatch, "cpu")
    p.engine.samples = 1000000
    owner = object()
    computed = []

    def bound(frames, origin, selection=None, *, motion_reach):
        def compute():
            computed.append(frames[0].index)
            return certificate

        return motion_reach.memoize_bound(owner, compute)

    cloud = SimpleNamespace(
        move=lambda frame: torch.tensor([[0.0, 0.0, 0.2]], dtype=torch.float64),
        rf_record_radius_bound=bound,
    )
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)] * 2
    frames = [
        SimpleNamespace(index=i, positions_m=torch.tensor([[0.0, 0.0, 0.8]])) for i in range(3)
    ]
    ensure_scene_record(p, frames)
    ensure_scene_record(p, frames)
    assert computed == [1, 2, 1, 2]  # Includes cached None; never reused across calls.


def test_motion_proof_requests_at_most_seven_following_endpoints(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    frames = [
        SimpleNamespace(index=i, positions_m=torch.tensor([[0.0, 0.0, 0.8]])) for i in range(12)
    ]
    calls = []

    def lookahead(positions, following):
        index = next(i for i, frame in enumerate(frames) if frame.positions_m is positions)
        assert all(a is b.positions_m for a, b in zip(following, frames[index + 1 :], strict=False))
        calls.append((index, len(following)))
        return 0.01

    motion = SimpleNamespace(
        forward_reach_m=lambda _: pytest.fail("bounded RF lookahead was not requested"),
        _forward_reach_with_lookahead_m=lookahead,
    )
    cloud = SimpleNamespace(
        move=lambda frame: torch.tensor([[0.0, 0.0, 0.2]]),
        rf_record_radius_bound=lambda fs, origin, selection=None, motion_reach=None: (
            0.2 + motion_reach(motion)
        ),
    )
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)]
    ensure_scene_record(p, frames)
    assert calls == [(i, min(7, 11 - i)) for i in range(1, 12)]
    assert p.rf_record_diagnostics["pruned_cloud_endpoints"] == 11


def test_rf_record_keeps_non_indexable_sized_iterables(monkeypatch):
    p = prepared(monkeypatch, "cpu")
    snapshots = [SimpleNamespace(positions_m=torch.tensor([[0.0, 0.0, 0.8]]))]

    class Frames:
        def __iter__(self):
            return iter(snapshots)

        def __len__(self):
            return len(snapshots)

    ensure_scene_record(p, Frames())
    assert p.rf_record_diagnostics["source_radius_m"] == pytest.approx(0.8)


def test_immutable_pose_keys_are_exact_and_fresh_for_every_rf_query(monkeypatch):
    import hashlib

    import numpy as np

    from cardioforger.imaging.frames import ImagingFrame

    poses = [np.zeros((3, 3)), np.ones((3, 3)), np.zeros((3, 3))]
    frames = [
        ImagingFrame(float(i), pose, np.arange(3), "test", "0" * 64) for i, pose in enumerate(poses)
    ]
    original = hashlib.blake2b
    expected = [original(pose, digest_size=16).hexdigest() for pose in poses]
    calls = []

    def counted(array, **kwargs):
        calls.append(array.nbytes)
        return original(array, **kwargs)

    monkeypatch.setattr(record_support.hashlib, "blake2b", counted)
    for _ in range(2):
        keys = record_support._immutable_pose_keys(frames)
        assert [keys[id(pose)][1] for pose in poses] == expected
        assert all(keys[id(pose)][0] is pose for pose in poses)
    assert len(calls) == 6
    poses[1].setflags(write=True)
    assert record_support._immutable_pose_keys(frames) is None
    assert record_support._immutable_pose_keys([SimpleNamespace(positions_m=poses[0])]) is None


def test_record_hashes_immutable_frames_fresh_once_per_query(monkeypatch):
    import hashlib

    import numpy as np

    from cardioforger.imaging.frames import ImagingFrame

    p = prepared(monkeypatch, "cpu")
    p.engine.samples = 1000000
    frames = [
        ImagingFrame(float(i), np.array([[0.0, 0.0, 0.8]]), np.arange(1), "test", "0" * 64)
        for i in range(4)
    ]
    expected = hashlib.blake2b(frames[0].positions_m, digest_size=16).hexdigest()
    batches = []
    hash_calls = []
    fresh = record_support._immutable_pose_keys

    def counted(values):
        hash_calls.append(len(values))
        return fresh(values)

    def keyed(positions, following, keys):
        assert all(key == expected for key in keys)
        batches.append(len(following))
        return 0.01

    monkeypatch.setattr(record_support, "_immutable_pose_keys", counted)
    motion = SimpleNamespace(
        forward_reach_m=lambda _: pytest.fail("scalar proof unexpectedly used"),
        _forward_reach_with_lookahead_m=lambda *a: pytest.fail("immutable pose was rehashed"),
        _forward_reach_with_keys_m=keyed,
    )
    cloud = SimpleNamespace(
        move=lambda frame: torch.tensor([[0.0, 0.0, 0.2]]),
        rf_record_radius_bound=lambda fs, origin, selection=None, motion_reach=None: (
            0.2 + motion_reach(motion)
        ),
    )
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)]
    ensure_scene_record(p, frames)
    ensure_scene_record(p, frames)
    assert hash_calls == [4, 4]
    assert batches == [2, 1, 0, 2, 1, 0]


def test_attained_fixed_interfaces_allow_first_endpoint_proofs_but_keep_unknowns(monkeypatch):
    from cardioforger.imaging.scene.layer import Scene

    p = prepared(monkeypatch, "cpu")
    moved = []
    cloud = SimpleNamespace(
        move=lambda frame: moved.append(frame.index),
        rf_record_radius_bound=lambda *args, **kwargs: 0.4,
    )
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)]
    fixed = SimpleNamespace(
        name="fixed",
        identity="f",
        rf_record_fixed_radius=lambda origin: 0.8,
        rf_record_radius_bound=lambda *args, **kwargs: 0.8,
        interfaces=lambda frame: pytest.fail("Attained fixed snapshot needs no reconstruction"),
    )
    checked = []

    def unknown(frame):
        checked.append(frame.index)
        return [
            SimpleNamespace(
                positions=torch.tensor([[0.0, 0.0, 0.9 + frame.index * 0.1]], dtype=torch.float64)
            )
        ]

    p.imaging_scene = Scene(
        [fixed, SimpleNamespace(name="unknown", identity="u", interfaces=unknown)]
    )
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros((1, 3))) for i in range(2)]
    result = ensure_scene_record(p, frames)
    assert not moved and checked == [0, 1]
    assert result.scene_record_support["source_radius_m"] == 1.0
    assert p.rf_record_diagnostics["pruned_cloud_endpoints"] == 2
    assert p.rf_record_diagnostics["pruned_interface_layer_endpoints"] == 2


@pytest.mark.parametrize("seed", [None, float("nan"), -1.0])
def test_unavailable_fixed_radius_retains_original_first_snapshot(monkeypatch, seed):
    from cardioforger.imaging.scene.layer import Scene

    p = prepared(monkeypatch, "cpu")
    calls = []

    def interfaces(frame):
        calls.append(frame.index)
        return [SimpleNamespace(positions=torch.tensor([[0.0, 0.0, 0.8]], dtype=torch.float64))]

    layer = SimpleNamespace(
        name="source",
        identity="s",
        interfaces=interfaces,
        rf_record_fixed_radius=lambda origin: seed,
        rf_record_radius_bound=lambda *args, **kwargs: 0.8,
    )
    p.imaging_scene = Scene([layer])
    frames = [SimpleNamespace(index=i, positions_m=torch.zeros((1, 3))) for i in range(2)]
    result = ensure_scene_record(p, frames)
    assert calls == [0]
    assert result.scene_record_support["source_radius_m"] == 0.8


def test_native_batch_views_reach_only_the_prefetched_keyed_motion_api(monkeypatch):
    import numpy as np

    from cardioforger.imaging.frames import ImagingFrame
    from cardioforger.imaging.scene.layer import Scene

    p = prepared(monkeypatch, "cpu")
    frames = [
        ImagingFrame(
            float(i), np.array([[0.0, 0.0, 0.2 + i * 0.01]]), np.arange(1), "test", "0" * 64
        )
        for i in range(3)
    ]
    block = torch.tensor(np.stack([f.positions_m for f in frames]))
    inputs = {
        id(f.positions_m): (f.positions_m, row, row._version)
        for f, row in zip(frames, block.unbind(), strict=True)
    }
    monkeypatch.setattr(
        record_support,
        "_batch_native_radii",
        lambda fs, origin: iter(
            (row.norm(), (float(row.norm()), 0.0, 0.0), inputs) for row in block
        ),
    )
    called = []

    def prefetched(pose, following, keys, prepared_inputs):
        called.append(pose)
        assert prepared_inputs is inputs
        assert len(keys) == 1 + len(following)
        return 0.01

    motion = SimpleNamespace(
        forward_reach_m=lambda _: pytest.fail("Unexpected scalar motion"),
        _forward_reach_with_lookahead_m=lambda *a: pytest.fail("Unexpected unkeyed motion"),
        _forward_reach_with_keys_m=lambda *a: pytest.fail("Existing native views were not reused"),
        _forward_reach_with_prefetched_keys_m=prefetched,
    )
    cloud = SimpleNamespace(
        move=lambda frame: pytest.fail("Certified source reconstructed"),
        rf_record_radius_bound=lambda fs, origin, selection=None, motion_reach=None: (
            0.3 + motion_reach(motion)
        ),
    )
    p.scene["layer_clouds"] = [(cloud, torch.tensor([0]), None)]
    layer = SimpleNamespace(
        name="fixed",
        identity="f",
        rf_record_fixed_radius=lambda origin: 0.8,
        rf_record_radius_bound=lambda *a, **k: 0.8,
        interfaces=lambda frame: pytest.fail("Fixed packet reconstructed"),
    )
    p.imaging_scene = Scene([layer])
    ensure_scene_record(p, frames)
    assert len(called) == len(frames)
    assert all(pose is frame.positions_m for pose, frame in zip(called, frames, strict=True))
