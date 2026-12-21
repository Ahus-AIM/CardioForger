"""Heart-attached transport of prepared surroundings (anatomy.heart_motion)."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from anatomy_model_support import model_fixture, scene_spec

from cardioforger.anatomy.heart_motion import HeartAttachedMotion, MotionSpec
from cardioforger.core.hashing import file_sha256
from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.volume import VoxelGrid

SPEC = MotionSpec(margin_mm=36.0)


def _sphere(radius_m=0.02, count=600):
    rng = np.random.default_rng(3)
    v = rng.normal(size=(count, 3))
    return radius_m * v / np.linalg.norm(v, axis=1, keepdims=True)


def _classify(radius_m=0.02, sac_m=0.004, anchor_x_m=None):
    def classify(points):
        r = points.norm(dim=1)
        footprint = r <= radius_m
        attached = r <= radius_m + sac_m
        anchored = torch.zeros_like(attached) if anchor_x_m is None else points[:, 0] >= anchor_x_m
        return footprint, attached, anchored

    return classify


def _motion(**kwargs):
    source = _sphere()
    return source, HeartAttachedMotion.build(
        source, np.arange(len(source)), _classify(**kwargs), device="cpu", spec=SPEC
    )


def test_source_pose_is_identity():
    source, motion = _motion()
    points = torch.as_tensor(np.random.default_rng(0).uniform(-0.04, 0.04, (200, 3)))
    assert torch.equal(motion.pull_back(points, source), points)
    assert torch.allclose(motion.forward(points, source), points, atol=1e-15)
    assert motion.audit["max_displacement_mm"] == 0


def test_rigid_heart_translation_carries_attached_material_and_decays_outside():
    source, motion = _motion()
    shift = np.array([0.004, -0.002, 0.001])
    moved = source + shift
    attached = torch.tensor([[0.0, 0.0, 0.022], [0.021, 0.0, 0.0]], dtype=torch.float64)
    # Inside the outer pericardial surface the field is the epicardial displacement.
    np.testing.assert_allclose(
        (motion.forward(attached, moved) - attached).numpy(), np.tile(shift, (2, 1)), atol=2e-5
    )
    # Pull-back inverts the forward map (fixed point).
    back = motion.pull_back(motion.forward(attached, moved), moved)
    np.testing.assert_allclose(back.numpy(), attached.numpy(), atol=5e-5)
    # Beyond the drag taper and off the grid nothing moves.
    far = torch.tensor([[0.0, 0.0, 0.02 + 0.004 + 0.021], [0.2, 0.0, 0.0]], dtype=torch.float64)
    assert torch.equal(motion.forward(far, moved), far)
    assert torch.equal(motion.pull_back(far, moved), far)
    # Dragged tissue between the sac and the end of the taper moves partially.
    mid = torch.tensor([[0.0, 0.0, 0.034]], dtype=torch.float64)
    fraction = (motion.forward(mid, moved) - mid).norm() / np.linalg.norm(shift)
    assert 0.05 < float(fraction) < 0.95
    audit = motion.audit
    assert audit["frames"] == 1 and audit["min_jacobian"] > 0.5
    assert audit["max_folded_support_fraction"] == 0


def test_anchors_stay_fixed_while_attached_material_moves():
    source, motion = _motion(anchor_x_m=0.03)
    moved = source + np.array([0.0, 0.003, 0.0])
    anchor = torch.tensor([[0.031, 0.0, 0.0], [0.04, 0.01, 0.0]], dtype=torch.float64)
    assert torch.allclose(motion.forward(anchor, moved), anchor, atol=1e-12)
    sac = torch.tensor([[0.021, 0.0, 0.0]], dtype=torch.float64)
    assert float((motion.forward(sac, moved) - sac)[0, 1]) == pytest.approx(0.003, abs=5e-5)


def test_forward_field_defers_inverse_and_preserves_later_pullback():
    source, eager = _motion()
    _, lazy = _motion()
    moved = source + np.array([0.003, -0.002, 0.0])
    points = torch.tensor([[0.002, 0.003, 0.021], [0.015, 0.010, 0.006]], dtype=torch.float64)

    eager_field = eager.field(moved)
    moved_eager = eager.forward(points, moved)
    assert torch.equal(lazy.forward(points, moved), moved_eager)
    (lazy_field,) = lazy._fields.values()
    assert not isinstance(lazy_field.inverse, torch.Tensor)
    assert lazy.forward_reach_m(moved) == eager_field.reach_m
    assert eager.audit == lazy.audit

    assert torch.equal(lazy.pull_back(moved_eager, moved), eager.pull_back(moved_eager, moved))
    assert torch.equal(lazy_field.inverse, eager_field.inverse)
    assert eager.audit == lazy.audit


def test_motion_spec_and_grid_border_are_guarded():
    with pytest.raises(ValueError):
        MotionSpec(margin_mm=10.0)
    with pytest.raises(ValueError):
        MotionSpec(grid_mm=8.0)
    source = _sphere()
    with pytest.raises(ValueError, match="grid border"):
        HeartAttachedMotion.build(
            source,
            np.arange(len(source)),
            _classify(sac_m=0.05),
            device="cpu",
            spec=MotionSpec(margin_mm=20.0, drag_mm=10.0),
        )


def _pinned_model(tmp_path, monkeypatch, displaced):
    """Fixture model plus a pinned source frame (the reference nodes)."""
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    frame = tmp_path / "anatomy" / "source.npz"
    np.savez(frame, position=context.case["nodes"])
    doc = json.loads(path.read_text())
    doc["files"][str(frame)] = file_sha256(frame)
    doc["source_frame"] = {"source_frame_sha256": file_sha256(frame), "time_s": 0.2}
    import hashlib

    doc.pop("identity")
    doc["identity"] = hashlib.sha256(
        json.dumps(doc, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()
    path.write_text(json.dumps(doc))
    parts.cavity_triangles = {"LV": torch.zeros((0, 3), dtype=torch.long)}
    return path, context, parts


def test_layer_policy_is_explicit_and_recorded(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    # A model without a pinned source frame has nothing to move from.
    assert layer.motion is None
    assert layer.metadata()["surroundings_motion"]["reason"] == (
        "model declares no pinned source frame"
    )
    with pytest.raises(ValueError, match="heart_attached or static"):
        AnatomyLayer.build(
            parts,
            context.case["nodes"],
            scene_spec(tmp_path, path, "us", surroundings_motion="elastic"),
        )


def test_static_reference_ignores_frames_and_moving_policy_changes_identity(tmp_path, monkeypatch):
    path, context, parts = _pinned_model(tmp_path, monkeypatch, None)
    nodes = context.case["nodes"]
    static = AnatomyLayer.build(
        parts, nodes, scene_spec(tmp_path, path, "us", surroundings_motion="static")
    )
    assert static.motion is None
    moving = AnatomyLayer.build(parts, nodes, scene_spec(tmp_path, path, "us"))
    assert moving.surroundings_motion == "heart_attached"
    assert moving.identity != static.identity
    grid = VoxelGrid((-0.006,) * 3, 0.001, (12, 12, 12))
    native = torch.zeros(grid.shape, dtype=torch.int32)
    frame = SimpleNamespace(time_s=0.3, positions_m=nodes)
    # Exact source pose: identical ownership.
    a, _ = static.paint(native, grid, frame)
    b, _ = moving.paint(native, grid, frame)
    assert torch.equal(a, b)
    assert moving.metadata()["surroundings_motion"]["policy"] == "heart_attached"
    # Time-only shadow queries need their declared saved geometry.
    with pytest.raises(ValueError, match="bind_geometry"):
        moving._positions_at(0.9)
    moving.bind_geometry(0.9, nodes)
    assert moving._positions_at(0.9) is nodes


@pytest.mark.parametrize("policy", ["excess_floor_reference", "material_paths"])
def test_environment_volume_is_unchanged_at_the_source_pose(tmp_path, monkeypatch, policy):
    path, context, parts = _pinned_model(tmp_path, monkeypatch, None)
    nodes = context.case["nodes"]
    layer = AnatomyLayer.build(
        parts, nodes, scene_spec(tmp_path, path, "us", attenuation_policy=policy)
    )
    environment = layer.environment_ids(nodes)
    assert torch.equal(environment, layer._ids)
    assert environment.dtype == (torch.int16 if policy == "material_paths" else torch.int32)
    assert layer.environment_ids(nodes) is environment
    static = AnatomyLayer.build(
        parts, nodes, scene_spec(tmp_path, path, "us", surroundings_motion="static")
    )
    assert static.environment_ids(nodes) is static._ids


def test_moving_interfaces_keep_every_triangle_and_material_contract(tmp_path, monkeypatch):
    path, context, parts = _pinned_model(tmp_path, monkeypatch, None)
    nodes = context.case["nodes"]
    layer = AnatomyLayer.build(parts, nodes, scene_spec(tmp_path, path, "us"))
    static = AnatomyLayer.build(
        parts, nodes, scene_spec(tmp_path, path, "us", surroundings_motion="static")
    )
    frame = SimpleNamespace(time_s=0.3, positions_m=nodes)
    moved = layer.interfaces(frame)

    def contracts(packets):
        totals = {}
        for item in packets:
            key = (item.first_role, item.second_role, item.amplitude_scale)
            totals[key] = totals.get(key, 0) + len(item.triangles)
        return totals

    assert contracts(moved) == contracts(static.interfaces(frame))
    # Same frame twice: the cached geometry is returned; a source-pose frame
    # leaves every moved vertex where it was.
    assert layer.interfaces(frame) is moved
    for item in moved:
        assert bool(torch.isfinite(item.positions).all())


def test_batched_audit_uses_identical_per_frame_numbers():
    source, motion = _motion()
    _, reference = _motion()
    fields = [motion._forward_displacement(source + value) for value in (0.001, 0.002, 0.003)]
    expected = [reference._record(field) for field in fields]
    assert motion._record_many(torch.cat(fields)) == expected
    assert motion.audit == reference.audit


def test_requested_lookahead_audits_before_publication_and_detects_mutation(monkeypatch):
    source, motion = _motion()
    _, reference = _motion()
    poses = [source + value for value in (0.001, 0.002, 0.003)]
    expected = [reference.forward_reach_m(pose) for pose in poses]
    keys = [motion._key(pose) for pose in poses]
    monkeypatch.setattr(motion, "_forward_batch_limit", lambda requested: requested)
    record = motion._record_many

    def checked(fields):
        assert not any(key in motion._fields for key in keys)
        return record(fields)

    monkeypatch.setattr(motion, "_record_many", checked)
    assert motion._forward_reach_with_lookahead_m(poses[0], poses[1:]) == expected[0]
    assert motion.audit == reference.audit
    assert list(motion._fields) == list(reference._fields)
    assert motion._forward_reach_with_lookahead_m(poses[1], poses[2:]) == expected[1]
    assert motion.audit["frames"] == 3
    poses[2] += 0.001
    assert motion._forward_reach_with_lookahead_m(poses[2], []) == reference.forward_reach_m(
        poses[2]
    )
    assert motion.audit == reference.audit


def test_lookahead_shadow_lru_preserves_evicted_field_audit_count(monkeypatch):
    source, motion = _motion()
    _, reference = _motion()
    poses = [source + i * 0.0001 for i in range(15)]
    for pose in poses[:8]:
        motion.forward_reach_m(pose)
        reference.forward_reach_m(pose)
    following = [*poses[8:], poses[0]]
    for pose in following:
        reference.forward_reach_m(pose)
    monkeypatch.setattr(motion, "_forward_batch_limit", lambda requested: requested)
    motion._forward_reach_with_lookahead_m(following[0], following[1:])
    assert motion.audit == reference.audit
    assert list(motion._fields) == list(reference._fields)
    assert motion.audit["frames"] == 16


def test_lookahead_memory_pressure_and_allocation_failure_use_scalar(monkeypatch):
    source, motion = _motion()
    actual_device = motion.device
    motion.device = torch.device("cuda:0")
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (32 << 20, 32 << 20))
    assert motion._forward_batch_limit(8) == 1
    motion.device = actual_device
    monkeypatch.setattr(motion, "_forward_batch_limit", lambda requested: requested)

    def exhausted(*args):
        raise torch.OutOfMemoryError("test bounded allocation failure")

    monkeypatch.setattr(motion, "_forward_window", exhausted)
    assert motion._forward_reach_with_lookahead_m(source + 0.001, [source + 0.002]) > 0
    assert motion.audit["frames"] == 1
    assert len(motion._fields) == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_audited_lookahead_is_ready_across_cuda_streams():
    source = _sphere()
    motion = HeartAttachedMotion.build(
        source, np.arange(len(source)), _classify(), device="cuda:0", spec=SPEC
    )
    poses = [source + value for value in (0.001, 0.002, 0.003)]
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reach = motion._forward_reach_with_lookahead_m(poses[0], poses[1:])
    # Cache publication follows a host audit read on that stream. Consumers on
    # another stream therefore see ready original fields without an extra wait.
    cached = motion._fields[motion._key(poses[0])]
    reference = motion._forward_displacement(poses[0])
    torch.testing.assert_close(cached, reference, atol=2e-8, rtol=2e-6)
    assert reach == cached.reach_m
    assert motion.audit["frames"] == 3
    assert all(field.reach_m > motion.spacing for field in motion._fields.values())


def test_fresh_prehashed_window_preserves_duplicate_pose_audits(monkeypatch):
    source, motion = _motion()
    _, reference = _motion()
    poses = [source + 0.001, source + 0.002, source + 0.001]
    keys = [motion._key(pose) for pose in poses]
    expected = [reference.forward_reach_m(pose) for pose in poses]
    monkeypatch.setattr(motion, "_forward_batch_limit", lambda requested: requested)
    monkeypatch.setattr(motion, "_key", lambda _: pytest.fail("fresh content key was rehashed"))
    assert motion._forward_reach_with_keys_m(poses[0], poses[1:], keys) == expected[0]
    assert motion.audit == reference.audit
    assert motion.audit["frames"] == 2
    assert list(motion._fields) == list(reference._fields)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for the motion stencil")
def test_cuda_motion_stencil_matches_gaussian_with_zero_padding():
    from torch.nn import functional as F

    from cardioforger.anatomy.heart_motion import _blur, _gaussian_kernel
    from cardioforger.anatomy.heart_motion_cuda import eligible

    if torch.cuda.get_device_capability() != (12, 0):
        pytest.skip("The native stencil is qualified on sm120")
    generator = torch.Generator(device="cuda").manual_seed(8)
    for shape, sigma in (((115, 103, 112), 2.0), ((58, 52, 56), 3.0)):
        field = torch.randn((3, *shape), device="cuda", generator=generator)
        kernel = _gaussian_kernel(sigma, device=field.device, dtype=field.dtype)
        assert eligible(field, kernel)
        expected = field[:, None]
        for axis in range(3):
            kernel_shape = [1] * 5
            kernel_shape[axis + 2] = len(kernel)
            padding = [0] * 3
            padding[axis] = len(kernel) // 2
            expected = F.conv3d(expected, kernel.reshape(kernel_shape), padding=padding)
        torch.testing.assert_close(_blur(field, kernel), expected[:, 0], rtol=0, atol=0)
        assert not eligible(field.requires_grad_(), kernel)


def test_prefetched_pose_windows_preserve_fields_audits_keys_and_lru(monkeypatch):
    source, motion = _motion()
    _, reference = _motion()
    poses = [
        source + shift
        for shift in (
            0,
            0.001,
            0.002,
            0.003,
            0.004,
            0.005,
            0.006,
            0.007,
            0.002,
            0.008,
            0.009,
            0.010,
            0.001,
        )
    ]
    for pose in poses:
        pose.setflags(write=False)
    keys = [motion._key(pose) for pose in poses]
    motion.forward_reach_m(poses[0])
    expected = [reference.forward_reach_m(pose) for pose in poses]
    original = motion._forward_displacement
    inputs = []

    def counted(pose):
        inputs.append(type(pose))
        return original(pose)

    monkeypatch.setattr(motion, "_forward_displacement", counted)
    monkeypatch.setattr(motion, "_forward_batch_limit", lambda count: count)
    monkeypatch.setattr(
        motion, "_key", lambda _: pytest.fail("Immutable content keys were rehashed")
    )
    for index, pose in enumerate(poses):
        begin = index // 7 * 7
        batch = torch.tensor(np.stack(poses[begin : begin + 7]), dtype=torch.float64)
        prepared = {
            id(p): (p, row, row._version)
            for p, row in zip(poses[begin : begin + 7], batch.unbind(), strict=True)
        }
        assert (
            motion._forward_reach_with_prefetched_keys_m(
                pose, poses[index + 1 : index + 8], keys[index : index + 8], prepared
            )
            == expected[index]
        )
    assert inputs and all(kind is torch.Tensor for kind in inputs)
    assert motion.audit == reference.audit
    assert list(motion._fields) == list(reference._fields)
    for key in motion._fields:
        assert torch.equal(motion._fields[key], reference._fields[key])


@pytest.mark.parametrize("invalid", ["mutated", "mutable", "dtype", "identity", "inference"])
def test_prefetched_pose_invalid_snapshots_keep_original_fallback(monkeypatch, invalid):
    source, motion = _motion()
    _, reference = _motion()
    pose = source + 0.002
    pose.setflags(write=invalid == "mutable")
    if invalid == "inference":
        with torch.inference_mode():
            snapshot = torch.tensor(pose)
        version = 0
    else:
        snapshot = torch.tensor(pose, dtype=torch.float32 if invalid == "dtype" else torch.float64)
        version = snapshot._version
    saved = pose.copy() if invalid == "identity" else pose
    prepared = {id(pose): (saved, snapshot, version)}
    if invalid == "mutated":
        snapshot.add_(1)
    assert motion._prepared_pose(pose, prepared) is pose
    expected = reference.forward_reach_m(pose)
    key = motion._key(pose)
    assert motion._forward_reach_with_prefetched_keys_m(pose, [], [key], prepared) == expected
    assert motion.audit == reference.audit


def test_prefetched_pose_oom_retries_original_unpublished_path(monkeypatch):
    source, motion = _motion()
    _, reference = _motion()
    pose = source + 0.002
    pose.setflags(write=False)
    snapshot = torch.tensor(pose)
    inputs = {id(pose): (pose, snapshot, snapshot._version)}
    key = motion._key(pose)
    original = motion._forward_window

    def failed(poses, first_key, keys=None, device_inputs=None):
        if device_inputs is not None:
            assert not motion._fields and motion.audit["frames"] == 0
            raise torch.OutOfMemoryError("Simulated input-window allocation pressure")
        return original(poses, first_key, keys, device_inputs)

    monkeypatch.setattr(motion, "_forward_window", failed)
    assert motion._forward_reach_with_prefetched_keys_m(
        pose, [], [key], inputs
    ) == reference.forward_reach_m(pose)
    assert motion.audit == reference.audit
    assert list(motion._fields) == list(reference._fields)


def test_a_frame_with_non_finite_positions_is_refused_not_audited_as_perfect():
    source, motion = _motion()
    bad = source.copy()
    bad[5] = np.nan
    with pytest.raises(ValueError, match="non-finite motion field"):
        motion.field(bad)
    assert motion.audit["frames"] == 0 and not motion._fields
    good = motion.field(source + 0.001)
    assert motion.audit["frames"] == 1 and np.isfinite(good.reach_m)


def test_trilinear_corners_are_shared_and_weigh_inside_points_to_one():
    from cardioforger.anatomy import heart_motion, pericardial_transport

    grid = SimpleNamespace(
        origin=torch.zeros(3, dtype=torch.float64),
        spacing=torch.ones(3, dtype=torch.float64),
        shape=(4, 5, 6),
        device="cpu",
    )
    points = torch.tensor(
        [[1.25, 2.5, 3.75], [0.0, 0.0, 0.0], [-3.0, 0.5, 0.5]], dtype=torch.float64
    )
    corners, weights = heart_motion.trilinear_corners(
        points, grid.origin, grid.spacing, grid.shape, grid.device
    )
    assert corners.shape == (3, 8) and weights.shape == (3, 8)
    assert torch.allclose(weights[:2].sum(1), torch.ones(2))  # inside the grid
    assert weights[2].sum() < 1.0  # half of the corners lie off the grid and carry nothing
    for cls in (heart_motion.HeartAttachedMotion, pericardial_transport.PericardialTransport):
        got = cls._trilinear(grid, points)
        assert torch.equal(got[0], corners) and torch.equal(got[1], weights)
