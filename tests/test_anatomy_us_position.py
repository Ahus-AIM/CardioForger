"""Rigid cardiac motion preserves shape; soft flow pins fixed anatomy."""

import numpy as np
import pytest

from cardioforger.anatomy.us_position import RigidPose, SoftTissueFlow


def test_rigid_pose_preserves_shape_volume_and_inverse():
    pose = RigidPose(
        np.array([2.0, 3.0, 4.0]), np.array([-8.0, 4.0, -2.0]), np.array([0.1, -0.2, 0.15])
    )
    points = np.random.default_rng(3).normal(size=(40, 3)) * 10
    moved = pose.forward(points)
    np.testing.assert_allclose(pose.inverse(moved), points, atol=1e-12)
    np.testing.assert_allclose(
        np.linalg.norm(moved[:, None] - moved, axis=-1),
        np.linalg.norm(points[:, None] - points, axis=-1),
        atol=1e-12,
    )
    assert abs(np.linalg.det(np.array(pose.metadata()["rotation_matrix"])) - 1) < 1e-12


def test_soft_flow_has_exact_fixed_anchors_and_transported_rigid_core():
    shape = (40, 40, 40)
    h = np.full(shape, 10.0, np.float32)
    h[12:28, 12:28, 12:28] = 0
    b = np.full(shape, 8.0, np.float32)
    b[:5] = 0
    pose = RigidPose(np.full(3, 20.0), np.array([1.0, 0.0, 0.0]), np.zeros(3))
    flow = SoftTissueFlow(pose, np.zeros(3), 1.0, h, b, steps=32)
    fixed = np.array([[2.0, 10.0, 20.0], [3.0, 20.0, 20.0]])
    core = np.array([[20.0, 20.0, 20.0], [21.0, 21.0, 21.0]])
    np.testing.assert_array_equal(flow.forward(fixed), fixed)
    np.testing.assert_allclose(flow.forward(core), pose.forward(core), atol=1e-10)
    points = np.array([[8.0, 20.0, 20.0], [30.0, 20.0, 20.0]])
    np.testing.assert_allclose(flow.inverse(flow.forward(points)), points, atol=1e-4)


def test_outside_source_grid_never_becomes_a_fictitious_rigid_heart():
    shape = (20, 20, 20)
    pose = RigidPose(np.zeros(3), np.array([15.0, 0.0, 0.0]), np.zeros(3))
    flow = SoftTissueFlow(
        pose,
        np.zeros(3),
        1.0,
        np.full(shape, 100.0, np.float32),
        np.full(shape, 8.0, np.float32),
        steps=40,
    )
    points = np.array([[3.0, 10.0, 10.0], [6.0, 10.0, 10.0]])
    np.testing.assert_array_equal(flow.forward(points), points)
    np.testing.assert_array_equal(flow.inverse(points), points)


def test_the_swept_field_cache_is_keyed_on_the_whole_placement_and_the_lattice():
    from cardioforger.anatomy.pose_fit import Placement
    from cardioforger.anatomy.swept_envelope import SweptEnvelope

    rng = np.random.default_rng(1)
    nodes = rng.normal(size=(400, 3))
    nodes = 0.01 * nodes / np.linalg.norm(nodes, axis=1, keepdims=True)  # a 10 mm shell, metres
    envelope = SweptEnvelope(np.zeros(1), nodes[None], nodes[None])
    grid = {"origin_mm": [-60.0] * 3, "spacing_mm": 1.0, "shape": [120] * 3}
    near = Placement(np.eye(3) * 1000.0, np.zeros(3))
    moved = Placement(np.eye(3) * 1000.0, np.array([20.0, 0.0, 0.0]))  # same pose, other nominal
    a = envelope.field(near, grid, "cpu", margin_mm=5, band_mm=4)
    b = envelope.field(moved, grid, "cpu", margin_mm=5, band_mm=4)
    assert b is not a

    def centre(field):
        return field.origin_mm + np.argwhere(field.occupied).mean(0) * field.spacing_mm

    assert centre(b)[0] - centre(a)[0] == pytest.approx(20.0, abs=1.0)
    coarse = {"origin_mm": [-60.0] * 3, "spacing_mm": 2.0, "shape": [60] * 3}
    assert envelope.field(near, coarse, "cpu", margin_mm=5, band_mm=4).spacing_mm == 2.0
    assert envelope.field(near, grid, "cpu", margin_mm=5, band_mm=4) is a  # same request: cached
