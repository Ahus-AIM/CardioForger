"""Native clearance of the coronary course: a signed-distance field of the heart, the clearing
that moves the tubes out of it, and the per-tree check written to the fit report."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="chamfer clearance needs CUDA"
)

STEP = 0.0005
CENTRE = np.array([0.0, 0.0, 0.0])
RADIUS = 0.010  # a heart: a ball of 10 mm


def ball_clearance(centre=CENTRE, radius=RADIUS):
    axis = np.arange(-0.02, 0.02, STEP)
    x, y, z = np.meshgrid(axis, axis, axis, indexing="ij")
    inside = (x - centre[0]) ** 2 + (y - centre[1]) ** 2 + (z - centre[2]) ** 2 < radius**2
    return C.NativeClearance(inside, np.array([-0.02] * 3), STEP, device="cuda:0")


def test_native_clearance_is_a_signed_distance_with_an_outward_normal():
    clear = ball_clearance()
    points = np.array([[0.0, 0.0, 0.0], [0.014, 0.0, 0.0], [0.0, 0.0, 0.0105], [0.05, 0, 0]])
    d, n = clear(points)
    assert d[0] < -8.0  # deep inside
    assert d[1] == pytest.approx(4.0, abs=0.5)  # 4 mm outside, chamfer a few percent high
    assert d[2] == pytest.approx(0.5, abs=0.3)
    assert d[3] > 900.0  # outside the raster nothing is known
    np.testing.assert_allclose(n[1], [1, 0, 0], atol=0.1)
    np.testing.assert_allclose(n[2], [0, 0, 1], atol=0.1)


class StubTube:
    """A tube that follows its network edge unchanged (a rigid heart: every frame is the same)."""

    def __init__(self, edge):
        self.name, self.edge = edge.id, edge

    def dense(self, step_m):
        pts = np.asarray(self.edge.points_m)
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        return SimpleNamespace(s=torch.as_tensor(np.arange(0.0, length[-1] + step_m, step_m)))

    def sample(self, control, dense):
        pts = np.asarray(self.edge.points_m)
        length = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        s = np.minimum(dense.s.numpy(), length[-1])
        return torch.as_tensor(np.stack([np.interp(s, length, pts[:, k]) for k in range(3)], 1)), 0


class StubLayer:
    def __init__(self, network):
        self.network = network
        self.tubes = [StubTube(e) for e in network.segments.values()]

    def controls(self, frame):
        return [None] * len(self.tubes)


def chain():
    """The opening starts inside the ball; the daughter dives through the ball's shoulder."""
    points = [
        np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0125]]),
        np.array(
            [
                [0.0, 0.0, 0.0125],
                [0.006, 0.0, 0.011],
                [0.010, 0.0, 0.006],
                [0.0075, 0.0, 0.001],
                [0.0095, 0.0, -0.004],
                [0.006, 0.0, -0.0125],
            ]
        ),
    ]
    nodes = {
        "left_ostium": Junction("left_ostium", points[0][0], "o"),
        "j": Junction("j", points[0][-1], "j"),
        "end": Junction("end", points[1][-1], "e"),
    }
    edges = {}
    for name, (a, b), pts in (
        ("left_main", ("left_ostium", "j"), points[0]),
        ("lad.1", ("j", "end"), points[1]),
    ):
        edges[name] = Segment(
            name,
            name,
            name,
            "coronary_artery",
            a,
            b,
            pts,
            np.full(len(pts), 0.001),
            0.0003,
            "test",
        )
    return VascularNetwork(nodes, edges, {}).validate()


def far_from_the_epicardium(points):
    return np.full(len(points), 50.0), np.tile([0.0, 0.0, 1.0], (len(points), 1))


def test_clearing_moves_a_tube_out_of_the_heart_and_keeps_the_ostium_free():
    clear = ball_clearance()
    network = chain()
    layer = StubLayer(network)
    before = C.tree_checks(
        layer, [None], [clear], [{"segment": "left_main", "radius_m": 0.001}], step_m=STEP
    )
    assert before["left_main"]["samples_inside_native_beyond_ostium"] > 0
    cleared, summary = C.clear_native(
        network, StubLayer, [None], [clear], far_from_the_epicardium, rounds=3, inner=8, step_m=STEP
    )
    after = C.tree_checks(
        StubLayer(cleared),
        [None],
        [clear],
        [{"segment": "left_main", "radius_m": 0.001}],
        step_m=STEP,
    )
    tree = after["left_main"]
    assert tree["samples_inside_native_beyond_ostium"] == 0
    assert tree["length_inside_native_beyond_ostium_mm"] == 0.0
    assert tree["min_clearance_beyond_ostium_mm"] >= 0.0
    assert tree["connected_components"] == 1
    assert tree["segments"] == ["lad.1", "left_main"]
    assert tree["ostium_open_area_mm2"] == pytest.approx(np.pi)
    # the ostial junction stays where it was; the opening is not moved out of the root
    np.testing.assert_allclose(cleared.segments["left_main"].points_m[0], [0, 0, 0])
    assert summary["worst_deficit_mm_by_iteration"][-1] <= C.TOLERANCE_MM
