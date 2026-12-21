"""CPU checks of degenerate and stale-state cases of the anatomy fit modules (no CUDA needed)."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy import accommodation_join as aj
from cardioforger.anatomy import accommodation_prepare as prep
from cardioforger.anatomy import chest_asset
from cardioforger.anatomy import chest_field as cf
from cardioforger.anatomy import fit as fit_module

CPU = "cpu"


class Identity:
    """A ``Transform`` that leaves millimetres alone."""

    @staticmethod
    def to_chest(points, device):
        return points.float()


def _ports(edges_by_name):
    return SimpleNamespace(
        sections=[
            SimpleNamespace(name=name, rim_edges=np.asarray(edges))
            for name, edges in edges_by_name.items()
        ]
    )


def _ring_edges(n):
    return [(i, (i + 1) % n) for i in range(n)]


def _ring_positions(n=8, radius=5.0, height=0.0):
    angle = np.linspace(0.0, 2 * np.pi, n, endpoint=False)
    return np.stack([radius * np.cos(angle), radius * np.sin(angle), np.full(n, height)], 1)


# ---------------------------------------------------------------------------- chest field
def test_a_chest_field_query_of_no_points_returns_empty_arrays():
    index = np.zeros((4, 4, 4, 2), np.uint8)
    weight = np.zeros((4, 4, 4, 2), np.uint8)
    weight[..., 0] = 255
    field = cf.ChestField(index, weight, [5], [0.0, 0.0, 0.0], 1.0)
    assert field.classify(np.zeros((0, 3)), CPU).shape == (0,)
    codes, weights = field.leading(np.zeros((0, 3)), CPU)
    assert codes.shape == (0, 2) and weights.shape == (0, 2)
    assert field.classify(torch.zeros((0, 3)), CPU).shape == (0,)
    assert field.classify(np.array([[1.0, 1.0, 1.0]]), CPU).tolist() == [5]


# ----------------------------------------------------------------------- rim and entry frames
def test_rim_frames_follow_the_positions_of_a_frame_filled_in_place():
    source = _ring_positions()
    provider = aj.RimProvider(
        _ports({"aortic": _ring_edges(8)}), Identity, {"aortic": 1.0}, {"aortic": 0.0}, source,
        CPU,
    )  # fmt: skip
    frame = source.copy()
    first = provider.at(frame)["aortic"].centre.copy()
    frame[1:, 2] += 7.0  # the next frame in the same buffer; node 0 (the first read) is unchanged
    second = provider.at(frame)["aortic"].centre
    assert abs(second[2] - first[2]) > 5.0


@pytest.mark.parametrize("edges", [[(0, 1), (1, 2), (2, 1)], [(0, 1), (1, 2), (2, 3)]])
def test_a_rim_that_is_not_one_closed_loop_is_refused_by_name(edges):
    provider = aj.RimProvider(
        _ports({"aortic": edges}), Identity, {"aortic": 1.0}, {"aortic": 0.0}, _ring_positions(),
        CPU,
    )  # fmt: skip
    with pytest.raises(ValueError, match="not one closed loop"):
        provider.at()


@pytest.mark.parametrize("edges", [[(0, 1), (1, 2), (2, 1)], [(0, 1), (1, 2), (2, 3)]])
def test_the_rim_order_of_the_fit_refuses_a_rim_that_is_not_one_closed_loop(edges):
    ports = SimpleNamespace(section=lambda name: SimpleNamespace(rim_edges=np.asarray(edges)))
    with pytest.raises(ValueError, match="not one closed loop"):
        fit_module.rim_order(ports, "aortic")
    closed = SimpleNamespace(section=lambda name: SimpleNamespace(rim_edges=_ring_edges(5)))
    assert fit_module.rim_order(closed, "aortic").tolist() == [0, 1, 2, 3, 4]


def test_entry_frames_follow_the_positions_of_a_frame_filled_in_place():
    n = 40
    positions = np.zeros((n, 3))
    ring_nodes = {
        name: np.array([i * 3, i * 3 + 1, i * 3 + 2]) for i, name in enumerate(ae.VEIN_PORTS)
    }
    for i, name in enumerate(ae.VEIN_PORTS):
        positions[ring_nodes[name]] = [[i, 0.0, 6.0], [i + 1, 0.0, 6.0], [i, 1.0, 6.0]]
    cavity = np.array([[30, 31, 32], [31, 32, 33]])
    positions[30:34] = [[-20, -20, 0], [20, -20, 0], [-20, 20, 0], [20, 20, 0]]
    provider = ae.EntryProvider(
        ring_nodes, {"RA": cavity, "LA": cavity}, Identity, positions, 3.0, CPU
    )  # fmt: skip
    frame = positions.copy()
    first = provider.at(frame)["svc"].base.copy()
    frame[ring_nodes["svc"][1:], 2] += 4.0  # the first coordinate of the frame is unchanged
    second = provider.at(frame)["svc"].base
    assert abs(second[2] - first[2]) > 2.0


# --------------------------------------------------------------------------------- the fit
def test_a_heart_beyond_the_chest_grid_is_refused_not_cut():
    grid = {"shape": [10, 10, 10], "spacing_mm": 1.0, "origin_mm": [0.0, 0.0, 0.0]}

    def native(nodes):
        return SimpleNamespace(
            positions=np.asarray(nodes, float),
            geometry=SimpleNamespace(rigid_nodes=np.arange(len(nodes))),
        )

    inside = native([[2.0, 2.0, 2.0], [6.0, 6.0, 6.0]])
    lo, hi = fit_module.native_box(inside, Identity, grid, CPU, margin=1.0)
    assert lo.tolist() == [1, 1, 1] and hi.tolist() == [7, 7, 7]
    cut = native([[2.0, 2.0, 2.0], [14.0, 6.0, 6.0]])
    with pytest.raises(ValueError, match="leaves the chest grid"):
        fit_module.native_box(cut, Identity, grid, CPU)


def test_a_missing_root_lumen_is_refused_by_name_not_as_a_type_error():
    patient = SimpleNamespace(
        ports=lambda: {
            "aortic": {"station_mm": [0.0, 60.0]},
            "pulmonary": {"station_mm": [0.0, 60.0]},
        }
    )
    heart = SimpleNamespace(ports={"aortic": {"length_mm": 20.0}, "pulmonary": {"length_mm": None}})
    with pytest.raises(ValueError, match="pulmonary: the native root lumen"):
        prep.build_problem(patient, heart, None, None, None)


# ------------------------------------------------------------------------------- chest asset
def test_a_ct_heart_without_a_part_is_refused_by_name():
    labels = np.zeros((6, 6, 6), np.uint8)
    for k, label in enumerate(chest_asset.HEART_PARTS.values()):
        labels[k, :, :] = label
    affine = np.diag([1.5, 1.5, 1.5, 1.0])
    landmarks, _, _, _ = chest_asset._heart_landmarks({553: labels}, affine)
    assert set(landmarks) == set(chest_asset.HEART_PARTS)
    labels[labels == chest_asset.HEART_PARTS["LA"]] = 0
    with pytest.raises(ValueError, match="no voxel of LA"):
        chest_asset._heart_landmarks({553: labels}, affine)


@pytest.mark.parametrize(
    ("patches", "message"),
    [
        ({}, "no rib or sternum voxel"),
        ({"rib": (4, "Rib 1 R", (slice(3, 5), slice(8, 12), slice(8, 12)))}, "no vertebra voxel"),
    ],
)
def test_a_chest_without_ribs_or_without_a_spine_is_refused_by_name(patches, message):
    table = {
        1: {"name": "Body", "category": "soft"},
        2: {"name": "Lung", "category": "lung"},
        4: {"name": "Rib 1 R", "category": "bone"},
    }
    codes = np.zeros((20, 20, 20), np.uint16)
    codes[2:18, 2:18, 2:18] = 1
    codes[6:12, 6:12, 6:12] = 2
    for code, _, where in patches.values():
        codes[where] = code
    with pytest.raises(ValueError, match=message):
        chest_asset.us_map_preparation(codes, np.zeros(3), 1.0, table, np.zeros(3), (20, 20, 20))
