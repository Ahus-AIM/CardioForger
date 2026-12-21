"""The circuits check: faces between a left- and a right-circuit blood voxel."""

import numpy as np
import pytest

from cardioforger.imaging.scene import circuits

LEFT, RIGHT, WALL = {131, 2830}, {130, 2831}, 40


def test_faces_are_counted_between_the_circuits_only_and_by_pair():
    v = np.zeros((6, 4, 4), np.int32)
    v[:3] = 2830
    v[3:] = 2831  # a plane of 4 x 4 faces between left and right blood
    found = circuits.face_pairs(v, LEFT, RIGHT)
    assert found["faces"] == 16 and found["pairs"] == {"2830|2831": 16}
    v[3] = WALL  # a wall one voxel thick between them: no face
    assert circuits.face_pairs(v, LEFT, RIGHT)["faces"] == 0
    v[3] = 0
    v[3, 0, 0] = 130
    assert circuits.face_pairs(v, LEFT, RIGHT)["pairs"].get("2830|130", 0) == 1
    # blood of one circuit beside itself is not a face
    w = np.full((4, 4, 4), 2830, np.int32)
    w[2:] = 131
    assert circuits.face_pairs(w, LEFT, RIGHT)["faces"] == 0


def test_a_slab_counts_its_overlap_layer_once():
    v = np.zeros((3, 3, 5), np.int32)
    v[:, :, :2] = 2830
    v[:, :, 2:] = 2831  # the faces lie between layers 1 and 2
    assert circuits.face_pairs(v, LEFT, RIGHT)["faces"] == 9
    assert circuits.face_pairs(v, LEFT, RIGHT, layers=1)["faces"] == 0  # not in this slab's pairs
    assert circuits.face_pairs(v, LEFT, RIGHT, layers=2)["faces"] == 9


def test_the_verdict_refuses_a_face_or_a_shut_ostium():
    ok = {
        "faces": 0,
        "ostia": {"a": {"faces_to_aortic_blood": 3}, "b": {"faces_to_aortic_blood": 1}},
    }
    assert circuits.verdict([ok, ok])["worst_faces"] == 0
    with pytest.raises(AssertionError, match="3 faces"):
        circuits.verdict([ok, {**ok, "faces": 3}])
    shut = {"faces": 0, "ostia": {"a": {"faces_to_aortic_blood": 0}}}
    with pytest.raises(AssertionError, match="ostia"):
        circuits.verdict([ok, shut])
