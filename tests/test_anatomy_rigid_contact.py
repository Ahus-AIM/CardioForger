"""Rigid motion must stop at the first fixed obstruction, even if clear beyond it."""

import numpy as np
import pytest
from scipy.ndimage import distance_transform_edt, map_coordinates

from cardioforger.anatomy.rigid_contact import translation_limit


def test_successful_original_rigid_search_does_not_run_extra_starts():
    from cardioforger.anatomy.rigid_contact import fit_rigid_pose

    distance = np.broadcast_to(np.arange(80)[None, :, None], (80, 80, 80)).astype(float)
    points = np.array([[40.0, 30.0, 40.0], [38.0, 28.0, 40.0], [42.0, 32.0, 40.0]])
    _, evidence = fit_rigid_pose(
        distance, np.zeros(3), 1.0, points, np.array([40.0, 40.0, 40.0]), points[0]
    )
    assert len(evidence["attempts"]) == 3
    assert not evidence["extended_seed_search"]
    assert evidence["minimum_native_bone_clearance_over_81_poses_mm"] >= 0.5


@pytest.mark.parametrize("recover", [False, True])
def test_extra_starts_retain_dense_clearance_rejection(monkeypatch, recover):
    from types import SimpleNamespace

    from cardioforger.anatomy.rigid_contact import fit_rigid_pose

    calls = []

    def optimizer(_residual, seed, **_kwargs):
        calls.append(seed)
        # A reported optimizer completion is insufficient: this path exits the
        # finite distance field. Only the optional zero-motion recovery is clear.
        x = np.zeros(6)
        x[3] = 0.0 if recover and len(calls) == 4 else 100.0
        return SimpleNamespace(x=x, message="synthetic optimizer completion")

    monkeypatch.setattr("scipy.optimize.least_squares", optimizer)
    distance = np.full((80, 80, 80), 10.0)
    points = np.array([[40.0, 30.0, 40.0], [38.0, 28.0, 40.0]])
    args = (distance, np.zeros(3), 1.0, points, np.array([40.0, 40.0, 40.0]), points[0])
    if recover:
        _, evidence = fit_rigid_pose(*args)
        assert evidence["extended_seed_search"]
        assert [row["qualified"] for row in evidence["attempts"]] == [False] * 3 + [True] + [
            False
        ] * 5
        assert evidence["minimum_native_bone_clearance_over_81_poses_mm"] == 10.0
    else:
        with pytest.raises(ValueError, match="unrelaxed path clearance"):
            fit_rigid_pose(*args)
    assert len(calls) == 9


def test_approach_cannot_tunnel_through_a_rib():
    bone = np.zeros((30, 12, 12), bool)
    bone[12:15] = True
    distance = distance_transform_edt(~bone)
    points = np.array([[5.0, 5.0, 5.0], [6.0, 5.0, 5.0]])
    original = points.copy()
    result = translation_limit(
        distance,
        np.zeros(3),
        1.0,
        points,
        [1.0, 0.0, 0.0],
        clearance_mm=0.5,
        maximum_mm=20,
        step_mm=0.25,
    )
    assert result["shift_mm"] == 5.5
    assert result["first_blocked_shift_mm"] == 5.75
    np.testing.assert_array_equal(points, original)


def test_source_overlap_and_invalid_directions_are_rejected():
    field = np.zeros((8, 8, 8))
    with pytest.raises(ValueError, match="Source heart"):
        translation_limit(field, np.zeros(3), 1.0, np.array([[3.0, 3.0, 3.0]]), [1.0, 0.0, 0.0])
    with pytest.raises(ValueError, match="Unit direction"):
        translation_limit(field, np.zeros(3), 1.0, np.array([[3.0, 3.0, 3.0]]), [2.0, 0.0, 0.0])


def test_fixed_chest_wall_meaning_does_not_depend_on_source_label_numbers():
    from cardioforger.anatomy.rigid_contact import fixed_chest_tissue_codes

    table = {
        "6": {"name": "Subcutaneous tissue"},
        "7": {"name": "Muscle (other)"},
        "88": {"name": "Upper lobe of lung L"},
        "2001": {"name": "Epicardial fat (added layer)"},
    }
    assert fixed_chest_tissue_codes(table) == [6, 7]


def test_the_fixed_band_constraint_keeps_the_final_pose_clear_of_the_band():
    """Bone-only search: the apex is pulled toward 9 mm from bone, through a band of fixed
    tissue 10..13 mm in front of it; with the band as a constraint on the given surface points
    the final pose keeps them one voxel clear of the band, with the same bone clearance.
    Without it the search is the default one (the evidence says so); a partial band is refused."""
    from cardioforger.anatomy.rigid_contact import fit_rigid_pose

    distance = np.broadcast_to(np.arange(80)[None, :, None], (80, 80, 80)).astype(float)
    band = np.zeros((80, 80, 80), bool)
    band[:, 10:14, :] = True
    fixed_distance = distance_transform_edt(~band)
    points = np.array([[40.0, 30.0, 40.0], [38.0, 28.0, 40.0], [42.0, 32.0, 40.0]])
    surface = points + np.array([0.0, -0.5, 0.0])  # the raster reaches past the nodes
    args = (distance, np.zeros(3), 1.0, points, np.array([40.0, 40.0, 40.0]), points[0])
    default, evidence = fit_rigid_pose(*args)
    assert evidence["fixed_band_search_clearance_mm"] is None
    assert evidence["fixed_band_search_points"] is None
    assert default.forward(points[0])[1] == pytest.approx(9.0, abs=0.2)  # apex at the target
    constrained, evidence = fit_rigid_pose(
        *args, fixed_distance_mm=fixed_distance, fixed_points_mm=surface, fixed_clearance_mm=1.0
    )
    assert evidence["fixed_band_search_clearance_mm"] == 1.0
    assert evidence["fixed_band_search_points"] == 3
    moved = constrained.forward(surface)
    assert map_coordinates(fixed_distance, moved.T, order=1).min() >= 0.99  # soft preference
    assert moved[:, 1].min() >= 13.99 and moved[:, 1].min() < 20  # band voxels end at y = 13
    with pytest.raises(ValueError, match="field, points and clearance"):
        fit_rigid_pose(*args, fixed_distance_mm=fixed_distance)
