"""The pose verdicts read every swept frame and can fail; a missing measure is unknown."""

import numpy as np
import pytest
import torch

from cardioforger.anatomy import pose_checks as pc
from cardioforger.anatomy import pose_fit as pf
from cardioforger.anatomy import verdicts as vd


def _report(**swept):
    frames = 5
    report = {
        "min_bone_distance_mm": 6.0,
        "min_obstacle_distance_mm": 6.0,
        "scan_region_margin_to_chest_data_mm": 80.0,
        "swept": {
            "frames": frames,
            "times_s": [0.0, 0.2, 0.4, 0.6, 0.8],
            "min_native_obstacle_distance_by_frame_mm": [6.0, 5.0, 4.0, 5.0, 6.0],
            "native_nodes_inside_obstacle": 0,
            "sac_margin_violated_nodes": 2,
        },
    }
    report["swept"].update(swept)
    return report


def test_a_pose_clear_in_every_frame_passes_and_the_cycle_is_unknown_until_given():
    result = pc.ct_mr_conditions(_report())
    assert result["failed"] == []
    assert result["unknown"] == ["swept_frames_span_the_cycle"]
    assert result["verdict"] == vd.UNKNOWN
    assert pc.ct_mr_conditions(_report(), cycle_s=1.0)["verdict"] == vd.PASSED


def test_one_bad_frame_fails_the_pose_although_the_source_frame_is_clear():
    bad = _report(min_native_obstacle_distance_by_frame_mm=[6.0, 5.0, -1.5, 5.0, 6.0])
    result = pc.ct_mr_conditions(bad, cycle_s=1.0)
    assert "native_nodes_clear_of_obstacles_every_frame" in result["failed"]
    assert (
        result["conditions"]["rigid_nodes_clear_of_obstacles_source_frame"]["verdict"] == "passed"
    )
    assert result["verdict"] == vd.FAILED


def test_a_series_shorter_than_the_frames_never_reads_every_frame():
    short = _report(min_native_obstacle_distance_by_frame_mm=[6.0, 5.0])
    result = pc.ct_mr_conditions(short, cycle_s=1.0)
    row = result["conditions"]["native_nodes_clear_of_obstacles_every_frame"]
    assert row["verdict"] == vd.UNKNOWN and "2 entries for 5 frames" in row["reason"]


def test_a_non_finite_measure_is_unknown_not_passed():
    report = _report()
    report["min_bone_distance_mm"] = float("nan")
    result = pc.ct_mr_conditions(report, cycle_s=1.0)
    assert "rigid_nodes_clear_of_bone_source_frame" in result["unknown"]
    assert result["verdict"] == vd.UNKNOWN


def test_a_fit_without_swept_frames_leaves_the_frame_conditions_unknown():
    report = _report()
    del report["swept"]
    result = pc.ct_mr_conditions(report, cycle_s=1.0)
    assert "native_nodes_clear_of_obstacles_every_frame" in result["unknown"]
    assert result["failed"] == []


def test_frames_that_do_not_span_the_beat_fail_the_span_condition():
    report = _report(times_s=[0.0, 0.1, 0.2, 0.3, 0.4])
    assert "swept_frames_span_the_cycle" in pc.ct_mr_conditions(report, cycle_s=0.8)["failed"]


def _us_problem():
    """A slab of bone below z = 0 (distance = z) and nothing fixed; identity pose path."""
    z = np.linspace(-10, 40, 51)
    bone = np.broadcast_to(z[None, None, :], (11, 11, 51)).astype(np.float32)
    far = np.full_like(bone, 100.0)
    box = dict(origin_mm=np.array([-5.0, -5.0, -10.0]), spacing_mm=1.0, device="cpu")
    zero = torch.zeros(3, dtype=torch.float64)
    return pf.UsPoseProblem(
        points=torch.zeros(1, 3, dtype=torch.float64),
        surface=torch.zeros(1, 3, dtype=torch.float64),
        apex=zero,
        mitral=zero,
        bone=pf.SdfBox(bone, **box),
        fixed=pf.SdfBox(far, **box),
        d=torch.tensor([1.0, 0, 0], dtype=torch.float64),
        across=torch.tensor([0, 1.0, 0], dtype=torch.float64),
        up=torch.tensor([0, 0, 1.0], dtype=torch.float64),
    )


def test_us_pose_gates_read_every_frame_and_flag_a_frame_that_touches_bone():
    problem = _us_problem()
    placement = pf.Placement(np.eye(3), np.zeros(3))
    x = torch.zeros(1, 6, dtype=torch.float64)
    source = np.array([[[0.0, 0.0, 5.0]]])  # 5 mm above the bone
    moving = np.concatenate([source, source, np.array([[[0.0, 0.0, -2.0]]])])  # one frame inside
    ok = pf.all_frames_measures(problem, placement, source, x)
    bad = pf.all_frames_measures(problem, placement, moving, x)
    assert (
        ok["min_bone_clearance_over_path_mm"] == pytest.approx(5.0, abs=1e-4) and ok["frames"] == 1
    )
    assert (
        bad["min_bone_clearance_over_path_mm"] == pytest.approx(-2.0, abs=1e-4)
        and bad["frames"] == 3
    )
    one = pc.us_conditions({"all_frames": {**bad, "frames": 3}})
    assert "bone_clearance_over_path_every_frame" in one["failed"]
    assert (
        "bone_clearance_over_path_every_frame"
        not in pc.us_conditions({"all_frames": ok | {"frames": 3}})["failed"]
    )


def test_us_conditions_are_unknown_without_the_other_frames_and_the_raster_is_never_passed():
    none = pc.us_conditions({})
    assert none["verdict"] == vd.UNKNOWN and none["passed"] == []
    full = pc.us_conditions(
        {
            "all_frames": {
                "frames": 22,
                "min_bone_clearance_over_path_mm": 3.0,
                "min_fixed_distance_mm": 2.0,
            }
        }
    )
    assert full["unknown"] == ["rigid_raster_overlap_other_frames"] and full["failed"] == []
