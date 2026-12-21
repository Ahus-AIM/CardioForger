"""Verdicts on the rigid poses of the fit, read from the records of ``pose_fit``.

``fit_ct_mr`` minimizes an objective and returns whatever pose it reaches; ``fit_us_pose`` gates one
frame. Neither says whether the pose is acceptable over the beat the images are made from. These
functions name each condition and give it a verdict (``verdicts``): every limit is one the fit
already states, a series is read over every frame that the record holds, and what was not measured
is ``unknown``. They only report; no pose is refused here.
"""

import numpy as np

from cardioforger.anatomy import verdicts as vd
from cardioforger.anatomy.chest_room import SAC_VIOLATORS
from cardioforger.anatomy.pose_fit import BONE_CLEARANCE_MM

US_PATH_CLEARANCE_MM = 0.5
"""Least bone clearance along the pose path that qualifies a seed of ``fit_us_pose``."""


def covers_cycle(times_s, cycle_s):
    """Whether frames at ``times_s`` span a beat of ``cycle_s`` seconds without a gap of more than
    one largest step beyond it (None when the times or the cycle are not known)."""
    if cycle_s is None or times_s is None or len(times_s) < 2:
        return None
    t = np.sort(np.asarray(times_s, float))
    return bool(t[-1] - t[0] + np.diff(t).max() >= float(cycle_s) - 1e-9)


def ct_mr_conditions(report, *, cycle_s=None):
    """Named conditions of the ``ct_mr`` pose report of ``fit_ct_mr``, with a ``summary``.

    ``cycle_s``: the length of the beat the images are made from; without it the span of the swept
    frames is ``unknown``."""
    swept = report.get("swept") or {}
    frames = swept.get("frames")
    rows = {}
    rows["rigid_nodes_clear_of_obstacles_source_frame"] = vd.condition(
        report.get("min_obstacle_distance_mm"),
        at_least=BONE_CLEARANCE_MM,
        basis="rigid nodes of the source frame, bone and chest wall; the 0.7 mm clearance gate",
    )
    rows["rigid_nodes_clear_of_bone_source_frame"] = vd.condition(
        report.get("min_bone_distance_mm"), at_least=BONE_CLEARANCE_MM, basis="BONE_CLEARANCE_MM"
    )
    if not swept:
        reason = "the fit ran without swept frames"
        for name in (
            "native_nodes_clear_of_obstacles_every_frame",
            "no_native_node_inside_an_obstacle",
            "sac_margin_violators",
            "swept_frames_span_the_cycle",
        ):
            rows[name] = vd.unknown(reason, basis="swept frames of the beat")
    else:
        rows["native_nodes_clear_of_obstacles_every_frame"] = vd.series(
            swept.get("min_native_obstacle_distance_by_frame_mm"),
            expected_length=frames,
            at_least=BONE_CLEARANCE_MM,
            basis="least distance of the rigid boundary nodes to bone and chest wall, each frame",
        )
        rows["no_native_node_inside_an_obstacle"] = vd.condition(
            swept.get("native_nodes_inside_obstacle"),
            at_most=0,
            basis="swept native nodes with a negative obstacle distance, all frames",
        )
        rows["sac_margin_violators"] = vd.condition(
            swept.get("sac_margin_violated_nodes"),
            at_most=SAC_VIOLATORS,
            basis="epicardial nodes within the sac margin of bone or chest wall, all frames; "
            "SAC_VIOLATORS of the chest-room rule",
        )
        span = covers_cycle(swept.get("times_s"), cycle_s)
        rows["swept_frames_span_the_cycle"] = (
            vd.unknown("the length of the imaged beat was not given", basis="swept frame times")
            if span is None
            else {
                "verdict": vd.PASSED if span else vd.FAILED,
                "cycle_s": float(cycle_s),
                "basis": "frames span the beat to within one largest step",
            }
        )
    rows["scan_region_inside_chest_data"] = vd.condition(
        report.get("scan_region_margin_to_chest_data_mm"),
        at_least=0.0,
        basis="the eight corners of the default scanner region lie inside the chest data",
    )
    return {"conditions": rows, **vd.summary(rows)}


def us_conditions(report):
    """Named conditions of the ``us`` pose report of ``fit_us_pose`` over every frame it was given.

    ``report["all_frames"]`` is written by ``fit_us_pose`` when it was given the frames of the beat;
    without it every condition that needs a frame other than the source frame is ``unknown``."""
    frames = (report or {}).get("all_frames")
    if not frames:
        reason = "the pose gates read the source frame only; no other frame was given"
        rows = {
            name: vd.unknown(reason, basis="frames of the beat")
            for name in (
                "bone_clearance_over_path_every_frame",
                "no_rigid_node_in_fixed_chest_tissue_every_frame",
            )
        }
    else:
        rows = {
            "bone_clearance_over_path_every_frame": vd.condition(
                frames.get("min_bone_clearance_over_path_mm"),
                at_least=US_PATH_CLEARANCE_MM,
                basis="boundary nodes of every frame over the 81 poses of the path; "
                "the qualification limit of the seeds",
            ),
            "no_rigid_node_in_fixed_chest_tissue_every_frame": vd.condition(
                frames.get("min_fixed_distance_mm"),
                at_least=1e-9,
                basis="the gate of the source frame, at the final pose in every frame",
            ),
        }
        if frames.get("frames") is None or frames["frames"] < 2:
            for row in rows.values():
                row["verdict"] = vd.UNKNOWN
                row["reason"] = "fewer than two frames"
    rows["rigid_raster_overlap_other_frames"] = vd.unknown(
        "the raster gate needs the native layer of each frame",
        basis="fixed chest voxels whose pre-image is native cardiac tissue",
    )
    return {"conditions": rows, **vd.summary(rows)}
