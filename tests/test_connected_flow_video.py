from pathlib import Path

import numpy as np
import pytest

from cardioforger.diagnostics.connected_flow_video import (
    add_arguments,
    certify_producer,
    direction_colors,
    exact_frame,
    frame_milliseconds,
    playback_frame_milliseconds,
    projected_direction,
)


def test_direction_wheel_matches_screen_axes_and_mirrored_a3c():
    pytest.importorskip("matplotlib")
    directions = np.array([[0, -1], [1, 0], [0, 1], [-1, 0], [0, 0]])
    colors = direction_colors(directions, np.ones(5), 1)
    np.testing.assert_allclose(
        colors, [[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [0, 0, 0]], atol=1e-14
    )
    mirrored = direction_colors(directions, np.ones(5), 1, mirror_x=True)
    np.testing.assert_allclose(mirrored, colors[[0, 3, 2, 1, 4]], atol=1e-14)
    np.testing.assert_array_equal(direction_colors(directions, np.zeros(5), 1), 0)


def test_still_is_black_and_log_brightness_uses_one_fixed_speed_scale():
    pytest.importorskip("matplotlib")
    directions = np.tile([0, -1], (4, 1))
    colors = direction_colors(directions, np.array([0, 0.0001, 0.01, 1]), 1)
    assert np.all(np.diff(colors[:, 0]) > 0)
    np.testing.assert_array_equal(colors[0], [0, 0, 0])
    np.testing.assert_array_equal(colors[:, 1:], 0)
    np.testing.assert_allclose(direction_colors(directions[2:3], np.array([0.01]), 1), colors[2:3])


def test_slow_flow_has_a_visible_dark_center_without_hiding_nonzero_motion():
    pytest.importorskip("matplotlib")
    speed = np.array([0, 0.01, 0.05, 0.1, 1.0])
    colors = direction_colors(np.tile([0, -1], (len(speed), 1)), speed, 1)
    assert 0 < colors[1, 0] < 0.05
    assert colors[2, 0] < 0.2
    assert np.all(np.diff(colors[:, 0]) > 0)
    np.testing.assert_allclose(colors[-1], [1, 0, 0])


def test_direction_colors_are_the_cli_default():
    import argparse

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert parser.parse_args(["--output", "unused"]).flow_colors == "direction"


def test_saved_checks_required_before_publishing(tmp_path):
    import copy

    dense = {"finite_sampled_velocity": True, "finite_geometry_and_targets": True}
    producer = {
        "complete": True,
        "steps": [
            {"dense_surface": dense},
            {
                "dense_surface": dense,
                "substep_boundary_summary": {
                    "boundary_substeps": 8,
                    "true_regularized_nonconverged_substeps": 0,
                    "breakdown_substeps": 0,
                    "maximum_advective_courant": 0.35,
                    "max_actual_cfl_limit": 0.45,
                },
            },
        ],
    }
    certify_producer(producer)
    for key, value in (
        ("boundary_substeps", 0),
        ("true_regularized_nonconverged_substeps", 1),
        ("breakdown_substeps", 1),
        ("maximum_advective_courant", 0.46),
        ("maximum_advective_courant", float("nan")),
    ):
        bad = copy.deepcopy(producer)
        bad["steps"][1]["substep_boundary_summary"][key] = value
        with pytest.raises(ValueError):
            certify_producer(bad)
    for value in (False, None):
        bad = copy.deepcopy(producer)
        bad["steps"][0]["dense_surface"]["finite_geometry_and_targets"] = value
        with pytest.raises(ValueError):
            certify_producer(bad)


def test_native_cycle_selection_preserves_both_endpoints():
    stamps = frame_milliseconds(19.201, 800, 40)
    assert len(stamps) == 21
    assert stamps[0] == 19201
    assert stamps[-1] == 20001
    assert np.all(np.diff(stamps) == 40)


def test_quarter_speed_40fps_uses_128_distinct_native_frames():
    stamps = playback_frame_milliseconds(19.201, 800, 2, 40, 0.25)
    targets = 19201 + np.arange(128) * 6.25
    assert len(stamps) == 128
    assert len(stamps) / 40 == 3.2
    assert stamps[0] == 19201 and stamps[-1] < 20001
    assert np.all((stamps - 19201) % 2 == 0)
    assert np.all(np.diff(stamps) > 0)
    assert np.max(np.abs(stamps - targets)) <= 1


@pytest.mark.parametrize("fps,speed", [(0, 0.25), (40, float("nan")), (39, 0.25), (200, 0.25)])
def test_playback_rejects_invalid_or_synthetic_cadence(fps, speed):
    with pytest.raises(ValueError):
        playback_frame_milliseconds(19.201, 800, 2, fps, speed)


@pytest.mark.parametrize(
    "start,duration,stride",
    [(19.2015, 800, 40), (19.2, 799, 40), (19.2, 800, 30), (float("nan"), 800, 40)],
)
def test_short_or_interpolated_cycle_selection_is_rejected(start, duration, stride):
    with pytest.raises(ValueError):
        frame_milliseconds(start, duration, stride)


def test_projection_keeps_full_3d_speed_and_omits_zero_projected_direction():
    plane = {"u": np.array([0.0, 1.0, 0.0]), "v": np.array([0.0, 0.0, 1.0])}
    direction, speed, valid = projected_direction(
        np.array([[12.0, 3.0, 4.0], [8.0, 0.0, 0.0], [0.0, 0.0, 0.0]]), plane
    )
    np.testing.assert_allclose(direction[0], [0.6, 0.8])
    np.testing.assert_allclose(speed, [13.0, 8.0, 0.0])
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_array_equal(direction[1:], np.zeros((2, 2)))


def test_projection_rejects_nonfinite_velocity():
    plane = {"u": np.array([1.0, 0.0, 0.0]), "v": np.array([0.0, 1.0, 0.0])}
    _, _, good = projected_direction(np.array([[np.nan, 1.0, 0.0]]), plane)
    assert not good[0]


def test_matching_saved_clock_is_required(tmp_path: Path):
    path = tmp_path / "flow.npz"
    np.savez(path, time_s=19.201)
    exact_frame(path, 19.201, "fluid")
    with pytest.raises(ValueError, match="clock"):
        exact_frame(path, 19.202, "fluid")
    with pytest.raises(ValueError, match="Missing"):
        exact_frame(tmp_path / "absent.npz", 19.201, "anatomy")


@pytest.mark.parametrize("value", [np.nan, np.inf, np.array([19.201])])
def test_nonfinite_or_nonscalar_clocks_are_rejected(tmp_path, value):
    path = tmp_path / "bad.npz"
    np.savez(path, time_s=value)
    with pytest.raises(ValueError, match="scalar"):
        exact_frame(path, 19.201, "fluid")


def test_field_file_name_follows_the_producer_heart():
    from cardioforger.diagnostics.connected_flow_video import field_file_name

    assert field_file_name({}, 17621) == "flow-LH-017621.npz"
    assert field_file_name({"heart": "left"}, 17621) == "flow-LH-017621.npz"
    assert field_file_name({"heart": "both"}, 18421) == "flow-FH-018421.npz"


def test_explicit_partial_window_selects_100_unique_native_frames_without_looping():
    with pytest.raises(ValueError, match="800 ms"):
        playback_frame_milliseconds(21.65, 200, 2, 25, 0.05)
    native = frame_milliseconds(21.65, 200, 2, allow_partial=True)
    np.testing.assert_array_equal(native, np.arange(21650, 21851, 2))
    selected = playback_frame_milliseconds(21.65, 200, 2, 25, 0.05, allow_partial=True)
    np.testing.assert_array_equal(selected, native[:-1])
    assert len(selected) == 100 and len(selected) / 25 == 4


@pytest.mark.parametrize(
    "duration,stride", [(0, 2), (-200, 2), (200.5, 2), (200, 3), (200, 0), (200, 2.5)]
)
def test_partial_window_still_requires_positive_integer_duration_and_exact_stride(duration, stride):
    with pytest.raises(ValueError):
        frame_milliseconds(21.65, duration, stride, allow_partial=True)


@pytest.mark.parametrize("fps,speed", [(0, 0.05), (25, float("nan")), (24.3, 0.05), (100, 0.05)])
def test_partial_playback_rejects_invalid_noninteger_or_duplicate_cadence(fps, speed):
    with pytest.raises(ValueError):
        playback_frame_milliseconds(21.65, 200, 2, fps, speed, allow_partial=True)


def test_partial_window_cli_is_opt_in():
    import argparse

    parser = argparse.ArgumentParser()
    add_arguments(parser)
    assert parser.parse_args(["--output", "unused"]).allow_partial_window is False
    args = parser.parse_args(
        ["--output", "unused", "--duration-ms", "200", "--allow-partial-window"]
    )
    assert args.allow_partial_window is True and args.duration_ms == 200


def test_source_steps_are_found_by_record_clock_and_producer_digest(tmp_path):
    from beat_record_support import write_run

    from cardioforger.core.beat_record import BeatRecord
    from cardioforger.diagnostics import connected_flow_video as cfv

    steps = [{"time_s": t, "position": np.zeros((2, 3))} for t in (1.602, 1.603)]
    write_run(tmp_path, steps)
    record = BeatRecord.open(tmp_path)
    name, sha = record.step_file(1)
    producer = {"source_provenance": {"source_frame_sha256": {name: sha}}}
    found, digest = cfv.source_frame(record, producer, 1603)
    assert digest == sha and found.index == 1
    producer["source_provenance"]["source_frame_sha256"][name] = "x"
    with pytest.raises(ValueError, match="differs"):
        cfv.source_frame(record, producer, 1603)
    producer["source_provenance"]["source_frame_sha256"][name] = sha
    producer["source_provenance"]["source_frame_sha256"]["frame-us-001604000.npz"] = "x"
    with pytest.raises(ValueError, match="Missing anatomy"):
        cfv.source_frame(record, producer, 1604)
    field = tmp_path / "flow-LH-001603.npz"
    np.savez(
        field,
        leaflet_AV_position_m=np.zeros((3, 3)),
        leaflet_AV_triangles=np.array([[0, 1, 2]]),
    )
    source = {"valve_aortic_position_m": np.ones((5, 3)), "valve_mitral_position_m": np.ones(2)}
    assert cfv.shell_leaflets_from_field(source, field) == ["aortic"]
    assert source["valve_aortic_position_m"].shape == (3, 3)
    assert source["valve_aortic_chord_edges"].shape == (0, 2)
    assert source["valve_mitral_position_m"].shape == (2,)
