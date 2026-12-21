"""connected-flow-replay --follow: committed-chunk view, failure handling, lazy clocks."""

import json
import shutil

import numpy as np
import pytest

from cardioforger.core.beat_record import (
    COORDINATE_SYSTEM,
    MANIFEST,
    BeatRecord,
    BeatRecordWriter,
)
from cardioforger.flow.replay_follow import (
    FollowedSource,
    FollowError,
    certain_stamps,
    check_box,
    grid_box,
    leaflet_edge_bound,
)
from cardioforger.flow.vortical_replay import output_times

NODES = 6


def _static():
    return {
        "coordinate_system": np.str_(COORDINATE_SYSTEM),
        "mesh_node_count": np.int64(NODES),
    }


def _step(index, rng):
    return {
        "position": rng.normal(size=(NODES, 3)) + index,
        "velocity": rng.normal(size=(NODES, 3)),
        "acceleration": rng.normal(size=(NODES, 3)),
        "stretch": rng.random(4),
        "tension_pa": rng.random(4),
        "pressure_mmhg_lv_ra_rv_la": rng.random(4),
    }


@pytest.mark.parametrize("detail", ["detailed", "economic"])
def test_follower_serves_only_renamed_consecutive_chunks(tmp_path, detail):
    rng = np.random.default_rng(0)
    writer = BeatRecordWriter(
        tmp_path, chunk_steps=2, static_arrays=_static(), record_detail=detail
    )
    follower = FollowedSource(tmp_path, poll_s=0.01, timeout_s=5)
    assert follower.refresh() == 0 and follower.frames == 0
    for index in range(6):  # initial + 5 accepted: chunks of 3, 2 (+1 buffered)
        writer.append(0.002 * index, _step(index, rng), initial=index == 0)
    writer.flush(manifest=False)
    writer._collect()
    while writer._pending:
        writer._finish_one()
    follower.refresh()
    assert [c["n_steps"] for c in follower.chunks] == [3, 2, 1]
    assert follower.status == "open" and not follower.final
    view = follower.record()
    np.testing.assert_array_equal(view.times, 0.002 * np.arange(6))
    # an unfinished chunk and a later chunk after a gap are not served
    layout3 = detail == "economic"
    last = tmp_path / follower.chunks[-1]["file"]
    later = last.with_name("c000005" if layout3 else "beat-000005.npz")
    partial = last.with_name(last.name + ".partial")
    (shutil.copytree if layout3 else shutil.copy)(last, partial)
    (shutil.copytree if layout3 else shutil.copy)(last, later)
    assert follower.refresh() == 0
    shutil.rmtree(partial) if layout3 else partial.unlink()
    shutil.rmtree(later) if layout3 else later.unlink()
    writer.append(0.012, _step(6, rng))
    writer.close()
    follower.refresh()
    assert follower.final and follower.status == "complete"
    official = BeatRecord.open(tmp_path)
    np.testing.assert_array_equal(follower.record().times, official.times)
    assert [c["sha256"] for c in follower.chunks] == [c["sha256"] for c in official.chunks]
    assert follower.refresh() == 0 and follower.frames == len(official)  # idempotent once final


def test_follower_rejects_a_changed_chunk(tmp_path):
    rng = np.random.default_rng(1)
    writer = BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=_static())
    for index in range(4):
        writer.append(0.002 * index, _step(index, rng), initial=index == 0)
    writer.checkpoint()
    follower = FollowedSource(tmp_path, poll_s=0.01, timeout_s=5)
    follower.refresh()
    consumed = len(follower.chunks)
    manifest = json.loads((tmp_path / MANIFEST).read_text())
    manifest["chunks"][0]["sha256"] = "0" * 64
    manifest["status"] = "complete"
    (tmp_path / MANIFEST).write_text(json.dumps(manifest))
    with pytest.raises(FollowError, match="differs from the final manifest"):
        follower.refresh()
    assert consumed == 2
    writer.close()


def test_follower_stops_on_error_exit_and_on_a_stall(tmp_path):
    rng = np.random.default_rng(2)
    writer = BeatRecordWriter(tmp_path, chunk_steps=2, static_arrays=_static())
    for index in range(3):
        writer.append(0.002 * index, _step(index, rng), initial=index == 0)
    writer.checkpoint()
    (tmp_path / "failure.json").write_text(
        json.dumps({"error_type": "ValueError", "error": "boom", "last_accepted_time_s": 0.004})
    )
    clock = iter(np.arange(0, 100, 1.0))
    stalled = FollowedSource(
        tmp_path, poll_s=0.01, timeout_s=3, clock=lambda: next(clock), sleep=lambda s: None
    )
    with pytest.raises(FollowError, match=r"No new accepted heart frames for 3 s.*boom"):
        stalled.require_beyond(0.01)
    writer.abort(ValueError("boom"))
    follower = FollowedSource(tmp_path, poll_s=0.01, timeout_s=5)
    follower.require_beyond(0.002)  # available frames are served after a failure
    with pytest.raises(FollowError, match=r"status 'error-exit'.*ValueError: boom"):
        follower.require_beyond(0.004)


def test_certain_stamps_are_prefixes_of_the_finished_clocks():
    native = 0.802 + 0.002 * np.arange(60) + 1e-15 * np.arange(60) ** 2
    start, target = native[0], native[0] + 0.07
    finished = output_times(native, start, min(native[-1], target), 2)
    for count in range(2, len(native) + 1):
        stamps, final = certain_stamps(native[:count], start, target, 2, final=False)
        np.testing.assert_array_equal(stamps, finished[: len(stamps)])
        assert np.all(stamps < native[count - 1] - 1e-9) or final
        if final:
            np.testing.assert_array_equal(stamps, finished)
    # a record that completes before the target: end = its last frame, as when finished
    short = native[:20]
    stamps, final = certain_stamps(short, start, target, 2, final=True)
    np.testing.assert_array_equal(stamps, output_times(short, start, short[-1], 2))
    assert final


def test_envelope_box_and_edge_rules():
    envelope = {"origin": np.zeros(3), "shape": (10, 10, 10), "min_margin_m": 0.002}
    inside = np.full((2, 4, 3), 0.005)
    check_box(envelope, 0.001, inside, [0.0, 0.002])
    outside = inside.copy()
    outside[1, 2, 0] = 0.0085
    with pytest.raises(FollowError, match=r"t = 0\.002000 s leaves"):
        check_box(dict(envelope, reference="ref"), 0.001, outside, [0.0, 0.002])
    triangles = np.array([[0, 1, 2]])
    surfaces = np.array([[[0, 0, 0], [1, 0, 0], [0, 2, 0]], [[0, 0, 0], [3, 0, 0], [0, 1, 0]]])
    np.testing.assert_allclose(leaflet_edge_bound(surfaces, triangles), [np.sqrt(10)])


def test_reference_box_keeps_the_replay_padding_and_margin_per_axis():
    points = np.zeros((2, 3, 3))
    points[1] = [[0.01, 0.02, 0.03], [0.0, 0.0, 0.0], [0.005, 0.005, 0.005]]
    padding = np.array([0.006, 0.006, 0.015])
    origin, shape = grid_box(points, padding_m=padding, spacing_m=0.0015)
    np.testing.assert_allclose(origin, -padding)
    # FFT-friendly counts covering the extent plus the padding on both sides of each axis
    assert np.all(np.asarray(shape) * 0.0015 >= np.array([0.022, 0.032, 0.06]) - 1e-12)
    envelope = {"origin": origin, "shape": shape, "min_margin_m": padding / 2, "reference": "r"}
    check_box(envelope, 0.0015, points, [0.0, 0.002])
    # 4 mm beyond the reference along x leaves the 3 mm x margin; along z it stays inside 7.5 mm
    moved = points.copy()
    moved[1, 0, 2] += 0.004
    check_box(envelope, 0.0015, moved, [0.0, 0.002])
    moved[1, 0, 0] += 0.004
    with pytest.raises(FollowError, match=r"minus \(3\.0, 3\.0, 7\.5\) mm"):
        check_box(envelope, 0.0015, moved, [0.0, 0.002])
