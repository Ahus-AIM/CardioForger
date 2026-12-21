"""Selective cine decoding retains dense clocks, guards and source identities."""

import dataclasses
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from beat_record_support import write_run
from test_imaging_flow import write_flow
from test_imaging_mr import BOUNDS
from test_imaging_mr_cine_renderer import scene

from cardioforger.imaging import frames as imaging_frames
from cardioforger.imaging.materials import default_config_path
from cardioforger.imaging.mr import kspace
from cardioforger.imaging.mr.cine_inputs import (
    CineInputFrames,
    history_frame_mapping,
    load_cine_frames,
)
from cardioforger.imaging.renderers import MRRenderer


def test_history_selection_matches_original_dense_formula_and_clock_guards():
    *_, protocol = scene()
    times = np.arange(25, dtype=float) * 0.001
    _, gap = kspace.map_lines_to_frames(protocol, times)
    end = protocol.start_time_s + protocol.phases * protocol.phase_duration_s
    desired = np.linspace(
        protocol.start_time_s,
        end,
        int(np.ceil((end - protocol.start_time_s) / protocol.cine_history.source_step_s)) + 1,
    )
    used = np.unique(np.abs(times[:, None] - desired[None]).argmin(0))
    position = np.abs(times[used, None, None] - kspace.line_times(protocol)[None]).argmin(0)
    actual = history_frame_mapping(protocol, times)
    np.testing.assert_array_equal(actual.used, used)
    np.testing.assert_array_equal(actual.position, position)
    np.testing.assert_array_equal(actual.frame_index, used[position])
    assert actual.max_gap_s == gap
    with pytest.raises(ValueError, match="endpoints"):
        history_frame_mapping(protocol, times[:-1])
    # Inferring the gap from sparse knots would incorrectly accept these lines.
    with pytest.raises(ValueError, match="projections"):
        history_frame_mapping(protocol, times, max_gap_s=1e-6)


def test_dense_and_selective_cine_match_images_clocks_and_source_provenance():
    parts, materials, frames, protocol = scene()
    mapping = history_frame_mapping(protocol, [frame.time_s for frame in frames])
    selected = np.unique(np.r_[0, mapping.used])
    sparse = CineInputFrames(
        [frames[index] for index in selected],
        [frame.time_s for frame in frames],
        selected,
        selected + 100,
    )
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    dense_prepared = renderer.prepare(parts, materials, protocol, "cpu")
    sparse_prepared = renderer.prepare(parts, materials, protocol, "cpu")
    dense = renderer.render(dense_prepared, frames)
    compact = renderer.render(sparse_prepared, sparse)
    torch.testing.assert_close(compact.cine, dense.cine, rtol=0, atol=0)
    torch.testing.assert_close(compact.kspace, dense.kspace, rtol=0, atol=0)
    np.testing.assert_array_equal(compact.frame_index, dense.frame_index)
    np.testing.assert_array_equal(compact.line_times_s, dense.line_times_s)
    assert compact.arrays.keys() == dense.arrays.keys()
    for key in dense.arrays:
        torch.testing.assert_close(compact.arrays[key], dense.arrays[key], rtol=0, atol=0)
    dense_meta, compact_meta = dense.metadata(), compact.metadata()
    decoding = compact_meta["frames"].pop("decoding")
    assert compact_meta["frames"] == dense_meta["frames"]
    assert compact_meta["k_space"] == dense_meta["k_space"]
    assert compact_meta["plane"] == dense_meta["plane"]
    assert decoding["available"] == len(frames) and decoding["decoded"] == len(selected)
    assert decoding["record_indices"] == (selected + 100).tolist()
    dense_adapter = renderer.prepare_tensor(dense_prepared, frames).source
    compact_adapter = renderer.prepare_tensor(sparse_prepared, sparse).source
    for name in ("frame_times", "clock_low", "clock_high"):
        torch.testing.assert_close(
            getattr(compact_adapter, name), getattr(dense_adapter, name), rtol=0, atol=0
        )


def input_record(tmp_path):
    run, flow = tmp_path / "run", tmp_path / "flow"
    positions = np.arange(15, dtype=float).reshape(5, 3) * 0.001
    times = np.arange(25) * 0.001
    write_run(run, [{"time_s": time, "position": positions} for time in times])
    flow.mkdir()
    for i, time in enumerate(times):
        write_flow(
            flow / f"flow-LH-{i:06d}.npz",
            time,
            np.ones((3, 2, 2, 2), np.float32),
            np.ones((2, 2, 2), bool),
            (0, 0, 0),
            0.01,
        )
    return imaging_frames.open_record(run), flow


def test_selective_loader_decodes_exact_original_rows_and_keeps_plane_anchor(tmp_path, monkeypatch):
    record, flow = input_record(tmp_path)
    *_, protocol = scene()
    protocol = dataclasses.replace(protocol, start_time_s=0.004, phase_duration_s=0.01)
    decoded, fields = [], []
    original_frame, original_flow = (
        imaging_frames.beat_frame_to_imaging,
        imaging_frames.load_flow_field,
    )

    def frame_spy(record, index, *args, **kwargs):
        decoded.append(index)
        return original_frame(record, index, *args, **kwargs)

    def flow_spy(path):
        fields.append(path)
        return original_flow(path)

    monkeypatch.setattr(imaging_frames, "beat_frame_to_imaging", frame_spy)
    monkeypatch.setattr(imaging_frames, "load_flow_field", flow_spy)
    compact = load_cine_frames(record, 5, "test-mesh", protocol, flow_directory=flow)
    assert decoded == [0, 4, 14, 24]  # original frame0 anchors derived plane/shells
    assert compact.record_indices.tolist() == decoded
    assert len(fields) == len(decoded) == 4 and len(compact.source_times_s) == 25
    dense = imaging_frames.frame_sequence(record, 5, "test-mesh", flow_directory=flow)
    for frame, index in zip(compact, compact.source_indices, strict=True):
        assert frame.source_identity == dense[index].source_identity
        assert frame.source_path == dense[index].source_path
        assert frame.flow.sha256 == dense[index].flow.sha256
        np.testing.assert_array_equal(frame.positions_m, dense[index].positions_m)


def test_missing_unused_flow_timestamp_still_rejects_before_decoding(tmp_path, monkeypatch):
    record, flow = input_record(tmp_path)
    *_, protocol = scene()
    (flow / "flow-LH-000007.npz").unlink()  # not a selected history source knot

    def unexpected_decode(*args, **kwargs):
        pytest.fail("coverage must fail before decoding geometry or velocity")

    monkeypatch.setattr(imaging_frames, "beat_frame_to_imaging", unexpected_decode)
    monkeypatch.setattr(imaging_frames, "load_flow_field", unexpected_decode)
    with pytest.raises(ValueError, match="flow is never interpolated"):
        load_cine_frames(record, 5, "test-mesh", protocol, flow_directory=flow)


def test_limit_cannot_hide_missing_source_endpoint(tmp_path):
    record, flow = input_record(tmp_path)
    *_, protocol = scene()
    with pytest.raises(ValueError, match=r"endpoints|projections"):
        load_cine_frames(record, 5, "test-mesh", protocol, flow_directory=flow, limit=24)


def test_unused_array_validation_is_explicit_and_decoded_sources_keep_finite_guard(tmp_path):
    record, flow = input_record(tmp_path)
    *_, protocol = scene()
    mask = np.ones((2, 2, 2), bool)
    bad = np.full((3, 2, 2, 2), np.nan, np.float32)
    write_flow(flow / "flow-LH-000007.npz", 0.007, bad, mask, (0, 0, 0), 0.01)
    compact = load_cine_frames(record, 5, "test-mesh", protocol, flow_directory=flow)
    assert compact.source_indices.tolist() == [0, 12, 24]
    with pytest.raises(ValueError, match="finite"):
        imaging_frames.frame_sequence(record, 5, "test-mesh", flow_directory=flow)
    write_flow(flow / "flow-LH-000012.npz", 0.012, bad, mask, (0, 0, 0), 0.01)
    with pytest.raises(ValueError, match="finite"):
        load_cine_frames(record, 5, "test-mesh", protocol, flow_directory=flow)


def test_selective_container_rejects_changed_clock_index_identity():
    _, _, frames, _ = scene()
    with pytest.raises(ValueError, match="clock/index"):
        CineInputFrames([frames[0], frames[2]], [f.time_s for f in frames], [0, 1], [0, 2])


@pytest.mark.parametrize(
    "case",
    [
        "negative-record",
        "repeat-record",
        "decreasing-record",
        "nan-clock",
        "infinite-clock",
        "repeat-clock",
        "decreasing-clock",
        "clock-shape",
    ],
)
def test_selective_container_rejects_ambiguous_original_provenance(case):
    _, _, frames, _ = scene()
    times = np.array([f.time_s for f in frames])
    record_indices = [100, 102]
    if case == "negative-record":
        record_indices = [-1, 2]
    elif case == "repeat-record":
        record_indices = [100, 100]
    elif case == "decreasing-record":
        record_indices = [102, 100]
    elif case == "nan-clock":
        times[1] = np.nan  # a row that is not decoded still needs a valid clock
    elif case == "infinite-clock":
        times[1] = np.inf
    elif case == "repeat-clock":
        times[1] = times[0]
    elif case == "decreasing-clock":
        times[1] = times[0] - 1
    else:
        times = times[:, None]
    with pytest.raises(ValueError, match="clock/index"):
        CineInputFrames([frames[0], frames[2]], times, [0, 2], record_indices)


def test_selective_tensor_rejects_changed_full_timeline_policy():
    parts, materials, frames, protocol = scene()
    times = np.array([frame.time_s for frame in frames])
    used = history_frame_mapping(protocol, times).used
    compact = CineInputFrames([frames[index] for index in used], times, used, used)
    renderer = MRRenderer(0.01, BOUNDS, seed=9)
    prepared = renderer.prepare(parts, materials, protocol, "cpu")
    adapter = renderer.prepare_tensor(prepared, compact).source
    adapter._validate()
    adapter.job.source_times_s = adapter.job.source_times_s.copy()
    adapter.job.source_times_s[1] += 0.0001  # this input row is not decoded
    with pytest.raises(RuntimeError, match="source policy changed"):
        adapter._validate()


def test_cine_cli_uses_selective_decoding_instead_of_dense_frame_sequence(tmp_path, monkeypatch):
    from cardioforger.imaging import cli, inputs, renderers
    from cardioforger.imaging.scene import selection

    record, flow = input_record(tmp_path)
    *_, protocol = scene()
    path = tmp_path / "protocol.json"
    path.write_text(json.dumps(protocol.to_dict()))
    parts = SimpleNamespace(node_count=5, mesh_identity="test-mesh")
    case = SimpleNamespace(nodes=np.zeros((5, 3)))
    monkeypatch.setattr(inputs, "load_inputs", lambda *args: (case, record, parts))
    monkeypatch.setattr(selection, "load_render_scene", lambda *args, **kwargs: None)
    monkeypatch.setattr(selection, "resolve_cli_scene", lambda *args, **kwargs: None)
    monkeypatch.setattr(cli, "append_shell_scene", lambda scene, *args, **kwargs: scene)

    class PreparedRenderer:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self, *args, **kwargs):
            return "prepared"

    def reject_dense(*args, **kwargs):
        pytest.fail("continuous history must select record rows before dense decoding")

    monkeypatch.setattr(renderers, "MRRenderer", PreparedRenderer)
    monkeypatch.setattr(imaging_frames, "frame_sequence", reject_dense)
    args = SimpleNamespace(
        run=record.run,
        case=tmp_path / "case",
        roles=default_config_path("roles_karlsruhe_default.json"),
        materials=default_config_path("mr_materials_default.json"),
        protocol=path,
        flow=flow,
        device="cpu",
        start_time=None,
        end_time=None,
        limit=None,
        bounds_m=None,
        spacing_m=0.01,
        seed=9,
        short_axis_fraction=None,
        four_chamber_fraction=None,
        background_role="air",
        roi_margin_m=None,
    )
    acquisition = cli.prepare_mr(args)
    assert isinstance(acquisition.frames, CineInputFrames)
    assert len(acquisition.frames) == 3 and len(acquisition.frames.source_times_s) == 25
