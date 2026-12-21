"""Voltage snapshots for wave videos: recording grid, chunked storage and playback schedule."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.core.beat_record import VoltageFrameReader
from cardioforger.diagnostics.voltage_frames import (
    FrameRecorder,
    configure_coupled_frames,
    preserve_accepted_frames,
    schedule_times,
)


def test_recorder_samples_the_grid_and_reader_returns_millivolts(tmp_path):
    dt = 1e-5
    voltage = torch.linspace(-0.09, 0.03, 7, dtype=torch.float64)
    cables = SimpleNamespace(voltage=torch.full((3,), -0.085, dtype=torch.float64))
    recorder = FrameRecorder(tmp_path / "frames", 0.05, 1.0, dt, nodes=[6, 0], conduction=cables)
    time = 1.0
    recorder.observe(voltage, time)
    for step in range(1, 21):  # 0.2 ms of 10 us steps
        time = 1.0 + step * dt
        voltage = voltage + 0.001
        recorder.observe(voltage, time)
        if step == 12:
            recorder.flush()
    recorder.flush()
    reader = VoltageFrameReader(tmp_path / "frames")
    assert reader.count == 5  # 0, 0.05, 0.1, 0.15, 0.2 ms
    assert reader.index["nodes"] == 2 and len(reader.index["chunks"]) == 2
    assert reader.end_time_s == pytest.approx(1.0002)
    frame = reader[1.0001]  # after 10 steps: +10 mV
    np.testing.assert_allclose(frame["tissue"], [40.0, -80.0], atol=0.05)
    np.testing.assert_allclose(frame["purkinje"], -85.0, atol=0.05)
    assert frame["tissue"].dtype == np.float16
    with pytest.raises(ValueError, match="No recorded voltage frame"):
        reader[1.00012]


def test_recorder_rejects_an_interval_off_the_step_grid(tmp_path):
    with pytest.raises(ValueError, match="whole number of EP steps"):
        FrameRecorder(tmp_path / "frames", 0.015, 0.0, 1e-5)


@pytest.mark.parametrize("interval", [0, -1, 0.5, 1.5, float("nan"), float("inf")])
def test_coupled_recorder_rejects_intervals_not_on_accepted_endpoint_grid(tmp_path, interval):
    args = SimpleNamespace(output=tmp_path, voltage_frames_every_ms=interval)
    with pytest.raises(ValueError, match="multiple of mechanical dt"):
        configure_coupled_frames(args, None, None, 0.001)
    assert not (tmp_path / "voltage-frames").exists()


def test_coupled_recorder_keeps_initial_state_and_accepted_endpoint_clock(tmp_path):
    ep = SimpleNamespace(
        voltage=torch.tensor([-0.08, 0.02], dtype=torch.float64),
        dt_seconds=1e-5,
        time_seconds=1.60401,
        clock_mode="upstream",
    )
    heart = SimpleNamespace(electrical=ep, run_id="accepted-run")
    state = SimpleNamespace(time_s=1.604)
    args = SimpleNamespace(output=tmp_path, voltage_frames_every_ms=4)
    with preserve_accepted_frames() as recorders:
        recorder = configure_coupled_frames(args, heart, state, 0.001)
        recorders.append(recorder)
        recorder.observe(ep.voltage, state.time_s)
        recorder.observe(ep.voltage + 0.01, 1.605)
        recorder.observe(ep.voltage + 0.02, 1.608)
    reader = VoltageFrameReader(tmp_path / "voltage-frames")
    assert reader.count == 2
    np.testing.assert_allclose(reader[1.604]["tissue"], [-80, 20], atol=0.05)
    np.testing.assert_allclose(reader[1.608]["tissue"], [-60, 40], atol=0.05)
    assert reader.index["coupled_sampling"]["run_id"] == "accepted-run"
    assert reader.index["coupled_sampling"]["initial_electrical_next_update_time_s"] == 1.60401


@pytest.mark.parametrize("nodes", [[-1], [2], [0, 0], [0.5], []])
def test_coupled_export_rejects_invalid_node_identity_before_output(tmp_path, nodes):
    path = tmp_path / "nodes.npy"
    np.save(path, nodes)
    args = SimpleNamespace(
        output=tmp_path / "run", voltage_frames_every_ms=4, voltage_frame_nodes=path
    )
    ep = SimpleNamespace(voltage=torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="unique EP node"):
        configure_coupled_frames(args, SimpleNamespace(electrical=ep), None, 0.001)
    assert not args.output.exists()


def test_simulate_parser_exposes_only_explicit_voltage_export(monkeypatch):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    flags = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        flags.extend(["--" + name, "fixture"])
    assert cli.main(flags) == 0
    assert captured[-1].voltage_frames_every_ms is None
    assert cli.main([*flags, "--voltage-frames-every-ms", "4"]) == 0
    assert captured[-1].voltage_frames_every_ms == 4


def test_error_flush_preserves_original_error_when_voltage_output_fails():
    original = RuntimeError("coupled step rejected")

    def fail():
        raise OSError("output unavailable")

    with pytest.raises(RuntimeError) as caught, preserve_accepted_frames() as recorders:
        recorders.append(SimpleNamespace(flush=fail))
        raise original
    assert caught.value is original
    assert "accepted voltage frames" in original.__notes__[0]


def test_schedule_mixes_slow_and_fast_segments_on_the_recording_grid():
    times, steps = schedule_times([[0, 1, 0.25], [1, 3, 1.0]], 0.25)
    np.testing.assert_allclose(times, [0, 0.25, 0.5, 0.75, 1, 2, 3])
    np.testing.assert_allclose(steps, [0.25] * 4 + [1.0] * 3)
    with pytest.raises(ValueError, match="recording grid"):
        schedule_times([[0, 1, 0.3]], 0.25)
    with pytest.raises(ValueError, match="contiguous"):
        schedule_times([[0, 1, 0.25], [2, 3, 0.25]], 0.25)


def test_off_grid_endpoint_frame_reaches_only_the_folded_sink(tmp_path):
    taken = []
    recorder = FrameRecorder(tmp_path / "frames", 2, 0.802, 0.001)
    recorder.route_to(taken.append, keep_files=True)
    voltage = torch.tensor([-0.08, 0.02], dtype=torch.float64)
    for step in range(4):
        time_s = 0.802 + step * 0.001
        recorder.observe(voltage + step * 0.001, time_s, endpoint=step == 3)
    assert [frame["time_s"] for frame in taken] == pytest.approx([0.802, 0.804, 0.805])
    np.testing.assert_allclose(taken[-1]["tissue"], [-77, 23], atol=0.05)
    # The gridded files keep only grid frames; the off-grid endpoint does not advance it.
    assert [frame["time_s"] for frame in recorder.buffer] == pytest.approx([0.802, 0.804])
    assert recorder.next_index == 2
    recorder.observe(voltage, 0.806, endpoint=True)
    assert taken[-1]["time_s"] == pytest.approx(0.806) and recorder.next_index == 3


@pytest.mark.parametrize("steps", [3, 4])
def test_simulate_folds_voltage_into_an_off_cadence_final_export(tmp_path, monkeypatch, steps):
    """The last step is exported even off the export cadence; it needs its voltage frame.

    Before the fix a run whose step count was not a multiple of ``--export-every`` failed
    at that final export ("Folded voltage frame missing"), before its final checkpoint.
    """
    from dataclasses import replace

    from test_checkpoint import accepted_state, fake_heart

    import cardioforger.cli as cli
    import cardioforger.core.beat_record as beat_record
    import cardioforger.core.case as case_module
    import cardioforger.core.checkpoint as checkpoint_module
    import cardioforger.coupling.coupled as coupled_module
    import cardioforger.coupling.mapping as mapping_module
    import cardioforger.electrical.electrophysiology as ep_module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU test double")
    monkeypatch.setattr(cli, "frame_arrays", lambda *a, **k: {})
    appended = []

    def append(time_s, arrays, *, shell=None, voltage=None, initial=False):
        # Same contract as BeatRecordWriter.append for folded voltage.
        if voltage is None or abs(voltage["time_s"] - time_s) > 1e-9:
            raise ValueError("Folded voltage frame missing at an exported step")
        appended.append((time_s, np.asarray(voltage["tissue"], np.float64), initial))

    writer = SimpleNamespace(
        manifest={},
        fold_voltage=True,
        world_shells=None,
        append=append,
        checkpoint=lambda: None,
        close=lambda: None,
        abort=lambda error: None,
    )
    monkeypatch.setattr(beat_record, "open_writer_for_run", lambda *a, **k: writer)
    origin = 0.802
    heart = fake_heart(feedback=False, contact=False)
    heart.case.cells = torch.zeros((2, 4), dtype=torch.int64)
    heart.mechanics = SimpleNamespace()
    heart.last_diagnostics = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    heart.postdamping_volume_mismatch = torch.tensor(0.0)
    heart.initial_state = lambda: replace(accepted_state(), time_s=origin)
    ep = heart.electrical
    ep.metadata, ep.count = {"mesh": "fixture"}, 4
    ep.voltage = torch.zeros(4, dtype=torch.float64)
    ep.steps, ep.dt_seconds, ep.time_seconds = 0, 1e-3, origin

    def step(state, **kwargs):
        ep.steps += 1
        ep.time_seconds = origin + ep.steps * ep.dt_seconds
        ep.voltage = torch.arange(4, dtype=torch.float64) * ep.steps * 1e-3
        return replace(state, time_s=state.time_s + 0.001)

    heart.step = step

    def constructor(*args, **kwargs):
        for name in ("pressure_globalization", "pressure_stopping", "retry_policy"):
            setattr(heart, name, kwargs[name])
        return heart

    monkeypatch.setattr(case_module, "load_case", lambda *a, **k: heart.case)
    monkeypatch.setattr(ep_module.Electrophysiology, "from_prepared", lambda *a, **k: ep)
    monkeypatch.setattr(mapping_module, "load_ep_mapping", lambda *a: None)
    monkeypatch.setattr(coupled_module, "CoupledHeart", constructor)
    monkeypatch.setattr(checkpoint_module, "configuration_identity", lambda *a: {"fixture": True})
    saved = []
    monkeypatch.setattr(
        checkpoint_module, "save_checkpoint", lambda path, heart, state: saved.append(state.time_s)
    )
    args = SimpleNamespace(
        case=tmp_path,
        electrical=tmp_path,
        mapping=tmp_path,
        settings=tmp_path / "settings.xml",
        output=tmp_path / "run",
        device="cpu",
        steps=steps,
        coupling_iterations=8,
        linear_iterations=240,
        newton_iterations=4,
        electrical_iterations=32,
        cuda_graphs=False,
        retry_on_failure=False,
        checkpoint_every=100,
        export_every=2,
        physics_mode="corrected",
        no_contact=True,
        feedback=None,
        resume=None,
        ecg=None,
        voltage_frames_every_ms=2.0,
    )
    cli.simulate(args)
    exported = [time_s for time_s, _, initial in appended if not initial]
    expected = [origin + 0.001 * n for n in range(2, steps + 1, 2)]
    if steps % 2:
        expected.append(origin + 0.001 * steps)
    assert exported == pytest.approx(expected)
    # Each exported step carries its own accepted EP state (mV), including the endpoint.
    np.testing.assert_allclose(appended[-1][1], np.arange(4) * steps, atol=0.01)
    assert saved == pytest.approx([origin + 0.001 * steps])
