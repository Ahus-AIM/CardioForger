"""CLI failure boundaries preserve accepted ECG without publishing rejected samples."""

import hashlib
import json
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_checkpoint import accepted_state, fake_heart
from test_ecg_physics import fixture
from test_ecg_recorder import options, projector

from cardioforger.ecg.recorder import ECGRecorder, ticks


@pytest.mark.parametrize(
    ("coarse_flow", "output_failure"),
    [(False, None), (True, None), (True, "checkpoint"), (False, "flush"), (True, "flush")],
)
@pytest.mark.parametrize("voltage_every_ms", [None, 1.0])
def test_failed_step_flushes_only_accepted_ecg_and_preserves_original_error(
    tmp_path, monkeypatch, coarse_flow, output_failure, voltage_every_ms
):
    import cardioforger.cli as cli
    import cardioforger.core.case as case_module
    import cardioforger.core.checkpoint as checkpoint_module
    import cardioforger.coupling.coupled as coupled_module
    import cardioforger.coupling.mapping as mapping_module
    import cardioforger.ecg.cli as ecg_cli
    import cardioforger.electrical.electrophysiology as ep_module

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "set_device", lambda device: None)
    monkeypatch.setattr(torch.cuda, "synchronize", lambda: None)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda device: "CPU test double")
    monkeypatch.setattr(cli, "export_frame", lambda *args, **kwargs: None)
    origin = 0.15701
    heart = fake_heart(feedback=False, contact=False)
    heart.case.cells = torch.zeros((2, 4), dtype=torch.int64)
    heart.mechanics = SimpleNamespace()
    heart.last_diagnostics = torch.tensor([0.0, 1.0, 0.0, 0.0, 0.0])
    heart.postdamping_volume_mismatch = torch.tensor(0.0)
    heart.initial_state = lambda: replace(accepted_state(), time_s=origin)
    if coarse_flow:
        heart.coarse_flow = SimpleNamespace(report=lambda: {})
    points, _, _, _ = fixture()
    ep = heart.electrical
    ep.points = torch.tensor(points * 1000)
    ep.metadata = {"mesh": "fixture"}
    ep.count = 4
    ep.steps = 0
    ep.dt_seconds = 4e-5
    ep.time_seconds = origin
    ep.voltage = torch.zeros(4, dtype=torch.float64)
    original_error = RuntimeError("fourth coupled step rejected")

    def ep_step():
        ep.steps += 1
        ep.time_seconds = origin + ep.steps * ep.dt_seconds
        # Rejected voltage is deliberately distinct from the accepted three steps.
        value = 1000 if ep.steps > 75 else ep.steps
        scale = 0.001 if voltage_every_ms is not None else 1
        ep.voltage = torch.arange(4, dtype=torch.float64) * value * scale

    def advance(state):
        for _ in range(25):
            ep.step()
        return replace(state, time_s=state.time_s + 0.001)

    def step(state, **kwargs):
        old_steps, old_time, old_voltage = ep.steps, ep.time_seconds, ep.voltage.clone()
        candidate = heart.advance(state)
        if ep.steps == 100:
            ep.steps, ep.time_seconds, ep.voltage = old_steps, old_time, old_voltage
            raise original_error
        return candidate

    ep.step, heart.advance, heart.step = ep_step, advance, step

    def constructor(*args, **kwargs):
        for name in ("pressure_globalization", "pressure_stopping", "retry_policy"):
            setattr(heart, name, kwargs[name])
        return heart

    monkeypatch.setattr(case_module, "load_case", lambda *a, **k: heart.case)
    monkeypatch.setattr(ep_module.Electrophysiology, "from_prepared", lambda *a, **k: ep)
    monkeypatch.setattr(mapping_module, "load_ep_mapping", lambda *a: None)
    monkeypatch.setattr(coupled_module, "CoupledHeart", constructor)
    monkeypatch.setattr(checkpoint_module, "configuration_identity", lambda *a: {"fixture": True})

    def save_checkpoint(path, heart, state):
        if path.name == "checkpoint-last-accepted.pt" and output_failure == "checkpoint":
            raise OSError("checkpoint unavailable")
        path.write_text(json.dumps({"time_s": state.time_s}))

    monkeypatch.setattr(checkpoint_module, "save_checkpoint", save_checkpoint)
    recorder_options = options(
        start_time_s=origin,
        native_dt_s=ep.dt_seconds,
        sample_period_s=0.001,
        sampling_origin_s=origin,
        time_origin_s=origin,
        clock_mode="endpoint",
    )
    recorder = ECGRecorder(projector(tmp_path), **recorder_options)
    output = tmp_path / "run" / "ecg"
    monkeypatch.setattr(ecg_cli, "configure_recorder", lambda *a: (recorder, output))
    flush = recorder.flush

    def fail_final_flush(*args, **kwargs):
        if recorder.accepted_tick == ticks(origin + 0.003):
            raise OSError("ECG output unavailable")
        return flush(*args, **kwargs)

    if output_failure == "flush":
        monkeypatch.setattr(recorder, "flush", fail_final_flush)
    args = SimpleNamespace(
        case=tmp_path,
        electrical=tmp_path,
        mapping=tmp_path,
        settings=tmp_path / "settings.xml",
        output=output.parent,
        device="cpu",
        steps=5,
        coupling_iterations=8,
        linear_iterations=240,
        newton_iterations=4,
        electrical_iterations=32,
        cuda_graphs=False,
        retry_on_failure=False,
        checkpoint_every=2,
        export_every=2,
        physics_mode="corrected",
        no_contact=True,
        feedback=None,
        resume=None,
        ecg=tmp_path / "weights",
        voltage_frames_every_ms=voltage_every_ms,
    )
    with pytest.raises(RuntimeError) as caught:
        cli.simulate(args)
    assert caught.value is original_error
    assert ep.steps == 75 and ep.time_seconds == pytest.approx(origin + 0.003)
    assert not recorder.active
    assert ep.step is ep_step and heart.advance is advance
    manifest = json.loads((output / "manifest.json").read_text())
    count = 2 if output_failure == "flush" else 3
    assert [row["samples"] for row in manifest["chunks"]] == ([2] if count == 2 else [2, 1])
    saved_times, saved_voltages = [], []
    for chunk in manifest["chunks"]:
        with np.load(output / chunk["path"], allow_pickle=False) as data:
            saved_times.extend(data["time_s"])
            saved_voltages.extend(data["independent_v"])
    np.testing.assert_array_equal(saved_times, [origin + i * 0.001 for i in range(1, count + 1)])
    expected = torch.stack(
        [
            recorder.projector.project(
                torch.arange(4, dtype=torch.float64)
                * (25 * i)
                * (0.001 if voltage_every_ms is not None else 1)
            )
            for i in range(1, count + 1)
        ]
    )
    np.testing.assert_array_equal(saved_voltages, expected.numpy())
    assert manifest["accepted_tick"] == ticks(origin + count * 0.001)
    if voltage_every_ms is not None:
        from cardioforger.core.beat_record import open_voltage_frames

        frames = open_voltage_frames(args.output)
        assert frames.count == 4  # Initial loaded state plus three accepted steps.
        for i in range(4):
            np.testing.assert_allclose(
                frames[origin + i * 0.001]["tissue"], np.arange(4) * (25 * i), atol=0.1
            )
    assert manifest["next_tick"] == ticks(origin + (count + 1) * 0.001)
    if output_failure == "flush":
        assert recorder.committed == 1
        assert "ECG output unavailable" in caught.value.__notes__[0]
    else:
        assert recorder.committed == 0
        checkpoint = args.output / "checkpoint-last-accepted.pt"
        expected_hash = (
            hashlib.sha256(checkpoint.read_bytes()).hexdigest()
            if coarse_flow and output_failure != "checkpoint"
            else None
        )
        assert manifest["physical_checkpoint_sha256"] == expected_hash
        restored = ECGRecorder.resume(
            recorder.projector,
            output,
            **{**recorder_options, "start_time_s": origin + 0.003},
            checkpoint_sha256=expected_hash,
        )
        assert restored.accepted_tick == recorder.accepted_tick
        assert restored.next_tick == recorder.next_tick
    if coarse_flow:
        failure = json.loads((args.output / "failure.json").read_text())
        assert failure["error"] == str(original_error)
        assert failure["accepted_steps_this_segment"] == 3
        assert failure["last_accepted_time_s"] == pytest.approx(origin + 0.003)
        if output_failure:
            assert f"{'ecg' if output_failure == 'flush' else 'checkpoint'}_error" in failure


@pytest.fixture(autouse=True)
def current_record_writer(monkeypatch):
    from beat_record_support import stub_orchestration_writer

    stub_orchestration_writer(monkeypatch)
