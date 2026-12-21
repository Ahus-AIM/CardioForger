"""Passive clock scheduling, rejected attempts, publication and exact restart."""

import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_ecg_physics import fixture

from cardioforger.ecg.prepare import array_hash, assemble_weights, save_prepared
from cardioforger.ecg.projector import ECGProjector
from cardioforger.ecg.recorder import ECGRecorder, record_accepted_step
from cardioforger.ecg.report import write_report


def projector(tmp_path):
    points, cells, sigma, config = fixture()
    path = tmp_path / "weights"
    save_prepared(
        path,
        assemble_weights(points, cells, sigma, config),
        config,
        provenance={
            "native_points_order_sha256": array_hash(points * 1000),
            "native_points_dtype": "<f8",
            "electrical_metadata": {"mesh": "fixture"},
        },
    )
    return ECGProjector(path)


def options(**changes):
    return {
        "source_identity": {"run_id": "run", "source_checkpoint_sha256": "abc"},
        "start_time_s": 0.0,
        "native_dt_s": 1e-5,
        "sample_period_s": 2e-5,
        **changes,
    }


def attempt(recorder, start_tick, count, value=1):
    recorder.begin_attempt(start_tick * 1e-5)
    for tick in range(start_tick + 1, start_tick + count + 1):
        recorder.observe(torch.arange(4, dtype=torch.float64) * value, tick * 1e-5)


@pytest.mark.parametrize("clock", ("upstream", "endpoint"))
def test_retries_discard_samples_and_resume_matches_uninterrupted(tmp_path, clock):
    p = projector(tmp_path)
    rec = ECGRecorder(p, **options(clock_mode=clock))
    attempt(rec, 0, 4, value=100)
    rec.rollback_attempt()
    assert not rec.times
    attempt(rec, 0, 4)
    rec.commit_attempt(4e-5)
    before = rec.buffer[:2].clone()
    rec.flush(tmp_path / "output")
    restored = ECGRecorder.resume(
        p, tmp_path / "output", **options(clock_mode=clock, start_time_s=4e-5)
    )
    attempt(restored, 4, 4)
    restored.commit_attempt(8e-5)
    restored.flush(tmp_path / "output")
    with np.load(tmp_path / "output" / "chunk-000000.npz") as data:
        np.testing.assert_array_equal(data["independent_v"], before.numpy())
    with np.load(tmp_path / "output" / "chunk-000001.npz") as data:
        np.testing.assert_allclose(data["time_s"], [6e-5, 8e-5])
    assert write_report(tmp_path / "output").is_file()


def test_clock_alignment_duplicate_gap_capacity_and_tentative_publication_guards(tmp_path):
    p = projector(tmp_path)
    with pytest.raises(ValueError, match="integer multiple"):
        ECGRecorder(p, **options(sample_period_s=1.5e-5))
    rec = ECGRecorder(p, **options(capacity=1))
    attempt(rec, 0, 2)
    with pytest.raises(ValueError, match="Tentative"):
        rec.flush(tmp_path / "output")
    with pytest.raises(ValueError, match="duplicate/gap"):
        rec.observe(torch.zeros(4), 2e-5)
    rec.rollback_attempt()
    attempt(rec, 0, 3)
    with pytest.raises(BufferError):
        rec.observe(torch.zeros(4), 4e-5)
    rec.rollback_attempt()
    assert rec.accepted_tick == 0 and rec.next_tick == 200000


def test_resume_rejects_checkpoint_beyond_or_before_output_and_changed_identity(tmp_path):
    p = projector(tmp_path)
    rec = ECGRecorder(p, **options())
    attempt(rec, 0, 4)
    rec.commit_attempt(4e-5)
    rec.flush(tmp_path / "output")
    for changes in (
        {"start_time_s": 2e-5},
        {"start_time_s": 6e-5},
        {"start_time_s": 4e-5, "source_identity": {"run_id": "other"}},
        {"start_time_s": 4e-5, "sample_period_s": 4e-5},
    ):
        with pytest.raises(ValueError, match="resume mismatch"):
            ECGRecorder.resume(p, tmp_path / "output", **options(**changes))
    (tmp_path / "output" / "chunk-999999.npz").write_bytes(b"orphan")
    with pytest.raises(ValueError, match="orphan/stale"):
        ECGRecorder.resume(p, tmp_path / "output", **options(start_time_s=4e-5))


def test_sparse_segment_has_real_origin_and_is_never_backfilled(tmp_path):
    p = projector(tmp_path)
    rec = ECGRecorder(p, **options(start_time_s=0.12501, sample_period_s=0.001))
    assert rec.next_tick == 1260000000
    rec.begin_attempt(0.12501)
    with pytest.raises(ValueError, match="duplicate/gap"):
        rec.observe(torch.ones(4), 0.126)


def test_resume_rejects_a_changed_projection_precision(tmp_path):
    p = projector(tmp_path)
    rec = ECGRecorder(p, **options())
    attempt(rec, 0, 4)
    rec.commit_attempt(4e-5)
    rec.flush(tmp_path / "output")
    narrowed = ECGProjector(tmp_path / "weights", precision="float32")
    with pytest.raises(ValueError, match="projection_precision"):
        ECGRecorder.resume(narrowed, tmp_path / "output", **options(start_time_s=4e-5))


def test_scoped_observer_reads_replaced_global_buffer_and_leaves_physics_unchanged(tmp_path):
    p = projector(tmp_path)
    rec = ECGRecorder(p, **options())
    points, _, _, _ = fixture()
    ep = SimpleNamespace(
        time_seconds=0.0,
        voltage=torch.zeros(4, dtype=torch.float64),
        points=torch.tensor(points * 1000),
        metadata={"mesh": "fixture"},
    )
    heart = SimpleNamespace(electrical=ep)
    attempts = []

    def ep_step():
        ep.time_seconds += 1e-5
        ep.voltage = torch.arange(4, dtype=torch.float64) * len(attempts)
        return ep.voltage

    def advance(state):
        attempts.append(True)
        for _ in range(4):
            ep.step()
        return ep.voltage.clone()

    def public_step(state):
        heart.advance(state)  # rejected attempt, independently restore physical state
        ep.time_seconds = 0
        ep.voltage = torch.zeros(4, dtype=torch.float64)
        return heart.advance(state)

    ep.step = ep_step
    heart.advance = advance
    heart.step = public_step
    result = record_accepted_step(heart, None, rec)
    assert len(rec.times) == 2 and rec.accepted_tick == 400000
    torch.testing.assert_close(rec.buffer[0], p.project(result))
    assert ep.step is ep_step and heart.advance is advance
    assert ep.time_seconds == 4e-5
    rec.flush(tmp_path / "output")
    manifest = json.loads((tmp_path / "output" / "manifest.json").read_text())
    assert manifest["acceptance_policy"] == "production"


def test_real_upstream_advance_schedule_101_then100_and_forced_retry(tmp_path):
    from cardioforger.electrical.electrophysiology import Electrophysiology

    p = projector(tmp_path)
    rec = ECGRecorder(p, **options(sample_period_s=0.001))
    ep = SimpleNamespace(
        steps=0,
        requested_steps=0,
        dt_seconds=1e-5,
        clock_mode="upstream",
        relative_residual=torch.tensor(0.0),
        voltage=torch.zeros(4, dtype=torch.float64),
    )

    def completed_step():
        ep.steps += 1
        ep.time_seconds = (ep.steps * round(ep.dt_seconds * 1e10)) * 1e-10
        rec.observe(ep.voltage, ep.time_seconds)

    ep.step = completed_step
    rec.begin_attempt(0)
    Electrophysiology.advance(ep, 0.001)
    assert ep.steps == 101
    rec.rollback_attempt()
    ep.steps = ep.requested_steps = 0
    rec.begin_attempt(0)
    Electrophysiology.advance(ep, 0.001)
    rec.commit_attempt(ep.time_seconds)
    assert rec.times == [10000000] and ep.time_seconds == 0.00101
    rec.begin_attempt(ep.time_seconds)
    Electrophysiology.advance(ep, 0.001)
    rec.commit_attempt(ep.time_seconds)
    assert ep.steps == 201 and rec.times == [10000000, 20000000]
    assert ep.time_seconds == pytest.approx(0.00201)


def test_endpoint40us_nonzero_origin_through_flush_resume(tmp_path):
    from cardioforger.electrical.electrophysiology import Electrophysiology

    p = projector(tmp_path)
    config = options(
        start_time_s=0.15701,
        native_dt_s=4e-5,
        sample_period_s=0.001,
        sampling_origin_s=0.15701,
        time_origin_s=0.15701,
        clock_mode="endpoint",
    )
    rec = ECGRecorder(p, **config)
    ep = SimpleNamespace(
        steps=0,
        requested_steps=0,
        dt_seconds=4e-5,
        clock_mode="endpoint",
        relative_residual=torch.tensor(0.0),
        voltage=torch.zeros(4, dtype=torch.float64),
    )

    def completed_step():
        ep.steps += 1
        ep.time_seconds = 0.15701 + (ep.steps * round(ep.dt_seconds * 1e10)) * 1e-10
        rec.observe(ep.voltage, ep.time_seconds)

    ep.step = completed_step
    rec.begin_attempt(0.15701)
    Electrophysiology.advance(ep, 0.001)
    rec.commit_attempt(ep.time_seconds)
    assert ep.steps == 25
    rec.flush(tmp_path / "output")
    rec = ECGRecorder.resume(p, tmp_path / "output", **{**config, "start_time_s": ep.time_seconds})
    rec.begin_attempt(ep.time_seconds)
    Electrophysiology.advance(ep, 0.001)
    rec.commit_attempt(ep.time_seconds)
    rec.flush(tmp_path / "output")
    values = []
    for chunk in rec.chunks:
        with np.load(tmp_path / "output" / chunk["path"]) as data:
            values.extend(data["time_s"])
    np.testing.assert_allclose(values, [0.15801, 0.15901], rtol=0, atol=1e-14)


def test_capacity_and_wrong_node_order_fail_before_any_physical_call(tmp_path):
    p = projector(tmp_path)
    points, _, _, _ = fixture()
    ep = SimpleNamespace(
        time_seconds=0.0,
        voltage=torch.zeros(4, dtype=torch.float64),
        points=torch.tensor(points * 1000),
        metadata={"mesh": "fixture"},
    )
    called = []
    heart = SimpleNamespace(
        electrical=ep, mechanical_dt_seconds=0.001, step=lambda state, **kw: called.append(True)
    )
    rec = ECGRecorder(p, **options(capacity=1))
    with pytest.raises(BufferError, match="before physical advance"):
        record_accepted_step(heart, None, rec)
    assert not called and ep.time_seconds == 0
    other = projector(tmp_path / "other")
    ep.points = ep.points.flip(0)
    with pytest.raises(ValueError, match="node ordering"):
        other.validate_source(ep)
    assert not called
