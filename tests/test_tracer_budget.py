"""Optional postprocessing must stop even when a worker blocks or ignores TERM."""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pytest

from cardioforger.flow.flow_tracers import TracerCloud, VelocityGrid, advance_tracers
from cardioforger.flow.tracer_budget import (
    TracerDeadline,
    TracerDeadlineExceeded,
    supervise_worker,
    validate_wall_budget,
)


def test_blocking_worker_is_killed_with_atomic_frame_preserved(tmp_path):
    script = tmp_path / "blocking.py"
    script.write_text("""
import json, os, signal, sys, time
from pathlib import Path
output = Path(sys.argv[1])
signal.signal(signal.SIGTERM, signal.SIG_IGN)
(output / 'frame.npz.tmp').write_bytes(b'committed particle frame')
os.replace(output / 'frame.npz.tmp', output / 'frame.npz')
(output / 'manifest.worker.tmp').write_text(json.dumps({
    'complete': False, 'frames': [{'file': 'frame.npz', 'time_s': .002}]}))
os.replace(output / 'manifest.worker.tmp', output / 'manifest.json')
(output / 'uncommitted.npz.tmp').write_bytes(b'partial')
time.sleep(5)
""")
    started = time.monotonic()
    result = supervise_worker(
        [sys.executable, str(script), str(tmp_path)],
        output=tmp_path,
        started_s=started,
        wall_budget_s=0.6,
    )
    assert time.monotonic() - started < 0.8
    assert result["complete"] is False
    assert result["stop_reason"] == "wall_budget_exceeded"
    assert result["worker_returncode"] == -9
    assert result["last_complete_frame"] == {"file": "frame.npz", "time_s": 0.002}
    assert (tmp_path / "frame.npz").read_bytes() == b"committed particle frame"
    assert (tmp_path / "uncommitted.npz.tmp").exists()
    assert json.loads((tmp_path / "manifest.json").read_text()) == result


def test_startup_already_exhausted_budget_never_launches_worker(tmp_path):
    result = supervise_worker(
        ["must-not-be-launched"],
        output=tmp_path,
        started_s=time.monotonic() - 1,
        wall_budget_s=0.1,
    )
    assert result["complete"] is False
    assert result["stop_reason"] == "wall_budget_exceeded_before_worker_start"
    assert result["worker_returncode"] is None
    assert result["last_complete_frame"] is None


@pytest.mark.parametrize("budget", [0, -1, 30.001, float("inf"), float("nan")])
def test_budget_cannot_be_disabled_or_exceed_user_maximum(budget):
    with pytest.raises(ValueError, match="at most 30"):
        validate_wall_budget(budget)


def test_fake_clock_stops_integration_at_next_cooperative_checkpoint():
    values = np.zeros((3, 8, 8, 8))
    values[0] = 1
    field = VelocityGrid(values, np.ones((8, 8, 8), bool), [0, 0, 0], 1)
    cloud = TracerCloud.empty()
    cloud.inject([[1, 1, 1]], time_s=0, source="test")
    now, calls = [0.0], [0]
    deadline = TracerDeadline(1, clock=lambda: now[0])

    def sample(points, stamp):
        calls[0] += 1
        if calls[0] == 3:
            now[0] = 1.0
        return field.sample(points)

    with pytest.raises(TracerDeadlineExceeded):
        advance_tracers(
            cloud,
            field,
            field,
            start_s=0,
            end_s=1,
            max_step_s=0.01,
            sample_velocity=sample,
            check_deadline=deadline.check,
        )
    # Exactly the first substep finished. Expiry is not a physical wall exit.
    assert calls[0] == 3
    np.testing.assert_allclose(cloud.position_m, [[1.01, 1, 1]])
    assert cloud.advected_steps[0] == 1
    assert cloud.status[0] == 0
    assert cloud.distance_m[0] == pytest.approx(0.01)


def test_run_keeps_public_api_and_passes_deadline_to_subprocess(tmp_path, monkeypatch):
    import argparse

    import cardioforger.flow.vortical_tracer_replay as replay

    def supervise(command, *, output, started_s, wall_budget_s):
        assert command[:2] == [
            sys.executable,
            str(Path(replay.__file__).with_name("tracer_budget.py")),
        ]
        config = json.loads(Path(command[-1]).read_text())
        assert config["deadline_monotonic_s"] < started_s + wall_budget_s
        assert config["arguments"]["wall_budget_s"] == 30
        assert json.loads((output / "manifest.json").read_text())["complete"] is False
        return {"complete": False, "stop_reason": "test_no_work"}

    monkeypatch.setattr(replay, "supervise_worker", supervise)
    result = replay.run(
        argparse.Namespace(
            fields=tmp_path / "fields", source=tmp_path / "source", output=tmp_path / "output"
        )
    )
    assert result == {"complete": False, "stop_reason": "test_no_work"}


def test_real_worker_entry_honors_expired_deadline_before_reading_fields(tmp_path):
    import subprocess

    config = tmp_path / "worker-config.json"
    config.write_text(
        json.dumps(
            {
                "arguments": {
                    "fields": str(tmp_path / "nonexistent"),
                    "source": str(tmp_path / "nonexistent-source"),
                    "output": str(tmp_path),
                },
                "deadline_monotonic_s": time.monotonic() - 1,
                "started_monotonic_s": time.monotonic(),
            }
        )
    )
    child = subprocess.run(
        [
            sys.executable,
            str(Path(__file__).resolve().parents[1] / "src/cardioforger/flow/tracer_budget.py"),
            "--_worker-config",
            str(config),
        ],
        timeout=3,
        check=False,
    )
    assert child.returncode == 124
    result = json.loads((tmp_path / "manifest.json").read_text())
    assert result["complete"] is False
    assert result["stop_reason"] == "wall_budget_exceeded"
    assert result["frames"] == []
