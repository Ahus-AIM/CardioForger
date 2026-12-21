"""Accepted CPU frames remain immutable, bounded and durable before successful return."""

from contextlib import ExitStack
from threading import Event, Thread
from types import SimpleNamespace

import numpy as np
import pytest

from cardioforger.diagnostics.export_writer import FrameWriter


def test_threaded_export_freezes_arrays_and_preserves_numpy_format(tmp_path, monkeypatch):
    import cardioforger.diagnostics.export_writer as module

    entered, release = Event(), Event()
    original = module.np.savez_compressed

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        original(*args, **kwargs)

    monkeypatch.setattr(module.np, "savez_compressed", blocked)
    source = np.arange(18, dtype=np.float64).reshape(6, 3)
    expected = source.copy()
    with FrameWriter() as writer:
        writer.submit(tmp_path / "frame-001601.npz", position=source, time_s=1.601)
        assert entered.wait(2)
        source[:] = -1
        release.set()
    with np.load(tmp_path / "frame-001601.npz") as frame:
        np.testing.assert_array_equal(frame["position"], expected)
        assert frame["position"].dtype == expected.dtype
        assert frame["time_s"].item() == 1.601


def test_outstanding_frames_are_bounded_including_running_work(tmp_path, monkeypatch):
    import cardioforger.diagnostics.export_writer as module

    release, entered, third_returned = Event(), Event(), Event()
    original = module.np.savez_compressed

    def blocked(*args, **kwargs):
        entered.set()
        assert release.wait(2)
        original(*args, **kwargs)

    monkeypatch.setattr(module.np, "savez_compressed", blocked)
    with FrameWriter() as writer:
        writer.submit(tmp_path / "a.npz", x=[0])
        assert entered.wait(2)
        writer.submit(tmp_path / "b.npz", x=[1])

        def submit_third():
            writer.submit(tmp_path / "c.npz", x=[2])
            third_returned.set()

        thread = Thread(target=submit_third)
        thread.start()
        try:
            assert not third_returned.wait(0.05)
            assert len(writer._pending) == 1  # oldest is being awaited, second remains queued
        finally:
            release.set()
            thread.join(2)
        assert third_returned.is_set()
    assert len(list(tmp_path.glob("*.npz"))) == 3


def test_compression_failure_prevents_success_and_remains_visible(tmp_path, monkeypatch):
    import cardioforger.diagnostics.export_writer as module

    def failed(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(module.np, "savez_compressed", failed)
    with pytest.raises(OSError, match="disk full"), FrameWriter() as writer:
        writer.submit(tmp_path / "bad.npz", x=[1])
    assert writer._closed
    with pytest.raises(RuntimeError, match="closed"):
        writer.submit(tmp_path / "late.npz", x=[2])


def test_body_error_is_not_masked_by_delayed_write_error(tmp_path, monkeypatch):
    import cardioforger.diagnostics.export_writer as module

    def failed(*args, **kwargs):
        raise OSError("write failed")

    monkeypatch.setattr(module.np, "savez_compressed", failed)
    with pytest.raises(ValueError, match="simulation failed") as error, FrameWriter() as writer:
        writer.submit(tmp_path / "bad.npz", x=[1])
        raise ValueError("simulation failed")
    assert any("write failed" in note for note in error.value.__notes__)


def test_cli_wrapper_drains_before_success_and_default_starts_no_writer(tmp_path, monkeypatch):
    from cardioforger import cli

    seen, resources = [], []

    def model(args, frame_writer=None, execution_resources=None):
        # simulate() always owns the run's execution resources (shell overlap, EP pipeline).
        resources.append(execution_resources)
        seen.append(frame_writer)
        if frame_writer is not None:
            frame_writer.submit(tmp_path / "accepted.npz", time_s=1.601)
        return 0

    monkeypatch.setattr(cli, "_simulate_with_frame_writer", model)
    assert cli.simulate(SimpleNamespace()) == 0
    assert seen == [None]
    assert cli.simulate(SimpleNamespace(frame_write_execution="threaded")) == 0
    assert (tmp_path / "accepted.npz").is_file()
    assert seen[-1]._closed
    assert len(resources) == 2 and all(isinstance(r, ExitStack) for r in resources)


def test_export_frame_threaded_matches_synchronous_members(tmp_path):
    import torch
    from test_checkpoint import accepted_state, fake_heart

    from cardioforger.diagnostics.export_writer import (
        export_diagnostic_frame as export_frame,
    )

    heart = fake_heart()
    heart.activation = SimpleNamespace(tmax=torch.ones(3), active=torch.ones(3, dtype=torch.bool))
    heart.stretch = lambda position: torch.ones(3)
    state = accepted_state()
    sync, threaded = tmp_path / "sync", tmp_path / "threaded"
    sync.mkdir()
    threaded.mkdir()
    export_frame(sync, heart, state, True)
    with FrameWriter() as writer:
        export_frame(threaded, heart, state, True, writer=writer)
    first, second = next(sync.glob("*.npz")), next(threaded.glob("*.npz"))
    assert first.name == second.name
    with np.load(first) as a, np.load(second) as b:
        assert a.files == b.files
        for key in a.files:
            np.testing.assert_array_equal(a[key], b[key])
            assert a[key].dtype == b[key].dtype
