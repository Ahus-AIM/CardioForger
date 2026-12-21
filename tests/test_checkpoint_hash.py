"""Background provenance reads retain complete hashes and reject changed inputs."""

import hashlib
from threading import Event
from types import SimpleNamespace

import pytest

from cardioforger.core import checkpoint_hash


def test_hash_overlaps_setup_and_matches_all_file_bytes(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    payload = bytes(range(256)) * 4097
    path.write_bytes(payload)
    entered, release = Event(), Event()
    original = checkpoint_hash._digest

    def blocked(source):
        entered.set()
        assert release.wait(5)
        return original(source)

    monkeypatch.setattr(checkpoint_hash, "_digest", blocked)
    with checkpoint_hash.background_checkpoint_digest(path) as job:
        assert entered.wait(5)
        assert not job.future.done()  # Caller can prepare the model before joining.
        release.set()
        assert job.validate(path) == hashlib.sha256(payload).hexdigest()
    assert job.executor is None


def test_replacement_after_hash_cannot_reuse_provenance(tmp_path):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"same bytes")
    with checkpoint_hash.background_checkpoint_digest(path) as job:
        job.validate(path)
        replacement = tmp_path / "replacement.pt"
        replacement.write_bytes(path.read_bytes())
        replacement.replace(path)
        with pytest.raises(ValueError, match="Checkpoint changed"):
            job.validate(path)


def test_modification_during_hash_is_rejected(tmp_path, monkeypatch):
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"immutable input")
    original = hashlib.file_digest

    def modify(stream, algorithm):
        value = original(stream, algorithm)
        with path.open("ab") as output:
            output.write(b"changed")
        return value

    monkeypatch.setattr(checkpoint_hash.hashlib, "file_digest", modify)
    with (
        checkpoint_hash.background_checkpoint_digest(path) as job,
        pytest.raises(ValueError, match="Checkpoint changed"),
    ):
        job.validate(path)


def test_missing_file_error_and_failed_setup_close_the_worker(tmp_path):
    with (
        checkpoint_hash.background_checkpoint_digest(tmp_path / "missing") as job,
        pytest.raises(FileNotFoundError),
    ):
        job.validate(tmp_path / "missing")
    assert job.executor is None
    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"input")
    with (
        pytest.raises(RuntimeError, match="setup failed"),
        checkpoint_hash.background_checkpoint_digest(path) as job,
    ):
        raise RuntimeError("setup failed")
    assert job.executor is None


def test_no_checkpoint_starts_no_worker_and_unknown_mode_starts_no_model():
    from cardioforger.cli import simulate

    with checkpoint_hash.background_checkpoint_digest(None) as job:
        assert job is None
    with pytest.raises(ValueError, match="Unknown checkpoint hash execution"):
        simulate(SimpleNamespace(checkpoint_hash_execution="unknown"))


def test_background_cli_passes_owned_digest_to_model(tmp_path, monkeypatch):
    from cardioforger import cli

    path = tmp_path / "checkpoint.pt"
    path.write_bytes(b"model input")

    def model(args, *, checkpoint_digest, **kwargs):
        return checkpoint_digest.validate(args.resume)

    monkeypatch.setattr(cli, "_simulate", model)
    assert cli.simulate(SimpleNamespace(checkpoint_hash_execution="background", resume=path)) == (
        hashlib.sha256(path.read_bytes()).hexdigest()
    )
