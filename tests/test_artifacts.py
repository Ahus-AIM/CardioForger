"""External artifact root: repository-relative default, override and older records."""

import subprocess
from pathlib import Path

from cardioforger.core import artifacts
from cardioforger.core.artifacts import artifact_root, recorded_path


def test_default_root_is_primary_checkout_artifacts(monkeypatch):
    monkeypatch.delenv(artifacts.ENVIRONMENT_VARIABLE, raising=False)
    common = subprocess.run(
        ["git", "rev-parse", "--path-format=absolute", "--git-common-dir"],
        cwd=Path(artifacts.__file__).parent,
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert artifact_root() == Path(common).resolve().parent / "artifacts"


def test_environment_override_and_legacy_record_mapping(monkeypatch, tmp_path):
    monkeypatch.setenv(artifacts.ENVIRONMENT_VARIABLE, str(tmp_path))
    assert artifact_root() == tmp_path
    assert recorded_path("/tmp/prepared/case.npz") == Path("/tmp/prepared/case.npz")
    assert recorded_path(Path("relative/run")) == Path("relative/run")
