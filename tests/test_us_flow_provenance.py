"""Saved-flow provenance binds a run by its content (beat manifest hash), not by its path."""

import hashlib
import json

import numpy as np
import pytest

from cardioforger.imaging.us import flow_provenance


class _Series:
    def __init__(self, directory, device):
        self.times = np.array([0.0, 1.0])
        self.group = "full"


def _setup(tmp_path, monkeypatch, *, declared=None, copy_run=True):
    monkeypatch.setattr(flow_provenance, "FlowSeries", _Series)
    source = tmp_path / "source" / "run"
    source.mkdir(parents=True)
    manifest = json.dumps({"provenance": {"case_npz_sha256": "c" * 64}})
    (source / "beat-manifest.json").write_text(manifest)
    run = tmp_path / "prepared" / "run"  # a byte-identical copy at another path
    if copy_run:
        run.mkdir(parents=True)
        (run / "beat-manifest.json").write_text(manifest)
    declared = declared or hashlib.sha256(manifest.encode()).hexdigest()
    flow = tmp_path / "replay"
    flow.mkdir()
    provenance = flow / "metrics.json"
    provenance.write_text(
        json.dumps(
            {
                "source": str(source),
                "source_provenance": {
                    "source_case_sha256": "c" * 64,
                    "source_frame_sha256": {"beat-manifest.json": declared},
                },
            }
        )
    )
    case = tmp_path / "case.npz"
    case.write_bytes(b"x")
    return dict(flow_directory=flow, flow_provenance=provenance, device="cpu", run=run, case=case)


def test_identical_copy_at_another_path_is_accepted(tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    result = flow_provenance.validate_blood_flow(0.1, 0.9, **kwargs)
    assert result["case_sha256"] == "c" * 64


def test_other_manifest_content_is_refused_by_name(tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch, declared="0" * 64)
    with pytest.raises(ValueError, match="does not match the requested source run"):
        flow_provenance.validate_blood_flow(0.1, 0.9, **kwargs)


def test_missing_manifest_hash_is_refused(tmp_path, monkeypatch):
    kwargs = _setup(tmp_path, monkeypatch)
    data = json.loads(kwargs["flow_provenance"].read_text())
    data["source_provenance"]["source_frame_sha256"] = {}
    kwargs["flow_provenance"].write_text(json.dumps(data))
    with pytest.raises(ValueError, match="requires unified manifest and chunk hashes"):
        flow_provenance.validate_blood_flow(0.1, 0.9, **kwargs)
