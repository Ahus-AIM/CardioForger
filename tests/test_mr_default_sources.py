"""Source-bound defaults cannot reuse another beat's circulation or omit provenance."""

import copy
import json

import pytest

from cardioforger.imaging.mr import defaults


def test_waveforms_are_reused_only_for_the_same_producer(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()  # a root that exists and can be written
    monkeypatch.setenv("CARDIOFORGER_ARTIFACTS", str(tmp_path / "artifacts"))
    settings = tmp_path / "settings.xml"
    settings.write_text("effective settings")
    calls = []

    def export(run, effective, output):
        calls.append(run)
        assert effective == settings
        output.write_text(json.dumps({"run": str(run)}))

    monkeypatch.setattr(defaults, "export", export)
    template = {"pulmonary": {"waveforms": "@record", "tree_directory": "/prepared/tree"}}
    paths = []
    for name in ("first", "first", "second"):
        run = tmp_path / name
        run.mkdir(exist_ok=True)
        (run / "beat-manifest.json").write_text(
            json.dumps({"provenance": {"run_id": name, "argv": ["--settings", str(settings)]}})
        )
        actual = defaults.bind_sources(copy.deepcopy(template), run=run)
        paths.append(actual["pulmonary"]["waveforms"])
    assert paths[0] == paths[1] and paths[1] != paths[2]
    assert [p.name for p in calls] == ["first", "second"]
    assert template["pulmonary"]["waveforms"] == "@record"


def test_missing_settings_and_failed_export_are_not_cached(tmp_path, monkeypatch):
    (tmp_path / "artifacts").mkdir()  # a root that exists and can be written
    monkeypatch.setenv("CARDIOFORGER_ARTIFACTS", str(tmp_path / "artifacts"))
    manifest = tmp_path / "beat-manifest.json"
    manifest.write_text(json.dumps({"provenance": {"argv": []}}))
    template = {"pulmonary": {"waveforms": "@record", "tree_directory": "/prepared/tree"}}
    with pytest.raises(ValueError, match="effective --settings"):
        defaults.bind_sources(copy.deepcopy(template), run=tmp_path)
    settings = tmp_path / "settings.xml"
    settings.write_text("source")
    manifest.write_text(json.dumps({"provenance": {"argv": ["--settings", str(settings)]}}))

    def fail(*args):
        raise ValueError("missing source circulation")

    monkeypatch.setattr(defaults, "export", fail)
    with pytest.raises(ValueError, match="missing source circulation"):
        defaults.bind_sources(copy.deepcopy(template), run=tmp_path)
    assert not list((tmp_path / "artifacts/cardiac/vessel-waveforms").glob("*.json"))
