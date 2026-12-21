"""Default model selection without CUDA or physical data regeneration."""

import hashlib
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

from cardioforger.core import main_model, main_preparation, main_simulation


def write_model(data, monkeypatch):
    for name in ("electrical-main", "ecg-main"):
        (data / "prepared" / name).mkdir(parents=True)
    record = {
        "schema": 1,
        "status": "complete",
        "model": "thin-ias-v6+conduction-av-v1+aortic-root-v1",
        "anatomy": main_model.ANATOMY,
        "files_sha256": {"prepared/mechanics/case.npz": main_model.CASE_SHA256},
        "aortic_root_design": main_model.ROOT_DESIGN,
        "electrical": "prepared/electrical-main",
        "ecg": "prepared/ecg-main",
    }
    (data / "main-prepared.json").write_text(json.dumps(record))
    valves = data / "prepared/valves"
    valves.mkdir()
    np.savez(
        valves / "aortic.npz",
        metadata=json.dumps(
            {
                "fingerprint": "c6a11c35028fa2ccd20395f842fcccf5c60b4d4b1fb33491c7c56870d7e5e1eb",
                "provenance": {
                    "aortic_root": {"shell_registration": {"template_roll_deg": 129.55748132074328}}
                },
            }
        ),
    )
    local = data / main_model.INPUTS
    local.mkdir()
    hashes = dict(main_model.HASHES)
    for name in ("mechanical-geometry.npz", "placement.json"):
        (local / name).write_bytes(name.encode())
        hashes[name] = hashlib.sha256(name.encode()).hexdigest()
    monkeypatch.setattr(main_model, "HASHES", hashes)
    return record


@pytest.fixture
def model(tmp_path, monkeypatch):
    data = tmp_path / "main-root5"
    write_model(data, monkeypatch)
    return data


def test_default_and_fidelity_profiles_share_accepted_model_settings(model, tmp_path):
    assert main_simulation.FIDELITY_PROFILES["full"] == main_simulation.DEFAULT_PROFILE
    v4 = main_simulation.FULL_ROUNDED_V4
    plans = [main_simulation.plan_main_simulation(model, tmp_path / "run", profile=v4)]
    full, fast = [
        json.loads(path.read_text()) for path in (v4, main_simulation.FIDELITY_PROFILES["fast"])
    ]
    for profile in (full, fast):
        options = profile["run_options"]
        assert options["shell-valve-candidate"] == "shell-img-ch4-root5"
        assert options["shell-aortic-graph-dtype"] == "float32"
        assert options["shell-aortic-steps-per-replay"] == 25
        assert options["shell-aortic-wall-candidates"] == 128
        assert "shell-valves-replace-reduced-gates" in profile["run_flags"]
    plan = plans[0]
    assert plan["model"] == main_model.MODEL
    assert plan["prepared_model"]["model"] != plan["model"]  # Existing data remains untouched.
    assert "@main-model" not in str(plan["commands"])
    assert (
        str(model / main_model.INPUTS / "mechanical-geometry.npz") in plan["commands"][-1]["argv"]
    )
    assert full["run_options"]["voltage-frames-every-ms"] == 1
    assert fast["run_options"]["export-every"] == 10


def test_stale_or_unprepared_data_rejected_but_reference_profile_available(tmp_path):
    with pytest.raises(ValueError, match="main-root12"):
        main_simulation.plan_main_simulation(tmp_path, tmp_path / "out")
    with pytest.raises(ValueError, match="main-root5"):
        main_simulation.plan_main_simulation(
            tmp_path, tmp_path / "v4", profile=main_simulation.FULL_ROUNDED_V4
        )
    plan = main_simulation.plan_main_simulation(
        tmp_path, tmp_path / "old", profile=main_simulation.THIN_IAS_PROFILE
    )
    assert "shell-aortic-geometry" not in str(plan["commands"])


def test_no_opt_in_frontend_uses_the_stack_default(tmp_path, monkeypatch, capsys):
    assert Path("data/main-root12") == main_simulation.REFERENCE_DATA_DIR
    data = tmp_path / "data/main-root12"
    write_model(data, monkeypatch)
    monkeypatch.chdir(tmp_path)
    script = Path(__file__).resolve().parents[1] / "scripts/run_main_simulation.py"
    monkeypatch.setattr(
        sys,
        "argv",
        [str(script), "--heart", "karlsruhe", "--output", str(tmp_path / "run"), "--dry-run"],
    )
    with pytest.raises(SystemExit):
        runpy.run_path(str(script), run_name="__main__")
    assert "requires the main-root12 anatomy" in capsys.readouterr().err
    plan = main_simulation.plan_main_simulation(
        data, tmp_path / "v4", profile=main_simulation.FULL_ROUNDED_V4
    )
    assert plan["model"] == main_model.MODEL


def test_preparation_keeps_historical_root_envelope_and_stages_accepted_assets(
    tmp_path, monkeypatch
):
    from cardioforger.core import aortic_root_prepare

    calls = []
    source, output = tmp_path / "bootstrap", tmp_path / "main-root5"
    envelope = tmp_path / "historical-envelope.npz"

    def unified(data, out, **kwargs):
        assert data == source
        out.mkdir()
        calls.append("unified-IAS-conduction")

    def root(data, out, **kwargs):
        from dataclasses import asdict

        assert kwargs["shell"] == envelope
        assert asdict(kwargs["design"]) == main_model.ROOT_DESIGN
        write_model(out, monkeypatch)
        calls.append("root5-with-historical-envelope")

    monkeypatch.setattr(main_preparation, "prepare_thin_ias_data", unified)
    monkeypatch.setattr(aortic_root_prepare, "prepare_aortic_root_data", root)
    monkeypatch.setattr(
        main_model, "accepted_inputs", lambda: {"native-root-envelope.npz": envelope}
    )
    monkeypatch.setattr(main_model, "verify_inputs", lambda paths: None)
    monkeypatch.setattr(
        main_model, "stage_model_inputs", lambda out: calls.append("accepted-rounded-assets") or {}
    )
    monkeypatch.setattr(
        main_preparation,
        "_files_sha256",
        lambda out: {"prepared/mechanics/case.npz": main_model.CASE_SHA256},
    )
    record = main_preparation.prepare_main_data(source, output)
    assert calls == [
        "unified-IAS-conduction",
        "root5-with-historical-envelope",
        "accepted-rounded-assets",
    ]
    assert record["model"] == main_model.MODEL
    assert main_preparation.read_main_manifest(output)["anatomy"] == main_model.ANATOMY


def test_native_manifest_case_and_root_recipe_cannot_be_replaced(model, tmp_path):
    manifest = model / "main-prepared.json"
    record = json.loads(manifest.read_text())
    record["files_sha256"]["prepared/mechanics/case.npz"] = "other-case"
    manifest.write_text(json.dumps(record))
    v4 = main_simulation.FULL_ROUNDED_V4
    with pytest.raises(ValueError, match="mechanics case"):
        main_simulation.plan_main_simulation(model, tmp_path / "out", profile=v4)
    record["files_sha256"]["prepared/mechanics/case.npz"] = main_model.CASE_SHA256
    record["aortic_root_design"]["sinus_mm"] = 33.0
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="root design"):
        main_simulation.plan_main_simulation(model, tmp_path / "out", profile=v4)
