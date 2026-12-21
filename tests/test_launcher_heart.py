"""The launcher runs the Karlsruhe reference heart only when it is named (--heart karlsruhe)."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from cardioforger.core import main_model

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/run_main_simulation.py"
ENV = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}


def launch(*args):
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args], env=ENV, capture_output=True, text=True
    )


def test_the_launcher_without_a_heart_refuses_and_names_both_routes(tmp_path):
    result = launch("--output", str(tmp_path / "run"), "--dry-run")
    assert result.returncode == 2
    assert result.stdout == ""
    assert not (tmp_path / "run").exists()
    for needed in (
        "Karlsruhe reference heart",
        "data/main-root12",
        "default heart is CT",
        "case 250",
        "ct_mesh.whole_model run --output",
        "--heart karlsruhe",
    ):
        assert needed in result.stderr


def test_the_launcher_takes_no_other_heart_name(tmp_path):
    result = launch("--heart", "250", "--output", str(tmp_path / "run"), "--dry-run")
    assert result.returncode == 2
    assert "invalid choice" in result.stderr


def test_the_launcher_with_the_heart_named_says_which_heart_it_runs(tmp_path):
    result = launch(
        "--heart",
        "karlsruhe",
        "--output",
        str(tmp_path / "run"),
        "--data-dir",
        str(tmp_path / "absent"),
        "--dry-run",
    )
    assert result.returncode == 2  # the data are not there, the heart was accepted
    assert "heart: Karlsruhe reference heart" in result.stderr
    assert "Prepared data not found" in result.stderr


def test_the_heart_choice_enters_no_plan(tmp_path):
    from cardioforger.core.artifacts import data_root
    from cardioforger.core.fidelity import plan_fidelity
    from cardioforger.core.scenarios import DEFAULT_SCENARIO, resolve_scenario

    data = data_root() / main_model.REFERENCE_DATA_VERSION
    if not (data / "main-prepared.json").is_file():
        pytest.skip(f"PackageMissing: {data} (uv run python scripts/data_package.py unpack)")
    output = tmp_path / "run"
    result = launch(
        "--heart", "karlsruhe", "--data-dir", str(data), "--output", str(output), "--dry-run"
    )
    assert result.returncode == 0, result.stderr
    plan = plan_fidelity(
        data,
        output,
        fidelity="full",
        steps=800,
        spin_up_beats=0,
        image_beat=False,
        beat_ms=800,
        coarse_ep=None,
        device="cuda:0",
        spin_up_state=None,
        resume=None,
        electrical_rest_fork=False,
        numerics_config=None,
        scenario=resolve_scenario(DEFAULT_SCENARIO),
        record_detail=None,
        record_interval_ms=None,
        profiles={},
        invalid_deformation="log",
        invalid_deformation_limit=None,
    )
    assert json.loads(result.stdout) == json.loads(json.dumps(plan))
    assert "karlsruhe" not in result.stdout.lower()


def test_the_launcher_without_a_card_refuses_before_any_stage_and_the_dry_run_does_not(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    result = launch(
        "--heart", "karlsruhe", "--data-dir", str(data), "--output", str(tmp_path / "r")
    )
    assert result.returncode == 2
    assert "runs on an NVIDIA GPU" in result.stderr
    assert "CUDA_VISIBLE_DEVICES=''" in result.stderr
    assert "--dry-run" in result.stderr
    assert not (tmp_path / "r").exists()
    planned = launch(
        "--heart",
        "karlsruhe",
        "--data-dir",
        str(data),
        "--output",
        str(tmp_path / "r"),
        "--dry-run",
    )
    assert "NVIDIA" not in planned.stderr  # the dry run goes on to the data check
