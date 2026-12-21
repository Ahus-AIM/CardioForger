import json
from argparse import Namespace

import pytest

from cardioforger.imaging import cli_defaults


def test_the_case_is_the_data_of_the_run(tmp_path):
    case = tmp_path / "data/prepared/mechanics"
    case.mkdir(parents=True)
    (case / "case.npz").write_bytes(b"")
    run = tmp_path / "output/run"
    run.mkdir(parents=True)
    (tmp_path / "output/fidelity-run.json").write_text(json.dumps({"data": str(tmp_path / "data")}))
    assert cli_defaults.case_of_run(run) == case


def test_the_output_directory_of_a_launch_is_not_a_record(tmp_path):
    (tmp_path / "run").mkdir()
    (tmp_path / "run/beat-manifest.json").write_text("{}")
    with pytest.raises(SystemExit, match="Did you mean"):
        cli_defaults.resolve("us", Namespace(run=tmp_path))
