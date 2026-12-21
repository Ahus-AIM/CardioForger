"""The one-command replay of a CT heart run: paths from the receipt, options from the profile."""

import json

import pytest

from cardioforger.components.ct_mesh import whole_model_replay as W
from cardioforger.core.main_simulation import DEFAULT_PROFILE, _profile


def _receipt(tmp_path, steps=2400):
    real = tmp_path / "real" / "beat"
    real.mkdir(parents=True)
    link = tmp_path / "artifacts" / "beat"
    link.parent.mkdir()
    link.symlink_to(real)
    argv = [
        "python",
        "-m",
        "cardioforger.cli",
        "simulate",
        "--case",
        str(tmp_path / "prep/launch-prepared/mechanics"),
        "--steps",
        str(steps),
        "--coarse-flow",
        str(tmp_path / "valves/coarse-flow.npz"),
        "--passive-valves",
        str(tmp_path / "valves/valves"),
    ]
    seed = {"stage": "seed", "argv": ["x", "--steps", "2"]}
    receipt = {"commands": [seed, {"stage": "coupled", "argv": argv}]}
    path = link.with_name("beat.main-run.json")
    path.write_text(json.dumps(receipt))
    return link, real


def test_command_uses_receipt_paths_resolved_source_and_profile_options(tmp_path):
    link, real = _receipt(tmp_path)
    command = W.replay_argv(link, tmp_path / "out", device="cuda:1")

    def value(name):
        return command[command.index(name) + 1]

    assert command[3] == "connected-flow-replay"
    assert value("--source") == str(real.resolve())  # symlinked run folder is resolved
    assert value("--case") == str(tmp_path / "prep/launch-prepared/mechanics/case.npz")
    assert value("--boundary-geometry") == str(tmp_path / "valves/coarse-flow.npz")
    assert value("--leaflet-directory") == str(tmp_path / "valves/valves")
    assert value("--duration-ms") == "2398" and value("--start-offset-ms") == "0"
    assert value("--device") == "cuda:1"
    assert value("--boundary-iterations") == str(W.BOUNDARY_ITERATIONS)
    for key, expected in _profile(DEFAULT_PROFILE)["replay"]["options"].items():
        assert value(f"--{key}") == str(expected)
    assert value("--heart") == "both" and value("--field-format") == "zarr"


def test_beat_three_window_and_extra_arguments(tmp_path):
    link, _ = _receipt(tmp_path)
    command = W.replay_argv(
        link, tmp_path / "out", start_ms=1600, boundary_iterations=512, extra=["--max-dt-ms", "0.1"]
    )
    assert command[command.index("--duration-ms") + 1] == "798"
    assert command[command.index("--boundary-iterations") + 1] == "512"
    assert command[-2:] == ["--max-dt-ms", "0.1"]


def test_receipt_without_one_coupled_stage_is_refused(tmp_path):
    link, _ = _receipt(tmp_path)
    receipt = link.with_name("beat.main-run.json")
    receipt.write_text(json.dumps({"commands": [{"stage": "seed", "argv": []}]}))
    with pytest.raises(ValueError, match="coupled stage"):
        W.replay_argv(link, tmp_path / "out")


def test_default_replay_has_porous_leaflet_bands_and_the_value_is_recorded(tmp_path):
    """The production replay command (profile options, no porosity option) resolves to G = 1:
    the porous bands are the default, and the resolved value is what the metrics' arguments
    block records (``vars(args)``)."""
    import argparse

    from cardioforger.flow.connected_flow_replay import (
        add_arguments,
        resolve_hydraulic_porosity,
    )

    link, _ = _receipt(tmp_path)
    command = W.replay_argv(link, tmp_path / "out")
    assert "--leaflet-hydraulic-porosity" not in command
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(command[4:])
    assert args.leaflet_hydraulic_porosity is None  # omitted
    assert resolve_hydraulic_porosity(args) == 1.0
    assert vars(args)["leaflet_hydraulic_porosity"] == 1.0
    off = parser.parse_args([*command[4:], "--leaflet-hydraulic-porosity", "0"])
    assert resolve_hydraulic_porosity(off) == 0.0 and vars(off)["leaflet_hydraulic_porosity"] == 0.0
