"""CLI selection and native insertion history contracts without GPU mechanics."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger import cli


def arguments(tmp_path, *, mode="restart"):
    return SimpleNamespace(
        resume=tmp_path / "checkpoint.pt",
        shell_valves="both",
        device="cuda:0",
        native_shell_bundle=tmp_path / "native-shell-bundle.npz",
        shell_valve_state=mode,
        shell_valve_modulus_factor=1.0,
        shell_mitral_modulus_factor=None,
        shell_valve_leak_mm2=0.3,
        shell_valve_preset="v3",
    )


def test_native_bundle_flag_is_explicit_and_preserved(monkeypatch):
    selected = []
    monkeypatch.setattr(cli, "simulate", lambda args: selected.append(args) or 0)
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(("--" + flag, "/unused"))
    argv.extend(("--native-shell-bundle", "/native.npz", "--shell-valve-state", "restart"))
    assert cli.main(argv) == 0
    assert str(selected[0].native_shell_bundle) == "/native.npz"
    assert selected[0].shell_valve_state == "restart"


def test_native_creation_receives_loaded_accepted_pose_and_time(tmp_path, monkeypatch):
    from cardioforger.components import native_shell_heart

    seen = []

    def constructor(device, **kwargs):
        seen.append((device, kwargs))
        return SimpleNamespace(
            physical_configuration={"native": 1}, initialization_provenance={"experimental": True}
        )

    monkeypatch.setattr(native_shell_heart, "NativeShellHeartValves", constructor)
    heart = SimpleNamespace(coarse_flow=SimpleNamespace(area_override=None))
    state = SimpleNamespace(time_s=0.004, mechanics=SimpleNamespace(position=torch.ones(3, 3)))
    cli.initialize_native_shell_valves(arguments(tmp_path), heart, state)
    assert seen[0][1]["source_positions_m"] is state.mechanics.position
    assert seen[0][1]["initial_time_s"] == 0.004
    assert seen[0][1]["native_state"] is None
    assert seen[0][1]["automatic_frames"] is False
    assert heart.coarse_flow.area_override is not None
    assert heart.native_shell_initialization["mode"] == "new-reference-history"


def test_native_resume_requires_explicit_native_history(tmp_path):
    args = arguments(tmp_path, mode="resume")
    heart = SimpleNamespace(coarse_flow=SimpleNamespace(area_override=None))
    state = SimpleNamespace(time_s=0.004)
    with pytest.raises(ValueError, match="format-3 sidecar"):
        cli.initialize_native_shell_valves(args, heart, state)
    torch.save({"format": 2}, cli.shell_valve_state_path(args.resume))
    with pytest.raises(ValueError, match="format 3"):
        cli.initialize_native_shell_valves(args, heart, state)
    assert heart.coarse_flow.area_override is None


def test_native_resume_passes_format3_state_to_constructor(tmp_path, monkeypatch):
    from cardioforger.components import native_shell_heart

    captured = []

    def constructor(device, **kwargs):
        captured.append(kwargs["native_state"])
        return SimpleNamespace(physical_configuration={}, initialization_provenance=None)

    monkeypatch.setattr(native_shell_heart, "NativeShellHeartValves", constructor)
    args = arguments(tmp_path, mode="resume")
    torch.save({"format": 3, "marker": 7}, cli.shell_valve_state_path(args.resume))
    heart = SimpleNamespace(coarse_flow=SimpleNamespace(area_override=None))
    state = SimpleNamespace(time_s=0.004, mechanics=SimpleNamespace(position=torch.zeros(3, 3)))
    cli.initialize_native_shell_valves(args, heart, state)
    assert captured == [{"format": 3, "marker": 7}]
    assert heart.native_shell_initialization["mode"] == "resume"
