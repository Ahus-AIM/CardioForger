"""Fusion adapter intervention/capture and strict resume contracts, no mechanics run."""

import copy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cardioforger.components.shell_heart_valves import ShellHeartValves


@pytest.fixture
def adapter(monkeypatch):
    from cardioforger.components import shell_commissural_fusion, shell_heart_valves

    events = []

    class Wall:
        def __init__(self):
            self.values = {
                "positions": torch.arange(12, dtype=torch.float64).reshape(4, 3),
                "path_bound": torch.tensor([[0.01, 0.02, 0.03, 0.04]]),
            }

        def state_dict(self):
            return {key: value.clone() for key, value in self.values.items()}

        def load_state_dict(self, values):
            self.values = {key: value.clone() for key, value in values.items()}

    class Operator:
        def __init__(self, spec):
            self.identity = {"law": "test-shared-node-law", "pairs": [[1, 2]], "tag": spec["tag"]}

        def reset_diagnostics(self):
            events.append(("reset_diagnostics",))

        def project_state(self, x, v):
            events.append(("project",))
            projected = []
            for value in (x, v):
                out = value.clone()
                out[:, 1:3] = value[:, 1:3].mean(1, keepdim=True)
                projected.append(out)
            return tuple(projected)

    def prepare(mesh, shell, x, v, spec, *, audit=True):
        events.append(("prepare", audit))
        return Operator(spec), {"initial_projection_applied": False, "audit_requested": audit}

    def runner(shell, block, executor):
        events.append(("capture", block, executor, shell.commissural_fusion is not None))
        shell.native_wall.values["path_bound"].add_(7)  # Capture must not leak cache motion.
        x = torch.full((1, 4, 3), -99.0, dtype=torch.float64)
        return lambda: None, x, x.clone(), torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(shell_commissural_fusion, "prepare_fusion", prepare)
    monkeypatch.setattr(shell_heart_valves, "make_runner", runner)

    def make():
        model = ShellHeartValves.__new__(ShellHeartValves)
        model.device = torch.device("cpu")
        model.rounded_static = {}
        model.preset = "v2r-img-ch4-root5"
        model.modulus_factors = {"aortic": 1.0, "mitral": 0.1}
        model.geometry_identities = {"aortic": "same-AV", "mitral": "same-MV"}
        model.physical_configuration = {
            "rounded_aortic": {"archive_sha256": "same-archive"},
            "valves": {"aortic": {"material": "same"}, "mitral": {"material": "same"}},
        }
        wall = Wall()
        shell = SimpleNamespace(native_wall=wall, commissural_fusion=None)

        def refresh(x):
            events.append(("refresh",))
            wall.values["path_bound"].zero_()

        shell.update_contact_candidates = refresh
        x = torch.arange(12, dtype=torch.float64).reshape(1, 4, 3) / 1000
        v = torch.arange(12, dtype=torch.float64).reshape(1, 4, 3) / 10
        model.valves = {
            "aortic": {
                "shell": shell,
                "mesh": object(),
                "x": x,
                "v": v,
                "block_steps": 5,
                "snapshot": (x.clone(), v.clone()),
            },
            "mitral": {
                "x": x.clone() + 1,
                "v": v.clone() + 1,
                "snapshot": (x.clone() + 1, v.clone() + 1),
            },
        }
        model.last_time_s = model.resume_time_s = model.resume_pressure = None
        model.resume_pressure_is_accepted = False
        model.elapsed_s = 1.598
        model.rows = []
        model._measure = lambda: None
        return model

    def state(model):
        return {
            "format": 2,
            "time_s": 1.6,
            "elapsed_s": 1.598,
            "preset": model.preset,
            "valves": list(model.valves),
            "modulus_factors": dict(model.modulus_factors),
            "physical_configuration": copy.deepcopy(model.physical_configuration),
            "geometry_identities": dict(model.geometry_identities),
            "x": {key: value["x"].clone() for key, value in model.valves.items()},
            "v": {key: value["v"].clone() for key, value in model.valves.items()},
            "accepted_pressure_pa_mv_tv_av": torch.tensor([10, 20, -30.0], dtype=torch.float64),
            "rounded_wall_state": model.valves["aortic"]["shell"].native_wall.state_dict(),
        }

    return SimpleNamespace(make=make, state=state, events=events)


def test_activation_requires_strict_original_resume_and_rounded_av(adapter):
    model = adapter.make()
    with pytest.raises(ValueError, match="strictly loaded"):
        model.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)
    assert not adapter.events
    model.rounded_static = None
    with pytest.raises(ValueError, match="rounded"):
        model.configure_aortic_commissural_fusion({"tag": "A"})


def test_intervention_projects_explicitly_before_capture_preserving_other_histories(adapter):
    model = adapter.make()
    original = adapter.state(model)
    model.load_state_dict(original, 1.6)
    mv_entry = model.valves["mitral"]
    mv_x, mv_v = mv_entry["x"].clone(), mv_entry["v"].clone()
    audit = model.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)
    assert adapter.events[:2] == [("prepare", True), ("project",)]
    assert [event[1] for event in adapter.events if event[0] == "capture"] == [5, 1]
    assert all(event[3] for event in adapter.events if event[0] == "capture")
    assert adapter.events[-2:] == [("refresh",), ("reset_diagnostics",)]
    entry = model.valves["aortic"]
    for key in ("x", "v"):
        torch.testing.assert_close(entry[key][:, 1], entry[key][:, 2], atol=0, rtol=0)
        torch.testing.assert_close(
            entry[key][:, [0, 3]], original[key]["aortic"][:, [0, 3]], atol=0, rtol=0
        )
    torch.testing.assert_close(entry["snapshot"][0], entry["x"], atol=0, rtol=0)
    torch.testing.assert_close(entry["snapshot"][1], entry["v"], atol=0, rtol=0)
    torch.testing.assert_close(
        entry["wall_snapshot"]["path_bound"], torch.zeros((1, 4)), atol=0, rtol=0
    )
    assert model.valves["mitral"] is mv_entry
    torch.testing.assert_close(mv_entry["x"], mv_x, atol=0, rtol=0)
    torch.testing.assert_close(mv_entry["v"], mv_v, atol=0, rtol=0)
    assert model.elapsed_s == 1.598 and model.resume_time_s == 1.6
    torch.testing.assert_close(
        model.resume_pressure, original["accepted_pressure_pa_mv_tv_av"], atol=0, rtol=0
    )
    assert audit["fusion"]["initial_projection_applied"] is True
    assert audit["source_configuration"] == original["physical_configuration"]
    assert audit["target_configuration"]["valves"] == original["physical_configuration"]["valves"]
    with pytest.raises(ValueError, match="already configured"):
        model.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)


def test_same_law_resume_configures_without_onset_audit_or_projection_then_loads_strictly(adapter):
    original = adapter.make()
    original.load_state_dict(adapter.state(original), 1.6)
    original.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)
    saved = adapter.state(original)
    target = adapter.make()
    before = adapter.state(target)
    adapter.events.clear()
    target.configure_aortic_commissural_fusion({"tag": "A"}, activate=False)
    assert adapter.events[0] == ("prepare", False)
    assert not any(event[0] in ("project", "refresh") for event in adapter.events)
    for key in ("x", "v"):
        torch.testing.assert_close(
            target.valves["aortic"][key], before[key]["aortic"], atol=0, rtol=0
        )
    target.load_state_dict(saved, 1.6)
    for valve in ("aortic", "mitral"):
        for key in ("x", "v"):
            torch.testing.assert_close(target.valves[valve][key], saved[key][valve], atol=0, rtol=0)
    for key, value in saved["rounded_wall_state"].items():
        torch.testing.assert_close(
            target.valves["aortic"]["shell"].native_wall.state_dict()[key], value, atol=0, rtol=0
        )


@pytest.mark.parametrize("wrong_spec", [None, {"tag": "B"}])
def test_missing_or_wrong_fusion_spec_cannot_resume_fused_history(adapter, wrong_spec):
    original = adapter.make()
    original.load_state_dict(adapter.state(original), 1.6)
    original.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)
    saved = adapter.state(original)
    target = adapter.make()
    if wrong_spec:
        target.configure_aortic_commissural_fusion(wrong_spec, activate=False)
    before = target.valves["aortic"]["x"].clone()
    with pytest.raises(ValueError, match="physical configuration"):
        target.load_state_dict(saved, 1.6)
    torch.testing.assert_close(target.valves["aortic"]["x"], before, atol=0, rtol=0)


def test_cli_fusion_is_opt_in_and_passed_as_a_path_without_launching(monkeypatch):
    from cardioforger import cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(["--" + flag, "/unused"])
    assert cli.main(argv) == 0 and captured[-1].shell_aortic_commissural_fusion is None
    assert cli.main([*argv, "--shell-aortic-commissural-fusion", "fusion.json"]) == 0
    assert captured[-1].shell_aortic_commissural_fusion == Path("fusion.json")


@pytest.mark.parametrize("defect", ["x", "v", "float32"])
def test_fused_resume_rejects_noncoincident_or_reduced_precision_state_before_copy(adapter, defect):
    original = adapter.make()
    original.load_state_dict(adapter.state(original), 1.6)
    original.configure_aortic_commissural_fusion({"tag": "A"}, activate=True)
    saved = adapter.state(original)
    if defect == "float32":
        saved["x"]["aortic"] = saved["x"]["aortic"].float()
    else:
        saved[defect]["aortic"][0, 1, 0] += 2**-40
    target = adapter.make()
    target.configure_aortic_commissural_fusion({"tag": "A"}, activate=False)
    before = adapter.state(target)
    with pytest.raises(ValueError, match="exact FP64 coincident x/v"):
        target.load_state_dict(saved, 1.6)
    for valve in ("aortic", "mitral"):
        for key in ("x", "v"):
            torch.testing.assert_close(
                target.valves[valve][key], before[key][valve], rtol=0, atol=0
            )
    for key, value in before["rounded_wall_state"].items():
        torch.testing.assert_close(
            target.valves["aortic"]["shell"].native_wall.state_dict()[key], value, rtol=0, atol=0
        )
