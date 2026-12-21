"""Restart identity distinguishes material geometry from a matching node count."""

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import LeafletShell, disc_mesh
from cardioforger.components.shell_heart_valves import ShellHeartValves
from cardioforger.valves.shell_identity import (
    shell_geometry_arrays,
    shell_geometry_identity,
)


def test_geometry_identity_detects_same_topology_material_changes():
    mesh = disc_mesh(0.01, rings=2, sectors=8)
    arrays = shell_geometry_arrays(mesh, np.full(len(mesh.vertices), 0.0004))
    original = shell_geometry_identity(arrays)
    copied = {key: value.copy() for key, value in arrays.items()}
    assert shell_geometry_identity(copied) == original
    copied["reference_vertices_m"][0, 2] += 0.0001
    assert shell_geometry_identity(copied) != original
    copied = {key: value.copy() for key, value in arrays.items()}
    copied["triangle_thickness_m"] *= 2
    assert shell_geometry_identity(copied) != original


@pytest.mark.parametrize("field", ["leak_m2", "ramp_s", "contact_refresh_steps"])
def test_new_shell_checkpoints_reject_silent_physical_parameter_changes(field):
    side = ShellHeartValves.__new__(ShellHeartValves)
    side.physical_configuration = {"leak_m2": 0.3e-6, "ramp_s": 0.01, "contact_refresh_steps": 50}
    saved = {"format": 2, "physical_configuration": dict(side.physical_configuration)}
    saved["physical_configuration"][field] *= 2
    with pytest.raises(ValueError, match="physical configuration differs"):
        side.load_state_dict(saved, 0.0)


def test_nonlegacy_geometry_cannot_load_unidentified_sidecar():
    side = ShellHeartValves.__new__(ShellHeartValves)
    side.preset = "v3"
    with pytest.raises(ValueError, match="Nonlegacy shell history"):
        side.load_state_dict({"format": 2}, 0.0)


def test_self_described_export_and_sidecar_bind_the_same_actual_geometry(tmp_path, monkeypatch):
    # This checks serialization only; a no-op runner deliberately performs no physics.
    def runner(model, steps):
        x, v = model.initial_state()
        return lambda: None, x, v, torch.zeros(1, dtype=torch.float64)

    monkeypatch.setattr(LeafletShell, "graph_runner", runner)
    side = ShellHeartValves("cpu", valves=("mitral",), preset="v3")
    pressure = torch.zeros(3, dtype=torch.float64)
    side.advance(pressure, 0.004, 0.0)
    state = side.state_dict(0.004, accepted_pressure_pa_mv_tv_av=pressure)
    summary = side.finalize(tmp_path)
    with np.load(tmp_path / "shell-valves.npz", allow_pickle=False) as saved:
        arrays = {
            key.removeprefix("mitral_"): saved[key]
            for key in saved.files
            if key.startswith("mitral_")
        }
        assert shell_geometry_identity(arrays) == summary["geometry_identities"]["mitral"]
    assert state["geometry_identities"] == summary["geometry_identities"]
    assert state["physical_configuration"] == summary["physical_configuration"]
    side.load_state_dict(state, 0.004)
    state["physical_configuration"]["ramp_s"] *= 2
    with pytest.raises(ValueError, match="physical configuration differs"):
        side.load_state_dict(state, 0.004)
