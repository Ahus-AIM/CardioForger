"""Conductivity forks retain graph, fixtures and state meaning; parameters act causally."""

import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.electrical import conduction
from cardioforger.electrical.conduction_parameters import (
    compatible_state,
    prepare_conduction_parameters,
    state_layout_sha256,
)
from cardioforger.electrical.purkinje import (
    NETWORK_FILE,
    PurkinjeNetwork,
    restore_conduction,
)

CONFIG = Path(conduction.__file__).with_name("configs") / "conduction_system_v1.json"


@pytest.fixture
def prepared(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    config = conduction.load_config(CONFIG)
    sha, _ = conduction.write_network(
        source,
        points_mm=[[0, 0, 0], [1, 0, 0], [2, 0, 0]],
        edges=[[0, 1], [1, 2]],
        edge_class=np.array([1, 2]),
        node_class=np.array([0, 1, 2]),
        classes=config["classes"],
        calibration=config["calibration"],
        membrane_capacitance=0.01,
        links=(np.array([], dtype=int), np.array([], dtype=int), np.array([])),
        stimulus_nodes=[0],
        junction_nodes=[],
    )
    manifest = {
        "activation_sequence": {
            "name": "test",
            "config_sha256": hashlib.sha256(CONFIG.read_bytes()).hexdigest(),
            "conduction_system": {
                "cell_model": config["cell_model"],
                "network_sha256": sha,
                "stimulus": {
                    "amplitude": -80,
                    "period_s": 0.8,
                    "duration_s": 0.003,
                    "offset_s": 0.13,
                },
            },
        }
    }
    (source / "manifest.json").write_text(json.dumps(manifest))
    np.save(source / "stimulation.npy", [[0, -80, 0.8, 0.003, 0]])
    np.savez(source / "av-node.npz", sensor_nodes=np.array([0]))
    return source


def fork(source, output, overrides):
    properties = output.with_suffix(".json")
    properties.write_text(
        json.dumps(
            {
                "schema": 1,
                "provenance": "unit conductivity control",
                "class_velocity_m_s": overrides,
            }
        )
    )
    return prepare_conduction_parameters(source, CONFIG, properties, output)


def test_only_conductance_changes_without_regenerating_geometry(prepared, tmp_path):
    original_manifest = (prepared / "manifest.json").read_bytes()
    report = fork(prepared, tmp_path / "target", {"bundle": 1.2})
    before, after = np.load(prepared / NETWORK_FILE), np.load(tmp_path / "target" / NETWORK_FILE)
    for name in before.files:
        if name != "edge_conductance_s":
            np.testing.assert_array_equal(before[name], after[name])
    assert after["edge_conductance_s"][0] < before["edge_conductance_s"][0]
    assert after["edge_conductance_s"][1] == before["edge_conductance_s"][1]
    for name in ("stimulation.npy", "av-node.npz"):
        assert (tmp_path / "target" / name).read_bytes() == (prepared / name).read_bytes()
    assert (prepared / "manifest.json").read_bytes() == original_manifest
    assert report["cable_parameters"]["changed_arrays"] == ["edge_conductance_s"]


def test_chained_property_change_uses_current_conductivity(prepared, tmp_path):
    first, second = tmp_path / "first", tmp_path / "second"
    one = fork(prepared, first, {"bundle": 1.2})
    two = fork(first, second, {"fascicle": 1.4})
    a, b = np.load(first / NETWORK_FILE), np.load(second / NETWORK_FILE)
    assert a["edge_conductance_s"][0] == b["edge_conductance_s"][0]
    assert a["edge_conductance_s"][1] > b["edge_conductance_s"][1]
    assert one["state_layout_sha256"] == two["state_layout_sha256"]
    assert two["cable_parameters"]["class_velocity_m_s"]["bundle"] == 1.2


@pytest.mark.parametrize("overrides", [{"unknown": 2}, {"bundle": True}, {"bundle": 1.0}])
def test_invalid_or_uncalibrated_velocity_fails_before_output(prepared, tmp_path, overrides):
    with pytest.raises(ValueError):
        fork(prepared, tmp_path / "invalid", overrides)
    assert not (tmp_path / "invalid").exists()


def test_state_compatibility_requires_verified_parent_or_matching_layout():
    target = {
        "network_sha256": "new",
        "state_layout_sha256": "same",
        "cable_parameters": {"source_network_sha256": "old", "source_state_layout_sha256": "same"},
    }
    assert compatible_state(target, {"network_sha256": "old"})
    assert compatible_state(
        target, {"network_sha256": "other-properties", "state_layout_sha256": "same"}
    )
    assert not compatible_state(target, {"network_sha256": "other"})
    assert not compatible_state(
        target, {"network_sha256": "old", "state_layout_sha256": "different"}
    )
    data = {"points_mm": np.array([[0.0, 0, 0]]), "edge_conductance_s": np.array([1.0])}
    model = {"model": "ohara"}
    old = state_layout_sha256(data, model)
    data["edge_conductance_s"] *= 2
    assert state_layout_sha256(data, model) == old
    data["points_mm"][0, 0] += 1
    assert state_layout_sha256(data, model) != old


def test_cuda_property_fork_preserves_states_and_changes_the_operator(prepared, tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for native cable state and operator checks")
    fixtures = Path(os.environ.get("CARDIAC_EP_CASE", "/tmp/karlsruhe-ep-prepared"))
    if not (fixtures / "ohara_endo.bin").exists():
        pytest.skip("Requires CARDIAC_EP_CASE with pinned O'Hara fixture")
    target = tmp_path / "target"
    fork(prepared, target, {"bundle": 1.2, "fascicle": 1.2})

    def network(path):
        meta = json.loads((path / "manifest.json").read_text())["activation_sequence"][
            "conduction_system"
        ]
        return PurkinjeNetwork(
            path, meta, device="cuda:0", dt_seconds=1e-5, theta=0.5, fixtures=fixtures
        )

    old, changed = network(prepared), network(target)
    old.voltage = torch.tensor([-0.08, -0.04, 0.02], dtype=torch.float64, device="cuda:0")
    old.population.state.add_(1e-8)
    saved = old.state_dict()
    assert restore_conduction(SimpleNamespace(conduction=changed), {"conduction": saved})
    torch.testing.assert_close(changed.voltage, old.voltage, atol=0, rtol=0)
    torch.testing.assert_close(changed.population.state, old.population.state, atol=0, rtol=0)
    reaction = old.voltage.clone()
    reference, modified = old._diffuse(reaction), changed._diffuse(reaction)
    assert torch.max(torch.abs(reference - modified)) > 1e-5
    assert float(changed.relative_residual) < 1e-12
    assert changed.state_dict()["state_layout_sha256"] == changed.metadata["state_layout_sha256"]
