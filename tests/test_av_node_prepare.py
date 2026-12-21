"""Prepared AV variants preserve source inputs and make units/localization explicit."""

import hashlib
import json

import numpy as np
import pytest

from cardioforger.electrical.av_node import SENSOR_FILE, default_config_path
from cardioforger.electrical.av_node_prepare import prepare_av_node
from cardioforger.electrical.purkinje import NETWORK_FILE


def test_preparation_preserves_cables_operators_stimuli_and_source_manifest(tmp_path):
    electrical, output = tmp_path / "ep", tmp_path / "variant"
    electrical.mkdir()
    points_mm = np.column_stack([np.linspace(0, 1, 16), np.zeros((16, 2))])
    np.save(electrical / "points.npy", points_mm)
    np.save(electrical / "material.npy", np.full(16, 32))
    np.save(electrical / "stimulation.npy", [[1, -80, 0.8, 0.003, 0]])
    (electrical / "unchanged-operator.bin").write_bytes(b"native operator")
    np.savez(electrical / NETWORK_FILE, points_mm=[[0, 0, 1]], stimulus_nodes=[0])
    network_sha = hashlib.sha256((electrical / NETWORK_FILE).read_bytes()).hexdigest()
    original = json.dumps(
        {
            "activation_sequence": {
                "conduction_system": {"config_name": "test", "network_sha256": network_sha}
            }
        }
    )
    (electrical / "manifest.json").write_text(original)
    # Native mechanical coordinates are metres; sensor selection uses EP mm.
    case = tmp_path / "case.npz"
    original_nodes = (
        np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, -30], [1, 0, -30], [0, 1, -30]]) * 1e-3
    )
    np.savez(
        case,
        original_nodes=original_nodes,
        nodes=original_nodes + np.array([0, 0, 0.1]),  # deliberately different unloaded pose
        triangles=[[0, 1, 2], [3, 4, 5]],
        surface_ids=[132, 133],
    )
    report = prepare_av_node(electrical, case, default_config_path(), output)
    assert report["av_node"]["sensor"]["centre_to_his_mm"] == pytest.approx(1)
    assert report["av_node"]["sensor"]["nodes"] == 16
    assert report["network_sha256"] == network_sha
    for path in electrical.iterdir():
        if path.name != "manifest.json":
            assert (output / path.name).read_bytes() == path.read_bytes()
    assert (electrical / "manifest.json").read_text() == original
    assert not (electrical / SENSOR_FILE).exists()
    with pytest.raises(ValueError, match="new AV-node output"):
        prepare_av_node(electrical, case, default_config_path(), output)
