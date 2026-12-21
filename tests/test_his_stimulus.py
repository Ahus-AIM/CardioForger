"""Self-limiting His stimulus on a small cable: bounded root voltage, unchanged capture."""

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.electrical import conduction, purkinje

FIXTURES = Path(os.environ.get("CARDIAC_EP_CASE", "/tmp/karlsruhe-ep-prepared"))
NODES, STIMULUS = 40, 3
# Physiological O'Hara overshoot is about +40 mV; the old fixed pulse drove the root of
# this cable (and the default baseline's His root, +163 mV) far beyond it.
ROOT_BOUND_V = 0.06


def _network(tmp_path):
    from tests.test_conduction_parameters import CONFIG as config_path

    config = conduction.load_config(config_path)
    sha, _ = conduction.write_network(
        tmp_path,
        points_mm=[[0.5 * k, 0, 0] for k in range(NODES)],
        edges=[[k, k + 1] for k in range(NODES - 1)],
        edge_class=np.zeros(NODES - 1, dtype=int),
        node_class=np.zeros(NODES, dtype=int),
        classes=config["classes"],
        calibration=config["calibration"],
        membrane_capacitance=0.01,
        links=(np.array([], dtype=int), np.array([], dtype=int), np.array([])),
        stimulus_nodes=list(range(STIMULUS)),
        junction_nodes=[],
    )
    metadata = {
        "cell_model": config["cell_model"],
        "network_sha256": sha,
        "stimulus": {"amplitude": -80, "period_s": 0.8, "duration_s": 0.003, "offset_s": 0.002},
    }
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "activation_sequence": {
                    "name": "test",
                    "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
                    "conduction_system": metadata,
                }
            }
        )
    )
    return metadata


def _run(tmp_path, monkeypatch, cutoff):
    monkeypatch.setattr(purkinje, "HIS_STIMULUS_CUTOFF_V", cutoff)
    network = purkinje.PurkinjeNetwork(
        tmp_path,
        _network(tmp_path),
        device="cuda:0",
        dt_seconds=1e-5,
        theta=0.5,
        fixtures=FIXTURES,
    )
    peak = torch.full((NODES,), -1.0, dtype=torch.float64, device="cuda:0")
    for step in range(1, 2501):  # 25 ms
        network.step(step * 1e-5)
        torch.maximum(peak, network.voltage, out=peak)
    return peak.cpu().numpy(), network.last_activation_s.cpu().numpy()


def test_self_limiting_stimulus_bounds_root_and_keeps_capture(tmp_path, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for the cable ionic update")
    if not (FIXTURES / "ohara_endo.bin").exists():
        pytest.skip("Requires CARDIAC_EP_CASE with the pinned ohara_endo.bin fixture")
    (tmp_path / "new").mkdir()
    (tmp_path / "old").mkdir()
    assert purkinje.HIS_STIMULUS_CUTOFF_V == 0.0
    peak, activation = _run(tmp_path / "new", monkeypatch, 0.0)
    old_peak, old_activation = _run(tmp_path / "old", monkeypatch, math.inf)  # fixed pulse
    assert old_peak[:STIMULUS].max() > 0.1  # the old overshoot is reproduced
    assert peak[:STIMULUS].max() < ROOT_BOUND_V
    assert np.isfinite(activation).all()  # the whole cable conducts
    # Capture: identical current until the first node crosses -20 mV (identical crossing
    # time); its neighbors lose the extra drive of an overshooting node by one substep.
    assert activation[0] == old_activation[0]
    assert np.abs(activation[:STIMULUS] - old_activation[:STIMULUS]).max() <= 1.5e-5
    assert np.abs(activation - old_activation).max() < 5e-4
