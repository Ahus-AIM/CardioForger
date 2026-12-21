"""Parity against actual upstream C++ scalar cells, not a second Python model."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.electrical.ionic import (
    CellData,
    IonicPopulation,
    supported_ionic_timestep,
)


@pytest.mark.parametrize(
    "name,model",
    [
        ("ohara_endo", "ohara"),
        ("ohara_mid", "ohara"),
        ("ohara_epi", "ohara"),
        ("CourtemancheEtAl", "courtemanche"),
        ("CourtemancheEtAl_CT", "courtemanche"),
        ("CourtemancheEtAl_APG", "courtemanche"),
    ],
)
def test_upstream_scalar_reference(name, model):
    root = Path(os.environ.get("CARDIAC_CELL_FIXTURES", "/tmp/karlsruhe-mechanics/work/gpu-cells"))
    if not torch.cuda.is_available() or not (root / f"{name}.bin").exists():
        pytest.skip("Requires CUDA and exported upstream C++ ionic fixtures")
    data = CellData.load(root / f"{name}.bin", model)
    cells = IonicPopulation(data, 8)
    voltage, stretch, stimulus = [
        torch.tensor(data.references[:, j], device="cuda:0") for j in range(3)
    ]
    actual = cells.step(voltage, stimulus, stretch).cpu().numpy()
    np.testing.assert_allclose(actual, data.references[:, 3], atol=2e-14, rtol=2e-12)
    np.testing.assert_allclose(
        cells.state.cpu().numpy().T, data.references[:, 4:], atol=2e-14, rtol=2e-12
    )
    assert cells.calcium.shape == (8,)
    with pytest.raises(ValueError, match="lookup tables"):
        cells.step(dt_seconds=2e-5)


@pytest.mark.parametrize("microseconds", (2.5, 5, 10, 20, 40))
@pytest.mark.parametrize(
    "name,model",
    [
        ("ohara_endo", "ohara"),
        ("ohara_mid", "ohara"),
        ("ohara_epi", "ohara"),
        ("CourtemancheEtAl", "courtemanche"),
        ("CourtemancheEtAl_CT", "courtemanche"),
        ("CourtemancheEtAl_APG", "courtemanche"),
    ],
)
def test_explicit_timestep_against_regenerated_cpp(name, model, microseconds):
    root = Path(os.environ.get("CARDIAC_TIMESTEP_FIXTURES", "/tmp/karlsruhe-ep-dt"))
    path = root / f"cells-{microseconds}us" / f"{name}.bin"
    if not torch.cuda.is_available() or not path.with_suffix(".json").exists():
        pytest.skip("Requires CUDA and timestep-specific pinned C++ fixture exports")
    data = CellData.load(path, model)
    dt = supported_ionic_timestep(microseconds * 1e-6)
    assert data.metadata["dt_seconds"] == dt
    cells = IonicPopulation(data, 8, dt_seconds=dt)
    voltage, stretch, stimulus = [
        torch.tensor(data.references[:, j], device="cuda:0") for j in range(3)
    ]
    actual = cells.step(voltage, stimulus, stretch).cpu().numpy()
    np.testing.assert_allclose(actual, data.references[:, 3], atol=2e-14, rtol=2e-12)
    np.testing.assert_allclose(
        cells.state.cpu().numpy().T, data.references[:, 4:], atol=2e-14, rtol=2e-12
    )
    with pytest.raises(ValueError, match="lookup tables"):
        IonicPopulation(data, 8, dt_seconds=4e-5 if dt != 4e-5 else 1e-5)


@pytest.mark.parametrize("invalid", (0, -1, 1e-6, 3e-5, float("nan"), float("inf")))
def test_unvalidated_ionic_timestep_is_rejected(invalid):
    with pytest.raises(ValueError, match="Supported ionic study timesteps"):
        supported_ionic_timestep(invalid)


def test_fixture_timestep_sidecar_requires_pinned_model_provenance(tmp_path):
    import cardioforger.electrical.ionic as ionic

    model = "courtemanche"
    metadata = json.loads(Path(ionic.__file__).with_name(f"ionic_{model}.json").read_text())
    nparams = len(metadata["parameters"]) + len(metadata["scalar_members"])
    nstates = len(metadata["states"])
    length = nparams + 4000 * len(metadata["tables"]) + nstates + 8 * (4 + nstates)
    path = tmp_path / "fixture.bin"
    np.r_[4000.0, 10.0, 200.0, -0.085, np.zeros(length)].astype("<f8").tofile(path)
    sidecar = {
        "model": model,
        "source_revision": metadata["source_revision"],
        "source_sha256": metadata["source_sha256"],
        "dt_seconds": 2e-5,
    }
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    assert CellData.load(path, model).metadata["dt_seconds"] == 2e-5
    sidecar["source_sha256"] = "different-source"
    path.with_suffix(".json").write_text(json.dumps(sidecar))
    with pytest.raises(ValueError, match="provenance"):
        CellData.load(path, model)


@pytest.mark.parametrize(
    "name", ("CourtemancheEtAl", "CourtemancheEtAl_CT", "CourtemancheEtAl_APG")
)
@pytest.mark.parametrize("microseconds", (5, 20, 40))
def test_regenerated_tables_change_only_exponential_time_factors(name, microseconds):
    root = Path(os.environ.get("CARDIAC_TIMESTEP_FIXTURES", "/tmp/karlsruhe-ep-dt"))
    native_path = root / "cells-10us" / f"{name}.bin"
    path = root / f"cells-{microseconds}us" / f"{name}.bin"
    if not native_path.exists() or not path.exists():
        pytest.skip("Requires timestep-specific pinned C++ fixture exports")
    native, changed = [CellData.load(p, "courtemanche") for p in (native_path, path)]
    np.testing.assert_array_equal(changed.parameters, native.parameters)
    np.testing.assert_array_equal(changed.initial_state, native.initial_state)
    underflow_recovered = 0
    for name, old, new in zip(
        native.metadata["tables"], native.tables, changed.tables, strict=True
    ):
        if name.startswith("exptau_"):
            # Independent C++ InitTable outputs satisfy the analytic relation.
            np.testing.assert_allclose(new, old ** (microseconds / 10), atol=2e-15, rtol=2e-14)
            underflow_recovered += int(((old == 0) & (new > 0)).sum())
        else:
            np.testing.assert_array_equal(new, old)
    if microseconds == 5:
        assert underflow_recovered > 0, (
            "native underflow prevents exact reverse scaling for fine dt"
        )
