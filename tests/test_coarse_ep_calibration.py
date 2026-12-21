"""EP options: derived 20 us fixtures, resting skip, coarse selection."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.electrical.electrical_timestep import (
    derive_multiple_timestep_fixtures,
)
from cardioforger.electrical.ep_prepare import CELL_MODELS
from cardioforger.electrical.ionic import CellData

PACKAGE = Path(__file__).resolve().parents[1] / "src/cardioforger/electrical"


def synthetic_fixture(path, model, rng):
    metadata = json.loads((PACKAGE / f"ionic_{model}.json").read_text())
    nparams = len(metadata["parameters"]) + len(metadata["scalar_members"])
    ntables, nstates = len(metadata["tables"]), len(metadata["states"])
    values = np.concatenate(
        [
            [4000, 10, 200, -0.085],
            rng.uniform(0.5, 2.0, nparams),
            rng.uniform(0.0, 1.0, ntables * 4000),
            rng.uniform(0.0, 1.0, nstates),
            rng.uniform(0.0, 1.0, 8 * (4 + nstates)),
        ]
    )
    values.astype("<f8").tofile(path)
    return metadata


def test_derived_fixtures_square_only_timestep_tables(tmp_path):
    rng = np.random.default_rng(0)
    source = tmp_path / "native"
    source.mkdir()
    metadata = {}
    for name, model in sorted(set(CELL_MODELS.values())):
        metadata[name] = synthetic_fixture(source / f"{name}.bin", model, rng)
    report = derive_multiple_timestep_fixtures(source, tmp_path / "derived")
    assert report["CourtemancheEtAl"]["derived_tables"] == 12
    assert report["ohara_endo"]["derived_tables"] == 0
    for name, model in sorted(set(CELL_MODELS.values())):
        native = CellData.load(source / f"{name}.bin", model)
        derived = CellData.load(tmp_path / "derived" / f"{name}.bin", model)
        assert derived.metadata["dt_seconds"] == 2e-5
        np.testing.assert_array_equal(derived.parameters, native.parameters)
        np.testing.assert_array_equal(derived.initial_state, native.initial_state)
        assert np.isnan(derived.references).all()
        for index, table in enumerate(metadata[name]["tables"]):
            expected = (
                native.tables[index] ** 2 if table.startswith("exptau_") else native.tables[index]
            )
            np.testing.assert_array_equal(derived.tables[index], expected)
        sidecar = json.loads((tmp_path / "derived" / f"{name}.json").read_text())
        assert sidecar["derivation"]["multiple"] == 2
    with pytest.raises(ValueError, match="new derived"):
        derive_multiple_timestep_fixtures(source, tmp_path / "derived")


def _fixture_directory():
    for candidate in (
        os.environ.get("CARDIOFORGER_CELL_FIXTURES"),
        Path(__file__).resolve().parents[1] / "data/bootstrap/source/cell-fixtures",
    ):
        if candidate and (Path(candidate) / "ohara_endo.bin").exists():
            return Path(candidate)
    return None


@pytest.mark.parametrize("all_resting", (False, True))
def test_resting_skip_matches_reference_or_freezes_resting_nodes(all_resting):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    fixtures = _fixture_directory()
    if fixtures is None:
        pytest.skip("Requires prepared ionic fixtures (CARDIOFORGER_CELL_FIXTURES)")
    from cardioforger.electrical.ionic import IonicPopulation
    from cardioforger.electrical.resting_skip import (
        RestingPopulation,
        RestingSkipOptions,
    )

    data = CellData.load(fixtures / "ohara_endo.bin", "ohara")
    reference = IonicPopulation(data, 6, "cuda")
    candidate = IonicPopulation(data, 6, "cuda")
    options = RestingSkipOptions(band_mv=1.0, window_ms=0.5 if all_resting else 100.0)
    skip = RestingPopulation(candidate, options, [5], time_s=0.0)
    voltage = reference.voltage.clone()
    stimulation = torch.zeros_like(voltage)
    stimulation[5] = -80.0
    stretch = torch.ones_like(voltage)
    t = 0.001  # beyond the window: every unforced node may rest
    skip.begin_interval()
    before = candidate.state.clone()
    expected = reference.step(voltage, stimulation, stretch).clone()
    actual = skip.step(voltage, stimulation, stretch, t, 0).clone()
    skip.end_interval()
    if all_resting:
        torch.testing.assert_close(actual[:5], voltage[:5], rtol=0, atol=0)
        torch.testing.assert_close(candidate.state[:, :5], before[:, :5], rtol=0, atol=0)
        torch.testing.assert_close(actual[5], expected[5], rtol=0, atol=0)  # forced
        assert skip.report()["skipped_node_steps"] == 5
    else:
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(candidate.state, reference.state, rtol=0, atol=0)
        assert skip.report()["skipped_node_steps"] == 0


def test_extrapolated_guess_keeps_the_solution_within_tolerance_and_saves_iterations(tmp_path):
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from scipy import sparse

    from cardioforger.electrical.electrophysiology import Electrophysiology
    from cardioforger.electrical.ep_linear_fused import (
        ExtrapolatedFusedScalarDiffusionSolve,
        FusedScalarDiffusionSolve,
    )

    n = 400
    mass = sparse.diags([np.ones(n - 1), np.full(n, 4.0), np.ones(n - 1)], [-1, 0, 1]).tocsr()
    stiffness = sparse.diags(
        [-np.ones(n - 1), np.full(n, 2.0), -np.ones(n - 1)], [-1, 0, 1]
    ).tocsr()
    sparse.save_npz(tmp_path / "mass.npz", mass * 1e-9)
    sparse.save_npz(tmp_path / "stiffness.npz", stiffness * 1e-4)
    np.save(tmp_path / "material.npy", np.zeros(n, np.int32))
    np.save(tmp_path / "points.npy", np.zeros((n, 3)))
    np.save(tmp_path / "stimulation.npy", np.zeros((0, 5)))
    (tmp_path / "manifest.json").write_text(
        json.dumps(
            {
                "dt_seconds": 1e-5,
                "theta": 0.5,
                "surface_to_volume": 140000,
                "membrane_capacitance": 0.01,
            }
        )
    )
    ep = Electrophysiology.from_prepared(tmp_path, "cuda:0", diffusion_solver="conditional")
    reference = FusedScalarDiffusionSolve(ep)
    extrapolated = ExtrapolatedFusedScalarDiffusionSolve(ep)
    x = torch.linspace(0, 1, n, device=ep.device, dtype=torch.float64)
    plain, guessed = [], []
    for step in range(6):  # a slowly moving front
        voltage = -0.085 + 0.11 / (1 + torch.exp(-(x - 0.3 - 0.01 * step) / 0.02))
        a, ra, ia = reference.solve(voltage)
        b, rb, ib = extrapolated.solve(voltage)
        assert float(ra) < 1e-10 and float(rb) < 1e-10
        torch.testing.assert_close(b, a, rtol=0, atol=1e-9)
        plain.append(int(ia))
        guessed.append(int(ib))
    assert guessed[0] == plain[0]  # zero increment: identical first start
    assert sum(guessed[2:]) < sum(plain[2:])
