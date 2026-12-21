"""Exact fixture specialization, immutable FP64 ABI and scalar C++ parity."""

import pytest
import torch
from cell_fixture_support import cell_fixture_directory


def test_production_specialization_keeps_conservative_release_and_analytic_ghk():
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.electrical.ionic import CellData, IonicPopulation

    path = cell_fixture_directory() / "ohara_epi.bin"
    if not path.is_file():
        pytest.skip("Requires pinned ohara_epi.bin (CARDIOFORGER_CELL_FIXTURES)")
    data = CellData.load(path, "ohara")
    options = {"sr_release_mode": "conservative", "ghk_mode": "analytic"}
    reference = IonicPopulation(data, 8, "cuda", **options)
    candidate = IonicPopulation(data, 8, "cuda", execution_backend="specialized", **options)
    # Include the analytic GHK zero-voltage limit and repeated native updates.
    voltage = torch.linspace(-0.08, 0.04, 8, dtype=torch.float64, device="cuda")
    voltage[3] = 0
    for _ in range(100):
        expected, actual = reference.step(voltage), candidate.step(voltage)
    torch.testing.assert_close(actual, expected, atol=2e-12, rtol=2e-10)
    torch.testing.assert_close(candidate.state, reference.state, atol=2e-12, rtol=2e-10)
    assert torch.isfinite(candidate.state).all()
    before = candidate.state.clone()
    candidate.parameters[0].add_(0.01)
    with pytest.raises(ValueError, match="immutable"):
        candidate.step(voltage)
    assert torch.equal(candidate.state, before)
