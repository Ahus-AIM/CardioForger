"""Pinned dependency list, native clock, pre-write fallback and immutable rate tables."""

import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_voltage_rates import (
    FIELDS,
    GATES,
    VOLTAGE_RATE_POLICY,
    prepare_voltage_rates,
    voltage_rate_sources,
)


def test_pinned_source_identity_covers_grid_and_prewrite_fallback():
    # Positive synthetic parameters suffice for source/identity checks, not simulation.
    parameters = np.ones(150, np.float64)
    grid, candidate, identity = voltage_rate_sources(parameters)
    assert len(FIELDS) == 35
    assert not {"n", "i_CaMK_fast", "i_CaMK_slow"}.intersection(GATES)
    assert all(
        not any(x in name for x in ("Ca_ss", "Ca_i", "CaMK_active", "lambda")) for name in FIELDS
    )
    assert '"C" __global__ void ionic(' in grid
    assert "ionic_direct(" in candidate and "ionic_table(" in candidate
    wrapper = candidate[candidate.rfind('extern "C" __global__ void ionic(') :]
    assert wrapper.index("value>=0.&&value<=1.") < wrapper.index("if(valid)ionic_table(")
    assert "else ionic_direct(" in wrapper
    assert identity["source_sha256"] == hashlib.sha256(candidate.encode()).hexdigest()
    _, shifted, shifted_identity = voltage_rate_sources(parameters, spacing=0.005)
    assert identity["source_sha256"] != shifted_identity["source_sha256"]
    assert candidate != shifted
    assert identity["coefficient_bytes"] == 40_321_680


def test_voltage_rates_reject_non_native_timestep_before_gpu_work():
    with pytest.raises(ValueError, match="native 10 us"):
        prepare_voltage_rates(SimpleNamespace(metadata={"dt_seconds": 2e-5}), "cuda:0", 2e-5)


@pytest.mark.parametrize("name", ("ohara_endo", "ohara_mid", "ohara_epi"))
@pytest.mark.parametrize("ghk_mode", ("upstream", "analytic"))
def test_rates_match_cuda_at_offgrid_and_fallback_inputs_and_reject_mutation(name, ghk_mode):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for independent rate interpolation qualification")
    fixtures = cell_fixture_directory()
    path = fixtures / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires independently exported upstream ionic fixtures")
    data = CellData.load(path, "ohara")
    options = {"sr_release_mode": "conservative", "ghk_mode": ghk_mode}
    reference = IonicPopulation(
        data, 257, execution_backend="experimental_algebra_pow8_fma", **options
    )
    candidate = IonicPopulation(
        data, 257, execution_backend="experimental_voltage_rates", **options
    )
    voltage = torch.linspace(-0.165, 0.125, 257, device="cuda", dtype=torch.float64)
    stretch = torch.linspace(0.95, 1.15, 257, device="cuda", dtype=torch.float64)
    stimulus = torch.zeros_like(voltage)
    for _ in range(100):
        expected = reference.step(voltage, stimulus, stretch)
        actual = candidate.step(voltage, stimulus, stretch)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-14)
    torch.testing.assert_close(candidate.state, reference.state, rtol=2e-12, atol=2e-14)
    metadata = candidate.execution_metadata
    assert metadata["experimental_arithmetic_policy"] == VOLTAGE_RATE_POLICY
    assert metadata["compiler_options"] == ["--std=c++17", "--fmad=true"]
    assert metadata["voltage_rate_table"]["dt_seconds_hex"] == (1e-5).hex()
    assert metadata["voltage_rate_table"]["stencil"] == [-2, -1, 0, 1, 2, 3]
    assert len(metadata["voltage_rate_table"]["table_key_sha256"]) == 64
    # Out-of-domain input retains the original invalid-voltage sentinel, not a clamp.
    before = candidate.state.clone()
    invalid = candidate.step(torch.ones_like(voltage), stimulus, stretch)
    assert torch.isnan(invalid).all()
    torch.testing.assert_close(candidate.state, before, rtol=0, atol=0)
    # Both in-place changes and replacement invalidate an immutable coefficient table.
    original_table = candidate.tables
    candidate.tables = original_table.clone()
    with pytest.raises(ValueError, match="coefficients are immutable"):
        candidate.step(voltage, stimulus, stretch)
    candidate.tables = original_table
    original_table[0].add_(0.01)
    with pytest.raises(ValueError, match="coefficients are immutable"):
        candidate.step(voltage, stimulus, stretch)
    torch.testing.assert_close(candidate.state, before, rtol=0, atol=0)
