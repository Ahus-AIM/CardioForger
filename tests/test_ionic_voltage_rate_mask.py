"""Exact predicate cache keeps uncertified decisions and ionic arithmetic unchanged."""

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_voltage_rate_mask import (
    MASK_KERNEL,
    masked_rate_source,
)
from cardioforger.electrical.ionic_voltage_rates import voltage_rate_sources


def test_mask_unknown_branch_is_the_exact_existing_validator():
    _, original, identity = voltage_rate_sources(np.ones(150, np.float64))
    identity["table_key_sha256"] = "a" * 64
    count = identity["coefficient_bytes"] // 8
    candidate, proof = masked_rate_source(original, count, identity)
    validator = """  for(int coefficient=0;coefficient<35;++coefficient){
   double value=vrate(tables,coefficient,i,u);
   if(!(value>=0.&&value<=1.)){valid=false;break;}
  }"""
    assert original.count(validator) == candidate.count(validator) == 1
    assert f"tables[{count}LL+i]!=1." in candidate
    assert "fmax(1.,sumabs)" in MASK_KERNEL
    assert "256.*eps*scale" in MASK_KERNEL
    assert proof["unknown"].startswith("Exact original per-query validator")
    with pytest.raises(ValueError, match="pinned per-query"):
        masked_rate_source(original.replace("coefficient<35", "coefficient<34"), count, identity)


@pytest.mark.parametrize("name", ("ohara_endo", "ohara_mid", "ohara_epi"))
def test_native_offgrid_masked_states_are_bitwise_and_mask_view_is_guarded(name):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for exact cache qualification")
    fixtures = cell_fixture_directory()
    path = fixtures / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires independently exported ionic fixtures")
    data = CellData.load(path, "ohara")
    reference = IonicPopulation(
        data, 257, execution_backend="experimental_voltage_rates", sr_release_mode="conservative"
    )
    cached = IonicPopulation(
        data,
        257,
        execution_backend="experimental_voltage_rates_masked",
        sr_release_mode="conservative",
    )
    voltage = torch.linspace(-0.165, 0.125, 257, device="cuda", dtype=torch.float64)
    stretch = torch.linspace(0.95, 1.15, 257, device="cuda", dtype=torch.float64)
    for _ in range(20):
        expected = reference.step(voltage, stretch=stretch)
        actual = cached.step(voltage, stretch=stretch)
    torch.testing.assert_close(cached.state, reference.state, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    identity = cached.execution_metadata["voltage_rate_table"]
    offset = identity["predicate_cache"]["mask_offset_doubles"]
    assert (
        identity["table_key_sha256"]
        == reference.execution_metadata["voltage_rate_table"]["table_key_sha256"]
    )
    assert torch.equal(cached.tables[:offset], reference.tables)
    mask = cached.tables[offset:]
    assert torch.all((mask == 0) | (mask == 1))
    assert identity["predicate_cache"]["safe_intervals"] == int(mask.sum())
    before = cached.state.clone()
    mask[0].copy_(1 - mask[0])
    with pytest.raises(ValueError, match="coefficients are immutable"):
        cached.step(voltage, stretch=stretch)
    torch.testing.assert_close(cached.state, before, rtol=0, atol=0)
