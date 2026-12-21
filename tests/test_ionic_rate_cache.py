"""Prepared coefficient cache never carries state and rejects corrupt payloads."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_rate_cache import CACHE_ENV


def test_checked_cache_preserves_source_tables_and_outputs_and_rejects_corruption(
    tmp_path, monkeypatch
):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA to qualify prepared coefficient input reuse")
    fixtures = cell_fixture_directory()
    path = fixtures / "ohara_mid.bin"
    if not path.exists():
        pytest.skip("Requires independently exported ionic fixtures")
    monkeypatch.setenv(CACHE_ENV, str(tmp_path))
    data = CellData.load(path, "ohara")

    def population():
        return IonicPopulation(
            data,
            33,
            execution_backend="experimental_voltage_rates_masked",
            sr_release_mode="conservative",
        )

    first, loaded = population(), population()
    a, b = (p.execution_metadata for p in (first, loaded))
    first_cache = a["voltage_rate_table"]["coefficient_cache"]
    loaded_cache = b["voltage_rate_table"]["coefficient_cache"]
    assert not first_cache["hit"] and loaded_cache["hit"]
    assert a["source_sha256"] == b["source_sha256"]
    assert (
        a["voltage_rate_table"]["table_key_sha256"] == b["voltage_rate_table"]["table_key_sha256"]
    )
    assert torch.equal(first.tables, loaded.tables)
    voltage = torch.linspace(-0.10003, 0.10001, 33, device="cuda", dtype=torch.float64)
    for _ in range(20):
        expected, actual = first.step(voltage), loaded.step(voltage)
    torch.testing.assert_close(first.state, loaded.state, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    # A scientifically different payload must not reach the GPU, even if its
    # NPY header and shape remain correct.
    payload = Path(loaded_cache["payload"])
    values = np.load(payload, allow_pickle=False)
    values[0] += 0.01
    with payload.open("wb") as handle:
        np.save(handle, values, allow_pickle=False)
    with pytest.raises(ValueError, match="payload failed"):
        population()
    # Malformed manifest identity is independently rejected before payload use.
    manifest = Path(loaded_cache["manifest"])
    record = json.loads(manifest.read_text())
    record["key_inputs"]["dt_seconds_hex"] = (1.0).hex()
    manifest.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="manifest identity"):
        population()
