"""A driver-free guard must allow unused Torch cache to be reclaimed."""

from contextlib import nullcontext

import pytest
import torch

from cardioforger.imaging.us.realism_propagation import _require_bank_memory


@pytest.mark.parametrize("free_after, accepted", [(2048, True), (900, False)])
def test_guard_reclaims_and_rechecks_without_weakening_margin(monkeypatch, free_after, accepted):
    mib = 1024**2
    reads = iter([900 * mib, free_after * mib])
    calls = []
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (next(reads), 4096 * mib))
    monkeypatch.setattr(torch.cuda, "device", lambda device: nullcontext())
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: calls.append("release"))
    if accepted:
        _require_bank_memory(1024 * mib, "cuda:0")
    else:
        with pytest.raises(RuntimeError, match="no silentphysicsfallback"):
            _require_bank_memory(1024 * mib, "cuda:0")
    assert calls == ["release"]


def test_sufficient_driver_memory_does_not_flush_cache(monkeypatch):
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (2 * 1024**3, 4 * 1024**3))
    monkeypatch.setattr(torch.cuda, "empty_cache", lambda: pytest.fail("unnecessary cache flush"))
    _require_bank_memory(1024**3, "cuda:0")
