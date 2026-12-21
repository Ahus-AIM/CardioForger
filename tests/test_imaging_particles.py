"""Shared particle census (``imaging.particles``) and its MR Lagrangian user."""

import pytest
import torch

from cardioforger.imaging.particles import Census


def test_census_refills_an_empty_half_to_the_target_density():
    mask = torch.ones((8, 8, 8), dtype=torch.bool)
    census = Census(16.0, 0.5, 3, "cpu")
    assert census.edge == 1
    low = torch.zeros(3)
    generator = torch.Generator().manual_seed(0)
    full = torch.rand(16 * 256, 3, generator=generator) * torch.tensor([0.004, 0.008, 0.008])
    new = census.spawn(full, torch.ones(len(full), dtype=torch.bool), mask, low, 0.001)
    upper = new[:, 0] >= 0.004  # the empty half; a Poisson cell of the full half rarely < 8
    assert float(upper.float().mean()) > 0.98
    assert int(upper.sum()) == pytest.approx(16 * 256, rel=0.02)  # 16 per cell on average
    again = Census(16.0, 0.5, 3, "cpu").spawn(
        full, torch.ones(len(full), dtype=torch.bool), mask, low, 0.001
    )
    assert torch.equal(new, again)


def test_cpu_reference_alternative_requires_exact_recorded_environment(monkeypatch):
    import imaging_cpu_goldens

    original = object()
    monkeypatch.setattr(imaging_cpu_goldens, "cpu_environment", lambda: {})
    assert imaging_cpu_goldens.cpu_golden("particles_sum", original) is original


def test_sparse_census_block_larger_than_lumen_has_finite_target():
    from cardioforger.imaging.particles import Census

    census = Census(0.0001, 0.75, 7, "cpu")
    assert census.edge > 25
    own = torch.ones((25, 25, 25), dtype=torch.bool)
    new = census.spawn(
        torch.empty((0, 3), dtype=torch.float64),
        torch.empty(0, dtype=torch.bool),
        own,
        torch.zeros(3, dtype=torch.float64),
        0.001,
    )
    assert new.shape[1] == 3 and torch.isfinite(new).all()
    assert ((new >= 0) & (new < 0.025)).all()
