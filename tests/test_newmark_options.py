"""Versioned named methods, not configurable unchecked coefficient pairs."""

from dataclasses import FrozenInstanceError

import pytest

from cardioforger.mechanics.newmark_options import NewmarkOptions


@pytest.mark.parametrize("mode,beta", [("upstream", 0.3), ("damped", 0.3025)])
def test_named_coefficients_metadata_roundtrip_and_immutability(mode, beta):
    options = NewmarkOptions(mode)
    assert options.beta == beta and options.gamma == 0.6
    assert NewmarkOptions.from_metadata(options.metadata()) == options
    with pytest.raises(FrozenInstanceError):
        options.mode = "other"


def test_absent_legacy_policy_is_upstream():
    assert NewmarkOptions.from_metadata(None) == NewmarkOptions()


@pytest.mark.parametrize("mode", [None, "", "stable", 0, True, []])
def test_unknown_modes_rejected(mode):
    with pytest.raises(ValueError):
        NewmarkOptions(mode)


@pytest.mark.parametrize(
    "metadata",
    [
        {},
        [],
        "damped",
        {"policy": "newmark-v2", "mode": "damped", "beta": 0.3025, "gamma": 0.6},
        {"policy": "newmark-v1", "mode": "unknown", "beta": 0.3025, "gamma": 0.6},
        {"policy": "newmark-v1", "mode": "upstream", "beta": 0.3025, "gamma": 0.6},
        {"policy": "newmark-v1", "mode": "damped", "beta": float("nan"), "gamma": 0.6},
        {"policy": "newmark-v1", "mode": "damped", "beta": 0.3025, "gamma": True},
        {"policy": "newmark-v1", "mode": "damped", "beta": 0.3025},
        {**NewmarkOptions().metadata(), "extra": 1},
    ],
)
def test_explicit_malformed_policy_rejected(metadata):
    with pytest.raises(ValueError):
        NewmarkOptions.from_metadata(metadata)
