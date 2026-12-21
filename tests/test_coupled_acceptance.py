"""Numerical acceptance tolerances remain explicit, validated and immutable."""

import json
from dataclasses import FrozenInstanceError, asdict

import pytest

from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances


def test_original_acceptance_thresholds_and_explicit_metadata():
    policy = AcceptanceTolerances()
    assert asdict(policy) == {
        "mechanical_relative": 1e-7,
        "cavity_volume_ml": 1e-7,
        "electrical_relative": 2e-10,
    }
    assert policy.metadata() == {"policy": "coupled-acceptance-v1", **asdict(policy)}
    assert json.loads(json.dumps(policy.metadata(), allow_nan=False)) == policy.metadata()


@pytest.mark.parametrize("name", tuple(asdict(AcceptanceTolerances())))
@pytest.mark.parametrize(
    "value", (0, -1, float("inf"), -float("inf"), float("nan"), True, False, "1e-7", None)
)
def test_thresholds_reject_nonpositive_nonfinite_and_nonreal_values(name, value):
    with pytest.raises(ValueError, match=f"{name} must be a finite positive real number"):
        AcceptanceTolerances(**{name: value})


def test_volume_experiment_is_independent_and_has_distinct_policy_identity():
    strict = AcceptanceTolerances()
    relaxed = AcceptanceTolerances(cavity_volume_ml=1e-5)
    assert relaxed.mechanical_relative == strict.mechanical_relative
    assert relaxed.electrical_relative == strict.electrical_relative
    assert relaxed.metadata() != strict.metadata()
    with pytest.raises(FrozenInstanceError):
        relaxed.cavity_volume_ml = 1


def test_policy_normalizes_real_values_and_metadata_is_an_independent_copy():
    policy = AcceptanceTolerances(cavity_volume_ml=1)
    assert type(policy.cavity_volume_ml) is float
    metadata = policy.metadata()
    metadata["cavity_volume_ml"] = 2
    assert policy.cavity_volume_ml == 1.0
