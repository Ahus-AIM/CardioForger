"""A positive cytosolic calcium value must not conceal a negative SR compartment."""

from types import SimpleNamespace

import pytest
import torch

from cardioforger.electrical.ionic_health import ionic_state_health


def test_named_compartment_audit_detects_jsr_without_rejecting_signed_release_flux():
    from cardioforger.electrical.ionic_health import _source_names

    names = list(_source_names("ohara"))
    values = torch.zeros((len(names), 2), dtype=torch.float64)
    values[names.index("Ca_i")] = torch.tensor([0.0001, 0.0002])
    values[names.index("Ca_jsr")] = torch.tensor([0.004, -0.0007])
    values[names.index("J_rel_NP")] = torch.tensor([-0.01, 0.02])
    population = SimpleNamespace(
        data=SimpleNamespace(model="ohara", metadata={"states": names}),
        state=values,
    )
    ep = SimpleNamespace(populations=[(torch.arange(2), population)])
    original = population.state.clone()
    health = ionic_state_health(ep)
    assert health["ionic_concentration_negative_count"] == 1
    assert not health["ionic_compartment_bounds_pass"]
    assert health["ionic_state_bounds"][0]["states"]["Ca_jsr"]["negative_count"] == 1
    torch.testing.assert_close(population.state, original, atol=0, rtol=0)
    population.state[names.index("Ca_jsr"), 1] = 0.002
    assert ionic_state_health(ep)["ionic_compartment_bounds_pass"]


def test_unknown_state_layout_is_not_reported_as_a_successful_audit():
    ep = SimpleNamespace(populations=[(torch.arange(2), SimpleNamespace(state=torch.zeros(3, 2)))])
    with pytest.raises(ValueError, match="named source-model metadata"):
        ionic_state_health(ep)


@pytest.mark.parametrize(
    "model,names", [("unknown", ["mystery"]), ("ohara", ["mystery"]), ("ohara", ["Ca_i", "Ca_jsr"])]
)
def test_unknown_or_incomplete_model_schema_cannot_certify_physical_validity(model, names):
    from cardioforger.electrical.ionic_health import admissibility_counts

    population = SimpleNamespace(
        data=SimpleNamespace(model=model, metadata={"states": names}),
        state=torch.full((len(names), 1), 0.5),
    )
    ep = SimpleNamespace(populations=[(None, population)], voltage=torch.zeros(1))
    activation = SimpleNamespace(values=torch.zeros((1, 10)))
    with pytest.raises(ValueError, match="pinned"):
        ionic_state_health(ep)
    with pytest.raises(ValueError, match="pinned"):
        admissibility_counts(ep, activation)


def _healthy_electrical(*, conduction=True):
    from cardioforger.electrical.ionic_health import _source_names

    def population():
        names = list(_source_names("ohara"))
        return SimpleNamespace(
            data=SimpleNamespace(model="ohara", metadata={"states": names}),
            state=torch.full((len(names), 2), 0.5, dtype=torch.float64),
        )

    electrical = SimpleNamespace(
        populations=[(torch.arange(2), population())], voltage=torch.zeros(2)
    )
    if conduction:
        electrical.conduction = SimpleNamespace(population=population(), voltage=torch.zeros(2))
    return electrical, SimpleNamespace(values=torch.zeros((2, 10)))


@pytest.mark.parametrize(
    "target,value,label",
    [
        ("Ca_jsr", -0.01, "ionic_negative_concentration_count"),
        ("Ca_ss", float("nan"), "ionic_nonfinite_count"),
        ("J_rel_NP", float("inf"), "ionic_nonfinite_count"),
        ("m", 1.1, "ionic_gate_violation_count"),
        ("voltage", float("nan"), "voltage_nonfinite_count"),
    ],
)
def test_conduction_state_and_voltage_are_included_in_acceptance(target, value, label):
    from cardioforger.electrical.ionic_health import (
        ADMISSIBILITY_LABELS,
        admissibility_counts,
        validate_ionic_layout,
    )

    ep, activation = _healthy_electrical()
    validate_ionic_layout(ep)
    assert admissibility_counts(ep, activation).tolist() == [0] * 6
    if target == "voltage":
        ep.conduction.voltage[0] = value
    else:
        names = ep.conduction.population.data.metadata["states"]
        ep.conduction.population.state[names.index(target), 0] = value
    counts = admissibility_counts(ep, activation)
    assert counts.dtype == torch.int64 and counts.shape == (6,)
    assert counts[ADMISSIBILITY_LABELS.index(label)] == 1
    assert counts.sum() == 1
    health = ionic_state_health(ep)
    assert not health["ionic_compartment_bounds_pass"]
    assert [p["scope"] for p in health["ionic_state_bounds"]] == ["tissue", "conduction"]
    if target == "voltage":
        assert health["ionic_voltage_nonfinite_count"] == 1
    else:
        assert health["ionic_state_bounds"][0]["all_finite"]


def test_conduction_unknown_metadata_rejected_before_mutation():
    from cardioforger.electrical.ionic_health import (
        admissibility_counts,
        validate_ionic_layout,
    )

    ep, activation = _healthy_electrical()
    original = ep.conduction.population.state.clone()
    ep.conduction.population.data.metadata["states"][0] = "unknown"
    for audit in (validate_ionic_layout, ionic_state_health):
        with pytest.raises(ValueError, match="pinned"):
            audit(ep)
    with pytest.raises(ValueError, match="pinned"):
        admissibility_counts(ep, activation)
    torch.testing.assert_close(ep.conduction.population.state, original, rtol=0, atol=0)


def test_no_conduction_and_none_conduction_preserve_counts_and_health():
    from cardioforger.electrical.ionic_health import (
        admissibility_counts,
        validate_ionic_layout,
    )

    ep, activation = _healthy_electrical(conduction=False)
    validate_ionic_layout(ep)
    counts, health = admissibility_counts(ep, activation), ionic_state_health(ep)
    ep.conduction = None
    validate_ionic_layout(ep)
    assert torch.equal(admissibility_counts(ep, activation), counts)
    assert ionic_state_health(ep) == health
    assert counts.tolist() == [0] * 6
