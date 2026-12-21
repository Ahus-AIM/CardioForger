"""Exact CPU checkpoint roundtrips without running the cardiac PDE solvers."""

import math
from types import SimpleNamespace

import pytest


def fake_heart(*, feedback=True, contact=True, fill=None):
    torch = pytest.importorskip("torch")

    def values(shape, start):
        value = torch.arange(start, start + math.prod(shape), dtype=torch.float64).reshape(shape)
        return value if fill is None else torch.full_like(value, fill)

    calcium_updates = []
    electrical = SimpleNamespace(
        metadata={"source_sha256": {"mesh": "electrical-mesh-fingerprint"}},
        voltage=values((5,), 50),
        stretch=values((5,), 60),
        steps=201 if fill is None else 0,
        requested_steps=200 if fill is None else 0,
        dt_seconds=0.00001,
        time_seconds=0.00201 if fill is None else 0.0,
        populations=[
            (torch.tensor([0, 2]), SimpleNamespace(state=values((2, 3), 100))),
            (torch.tensor([1, 3, 4]), SimpleNamespace(state=values((3, 4), 200))),
        ],
        _update_calcium=lambda: calcium_updates.append(True),
    )
    boundary = (
        SimpleNamespace(
            matches=torch.tensor([[0, 2, -1], [1, -1, 4]]),
            pair_master=torch.tensor([[0, 1, 2], [2, 3, 4]]),
            pair_slave=torch.tensor([[1, 2, 3], [0, 2, 4]]),
            pair_indices=torch.tensor([[0, 1, 2, 1, 2, 3], [2, 3, 4, 0, 2, 4]]),
            pair_shape=values((2, 3), 300),
            pair_active=torch.tensor([True, False]),
            alpha=7.5e6 if fill is None else 0.0,
            scaling=0.75 if fill is None else 0.0,
        )
        if contact
        else None
    )
    return SimpleNamespace(
        case=SimpleNamespace(
            nodes=torch.zeros(5, 3, dtype=torch.float64),
            metadata={
                "settings_sha256": "settings-fingerprint",
                "source_sha256": {"nodes": "mesh-fingerprint"},
                "constitutive_mode": "energy",
            },
        ),
        electrical=electrical,
        feedback=SimpleNamespace(metadata={"mode": "FULL", "source": "feedback-fingerprint"})
        if feedback
        else None,
        mapping=SimpleNamespace(metadata={"source": "mapping-fingerprint"}),
        contact=boundary,
        runtime_settings_sha256="actual-runtime-settings-fingerprint",
        contact_force_mode="balanced",
        jacobian=values((4, 4), 400),
        calcium_updates=calcium_updates,
        half_step_report=lambda: {"retried_steps": 0, "failed": 0, "events": []},
    )


def accepted_state():
    torch = pytest.importorskip("torch")
    from cardioforger.coupling.coupled import CoupledState
    from cardioforger.mechanics.activation import Land17State
    from cardioforger.mechanics.fem import MechanicalState

    return CoupledState(
        MechanicalState(
            torch.arange(15, dtype=torch.float64).reshape(5, 3),
            torch.arange(15, 30, dtype=torch.float64).reshape(5, 3),
            torch.arange(30, 45, dtype=torch.float64).reshape(5, 3),
            damping=torch.arange(32, dtype=torch.float64).reshape(2, 4, 4),
        ),
        Land17State(torch.arange(30, dtype=torch.float64).reshape(3, 10), 0.002),
        torch.arange(17, dtype=torch.float64),
        torch.tensor([10.326065, 4.55, 4.78, 6.71], dtype=torch.float64),
        0.002,
        True,
        0.405,
    )


def test_background_digest_preserves_activation_fork_provenance(tmp_path):
    import hashlib

    import torch

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from cardioforger.core.checkpoint_hash import background_checkpoint_digest

    source, target = fake_heart(), fake_heart(fill=-999.0)
    source.electrical.metadata["activation_sequence"] = {"name": "source"}
    target.electrical.metadata["activation_sequence"] = {"name": "target"}
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, accepted_state())
    expected = hashlib.sha256(path.read_bytes()).hexdigest()
    with background_checkpoint_digest(path) as digest:
        restored = load_checkpoint(
            path, target, allow_activation_sequence_change=True, checkpoint_digest=digest
        )
    assert target.timestep_fork_provenance["source_checkpoint_sha256"] == expected
    assert torch.equal(target.electrical.voltage, source.electrical.voltage)
    assert torch.equal(restored.activation.values, accepted_state().activation.values)
    assert hashlib.sha256(path.read_bytes()).hexdigest() == expected


def test_changed_checkpoint_is_rejected_before_restoring_state(tmp_path, monkeypatch):
    import torch

    from cardioforger.core import checkpoint
    from cardioforger.core.checkpoint_hash import background_checkpoint_digest

    path = tmp_path / "source.pt"
    checkpoint.save_checkpoint(path, fake_heart(), accepted_state())
    target = fake_heart(fill=-999.0)
    voltage = target.electrical.voltage.clone()
    original = torch.load

    def replace_after_read(*args, **kwargs):
        data = original(*args, **kwargs)
        with path.open("ab") as stream:
            stream.write(b"changed during load")
        return data

    monkeypatch.setattr(checkpoint.torch, "load", replace_after_read)
    with (
        background_checkpoint_digest(path) as digest,
        pytest.raises(ValueError, match="Checkpoint changed"),
    ):
        checkpoint.load_checkpoint(path, target, checkpoint_digest=digest)
    assert torch.equal(target.electrical.voltage, voltage)
    assert target.calcium_updates == []


def test_checkpoint_of_the_removed_native_world_cohort_is_refused_by_name(tmp_path):
    import torch

    from cardioforger.core import checkpoint

    path = tmp_path / "world.pt"
    checkpoint.save_checkpoint(path, fake_heart(), accepted_state())
    data = torch.load(path, weights_only=True)
    data["configuration"] = dict(data["configuration"], native_world_valves={"cohort": "x"})
    torch.save(data, path)
    with pytest.raises(ValueError, match="removed native WORLD"):
        checkpoint.load_checkpoint(path, fake_heart(fill=-999.0))


@pytest.mark.parametrize("hash_execution", ("synchronous", "background"))
def test_checkpoint_exact_full_state_roundtrip(tmp_path, hash_execution):
    from contextlib import nullcontext

    import torch

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from cardioforger.core.checkpoint_hash import background_checkpoint_digest

    original = fake_heart()
    accepted = accepted_state()
    path = tmp_path / "checkpoints" / "accepted.pt"
    save_checkpoint(path, original, accepted)
    assert path.is_file()
    assert not path.with_name(path.name + ".partial").exists()
    raw = torch.load(path, weights_only=True)
    assert raw["damping_factor"] == 0.405
    assert raw["format"] == 2
    assert raw["preloading_finished"] is True
    assert raw["electrical"]["requested_steps"] == 200
    assert raw["electrical"]["steps"] == 201
    assert torch.equal(raw["contact"]["pair_active"], torch.tensor([True, False]))
    restored_heart = fake_heart(fill=-999.0)
    context = (
        background_checkpoint_digest(path) if hash_execution == "background" else nullcontext()
    )
    with context as digest:
        restored = load_checkpoint(path, restored_heart, checkpoint_digest=digest)
    for key in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, key), getattr(accepted.mechanics, key))
    assert torch.equal(restored.activation.values, accepted.activation.values)
    assert restored.activation.time_s == accepted.activation.time_s
    assert torch.equal(restored.circulation, accepted.circulation)
    assert torch.equal(restored.pressure_mmhg, accepted.pressure_mmhg)
    assert restored.time_s == 0.002
    assert restored.preloading_finished is True
    assert restored.damping_factor == 0.405
    assert restored_heart.electrical.steps == 201
    assert restored_heart.electrical.requested_steps == 200
    assert restored_heart.electrical.time_seconds == 201 * 0.00001
    assert restored_heart.calcium_updates == [True]
    for key in ("voltage", "stretch"):
        assert torch.equal(
            getattr(restored_heart.electrical, key), getattr(original.electrical, key)
        )
    for (_, actual), (_, expected) in zip(
        restored_heart.electrical.populations, original.electrical.populations, strict=True
    ):
        assert torch.equal(actual.state, expected.state)
    assert torch.equal(restored_heart.jacobian, original.jacobian)
    for key in (
        "matches",
        "pair_master",
        "pair_slave",
        "pair_indices",
        "pair_shape",
        "pair_active",
    ):
        assert torch.equal(getattr(restored_heart.contact, key), getattr(original.contact, key))
    assert restored_heart.contact.alpha == 7.5e6
    assert restored_heart.contact.scaling == 0.75
    assert restored_heart.run_id == original.run_id
    assert torch.equal(restored_heart.displacement_reference_position, accepted.mechanics.position)
    assert restored_heart.displacement_reference_time_s == accepted.time_s


@pytest.mark.parametrize(
    "mismatch",
    (
        "format",
        "legacy_format",
        "case",
        "runtime_settings",
        "constitutive_mode",
        "contact_force_mode",
        "feedback",
        "population_count",
        "population_shape",
        "population_indices",
        "electrical_metadata",
        "electrical_dt",
        "mapping_metadata",
        "feedback_metadata",
        "contact_missing",
        "contact_extra",
    ),
)
def test_checkpoint_rejects_incompatible_configuration_before_mutation(tmp_path, mismatch):
    import torch

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    path = tmp_path / "accepted.pt"
    source = fake_heart(contact=mismatch != "contact_extra")
    save_checkpoint(path, source, accepted_state())
    target = fake_heart(fill=-999.0, contact=mismatch != "contact_missing")
    if mismatch in ("format", "legacy_format"):
        raw = torch.load(path, weights_only=True)
        raw["format"] = 1 if mismatch == "legacy_format" else 99
        torch.save(raw, path)
    elif mismatch == "case":
        target.case.metadata = {"settings_sha256": "different-settings"}
    elif mismatch == "runtime_settings":
        target.runtime_settings_sha256 = "changed-runtime-settings"
    elif mismatch == "constitutive_mode":
        target.case.metadata["constitutive_mode"] = "upstream"
    elif mismatch == "contact_force_mode":
        target.contact_force_mode = "upstream"
    elif mismatch == "feedback":
        target.feedback = None
    elif mismatch == "population_count":
        target.electrical.populations.pop()
    elif mismatch == "population_shape":
        target.electrical.populations[-1][1].state = torch.full((3, 5), -999.0, dtype=torch.float64)
    elif mismatch == "population_indices":
        target.electrical.populations[0] = (
            torch.tensor([1, 2]),
            target.electrical.populations[0][1],
        )
    elif mismatch == "electrical_metadata":
        target.electrical.metadata = {"source_sha256": {"mesh": "different-electrical-mesh"}}
    elif mismatch == "electrical_dt":
        target.electrical.dt_seconds = 0.00002
    elif mismatch == "mapping_metadata":
        target.mapping.metadata = {"source": "different-mapping"}
    elif mismatch == "feedback_metadata":
        target.feedback.metadata = {"mode": "FULL", "source": "different-feedback"}
    voltage = target.electrical.voltage.clone()
    populations = [population.state.clone() for _, population in target.electrical.populations]
    with pytest.raises(ValueError):
        load_checkpoint(path, target)
    assert torch.equal(target.electrical.voltage, voltage), (
        "rejected restore must not partially replace electrical state"
    )
    assert target.electrical.steps == 0
    assert target.electrical.requested_steps == 0
    for (_, population), previous in zip(target.electrical.populations, populations, strict=True):
        assert torch.equal(population.state, previous)
    assert target.calcium_updates == []


@pytest.mark.parametrize("fmt", ["xml", "json"])
def test_actual_runtime_settings_change_with_same_prepared_case_is_rejected(
    tmp_path, monkeypatch, fmt
):
    import hashlib

    import torch

    import cardioforger.coupling.coupled as module
    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from cardioforger.core.settings_tree import (
        convert_settings_xml,
        settings_fingerprint,
    )

    # Exercise the real constructor's independently supplied XML, without GPU PDE work.
    monkeypatch.setattr(module, "Mechanics", lambda *args, **kwargs: SimpleNamespace())
    monkeypatch.setattr(module, "WholeHeartCirculation", lambda *args, **kwargs: SimpleNamespace())
    path = tmp_path / "settings.xml"
    xml = (
        "<Materials><Mat_30><Land17><Tref>{tref}</Tref></Land17></Mat_30></Materials>"
        "<Plugins><Circulation/></Plugins>"
    )
    path.write_text(xml.format(tref=120))
    if fmt == "json":
        convert_settings_xml(path, tmp_path / "settings.json")
        path = tmp_path / "settings.json"
    fixture = fake_heart(contact=False, feedback=False)
    fixture.case.parameters = torch.zeros((3, 12), dtype=torch.float64)
    fixture.case.parameters[:, 10] = 30
    fixture.case.initial_position = None
    fixture.case.surfaces = {}
    source = module.CoupledHeart(
        fixture.case, fixture.electrical, fixture.mapping, path, contact=False
    )
    assert (
        source.runtime_settings_sha256 == hashlib.sha256(xml.format(tref=120).encode()).hexdigest()
    )  # the JSON keeps the identity of the XML it was converted from
    assert source.runtime_settings_sha256 == settings_fingerprint(path)
    saved = tmp_path / "accepted.pt"
    save_checkpoint(saved, source, accepted_state())
    (tmp_path / "settings.xml").write_text(xml.format(tref=240))
    if fmt == "json":
        convert_settings_xml(tmp_path / "settings.xml", path)
    target_fixture = fake_heart(contact=False, feedback=False, fill=-999.0)
    target = module.CoupledHeart(
        fixture.case, target_fixture.electrical, fixture.mapping, path, contact=False
    )
    assert torch.all(target.activation.parameters["Tref"] == 240)
    assert source.case.metadata == target.case.metadata
    voltage = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="runtime settings"):
        load_checkpoint(saved, target)
    assert torch.equal(target.electrical.voltage, voltage)
    assert target.electrical.steps == 0
    assert not target_fixture.calcium_updates


def test_hemodynamic_tuning_only_enters_the_identity_when_it_differs():
    from types import SimpleNamespace

    from cardioforger.core.checkpoint import hemodynamic_tuning

    native = SimpleNamespace(
        circulation=SimpleNamespace(
            systemic_venous_resistance_override=None, right_valve_inertia_coefficient=6.28
        ),
        contact=SimpleNamespace(minimum_cosine=0.0),
    )
    assert hemodynamic_tuning(native) == {}
    tuned = SimpleNamespace(
        circulation=SimpleNamespace(
            systemic_venous_resistance_override=0.01, right_valve_inertia_coefficient=2.09
        ),
        contact=SimpleNamespace(minimum_cosine=0.1),
    )
    assert hemodynamic_tuning(tuned) == {
        "systemic_venous_resistance": 0.01,
        "right_valve_inertia_coefficient": 2.09,
        "contact_minimum_cosine": 0.1,
    }
