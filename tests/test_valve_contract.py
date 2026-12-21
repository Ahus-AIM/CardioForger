"""Physical-input identity, structural sensitivity and shared surface outputs."""

import json
from dataclasses import asdict, replace
from types import SimpleNamespace

import pytest
import torch
from test_passive_valves import fixture
from test_valve_integration import fixture_heart

from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
from cardioforger.valves.coarse_valve_hydraulics import projected_valve_aperture
from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions
from cardioforger.valves.valve_contract import (
    ValveParameterSet,
    compatible_material_parameter_fork,
    leaflet_surface_state,
)
from cardioforger.valves.valve_geometry import save_valve_geometry
from cardioforger.valves.valve_system import (
    VALVE_NAMES,
    PassiveValveSystem,
    prepare_valve_system,
)


def prepared_system(tmp_path, *, parameters=None, options=None):
    supplied = {}
    for name in VALVE_NAMES:
        model, source = fixture(name)
        supplied[name] = tmp_path / f"{name}.npz"
        save_valve_geometry(supplied[name], model.definition)
    case = SimpleNamespace(
        nodes=source,
        initial_position=None,
        metadata={"fixture": "parameter-contract"},
        cells=torch.empty((0, 4), dtype=torch.long),
        parameters=torch.empty((0, 11), dtype=torch.float64),
    )
    prepare_valve_system(
        case, tmp_path / "prepared", supplied=supplied, valve_parameters=parameters, options=options
    )
    return PassiveValveSystem(tmp_path / "prepared", case), source


@pytest.mark.parametrize("name", ["aortic", "mitral"])
def test_parameter_change_drives_structural_force_without_changing_coordinates(name):
    model, source = fixture(name, options=PassiveValveOptions(kinematics="unilateral_columns"))
    parameters = ValveParameterSet.prepare(
        model.definition,
        model.options,
        {"young_modulus_pa": 2e6},
        "Synthetic stiffness sensitivity",
    )
    restored = ValveParameterSet.restore(
        json.loads(json.dumps(parameters.metadata)), model.definition
    )
    assert parameters.fingerprint == restored.fingerprint
    stiff = PassiveValveModel(model.definition, options=restored.structural_options(model.options))
    old = model.initial_state()
    state = replace(old, q=old.q + old.q.new_tensor([0.1, 0.01] * model.leaflet_count))
    torch.testing.assert_close(model.vertices(state, source), stiff.vertices(state, source))
    assert stiff.elastic_energy(state, source) > model.elastic_energy(state, source)
    # Stiffness acts in the potential/forces, never by multiplying a display opening.
    context = model._context(source)
    q = state.q
    force = torch.func.grad(lambda q: model._elastic(q, context))(q)
    stiff_force = torch.func.grad(lambda q: stiff._elastic(q, context))(q)
    assert not torch.equal(force, stiff_force)
    assert (
        restored.structural_options(model.options).relative_tolerance
        == model.options.relative_tolerance
    )


@pytest.mark.parametrize("invalid", [{"newton_iterations": 2}, {"leakage_area_m2": 1e-5}])
def test_physical_contract_rejects_numerical_controls_and_unrepresented_defects(invalid):
    model, _ = fixture("aortic")
    with pytest.raises(ValueError, match="Unsupported physical property"):
        ValveParameterSet.prepare(model.definition, model.options, invalid, "Synthetic input")


def test_parameter_contract_owns_input_and_rejects_geometry_mismatch():
    model, _ = fixture("aortic")
    parameter = ValveParameterSet.prepare(model.definition, model.options, {}, "Synthetic input")
    values = dict(parameter.properties)
    copy = replace(parameter, properties=values)
    values["young_modulus_pa"] = 12
    assert copy.fingerprint == parameter.fingerprint
    with pytest.raises(TypeError):
        copy.properties["young_modulus_pa"] = 12
    metadata = parameter.metadata
    metadata["geometry_fingerprint"] = "0" * 64
    with pytest.raises(ValueError, match="geometry or schema"):
        ValveParameterSet.restore(metadata, model.definition)


def test_v2_preparation_is_per_valve_and_exports_hydraulic_surface(tmp_path):
    system, source = prepared_system(
        tmp_path,
        parameters={
            "aortic": {"properties": {"young_modulus_pa": 2e6}, "provenance": "AV experiment"},
            "mitral": {"properties": {"young_modulus_pa": 3e6}, "provenance": "MV experiment"},
        },
    )
    assert system.metadata["format"] == "passive-valve-system-v2"
    states = system.initial_state()
    arrays = system.export_arrays(states, source)
    for name, model, state in zip(VALVE_NAMES, system.models, states, strict=True):
        expected = {"aortic": 2e6, "mitral": 3e6, "tricuspid": 1e6}[name]
        assert model.options.young_modulus_pa == expected
        assert model.options.relative_tolerance == 1e-6
        assert (
            model.configuration_metadata["physical_parameters"]
            == model.physical_parameters.metadata
        )
        vertices, aperture = leaflet_surface_state(model, state, source)
        torch.testing.assert_close(arrays[f"valve_{name}_position_m"], vertices, atol=0, rtol=0)
        hydraulic = projected_valve_aperture(model, state, source)
        for key, value in aperture.items():
            torch.testing.assert_close(hydraulic[key], value, atol=0, rtol=0)
            torch.testing.assert_close(arrays[f"valve_{name}_{key}"], value, atol=0, rtol=0)
        saved_hash = bytes(arrays[f"valve_{name}_parameter_sha256"].tolist()).hex()
        assert saved_hash == model.physical_parameters.fingerprint
    json.dumps(system.identity)


def test_legacy_preparation_keeps_legacy_contract_and_exports(tmp_path):
    system, source = prepared_system(tmp_path)
    assert system.metadata["format"] == "passive-valve-system-v1"
    assert "physical_parameters" not in system.metadata
    assert all("physical_parameters" not in m.configuration_metadata for m in system.models)
    arrays = system.export_arrays(system.initial_state(), source)
    assert not any(key.endswith("surface_schema") for key in arrays)


def test_parameter_identity_change_rejects_existing_history_before_mutation(tmp_path):
    source, state = fixture_heart()
    target, _ = fixture_heart()
    for heart, modulus in ((source, 1e6), (target, 2e6)):
        for model in heart.passive_valves.models:
            model.physical_parameters = ValveParameterSet.prepare(
                model.definition,
                model.options,
                {"young_modulus_pa": modulus},
                "Explicit parameter fork fixture",
            )
        heart.passive_valves.identity["models"] = [
            model.configuration_metadata for model in heart.passive_valves.models
        ]
    path = tmp_path / "accepted.pt"
    save_checkpoint(path, source, state)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match=r"valve|Valve"):
        load_checkpoint(path, target)
    torch.testing.assert_close(target.electrical.voltage, before, atol=0, rtol=0)


def parameterized_heart(*, aortic_modulus=1e6, mitral_modulus=1e6):
    heart, state = fixture_heart()
    system = heart.passive_valves
    parameters = {}
    for index, model in enumerate(system.models):
        modulus = {"aortic": aortic_modulus, "mitral": mitral_modulus}.get(
            model.definition.name, model.options.young_modulus_pa
        )
        parameter = ValveParameterSet.prepare(
            model.definition, model.options, {"young_modulus_pa": modulus}, "Synthetic intervention"
        )
        changed = PassiveValveModel(
            model.definition, options=parameter.structural_options(model.options)
        )
        changed.physical_parameters = parameter
        system.models[index] = changed
        parameters[model.definition.name] = parameter.metadata
    system.metadata = {
        **system.metadata,
        "format": "passive-valve-system-v2",
        "physical_parameters": parameters,
        "mechanical_options": asdict(PassiveValveOptions()),
    }
    system.identity = {
        "preparation": system.metadata,
        "models": [model.configuration_metadata for model in system.models],
    }
    return heart, state


@pytest.mark.parametrize("changed", [{"aortic_modulus": 2e6}, {"mitral_modulus": 2e6}])
def test_explicit_material_fork_preserves_histories_and_survives_restart(tmp_path, changed):
    source, state = parameterized_heart()
    target, _ = parameterized_heart(**changed)
    path = tmp_path / "accepted.pt"
    save_checkpoint(path, source, state)
    restored = load_checkpoint(path, target, allow_passive_valve_parameter_change=True)
    for before, after in zip(state.passive_valves, restored.passive_valves, strict=True):
        torch.testing.assert_close(after.q, before.q, atol=0, rtol=0)
        torch.testing.assert_close(after.velocity, before.velocity, atol=0, rtol=0)
    for key in ("position", "velocity", "acceleration", "damping"):
        torch.testing.assert_close(
            getattr(restored.mechanics, key), getattr(state.mechanics, key), atol=0, rtol=0
        )
    torch.testing.assert_close(restored.circulation, state.circulation, atol=0, rtol=0)
    torch.testing.assert_close(restored.pressure_mmhg, state.pressure_mmhg, atol=0, rtol=0)
    torch.testing.assert_close(target.electrical.voltage, source.electrical.voltage, atol=0, rtol=0)
    for (_, actual), (_, expected) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        torch.testing.assert_close(actual.state, expected.state, atol=0, rtol=0)
    torch.testing.assert_close(restored.activation.values, state.activation.values, atol=0, rtol=0)
    assert restored.time_s == state.time_s
    assert target.electrical.time_seconds == source.electrical.time_seconds
    assert target.run_id != source.run_id
    assert target.jacobian is None
    provenance = target.passive_valve_fork_provenance
    assert provenance["leaflet_coordinates_and_velocities_preserved"]
    assert provenance["source_configuration_sha256"] != provenance["target_configuration_sha256"]
    fork_path = tmp_path / "fork.pt"
    save_checkpoint(fork_path, target, restored)
    resumed, _ = parameterized_heart(**changed)
    continued = load_checkpoint(fork_path, resumed)
    assert resumed.run_id == target.run_id
    assert resumed.passive_valve_fork_provenance == provenance
    torch.testing.assert_close(continued.passive_valves[0].q, restored.passive_valves[0].q)


@pytest.mark.parametrize(
    "valve,key,value",
    [
        ("tricuspid", "young_modulus_pa", 2e6),
        ("aortic", "kinematics", "unilateral_columns"),
        ("mitral", "relative_tolerance", 1e-3),
        ("aortic", "density_kg_m3", 1200.0),
        ("mitral", "contact_penalty_scale", 2.0),
    ],
)
def test_material_fork_cannot_bypass_other_identity_gates(tmp_path, valve, key, value):
    source, state = parameterized_heart()
    target, _ = parameterized_heart()
    # Deliberately change only identity to test refusal before any history mutation.
    index = VALVE_NAMES.index(valve)
    target.passive_valves.identity["models"][index]["options"][key] = value
    assert not compatible_material_parameter_fork(
        source.passive_valves.identity, target.passive_valves.identity
    )
    path = tmp_path / "accepted.pt"
    save_checkpoint(path, source, state)
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target, allow_passive_valve_parameter_change=True)
    torch.testing.assert_close(target.electrical.voltage, before, atol=0, rtol=0)
    assert not hasattr(target, "run_id")


def test_material_contract_migration_from_v1_requires_explicit_fork(tmp_path):
    source, state = parameterized_heart()
    target, _ = parameterized_heart(aortic_modulus=2e6)
    source.passive_valves.metadata.pop("physical_parameters")
    source.passive_valves.metadata["format"] = "passive-valve-system-v1"
    for model in source.passive_valves.models:
        model.physical_parameters = None
    source.passive_valves.identity["models"] = [
        model.configuration_metadata for model in source.passive_valves.models
    ]
    path = tmp_path / "legacy.pt"
    save_checkpoint(path, source, state)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target)
    restored = load_checkpoint(path, target, allow_passive_valve_parameter_change=True)
    torch.testing.assert_close(
        restored.passive_valves[2].q, state.passive_valves[2].q, atol=0, rtol=0
    )


def test_per_instance_passive_numerical_policy_preserves_preparation(tmp_path):
    original, source = prepared_system(tmp_path)
    case = SimpleNamespace(
        nodes=source, initial_position=None, metadata={"fixture": "parameter-contract"}
    )
    configured = PassiveValveSystem(
        tmp_path / "prepared",
        case,
        numerical_policy={
            "groups": {
                "passive_valves": {
                    "newton_iterations": 7,
                    "relative_tolerance": 2e-6,
                    "absolute_tolerance_nm": 3e-10,
                }
            }
        },
    )
    for baseline, changed in zip(original.models, configured.models, strict=True):
        assert changed.options.newton_iterations == 7
        assert changed.options.relative_tolerance == 2e-6
        assert changed.options.absolute_tolerance_nm == 3e-10
        assert baseline.options.newton_iterations == 8
        assert changed.definition.fingerprint() == baseline.definition.fingerprint()
    assert configured.metadata == original.metadata


def test_default_policy_preserves_custom_prepared_newton_budget(tmp_path):
    from cardioforger.core.numerical_policy import resolve_numerical_policy

    original, source = prepared_system(tmp_path, options=PassiveValveOptions(newton_iterations=5))
    case = SimpleNamespace(
        nodes=source, initial_position=None, metadata={"fixture": "parameter-contract"}
    )
    policy = resolve_numerical_policy("simulate")
    configured = PassiveValveSystem(tmp_path / "prepared", case, numerical_policy=policy)
    assert all(model.options.newton_iterations == 5 for model in configured.models)
    assert all(model.options.newton_iterations == 5 for model in original.models)
    assert (
        configured.numerical_policy_snapshot["groups"]["passive_valves"]["newton_iterations"] == 5
    )
    assert policy.groups["passive_valves"]["newton_iterations"] == 8
    assert all(
        entry["newton_iterations"] == 5 for entry in configured.actual_numerical_options.values()
    )
