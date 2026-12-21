"""Portable checkpoint/export regressions for optional structural leaflets."""

import copy
import hashlib
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_checkpoint import accepted_state, fake_heart
from test_valve_geometry import source_ring

from cardioforger.core.checkpoint import (
    configuration_identity,
    load_checkpoint,
    save_checkpoint,
)
from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveState
from cardioforger.valves.valve_geometry import prepare_template_valve
from cardioforger.valves.valve_system import COUPLING, VALVE_NAMES, PassiveValveSystem


def small_system(*, thickness_m=0.00065):
    """Use real models and state handling; avoid external source-file preparation."""
    source, ring = source_ring()
    system = PassiveValveSystem.__new__(PassiveValveSystem)
    system.models = []
    for name in VALVE_NAMES:
        geometry = prepare_template_valve(
            name,
            source,
            ring,
            [0, 0, 1],
            radial_rows=2,
            segments_per_leaflet=4,
            thickness_m=thickness_m,
            chord_root_source_ids=(
                None if name == "aortic" else np.arange(32, 35 if name == "tricuspid" else 34)
            ),
        )
        system.models.append(PassiveValveModel(geometry))
    system.metadata = {"coupling": COUPLING, "fixture": "portable three-valve geometry"}
    system.identity = {
        "preparation": system.metadata,
        "models": [model.configuration_metadata for model in system.models],
    }
    system.last_diagnostics = None
    system.backend = "eager"
    system._graph_runner = None
    return system, torch.tensor(source, dtype=torch.float64)


def fixture_heart(*, enabled=True, fill=None, thickness_m=0.00065):
    system, reference = small_system(thickness_m=thickness_m)
    heart = fake_heart(fill=fill)
    heart.case.nodes = reference.clone()
    heart.case.initial_position = reference.clone()
    heart.passive_valves = system if enabled else None
    state = accepted_state()
    native = replace(
        state.mechanics,
        position=reference + reference.new_tensor([0.001, -0.002, 0.003]),
        velocity=torch.arange(reference.numel(), dtype=torch.float64).reshape_as(reference) / 100,
        acceleration=torch.arange(reference.numel(), dtype=torch.float64).reshape_as(reference)
        / 10,
    )
    leaflets = tuple(
        PassiveValveState(
            torch.arange(model.dofs, dtype=torch.float64) * 0.01 + 0.03,
            torch.arange(model.dofs, dtype=torch.float64) * 0.3 - 0.5,
        )
        for model in system.models
    )
    state = replace(state, mechanics=native, passive_valves=leaflets if enabled else None)
    heart.activation = SimpleNamespace(
        tmax=torch.full((3,), 1000.0, dtype=torch.float64),
        active=torch.tensor([True, False, True]),
    )
    heart.stretch = lambda _: torch.tensor([1.01, 1.02, 1.03], dtype=torch.float64)
    return heart, state


def assert_old_histories_equal(target, source, restored, original):
    for name in ("position", "velocity", "acceleration", "damping"):
        assert torch.equal(getattr(restored.mechanics, name), getattr(original.mechanics, name))
    assert torch.equal(restored.activation.values, original.activation.values)
    assert restored.activation.time_s == original.activation.time_s
    assert torch.equal(restored.circulation, original.circulation)
    assert torch.equal(restored.pressure_mmhg, original.pressure_mmhg)
    for name in ("time_s", "preloading_finished", "damping_factor"):
        assert getattr(restored, name) == getattr(original, name)
    for name in ("voltage", "stretch"):
        assert torch.equal(getattr(target.electrical, name), getattr(source.electrical, name))
    for name in ("steps", "requested_steps", "time_seconds"):
        assert getattr(target.electrical, name) == getattr(source.electrical, name)
    for (_, actual), (_, expected) in zip(
        target.electrical.populations, source.electrical.populations, strict=True
    ):
        assert torch.equal(actual.state, expected.state)
    for name, expected in vars(source.contact).items():
        actual = getattr(target.contact, name)
        assert (
            torch.equal(actual, expected)
            if isinstance(expected, torch.Tensor)
            else actual == expected
        )
    assert torch.equal(target.jacobian, source.jacobian)
    assert torch.equal(target.displacement_reference_position, original.mechanics.position)
    assert target.displacement_reference_time_s == original.time_s


def target_snapshot(heart):
    return {
        "voltage": heart.electrical.voltage.clone(),
        "stretch": heart.electrical.stretch.clone(),
        "populations": [p.state.clone() for _, p in heart.electrical.populations],
        "jacobian": heart.jacobian.clone(),
        "contact": copy.deepcopy(vars(heart.contact)),
    }


def assert_target_unmodified(heart, snapshot):
    assert torch.equal(heart.electrical.voltage, snapshot["voltage"])
    assert torch.equal(heart.electrical.stretch, snapshot["stretch"])
    for (_, population), previous in zip(
        heart.electrical.populations, snapshot["populations"], strict=True
    ):
        assert torch.equal(population.state, previous)
    assert heart.electrical.steps == 0 and heart.electrical.requested_steps == 0
    assert heart.electrical.time_seconds == 0
    assert not heart.calcium_updates
    assert torch.equal(heart.jacobian, snapshot["jacobian"])
    assert not hasattr(heart, "run_id")
    for name, previous in snapshot["contact"].items():
        actual = getattr(heart.contact, name)
        assert (
            torch.equal(actual, previous)
            if isinstance(previous, torch.Tensor)
            else actual == previous
        )


def test_disabled_valves_leave_baseline_configuration_and_checkpoint_payload_unchanged(tmp_path):
    source = fake_heart()
    legacy = configuration_identity(source)
    source.passive_valves = None
    assert configuration_identity(source) == legacy
    assert "passive_valves" not in legacy
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, accepted_state())
    raw = torch.load(path, weights_only=True)
    assert "passive_valves" not in raw
    assert "passive_valve_fork_provenance" not in raw
    target = fake_heart(fill=-999)
    target.passive_valves = None
    restored = load_checkpoint(path, target)
    assert restored.passive_valves is None
    assert target.run_id == source.run_id
    assert torch.equal(target.jacobian, source.jacobian)


def test_all_three_enabled_valve_histories_checkpoint_roundtrip_exactly(tmp_path):
    source, original = fixture_heart()
    path = tmp_path / "valves.pt"
    save_checkpoint(path, source, original)
    raw = torch.load(path, weights_only=True)
    assert tuple(raw["passive_valves"]) == VALVE_NAMES
    target, _ = fixture_heart(fill=-999)
    restored = load_checkpoint(path, target)
    assert_old_histories_equal(target, source, restored, original)
    for actual, expected in zip(restored.passive_valves, original.passive_valves, strict=True):
        assert torch.equal(actual.q, expected.q)
        assert torch.equal(actual.velocity, expected.velocity)
        assert actual.q.data_ptr() != expected.q.data_ptr()
    assert target.run_id == source.run_id
    assert not hasattr(target, "passive_valve_fork_provenance")


@pytest.mark.parametrize("allow_initialization", [False, True])
def test_geometry_mismatch_rejects_before_replacing_electrical_state(
    tmp_path, allow_initialization
):
    source, state = fixture_heart()
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, state)
    target, _ = fixture_heart(fill=-999, thickness_m=0.0007)
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target, allow_passive_valve_initialization=allow_initialization)
    assert_target_unmodified(target, snapshot)


@pytest.mark.parametrize(
    "corruption", ["missing_valve", "missing_velocity", "shape", "nan", "dtype"]
)
def test_malformed_leaflet_history_rejects_before_any_ep_mutation(tmp_path, corruption):
    source, state = fixture_heart()
    path = tmp_path / "source.pt"
    save_checkpoint(path, source, state)
    raw = torch.load(path, weights_only=True)
    if corruption == "missing_valve":
        raw["passive_valves"].pop("aortic")
    elif corruption == "missing_velocity":
        raw["passive_valves"]["mitral"].pop("velocity")
    elif corruption == "shape":
        raw["passive_valves"]["mitral"]["q"] = torch.zeros(17, dtype=torch.float64)
    elif corruption == "nan":
        raw["passive_valves"]["aortic"]["q"][1] = torch.nan
    else:
        raw["passive_valves"]["mitral"]["q"] = raw["passive_valves"]["mitral"]["q"].float()
    torch.save(raw, path)
    target, _ = fixture_heart(fill=-999)
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError):
        load_checkpoint(path, target)
    assert_target_unmodified(target, snapshot)


def test_legacy_checkpoint_requires_explicit_initialization_and_preserves_heart_histories(tmp_path):
    source, original = fixture_heart(enabled=False)
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, original)
    source_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    target, _ = fixture_heart(fill=-999)
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="explicit experimental fork"):
        load_checkpoint(path, target)
    assert_target_unmodified(target, snapshot)
    restored = load_checkpoint(path, target, allow_passive_valve_initialization=True)
    assert_old_histories_equal(target, source, restored, original)
    assert target.run_id != source.run_id
    for state in restored.passive_valves:
        assert torch.count_nonzero(state.q) == 0
        assert torch.count_nonzero(state.velocity) == 0
    provenance = target.passive_valve_fork_provenance
    assert provenance["source_checkpoint_sha256"] == source_hash
    assert provenance["source_run_id"] == source.run_id
    assert provenance["start_time_s"] == original.time_s
    assert provenance["heart_histories_and_clocks_preserved"]
    assert hashlib.sha256(path.read_bytes()).hexdigest() == source_hash
    fork = tmp_path / "fork.pt"
    save_checkpoint(fork, target, restored)
    resumed, _ = fixture_heart(fill=-888)
    resumed_state = load_checkpoint(fork, resumed)
    assert resumed.run_id == target.run_id
    assert resumed.passive_valve_fork_provenance == provenance
    for actual, expected in zip(resumed_state.passive_valves, restored.passive_valves, strict=True):
        assert torch.equal(actual.q, expected.q)
        assert torch.equal(actual.velocity, expected.velocity)


def test_initialization_permission_cannot_authorize_other_runtime_changes(tmp_path):
    source, state = fixture_heart(enabled=False)
    path = tmp_path / "baseline.pt"
    save_checkpoint(path, source, state)
    target, _ = fixture_heart(fill=-999)
    target.runtime_settings_sha256 = "unauthorized-different-settings"
    snapshot = target_snapshot(target)
    with pytest.raises(ValueError, match="runtime settings"):
        load_checkpoint(path, target, allow_passive_valve_initialization=True)
    assert_target_unmodified(target, snapshot)


def test_equilibrium_initialization_uses_accepted_heart_before_mutation(tmp_path):
    source, original = fake_heart(), accepted_state()
    path = tmp_path / "legacy-equilibrium.pt"
    save_checkpoint(path, source, original)
    target = fake_heart(fill=-999.0)
    target.passive_valves, _ = small_system()
    target.circulation = object()
    previous_voltage = target.electrical.voltage.clone()
    expected = tuple(
        PassiveValveState(state.q + 0.125, state.velocity)
        for state in target.passive_valves.initial_state()
    )
    calls = []

    def equilibrate(accepted, circulation):
        assert torch.equal(accepted.mechanics.position, original.mechanics.position)
        assert torch.equal(accepted.pressure_mmhg, original.pressure_mmhg)
        assert accepted.time_s == original.time_s
        assert circulation is target.circulation
        assert torch.equal(target.electrical.voltage, previous_voltage)
        calls.append(True)
        return expected

    target.passive_valves.initialize_from_heart = equilibrate
    restored = load_checkpoint(
        path,
        target,
        allow_passive_valve_initialization=True,
        passive_valve_initialization="equilibrium",
    )
    assert calls == [True]
    assert target.passive_valve_fork_provenance["initialization"] == "equilibrium"
    for actual, wanted in zip(restored.passive_valves, expected, strict=True):
        assert torch.equal(actual.q, wanted.q)
        assert torch.equal(actual.velocity, wanted.velocity)


def test_failed_equilibrium_initialization_leaves_heart_untouched(tmp_path):
    source, original = fake_heart(), accepted_state()
    path = tmp_path / "legacy-rejected-equilibrium.pt"
    save_checkpoint(path, source, original)
    target = fake_heart(fill=-999.0)
    target.passive_valves, _ = small_system()
    target.circulation = object()
    snapshot = target_snapshot(target)

    def reject(*_):
        raise RuntimeError("Equilibrium did not converge")

    target.passive_valves.initialize_from_heart = reject
    with pytest.raises(RuntimeError, match="Equilibrium did not converge"):
        load_checkpoint(
            path,
            target,
            allow_passive_valve_initialization=True,
            passive_valve_initialization="equilibrium",
        )
    assert not hasattr(target, "passive_valve_fork_provenance")
    assert_target_unmodified(target, snapshot)


def test_cli_exports_actual_3d_leaflet_geometry_and_independent_mechanical_histories(tmp_path):
    from cardioforger.diagnostics.export_writer import (
        export_diagnostic_frame as export_frame,
    )

    heart, state = fixture_heart()
    export_frame(tmp_path, heart, state)
    with np.load(tmp_path / "frame-000002.npz", allow_pickle=False) as exported:
        np.testing.assert_array_equal(exported["position"], state.mechanics.position)
        for name, model, history in zip(
            VALVE_NAMES, heart.passive_valves.models, state.passive_valves, strict=True
        ):
            actual = exported[f"valve_{name}_position_m"]
            expected = model.vertices(history, state.mechanics.position)
            np.testing.assert_allclose(actual, expected, rtol=0, atol=0)
            assert actual.ndim == 2 and actual.shape[1] == 3
            rest = model.vertices(model.initial_state(), state.mechanics.position)
            assert np.max(np.abs(actual - rest.numpy())) > 1e-6
            np.testing.assert_array_equal(exported[f"valve_{name}_q"], history.q)
            np.testing.assert_array_equal(exported[f"valve_{name}_velocity"], history.velocity)
            np.testing.assert_array_equal(exported[f"valve_{name}_triangles"], model.triangles)
            assert set(exported[f"valve_{name}_leaflet_ids"].tolist()) == set(
                range(model.leaflet_count)
            )
        assert exported["valve_aortic_chord_edges"].shape == (0, 2)
        assert len(exported["valve_mitral_chord_edges"]) > 0
        assert len(exported["valve_tricuspid_chord_edges"]) > 0
        np.testing.assert_array_equal(exported["pressure_mmhg_lv_ra_rv_la"], state.pressure_mmhg)
        np.testing.assert_array_equal(exported["circulation"], state.circulation)


def test_structural_rejection_rolls_back_already_advanced_heart_and_electrical_histories():
    from test_coupled_retry import (
        accepted_state as retry_state,
    )
    from test_coupled_retry import (
        assert_values_equal,
        internal_values,
        retry_heart,
    )

    heart = retry_heart()
    heart.circulation = SimpleNamespace()
    accepted_leaflets = tuple(
        PassiveValveState(
            torch.tensor([0.1, 0.2], dtype=torch.float64),
            torch.tensor([0.3, 0.4], dtype=torch.float64),
        )
        for _ in VALVE_NAMES
    )
    state = replace(retry_state(), passive_valves=accepted_leaflets)
    calls = []

    def reject(old, trial, circulation, dt_s):
        calls.append((old, trial.time_s, dt_s))
        raise RuntimeError("Passive valve mechanical step rejected: ['mitral']")

    heart.passive_valves = SimpleNamespace(advance=reject)
    before = internal_values(heart)
    budgets = heart.solver_budgets()
    with pytest.raises(RuntimeError, match="Passive valve mechanical step rejected"):
        heart.step(state, retry_on_failure=True)
    assert len(calls) == 1, "The one-way submodel advances only after cardiac acceptance"
    assert calls[0][0] is accepted_leaflets
    assert calls[0][1] == pytest.approx(state.time_s + 0.001)
    assert calls[0][2] == 0.001
    assert_values_equal(internal_values(heart), before)
    assert heart.solver_budgets() == budgets
    for old in accepted_leaflets:
        assert torch.equal(old.q, torch.tensor([0.1, 0.2], dtype=torch.float64))
        assert torch.equal(old.velocity, torch.tensor([0.3, 0.4], dtype=torch.float64))


def test_equilibrium_initialization_keeps_its_report_and_a_refusal_carries_the_numbers():
    from types import SimpleNamespace

    system, reference = small_system()
    accepted = SimpleNamespace(mechanics=SimpleNamespace(position=reference))
    pressures = torch.tensor([50.0, 50.0, -200.0], dtype=torch.float64)
    states = system.initialize_from_heart(accepted, None, local_pressures_pa=pressures)
    assert len(states) == 3
    record = system.initialization_record
    assert all(valve["accepted"] for valve in record["valves"].values())
    assert all(len(v["stage_force_residuals_nm"]) == 17 for v in record["valves"].values())
    system._report_checks = lambda reports: [True, True, False]
    with pytest.raises(
        RuntimeError, match=r"initialization rejected: \['aortic'\]; mitral: ok"
    ) as e:
        system.initialize_from_heart(accepted, None, local_pressures_pa=pressures)
    assert "aortic: REJECTED" in str(e.value) and "stages at the 32-iteration cap" in str(e.value)
    assert system.initialization_record["valves"]["aortic"]["accepted"] is False
