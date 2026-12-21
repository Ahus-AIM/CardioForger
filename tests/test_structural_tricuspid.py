"""Physical units, signed dissipation and conservative structural-TV transport."""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from test_passive_valves import fixture as valve_fixture

from cardioforger.coupling.circulation import MMHG_TO_PA, WholeHeartCirculation
from cardioforger.coupling.coarse_circulation import advance_prescribed_left
from cardioforger.coupling.structural_tricuspid import (
    advance_structural_tricuspid,
    structural_tricuspid_aperture,
    tricuspid_coefficients,
)
from cardioforger.valves.passive_valves import PassiveValveModel, PassiveValveOptions


@pytest.fixture
def inputs(tmp_path):
    golden = json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())
    settings = tmp_path / "settings.xml"
    settings.write_text(golden["settings_xml"])
    circ = WholeHeartCirculation(settings, device="cpu")
    state = circ.initial_state([120.0, 75.0, 130.0, 65.0])
    state[9], state[13] = 120.0, 0.4
    pressure = state.new_tensor([92.0, 7.0, 3.0, 10.0])
    flow = state.new_tensor([3e-4, 2e-4, 1.5e-4])
    return circ, state, pressure, flow


def solve(inputs, area, *, dt=0.001, old_area=None):
    circ, state, pressure, flow = inputs
    current = state.new_tensor(area)
    previous = state.new_tensor(area if old_area is None else old_area)
    return advance_structural_tricuspid(circ, state, dt, pressure, flow, current, previous)


def test_native_cm2_ml_mmhg_coefficients_match_independent_SI_equation(inputs):
    circ, _, _, _ = inputs
    density = circ.parameters["BloodDensity"]
    area_si, flow_native, dp_native = 2.3e-4, 123.0, 4.0
    native_area = area_si * 1e4
    native_inertia = 6.28 * density / np.sqrt(native_area)
    native_borda = density / (2 * native_area**2)
    expected = (dp_native - native_borda * flow_native * abs(flow_native)) / native_inertia
    inertia, borda = tricuspid_coefficients(area_si, density)
    flow_si = flow_native * 1e-6
    actual = (dp_native * MMHG_TO_PA - borda * flow_si * abs(flow_si)) / inertia * 1e6
    assert actual == pytest.approx(expected, rel=3e-15)
    assert inertia == pytest.approx(native_inertia * MMHG_TO_PA * 1e6, rel=3e-15)
    assert borda == pytest.approx(native_borda * MMHG_TO_PA * 1e12, rel=3e-15)


@pytest.mark.parametrize("old_flow", [-200.0, 200.0])
def test_tiny_closed_area_dissipates_residual_flow_without_freezing_or_clipping(inputs, old_flow):
    _, state, pressure, _ = inputs
    state[9] = old_flow
    pressure[1] = pressure[2]
    original = state.clone()
    out, report = solve(inputs, 3e-8)
    assert report["finite"] and report["converged"]
    assert np.sign(float(out[9])) == np.sign(old_flow)
    assert 0 < abs(float(out[9])) < abs(old_flow)
    assert report["borda_dissipation_j"] > 0
    assert report["backward_euler_dissipation_j"] == 0
    assert abs(float(report["frozen_inertance_energy_error_j"])) < 2e-12
    assert float(report["pressure_work_j"]) == 0
    torch.testing.assert_close(state, original, rtol=0, atol=0)


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_closure_increases_borda_loss_and_restricts_signed_pressure_driven_flow(inputs, sign):
    _, state, pressure, _ = inputs
    state[9] = 0.0
    pressure[1] = pressure[2] + sign * 4
    opened, _ = solve(inputs, 3e-4)
    closed, report = solve(inputs, 1e-6)
    assert report["finite"] and report["converged"]
    assert np.sign(float(closed[9])) == sign
    assert 0 < abs(float(closed[9])) < abs(float(opened[9]))


def test_only_RA_RV_and_TVflow_change_and_all_eight_volumes_balance(inputs):
    circ, state, pressure, flow = inputs
    before = state.clone()
    native = advance_prescribed_left(circ, state, 0.001, pressure, flow)
    selected, report = solve(inputs, 5e-6)
    same = [i for i in range(17) if i not in (3, 4, 9)]
    torch.testing.assert_close(selected[same], native[same], rtol=2e-12, atol=4e-12)
    assert not torch.equal(selected[[3, 4, 9]], native[[3, 4, 9]])
    assert float(selected[:8].sum()) == pytest.approx(float(state[:8].sum()), abs=2e-12)
    delta = selected - native
    assert float(delta[3]) == pytest.approx(-float(delta[4]), abs=2e-12)
    assert report["converged"]
    torch.testing.assert_close(state, before, rtol=0, atol=0)


def test_volume_transfer_and_pressure_work_share_the_integrated_flow(inputs):
    circ, state, pressure, flow = inputs
    dt = circ.max_step_s
    out, report = solve(inputs, 5e-6, dt=dt)
    # SA+SV+RA conservation identifies the *integrated* TV transfer without
    # reusing the solver's rate or stage routine. Work uses that same transfer.
    transfer_ml = float(state[1:4].sum() - out[1:4].sum()) + dt * float(flow[0]) * 1e6
    expected_work = float((pressure[1] - pressure[2]) * MMHG_TO_PA) * transfer_ml * 1e-6
    assert float(report["pressure_work_j"]) == pytest.approx(expected_work, abs=2e-15)
    assert abs(float(report["frozen_inertance_energy_error_j"])) < 2e-12


def test_geometry_energy_is_separate_and_counted_once_per_heart_step(inputs):
    _, state, _, _ = inputs
    first, a = solve(inputs, 1e-5, old_area=2e-4)
    _, b = solve(inputs, 1e-5, old_area=1e-5)
    assert float(a["geometry_energy_change_j"]) > 0
    assert float(b["geometry_energy_change_j"]) == 0
    expected = (
        0.5
        * (
            tricuspid_coefficients(1e-5, inputs[0].parameters["BloodDensity"])[0]
            - tricuspid_coefficients(2e-4, inputs[0].parameters["BloodDensity"])[0]
        )
        * float(state[9] * 1e-6) ** 2
    )
    assert float(a["geometry_energy_change_j"]) == pytest.approx(expected, rel=3e-15)
    assert abs(float(a["frozen_inertance_energy_error_j"])) < 2e-12
    again, _ = solve(inputs, 1e-5, old_area=2e-4)
    torch.testing.assert_close(first, again, rtol=0, atol=0)


def test_same_area_matches_native_and_legacy_BE_refines_to_continuous_equation(inputs):
    circ, state, pressure, flow = inputs
    circ.parameters["RavValveRateOpening"] = 0
    circ.parameters["RavValveRateClosing"] = 0
    p = circ.parameters
    index = p["RavValveMin"] + (p["RavValveMax"] - p["RavValveMin"]) * float(state[13])
    area_native = p["RavValveAreaRef"] * index / (1 - index)
    area_si = area_native * 1e-4
    pressure[1] = pressure[2] + p["BloodDensity"] * float(state[9]) ** 2 / (2 * area_native**2)
    native = advance_prescribed_left(circ, state, 0.001, pressure, flow)
    selected, report = solve(inputs, area_si)
    torch.testing.assert_close(selected, native, rtol=2e-15, atol=2e-12)
    assert report["converged"]
    pressure[1] += 4
    errors = []
    for h in (1e-4, 5e-5, 2.5e-5):
        circ.max_step_s = h
        native = advance_prescribed_left(circ, state, 0.001, pressure, flow)
        selected, _ = solve(inputs, area_si)
        torch.testing.assert_close(selected, native, rtol=2e-12, atol=4e-12)
        from circulation_time_reference import legacy_tricuspid

        legacy, _ = legacy_tricuspid(
            circ, state.numpy(), round(0.001 / h), h, pressure.numpy(), flow.numpy(), area_si
        )
        errors.append(abs(float(legacy[9] - selected[9])))
    assert errors[2] < 0.55 * errors[1] < 0.55**2 * errors[0]


def test_actual_TV_stiffness_changes_accepted_motion_aperture_and_flow(inputs):
    soft, source = valve_fixture(
        "tricuspid", options=PassiveValveOptions(kinematics="unilateral_columns")
    )
    stiff = PassiveValveModel(soft.definition, options=replace(soft.options, young_modulus_pa=2e6))
    initial = soft.initial_state()
    a, da = soft.advance(initial, 0.001, source, 1000.0)
    b, db = stiff.advance(initial, 0.001, source, 1000.0)
    assert all(bool(d[k]) for d in (da, db) for k in ("finite", "converged", "admissible"))
    parameters = inputs[0].parameters
    reference = parameters["RavValveAreaRef"] * 1e-4
    aa = structural_tricuspid_aperture(soft, a, source, reference, parameters["RavValveMin"])
    ab = structural_tricuspid_aperture(stiff, b, source, reference, parameters["RavValveMin"])
    assert aa["hydraulic_area_valid"] and ab["hydraulic_area_valid"]
    assert not torch.equal(a.q, b.q)
    assert not torch.equal(aa["borda_effective_area_m2"], ab["borda_effective_area_m2"])
    qa, _ = solve(inputs, float(aa["borda_effective_area_m2"]))
    qb, _ = solve(inputs, float(ab["borda_effective_area_m2"]))
    assert not torch.equal(qa[9], qb[9])
    torch.testing.assert_close(initial.q, torch.zeros_like(initial.q), rtol=0, atol=0)


@pytest.mark.parametrize("area", [0.0, -1e-4, float("nan")])
def test_invalid_area_is_rejected_not_silently_accepted(inputs, area):
    _, report = solve(inputs, area)
    assert not report["finite"] and not report["converged"]


def test_structural_orifice_uses_native_recovery_map_not_a_cap_on_effective_area(monkeypatch):
    from cardioforger.coupling import structural_tricuspid as module

    ref = 15e-4
    index = 0.7
    native_orifice = ref * index
    floor = ref * 0.001
    tensor = torch.tensor
    geometry = {
        "annular_area_m2": tensor(1.2e-3, dtype=torch.float64),
        "geometric_aperture_m2": tensor(native_orifice - floor, dtype=torch.float64),
        "aperture_finite": tensor(True),
        "projected_orientation_valid": tensor(True),
    }
    monkeypatch.setattr(module, "projected_valve_aperture", lambda *a: dict(geometry))
    area = structural_tricuspid_aperture(None, None, None, ref, 0.001)
    assert area["hydraulic_area_valid"]
    assert float(area["orifice_area_m2"]) == pytest.approx(native_orifice, rel=2e-15)
    assert float(area["borda_effective_area_m2"]) == pytest.approx(
        ref * index / (1 - index), rel=2e-15
    )
    assert area["borda_effective_area_m2"] > area["annular_area_m2"]
    geometry["geometric_aperture_m2"] = tensor(2e-3, dtype=torch.float64)
    geometry["annular_area_m2"] = tensor(2e-3, dtype=torch.float64)
    invalid = structural_tricuspid_aperture(None, None, None, ref, 0.001)
    assert invalid["orifice_area_m2"] >= ref
    assert not invalid["hydraulic_area_valid"]


def test_explicit_TV_checkpoint_fork_preserves_all_accepted_histories(tmp_path):
    from test_coarse_checkpoint import assert_flow_equal, fake_flow, flow_state
    from test_valve_integration import assert_old_histories_equal, fixture_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint

    source, accepted = fixture_heart()
    source.coarse_flow = fake_flow()
    accepted = replace(accepted, coarse_flow=flow_state())
    path = tmp_path / "native.pt"
    save_checkpoint(path, source, accepted)
    target, _ = fixture_heart(fill=-999)
    target.coarse_flow = fake_flow()
    target.coarse_flow.identity["tricuspid_hydraulics"] = {
        "model": "structural-tricuspid-native-borda-tsit5-v2",
        "gain": 1.0,
    }
    before = target.electrical.voltage.clone()
    with pytest.raises(ValueError, match="coarse flow differs"):
        load_checkpoint(path, target)
    torch.testing.assert_close(target.electrical.voltage, before, rtol=0, atol=0)
    restored = load_checkpoint(path, target, allow_coarse_tricuspid_hydraulics_change=True)
    from copy import copy

    physical_target = copy(target)
    physical_target.jacobian = source.jacobian  # Numerical cache reset is tested separately.
    assert_old_histories_equal(physical_target, source, restored, accepted)
    assert_flow_equal(restored.coarse_flow, accepted.coarse_flow)
    assert target.jacobian is None and target.coarse_flow.jacobian is None
    assert target.run_id != source.run_id
    provenance = target.timestep_fork_provenance
    assert provenance["source_tricuspid_hydraulics"] is None
    assert provenance["tricuspid_hydraulics"] == target.coarse_flow.identity["tricuspid_hydraulics"]
    assert provenance["circulation_and_coarse_flow_histories_preserved"]
    selected_path = tmp_path / "selected.pt"
    save_checkpoint(selected_path, target, restored)
    resumed, _ = fixture_heart(fill=-999)
    resumed.coarse_flow = fake_flow()
    resumed.coarse_flow.identity["tricuspid_hydraulics"] = dict(provenance["tricuspid_hydraulics"])
    continued = load_checkpoint(selected_path, resumed)
    assert_flow_equal(continued.coarse_flow, restored.coarse_flow)
    torch.testing.assert_close(continued.circulation, restored.circulation, rtol=0, atol=0)
    assert resumed.run_id == target.run_id
    assert resumed.timestep_fork_provenance == provenance
    # The TV flag cannot authorize unrelated fluid/geometry changes.
    unrelated, _ = fixture_heart(fill=-999)
    unrelated.coarse_flow = fake_flow()
    unrelated.coarse_flow.identity["tricuspid_hydraulics"] = dict(
        provenance["tricuspid_hydraulics"]
    )
    unrelated.coarse_flow.identity["geometry_fingerprint"] = "changed"
    with pytest.raises(ValueError, match="coarse flow differs"):
        load_checkpoint(path, unrelated, allow_coarse_tricuspid_hydraulics_change=True)


@pytest.mark.parametrize("selected", [None, "native", "structural_area"])
def test_cli_default_reference_and_explicit_structural_policy(monkeypatch, selected):
    import cardioforger.cli as cli

    captured = []
    monkeypatch.setattr(cli, "simulate", lambda args: captured.append(args) or 0)
    argv = ["simulate"]
    for flag in ("case", "electrical", "mapping", "settings", "output"):
        argv.extend(("--" + flag, "/unused"))
    if selected:
        argv.extend(("--coarse-tricuspid-hydraulics", selected))
    if selected == "structural_area":
        argv.extend(
            ("--coarse-tricuspid-area-gain", "1", "--allow-coarse-tricuspid-hydraulics-change")
        )
    assert cli.main(argv) == 0
    assert captured[0].coarse_tricuspid_hydraulics == (selected or "native")
    assert captured[0].coarse_tricuspid_area_gain == 1.0
    assert captured[0].allow_coarse_tricuspid_hydraulics_change == (selected == "structural_area")


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable; explicit GPU1 coordination required"
)
def test_cuda_CPU_signed_closure_work_and_unchanged_native_PV(inputs, tmp_path):
    cpu, original, p4, q3 = inputs
    gpu = WholeHeartCirculation(tmp_path / "settings.xml", device="cuda:0")
    for pressure_drop, old_flow, area in (
        (4.0, 120.0, 3e-4),
        (-4.0, 0.0, 1e-6),
        (0.0, 200.0, 3e-8),
        (0.0, -200.0, 3e-8),
        (-20.0, 120.0, 1.5e-6),
    ):
        state, pressure = original.clone(), p4.clone()
        state[9] = old_flow
        pressure[1] = pressure[2] + pressure_drop
        expected, reference = advance_structural_tricuspid(
            cpu, state, 0.001, pressure, q3, state.new_tensor(area), state.new_tensor(2e-4)
        )
        sg, pg, qg = state.cuda(), pressure.cuda(), q3.cuda()
        before = sg.clone()
        actual, report = advance_structural_tricuspid(
            gpu, sg, 0.001, pg, qg, sg.new_tensor(area), sg.new_tensor(2e-4)
        )
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-12, atol=2e-10)
        native = advance_prescribed_left(gpu, sg, 0.001, pg, qg)
        same = [i for i in range(17) if i not in (3, 4, 9)]
        torch.testing.assert_close(actual[same], native[same], rtol=2e-12, atol=4e-12)
        torch.testing.assert_close(sg, before, rtol=0, atol=0)
        assert float(actual[:8].sum()) == pytest.approx(float(sg[:8].sum()), abs=3e-12)
        assert report["converged"] and reference["converged"]
        for key in (
            "pressure_work_j",
            "borda_dissipation_j",
            "backward_euler_dissipation_j",
            "geometry_energy_change_j",
            "frozen_inertance_energy_error_j",
        ):
            torch.testing.assert_close(report[key].cpu(), reference[key], rtol=2e-12, atol=2e-12)


@pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA unavailable; explicit GPU1 coordination required"
)
def test_cuda_graph_replay_carries_current_area_pressure_and_immutable_history(inputs, tmp_path):
    _, state, pressure, flow = inputs
    circ = WholeHeartCirculation(tmp_path / "settings.xml", device="cuda:0")
    sg, pg, qg = state.cuda(), pressure.cuda(), flow.cuda()
    area, previous = sg.new_tensor(3e-4), sg.new_tensor(2e-4)
    advance_structural_tricuspid(circ, sg, 0.001, pg, qg, area, previous)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured, captured_report = advance_structural_tricuspid(
            circ, sg, 0.001, pg, qg, area, previous
        )
    for current, dp, old_flow in ((1e-6, -4.0, 30.0), (3e-4, 4.0, -100.0)):
        area.fill_(current)
        pg[1] = pg[2] + dp
        sg[9] = old_flow
        before = sg.clone()
        eager, report = advance_structural_tricuspid(circ, sg, 0.001, pg, qg, area, previous)
        graph.replay()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        for key, value in report.items():
            if isinstance(value, torch.Tensor):
                torch.testing.assert_close(captured_report[key], value, rtol=0, atol=0)
        torch.testing.assert_close(sg, before, rtol=0, atol=0)


def test_TV_material_fork_requires_selected_hydraulics_and_preserves_coordinates(tmp_path):
    from test_coarse_checkpoint import fake_flow, flow_state
    from test_valve_contract import parameterized_heart

    from cardioforger.core.checkpoint import load_checkpoint, save_checkpoint
    from cardioforger.valves.valve_contract import (
        ValveParameterSet,
        compatible_material_parameter_fork,
    )

    source, accepted = parameterized_heart()
    target, _ = parameterized_heart()
    old = target.passive_valves.models[1]
    parameters = ValveParameterSet.prepare(
        old.definition, old.options, {"young_modulus_pa": 2e6}, "Explicit structural TV test"
    )
    changed = PassiveValveModel(old.definition, options=parameters.structural_options(old.options))
    changed.physical_parameters = parameters
    target.passive_valves.models[1] = changed
    target.passive_valves.metadata["physical_parameters"]["tricuspid"] = parameters.metadata
    target.passive_valves.identity["models"][1] = changed.configuration_metadata
    assert not compatible_material_parameter_fork(
        source.passive_valves.identity, target.passive_valves.identity
    )
    assert compatible_material_parameter_fork(
        source.passive_valves.identity, target.passive_valves.identity, allow_tricuspid=True
    )
    for heart in (source, target):
        heart.coarse_flow = fake_flow()
        heart.coarse_flow.identity["tricuspid_hydraulics"] = {
            "model": "structural-tricuspid-native-borda-tsit5-v2",
            "gain": 1.0,
        }
    accepted = replace(accepted, coarse_flow=flow_state())
    path = tmp_path / "selected-TV.pt"
    save_checkpoint(path, source, accepted)
    with pytest.raises(ValueError, match="passive valve model differs"):
        load_checkpoint(path, target)
    restored = load_checkpoint(path, target, allow_passive_valve_parameter_change=True)
    for actual, expected in zip(restored.passive_valves, accepted.passive_valves, strict=True):
        torch.testing.assert_close(actual.q, expected.q, rtol=0, atol=0)
        torch.testing.assert_close(actual.velocity, expected.velocity, rtol=0, atol=0)
    torch.testing.assert_close(restored.circulation, accepted.circulation, rtol=0, atol=0)
    assert target.passive_valve_fork_provenance["leaflet_coordinates_and_velocities_preserved"]
