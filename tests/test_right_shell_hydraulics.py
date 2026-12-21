"""Shell-area TV/PV hydraulics: Borda mapping, conservation, work ledger, CPU/CUDA parity."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from cardioforger.coupling.circulation import MMHG_TO_PA, WholeHeartCirculation
from cardioforger.coupling.coarse_circulation import advance_prescribed_left
from cardioforger.coupling.right_shell_hydraulics import (
    MODEL,
    advance_right_shells,
    compatible_right_shell_fork,
    hydraulic_parameters,
    pulmonary_leaflet_pressure_pa,
    right_shell_areas,
)


def circulation(tmp_path, device="cpu", **kwargs):
    golden = json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())
    settings = tmp_path / "settings.xml"
    settings.write_text(golden["settings_xml"])
    return WholeHeartCirculation(settings, device=device, **kwargs)


@pytest.fixture
def inputs(tmp_path):
    circ = circulation(tmp_path)
    state = circ.initial_state([120.0, 75.0, 130.0, 65.0])
    state[9], state[10] = 120.0, 40.0
    pressure = state.new_tensor([92.0, 7.0, 25.0, 10.0])
    flow = state.new_tensor([3e-4, 2e-4, 1.5e-4])
    return circ, state, pressure, flow


def areas(state, tv, pv):
    return state.new_tensor([tv, pv])


def test_borda_mapping_caps_at_the_disk_and_rejects_invalid_areas(inputs):
    circ = inputs[0]
    params = hydraulic_parameters(circ, [8e-4, 2e-4])
    reference = np.array(params["reference_area_m2"])
    raw = torch.tensor([3e-4, 5e-4], dtype=torch.float64)
    out = right_shell_areas(raw, params)
    orifice = np.array([3e-4, 2e-4])
    torch.testing.assert_close(
        out["orifice_area_m2_tv_pv"], torch.tensor(orifice, dtype=torch.float64)
    )
    expected = orifice * reference / (reference - orifice)
    np.testing.assert_allclose(out["borda_effective_area_m2_tv_pv"].numpy(), expected, rtol=1e-15)
    assert out["area_saturated_tv_pv"].tolist() == [False, True]
    assert out["hydraulic_area_valid_tv_pv"].all()
    bad = right_shell_areas(torch.tensor([float("nan"), 0.0], dtype=torch.float64), params)
    assert not bad["hydraulic_area_valid_tv_pv"].any()
    with pytest.raises(ValueError, match="below the native"):
        hydraulic_parameters(circ, [reference[0], 1e-4])


def test_volume_is_conserved_and_left_states_match_the_native_step(inputs):
    circ, state, pressure, flow = inputs
    original = state.clone()
    area = areas(state, 4e-4, 2.5e-4)
    out, report = advance_right_shells(circ, state, 0.001, pressure, flow, area, area)
    assert bool(report["finite"]) and bool(report["converged"])
    assert float(out[:8].sum()) == pytest.approx(float(state[:8].sum()), abs=3e-12)
    torch.testing.assert_close(state, original, rtol=0, atol=0)
    native = advance_prescribed_left(circ, state, 0.001, pressure, flow)
    torch.testing.assert_close(out[[8, 11]], native[[8, 11]], rtol=0, atol=0)
    assert float(report["maximum_substep_scaled_residual_tv_pv"].max()) < 1e-12
    assert float(report["frozen_inertance_energy_error_j_tv_pv"].abs().max()) < 1e-12


def test_closing_area_restricts_flow_and_dissipates_without_clipping(inputs):
    circ, state, pressure, flow = inputs
    opened, _ = advance_right_shells(
        circ, state, 0.001, pressure, flow, areas(state, 4e-4, 2e-4), areas(state, 4e-4, 2e-4)
    )
    closed, report = advance_right_shells(
        circ, state, 0.001, pressure, flow, areas(state, 1e-6, 1e-7), areas(state, 4e-4, 2e-4)
    )
    for k in (9, 10):
        assert abs(float(closed[k])) < abs(float(opened[k]))
        assert np.sign(float(closed[k])) == np.sign(float(state[k]))
    assert (report["throat_dissipation_j_tv_pv"] > 0).all()
    assert (report["backward_euler_dissipation_j_tv_pv"] == 0).all()


def test_invalid_area_rejects_the_trial(inputs):
    circ, state, pressure, flow = inputs
    good = areas(state, 4e-4, 2e-4)
    _, report = advance_right_shells(
        circ, state, 0.001, pressure, flow, areas(state, float("nan"), 2e-4), good
    )
    assert not bool(report["finite"]) and not bool(report["converged"])
    with pytest.raises(ValueError, match=r"\(2,\) float64"):
        advance_right_shells(circ, state, 0.001, pressure, flow, good.float(), good)


def test_pulmonary_leaflet_pressure_is_rv_minus_distal_pressure(inputs):
    circ, state, _, _ = inputs
    p = circ.parameters
    pa = (float(state[5]) - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
    expected = (25.0 - pa - p["PulArtResist"] * float(state[10])) * MMHG_TO_PA
    assert float(pulmonary_leaflet_pressure_pa(circ, state, 25.0)) == pytest.approx(expected)


def test_fork_identity_adds_only_the_right_hydraulics():
    source = {"model": "coarse", "valves": ["aortic", "mitral"]}
    target = {**source, "right_valve_hydraulics": {"model": MODEL}}
    assert compatible_right_shell_fork(source, target)
    assert not compatible_right_shell_fork(target, target)
    assert not compatible_right_shell_fork({**source, "x": 1}, target)
    assert not compatible_right_shell_fork(
        source, {**source, "right_valve_hydraulics": {"model": "x"}}
    )


def test_lower_inertia_coefficient_lets_flow_respond_faster(inputs):
    circ, state, pressure, flow = inputs
    area = areas(state, 4e-4, 2.5e-4)
    p4 = pressure.clone()
    p4[2] = p4[1] - 8.0
    native, report = advance_right_shells(circ, state, 0.001, p4, flow, area, area)
    assert circ.right_valve_inertia_coefficient == 6.28
    circ.right_valve_inertia_coefficient = 2.09
    lower, lower_report = advance_right_shells(circ, state, 0.001, p4, flow, area, area)
    circ.right_valve_inertia_coefficient = 6.28
    torch.testing.assert_close(
        lower_report["native_effective_inertance_pa_s2_m3_tv_pv"],
        report["native_effective_inertance_pa_s2_m3_tv_pv"] * 2.09 / 6.28,
    )
    assert float(lower[9] - state[9]) > 2.5 * float(native[9] - state[9]) > 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable for CPU/CUDA parity")
def test_cpu_cuda_parity(inputs, tmp_path):
    cpu, state, pressure, flow = inputs
    gpu = circulation(tmp_path, "cuda:0")
    for tv, pv, drop in ((4e-4, 2e-4, 18.0), (1e-6, 2e-4, -20.0), (4e-4, 1e-7, -5.0)):
        p4 = pressure.clone()
        p4[2] = p4[1] + drop
        area, old = areas(state, tv, pv), areas(state, 3e-4, 1.5e-4)
        for coefficient in (6.28, 2.09):
            cpu.right_valve_inertia_coefficient = coefficient
            gpu.right_valve_inertia_coefficient = coefficient
            expected, reference = advance_right_shells(cpu, state, 0.001, p4, flow, area, old)
            actual, report = advance_right_shells(
                gpu, state.cuda(), 0.001, p4.cuda(), flow.cuda(), area.cuda(), old.cuda()
            )
            torch.testing.assert_close(actual.cpu(), expected, rtol=2e-12, atol=2e-10)
            for key in ("pressure_work_j_tv_pv", "throat_dissipation_j_tv_pv"):
                torch.testing.assert_close(
                    report[key].cpu(), reference[key], rtol=2e-12, atol=2e-12
                )
    cpu.right_valve_inertia_coefficient = 6.28
