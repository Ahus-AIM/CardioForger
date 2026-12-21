"""Fused coarse-circulation coupling stages equal the eager Torch evaluation bitwise.

The eager references below are the library operations the coarse coupling evaluates
(``advance_right_shells``, ``CoarseValveHydraulics.aperture``/``step``, the shell-area override and
its check) plus the scalar blocks of ``CoarseBloodFlow.advance``'s eager front and back evaluation
stages, written out in the same order. The eager stages stay the production path for unsupported
structures and CPU tensors.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from cardioforger.coupling import circ_fused
from cardioforger.coupling.circulation import MMHG_TO_PA, WholeHeartCirculation
from cardioforger.coupling.coarse_coupling import (
    CoarseBloodFlow,
    _apply_hydraulic_area_override,
    _hydraulic_area_gate,
)
from cardioforger.coupling.right_shell_hydraulics import (
    advance_right_shells,
    pulmonary_leaflet_pressure_pa,
)
from cardioforger.flow.coarse_flow import PotentialChamber
from cardioforger.valves import coarse_valve_hydraulics
from cardioforger.valves.coarse_valve_hydraulics import (
    CoarseValveHydraulicOptions,
    CoarseValveHydraulics,
)

pytest.importorskip("cupy")
pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="fused kernels need CUDA")
DEVICE = torch.device("cuda")


def _bitwise(got, want):
    if isinstance(want, torch.Tensor):
        assert got.shape == want.shape and got.dtype == want.dtype
        same = (got == want) | (torch.isnan(got) & torch.isnan(want))
        assert bool(same.all()), (got, want)
    else:
        assert got == want


def _circulation(tmp_path, integrator="tsit5"):
    golden = json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())
    settings = tmp_path / "settings.xml"
    settings.write_text(golden["settings_xml"])
    return WholeHeartCirculation(
        settings,
        device=DEVICE,
        right_valve_inertia_coefficient=2.09,
        right_shell_integrator=integrator,
    )


def _random(generator, *shape, scale=1.0):
    return (torch.randn(shape, generator=generator, dtype=torch.float64) * scale).to(DEVICE)


def _front_case(circulation, seed, *, invalid=False):
    g = torch.Generator().manual_seed(seed)
    state = circulation.initial_state([120.0, 75.0, 130.0, 65.0])
    state = state + _random(g, 17, scale=2.0)
    state[9], state[10] = 120.0 + 30 * float(_random(g, 1)), 40.0 + 20 * float(_random(g, 1))
    unknown = torch.cat((_random(g, 4, scale=20).abs() + 5, _random(g, 3, scale=200)))
    area = _random(g, 2, scale=2e-4).abs() + 1e-5
    old_area = _random(g, 2, scale=2e-4).abs() + 1e-5
    if invalid:
        area[0] = float("nan")
        old_area[1] = -1e-5
    fluid_drop = _random(g, 3, scale=10)
    resistance = torch.tensor([1.2e7, 0.0, 3.1e6], dtype=torch.float64, device=DEVICE)
    return state, unknown, area, old_area, fluid_drop, resistance


def _eager_front(circulation, state, dt, unknown, fluid_drop, resistance, area, old_area):
    pressure, flow = unknown[:4], unknown[4:] * 1e-6
    out, report = advance_right_shells(circulation, state, dt, pressure, flow, area, old_area)
    p = circulation.parameters
    arterial = (out[1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"]
    pulmonary_venous = (out[6] - p["PulVenVolumeUnstr"]) / p["PulVenCompli"]
    lv, ra, rv, la = pressure.unbind()
    dp = torch.stack((lv - arterial, la - lv, pulmonary_venous - la)) * MMHG_TO_PA
    local = dp - fluid_drop - resistance * flow
    leaflet = torch.stack((local[1], (ra - rv) * MMHG_TO_PA, local[0]))
    pulmonary = pulmonary_leaflet_pressure_pa(circulation, out, pressure[2])
    return out, report, flow, dp, leaflet, pulmonary


@pytest.mark.parametrize("case", ("open", "restricted", "invalid", "zero_duration"))
@pytest.mark.parametrize("integrator", ("tsit5", "vern7", "esdirk547", "auto"))
def test_front_kernel_equals_right_shells_and_pressure_block(tmp_path, case, integrator):
    circulation = _circulation(tmp_path, integrator)
    dt = 0.0 if case == "zero_duration" else 0.001
    for seed in range(4):
        state, unknown, area, old_area, drop, resistance = _front_case(
            circulation, seed, invalid=case == "invalid"
        )
        if case == "restricted":
            area.copy_(area.new_tensor([1e-6, 1e-7]))
        before = state.clone()
        got = circ_fused.front(circulation, state, dt, unknown, drop, resistance, area, old_area)
        stats = circulation.last_adaptive_diagnostics
        want = _eager_front(circulation, state, dt, unknown, drop, resistance, area, old_area)
        _bitwise(state, before)
        _bitwise(stats, circulation.last_adaptive_diagnostics)
        for g, w in zip(got[:1] + got[2:6], want[:1] + want[2:], strict=True):
            _bitwise(g, w)
        assert list(got[1]) == list(want[1])
        for key, value in want[1].items():
            _bitwise(got[1][key], value)
        assert bool(want[1]["finite"]) == (case != "invalid")


def test_auto_switch_uses_implicit_stages_when_explicit_steps_are_stability_limited(tmp_path):
    # Manufactured stiff mode near momentum equilibrium. This exercises the
    # switch without relying on a large startup transient or a human-valve case.
    auto = _circulation(tmp_path, "auto")
    implicit = _circulation(tmp_path, "esdirk547")
    state = auto.initial_state([120.0, 75.0, 130.0, 65.0])
    unknown = state.new_tensor([92.0, 25.0, 25.0, 10.0, 300.0, 200.0, 150.0])
    area = state.new_tensor([4e-4, 1e-13])
    p = auto.parameters
    density = p["BloodDensity"] * MMHG_TO_PA * 1e4
    resistance = p["PulArtResist"] * MMHG_TO_PA * 1e6
    borda = density / (2 * 1e-26)
    drop = (25 - (state[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]) * MMHG_TO_PA
    state[9] = 0
    state[10] = (2e6 * drop) / (resistance + (resistance**2 + 4 * borda * drop.abs()).sqrt())
    zero = state.new_zeros(3)
    expected, expected_report, *_ = circ_fused.front(
        implicit, state, 0.001, unknown, zero, zero, area, area
    )
    actual, report, *_ = circ_fused.front(auto, state, 0.001, unknown, zero, zero, area, area)
    assert bool(report["converged"]) and bool(expected_report["converged"])
    assert 0 < int(report["implicit_substeps"]) < int(report["substeps"])
    torch.testing.assert_close(actual, expected, atol=1e-9, rtol=0)
    for key in ("pressure_work_j_tv_pv", "throat_dissipation_j_tv_pv"):
        torch.testing.assert_close(report[key], expected_report[key], atol=2e-12, rtol=0)


def _hydraulics():
    density = 1059.9099
    return tuple(
        CoarseValveHydraulics(
            CoarseValveHydraulicOptions(
                density_kg_m3=density,
                proximal_resistance_pa_s_m3=resistance,
                base_inertance_pa_s2_m3=density * 0.02 / cap,
                subgrid_area_gain=gain,
                maximum_area_m2=cap,
            )
        )
        for resistance, cap, gain in ((1.2e7, 4.5e-4, 32.0), (0.0, 8.1e-4, 128.0))
    )


def _aperture(g, *, broken=False):
    annulus = _random(g, 1, scale=3e-4).abs()[0] + 2e-4
    geometric = (_random(g, 1, scale=1e-6)[0]).clamp_min(0)
    return {
        "annular_area_m2": annulus,
        "projected_leaflet_area_m2": annulus - geometric,
        "raw_projected_aperture_m2": geometric,
        "geometric_aperture_m2": geometric,
        "minimum_projected_triangle_area_m2": annulus * 1e-3,
        "aperture_finite": torch.tensor(not broken, device=DEVICE),
        "projected_orientation_valid": torch.tensor(True, device=DEVICE),
    }


def _eager_back(
    monkeypatch,
    *,
    unknown,
    old_flow,
    diagonal,
    dp,
    fluid_drop,
    circulation_state,
    resistance,
    volumes,
    apertures,
    hydraulics,
    override,
    override_areas,
    replaced,
    valve_valid,
    right_valid,
    right_converged,
    dt,
    density,
):
    """Back stage of ``CoarseBloodFlow.advance`` (no sensitivity, no structural TV)."""
    flow = unknown[4:] * 1e-6
    valve_valid = valve_valid & right_valid.all() & right_converged
    predictions, hydro_reports, area_reports = [], [], []
    correction = fluid_drop - diagonal * (flow - old_flow) / dt
    names = ("aortic", "mitral")
    for index in range(2):
        hydraulic = hydraulics[index]
        monkeypatch.setattr(
            coarse_valve_hydraulics,
            "projected_valve_aperture",
            lambda *_, index=index, **__: dict(apertures[index]),
        )
        area = hydraulic.aperture(None, None, None)
        area = _apply_hydraulic_area_override(area, override, override_areas, names[index], index)
        predicted, report = hydraulic.step(
            old_flow[index],
            dt,
            dp[index],
            area["effective_area_m2"],
            extra_inertance_pa_s2_m3=diagonal[index],
            fluid_pressure_correction_pa=correction[index],
        )
        predictions.append(predicted)
        hydro_reports.append(report)
        area_reports.append(area)
        area_valid = _hydraulic_area_gate(area, replaced[index])
        valve_valid = valve_valid & area_valid & report["converged"]
    predictions.append(
        (dp[2] - correction[2] + diagonal[2] * old_flow[2] / dt)
        / (resistance[2] + diagonal[2] / dt)
    )
    hydraulic_residual = dt * 1e6 * (flow - torch.stack(predictions))
    momentum, energy_error = [], []
    for index, hydraulic in enumerate(hydraulics):
        current, previous = flow[index], old_flow[index]
        quadratic = density / (2 * area_reports[index]["effective_area_m2"].square())
        pressure_residual = (
            hydraulic.options.base_inertance_pa_s2_m3 * (current - previous) / dt
            + resistance[index] * current
            + quadratic * current * current.abs()
            + fluid_drop[index]
            - dp[index]
        )
        momentum.append(pressure_residual)
        energy_error.append(-pressure_residual * current * dt)
    momentum.append(resistance[2] * flow[2] + fluid_drop[2] - dp[2])
    momentum = torch.stack(momentum)
    volume_residual = volumes - circulation_state[[0, 3, 4, 7]]
    residual = torch.cat((volume_residual, hydraulic_residual))
    valid = (
        valve_valid
        & torch.isfinite(residual).all()
        & torch.isfinite(unknown).all()
        & torch.isfinite(momentum).all()
    )
    return SimpleNamespace(
        hydro_reports=hydro_reports,
        area_reports=area_reports,
        correction=correction,
        volume_residual=volume_residual,
        hydraulic_residual=hydraulic_residual,
        residual=residual,
        momentum=momentum,
        energy_error=torch.stack(energy_error),
        valid=valid,
    )


@pytest.mark.parametrize(
    "case", ("override_replaced", "override_gated", "no_override", "nan_override", "broken")
)
def test_back_kernel_equals_apertures_throats_and_residual_block(tmp_path, monkeypatch, case):
    circulation = _circulation(tmp_path)
    hydraulics = _hydraulics()
    for seed in range(4):
        g = torch.Generator().manual_seed(100 + seed)
        state, unknown, area, old_area, drop, resistance = _front_case(circulation, seed)
        front = circ_fused.front(
            circulation, state, 0.001, unknown, drop, resistance, area, old_area
        )
        apertures = [_aperture(g, broken=case == "broken"), _aperture(g)]
        override_areas = _random(g, 4, scale=3e-4).abs()
        if case == "nan_override":
            override_areas[1] = float("nan")
        if seed == 3:
            override_areas[0] = 1.0  # saturated at the anatomical ceiling
        override = SimpleNamespace(valves=("aortic", "mitral", "tricuspid", "pulmonary"))
        if case == "no_override":
            override_areas, override = None, None
        replaced = (case != "override_gated", case != "override_gated")
        if case == "no_override":
            replaced = (False, False)
        inputs = {
            "unknown": unknown,
            "old_flow": _random(g, 3, scale=2e-4),
            "diagonal": _random(g, 3, scale=1e5).abs(),
            "fluid_drop": drop,
            "resistance": resistance,
            "volumes": _random(g, 4, scale=5) + 100,
            "apertures": apertures,
            "hydraulics": hydraulics,
            "override_areas": override_areas,
            "dt": 0.001,
            "density": 1059.9099,
        }
        valve_valid = torch.tensor(seed != 2, device=DEVICE)
        right_valid = area > 0
        got = circ_fused.back(
            **inputs,
            front_values=front[6],
            front_flags=front[7],
            circulation=front[0],
            override_valves=[override is not None] * 2,
            replaced=replaced,
            valve_valid=valve_valid,
            right_valid=right_valid,
        )
        want = _eager_back(
            monkeypatch,
            **inputs,
            dp=front[3],
            circulation_state=front[0],
            override=override,
            replaced=replaced,
            valve_valid=valve_valid,
            right_valid=right_valid,
            right_converged=front[1]["converged"],
        )
        for name in (
            "correction",
            "volume_residual",
            "hydraulic_residual",
            "residual",
            "momentum",
            "energy_error",
            "valid",
        ):
            _bitwise(getattr(got, name), getattr(want, name))
        for kind in ("hydro_reports", "area_reports"):
            for got_report, want_report in zip(
                getattr(got, kind), getattr(want, kind), strict=True
            ):
                assert list(got_report) == list(want_report)
                for key, value in want_report.items():
                    _bitwise(got_report[key], value)


def _tetrahedron(shift):
    nodes = torch.tensor(
        [[0.0, 0, 0], [0.021, 0, 0], [0.003, 0.031, 0], [0.002, 0.004, 0.041]],
        dtype=torch.float64,
        device=DEVICE,
    ) + torch.tensor(shift, dtype=torch.float64, device=DEVICE)
    faces = torch.tensor([[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]], device=DEVICE)
    ports = torch.zeros((4, 3), dtype=torch.float64, device=DEVICE)
    ports[0, 0], ports[1, 1], ports[2, 2] = 1, -1, 1
    return nodes, faces, ports


def test_operator_graph_equals_operators_and_owns_each_steps_result():
    nodes, faces, ports = _tetrahedron([0.13, -0.08, 0.21])
    chambers = (
        PotentialChamber(nodes, faces, ports, degree=3),
        PotentialChamber(nodes, faces, ports, degree=2),
    )
    graph = circ_fused.OperatorGraph(chambers)
    kept = []
    for step in range(3):
        g = torch.Generator().manual_seed(step)
        position = nodes + _random(g, *nodes.shape, scale=1e-3)
        got = circ_fused.complete_operators(graph(position))
        for chamber, operators in zip(chambers, got, strict=True):
            want = chamber.operators(position)
            for name in ("stiffness", "ports", "mean_basis", "volume_m3", "gram_asymmetry"):
                _bitwise(getattr(operators, name), getattr(want, name))
            _bitwise(operators.minimum_eigenvalue, want.minimum_eigenvalue)
            # Atomic index_add_: same terms, rounding-level summation order only.
            torch.testing.assert_close(operators.wall, want.wall, rtol=1e-14, atol=1e-20)
        kept.append([(op.stiffness.clone(), op.stiffness) for op in got])
    for pairs in kept:  # Later replays never overwrite a returned step's operators.
        for copy, value in pairs:
            _bitwise(value, copy)


def test_prepared_cuda_operators_complete_the_spectrum_when_the_step_takes_them():
    nodes, faces, ports = _tetrahedron([0.02, 0.01, -0.03])
    flow = CoarseBloodFlow.__new__(CoarseBloodFlow)
    flow.chambers = (
        PotentialChamber(nodes, faces, ports, degree=3),
        PotentialChamber(nodes, faces, ports, degree=2),
    )
    for step in range(2):
        position = nodes + _random(torch.Generator().manual_seed(step), *nodes.shape, scale=1e-3)
        flow.prepare_operators(position)
        assert flow._prepared_operators[2] is None  # graph terms, spectrum deferred
        got = flow._step_operators(position)
        assert flow._prepared_operators is None
        for operators, want in zip(got, flow.operators(position), strict=True):
            for name in (
                "stiffness",
                "ports",
                "mean_basis",
                "volume_m3",
                "minimum_eigenvalue",
                "gram_asymmetry",
            ):
                _bitwise(getattr(operators, name), getattr(want, name))
            torch.testing.assert_close(operators.wall, want.wall, rtol=1e-14, atol=1e-20)
    # A position changed in place never takes the prepared terms.
    flow.prepare_operators(position)
    stale = flow._prepared_operators[3][0][0].clone()
    position[0, 0] += 2e-3
    got = flow._step_operators(position)
    assert not torch.equal(got[0].stiffness, stale)
    _bitwise(got[0].stiffness, flow.chambers[0].operators(position).stiffness)


def test_unsupported_structures_keep_the_eager_stages():
    fluid = SimpleNamespace(predicted_position=torch.zeros(3, device=DEVICE))
    base = SimpleNamespace(right_areas={"x": 1}, old_tv_area=None, sensitivity=None, fluid=fluid)
    assert circ_fused.supported(base)
    cpu = SimpleNamespace(predicted_position=torch.zeros(3))
    for change in (
        {"right_areas": None},
        {"old_tv_area": {}},
        {"sensitivity": 1},
        {"fluid": cpu},
    ):
        assert not circ_fused.supported(SimpleNamespace(**{**vars(base), **change}))
