"""Hydraulic force/work identities and actual-leaflet aperture coupling."""

import json
from dataclasses import replace

import numpy as np
import pytest
import torch

from cardioforger.valves.coarse_valve_hydraulics import (
    CoarseValveHydraulicOptions,
    CoarseValveHydraulics,
)
from cardioforger.valves.passive_valves import (
    PassiveValveModel,
    PassiveValveOptions,
    PassiveValveState,
)
from cardioforger.valves.valve_geometry import prepare_template_valve


def fixture(device="cpu"):
    angle = np.arange(24) * 2 * np.pi / 24
    nodes = np.column_stack((0.013 * np.cos(angle), 0.011 * np.sin(angle), np.zeros(24)))
    geometry = prepare_template_valve(
        "aortic",
        nodes,
        np.arange(24),
        np.array([0.0, 0, 1.0]),
        radial_rows=2,
        segments_per_leaflet=4,
    )
    model = PassiveValveModel(
        geometry, device=device, options=PassiveValveOptions(kinematics="unilateral_columns")
    )
    return model, torch.tensor(nodes, device=device, dtype=torch.float64)


@pytest.mark.parametrize("pressure", [-12000.0, -30.0, 0.0, 300.0, 16000.0])
def test_monotone_flow_solve_and_frozen_inertance_work(pressure):
    model = CoarseValveHydraulics(
        CoarseValveHydraulicOptions(
            proximal_resistance_pa_s_m3=6.6661e6,
            base_inertance_pa_s2_m3=2.5e4,
        )
    )
    old = torch.tensor(3e-4, dtype=torch.float64)
    copy = old.clone()
    flow, d = model.step(
        old, 0.001, pressure, 2e-4, extra_inertance_pa_s2_m3=7e3, fluid_pressure_correction_pa=130.0
    )
    assert d["finite"] and d["converged"]
    torch.testing.assert_close(old, copy, atol=0, rtol=0)
    assert flow.data_ptr() != old.data_ptr()
    assert abs(d["residual_pa"]) < 1e-10
    assert abs(d["frozen_inertance_energy_balance_error_j"]) < 1e-15
    torch.testing.assert_close(
        d["effective_pressure_work_j"],
        d["reservoir_pressure_work_j"] - d["fluid_pressure_correction_work_j"],
    )
    for key in ("proximal_dissipation_j", "throat_dissipation_j", "backward_euler_dissipation_j"):
        assert d[key] >= 0
    torch.testing.assert_close(
        d["pre_bulk_inertance_delta_pressure_pa"],
        d["inertial_pressure_drop_pa"] + d["throat_pressure_drop_pa"],
    )
    torch.testing.assert_close(
        d["local_throat_delta_pressure_pa"],
        2.5e4 * (flow - old) / 0.001 + d["throat_pressure_drop_pa"],
    )
    torch.testing.assert_close(
        d["local_leaflet_delta_pressure_pa"], d["local_throat_delta_pressure_pa"]
    )
    json.dumps(model.configuration_metadata)


def test_zero_inertia_orifice_limit_and_pressure_monotonicity():
    model = CoarseValveHydraulics()
    old = torch.zeros((), dtype=torch.float64)
    for pressure in (-100.0, 0.0, 100.0):
        flow, d = model.step(old, 0.001, pressure, 2e-4)
        expected = np.sign(pressure) * 2e-4 * np.sqrt(2 * abs(pressure) / 1059.9099)
        assert d["finite"] and d["converged"]
        assert float(flow) == pytest.approx(expected, abs=1e-18)
    pressures = torch.linspace(-10000, 10000, 41, dtype=torch.float64)

    def solve(dp):
        return model.step(old, 0.001, dp, 2e-4)[0]

    flows = torch.vmap(solve)(pressures)
    assert (flows.diff() > 0).all()
    assert (flows * pressures >= 0).all()


def test_aperture_is_objective_state_driven_and_anatomically_bounded():
    model, source = fixture()
    hydraulic = CoarseValveHydraulics(
        CoarseValveHydraulicOptions(
            subgrid_area_gain=12,
            maximum_area_m2=3e-4,
        )
    )
    rest = model.initial_state()
    closed = hydraulic.aperture(model, rest, source)
    state = PassiveValveState(source.new_tensor([0.3, 0.1, 0.4, -0.2, 0.2, 0.1]), rest.velocity)
    opened = hydraulic.aperture(model, state, source)
    assert opened["hydraulic_area_valid"]
    assert closed["geometric_aperture_m2"] < 1e-16
    assert opened["geometric_aperture_m2"] > 0
    assert opened["effective_area_m2"] <= 3e-4
    axis = source.new_tensor([0.2, -0.3, 0.7])
    axis = axis / axis.norm()
    rot = model._rotate(
        torch.eye(3, dtype=torch.float64), axis.expand(3, -1), source.new_tensor(0.7).expand(3)
    )
    moved = source @ rot + source.new_tensor([0.1, -0.2, 0.05])
    for key, value in opened.items():
        torch.testing.assert_close(
            hydraulic.aperture(model, state, moved)[key], value, rtol=1e-11, atol=1e-15
        )
    # Independent aperture: polygon area minus oriented triangle areas.
    vertices = model.vertices(state, source).numpy()
    ring = vertices[model.definition.annulus.vertex_ids]
    tri = vertices[model.definition.triangles]
    area = 0.5 * np.cross(ring, np.roll(ring, -1, axis=0)).sum(0)[2]
    area -= 0.5 * np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]).sum(0)[2]
    assert opened["geometric_aperture_m2"].item() == pytest.approx(area, abs=1e-16)

    # Actual q has a force-compatible differentiated area, not a z lookup.
    def area(q):
        return hydraulic.aperture(model, PassiveValveState(q, rest.velocity), source)[
            "geometric_aperture_m2"
        ]

    derivative = torch.func.grad(area)(state.q)
    eps = 1e-6
    for j in range(model.dofs):
        step = torch.eye(model.dofs, dtype=torch.float64)[j] * eps
        finite_difference = (area(state.q + step) - area(state.q - step)) / (2 * eps)
        torch.testing.assert_close(derivative[j], finite_difference, rtol=2e-6, atol=1e-13)


def test_smaller_area_restricts_flow_and_changes_returned_leaflet_pressure():
    hydraulic = CoarseValveHydraulics(
        CoarseValveHydraulicOptions(
            proximal_resistance_pa_s_m3=6.6661e6,
        )
    )
    old = torch.zeros((), dtype=torch.float64)
    small, ds = hydraulic.step(old, 0.001, 5000, 1e-5)
    large, dl = hydraulic.step(old, 0.001, 5000, 4e-4)
    assert 0 < small < large
    assert ds["local_leaflet_delta_pressure_pa"] > dl["local_leaflet_delta_pressure_pa"]
    # This is genuine hydraulic feedback: q area changes both transported blood
    # and its pressure traction, with no source opening variable as an input.


def test_backward_euler_approaches_analytic_inertial_orifice_transient():
    rho, area, inertia, pressure = 1060.0, 2e-4, 8e4, 1000.0
    b = rho / (2 * area**2)
    model = CoarseValveHydraulics(
        CoarseValveHydraulicOptions(
            density_kg_m3=rho,
            base_inertance_pa_s2_m3=inertia,
        )
    )
    duration = 0.02
    exact = np.sqrt(pressure / b) * np.tanh(np.sqrt(pressure * b) / inertia * duration)
    errors = []
    for dt in (0.002, 0.001, 0.0005):
        q = torch.zeros((), dtype=torch.float64)
        for _ in range(round(duration / dt)):
            q, d = model.step(q, dt, pressure, area)
            assert d["converged"]
        errors.append(abs(float(q) - exact))
    assert errors[1] < 0.6 * errors[0]
    assert errors[2] < 0.6 * errors[1]


def test_invalid_inputs_reject_without_silently_repairing_area_or_inertance():
    model = CoarseValveHydraulics()
    old = torch.zeros((), dtype=torch.float64)
    for area, extra in [(0, 0), (-1e-4, 0), (1e-4, -1), (float("nan"), 0)]:
        _, d = model.step(old, 0.001, 100, area, extra_inertance_pa_s2_m3=extra)
        assert not d["finite"] and not d["converged"]
    for dt in (0, -0.001, float("nan")):
        with pytest.raises(ValueError, match="dt_s"):
            model.step(old, dt, 100, 1e-4)
    with pytest.raises(ValueError, match="float64"):
        model.step(old.float(), 0.001, 100, 1e-4)
    with pytest.raises(ValueError):
        replace(CoarseValveHydraulicOptions(), subgrid_area_gain=-1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cpu_cuda_flow_aperture_and_derivative_parity():
    cpu, source = fixture()
    gpu, source_gpu = fixture("cuda:0")
    hydraulic = CoarseValveHydraulics()
    state = PassiveValveState(
        source.new_tensor([0.2, 0.1, 0.3, -0.1, 0.25, 0.05]), source.new_zeros(6)
    )
    state_gpu = PassiveValveState(state.q.cuda(), state.velocity.cuda())
    a = hydraulic.aperture(cpu, state, source)
    b = hydraulic.aperture(gpu, state_gpu, source_gpu)
    for key in a:
        torch.testing.assert_close(a[key], b[key].cpu(), rtol=1e-11, atol=1e-15)

    def solve(dp, device):
        return hydraulic.step(
            torch.zeros((), dtype=torch.float64, device=device),
            0.001,
            dp,
            2e-4,
            extra_inertance_pa_s2_m3=1e4,
        )[0]

    p = torch.tensor(1000.0, dtype=torch.float64)
    torch.testing.assert_close(solve(p, "cpu"), solve(p.cuda(), "cuda:0").cpu())
    torch.testing.assert_close(
        torch.func.grad(lambda dp: solve(dp, "cpu"))(p),
        torch.func.grad(lambda dp: solve(dp, "cuda:0"))(p.cuda()).cpu(),
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_graph_replays_actual_q_pressure_and_old_flow_inputs():
    model, source = fixture("cuda:0")
    hydraulic = CoarseValveHydraulics(
        CoarseValveHydraulicOptions(base_inertance_pa_s2_m3=2e4, maximum_area_m2=3e-4)
    )
    context = model._context(source)
    state = model.initial_state()
    pressure = source.new_tensor(1000.0)
    old_flow = source.new_zeros(())
    result = {}

    def evaluate():
        area = hydraulic.aperture(model, state, source, prepared_context=context)
        result["flow"], result["diagnostics"] = hydraulic.step(
            old_flow, 0.001, pressure, area["effective_area_m2"]
        )

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        evaluate()
        evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        evaluate()
    torch.cuda.current_stream().wait_stream(stream)
    accepted = old_flow.clone()
    for p, theta, q0 in [(1000, 0.2, 1e-4), (-3000, 0.1, 2e-4), (500, 0.3, -1e-4)]:
        pressure.fill_(p)
        state.q.copy_(source.new_tensor([theta, 0.1, theta, -0.1, theta, 0.05]))
        old_flow.fill_(q0)
        area = hydraulic.aperture(model, state, source)
        eager, eager_d = hydraulic.step(old_flow, 0.001, pressure, area["effective_area_m2"])
        graph.replay()
        torch.testing.assert_close(result["flow"], eager, rtol=1e-12, atol=1e-16)
        for key, value in eager_d.items():
            torch.testing.assert_close(result["diagnostics"][key], value, rtol=1e-11, atol=1e-13)
    assert accepted == 0
