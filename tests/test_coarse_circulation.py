"""Conservative prescribed-left transport and unchanged native right circulation."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from test_valve_retry import retry_fixture

from cardioforger.coupling.aortic_lumen import (
    OSTIUM_DISKS,
    OUTLET_DISK,
    VALVE_DISK,
    WALL,
    AorticLumen,
)
from cardioforger.coupling.circulation import WholeHeartCirculation
from cardioforger.coupling.coarse_circulation import _cpu_rates, advance_prescribed_left
from cardioforger.mechanics.boundary import pressure_force


@pytest.fixture
def settings(tmp_path):
    golden = json.loads((Path(__file__).parent / "test_cardiac_models_golden.json").read_text())
    path = tmp_path / "settings.xml"
    path.write_text(golden["settings_xml"])
    return path


def inputs(settings, device="cpu"):
    circ = WholeHeartCirculation(settings, device=device)
    state = circ.initial_state([120.0, 75.0, 130.0, 65.0])
    pressure = state.new_tensor([92.0, 5.0, 18.0, 10.0])
    flow = state.new_tensor([3e-4, 2e-4, 1.5e-4])
    return circ, state, pressure, flow


@pytest.mark.parametrize("sign", [-1.0, 1.0])
def test_prescribed_left_exact_transport_mass_and_immutable_history(settings, sign):
    circ, state, p4, q3 = inputs(settings)
    q3 *= sign
    before = state.clone()
    out = advance_prescribed_left(circ, state, 0.0037, p4, q3)
    torch.testing.assert_close(state, before, atol=0, rtol=0)
    assert out.data_ptr() != state.data_ptr()
    assert out[8] == q3[0] * 1e6 and out[11] == q3[1] * 1e6
    assert out[12] == state[12] and out[15] == state[15]
    assert float(out[0] - state[0]) == pytest.approx(
        float((q3[1] - q3[0]) * 1e6 * 0.0037), abs=2e-12
    )
    assert float(out[7] - state[7]) == pytest.approx(
        float((q3[2] - q3[1]) * 1e6 * 0.0037), abs=2e-12
    )
    assert out[:8].sum() == pytest.approx(float(state[:8].sum()), abs=3e-12)


def test_cpu_oracle_preserves_original_right_and_peripheral_derivatives(settings):
    circ, state, p4, q3 = inputs(settings)
    q3 = torch.stack((state[8], state[11], circ.algebraics(state, p4)[11])) * 1e-6
    expected = circ.rates(state, p4).numpy()
    expected[[8, 11, 12, 15]] = 0
    actual = _cpu_rates(state.numpy(), p4.numpy(), q3.numpy(), circ.parameters)
    np.testing.assert_allclose(actual, expected, rtol=2e-15, atol=1e-10)
    assert abs(actual[:8].sum()) < 1e-10


def test_unused_left_opening_does_not_drive_flow_or_transport(settings):
    circ, state, p4, q3 = inputs(settings)
    different = state.clone()
    different[[12, 15]] = state.new_tensor([0.8, 0.9])
    different[[8, 11]] = state.new_tensor([-1000, 4000])
    a = advance_prescribed_left(circ, state, 0.001, p4, q3)
    b = advance_prescribed_left(circ, different, 0.001, p4, q3)
    keep = [i for i in range(17) if i not in (12, 15)]
    torch.testing.assert_close(a[keep], b[keep], atol=0, rtol=0)
    torch.testing.assert_close(b[[12, 15]], different[[12, 15]], atol=0, rtol=0)
    zero = advance_prescribed_left(circ, state, 0, p4, q3)
    assert zero[8] == 300 and zero[11] == 200
    torch.testing.assert_close(zero[:8], state[:8], atol=0, rtol=0)
    with pytest.raises(ValueError, match="nonnegative"):
        advance_prescribed_left(circ, state, -1, p4, q3)


def test_direct_valve_pressure_trials_do_not_accept_retry_or_read_device_scalars(monkeypatch):
    system, old, accepted, calls = retry_fixture(monkeypatch)

    def forbidden(*args, **kwargs):
        raise AssertionError("unchecked trial must not inspect/accept/retry diagnostics")

    monkeypatch.setattr(system, "_report_checks", forbidden)
    monkeypatch.setattr(system, "_accept_reports", forbidden)
    monkeypatch.setattr(system, "_retry_one", forbidden)
    # Catch accidental tensor.item()/bool()/cpu() host reads as well.
    monkeypatch.setattr(torch.Tensor, "item", forbidden)
    monkeypatch.setattr(torch.Tensor, "__bool__", forbidden)
    monkeypatch.setattr(torch.Tensor, "cpu", forbidden)
    result = system.advance_with_pressures(
        old,
        accepted.mechanics.position,
        old[0].q.new_tensor([10.0, 20.0, 30.0]),
        0.001,
        check=False,
    )
    assert calls == [0, 1, 2]
    assert len(result) == 3 and len(system.last_diagnostics) == 3
    assert system.last_retry_attempts == []


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_cuda_prescribed_left_matches_independent_cpu_and_graph_replay(settings):
    cpu, s, p, q = inputs(settings)
    gpu, sg, pg, qg = inputs(settings, "cuda:0")
    original = sg.clone()
    for step in range(15):
        q = q.new_tensor([3e-4 * np.sin(step * 0.2), 2e-4 * np.cos(step * 0.1), 1.5e-4])
        qg.copy_(q)
        s = advance_prescribed_left(cpu, s, 0.001, p, q)
        sg = advance_prescribed_left(gpu, sg, 0.001, pg, qg)
        torch.testing.assert_close(sg.cpu(), s, rtol=2e-12, atol=2e-10)
    # Kernel compilation and allbuffers warmed before capture.
    frozen = sg.clone()
    advance_prescribed_left(gpu, frozen, 0.001, pg, qg)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        output = advance_prescribed_left(gpu, frozen, 0.001, pg, qg)
    for value in (1e-4, -2e-4, 4e-4):
        qg[0].fill_(value)
        eager = advance_prescribed_left(gpu, frozen, 0.001, pg, qg)
        graph.replay()
        torch.testing.assert_close(output, eager, rtol=0, atol=0)
        assert float(output[:8].sum()) == pytest.approx(float(original[:8].sum()), abs=1e-10)


def _aortic_geometry():
    nodes = torch.tensor(
        [[0.0, 0.0, 0.0], [0.03, 0.0, 0.0], [0.0, 0.03, 0.0], [0.0, 0.0, 0.03]],
        dtype=torch.float64,
    )
    return SimpleNamespace(
        initial_position=nodes,
        surfaces={
            WALL: torch.tensor([[0, 1, 3], [0, 3, 2]]),
            VALVE_DISK: torch.tensor([[0, 1, 2]]),
            OUTLET_DISK: torch.tensor([[1, 2, 3]]),
        },
    )


def test_lumen_geometry_and_reference_pressure(settings):
    circ, _, _, _ = inputs(settings)
    case = _aortic_geometry()
    reference = 80.0
    part = 0.25 * circ.parameters["SysArtCompli"]
    aorta = AorticLumen(case, circ.parameters, reference, part)
    assert aorta.reference_volume_ml == pytest.approx(4.5)
    volume = aorta.volume_ml(case.initial_position + 0.2)
    assert float(volume) == pytest.approx(4.5)
    dilated = aorta.volume_ml(case.initial_position * 1.05)
    assert float(dilated) == pytest.approx(4.5 * 1.05**3)
    assert aorta.pressure_load_pa(reference) == 0
    pressure = torch.tensor(90.0, dtype=torch.float64)
    wall_force = pressure_force(
        case.initial_position, case.surfaces, {WALL: aorta.pressure_load_pa(pressure)}
    )
    assert (
        float(wall_force[1, 1]) > 0
    )  # Inward mechanical residual, physical pressure points outward.
    assert wall_force[1, 2] == 0  # No pressure force from the valve or outlet cap.
    total = volume + aorta.downstream_volume_ml(pressure)
    torch.testing.assert_close(aorta.pressure_mmhg(total, volume), pressure)
    assert aorta.pressure_mmhg(total, dilated) < pressure
    with pytest.raises(ValueError, match="wall compliance below"):
        AorticLumen(case, circ.parameters, reference, circ.parameters["SysArtCompli"])
    case.surfaces[OUTLET_DISK] = case.surfaces[OUTLET_DISK].flip(1)
    with pytest.raises(ValueError, match="coherently oriented"):
        AorticLumen(case, circ.parameters, reference, part)


def test_lumen_without_ostia_is_unchanged(settings):
    """No 188 in the case: closed faces and identity exactly as before the ostium ports."""
    circ, _, _, _ = inputs(settings)
    case = _aortic_geometry()
    aorta = AorticLumen(case, circ.parameters, 80.0, 0.25 * circ.parameters["SysArtCompli"])
    s = case.surfaces
    expected = torch.cat((s[WALL], s[VALVE_DISK].flip(1), s[OUTLET_DISK]))
    assert torch.equal(aorta.surfaces[WALL], expected)
    assert list(aorta.identity) == [
        "model", "surfaces_wall_lv_disk_distal_disk", "reference_pressure_mmhg",
        "reference_lumen_volume_ml", "reference_wall_compliance_ml_per_mmhg",
        "downstream_compliance_ml_per_mmhg", "downstream_reference_volume_ml",
        "pressure_traction", "arterial_pressure_integration",
    ]  # fmt: skip


def test_lumen_with_ostium_port_disk(settings):
    """A coronary ostium disk (188) closes the lumen like the outlet: in the volume, unloaded."""
    circ, _, _, _ = inputs(settings)
    case = _aortic_geometry()
    case.initial_position = torch.cat(
        (case.initial_position, case.initial_position[1:].mean(0, keepdim=True))
    )
    case.surfaces[OUTLET_DISK] = torch.tensor([[1, 2, 4], [2, 3, 4]])
    case.surfaces[OSTIUM_DISKS] = torch.tensor([[3, 1, 4]])
    aorta = AorticLumen(case, circ.parameters, 80.0, 0.25 * circ.parameters["SysArtCompli"])
    assert aorta.reference_volume_ml == pytest.approx(4.5)
    assert aorta.identity["ostium_port_disks"] == [OSTIUM_DISKS]
    force = pressure_force(
        case.initial_position, case.surfaces, {WALL: aorta.pressure_load_pa(90.0)}
    )
    assert torch.all(force[4] == 0)  # the disk-only node gets no traction
    case.surfaces[OSTIUM_DISKS] = case.surfaces[OSTIUM_DISKS].flip(1)
    with pytest.raises(ValueError, match="coherently oriented"):
        AorticLumen(case, circ.parameters, 80.0, 0.25 * circ.parameters["SysArtCompli"])


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("flow_ml_s", [-10.0, 175.0])
def test_geometric_storage_and_peripheral_outlet_mass(settings, flow_ml_s, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA not available")
    circ, old_state, chambers, flows = inputs(settings, device)
    case = _aortic_geometry()
    aorta = AorticLumen(case, circ.parameters, 80.0, 0.25 * circ.parameters["SysArtCompli"])
    dt = 0.002
    old_lumen = old_state.new_tensor(aorta.reference_volume_ml)
    initial_pressure = old_state.new_tensor(80.0)
    pressure = old_state.new_tensor(82.0)
    old_state[1] = old_lumen + aorta.downstream_volume_ml(initial_pressure)
    flows[0] = flow_ml_s * 1e-6
    output = advance_prescribed_left(
        circ, old_state, dt, chambers, flows, arterial_pressure=(initial_pressure + pressure) / 2
    )
    volume = output[1] - aorta.downstream_volume_ml(pressure)
    report = aorta.step_report(
        initial_pressure,
        pressure,
        old_lumen,
        volume,
        old_state,
        chambers[1],
        flows[0] * 1e6,
        dt,
        circ.parameters,
    )
    assert float(report["mass_residual_ml"]) == pytest.approx(0, abs=2e-10)
    assert float(output[:8].sum()) == pytest.approx(float(old_state[:8].sum()), abs=1e-10)
    assert float(output[0] - old_state[0]) == pytest.approx(
        (float(flows[1]) * 1e6 - flow_ml_s) * dt, abs=2e-10
    )


def test_peripheral_resistance_behind_a_series_impedance(settings):
    """The wave lumen reduces the runoff resistance by its Z_c; nominal stays recorded."""
    circ, _, _, _ = inputs(settings)
    nominal = circ.parameters["SysPerResist"]
    assert circ.nominal_systemic_peripheral_resistance == nominal
    circ.set_systemic_peripheral_resistance(0.75 * nominal)
    assert circ.parameters["SysPerResist"] == 0.75 * nominal
    assert circ.nominal_systemic_peripheral_resistance == nominal
    for bad in (0.0, -1.0, 1.01 * nominal):
        with pytest.raises(ValueError, match="peripheral resistance"):
            circ.set_systemic_peripheral_resistance(bad)
