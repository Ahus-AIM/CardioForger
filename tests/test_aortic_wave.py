"""Segmented wave aortic lumen: closed segment volumes, wave speed, mass and uniform limit."""

import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.coupling.aortic_lumen import (
    OUTLET_DISK,
    VALVE_DISK,
    WALL,
    AorticLumen,
)
from cardioforger.coupling.aortic_wave import (
    SEGMENT_LABEL_BASE,
    AorticWave,
)
from cardioforger.coupling.circulation import MMHG_TO_PA

pytest.importorskip("vtk")
from cardioforger.components.ct_mesh import aortic_wave as prep

RADIUS, LENGTH, RINGS, AROUND = 0.012, 0.30, 90, 24
PARAMETERS = {"SysArtCompli": 1.2225, "SysArtVolumeUnstr": 800.0, "SysPerResist": 0.6}
YOUNG, THICKNESS = 0.4e6, 1.0e-3  # thin elastic tube wall: Moens-Korteweg speed c = 3.97 m/s
AREA_SLOPE = 2 * np.pi * RADIUS**3 / (YOUNG * THICKNESS)  # dA/dp of a thin cylinder (m^2/Pa)
RHO = 1059.9099


def tube(curve=0.0):
    """Closed straight (or bent) tube: wall 175, valve disk 173 (outward from the lumen's side
    reversed as the heart's surface), distal disk 176; metres."""
    z = np.linspace(0, LENGTH, RINGS + 1)
    angle = np.linspace(0, 2 * np.pi, AROUND, endpoint=False)
    nodes = [
        [RADIUS * math.cos(a) + curve * zz**2, RADIUS * math.sin(a), zz] for zz in z for a in angle
    ]
    first_centre, last_centre = len(nodes), len(nodes) + 1
    nodes += [[curve * 0.0, 0.0, 0.0], [curve * LENGTH**2, 0.0, LENGTH]]
    ring = lambda i, k: i * AROUND + k % AROUND  # noqa: E731
    wall = []
    for i in range(RINGS):
        for k in range(AROUND):
            a, b, c, d = ring(i, k), ring(i, k + 1), ring(i + 1, k), ring(i + 1, k + 1)
            wall += [[a, b, d], [a, d, c]]
    outlet = [[ring(RINGS, k), ring(RINGS, k + 1), last_centre] for k in range(AROUND)]
    inlet = [[ring(0, k), first_centre, ring(0, k + 1)] for k in range(AROUND)]
    inlet = [t[::-1] for t in inlet]  # the heart's surface faces out of the lumen: stored reversed
    surfaces = {
        WALL: np.array(wall),
        VALVE_DISK: np.array(inlet),
        OUTLET_DISK: np.array(outlet),
    }
    return surfaces, np.array(nodes, float)


@pytest.fixture(scope="module")
def prepared(tmp_path_factory):
    surfaces, nodes = tube()
    arrays, report = prep.segment_geometry(surfaces, nodes)
    arrays["segment_compliance_ml_per_mmhg"] = AREA_SLOPE * arrays["segment_length_m"] * 133.322e6
    path = tmp_path_factory.mktemp("wave") / "aortic-wave.npz"
    np.savez(path, **arrays)
    case = SimpleNamespace(
        initial_position=torch.as_tensor(nodes),
        surfaces={k: torch.as_tensor(v) for k, v in surfaces.items()},
    )
    return case, nodes, arrays, report, path


def make_wave(prepared, wall_compliance=0.3):
    case, _nodes, _arrays, _report, path = prepared
    case = SimpleNamespace(initial_position=case.initial_position, surfaces=dict(case.surfaces))
    return AorticWave(case, PARAMETERS, 80.0, wall_compliance, path, RHO), case


def test_geometry_rule_and_exact_closed_sum(prepared):
    _case, _nodes, arrays, report, _path = prepared
    n = report["segments"]
    assert n == round(LENGTH * 1e3 / prep.SEGMENT_MM)
    assert report["closure_difference_ml"] == pytest.approx(0, abs=1e-12)
    assert report["interface_loops"] == n - 1  # one ring per interface
    volume = np.pi * RADIUS**2 * LENGTH * 1e6
    assert report["reference_volume_ml"] == pytest.approx(volume, rel=0.02)
    # a straight tube: equal segments, section area near pi r^2
    reference = arrays["segment_reference_volume_ml"] / arrays["segment_length_m"]  # mL/m
    assert reference.std() / reference.mean() < 0.06  # ring discretization of the cut
    assert arrays["area_m2"].mean() == pytest.approx(np.pi * RADIUS**2, rel=0.02)


def test_segment_volumes_sum_to_the_lumen_volume_under_motion(prepared):
    wave, case = make_wave(prepared)
    generator = torch.Generator().manual_seed(1)
    nodes = case.initial_position
    for scale in (1.0, 1.04):
        moved = nodes * scale + 2e-3 * torch.randn(
            nodes.shape, generator=generator, dtype=nodes.dtype
        )
        segments = wave.segment_volumes_ml(moved)
        assert float(segments.sum()) == pytest.approx(float(wave.volume_ml(moved)), abs=1e-9)
    # Torch twin equals the NumPy reference of the preparation
    surfaces = {k: v.numpy() for k, v in case.surfaces.items()}
    faces, _ = prep.lumen_faces(surfaces)
    reference = prep.Segments(faces, wave.group.numpy(), wave.n).volumes_ml(moved.numpy())
    np.testing.assert_allclose(wave.segment_volumes_ml(moved).numpy(), reference, rtol=1e-12)
    # a bent copy of the tube: the identity does not depend on straightness
    bent_surfaces, bent_nodes = tube(curve=0.4)
    _arrays, report = prep.segment_geometry(bent_surfaces, bent_nodes)
    assert report["closure_difference_ml"] == pytest.approx(0, abs=1e-12)
    assert report["segments"] >= 14


def test_wall_loads_cover_the_wall_exactly_once(prepared):
    wave, case = make_wave(prepared)
    covered = torch.cat([case.surfaces[label] for label in wave.labels])
    assert len(covered) == len(case.surfaces[WALL])
    assert wave.labels[0] == SEGMENT_LABEL_BASE
    loads = wave.pressure_loads_pa(torch.full((wave.n,), 90.0, dtype=torch.float64))
    assert all(float(v) == pytest.approx(10 * MMHG_TO_PA) for v in loads.values())
    state = torch.zeros(17, dtype=torch.float64)
    state[1] = wave.reference_volume_ml + wave.downstream_volume_ml(torch.tensor(80.0))
    pressures, flows = wave.initial_state(state, case.initial_position)
    assert torch.allclose(pressures, torch.full_like(pressures, 80.0))
    assert not flows.any() and len(flows) == wave.n - 1


class LinearWall:
    """Mock wall: V_i = V_i0 + dA/dp * ds * (p_i - p_ref); the 3D wall replaced by an exact law."""

    def __init__(self, wave, area_slope_m2_per_pa=AREA_SLOPE):
        self.wave = wave
        self.reference = torch.as_tensor(
            np.pi * RADIUS**2 * wave.segment_length_m * 1e6, dtype=torch.float64
        )
        slope = area_slope_m2_per_pa * wave.segment_length_m * MMHG_TO_PA * 1e6  # mL/mmHg
        self.slope = torch.as_tensor(slope, dtype=torch.float64)

    def volumes(self, pressures):
        return self.reference + self.slope * (pressures - self.wave.reference_pressure_mmhg)


class Line:
    """The wave lumen with the mock wall and a mock circulation (S, peripheral R behind Z_c)."""

    def __init__(self, wave, wall):
        self.wave, self.wall = wave, wall
        self.venous = wave.reference_pressure_mmhg  # in equilibrium: no runoff at rest
        n = wave.n
        self.p = torch.full((n,), wave.reference_pressure_mmhg, dtype=torch.float64)
        self.node = torch.tensor(wave.reference_pressure_mmhg, dtype=torch.float64)
        self.q = torch.zeros(n - 1, dtype=torch.float64)
        self.s = wall.volumes(self.p).sum() + wave.downstream_volume_ml(self.node)

    def residual(self, unknown, inflow, dt):
        wave, n = self.wave, self.wave.n
        p, node = unknown[:n], unknown[n]
        flows = wave.interface_flows_ml_s(p, self.q, dt)
        outflow = wave.outflow_ml_s(p[-1], node)
        runoff = (0.5 * (self.node + node) - self.venous) / wave.peripheral_resistance_mmhg_s_ml
        s_new = self.s + dt * (inflow - runoff)
        rows = wave.residual_ml(
            self.wall.volumes(p), self.wall.volumes(self.p), inflow, flows, outflow, dt
        )
        node_row = self.wall.volumes(p).sum() + wave.downstream_volume_ml(node) - s_new
        return torch.cat((rows, node_row[None])), flows, s_new

    def step(self, inflow, dt):
        start = torch.cat((self.p, self.node[None]))
        inflow = torch.as_tensor(inflow, dtype=torch.float64)

        def function(u):
            return self.residual(u, inflow, dt)[0]

        jacobian = torch.autograd.functional.jacobian(function, start)
        unknown = start - torch.linalg.solve(jacobian, function(start))
        residual, flows, s_new = self.residual(unknown, inflow, dt)
        self.p, self.node, self.q, self.s = unknown[:-1], unknown[-1], flows, s_new
        return residual


def run_pulse(wave, steps, inflow_of, dt=1e-3):
    line = Line(wave, LinearWall(wave))
    history = []
    for k in range(steps):
        residual = line.step(inflow_of((k + 1) * dt), dt)
        assert float(residual.abs().max()) < 1e-9
        history.append(line.p.numpy().copy() - wave.reference_pressure_mmhg)
    return line, np.array(history), (np.arange(steps) + 1) * dt


def crossing(trace, time, level, after=0):
    k = after + int(np.flatnonzero(trace[after:] >= level)[0])
    return time[k - 1] + (level - trace[k - 1]) / (trace[k] - trace[k - 1]) * (
        time[k] - time[k - 1]
    )


def test_characteristic_impedance_is_derived_from_the_prepared_compliance(prepared):
    wave, _case = make_wave(prepared)
    c_mk = math.sqrt(YOUNG * THICKNESS / (2 * RHO * RADIUS))
    assert wave.wave_speed_m_s[-1] == pytest.approx(c_mk, rel=0.02)  # c^2 = A ds / (rho C)
    z_pa = RHO * c_mk / (np.pi * RADIUS**2)
    assert wave.characteristic_impedance_mmhg_s_ml == pytest.approx(
        z_pa * 1e-6 / MMHG_TO_PA, rel=0.03
    )
    assert wave.peripheral_resistance_mmhg_s_ml == pytest.approx(
        PARAMETERS["SysPerResist"] - wave.characteristic_impedance_mmhg_s_ml
    )
    # total systemic resistance preserved: peripheral part plus Z_c is the settings value
    assert wave.peripheral_resistance_mmhg_s_ml + wave.characteristic_impedance_mmhg_s_ml == (
        pytest.approx(PARAMETERS["SysPerResist"])
    )
    case, _n, _a, _r, path = prepared
    with pytest.raises(ValueError, match="well below the peripheral resistance"):
        AorticWave(
            SimpleNamespace(initial_position=case.initial_position, surfaces=dict(case.surfaces)),
            {**PARAMETERS, "SysPerResist": 0.5 * wave.characteristic_impedance_mmhg_s_ml},
            80.0,
            0.3,
            path,
            RHO,
        )


def test_straight_tube_wave_speed_matches_moens_korteweg(prepared):
    wave, _case = make_wave(prepared)
    c_mk = math.sqrt(YOUNG * THICKNESS / (2 * RHO * RADIUS))
    assert math.sqrt(np.pi * RADIUS**2 / (RHO * AREA_SLOPE)) == pytest.approx(c_mk, rel=1e-12)
    dt = 1e-3
    _line, history, time = run_pulse(wave, 60, lambda t: 100.0 * min(1.0, t / 0.01), dt)
    first, last = 3, 9
    level = 0.5 * wave.characteristic_impedance_mmhg_s_ml * 100.0  # half of the front Z_c * Q
    arrival = [crossing(history[:, i], time, level) for i in range(first, last + 1)]
    speed = wave.segment_length_m[first:last].sum() / (arrival[-1] - arrival[0])
    assert speed == pytest.approx(c_mk, rel=0.05)
    assert (np.diff(arrival) >= 0).all()  # no front faster than the physical one


def reflected_share(wave, width=0.020):
    """Largest return after a half-sine inflow pulse, relative to the pulse at station 11."""
    _line, history, time = run_pulse(
        wave,
        300,
        lambda t: 100.0 * math.sin(math.pi * t / width) if t < width else 0.0,
    )
    arrival = time[history[:, 11].argmax()]
    # the outlet reflection (3 segments away) returns about 29 ms later; its own reflection at
    # the closed valve end is much later
    after = (time > arrival + 0.020) & (time < arrival + 0.070)
    return np.abs(history[after, 11]).max() / history[:, 11].max()


def test_the_matched_outlet_halves_the_reflection_of_the_lumped_compliance(prepared):
    matched, _ = make_wave(prepared)
    two_element, _ = make_wave(prepared)
    two_element.characteristic_impedance_mmhg_s_ml = (
        1e-6  # a bare compliance: Gamma -> -1 at high f
    )
    two_element.peripheral_resistance_mmhg_s_ml = PARAMETERS["SysPerResist"]
    share, bare = reflected_share(matched), reflected_share(two_element)
    # What returns from the matched outlet is the slow part of the pulse (its net volume against
    # R_peripheral, Gamma(0) = R / (R + 2 Z_c), physiological); the fast part is absorbed.
    assert share < 0.30
    assert share < 0.5 * bare  # measured 0.23 against 0.50 (and 9.5 against 34 mmHg ringing)


def test_mass_is_conserved_including_the_downstream_node(prepared):
    wave, _case = make_wave(prepared)
    line = Line(wave, LinearWall(wave))
    dt = 1e-3
    start = float(line.s - line.wall.volumes(line.p).sum() - wave.downstream_volume_ml(line.node))
    for k in range(40):
        line.step(300.0 * math.sin(math.pi * k / 40), dt)
    drift = float(line.s - line.wall.volumes(line.p).sum() - wave.downstream_volume_ml(line.node))
    assert drift - start == pytest.approx(0, abs=1e-9)  # S = sum V_i + V_downstream(p_c) closed


def test_vanishing_inertance_and_impedance_reduce_to_the_uniform_lumen(prepared):
    wave, _case = make_wave(prepared)
    wave.inertance = wave.inertance * 1e-6
    wave.resistance = wave.resistance * 1e-6
    wave.characteristic_impedance_mmhg_s_ml = 1e-9
    wave.peripheral_resistance_mmhg_s_ml = 1e9  # no runoff: the inflow is stored
    dt = 1e-3
    line = Line(wave, LinearWall(wave, 1e-8))
    line.step(50.0, dt)
    pressures = torch.cat((line.p, line.node[None]))
    rise = float(pressures.mean()) - wave.reference_pressure_mmhg
    assert float(pressures.max() - pressures.min()) < 0.02 * rise  # one pressure along the lumen
    # the uniform equation: sum V_i(p) + V_down(p) = S_new, solved for one pressure (linear)
    slope = float(line.wall.slope.sum()) + wave.downstream_compliance_ml_per_mmhg
    uniform = wave.reference_pressure_mmhg + dt * 50.0 / slope
    assert float(pressures.mean()) == pytest.approx(
        uniform, abs=5e-3 * (uniform - wave.reference_pressure_mmhg)
    )


def test_resistance_floor_and_damping_over_the_transit(prepared):
    wave, _case = make_wave(prepared)
    # Poiseuille from the section area: amplitude factor exp(-R/(2L) t) over the 60 ms transit
    rate = wave.resistance_np / (2 * wave.inertance_np)
    assert (rate * 0.06).max() < 0.02  # under 2 % amplitude loss: viscosity is not a tuning knob
    assert (wave.inertance_np > 0).all() and (wave.resistance_np > 0).all()


def test_geometry_of_other_faces_is_refused(prepared):
    case, _nodes, _arrays, _report, path = prepared
    other = SimpleNamespace(
        initial_position=case.initial_position,
        surfaces={**case.surfaces, WALL: case.surfaces[WALL].flip(0)},
    )
    with pytest.raises(ValueError, match="other lumen faces"):
        AorticWave(other, PARAMETERS, 80.0, 0.3, path, RHO)


def test_the_uniform_lumen_is_untouched_by_the_wave_module(prepared):
    case, *_ = prepared
    uniform = AorticLumen(case, PARAMETERS, 80.0, 0.3)
    assert uniform.identity["model"] == "uniform-pressure-fitted-aortic-lumen-v1"
    wave, _ = make_wave(prepared)
    assert wave.identity["model"] == "segmented-wave-fitted-aortic-lumen-v2"
    assert wave.reference_volume_ml == uniform.reference_volume_ml
    assert float(wave.volume_ml(case.initial_position)) == float(
        uniform.volume_ml(case.initial_position)
    )
