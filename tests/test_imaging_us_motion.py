"""Saved echo-state interpolation: independent kinematics and coherent RF controls."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from imaging_support import make_frame
from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

from cardioforger.imaging.materials import MaterialSet
from cardioforger.imaging.us.engine import USEngine
from cardioforger.imaging.us.motion import SavedEchoStates, saved_state_plan
from cardioforger.imaging.us.protocol import USProbe, USProtocol, USSurfaces
from cardioforger.imaging.us.renderer import USRenderer


def test_cli_loads_actual_brackets_without_expanding_acquisition_times(tmp_path):
    import json

    from beat_record_support import write_case_run
    from test_imaging_us import write_case

    from cardioforger.cli import main
    from cardioforger.imaging.materials import default_config_path

    positions, cells, labels, surfaces = us_mesh()
    case = tmp_path / "case"
    write_case(case, positions, cells, labels, surfaces)
    run = write_case_run(
        tmp_path / "run", case, [{"time_s": t, "position": positions} for t in [0.0, 0.004, 0.008]]
    )
    p = protocol(motion_sampling="linear_saved_state")
    config = tmp_path / "protocol.json"
    config.write_text(json.dumps(p.to_dict()))
    output = tmp_path / "out"
    assert main([
        'render-us', str(run), '--native-only', '--case', str(case),
        '--roles', str(default_config_path('roles_karlsruhe_default.json')),
        '--materials', str(default_config_path('acoustic_materials_default.json')),
        '--protocol', str(config), '--output', str(output), '--device', 'cpu', '--seed', '2',
    ]) == 0  # fmt: skip
    metadata = json.loads((output / "metadata.json").read_text())
    assert [f["time_s"] for f in metadata["frames"]["used"]] == [0.0, 0.004]
    exported = np.load(output / "bmode.npz")
    np.testing.assert_array_equal(exported["frame_times_s"], [0.001])


def protocol(**changes):
    values = dict(
        elements=8,
        transmits=5,
        lines=12,
        samples_axial=32,
        frames=1,
        start_time_s=0.001,
        frame_interval_s=0.01,
        scatterers_per_mm3=0.001,
        blood_scatterers_per_mm3=0.001,
        surfaces=USSurfaces(),
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
    )
    values.update(changes)
    return small_protocol(**values)


def test_motion_policy_identity_and_explicit_default_omission():
    original = protocol()
    values = original.to_dict()
    values["acquisition"] = {"motion_sampling": "nearest"}
    explicit = USProtocol.from_dict(values)
    assert explicit.identity() == original.identity()
    assert "acquisition" not in explicit.to_dict()
    candidate = replace(original, motion_sampling="linear_saved_state")
    assert candidate.identity() != original.identity()
    assert USProtocol.from_dict(candidate.to_dict()).identity() == candidate.identity()
    with pytest.raises(ValueError, match="motion_sampling"):
        replace(original, motion_sampling="linear")


def test_plan_exact_knots_and_begin_end_bracketing():
    lower, upper, weight = saved_state_plan([0, 0.002, 0.004, 0.008], [0, 0.004, 0.008], 0)
    assert lower.tolist() == [0, 0, 1, 2]
    assert upper.tolist() == [0, 1, 1, 2]
    assert weight.tolist() == [0, 0.5, 0, 0]
    for queries, listen in [([-0.0001], 0), ([0.0081], 0), ([0.0079], 0.0002)]:
        with pytest.raises(ValueError, match="bracket"):
            saved_state_plan(queries, [0, 0.004, 0.008], listen)
    for source in [[0, 0], [0, float("nan")], [1, 0]]:
        with pytest.raises(ValueError, match="increasing"):
            saved_state_plan([0], source, 0)


def test_cache_has_two_endpoints_exact_knot_identity_and_fractional_occupancy():
    calls = []

    def endpoint(i):
        calls.append(i)
        return {
            "probe_points": torch.tensor([[0.0, 0.0, 0.02 + 0.001 * i]]),
            # Binary endpoint suppression: midpoint is deliberately fractional,
            # unlike an exact intermediate binary-occupancy evaluation.
            "amplitude": torch.tensor([0.0 if i == 0 else 2.0]),
            "excluded": torch.tensor(1.0 if i == 0 else 0.0),
            "shadow_stat": None,
        }

    states = SavedEchoStates(endpoint)
    knot = states.sample(0, 0, 0)
    assert knot is states.cache[0]
    midpoint = states.sample(0, 1, 0.5)
    assert midpoint["amplitude"].item() == 1
    assert midpoint["excluded"].item() == 0.5
    states.sample(0, 1, 0.9)
    states.sample(1, 2, 0.2)
    assert calls == [0, 1, 2] and len(states.cache) == 2
    torch.testing.assert_close(knot["amplitude"], torch.zeros(1), rtol=0, atol=0)


@pytest.mark.parametrize("cadence", [0.002, 0.004, 0.007])
@pytest.mark.parametrize("cloud_size", [1, 128])
@pytest.mark.parametrize("speed", [-0.1, 0.0, 0.1])
def test_point_and_coherent_speckle_follow_analytic_pulse_time_trajectory(
    cadence, cloud_size, speed
):
    p = protocol(probe=None, transmit_span_deg=0, near_m=0.01, depth_m=0.09)
    engine = USEngine(p, "cpu", deposit="torch")
    rng = np.random.default_rng(518)
    cloud = np.column_stack(
        (
            rng.uniform(-0.001, 0.001, cloud_size),
            np.zeros(cloud_size),
            rng.uniform(0.04, 0.05, cloud_size),
        )
    )
    velocity = np.array([0.0, 0.0, speed])
    amplitude = torch.tensor(rng.standard_normal(cloud_size), dtype=torch.float32)
    source = np.arange(4) * cadence
    query = p.start_time_s + np.arange(p.transmits) * p.pulse_repetition_interval_s

    def endpoint(i):
        return {
            "probe_points": torch.tensor(cloud + source[i] * velocity, dtype=torch.float64),
            "amplitude": amplitude,
        }

    sampler = SavedEchoStates(endpoint)
    lower, upper, weights = saved_state_plan(query, source, p.pulse_repetition_interval_s)
    candidate, oracle, nearest = [], [], []
    position_error = 0.0
    for tx, time_s in enumerate(query):
        state = sampler.sample(lower[tx], upper[tx], weights[tx])
        known = torch.tensor(cloud + time_s * velocity, dtype=torch.float32)
        position_error = max(position_error, float((state["probe_points"] - known).abs().max()))
        reference_rf = engine.simulate_transmit(tx, known, amplitude)
        actual_rf = engine.simulate_transmit(tx, state["probe_points"].float(), state["amplitude"])
        nearest_state = endpoint(int(abs(source - time_s).argmin()))
        candidate.append(engine.beamform(tx, actual_rf))
        oracle.append(engine.beamform(tx, reference_rf))
        nearest.append(
            engine.beamform(
                tx, engine.simulate_transmit(tx, nearest_state["probe_points"].float(), amplitude)
            )
        )
    candidate, oracle, nearest = map(torch.stack, [candidate, oracle, nearest])
    assert position_error < 0.1e-6
    assert torch.linalg.vector_norm(candidate - oracle) / torch.linalg.vector_norm(oracle) < 1e-5
    nearest_error = torch.linalg.vector_norm(nearest - oracle) / torch.linalg.vector_norm(oracle)
    assert nearest_error > 0.1 if speed else nearest_error == 0


def render_frames(p, frames, mutate=None):
    positions, cells, labels, surfaces = us_mesh()
    roles, materials = roles_and_materials()
    parts = us_parts(positions, cells, labels, surfaces, roles.wall_bands_m())
    renderer = USRenderer(seed=2, deposit="torch")
    prepared = renderer.prepare(parts, MaterialSet(roles, materials), p, "cpu", frames[0])
    if mutate:
        mutate(prepared)
    return renderer.render(prepared, frames)


def test_renderer_static_identity_and_interpolation_clocks():
    positions = us_mesh()[0]
    frames = [make_frame(positions, t) for t in [0, 0.004, 0.008]]
    p = protocol()
    nearest = render_frames(p, frames)
    linear = render_frames(replace(p, motion_sampling="linear_saved_state"), frames)
    assert torch.equal(nearest.bmode, linear.bmode)
    assert torch.equal(nearest.envelope, linear.envelope)
    np.testing.assert_array_equal(nearest.transmit_times_s, linear.transmit_times_s)
    metadata = linear.metadata()["frames"]["echo_state_interpolation"]
    assert metadata["endpoint_evaluations"] == 2
    assert np.array(metadata["upper_weight"]).shape == linear.transmit_times_s.shape
    assert metadata["lower_frame_index"] == [[0] * p.transmits]
    assert metadata["upper_frame_index"] == [[1] * p.transmits]
    assert "FINAL endpoint" in metadata["amplitudes"]
    assert "fractional" in metadata["occupancy"]


def test_renderer_source_knots_reproduce_moving_nearest_reference():
    positions = us_mesh()[0]
    p = protocol(start_time_s=0, transmits=3)
    times = np.arange(4) * p.pulse_repetition_interval_s
    frames = [make_frame(positions + np.array([0, 0, -0.1 * t]), t) for t in times]
    nearest = render_frames(p, frames)
    linear = render_frames(replace(p, motion_sampling="linear_saved_state"), frames)
    assert torch.equal(nearest.envelope, linear.envelope)
    plan = linear.metadata()["frames"]["echo_state_interpolation"]
    assert plan["lower_frame_index"] == plan["upper_frame_index"]
    assert plan["upper_weight"] == [[0.0, 0.0, 0.0]]


def test_renderer_transmits_use_analytic_interpolated_material_positions():
    positions = us_mesh()[0]
    speed = np.array([0.0, 0.0, -0.1])
    frames = [make_frame(positions + speed * t, t) for t in [0, 0.004, 0.008]]
    p = protocol(motion_sampling="linear_saved_state")
    differences = []

    def capture(prepared):
        original = prepared.engine.simulate_transmit
        tissue = prepared.scene["tissue"]

        def simulate(tx, points, amplitude):
            time_s = p.start_time_s + tx * p.pulse_repetition_interval_s
            vertices = torch.tensor(positions + speed * time_s, dtype=torch.float64)
            known = tissue.positions(vertices) - torch.tensor(p.probe.origin_m)
            differences.append(float((points[: tissue.count] - known.float()).abs().max()))
            return original(tx, points, amplitude)

        prepared.engine.simulate_transmit = simulate

    render_frames(p, frames, capture)
    assert len(differences) == p.transmits
    assert max(differences) < 0.1e-6


def test_renderer_rejects_external_flow_and_uncovered_listen():
    positions = us_mesh()[0]
    p = protocol(motion_sampling="linear_saved_state")
    frames = [make_frame(positions, t) for t in [0, 0.00155]]
    with pytest.raises(ValueError, match="bracket"):
        render_frames(p, frames)

    def external_flow(prepared):
        prepared.scene["flow"] = SimpleNamespace()

    with pytest.raises(ValueError, match="external flow"):
        render_frames(p, [make_frame(positions, t) for t in [0, 0.004]], external_flow)


def test_renderer_final_amplitude_lerp_exposes_fractional_solid_suppression():
    positions = us_mesh()[0]
    frames = [make_frame(positions, t) for t in [0, 0.004, 0.008]]
    p = protocol(motion_sampling="linear_saved_state")
    errors = []

    class Occupancy:
        layers = ()
        has_solid_occupancy = True

        def solid_occupancy(self, points, frame):
            return torch.full(points.shape[:1], frame.time_s == 0, dtype=torch.bool)

        def metadata(self):
            return {"fixture": "binary endpoint occupancy, nonlinear intermediate query"}

    def capture(prepared):
        prepared.imaging_scene = Occupancy()
        original = prepared.engine.simulate_transmit
        tissue_count = prepared.scene["tissue"].count
        blood = prepared.scene["blood"]
        assert blood.count > 0

        def simulate(tx, points, amplitude):
            weight = (p.start_time_s + tx * p.pulse_repetition_interval_s) / 0.004
            expected = blood.amplitude * weight
            errors.append(
                float((amplitude[tissue_count : tissue_count + blood.count] - expected).abs().max())
            )
            return original(tx, points, amplitude)

        prepared.engine.simulate_transmit = simulate

    result = render_frames(p, frames, capture)
    assert max(errors) == 0
    exclusion = result.metadata()["scatterers"]["solid_exclusion"]
    assert "not a binary" in exclusion["count_semantics"]
    assert any(not x.is_integer() for x in exclusion["excluded_blood_per_transmit"])
