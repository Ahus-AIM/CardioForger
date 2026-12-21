import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    ShellMesh,
    disc_mesh,
)
from cardioforger.components.valve_templates import (
    aortic_template,
    labrosse_closed,
    mitral_template,
)


@pytest.mark.parametrize(
    "start_s,initial_elapsed_s",
    [(0.012, np.nextafter(0.008, 0.0)), (1.2919999999999685, 1.2899999999999687)],
)
def test_shell_export_grid_handles_roundoff_restart_and_retry_without_changing_state(
    start_s, initial_elapsed_s
):
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    def side():
        result = ShellHeartValves.__new__(ShellHeartValves)
        result.device = torch.device("cpu")
        result.leak, result.ramp_s, result.frame_every_s = 0.3e-6, 0.001, 0.004
        result.elapsed_s = initial_elapsed_s
        result.last_time_s = result.resume_time_s = result.resume_pressure = None
        result.resume_pressure_is_accepted = False
        result.modulus_factors, result.preset = {"aortic": 1.0}, "v2"
        result.rows, result.areas = [], torch.tensor([1e-5, float("nan")], dtype=torch.float64)
        x = torch.zeros((1, 1, 3), dtype=torch.float64)
        result.valves = {
            "aortic": {
                "x": x,
                "v": x.clone(),
                "snapshot": (x.clone(), x.clone()),
                "frames": [],
                "pressure": torch.zeros(1, dtype=torch.float64),
                "replay_s": 0.001,
                "run": lambda: x.add_(1),
            }
        }
        result._measure = lambda: result.areas
        return result

    original = side()
    pressure = torch.tensor([0.0, 0.0, 100.0], dtype=torch.float64)
    for step in range(4):
        original.advance(pressure, 0.001, start_s + step * 0.001)
    assert [row[-1] for row in original.rows] == [0.0, 0.0, 0.0, 1.0]
    assert round(original.rows[-1][0] * 1000) == round((start_s + 0.004) * 1000)
    before = original.valves["aortic"]["x"].clone()
    original.advance(pressure, 0.001, start_s + 0.003)  # Same predecessor: rewind, no duplicate.
    torch.testing.assert_close(original.valves["aortic"]["x"], before, rtol=0, atol=0)
    assert len(original.valves["aortic"]["frames"]) == 1
    saved = original.state_dict(start_s + 0.004, accepted_pressure_pa_mv_tv_av=pressure)
    resumed = side()
    resumed.load_state_dict(saved, start_s + 0.004)
    for step in range(4):
        resumed.advance(pressure, 0.001, start_s + 0.004 + step * 0.001)
    assert [row[-1] for row in resumed.rows] == [0.0, 0.0, 0.0, 1.0]
    expected_elapsed = float(saved["elapsed_s"])
    for _ in range(4):
        expected_elapsed += 0.001
    assert resumed.elapsed_s == expected_elapsed  # No rounding of the physical/history clock.
    assert resumed.valves["aortic"]["pressure"].item() == 100.0
    torch.testing.assert_close(resumed.valves["aortic"]["x"], before + 4, rtol=0, atol=0)


def shell(mesh, **kwargs):
    return LeafletShell(mesh, device="cpu", dtype=torch.float64, **kwargs)


def two_discs(gap_m):
    a = disc_mesh(5e-3, rings=4, sectors=12)
    b = disc_mesh(5e-3, rings=4, sectors=12, z=gap_m)
    n = len(a.vertices)
    return ShellMesh(
        np.vstack([a.vertices, b.vertices]),
        np.vstack([a.triangles, b.triangles + n]),
        np.concatenate([np.zeros(len(a.triangles), np.int64), np.ones(len(b.triangles), np.int64)]),
        np.concatenate([a.fixed, b.fixed]),
    )


def test_rigid_motion_has_no_energy_or_force():
    model = shell(disc_mesh(5e-3, rings=4, sectors=12))
    x, _ = model.initial_state()
    c, s = math.cos(0.7), math.sin(0.7)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    moved = x @ rotation.T + 0.01
    assert float(model.energy(moved)) < 1e-20
    assert float(model.forces(moved, torch.zeros(1, dtype=torch.float64)).abs().max()) < 1e-12


def test_curvature_bending_matches_cylinder_and_sphere():
    model = shell(disc_mesh(5e-3, rings=10, sectors=32))
    x, _ = model.initial_state()
    area, k = float(model.ref_area.sum()), 20.0
    rigidity = float(model.rigidity[0])
    for z, exact in (
        (0.5 * k * x[..., 0] ** 2, 0.5 * rigidity * k * k * area),
        (0.5 * k * (x[..., 0] ** 2 + x[..., 1] ** 2), 0.5 * rigidity * (2 * k) ** 2 * area),
    ):
        bent = x.clone()
        bent[..., 2] = z
        # Boundary vertices carry no curvature term: about 8% short on this mesh.
        assert 0.85 < float(model.bending_energy(bent)) / exact < 1.0


def test_undamped_dynamics_conserve_energy():
    options = BenchOptions(damping_per_s=0.0, edge_viscosity_per_s=0.0, dt_s=1e-6)
    model = shell(disc_mesh(5e-3, rings=4, sectors=12), options=options)
    x, v = model.initial_state()
    r = x[..., :2].norm(dim=-1) / 5e-3
    v[..., 2] = 0.05 * (1 - r.square()).clamp_min(0)
    v = torch.where(model.fixed_mask, torch.zeros_like(v), v)
    start = float(model.kinetic_energy(v)[0] + model.energy(x))
    for _ in range(400):
        x, v = model.step(x, v, torch.zeros(1, dtype=torch.float64))
    end = float(model.kinetic_energy(v)[0] + model.energy(x))
    assert abs(end - start) / start < 1e-3


def test_contact_repels_only_within_one_thickness():
    h = BenchOptions().thickness_m
    for gap, active in ((0.5 * h, True), (1.2 * h, False)):
        model = shell(two_discs(gap))
        x, _ = model.initial_state()
        model.update_contact_candidates(x)
        y = x.clone().requires_grad_(True)
        energy = model.contact_energy(y)
        force = -torch.autograd.grad(energy, y)[0]
        assert (float(energy) > 0) == active
        if active:
            centre = 0  # lower disc center is pushed away from the upper disc
            assert float(force[0, centre, 2]) < 0


def test_contact_friction_conserves_momentum_and_only_dissipates():
    h = BenchOptions().thickness_m
    options = BenchOptions(contact_friction_per_s=5e4, contact_normal_damping_per_s=2e4)
    model = shell(two_discs(0.5 * h), options=options)
    x, _ = model.initial_state()
    model.update_contact_candidates(x)
    free = ~model.fixed_mask[..., 0]
    v = torch.randn_like(x, generator=torch.Generator().manual_seed(0)) * free[..., None]
    damped = model.contact_damping(x, v)
    momentum = (model.mass64[None, :, None] * (damped - v)).sum((0, 1))
    assert float(momentum.abs().max()) < 1e-12 * float((model.mass64[:, None] * v[0]).abs().sum())
    assert float(model.kinetic_energy(damped)) < float(model.kinetic_energy(v))
    # Separated leaflets feel nothing.
    apart = shell(two_discs(1.2 * h), options=options)
    x, _ = apart.initial_state()
    apart.update_contact_candidates(x)
    assert torch.equal(apart.contact_damping(x, v), v)


def test_aortic_free_edge_exponent_removes_the_central_v():
    def edge_height(exponent):
        mesh, info = aortic_template(
            13.08e-3,
            thickness_m=0.45e-3,
            radial=8,
            across=12,
            free_edge_centre_exponent=exponent,
        )
        z = mesh.vertices[:, 2]
        return z.max(), info

    top_straight, _ = edge_height(1.0)
    top_flat, info = edge_height(2.0)
    assert top_flat == pytest.approx(top_straight)  # commissures unchanged
    assert info["free_edge_centre_exponent"] == 2.0


def test_stiffness_cap_continues_the_exponential_smoothly():
    material = ShellMaterial(c0_pa=67e3, c1_pa=13e3, c2=35.0)
    qc = material.exponential_cap()
    assert 0 < qc < 1
    model = shell(disc_mesh(5e-3, rings=3, sectors=8), material=material)
    assert model.q_cap == pytest.approx(qc)


def test_labrosse_closed_solution_satisfies_equation_six():
    # Self-consistency only: the transcribed eq. (6) does not reproduce the worked
    # example in Lobo 2009 (Lh 13.1 < Rb 11.75 / cos(alpha) + Xs 3.9), so the
    # transcription or the leaflet-height definition is unverified.
    rb = 13.08
    rc, h, lf, lh = rb / 1.12, 1.42 * rb, 2.48 * rb, 1.4 * rb
    xs, alpha = labrosse_closed(rb, rc, h, lf, lh)
    assert lf**2 == pytest.approx(4 * (rc**2 + (h - xs - rb * math.tan(alpha)) ** 2))
    assert lh == pytest.approx(xs + rb / math.cos(alpha))
    assert 0 < xs < 0.5 * lh


@pytest.mark.parametrize("template", ["aortic", "mitral"])
def test_templates_start_without_contact_or_strain(template):
    if template == "aortic":
        mesh, info = aortic_template(
            13.08e-3, thickness_m=0.45e-3, radial=8, across=12, free_edge_bow_m=3.5e-3
        )
        assert 4e-3 < info["coaptation_height_m"] < 6e-3
        options = BenchOptions(thickness_m=0.45e-3)
    else:
        # Default resolution: coarser leaflets with unequal column counts touch at start.
        mesh, info = mitral_template(825e-6, thickness_m=0.4e-3)
        assert info["chords"] > 0 and np.all(mesh.chord_rest_m > 0)
        options = BenchOptions(thickness_m=0.4e-3)
    model = shell(mesh, options=options)
    x, _ = model.initial_state()
    model.update_contact_candidates(x)
    assert float(model.contact_energy(x)) == 0.0
    assert float(model.membrane_energy(x)) < 1e-20
    assert float(model.chord_energy(x)) < 1e-20


def test_chord_support_is_tension_only_with_restoring_force():
    mesh = disc_mesh(5e-3, rings=2, sectors=8)
    mesh.chords = np.array([[0, 0]])
    mesh.chord_anchors = np.array([[0.0, 0.0, 10e-3]])
    mesh.chord_rest_m = np.array([10e-3])
    model = shell(mesh, options=BenchOptions(chord_stiffness_n_per_m=500.0))
    for displacement, expected_force in [(2e-3, 0.0), (-2e-3, 1.0)]:
        x, _ = model.initial_state()
        x[:, 0, 2] += displacement
        x.requires_grad_(True)
        force = -torch.autograd.grad(model.chord_energy(x), x)[0]
        assert force[0, 0, 2].item() == pytest.approx(expected_force)
        assert force[..., :2].abs().max().item() == 0.0
        assert force[:, 1:].abs().max().item() == 0.0


def test_mitral_chord_energy_and_force_follow_support_rigid_motion():
    mesh, _ = mitral_template(825e-6)
    original = shell(mesh)
    x, _ = original.initial_state()
    # Pull the free margins away from their ventricular anchors.
    x[:, mesh.chords[:, 0], 2] -= 2e-3
    x.requires_grad_(True)
    energy = original.chord_energy(x)
    force = -torch.autograd.grad(energy, x)[0]
    rotation = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    translation = np.array([0.012, -0.004, 0.008])
    mesh.vertices = mesh.vertices @ rotation.T + translation
    mesh.chord_anchors = mesh.chord_anchors @ rotation.T + translation
    transformed = shell(mesh)
    q = (x.detach() @ torch.tensor(rotation.T) + torch.tensor(translation)).requires_grad_(True)
    moved_energy = transformed.chord_energy(q)
    moved_force = -torch.autograd.grad(moved_energy, q)[0]
    torch.testing.assert_close(moved_energy, energy, rtol=1e-12, atol=1e-15)
    torch.testing.assert_close(
        moved_force, force @ torch.tensor(rotation.T), rtol=1e-12, atol=1e-12
    )


def test_regularized_mitral_chart_has_positive_projection_and_smooth_reference():
    mesh, _ = mitral_template(
        825e-6,
        thickness_m=0.4e-3,
        regularized_chart=True,
        anterior_span_deg=180.0,
        post_inset_m=0.0,
        scallop_m=0.0,
    )
    p = mesh.vertices[mesh.triangles]
    normals = np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0])
    assert np.all(normals[:, 2] > 0)  # No overturned planar chart cells.
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    adjacency = {}
    for face, triangle in enumerate(mesh.triangles):
        for a, b in zip(triangle, np.roll(triangle, -1), strict=True):
            key = tuple(sorted((a, b)))
            if key in adjacency:
                other, direction = adjacency[key]
                assert direction != (a, b)  # Consistent shared-edge orientation.
                assert normals[face] @ normals[other] > math.cos(math.radians(20))
            else:
                adjacency[key] = (face, (a, b))
    model = shell(mesh, options=BenchOptions(thickness_m=0.4e-3))
    x, _ = model.initial_state()
    model.update_contact_candidates(x)
    assert float(model.contact_energy(x)) == 0.0
    assert float(model.chord_energy(x)) < 1e-20
    assert float(model.membrane_energy(x)) < 1e-20


def test_regularized_mitral_chart_rejects_incompatible_boundaries():
    with pytest.raises(ValueError, match="diametric commissures"):
        mitral_template(825e-6, regularized_chart=True)


def test_orifice_explicit_world_frame_preserves_area_and_rejects_invalid_pose_atomically():
    from cardioforger.components.shell_bench import Orifice

    mesh, _ = mitral_template(825e-6, thickness_m=0.4e-3)
    model = shell(mesh)
    x, _ = model.initial_state()
    x[..., 1] += torch.where(model.vertex_leaflet == 0, 2e-3, -2e-3) * ~model.fixed
    local = Orifice(model, 0.019, resolution=40)
    expected = local.area(x)
    assert 0 < expected.item() < 825e-6
    rotation = np.array([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]])
    translation = np.array([0.04, -0.03, 0.02])
    world_mesh = ShellMesh(
        mesh.vertices @ rotation.T + translation,
        mesh.triangles,
        mesh.leaflet_of_triangle,
        mesh.fixed,
        chords=mesh.chords,
        chord_anchors=mesh.chord_anchors @ rotation.T + translation,
        chord_rest_m=mesh.chord_rest_m,
        thickness_scale=mesh.thickness_scale,
    )
    world = shell(world_mesh)
    measured = Orifice(world, 0.019, resolution=40, frame=rotation.T, center=translation)
    world_x = x @ torch.tensor(rotation.T) + torch.tensor(translation)
    torch.testing.assert_close(measured.area(world_x), expected, rtol=0, atol=0)
    # Current annular motion changes the measurement pose, not geometry.
    shift = torch.tensor([0.003, -0.002, 0.001])
    measured.set_measurement_frame(rotation.T, torch.tensor(translation) + shift)
    torch.testing.assert_close(measured.area(world_x + shift), expected, rtol=0, atol=0)
    before = measured.measurement_center.clone()
    with pytest.raises(ValueError, match="orthonormal"):
        measured.set_measurement_frame(np.zeros((3, 3)), translation)
    torch.testing.assert_close(measured.measurement_center, before, rtol=0, atol=0)


def moving_disc(*, device="cpu", dtype=torch.float64):
    mesh = disc_mesh(5e-3, rings=2, sectors=8)
    mesh.chords = np.array([[0, 0]])
    mesh.chord_anchors = np.array([[0.0, 0.0, 10e-3]])
    mesh.chord_rest_m = np.array([10e-3])
    return LeafletShell(mesh, device=device, dtype=dtype, moving_supports=True)


def prescribe_translation(model, velocity):
    model.set_support_motion(
        fixed_positions=model.X_start64,
        fixed_velocities=velocity.expand_as(model.X_start64),
        chord_anchors=model.mesh.chord_anchors,
        chord_velocities=velocity.expand(len(model.chords), 3),
        frame_velocity=velocity,
    )


def test_moving_supports_preserve_constant_translation_and_relative_dynamics():
    moving = moving_disc()
    stationary = shell(moving.mesh)
    velocity = torch.tensor([0.03, -0.02, 0.01], dtype=torch.float64)
    prescribe_translation(moving, velocity)
    x, v = moving.initial_state()
    v += velocity
    reference_x, reference_v = stationary.initial_state()
    pressure = torch.tensor([100.0], dtype=torch.float64)
    for step in range(12):
        x, v = moving.step(x, v, pressure)
        reference_x, reference_v = stationary.step(reference_x, reference_v, pressure)
        translation = (step + 1) * moving.options.dt_s * velocity
        torch.testing.assert_close(x, reference_x + translation, rtol=0, atol=1e-14)
        torch.testing.assert_close(v, reference_v + velocity, rtol=0, atol=1e-11)
    torch.testing.assert_close(moving.center, translation, rtol=0, atol=1e-18)
    torch.testing.assert_close(
        moving.chord_anchor, torch.tensor(moving.mesh.chord_anchors) + translation
    )


def test_moving_support_snapshot_restores_exact_retry_history():
    model = moving_disc()
    velocity = torch.tensor([0.03, -0.02, 0.01], dtype=torch.float64)
    prescribe_translation(model, velocity)
    state = model.support_motion_state()
    x, v = model.initial_state()
    pressure = torch.tensor([100.0], dtype=torch.float64)
    first_x, first_v = model.step(x, v, pressure)
    model.load_support_motion_state(state)
    retry_x, retry_v = model.step(x, v, pressure)
    torch.testing.assert_close(retry_x, first_x, rtol=0, atol=0)
    torch.testing.assert_close(retry_v, first_v, rtol=0, atol=0)


def test_zero_support_motion_matches_fixed_reference_exactly():
    moving = moving_disc()
    reference = shell(moving.mesh)
    x, v = moving.initial_state()
    reference_x, reference_v = reference.initial_state()
    pressure = torch.tensor([100.0], dtype=torch.float64)
    for _ in range(8):
        x, v = moving.step(x, v, pressure)
        reference_x, reference_v = reference.step(reference_x, reference_v, pressure)
    torch.testing.assert_close(x, reference_x, rtol=0, atol=0)
    torch.testing.assert_close(v, reference_v, rtol=0, atol=0)


def test_moving_chord_anchor_loads_free_node_without_teleporting_it():
    model = moving_disc()
    model.set_support_motion(
        fixed_positions=model.X_start64,
        fixed_velocities=torch.zeros_like(model.X_start64),
        chord_anchors=model.mesh.chord_anchors,
        chord_velocities=[[0.0, 0.0, 1.0]],
        frame_velocity=[0.0, 0.0, 0.0],
    )
    x, v = model.initial_state()
    pressure = torch.zeros(1, dtype=torch.float64)
    first_x, first_v = model.step(x, v, pressure)
    torch.testing.assert_close(first_x, x, rtol=0, atol=1e-18)
    second_x, second_v = model.step(first_x, first_v, pressure)
    assert second_x[0, 0, 2] > first_x[0, 0, 2]
    assert second_v[0, 0, 2] > 0
    torch.testing.assert_close(second_x[:, model.fixed], x[:, model.fixed], rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA moving-support graph needs a GPU")
def test_moving_support_cuda_graph_matches_eager_and_resets_capture_history():
    model = moving_disc(device="cuda:0", dtype=torch.float32)
    velocity = torch.tensor([0.03, -0.02, 0.01], device="cuda:0", dtype=torch.float64)
    prescribe_translation(model, velocity)
    initial = model.support_motion_state()
    x, v = model.initial_state()
    pressure = torch.tensor([100.0], device="cuda:0", dtype=torch.float64)
    for _ in range(10):
        x, v = model.step(x, v, pressure)
    endpoint = model.support_motion_state()
    model.load_support_motion_state(initial)
    run, graph_x, graph_v, graph_pressure = model.graph_runner(10)
    for name, value in initial.items():
        torch.testing.assert_close(model.support_motion_state()[name], value, rtol=0, atol=0)
    graph_pressure.copy_(pressure)
    run()
    torch.testing.assert_close(graph_x, x, rtol=1e-6, atol=1e-10)
    torch.testing.assert_close(graph_v, v, rtol=1e-6, atol=1e-8)
    for name, value in endpoint.items():
        torch.testing.assert_close(model.support_motion_state()[name], value, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA graph replay needs a GPU")
def test_graph_replay_matches_eager_steps():
    # Same device as the rest of the suite: capturing graphs on a second GPU in this
    # process made a later flow-solver graph replay on cuda:0 hang (not diagnosed).
    device = "cuda:0"
    model = LeafletShell(two_discs(0.5e-3 * 3), device=device, batch=2, modulus_factors=[1.0, 2.0])
    x, v = model.initial_state()
    pressure = torch.full((2,), 500.0, dtype=torch.float64, device=device)
    for _ in range(100):
        x, v = model.step(x, v, pressure)
    run, gx, _, gp = model.graph_runner(20)
    gp.fill_(500.0)
    for _ in range(5):
        run()
    assert float((gx - x).abs().max()) < 1e-12
    assert torch.cuda.current_device() == 0 or torch.cuda.device_count() == 1, (
        "graph capture must not change the process's current device"
    )


def test_lumped_flow_blocks_when_closed_and_follows_bernoulli_when_open():
    from cardioforger.components.shell_bench import MMHG, LumpedFlow

    # Huge compliance keeps the downstream pressure fixed at 80 mmHg for this check.
    flow = LumpedFlow(2, c_m3_per_pa=1e6, leak_m2=0.3e-6)
    area = np.array([0.0, 4.7e-4])
    for _ in range(8000):
        flow.step(5e-5, 85.0 * MMHG, area)
    closed, opened = flow.q
    assert closed < 1e-6  # under 1 ml/s through the leak floor at 5 mmHg
    expected = 0.7 * 4.7e-4 * math.sqrt(2 * 5 * MMHG / 1059.9)
    assert opened == pytest.approx(expected, rel=1e-3)
    for _ in range(8000):
        flow.step(5e-5, 5.0 * MMHG, area)
    assert flow.q[1] == pytest.approx(-expected * math.sqrt(75 / 5), rel=1e-3)
    assert flow.backward_m3[1] > 0 and flow.forward_m3[1] > 0


def test_lumped_flow_prescribed_downstream_reverses_with_the_pulse():
    from cardioforger.components.shell_bench import MMHG, LumpedFlow

    flow = LumpedFlow(1)
    area = np.array([3.0e-4])
    for _ in range(4000):
        flow.step(5e-5, 10.0 * MMHG, area, p_down=5.0 * MMHG)
    assert flow.q[0] > 0 and flow.p_down[0] == pytest.approx(5.0 * MMHG)
    for _ in range(4000):
        flow.step(5e-5, 10.0 * MMHG, area, p_down=120.0 * MMHG)
    assert flow.q[0] < 0 and flow.p_down[0] == pytest.approx(120.0 * MMHG)


def test_cli_shell_checkpoint_keeps_latest_accepted_pressure_separate_from_applied_load(tmp_path):

    from cardioforger.cli import save_shell_valve_state
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    side = ShellHeartValves.__new__(ShellHeartValves)
    side.valves = {"aortic": {"x": torch.zeros(1, 3, 3), "v": torch.ones(1, 3, 3)}}
    side.modulus_factors = {"aortic": 1.0}
    side.preset = "v2"
    side.elapsed_s = 0.1
    side.last_time_s = 0.099
    side.rows = [[0.1, 1.0, 2.0, 3.0, 0.0, 0.0, 0.0]]
    side.resume_pressure = None
    latest = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float64)
    flow = SimpleNamespace(area_override=side, last_report={"leaflet_pressure_pa_mv_tv_av": latest})
    save_shell_valve_state(
        tmp_path / "checkpoint.pt",
        SimpleNamespace(coarse_flow=flow),
        SimpleNamespace(time_s=0.1),
    )
    saved = torch.load(tmp_path / "checkpoint.shell-valves.pt", weights_only=True)
    assert saved["format"] == 2
    assert saved["last_pressure_pa_mv_tv_av"].tolist() == [1.0, 2.0, 3.0]
    assert torch.equal(saved["accepted_pressure_pa_mv_tv_av"], latest)
    latest.fill_(float("nan"))
    assert torch.isfinite(saved["accepted_pressure_pa_mv_tv_av"]).all()
    with pytest.raises(ValueError, match="three finite"):
        side.state_dict(0.1, accepted_pressure_pa_mv_tv_av=latest)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shell side model needs CUDA graphs")
def test_shell_heart_valves_close_under_back_pressure_and_rewind_on_retry():
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    side = ShellHeartValves("cuda:0", valves=("aortic",), leak_m2=0.3e-6, ramp_s=1e-3)
    back = torch.tensor([0.0, 0.0, -80 * 133.322], dtype=torch.float64)
    first = side.advance(back, 1e-3, 20.0)
    again = side.advance(back, 1e-3, 20.0)  # retried step: same result from the rewound state
    assert torch.allclose(first, again, equal_nan=True)
    for k in range(4):
        areas = side.advance(back, 1e-3, 20.001 + k * 1e-3)
    assert areas[0] >= 0.3e-6 and torch.isfinite(areas[0])
    assert torch.isnan(areas[1])  # mitral not attached
    assert len(side.rows) == 5


@pytest.mark.skipif(not torch.cuda.is_available(), reason="shell side model needs CUDA graphs")
@pytest.mark.parametrize("accepted_pressure_history", [False, True], ids=["legacy", "accepted"])
def test_shell_heart_valves_resume_from_saved_state_continues_the_same_trajectory(
    accepted_pressure_history,
):
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    pulse = torch.tensor([0.0, 0.0, 40 * 133.322], dtype=torch.float64)
    first = ShellHeartValves("cuda:0", valves=("aortic",), ramp_s=1e-3)
    for k in range(3):
        first.advance(pulse, 1e-3, 20.0 + k * 1e-3)
    first.advance(pulse, 1e-3, 20.003)  # attempted, not accepted: the saved state rewinds it
    next_pressure = -pulse if accepted_pressure_history else pulse
    saved = first.state_dict(
        20.003,
        accepted_pressure_pa_mv_tv_av=next_pressure if accepted_pressure_history else None,
    )
    assert saved["format"] == (2 if accepted_pressure_history else 1)
    expected = first.advance(next_pressure, 1e-3, 20.003)
    resumed = ShellHeartValves("cuda:0", valves=("aortic",), ramp_s=1e-3)
    resumed.load_state_dict(saved, 20.003)
    # The resumed heart has no coarse-flow report yet; the saved lag replaces the zeros.
    areas = resumed.advance(torch.zeros(3, dtype=torch.float64), 1e-3, 20.003)
    assert resumed.rows[-1][1:4] == next_pressure.tolist()
    # Failure before committing the first resumed step must preserve the loaded
    # forcing as well as rewinding the attempted leaflet motion.
    retried = resumed.state_dict(20.003)
    pressure_key = (
        "accepted_pressure_pa_mv_tv_av"
        if accepted_pressure_history
        else "last_pressure_pa_mv_tv_av"
    )
    assert retried["format"] == saved["format"]
    assert torch.equal(retried[pressure_key], saved[pressure_key])
    # The shell replay is not bitwise deterministic (atomic sums): compare at 1e-3.
    assert torch.allclose(areas, expected, rtol=1e-3, equal_nan=True)
    with pytest.raises(ValueError):
        ShellHeartValves("cuda:0", valves=("aortic",), modulus_factor=2.0).load_state_dict(
            saved, 20.003
        )


def test_aortic_centre_reach_moves_only_the_stress_free_cusp_middles():
    kwargs = dict(thickness_m=0.45e-3, radial=8, across=12, free_edge_centre_exponent=2.0)
    plain, _ = aortic_template(13.08e-3, **kwargs)
    reach, info = aortic_template(13.08e-3, centre_reach_m=2e-3, **kwargs)
    assert np.array_equal(reach.start_vertices, plain.vertices)  # start unchanged
    moved = np.linalg.norm(reach.vertices - reach.start_vertices, axis=1)
    assert np.all(moved[reach.fixed] == 0)
    assert moved.max() == pytest.approx(2e-3, rel=0.05)
    assert info["centre_reach_m"] == 2e-3
    model = shell(reach, options=BenchOptions(thickness_m=0.45e-3))
    x, _ = model.initial_state()
    assert torch.equal(x[0], torch.tensor(plain.vertices))
    assert x.dtype == torch.float64
    model.update_contact_candidates(x)
    assert float(model.contact_energy(x)) == 0.0


@pytest.mark.parametrize("invalid", ["shape", "nan", "overflow"])
@pytest.mark.parametrize("api", ["set", "restore"])
def test_invalid_support_update_is_atomic(api, invalid):
    model = moving_disc(dtype=torch.float32)
    before = model.support_motion_state()
    staged = {name: value + 0.001 for name, value in before.items()}
    # The last field is deliberately invalid after earlier fields have changed.
    if invalid == "shape":
        staged["_support_center"] = torch.zeros(2, dtype=torch.float64)
    else:
        staged["_support_center"][0] = float("nan") if invalid == "nan" else 1e100
    with pytest.raises(ValueError):
        if api == "restore":
            model.load_support_motion_state(staged)
        else:
            model.set_support_motion(
                fixed_positions=staged["_support_positions"],
                fixed_velocities=staged["_support_velocities"],
                chord_anchors=staged["_anchor_positions"],
                chord_velocities=staged["_anchor_velocities"],
                frame_velocity=staged["_support_frame_velocity"],
                center=staged["_support_center"],
            )
    for name, value in model.support_motion_state().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    torch.testing.assert_close(
        model.chord_anchor, before["_anchor_positions"].float(), rtol=0, atol=0
    )
    torch.testing.assert_close(model.center, before["_support_center"].float(), rtol=0, atol=0)


def test_root5_geometry_fork_preserves_mitral_and_changes_aortic_material_identity():
    from cardioforger.components.shell_bench import build, default_args
    from cardioforger.valves.shell_identity import (
        shell_geometry_arrays,
        shell_geometry_identity,
    )

    identities = {}
    for valve in ("aortic", "mitral"):
        for preset in ("v2r-img-ch4", "v2r-img-ch4-root5"):
            args = default_args(valve, "cpu", preset)
            model, mesh, info = build(valve, args, [0.1 if valve == "mitral" else 1.0])
            geometry = shell_geometry_arrays(mesh, model.vertex_thickness.numpy())
            identities[valve, preset] = shell_geometry_identity(geometry)
            if valve == "aortic" and preset.endswith("root5"):
                assert 2 * info["rb_m"] == pytest.approx(0.0248)
                assert np.max(np.linalg.norm(mesh.vertices[mesh.fixed, :2], axis=1)) <= 0.0124
                # A point at the requested radial envelope contacts the wall
                # before its midsurface passes the envelope (finite thickness).
                x, _ = model.initial_state()
                x = x.to(model.dtype)
                free = np.flatnonzero(~mesh.fixed)[0]
                x[0, free] = torch.tensor([0.016, 0.0, 0.010], dtype=x.dtype)
                assert model.wall_energy(x) > 0
    assert identities["mitral", "v2r-img-ch4"] == identities["mitral", "v2r-img-ch4-root5"]
    assert identities["aortic", "v2r-img-ch4"] != identities["aortic", "v2r-img-ch4-root5"]


def test_fused_orifice_count_equals_the_torch_ray_test():
    """The CUDA kernel returns the reference loop's exact open count, open to closed."""
    if not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from cardioforger.components.shell_bench import Orifice

    mesh, _ = mitral_template(825e-6, thickness_m=0.4e-3)
    model = LeafletShell(mesh, device="cuda:0", dtype=torch.float64)
    x0, _ = model.initial_state()
    free = ~model.fixed
    generator = torch.Generator().manual_seed(7)
    states = []
    # Closed template, leaflets pulled apart by decreasing gaps (open to closing).
    for gap in (4e-3, 2e-3, 1e-3, 0.5e-3, 0.25e-3, 0.0):
        x = x0.clone()
        x[..., 1] += torch.where(model.vertex_leaflet == 0, gap, -gap) * free
        noise = 3e-5 * torch.randn(x.shape, generator=generator, dtype=torch.float64)
        states.append(x + noise.to(x.device) * free[..., None])
    x = torch.cat(states)
    rotation = torch.tensor([[0.0, 0, 1], [1, 0, 0], [0, 1, 0]], dtype=torch.float64)
    areas = []
    for orifice in (
        Orifice(model, 0.019, resolution=60),
        Orifice(model, 0.019, resolution=60, frame=rotation, center=torch.zeros(3)),
    ):
        fused = orifice.area(x)
        reference = orifice._open_count(*orifice._ray_inputs(x)) * orifice.cell_area
        assert torch.equal(fused, reference)
        areas.append(fused.tolist())
    axial = areas[0]  # about 203 mm^2 down to closed
    assert len(set(axial)) >= 5 and min(axial) < 0.1 * max(axial)
