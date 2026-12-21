"""leaflet extensions: hinge bending, self-contact, executors, surrogate, area coupling."""

import math
from dataclasses import asdict

import numpy as np
import pytest
import torch

from cardioforger.components.leaflet_shell import (
    BenchOptions,
    LeafletShell,
    ShellMaterial,
    ShellMesh,
    disc_mesh,
    options_identity,
)


def shell(mesh, **kwargs):
    return LeafletShell(mesh, device="cpu", dtype=torch.float64, **kwargs)


def equilateral_sheet(n=30, h=5e-4, leaflet=0):
    vertices, index = [], {}
    for j in range(n):
        for i in range(n):
            index[i, j] = len(vertices)
            vertices.append((i * h + 0.5 * h * (j % 2), j * h * math.sqrt(3) / 2, 0.0))
    triangles = []
    for j in range(n - 1):
        for i in range(n - 1):
            if j % 2 == 0:
                triangles += [
                    (index[i, j], index[i + 1, j], index[i, j + 1]),
                    (index[i + 1, j], index[i + 1, j + 1], index[i, j + 1]),
                ]
            else:
                triangles += [
                    (index[i, j], index[i + 1, j], index[i + 1, j + 1]),
                    (index[i, j], index[i + 1, j + 1], index[i, j + 1]),
                ]
    vertices, triangles = np.array(vertices), np.array(triangles)
    return ShellMesh(
        vertices,
        triangles,
        np.full(len(triangles), leaflet, np.int64),
        np.zeros(len(vertices), bool),
    )


@pytest.mark.parametrize("angle", [0.0, 0.4, 1.0])
def test_hinge_bending_matches_cylinder_energy(angle):
    mesh = equilateral_sheet()
    model = shell(mesh, options=BenchOptions(bending_law="hinge"))
    x = torch.tensor(mesh.vertices)
    u = torch.tensor([math.cos(angle), math.sin(angle), 0.0], dtype=torch.float64)
    s = x @ u
    radius = 0.01
    bent = (
        x
        - s[:, None] * u
        + (radius * torch.sin(s / radius))[:, None] * u
        + (radius * (1 - torch.cos(s / radius)))[:, None] * torch.tensor([0.0, 0.0, 1.0])
    )
    exact = 0.5 * float(model.rigidity[0]) / radius**2 * float(model.ref_area.sum())
    assert float(model.bending_energy(bent[None])) / exact == pytest.approx(1.0, abs=0.03)


def test_bending_thickness_factor_scales_rigidity_by_its_cube():
    mesh = disc_mesh(5e-3, rings=4, sectors=12)
    base = shell(mesh)
    thick = shell(mesh, options=BenchOptions(bending_thickness_factor=1.5))
    torch.testing.assert_close(thick.rigidity, base.rigidity * 1.5**3)
    torch.testing.assert_close(thick.mass, base.mass)


def test_hinge_bending_is_rigid_motion_invariant():
    mesh = disc_mesh(5e-3, rings=4, sectors=12)
    model = shell(mesh, options=BenchOptions(bending_law="both"))
    x, _ = model.initial_state()
    c, s = math.cos(0.7), math.sin(0.7)
    rotation = torch.tensor([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=torch.float64)
    assert float(model.energy(x @ rotation.T + 0.01)) < 1e-20


def test_options_identity_omits_wp4_defaults_only():
    original = options_identity(BenchOptions())
    assert "bending_law" not in original and "self_contact" not in original
    assert set(original) == set(asdict(BenchOptions())) - {
        "bending_law",
        "bending_thickness_factor",
        "self_contact",
        "self_contact_rings",
        "self_contact_candidates",
        "chord_marginal_ea_n",
        "chord_strut_ea_n",
        "bending_rest",
        "membrane_lock_q",
        "membrane_lock_k_pa",
        "wall_profile",
        "edge_contact",
        "edge_self_contact",
        "edge_self_contact_rings",
        "edge_contact_candidates",
        "chord_contact",
    }
    changed = options_identity(BenchOptions(self_contact=True))
    assert changed["self_contact"] is True


def folded_sheet(gap):
    """One leaflet: two parallel strips joined by a fold far away (8 rings)."""
    lower = equilateral_sheet(n=12)
    upper = equilateral_sheet(n=12)
    n = len(lower.vertices)
    vertices = np.vstack([lower.vertices, upper.vertices + np.array([0.0, 0.0, gap])])
    triangles = np.vstack([lower.triangles, upper.triangles + n])
    # Join the two layers along one edge row so they form one connected leaflet.
    extra = []
    for i in range(11):
        a, b = i, i + 1
        extra += [(a, b, n + a), (b, n + b, n + a)]
    triangles = np.vstack([triangles, np.array(extra)])
    return ShellMesh(
        vertices,
        triangles,
        np.zeros(len(triangles), np.int64),
        np.zeros(len(vertices), bool),
    )


def test_self_contact_repels_folded_layers_but_not_a_flat_sheet():
    h = BenchOptions().thickness_m
    options = BenchOptions(self_contact=True, self_contact_rings=1)
    flat = shell(equilateral_sheet(n=12), options=options)
    x, _ = flat.initial_state()
    flat.update_contact_candidates(x)
    assert float(flat.contact_energy(x)) == 0.0
    plain = shell(folded_sheet(0.5 * h))
    x, _ = plain.initial_state()
    plain.update_contact_candidates(x)
    assert float(plain.contact_energy(x)) == 0.0  # original: no same-leaflet contact
    folded = shell(folded_sheet(0.5 * h), options=options)
    x, _ = folded.initial_state()
    folded.update_contact_candidates(x)
    y = x.clone().requires_grad_(True)
    energy = folded.contact_energy(y)
    force = -torch.autograd.grad(energy, y)[0]
    assert float(energy) > 0
    n = 144
    centre = 6 * 12 + 6
    assert float(force[0, centre, 2]) < 0 < float(force[0, n + centre, 2])


def test_default_options_reproduce_the_original_step_exactly():
    mesh = disc_mesh(5e-3, rings=4, sectors=12)
    a = shell(mesh)
    b = shell(mesh, options=BenchOptions(bending_law="mean_curvature", self_contact=False))
    x, v = a.initial_state()
    p = torch.tensor([500.0], dtype=torch.float64)
    xa, va = a.step(x, v, p)
    xb, vb = b.step(x, v, p)
    assert torch.equal(xa, xb) and torch.equal(va, vb)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA executors need a GPU")
@pytest.mark.parametrize("executor", ["fused", "kernels"])
@pytest.mark.parametrize("preset", ["v2r", "v2r-phys-sc", "v2r-img-ch3"])
def test_cuda_executors_match_one_autograd_step(executor, preset):
    from cardioforger.components import shell_bench
    from cardioforger.components.fused_shell import FusedShellRunner, GraphShellRunner

    args = shell_bench.default_args("aortic", "cuda:0", preset)
    model, _, _ = shell_bench.build("aortic", args, [1.0, 0.5])
    generator = torch.Generator(device="cuda:0").manual_seed(0)
    x0, v0 = model.initial_state()
    free = (~model.fixed)[None, :, None]
    x0 = (
        x0
        + 2e-4 * torch.randn(x0.shape, generator=generator, device="cuda:0", dtype=x0.dtype) * free
    )
    v0 = 0.05 * torch.randn(x0.shape, generator=generator, device="cuda:0", dtype=x0.dtype) * free
    pressure = torch.tensor([1000.0, -5000.0], dtype=torch.float64, device="cuda:0")
    runner = (FusedShellRunner if executor == "fused" else GraphShellRunner)(model, 1)
    runner.x.copy_(x0)
    runner.v.copy_(v0)
    runner.pressure.copy_(pressure)
    runner.run()
    torch.cuda.synchronize()
    x1, v1 = model.step(x0.clone(), v0.clone(), pressure, refresh=True)
    change = (v1 - v0).norm(dim=-1).max()
    assert float((runner.v - v1).norm(dim=-1).max()) < 1e-4 * float(change)
    assert float((runner.x - x1).abs().max()) < 1e-4 * float(change) * args.dt_s


def test_shell_area_sensitivity_is_a_clamped_secant():
    from cardioforger.components.shell_heart_valves import ShellHeartValves

    side = ShellHeartValves.__new__(ShellHeartValves)
    side.device = torch.device("cpu")
    side.valves = {"aortic": None, "mitral": None}
    # rows: t, p_mv, p_tv, p_av, area_av, area_mv, frame
    side.rows = [[0.001, 100.0, 0.0, 200.0, 1e-4, 2e-4, 0.0]]
    assert torch.equal(side.area_sensitivity(), torch.zeros(2, dtype=torch.float64))
    side.rows.append([0.002, 300.0, 0.0, 100.0, 1.5e-4, 2.2e-4, 0.0])
    s = side.area_sensitivity()
    assert float(s[0]) == 0.0  # area rose while dp fell: no negative stiffness
    assert float(s[1]) == pytest.approx(2e-5 / 200.0)
    side.rows.append([0.003, 300.5, 0.0, 100.0, 1.5e-4, 2.9e-4, 0.0])
    assert float(side.area_sensitivity()[1]) == pytest.approx(2e-5 / 200.0)  # tiny jump: keep


def test_material_preset_raises_bending_to_one_megapascal():
    from cardioforger.components import shell_bench

    args = shell_bench.default_args("aortic", "cpu", "v2r-phys")
    assert shell_bench.material("aortic", args).bending_modulus_pa == pytest.approx(1e6)
    assert args.bending_law == "hinge" and not args.self_contact
    base = shell_bench.default_args("aortic", "cpu", "v2r")
    assert base.bending_law == "mean_curvature" and base.bending_factor == 1.0
    assert ShellMaterial().bending_modulus_pa == 30e3


def test_shell_valve_candidate_sets_preset_and_executor_together():
    import argparse

    from cardioforger import cli

    args = argparse.Namespace(
        shell_valve_candidate="shell-img", shell_valve_preset="v1", shell_valve_executor="graph"
    )
    cli.apply_shell_valve_candidate(args)
    assert (args.shell_valve_preset, args.shell_valve_executor) == ("v2r-img", "kernels")
    plain = argparse.Namespace(shell_valve_preset="v2r", shell_valve_executor="graph")
    assert cli.apply_shell_valve_candidate(plain).shell_valve_preset == "v2r"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA executors need a GPU")
@pytest.mark.parametrize("executor", ["fused", "kernels"])
@pytest.mark.parametrize("preset", ["v2r-img-ch", "v2r-img-ch3"])
def test_cuda_executors_match_autograd_with_axial_chords(executor, preset):
    from cardioforger.components import shell_bench
    from cardioforger.components.fused_shell import FusedShellRunner, GraphShellRunner

    args = shell_bench.default_args("mitral", "cuda:0", preset)
    model, _, _ = shell_bench.build("mitral", args, [0.1])
    assert model.chord_axial
    generator = torch.Generator(device="cuda:0").manual_seed(1)
    x0, v0 = model.initial_state()
    free = (~model.fixed)[None, :, None]
    x0 = (
        x0
        + 3e-4 * torch.randn(x0.shape, generator=generator, device="cuda:0", dtype=x0.dtype) * free
    )
    v0 = 0.05 * torch.randn(x0.shape, generator=generator, device="cuda:0", dtype=x0.dtype) * free
    pressure = torch.tensor([-12000.0], dtype=torch.float64, device="cuda:0")
    runner = (FusedShellRunner if executor == "fused" else GraphShellRunner)(model, 1)
    runner.x.copy_(x0)
    runner.v.copy_(v0)
    runner.pressure.copy_(pressure)
    runner.run()
    torch.cuda.synchronize()
    _x1, v1 = model.step(x0.clone(), v0.clone(), pressure, refresh=True)
    change = (v1 - v0).norm(dim=-1).max()
    assert float((runner.v - v1).norm(dim=-1).max()) < 1e-4 * float(change)


def test_mitral_template_defaults_unchanged_and_chordal_options():
    from cardioforger.components.valve_templates import mitral_template

    base, _ = mitral_template(825e-6, scallop_m=7e-3)
    same, _ = mitral_template(
        825e-6,
        scallop_m=7e-3,
        coaptation_depth_m=0.0,
        papillary_x_ratio=0.55,
        strut_chords_per_side=0,
    )
    for key in ("vertices", "triangles", "chords", "chord_anchors", "chord_rest_m"):
        assert np.array_equal(getattr(base, key), getattr(same, key))
    assert base.chord_strut is None
    deep, _ = mitral_template(
        825e-6, scallop_m=0.0, coaptation_depth_m=6e-3, strut_chords_per_side=2
    )
    assert deep.chord_strut.sum() == 4 and len(deep.chords) == len(base.chords) + 4
    # Every chord is just taut in the closed reference.
    length = np.linalg.norm(deep.vertices[deep.chords[:, 0]] - deep.chord_anchors, axis=1)
    assert np.allclose(length, deep.chord_rest_m)
    assert (
        deep.vertices[deep.chords[~deep.chord_strut, 0], 2].min()
        > base.vertices[base.chords[:, 0], 2].min()
    )


def test_funnel_reference_keeps_annulus_chords_and_hangs_at_the_funnel_angle():
    from cardioforger.components.valve_templates import mitral_template

    closed, _ = mitral_template(825e-6, scallop_m=0.0, coaptation_depth_m=6.5e-3)
    funnel, _ = mitral_template(
        825e-6, scallop_m=0.0, coaptation_depth_m=6.5e-3, stress_free="funnel"
    )
    assert funnel.vertices.shape == closed.vertices.shape
    assert np.array_equal(funnel.triangles, closed.triangles)
    assert np.array_equal(funnel.chord_rest_m, closed.chord_rest_m)
    assert np.allclose(funnel.vertices[funnel.fixed], closed.vertices[closed.fixed])
    assert not np.allclose(funnel.vertices, closed.vertices)
    # Central columns: straight lines at 28 deg from +z (annulus normal), into the LV.
    for leaflet in (0, 1):
        vl = np.full(len(funnel.vertices), -1)
        for k in range(3):
            vl[funnel.triangles[:, k]] = funnel.leaflet_of_triangle
        sel = np.flatnonzero((vl == leaflet) & (np.abs(funnel.vertices[:, 0]) < 1e-6))
        p = funnel.vertices[sel] - funnel.vertices[sel[np.argmin(funnel.vertices[sel, 2])]]
        far = p[np.argmax(np.linalg.norm(p, axis=1))]
        angle = math.degrees(math.acos(far[2] / np.linalg.norm(far)))
        assert abs(angle - 28.0) < 1.0


def test_axial_chord_stiffness_is_ea_over_rest_length():
    from cardioforger.components import shell_bench

    args = shell_bench.default_args("mitral", "cpu", "v2r-img-ch")
    model, mesh, _ = shell_bench.build("mitral", args, [0.1])
    strut = np.asarray(mesh.chord_strut)
    ea = np.where(strut, 10.0, 5.45)
    expected = ea / mesh.chord_rest_m
    assert np.allclose(model.chord_k.double().numpy(), expected, rtol=1e-6)
    default, _, _ = shell_bench.build(
        "mitral", shell_bench.default_args("mitral", "cpu", "v2r"), [1]
    )
    assert not default.chord_axial and torch.all(default.chord_k == 500.0)


def test_registration_frame_inverts_registered_positions():
    from types import SimpleNamespace

    from cardioforger.components.shell_heart_valves import (
        papillary_roots_local,
        registration_frame,
    )
    from cardioforger.valves.shell_frames import registered_shell_positions

    rng = np.random.default_rng(0)
    nodes = rng.normal(size=(40, 3)) * 0.02
    theta = np.linspace(0, 2 * np.pi, 12, endpoint=False)
    vertices = np.stack(
        [0.015 * np.cos(theta), 0.012 * np.sin(theta), 0.001 * np.cos(2 * theta)], 1
    )
    vertices = np.vstack([vertices, [[0.008, -0.002, 0.02], [-0.008, -0.002, 0.02]]])
    annulus = SimpleNamespace(
        vertex_ids=np.arange(12),
        source_node_ids=np.arange(24).reshape(12, 2),
        weights=np.full((12, 2), 0.5),
    )
    roots = SimpleNamespace(
        vertex_ids=np.array([12, 13]),
        source_node_ids=np.array([[30], [31]]),
        weights=np.ones((2, 1)),
    )
    definition = SimpleNamespace(
        annulus=annulus,
        roots=roots,
        vertices_m=vertices,
        reference_source_nodes_m=nodes,
        pressure_normal=np.array([0.1, 0.0, 1.0]),
    )
    angle = 0.3
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    moved = nodes @ rotation.T + np.array([0.004, -0.002, 0.01])
    local = rng.normal(size=(5, 3)) * 0.01
    world = registered_shell_positions(local, definition, moved)
    frame, center = registration_frame(definition, moved)
    assert np.allclose((world - center) @ frame.T, local)
    # A translation of the whole heart leaves the papillary proxies fixed in the local
    # frame (proxies follow their source node by displacement, as in the prepared data).
    shifted = nodes + np.array([0.004, -0.002, 0.01])
    assert np.allclose(
        papillary_roots_local(definition, shifted), papillary_roots_local(definition, nodes)
    )


def test_root_profile_wall_pushes_only_outside_vertices():
    from cardioforger.components import shell_bench

    args = shell_bench.default_args("aortic", "cpu", "v2r-img-ch3")
    model, mesh, _ = shell_bench.build("aortic", args, [1.0])
    assert model.options.wall_profile is not None
    x0 = model.initial_state()[0].to(model.dtype)
    assert float(model.wall_energy(x0)) == 0.0
    pushed = x0.clone()
    free = torch.as_tensor(~mesh.fixed)
    pushed[0, free, 0] += 0.03  # far outside the root
    assert float(model.wall_energy(pushed)) > 0


def test_membrane_lock_adds_energy_only_beyond_the_locking_stretch():
    from dataclasses import replace

    from cardioforger.components import shell_bench

    args = shell_bench.default_args("mitral", "cpu", "v2r-img-ch3")
    locked, mesh, _ = shell_bench.build("mitral", args, [0.1])
    free_model = type(locked)(
        mesh,
        locked.material,
        replace(locked.options, membrane_lock_k_pa=0.0),
        device="cpu",
        batch=1,
        modulus_factors=[0.1],
    )
    x0 = locked.initial_state()[0].to(locked.dtype)
    small = x0 * 1.02
    large = x0 * 1.15
    assert float(locked.membrane_energy(small)) == pytest.approx(
        float(free_model.membrane_energy(small)), rel=1e-6
    )
    assert float(locked.membrane_energy(large)) > 1.5 * float(free_model.membrane_energy(large))
