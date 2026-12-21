"""Material-source and surface-channel controls for independent realism effects."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.imaging.scene.texture import Component
from cardioforger.imaging.us import realism_scattering as candidate
from cardioforger.imaging.us.pressure_boundary import mix_pressure_boundary


def test_compartments_reference_rows_and_rigid_motion():
    rng = np.random.default_rng(41)
    X = rng.normal(size=(211, 3)) * 0.01
    centres = rng.normal(size=(37, 3)) * 0.01
    axis = rng.normal(size=(37, 3))
    axis /= np.linalg.norm(axis, axis=1)[:, None]
    labels = candidate.assign_compartments(X, centres, axis, chunk=31)
    d = X[:, None] - centres
    along = np.sum(d * axis, axis=-1)
    metric = (
        along**2 / candidate.L_PARALLEL**2
        + np.maximum(np.sum(d * d, axis=-1) - along**2, 0) / candidate.L_PERP**2
    )
    assert np.array_equal(labels, np.argmin(metric, axis=1))
    Q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    shift = np.array([1, 2, 3])
    moved = candidate.assign_compartments(X @ Q + shift, centres @ Q + shift, axis @ Q, chunk=31)
    assert np.array_equal(labels, moved)
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01], [0.02, 0, 0]], dtype=torch.float64
    )
    cells = torch.tensor([[0, 1, 2, 3], [1, 4, 2, 3]])
    parts = SimpleNamespace(
        cells=cells,
        labels=torch.tensor([30, 60]),
        fibre_reference=torch.tensor([[1.0, 0, 0], [1.0, 0, 0]], dtype=torch.float64),
    )
    tensor = torch.zeros((len(nodes), 3, 3), dtype=torch.float64)
    tensor[:, 0, 0] = 1
    fine = Component("myocardium", "fibre", 0.0006, 17, 5, (("ultrasound_db", 3.0),))
    coarse = Component("myocardium", "isotropic", 0.01, 19, 1, (("ultrasound_db", 2.0),))
    bound = SimpleNamespace(
        components=[fine, coarse],
        part_roles={30: "myocardium"},
        layer=SimpleNamespace(tables=lambda device: (nodes, tensor)),
    )
    bary = rng.exponential(size=(180, 4))
    bary /= bary.sum(1, keepdims=True)
    elements = torch.tensor([0] * 100 + [1] * 80)
    tissue = SimpleNamespace(
        element=elements, vertex_ids=cells[elements], barycentric=torch.tensor(bary), count=180
    )
    master = torch.randn(197)
    before = master.clone()
    version = master._version
    prepared = SimpleNamespace(
        texture=bound,
        device="cpu",
        parts=parts,
        scene=dict(
            tissue=tissue,
            blood=SimpleNamespace(count=10),
            layer_clouds=[],
            surfaces=SimpleNamespace(count=7),
            amplitude=master,
        ),
    )
    frame = SimpleNamespace(time_s=1.604, mesh_identity="0" * 64)
    basis = {}
    multiplier, target, report = candidate.compartment_multiplier(
        prepared, frame, tensor_basis=basis
    )
    assert (
        target.sum() == 100
        and not target[100:].any()
        and torch.equal(multiplier[~target], torch.ones_like(multiplier[~target]))
    )
    assert torch.equal(master, before) and master._version == version
    from cardioforger.imaging.us.tensor_materials import variance_multiplier

    strength = torch.tensor(1.0, requires_grad=True)
    live = variance_multiplier(basis["fine"], basis["coarse"], basis["variance"], strength)
    torch.testing.assert_close(live, multiplier[basis["rows"]], rtol=1e-6, atol=1e-7)
    gradient = torch.autograd.grad(live.sum(), strength)[0]
    assert torch.isfinite(gradient) and gradient != 0
    m2, t2, _r2 = candidate.compartment_multiplier(prepared, frame)
    assert torch.equal(multiplier, m2) and torch.equal(target, t2)
    assert report["conditional_variance_relative_error"] < 1e-6
    # A mixed scene layer targets only its myocardial rows at the correct global offset.
    cloud = SimpleNamespace(
        part_id=torch.tensor([30] * 8 + [60] * 12, dtype=torch.int32),
        move=lambda frame: torch.tensor(rng.uniform(0.001, 0.002, (20, 3)), dtype=torch.float64),
    )
    # Fixed material locations for repeatable scene-cloud controls.
    cloud_positions = cloud.move(frame)
    cloud.move = lambda frame: cloud_positions
    master_layer = torch.randn(217)
    copy_layer = master_layer.clone()
    prepared.scene.update(
        amplitude=master_layer, layer_clouds=[(cloud, torch.arange(20), torch.ones(20))]
    )
    ml, tl, _rl = candidate.compartment_multiplier(prepared, frame)
    assert tl.sum() == 108 and tl[190:198].all() and not tl[180:190].any() and not tl[198:].any()
    assert torch.equal(master_layer, copy_layer) and torch.equal(ml[~tl], torch.ones_like(ml[~tl]))
    # Compartments are independent of whether a coherent surface family exists.
    prepared.scene.update(amplitude=torch.ones(210), surfaces=None)
    no_surface, target_no_surface, _ = candidate.compartment_multiplier(prepared, frame)
    assert len(no_surface) == 210 and target_no_surface.sum() == 108
    assert torch.equal(no_surface, ml[:210])
    # Population identity is source-variance, independent of realized signed draws.
    f = np.exp(0.345 * rng.normal(size=1000) - 0.345**2)
    c = np.exp(0.230 * rng.normal(size=1000) - 0.230**2)
    v = rng.gamma(0.5, 2, 1000)
    Z = candidate.normalization(f, c, v)
    assert abs(np.sum(c * c * v / Z) / np.sum((c * f) ** 2) - 1) < 1e-14


@pytest.mark.parametrize("strength", [0, 0.25, 1, 2])
def test_variance_strength_preserves_conditional_power(strength):
    rng = np.random.default_rng(94)
    f = np.exp(rng.normal(size=128) * 0.3)
    c = np.exp(rng.normal(size=128) * 0.2)
    v = rng.gamma(0.5, 2, size=128)
    ratio = candidate.variance_multiplier(f, c, v, strength)
    assert abs(np.sum((c * f * ratio) ** 2) / np.sum((c * f) ** 2) - 1) < 1e-6
    if strength == 0:
        assert np.array_equal(ratio, np.ones(128, dtype=np.float32))
    if strength == 1:
        assert np.allclose(ratio, np.sqrt(v / candidate.normalization(f, c, v)) / f, rtol=1e-7)


def test_zero_compartments_does_not_require_texture_or_geometry():
    prepared = SimpleNamespace(scene={"amplitude": torch.ones(4)})
    ratio, target, metadata = candidate.compartment_multiplier(prepared, None, 0)
    assert torch.equal(ratio, torch.ones(4)) and not target.any()
    assert not metadata["enabled"]


@pytest.mark.parametrize("strength", [0, 0.25, 1, 2])
def test_pressure_crossfade_no_qualified_scalar_double_count(strength):
    amplitude = torch.tensor([2.0, 3.0, 4.0])
    vectors = torch.tensor([[1.0, 2.0, 3.0], [5.0, 6.0, 7.0], [0.0, 0.0, 0.0]])
    eligible = torch.tensor([True, True, False])
    scalar, vector = mix_pressure_boundary(amplitude, vectors, eligible, strength)
    assert amplitude.tolist() == [2, 3, 4]
    assert scalar[2] == 4
    if strength == 0:
        assert scalar is amplitude and vector is None
    else:
        assert torch.equal(scalar[:2], amplitude[:2] * max(0, 1 - strength))
        assert torch.equal(vector, vectors * strength)


@pytest.mark.parametrize("strength", [-1, float("nan"), float("inf")])
def test_invalid_strength_rejected(strength):
    with pytest.raises(ValueError):
        candidate.validate_strength(strength, "test")


def test_outer_layer_is_actual_offset_geometry_and_zero_preserves_family():
    from imaging_support import make_frame
    from test_imaging_scene import block

    from cardioforger.imaging.scene.layer import PericardiumLayer

    parts, points, scene = block("cpu")
    layer = PericardiumLayer(scene, parts.mesh_identity)
    frame = make_frame(points.numpy(), 0.0)
    original = layer.interfaces(frame)
    assert len(original) == 1
    candidate.configure_scene_effects(SimpleNamespace(layers=[layer]), pericardial_outer_layer=1)
    changed = layer.interfaces(frame)
    assert len(changed) == 2
    assert torch.equal(changed[0].positions, original[0].positions)
    assert changed[1].first_role == "pericardial_surface"
    assert changed[1].second_role == "connective"
    assert changed[1].transmission_roles == ("serous_fluid", "pericardial_surface")
    nodes = changed[1].triangles.unique()
    distance = (changed[1].positions[nodes] - changed[0].positions[nodes]).norm(dim=1)
    assert torch.allclose(distance, torch.full_like(distance, scene.spec.shell_m))
    assert changed[1].normal_validity().all()
    candidate.configure_scene_effects(SimpleNamespace(layers=[layer]), pericardial_outer_layer=0)
    assert len(layer.interfaces(frame)) == 1


def test_thorax_cloud_weight_and_ownership_are_independently_scoped():
    from cardioforger.imaging.us.realism_ownership import RealismSceneOwnership

    parts = SimpleNamespace(labels=torch.tensor([60, 30, 61]))
    tissue = SimpleNamespace(element=torch.tensor([0, 1, 2]), count=3)
    provider = SimpleNamespace(
        name="pericardium",
        material_at=lambda p, f, base, backend: torch.where(base == 60, 2001, base),
    )
    thorax = SimpleNamespace(
        name="anatomy",
        anatomy_identity="test-volume",
        respiration=SimpleNamespace(enabled=False),
        frame=SimpleNamespace(to_body=lambda p: p),
        model=SimpleNamespace(classify=lambda p, e: torch.ones(len(p), dtype=torch.int64)),
        exclusion=SimpleNamespace(
            excluded=lambda p: torch.zeros(len(p), dtype=torch.bool),
            distance_at=lambda p: torch.full((len(p),), 1.0),
        ),
        spec={"ultrasound": {"region_radius_m": 2.0, "heart_clearance_m": 0.01}},
    )
    scene = SimpleNamespace(layers=[provider, thorax])
    world = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    frame = SimpleNamespace(time_s=0)
    policy = RealismSceneOwnership(
        parts, tissue, scene, "cpu", pericardial_ownership=True, thorax_coverage=0.5
    )
    rows, factors = policy.factors(0, frame, world)
    assert rows.tolist() == [0, 2] and factors.tolist() == [0, 1]
    policy = RealismSceneOwnership(parts, tissue, scene, "cpu")
    assert torch.equal(policy.factors(0, frame, world)[1], torch.ones(2))
    cloud = SimpleNamespace(density_fraction=0.25)
    prepared = SimpleNamespace(
        imaging_scene=SimpleNamespace(layers=[thorax]),
        scene=dict(
            amplitude=torch.ones(8),
            tissue=tissue,
            blood=SimpleNamespace(count=1),
            layer_clouds=[(cloud, torch.arange(2), torch.ones(2))],
        ),
    )
    multiplier, _ = candidate.thorax_cloud_multiplier(prepared, 1)
    assert multiplier.tolist() == [1, 1, 1, 1, 2, 2, 1, 1]
    with pytest.raises(ValueError, match=r"\[0,1\]"):
        candidate.thorax_cloud_multiplier(prepared, 2)


def test_surface_pressure_vector_uses_area_without_chief_lobe_and_fallback():
    from cardioforger.imaging.us.surfaces import SurfaceScatterers

    vertices = torch.tensor(
        [[0.0, 0.0, 0.1], [0.002, 0.0, 0.1], [0.0, 0.002, 0.1]], dtype=torch.float64
    )
    source = SurfaceScatterers(
        vertex_ids=torch.tensor([[0, 1, 2], [0, 1, 2]]),
        barycentric=torch.full((2, 3), 1 / 3, dtype=torch.float64),
        group=torch.zeros(2, dtype=torch.int8),
        weight=torch.tensor([2.0, 3.0], dtype=torch.float64),
        reference_twice_area_m2=torch.full((2,), 4e-6, dtype=torch.float64),
        lobe_power=4,
        seed=1,
        summary={},
        outside_role="fat",
        node_count=3,
        normal_orientation=torch.tensor([1, 0], dtype=torch.int8),
        contrast_sign=torch.tensor([1, 1], dtype=torch.int8),
        polarity_scope={"qualified": True},
    )
    origin = torch.tensor([0.0, 0.0, 0.0], dtype=torch.float64)
    positions, legacy = source.evaluate(vertices, origin)
    p, fallback, vector = source.evaluate(vertices, origin, pressure_boundary=True)
    assert torch.equal(p, positions)
    assert fallback[0] == 0 and fallback[1] == legacy[1]
    assert torch.allclose(
        vector, torch.tensor([[0.0, 0.0, -2.0], [0.0, 0.0, 0.0]], dtype=torch.float64)
    )
    # Rotation of chief direction changes its lobe, never the canonical area vector.
    _, _, oblique = source.evaluate(
        vertices, origin + torch.tensor([0.05, 0.0, 0.0]), pressure_boundary=True
    )
    assert torch.equal(vector, oblique)


def test_chest_striation_is_local_to_muscle_source_rows():
    from types import SimpleNamespace

    from cardioforger.imaging.parts import part_ids
    from cardioforger.imaging.us.chest_texture import (
        multiplier,
        source_multiplier,
        tensor_multiplier,
    )
    from cardioforger.imaging.us.protocol import USProbe

    probe = USProbe((0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    points = torch.tensor([[0.003, 0.001, 0.0013], [0.01, 0.002, 0.02], [0.02, 0.001, 0.03]])
    torch.testing.assert_close(multiplier(points, probe, 0), torch.ones(3), rtol=0, atol=0)
    assert multiplier(points, probe, 1).std() > 0
    ids = part_ids()
    muscle = ids["scene:chest_muscle"]
    cloud = SimpleNamespace(
        part_id=torch.tensor([muscle, 30, ids["scene:subcutaneous_fat"]]),
        move=lambda _frame: points,
        seed=7,
    )
    layer = SimpleNamespace(name="chest", anatomy_identity="same-model")
    prepared = SimpleNamespace(
        probe=probe,
        imaging_scene=SimpleNamespace(layers=[layer], material_role_overrides={}),
        materials=SimpleNamespace(
            assignment=SimpleNamespace(parts={"scene:chest_muscle": SimpleNamespace(role="muscle")})
        ),
        scene=dict(
            amplitude=torch.ones(5),
            probe=probe,
            tissue=SimpleNamespace(count=1),
            blood=SimpleNamespace(count=1),
            frame=None,
            layer_clouds=[(cloud, torch.arange(3), None)],
        ),
    )
    basis = []
    factor, report = source_multiplier(prepared, 1, tensor_basis=basis)
    assert report["source_rows"] == 1
    assert factor[2] != 1
    torch.testing.assert_close(factor[[0, 1, 3, 4]], torch.ones(4), rtol=0, atol=0)
    [(rows, world, seed, reference)] = basis
    origin = points.new_tensor(probe.origin_m, requires_grad=True)
    strength = points.new_tensor(1.0, requires_grad=True)
    value = tensor_multiplier(
        world,
        origin,
        points.new_tensor(probe.lateral_axis),
        points.new_tensor(probe.axis),
        strength,
        seed=seed,
    )
    torch.testing.assert_close(value, factor[rows])
    torch.testing.assert_close(value, reference)
    g_origin, g_strength = torch.autograd.grad(value.sum(), (origin, strength))
    assert torch.isfinite(g_origin).all() and g_origin.any()
    assert torch.isfinite(g_strength) and g_strength != 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_cuda_compartment_search_matches_exact_cpu_ties_and_out_of_domain():
    rng = np.random.default_rng(12)
    centres = rng.normal(0, 0.02, (80, 3))
    fibres = rng.normal(size=(80, 3))
    fibres /= np.linalg.norm(fibres, axis=1, keepdims=True)
    centres[31], fibres[31] = centres[0], fibres[0]
    points = np.concatenate([centres[:5], rng.normal(0, 0.04, (37, 3)), [[2, -3, 1]]])
    expected = candidate.assign_compartments(points, centres, fibres)
    actual = candidate.assign_compartments(torch.as_tensor(points, device="cuda"), centres, fibres)
    np.testing.assert_array_equal(actual, expected)
    assert actual[0] == 0
