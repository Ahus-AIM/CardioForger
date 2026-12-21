import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from anatomy_model_support import model_fixture, scene_spec
from imaging_support import devices

from cardioforger.imaging import parts as mp
from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.scene.layer import Scene, load_scene
from cardioforger.imaging.scene.selection import load_render_scene
from cardioforger.imaging.volume import VoxelGrid


def test_generic_scene_default_and_coronary_attachment_use_fitted_owner(tmp_path, monkeypatch):
    from cardioforger.imaging.scene import layer as owner
    from cardioforger.imaging.scene.coronaries import CoronaryLayer

    marker = object()
    fitted = SimpleNamespace(pericardial_attachment_scene=lambda *args: marker)
    received = {}

    def build(*args, **kwargs):
        received.update(kwargs)
        return marker

    monkeypatch.setattr(CoronaryLayer, "build", build)
    assert owner._build_layer("coronary_arteries", None, None, None, {"anatomy": fitted}) is marker
    assert received["pericardium"] is marker
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    config = tmp_path / "default.json"
    config.write_text(
        json.dumps(
            {
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {"schema": 1, "model": str(path), "position": "ct_mr"},
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(owner, "default_config_path", lambda name: config)
    scene = load_scene(None, parts, context.case["nodes"])
    assert isinstance(scene.layers[0], AnatomyLayer)


def test_attachment_prior_is_model_recipe_and_not_historical_fat(tmp_path, monkeypatch):
    from cardioforger.anatomy.pericardium import fat_prior_spec
    from cardioforger.imaging.scene import pericardium

    recipe = tmp_path / "recipe.json"
    prior = fat_prior_spec().to_dict()
    prior["fat_base_m"] = 0.00123
    recipe.write_text(json.dumps({"fat_prior": prior}))
    layer = object.__new__(AnatomyLayer)
    layer.model = SimpleNamespace(document={"pericardium": {"recipe": str(recipe)}}, path=recipe)
    monkeypatch.setattr(pericardium, "build_pericardium", lambda parts, ref, spec: spec)
    assert layer.pericardial_attachment_scene(None, None).fat_base_m == 0.00123
    assert fat_prior_spec().fat_base_m == 0.0006


def test_both_positions_query_same_native_heart_and_share_identity(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    built = []
    for position in ("ct_mr", "us"):
        layer = AnatomyLayer.build(
            parts, context.case["nodes"], scene_spec(tmp_path, path, position)
        )
        built.append(layer)
        assert layer._at(torch.zeros((1, 3), dtype=torch.float64), heart=True).item()
        assert (
            layer._at(torch.tensor([[0.005, 0, 0]], dtype=torch.float64)).item()
            == mp.CHEST_PART_IDS["scene:fitted_chest:Rib 1"]
        )
    assert built[0].anatomy_identity == built[1].anatomy_identity
    assert built[0].identity != built[1].identity


def test_render_only_bone_toggle_cannot_change_model(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    standard = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    masked = AnatomyLayer.build(
        parts, context.case["nodes"], scene_spec(tmp_path, path, "us", disabled_categories=["bone"])
    )
    p = torch.tensor([[0.005, 0, 0]], dtype=torch.float64)
    assert standard._at(p).item() != masked._at(p).item()
    assert standard.anatomy_identity == masked.anatomy_identity
    np.testing.assert_array_equal(standard.model.volume("us"), masked.model.volume("us"))


def test_no_extrapolation_or_native_ownership_overwrite(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    with pytest.raises(ValueError, match="coverage"):
        layer._at(torch.tensor([[1.0, 1.0, 1.0]], dtype=torch.float64))
    grid = VoxelGrid((-0.002,) * 3, 0.001, (4, 4, 4))
    native = torch.full(grid.shape, 30, dtype=torch.int32)
    painted, _ = layer.paint(native, grid, SimpleNamespace())
    torch.testing.assert_close(painted, native)


def test_vacated_reference_heart_is_fluid_and_current_native_tissue_wins(tmp_path, monkeypatch):
    import copy

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    point = torch.zeros((1, 3), dtype=torch.float64)
    assert layer._at(point, heart=True).item()  # Retained reference exclusion footprint.
    assert layer._at(point).item() == mp.ADDED_SCENE_PART_IDS["scene:pericardial_fluid"]
    assert "scene:pericardial_fluid" in layer.part_names
    grid = VoxelGrid((-0.0005,) * 3, 0.001, (1, 1, 1))
    for label in (0, 60, 61, 30, 31, 32, 33, 37, 2030):
        native = torch.full(grid.shape, label, dtype=torch.int32)
        painted, _ = layer.paint(native, grid, SimpleNamespace())
        assert painted.item() == (2002 if label in (0, 60, 61) else label)
    reference = AnatomyLayer.build(
        parts, context.case["nodes"], scene_spec(tmp_path, path, "ct_mr")
    )
    # CT/MR fills the same footprint: no second, stationary heart in any position.
    assert reference.vacated_heart_fill == "serous_fluid"
    assert reference._codes is not None  # compact CT/MR code queries are kept
    assert reference._at(point, heart=True).item()
    assert reference._at(point).item() == mp.ADDED_SCENE_PART_IDS["scene:pericardial_fluid"]
    assert "scene:pericardial_fluid" in reference.part_names
    assert int((reference._ids == reference.ids["Heart (fitted)"]).sum()) == 0
    # Filling a vacated occupancy mask must not generate a stationary heart surface.
    reference = copy.copy(layer)
    reference._ids = layer._ids.clone()
    reference._ids[layer._heart] = layer.ids["Heart (fitted)"]
    assert sum(len(p.triangles) for p in layer.interfaces(None)) == sum(
        len(p.triangles) for p in reference.interfaces(None)
    )


def test_continuous_film_is_used_even_when_no_voxel_centre_has_fluid(tmp_path, monkeypatch):
    from cardioforger.anatomy.model import _digest
    from cardioforger.anatomy.pericardium import ContinuousEnvelope, ReferenceSpec
    from cardioforger.core.hashing import file_sha256

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    doc = json.loads(path.read_text())
    raw = np.load(doc["positions"]["ct_mr"]["volume"])
    owner = ContinuousEnvelope(
        raw,
        raw == 103,
        (np.indices(raw.shape)[0] - 15.2).astype(np.float32),
        np.ones(raw.shape, np.float32),
        np.zeros(3),
        1.0,
        0.2,
        ReferenceSpec(fluid_volume_ml=0.01),
    )
    envelope = tmp_path / "continuous.npz"
    owner.save(envelope)
    for code, name in [(2001, "Fat"), (2002, "Fluid"), (2003, "Sac")]:
        doc["classes"][str(code)] = {"name": name, "category": "pericardium"}
    doc["positions"]["ct_mr"]["pericardium"] = str(envelope)
    doc["files"][str(envelope)] = file_sha256(envelope)
    doc["pericardium"] = {"policy": "normal-envelope-v1"}
    doc["identity"] = _digest({k: v for k, v in doc.items() if k != "identity"})
    path.write_text(json.dumps(doc))
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    point = torch.tensor([[0.00325, 0.003, 0.003]], dtype=torch.float64)
    assert layer._at(point).item() == 2002
    fractions = layer.model.material_fractions(
        point.numpy() * 1000, "ct_mr", footprint_mm=0.5, samples=4
    )
    np.testing.assert_allclose(sum(fractions.values()), 1)
    assert 0 < fractions[2002][0] < 1


def test_retired_layers_and_wrong_modality_positions_fail(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    scene = tmp_path / "scene.json"
    for kind in ("thorax", "chest"):
        scene.write_text(json.dumps({"schema": 1, "layers": [{"layer": kind}]}))
        with pytest.raises(ValueError, match="retired"):
            load_scene(scene, parts, context.case["nodes"])
    scene.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {"schema": 1, "model": str(path), "position": "us"},
                    }
                ],
            }
        )
    )
    with pytest.raises(ValueError, match="canonical ct_mr"):
        load_render_scene(scene, parts, context.case["nodes"], modality="mr")
    assert (
        load_render_scene(None, parts, context.case["nodes"], modality="ct", anatomy_model=path)
        .layers[0]
        .position
        == "ct_mr"
    )


def test_material_extension_preserves_all_existing_values(tmp_path, monkeypatch):
    from cardioforger.imaging.anatomy_properties import bind_anatomy_properties
    from cardioforger.imaging.materials import (
        MaterialSet,
        default_config_path,
        load_acoustic_materials,
        load_role_assignment,
    )

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    props = load_acoustic_materials(default_config_path("acoustic_materials_realism.json"))
    original = MaterialSet(roles, props)
    bound = bind_anatomy_properties(original, Scene([layer]))
    for key, value in props.roles.items():
        assert bound.properties.roles[key] == value
    for key, value in roles.parts.items():
        assert bound.assignment.parts[key] == value
    Scene([layer]).require_roles(bound.assignment, bound.properties)
    assert original.assignment is roles


def test_prepared_interface_normals_follow_the_material_sides(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    packet = layer.interfaces(SimpleNamespace())[0]
    tri = packet.positions[packet.triangles[0]]
    normal = torch.linalg.cross(tri[1] - tri[0], tri[2] - tri[0])
    normal = normal / normal.norm()
    center = tri.mean(0)
    before = layer._at((center - normal * 0.0001)[None]).item()
    after = layer._at((center + normal * 0.0001)[None]).item()
    assert packet.normal_first_to_second is True
    assert layer._roles[before] == packet.first_role
    assert layer._roles[after] == packet.second_role


@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_all_scanner_frontends_consume_the_prepared_model(tmp_path, monkeypatch, kind):
    from imaging_scene_cases import COMMANDS

    from cardioforger.cli import main

    args, out = COMMANDS[kind](tmp_path)
    with np.load(tmp_path / "case/case.npz") as case:
        path, _, _ = model_fixture(
            tmp_path,
            monkeypatch,
            nodes=case["nodes"],
            cells=case["cells"],
            labels=case["parameters"][:, 10].astype(int),
            spacing_mm=50.0,
        )
    spec = scene_spec(tmp_path, path, "us" if kind == "us" else "ct_mr", max_scatterers=30)
    scene = tmp_path / "canonical-scene.json"
    scene.write_text(json.dumps({"schema": 1, "layers": [{"layer": "anatomy", "spec": str(spec)}]}))
    if kind == "us":
        protocol = tmp_path / "protocol.json"
        raw = json.loads(protocol.read_text())
        raw["surfaces"]["enabled"] = False
        protocol.write_text(json.dumps(raw))
    # This synthetic native-block fixture has no valve history. The
    # explicit reference switch keeps this an adapter test; production defaults
    # require all four valves (covered by shell-owner tests).
    main([*args, "--anatomy", str(path), "--scene", str(scene), "--no-shell-leaflets"])
    metadata = json.loads((out / "metadata.json").read_text())
    assert "fitted-anatomical-model-v1" in json.dumps(metadata)
    assert ('"position": "us"' if kind == "us" else '"position": "ct_mr"') in json.dumps(metadata)


def test_water_policy_changes_acoustics_and_interfaces_without_geometry(tmp_path, monkeypatch):
    from cardioforger.imaging.anatomy_properties import bind_anatomy_properties
    from cardioforger.imaging.materials import (
        MaterialSet,
        default_config_path,
        load_acoustic_materials,
        load_role_assignment,
    )

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    original = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path, "us"))
    layer = AnatomyLayer.build(
        parts,
        context.case["nodes"],
        scene_spec(tmp_path, path, "us", acoustic_policy={"bone": "water"}),
    )
    torch.testing.assert_close(layer._ids, original._ids)
    assert layer.anatomy_identity == original.anatomy_identity
    assert layer.identity != original.identity
    materials = MaterialSet(
        load_role_assignment(default_config_path("roles_karlsruhe_default.json")),
        load_acoustic_materials(default_config_path("acoustic_materials_realism.json")),
    )
    bound = bind_anatomy_properties(materials, Scene([layer]))
    name = "scene:fitted_chest:Rib 1"
    assert bound.assignment.parts[name].role == "us_water"
    water = bound.properties.roles["us_water"]
    assert water.diffuse_rms_relative == 0
    assert water.sound_speed_m_s == 1482
    assert water.density_kg_m3 == 998.2
    assert layer.attenuations_from_materials(bound)[name] == water.attenuation_db_cm_at_1mhz
    packets = layer.interfaces(SimpleNamespace())
    assert any("us_water" in (p.first_role, p.second_role) for p in packets)
    assert name not in materials.assignment.parts
    for role, properties in materials.properties.roles.items():
        assert bound.properties.roles[role] == properties
    assert layer.metadata()["acoustic_replaced_ids"] == {"27": "Rib 1"}


@pytest.mark.parametrize("policy", [{"bone": "off"}, {"skin": "water"}, {"lung": "air"}])
def test_invalid_acoustic_policy_rejected(tmp_path, monkeypatch, policy):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="native or water"):
        AnatomyLayer.build(
            parts, context.case["nodes"], scene_spec(tmp_path, path, "us", acoustic_policy=policy)
        )


def test_ct_mr_cannot_receive_acoustic_water_policy(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="restricted to the US"):
        AnatomyLayer.build(
            parts,
            context.case["nodes"],
            scene_spec(tmp_path, path, "ct_mr", acoustic_policy={"bone": "water"}),
        )


def test_publication_requires_exact_explicit_water_policy(tmp_path, monkeypatch):
    import dataclasses

    from cardioforger.imaging.anatomy_properties import bind_anatomy_properties
    from cardioforger.imaging.materials import (
        MaterialSet,
        default_config_path,
        load_acoustic_materials,
        load_role_assignment,
    )
    from cardioforger.imaging.publication import require_us_acquisition
    from cardioforger.imaging.us.protocol import load_protocol

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(
        parts,
        context.case["nodes"],
        scene_spec(tmp_path, path, "us", acoustic_policy={"bone": "water"}),
    )
    source = MaterialSet(
        load_role_assignment(default_config_path("roles_karlsruhe_default.json")),
        load_acoustic_materials(default_config_path("acoustic_materials_realism.json")),
    )
    bound = bind_anatomy_properties(source, Scene([layer]))
    metadata = {
        "protocol": load_protocol(default_config_path("us_realism_default.json")).to_dict(),
        "config_hashes": {"acoustic_materials_effective_sha256": bound.properties.sha256},
        "anatomical_material_binding": {
            "base_sha256": source.properties.sha256,
            "catalog_sha256": layer.catalog.sha256,
            "effective_roles": {
                k: dataclasses.asdict(v) for k, v in bound.properties.roles.items()
            },
            "acoustic_policies": [
                {
                    "policy": layer.acoustic_policy,
                    "replaced_ids": layer.acoustic_replaced_ids,
                    "part_overrides": layer.acoustic_part_overrides,
                }
            ],
        },
    }
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="material contract"):
        require_us_acquisition(tmp_path)
    require_us_acquisition(tmp_path, acoustic_policy={"lung": "native", "bone": "water"})
    with pytest.raises(ValueError, match="policy differs"):
        require_us_acquisition(tmp_path, acoustic_policy={"lung": "water", "bone": "native"})
    metadata["anatomical_material_binding"]["effective_roles"]["us_water"]["sound_speed_m_s"] += 1
    (tmp_path / "metadata.json").write_text(json.dumps(metadata))
    with pytest.raises(ValueError, match="water properties"):
        require_us_acquisition(tmp_path, acoustic_policy={"lung": "native", "bone": "water"})


def test_water_policy_cannot_be_hidden_by_visibility_remapping(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    with pytest.raises(ValueError, match="separately"):
        AnatomyLayer.build(
            parts,
            context.case["nodes"],
            scene_spec(
                tmp_path,
                path,
                "us",
                acoustic_policy={"bone": "water"},
                disabled_categories=["bone"],
            ),
        )


def test_actual_attenuation_policy_is_explicit_us_only(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(
        parts,
        context.case["nodes"],
        scene_spec(tmp_path, path, "us", attenuation_policy="material_paths"),
    )
    assert layer.metadata()["attenuation_policy"] == "material_paths"
    with pytest.raises(ValueError, match="US-only"):
        AnatomyLayer.build(
            parts,
            context.case["nodes"],
            scene_spec(tmp_path, path, "ct_mr", attenuation_policy="material_paths"),
        )
    with pytest.raises(ValueError, match="Unknown anatomical attenuation"):
        AnatomyLayer.build(
            parts,
            context.case["nodes"],
            scene_spec(tmp_path, path, "us", attenuation_policy="water_everywhere"),
        )


def test_compact_ct_mr_codes_match_dense_ids_and_native_coverage(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    assert layer._codes.dtype == torch.int16
    assert layer._dense_ids is None and layer._dense_heart is None
    # Exercise every categorical voxel, outside coverage, and explicit unknown.
    shape = layer._codes.shape
    ix = torch.tensor(list(np.ndindex(shape)), dtype=torch.float64)
    points = ((ix * layer._spacing + layer._origin) - layer._offset) @ torch.linalg.inv(
        layer._matrix
    )
    expected_ids = layer._code_to_part[layer._codes.long() & 65535].flatten()
    expected_heart = layer._code_is_native[layer._codes.long() & 65535].flatten()
    actual = layer._query(points, strict=False)
    torch.testing.assert_close(actual, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(
        layer._query(points, heart=True, strict=False), expected_heart & (expected_ids >= 0)
    )
    assert layer._dense_ids is None and layer._dense_heart is None
    dense_ids, dense_heart = layer._ids, layer._heart
    torch.testing.assert_close(dense_ids.flatten(), expected_ids)
    torch.testing.assert_close(dense_heart.flatten(), expected_heart)
    assert (
        layer._codes.numel() * layer._codes.element_size()
        < dense_ids.numel() * dense_ids.element_size() + dense_heart.numel()
    )


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda:0",
            marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA"),
        ),
    ],
)
def test_compact_anatomy_preserves_full_uint16_range_and_unknown_ownership(
    tmp_path, monkeypatch, device
):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    parts.cells = parts.cells.to(device)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    first = (layer._origin - layer._offset) @ torch.linalg.inv(layer._matrix)
    query = first[None]
    layer._codes.flatten()[0] = -25536  # uint16 code40000
    layer._code_to_part[40000] = 1234
    layer._code_is_native[40000] = True
    assert layer._query(query).item() == 1234
    assert layer._query(query, heart=True).item() is True
    layer._codes.flatten()[0] = -1  # uint16 unknown65535
    assert layer._query(query, strict=False).item() == -1
    assert layer._query(query, heart=True, strict=False).item() is False
    with pytest.raises(ValueError, match="coverage"):
        layer._query(query)


def test_model_owned_default_scene_keeps_strict_schema_checks(tmp_path, monkeypatch):
    from cardioforger.anatomy.model import AnatomicalModel
    from cardioforger.imaging.scene import layer as owner

    base = tmp_path / "base.json"
    base.write_text('{"schema": 1, "layers": []}')
    selected = tmp_path / "model-scene.json"
    selected.write_text('{"schema": 2, "layers": []}')
    model = SimpleNamespace(
        path=tmp_path / "model.json", document={"default_scenes": {"ct_mr": selected.name}}
    )
    monkeypatch.setattr(owner, "default_config_path", lambda _: base)
    monkeypatch.setattr(AnatomicalModel, "load", lambda _: model)
    with pytest.raises(ValueError, match="schema other than 1"):
        load_scene(base, None, None, anatomy_model=model.path)


@pytest.mark.parametrize("reflected", [False, True])
@pytest.mark.parametrize("device", devices())
def test_interface_grouping_preserves_face_packet_and_sampling_order(reflected, device):
    """Independent voxel-by-voxel oracle, including native/same-role exclusions."""
    field = np.random.default_rng(18).integers(-1, 4, size=(3, 4, 5), dtype=np.int32)
    heart = np.zeros(field.shape, dtype=bool)
    heart[1, 2, 3] = True
    layer = object.__new__(AnatomyLayer)
    layer._interfaces = None
    layer._ids = torch.as_tensor(field, device=device)
    layer._dense_heart = torch.as_tensor(heart, device=device)
    layer._origin = torch.tensor([0.02, 0.03, 0.04], dtype=torch.float64)
    layer._spacing = 0.001
    scale = np.array([-1.0 if reflected else 1.0, 1.0, 1.0])
    layer._matrix = torch.diag(torch.from_numpy(scale))
    layer.model = SimpleNamespace(volume_to_native=lambda vertices, position: vertices * scale)
    layer.position = "us"
    layer.node_count, layer.device, layer.envelope = 8, device, None
    layer.ids = {"Heart (fitted)": 99}
    layer._roles = layer._native_roles = {0: "a", 1: "b", 2: "c", 3: "c"}
    expected = []
    for axis in range(3):
        groups = {}
        for index in np.ndindex(field.shape):
            other = list(index)
            other[axis] += 1
            if other[axis] == field.shape[axis]:
                continue
            other = tuple(other)
            pair = int(field[index]), int(field[other])
            if min(pair) < 0 or heart[index] or heart[other]:
                continue
            if layer._native_roles[pair[0]] == layer._native_roles[pair[1]]:
                continue
            groups.setdefault(pair, []).append(index)
        for pair, indices in sorted(groups.items()):
            for start in range(0, len(indices), 2):
                vertices, triangles = [], []
                tangent = [k for k in range(3) if k != axis]
                for index in indices[start : start + 2]:
                    begin = len(vertices)
                    for first, second in ((-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)):
                        vertex = np.array(index, dtype=float)
                        vertex[axis] += 0.5
                        vertex[tangent] += (first, second)
                        vertices.append((layer._origin.numpy() + vertex * layer._spacing) * scale)
                    triangles.extend([[begin, begin + 1, begin + 2], [begin, begin + 2, begin + 3]])
                positions = np.asarray(vertices)
                triangles = np.asarray(triangles)
                if (axis == 1) != reflected:
                    triangles = triangles[:, [0, 2, 1]]
                expected.append((f"anatomy:{axis}:{list(pair)}:{start}", positions, triangles))
    packets = layer._source_interfaces()
    assert len(packets) == len(expected)
    for actual, (name, positions, triangles) in zip(packets, expected, strict=True):
        assert actual.name == name
        assert actual.rf_record_include_origin == (len(positions) < layer.node_count)
        np.testing.assert_array_equal(actual.positions.cpu().numpy(), positions)
        np.testing.assert_array_equal(actual.triangles.cpu().numpy(), triangles)
    assert layer._source_interfaces() is packets
    layer._interfaces = None
    layer._ids = torch.zeros((1, 1, 1), dtype=torch.int32)
    layer._dense_heart = torch.zeros((1, 1, 1), dtype=torch.bool)
    assert layer._source_interfaces() == []


def test_implicit_packaged_scene_redirects_to_registry_models_pinned_recipe(tmp_path, monkeypatch):
    from cardioforger.anatomy import model as models

    path, context, parts = model_fixture(tmp_path, monkeypatch)
    scene_path = tmp_path / "pinned-scene.json"
    scene_path.write_text(
        json.dumps(
            {
                "schema": 1,
                "layers": [
                    {
                        "layer": "anatomy",
                        "spec": {"schema": 1, "model": "@prepared", "position": "ct_mr"},
                    }
                ],
            }
        )
    )
    doc = json.loads(path.read_text())
    doc.pop("identity")
    doc["default_scenes"] = {"ct_mr": str(scene_path)}
    doc["identity"] = models._digest(doc)
    path.write_text(json.dumps(doc))
    monkeypatch.setattr(models, "default_model_path", lambda case_path=None: path)
    scene = load_scene(None, parts, context.case["nodes"])
    assert len(scene.layers) == 1  # the pinned scene, not the four-layer packaged template
    assert scene.layers[0].model.path == path


def test_rf_anatomy_certificate_keeps_exact_static_equality_and_bounds_motion():
    from cardioforger.imaging.scene.anatomy import _rf_radius_certificate

    origin = torch.zeros(3, dtype=torch.float64)
    fixed = torch.tensor([[0.4, 0, 0]], dtype=torch.float64)
    moving = torch.tensor([[0.1, 0.02, 0]], dtype=torch.float64)
    motion = object()
    bound = _rf_radius_certificate((fixed,), moving, motion)
    assert bound([], origin, motion_reach=lambda _: 0.02) == float(fixed.norm(dim=1).max())
    assert bound([], origin, motion_reach=lambda _: None) is None
    assert bound([], origin, motion_reach=lambda _: float("nan")) is None
    moving.add_(0.3)
    result = bound([], origin, motion_reach=lambda _: 0.02)
    assert result >= float((moving + torch.tensor([0.02, 0, 0])).norm(dim=1).max())
    fixed.fill_(float("nan"))
    assert bound([], origin, motion_reach=lambda _: 0.02) is None


def test_rf_anatomy_certificate_falls_back_for_later_nonfinite_fixed_packet():
    from cardioforger.imaging.scene.anatomy import _rf_radius_certificate

    fixed = (torch.ones((1, 3), dtype=torch.float64), torch.full((1, 3), float("nan")))
    method = _rf_radius_certificate(fixed, fixed[0][:0], None)
    assert method([], torch.zeros(3, dtype=torch.float64)) is None


def test_rf_fixed_radius_reuses_reference_norms_and_tracks_mutation(monkeypatch):
    from cardioforger.imaging.scene.anatomy import _rf_radius_certificate

    origin = torch.zeros(3, dtype=torch.float64)
    fixed = torch.tensor([[0.4, 0.0, 0.0]], dtype=torch.float64)
    moving = torch.tensor([[0.1, 0.0, 0.0]], dtype=torch.float64)
    method = _rf_radius_certificate((fixed,), moving, object())
    original = torch.Tensor.norm
    calls = []

    def counted(self, *args, **kwargs):
        calls.append(len(self))
        return original(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "norm", counted)
    assert method.fixed_radius(origin) == 0.4
    assert method([], origin, motion_reach=lambda _: 0.01) == 0.4
    assert len(calls) == 2  # Fixed and mobile references, each reduced once.
    fixed[0, 0] = 0.5
    assert method.fixed_radius(origin) == 0.5
    assert len(calls) == 4
    origin[0] = 0.1
    assert method.fixed_radius(origin) == 0.4
    fixed.fill_(float("nan"))
    assert method.fixed_radius(origin) is None
    empty = _rf_radius_certificate((), moving, None)
    assert empty.fixed_radius(origin) is None


def test_rf_fixed_interfaces_establish_original_split_without_moving_fields():
    from cardioforger.imaging.scene.layer import LayerInterface

    layer = object.__new__(AnatomyLayer)
    points = torch.tensor([[0.8, 0.0, 0.0], [0.6, 0.0, 0.0], [0.7, 0.0, 0.0]], dtype=torch.float64)
    packet = LayerInterface("fixed", points, torch.tensor([[0, 1, 2]]), "blood", "myocardium")
    layer._interfaces = [packet]
    layer._interface_motion = None
    layer.device = torch.device("cpu")
    layer.surroundings_motion = "heart_attached"
    layer._motion = SimpleNamespace(moving=lambda p: torch.zeros(len(p), dtype=torch.bool))
    origin = torch.zeros(3, dtype=torch.float64)
    assert layer.rf_record_fixed_radius(origin) == 0.8
    assert layer._interface_motion[1] == [packet]
    assert layer.rf_record_radius_bound([], origin) == 0.8


def test_rf_certificate_prebound_references_keep_alias_mutation_checks():
    from cardioforger.imaging.scene.anatomy import _rf_radius_certificate

    origin = torch.zeros(3, dtype=torch.float64)
    vertices = torch.tensor([[0.4, 0.0, 0.0], [0.3, 0.0, 0.0]], dtype=torch.float64)
    independent = torch.tensor([[0.2, 0.0, 0.0]], dtype=torch.float64)
    packets = (vertices[:1].view(1, 3), vertices[1:], vertices.detach(), independent)
    method = _rf_radius_certificate(packets, vertices[:0], None)
    assert method.fixed_radius(origin) == 0.4
    vertices[1:, :1].fill_(0.6)
    assert method.fixed_radius(origin) == 0.6
    packets[2][0, 0] = 0.7
    assert method.fixed_radius(origin) == 0.7
    independent[0, 0] = 0.8
    assert method.fixed_radius(origin) == 0.8
    packets[0].fill_(float("nan"))
    assert method.fixed_radius(origin) is None
