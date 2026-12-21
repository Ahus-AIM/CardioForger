import dataclasses
import json

import numpy as np
import pytest
import torch
from imaging_paint_reference import paint_pericardium_reference
from imaging_scene_cases import (
    COMMANDS,
    REFERENCES,
    output_summary,
    summaries_close,
    write_scene,
)
from imaging_support import make_frame
from test_imaging_scene import FAT, FLUID, SHELL, block, uniform_spec

from cardioforger.cli import main
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.raster_cache import RasterCache, raster_key
from cardioforger.imaging.scene.layer import (
    LayerInterface,
    LayerScatterers,
    PericardiumLayer,
    Scene,
    SceneLayer,
    load_scene,
)
from cardioforger.imaging.scene.paint import paint_pericardium
from cardioforger.imaging.us.surfaces import SurfaceScatterers
from cardioforger.imaging.volume import VoxelGrid, rasterize

DEVICES = ["cpu", *(["cuda"] if torch.cuda.is_available() else [])]


def scene_block(device, **changes):
    parts, positions, pericardium = block(device, uniform_spec(**changes))
    scene = Scene([PericardiumLayer(pericardium, parts.mesh_identity)])
    return parts, positions, scene


# ---------------------------------------------------------------- protocol and identity


@pytest.mark.parametrize("device", DEVICES)
def test_scene_layer_protocol_identity_and_metadata(device):
    parts, positions, scene = scene_block(device)
    layer = scene.layers[0]
    assert isinstance(layer, SceneLayer) and layer.name == "pericardium"
    assert len(scene.identity) == 64 and len(layer.identity) == 64
    _, _, same = scene_block(device)
    assert same.identity == scene.identity  # spec + mesh identity only
    _, _, thicker = scene_block(
        device, fat_base_m=0.003, fat_av_groove_m=0.003, fat_iv_groove_m=0.003
    )
    assert thicker.identity != scene.identity
    other_mesh = PericardiumLayer(layer.scene, "another-mesh")
    assert other_mesh.identity != layer.identity
    assert layer.part_names == mesh_parts.SCENE_PART_NAMES and scene.part_names == layer.part_names
    assert scene.epicardial_outside_role == "fat"
    with pytest.raises(ValueError, match="at least one"):
        Scene([])
    with pytest.raises(ValueError, match="unique"):
        Scene([layer, layer])
    frame = make_frame(positions.cpu().numpy(), 0.0)
    grid = VoxelGrid.from_bounds(((-0.02,) * 3, (0.10,) * 3), 0.002)
    raster = rasterize(frame, parts, 0.002, ((-0.02,) * 3, (0.10,) * 3), device)
    painted, counts = scene.paint(raster.part_id, grid, frame)
    direct, direct_counts = paint_pericardium(
        raster.part_id, grid, layer.scene, frame.positions_m, device
    )
    assert torch.equal(painted, direct) and counts == direct_counts
    assert counts["scene:epicardial_fat"] > 0 and torch.equal(
        raster.part_id[raster.part_id != 0], painted[raster.part_id != 0]
    )
    (cloud,) = scene.scatterers(2.0, 3)
    assert isinstance(cloud, LayerScatterers) and sum(cloud.counts_by_part.values()) == len(
        cloud.part_id
    )
    assert cloud.move(frame).shape == (len(cloud.part_id), 3)
    (face,) = scene.interfaces(frame)
    assert isinstance(face, LayerInterface)
    assert (face.first_role, face.second_role) == ("serous_fluid", "pericardial_surface")
    metadata = scene.metadata()
    assert metadata["identity"] == scene.identity and metadata["layers"][0]["name"] == "pericardium"
    assert json.loads(json.dumps(metadata, default=str))["layers"][0]["spec"]["fluid_m"] == 0.001


def test_scene_variation_is_seeded_recorded_and_changes_identity(tmp_path):
    parts, positions, _ = scene_block("cpu")
    spec = {**uniform_spec().to_dict(), "fat_lobulation": 0.2, "fat_lobulation_seed": 0}
    vary = {"fat_base_m": [0.001, 0.002], "fat_lobulation_seed": [0, 1000]}
    path = tmp_path / "scene.json"

    def load(seed, entry_vary=vary, file_seed=5):
        entry = {"layer": "pericardium", "spec": spec, "vary": entry_vary}
        path.write_text(json.dumps({"schema": 1, "variation_seed": file_seed, "layers": [entry]}))
        return load_scene(path, parts, positions, variation_seed=seed)

    first, again, other, from_file = load(1), load(1), load(2), load(None)
    values = first.metadata()["variation"]
    assert values["seed"] == 1 and set(values["values"]["pericardium"]) == set(vary)
    sampled = values["values"]["pericardium"]
    assert 0.001 <= sampled["fat_base_m"] <= 0.002 and isinstance(
        sampled["fat_lobulation_seed"], int
    )
    layer = first.layers[0].scene.spec
    assert layer.fat_base_m == sampled["fat_base_m"]
    assert layer.fat_lobulation_seed == sampled["fat_lobulation_seed"]
    assert again.identity == first.identity and again.metadata()["variation"] == values
    assert torch.equal(again.layers[0].scene.fat_m, first.layers[0].scene.fat_m)
    assert other.identity != first.identity and other.layers[0].identity != first.layers[0].identity
    assert from_file.metadata()["variation"]["seed"] == 5
    for bad in ({"fat_unknown_m": [0, 1]}, {"provenance": [0, 1]}, {"fat_base_m": [0.002, 0.001]}):
        with pytest.raises(ValueError, match="vary"):
            load(1, bad)
    with pytest.raises(ValueError, match="variation_seed"):
        load(None, vary, None)
    plain = {"schema": 1, "layers": [{"layer": "pericardium", "spec": spec}]}
    path.write_text(json.dumps(plain))
    assert "variation" not in load_scene(path, parts, positions).metadata()


# ---------------------------------------------------------------- batched paint = reference


@pytest.mark.parametrize(
    "device, spacing",
    [("cpu", 0.002), *([("cuda", 0.002), ("cuda", 0.001)] if torch.cuda.is_available() else [])],
)
def test_batched_paint_equals_original_painter_on_hollow_block(device, spacing):
    spec = uniform_spec(fat_av_groove_m=0.005, fat_iv_groove_m=0.004, connective_m=0.001)
    parts, positions, scene = block(device, spec, relabel_corner=True)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    bounds = ((-0.02,) * 3, (0.10,) * 3)
    raster = rasterize(frame, parts, spacing, bounds, device)
    surround = raster.part_id.clone()
    surround[surround == 0] = 60
    for volume in (raster.part_id, surround):
        new, new_counts = paint_pericardium(volume, raster.grid, scene, frame.positions_m, device)
        old, old_counts = paint_pericardium_reference(
            volume, raster.grid, scene, frame.positions_m, device
        )
        assert torch.equal(new, old) and new_counts == old_counts
        assert new_counts["scene:epicardial_fat"] > 0
    if spacing < 0.002 or device != "cpu":
        return
    # small batches give the same result
    small, _ = paint_pericardium(
        raster.part_id, raster.grid, scene, frame.positions_m, device, pair_budget=1 << 10
    )
    assert torch.equal(
        small, paint_pericardium(raster.part_id, raster.grid, scene, frame.positions_m, device)[0]
    )


def test_paint_on_oriented_grid_matches_axis_aligned_painting():
    parts, positions, scene = block("cpu")
    frame = make_frame(positions.numpy(), 0.0)
    spacing = 0.002
    bounds = ((-0.02,) * 3, (0.10,) * 3)
    axis = VoxelGrid.from_bounds(bounds, spacing)
    raster = rasterize(frame, parts, spacing, bounds, "cpu")
    base, _ = paint_pericardium(raster.part_id, axis, scene, frame.positions_m, "cpu")
    # a permutation rotation: grid x, y, z are world z, x, y (columns of R are the grid axes)
    rotation = ((0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0))
    oriented = VoxelGrid((-0.02,) * 3, spacing, axis.shape, rotation)
    permuted = raster.part_id.permute(2, 0, 1).contiguous()  # O[i, j, k] = V[j, k, i]
    painted, _ = paint_pericardium(permuted, oriented, scene, frame.positions_m, "cpu")
    assert torch.equal(painted.permute(1, 2, 0), base)


# ---------------------------------------------------------------- CT / MR raster cache


@pytest.mark.parametrize("device", DEVICES)
def test_painted_raster_cache_paints_once_and_keys_differ(device):
    parts, positions, scene = scene_block(device)
    _, _, other = scene_block(
        device, fat_base_m=0.003, fat_av_groove_m=0.003, fat_iv_groove_m=0.003
    )
    frame = make_frame(positions.cpu().numpy(), 0.0)
    grid = VoxelGrid.from_bounds(((-0.02,) * 3, (0.10,) * 3), 0.002)
    assert raster_key(frame, parts, grid) != raster_key(frame, parts, grid, scene)
    assert raster_key(frame, parts, grid, scene) != raster_key(frame, parts, grid, other)
    assert raster_key(frame, parts, grid, scene) == raster_key(frame, parts, grid, scene)
    cache = RasterCache(device)
    first = cache.get(frame, parts, grid, scene)
    second = cache.get(frame, parts, grid, scene)
    assert first is second and cache.paints == 1 and cache.hits == 1
    assert cache.stats()["scene_paints"] == 1 and cache.rasterisations == 1
    counts = first.counts["scene_voxels_by_part"]
    assert counts["scene:epicardial_fat"] == int((first.part_id == FAT).sum()) > 0
    assert int((first.part_id == FLUID).sum()) > 0 and int((first.part_id == SHELL).sum()) > 0
    plain = cache.get(frame, parts, grid)
    assert plain is not first and cache.paints == 1 and cache.rasterisations == 2
    assert not torch.isin(plain.part_id, torch.tensor([FAT, FLUID, SHELL], device=device)).any()
    assert "scene_paints" in cache.stats()
    assert "scene_paints" not in RasterCache(device).stats()  # scene-free stats unchanged
    cache.get(frame, parts, grid, other)
    assert cache.paints == 2  # a different scene is a different raster


# ---------------------------------------------------------------- ultrasound


def test_ultrasound_scene_scatterers_interfaces_and_roles():
    from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

    from cardioforger.imaging.materials import MaterialSet
    from cardioforger.imaging.scene.pericardium import build_pericardium
    from cardioforger.imaging.us.protocol import USProbe, USSurfaces
    from cardioforger.imaging.us.renderer import USRenderer

    positions, cells, labels, faces = us_mesh()
    roles, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    scene = Scene(
        [PericardiumLayer(build_pericardium(parts, positions, uniform_spec()), parts.mesh_identity)]
    )
    protocol = dataclasses.replace(
        small_protocol(),
        surfaces=USSurfaces(enabled=True, density_per_mm2=1.0, interface_gain=20.0),
        probe=USProbe((0.04, 0.04, -0.01), (0.0, 0.0, 1.0), (1.0, 0.0, 0.0)),
    )
    frame = make_frame(positions, 0.0)
    materials = MaterialSet(roles, acoustic)

    def seeded(use_scene):
        renderer = USRenderer(1)
        prepared = renderer.prepare(
            parts, materials, protocol, "cpu", reference_frame=frame, scene=use_scene
        )
        return prepared.scene

    plain, with_scene = seeded(None), seeded(scene)
    assert plain["layer_clouds"] == [] and plain["scene_interfaces"] == []
    assert plain["surfaces"].summary["epicardium"]["other_side_role"] == "pericardial_surface"
    surfaces = with_scene["surfaces"]
    assert surfaces.summary["epicardium"]["other_side_role"] == "fat"
    assert surfaces.outside_role == "fat"
    family = surfaces.summary["scene:pericardium:fluid"]
    assert family["roles"] == ["serous_fluid", "pericardial_surface"]
    assert family["samples"] > 0 and family["reflection_coefficient"] > 0
    assert surfaces.count == plain["surfaces"].count + family["samples"]
    ((cloud, kept, amplitude),) = with_scene["layer_clouds"]
    assert cloud.counts_by_part["scene:epicardial_fat"] > 0
    assert cloud.counts_by_part["scene:pericardial_fluid"] > 0  # sampled, but anechoic
    fluid = cloud.part_id[kept] == mesh_parts.SCENE_PART_IDS["scene:pericardial_fluid"]
    assert not fluid.any() and len(kept) < len(cloud.part_id)  # zero amplitude dropped
    assert len(amplitude) == len(kept) and (amplitude != 0).all()
    tissue_total = plain["tissue"].count + plain["blood"].count + plain["surfaces"].count
    assert len(with_scene["amplitude"]) == (
        with_scene["tissue"].count + with_scene["blood"].count + len(kept) + surfaces.count
    )
    assert len(plain["amplitude"]) == tissue_total
    # scene interface vertices follow the frame: a translated frame translates the surface
    shifted = make_frame(positions + np.array([0.01, 0.0, 0.0]), 0.002)
    (moved,) = scene.interfaces(shifted)
    (still,) = scene.interfaces(frame)
    assert torch.allclose(
        moved.positions - still.positions, torch.tensor([0.01, 0.0, 0.0]).double()
    )
    origin = torch.zeros(3, dtype=torch.float64)
    base = torch.as_tensor(positions, dtype=torch.float64)
    xyz0, a0 = surfaces.evaluate(base, origin, [still.positions])
    shift = torch.tensor([0.01, 0.0, 0.0], dtype=torch.float64)
    xyz1, a1 = surfaces.evaluate(base + shift, origin + shift, [moved.positions])
    assert torch.allclose(xyz1 - xyz0, shift.expand_as(xyz0), atol=1e-12)
    assert torch.allclose(a0, a1, rtol=1e-4, atol=1e-6)
    # without scene interfaces the scene-free evaluate is unchanged
    plain_xyz, _ = plain["surfaces"].evaluate(base, origin)
    assert len(plain_xyz) == plain["surfaces"].count
    assert isinstance(surfaces, SurfaceScatterers)


def test_ultrasound_scene_without_roles_is_refused():
    from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

    from cardioforger.imaging.materials import MaterialSet, RoleAssignment
    from cardioforger.imaging.scene.pericardium import build_pericardium
    from cardioforger.imaging.us.renderer import USRenderer

    positions, cells, labels, faces = us_mesh()
    roles, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    scene = Scene(
        [PericardiumLayer(build_pericardium(parts, positions, uniform_spec()), parts.mesh_identity)]
    )
    bare = RoleAssignment(
        {k: v for k, v in roles.parts.items() if not k.startswith("scene:")}, roles.provenance
    )
    with pytest.raises(ValueError, match="scene part"):
        USRenderer(1).prepare(
            parts, MaterialSet(bare, acoustic), small_protocol(), "cpu", scene=scene
        )


# ---------------------------------------------------------------- CLI end to end


@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_cli_explicit_native_reference_matches_the_recorded_output(kind, tmp_path):
    args, out = COMMANDS[kind](tmp_path)
    assert main([*args, "--native-only"]) == 0
    assert summaries_close(output_summary(kind, out), REFERENCES["no_scene"][kind])
    meta = json.loads((out / "metadata.json").read_text())
    assert "scene" not in meta and "scene_paints" not in meta.get("raster_cache", {})
    if kind == "us":
        assert "scene" not in meta["scatterers"]


@pytest.mark.parametrize("kind", ["ct", "mr", "us"])
def test_cli_scene_end_to_end(kind, tmp_path):
    args, out = COMMANDS[kind](tmp_path, "with-scene")
    scene_path = write_scene(tmp_path)
    assert main([*args, "--scene", str(scene_path)]) == 0
    meta = json.loads((out / "metadata.json").read_text())
    assert not summaries_close(output_summary(kind, out), REFERENCES["no_scene"][kind])
    if kind == "us":
        layer = meta["scatterers"]["scene"]
        assert len(layer["identity"]) == 64 and layer["layers"][0]["name"] == "pericardium"
        sampled = layer["layer_scatterers"][0]
        assert sampled["sampled_by_part"]["scene:epicardial_fat"] > 0
        assert sampled["kept_nonzero_amplitude"] < sampled["total_sampled"]
        names = {item["name"] for item in layer["interfaces"]}
        assert names == {"scene:pericardium:fluid"}
        assert meta["scatterers"]["surfaces"]["outside_role"] == "fat"
        assert meta["scatterers"]["surfaces"]["by_family"]["scene:pericardium:fluid"]["roles"] == [
            "serous_fluid",
            "pericardial_surface",
        ]
        assert np.isfinite(np.load(out / "envelope.npz")["envelope"]).all()
        return
    scene = meta["scene"]
    assert len(scene["identity"]) == 64
    voxels = scene["voxels_by_part_over_frames"]
    assert voxels["frames"] == meta["raster_cache"]["scene_paints"] >= 1
    assert (
        voxels["scene:epicardial_fat"]["sum"] > 0 and voxels["scene:pericardial_fluid"]["max"] > 0
    )
    assert scene["layers"][0]["spec"]["fluid_m"] == 0.004
    # the painted parts appear in the property volumes through the role tables
    if kind == "ct":
        hu = np.load(out / "reconstruction.npz")["hu"]
        assert np.isfinite(hu).all()
    else:
        assert np.isfinite(np.load(out / "cine.npz")["magnitude"]).all()


def test_scene_metadata_preserves_nested_outlet_wall_and_blood_counts():
    from types import SimpleNamespace

    from cardioforger.imaging.renderers import _scene_metadata

    scene = SimpleNamespace(metadata=lambda: {"identity": "scene"})
    result = _scene_metadata(
        scene,
        {
            0: {"scene:fat": 2, "native_outlets": {"wall_voxels": 3, "blood_voxels": 7}},
            1: {"scene:fat": 4, "native_outlets": {"wall_voxels": 5, "blood_voxels": 11}},
        },
    )
    counts = result["voxels_by_part_over_frames"]
    assert counts["frames"] == 2
    assert counts["scene:fat"] == {"sum": 6, "mean": 3, "min": 2, "max": 4}
    assert counts["native_outlets"] == {
        "wall_voxels": {"sum": 8, "mean": 4, "min": 3, "max": 5},
        "blood_voxels": {"sum": 18, "mean": 9, "min": 7, "max": 11},
    }


def test_scene_option_missing_file_is_an_error(tmp_path):
    args, _ = COMMANDS["ct"](tmp_path)
    with pytest.raises((FileNotFoundError, ValueError, SystemExit)):
        main([*args, "--scene", str(tmp_path / "missing.json")])
