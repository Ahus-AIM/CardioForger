import json
import math

import numpy as np
import pytest
import torch
from imaging_support import devices, make_frame
from test_imaging_scene import block, uniform_spec

from cardioforger.core.artifacts import artifact_root
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    MaterialSet,
    default_config_path,
    load_acoustic_materials,
    load_ct_materials,
    load_mr_materials,
    load_role_assignment,
)
from cardioforger.imaging.scene import coronaries, tubes, vessels
from cardioforger.imaging.scene.layer import SceneLayer
from cardioforger.imaging.volume import VoxelGrid

H = 0.001
ARTIFACTS = artifact_root() / "cardiac"
REAL_CASE = ARTIFACTS / "passive-valves-v6/source-case"
REAL_FRAME = ARTIFACTS / "ecg-intersection-cycle/trajectory/frame-020840.npz"


def make_tube(points, radii, wall=0.002, device="cpu", name="t", s=None):
    points = torch.as_tensor(np.asarray(points), dtype=torch.float64, device=device)
    seg = (points[1:] - points[:-1]).norm(dim=1)
    s = torch.cat([seg.new_zeros(1), torch.cumsum(seg, 0)]) if s is None else s
    radii = torch.as_tensor(radii, dtype=torch.float64, device=device)
    return tubes.Tube(name, "scene:vessel_lumen", "scene:vessel_wall", points, s, radii, wall)


def test_native_port_continuation_starts_distally_without_subtracting_wall(monkeypatch):
    from test_imaging_native_arterial_lumens import root_fixture

    parts, x, _ = root_fixture()
    native = vessels.native_arterial_anchors(parts, x)
    anchors = {"aortic_outlet": native["LV"], "pulmonary_outlet": native["RV"]}
    axes = {
        "left": np.array([1.0, 0, 0]),
        "posterior": np.array([0, 1.0, 0]),
        "superior": np.array([0, 0, 1.0]),
    }
    monkeypatch.setattr(vessels, "find_anchors", lambda *_: (anchors, axes, {}))
    spec = vessels.VesselSpec(
        "synthetic distal context",
        0.003,
        0.004,
        0.001,
        0.0025,
        12,
        0.0025,
        {
            "distal_aorta": {
                "anchor": "aortic_outlet",
                "lumen_part": "scene:vessel_lumen",
                "wall_m": 0.002,
                "decay_length_m": 0.03,
                "path": [{"kind": "straight", "length_m": 0.02}],
                "radius_m": [[0, "native"], [0.02, "native"]],
            }
        },
    )
    scene = vessels.build_vessels(parts, torch.tensor(x), spec)
    tube = scene.tubes[0]
    np.testing.assert_allclose(tube.control_ref[0], native["LV"].centre)
    assert float(tube.s[0]) == 0
    assert float(tube.radius[0]) == pytest.approx(native["LV"].radius_m)


def paint_one(tube, shape, device, writable=(0,), protected=None):
    grid = VoxelGrid((0.0, 0.0, 0.0), H, shape)
    volume = torch.zeros(shape, dtype=torch.int32, device=device)
    if protected is not None:
        volume[protected] = 30
    poly, radius = tube.sample(tube.control_ref, tube.dense(0.001))
    ids = mesh_parts.part_ids()
    item = tubes.PaintItem(poly, radius, tube.wall_m, ids[tube.lumen_part], ids[tube.wall_part])
    ids_t = torch.tensor(writable, dtype=torch.int32, device=device)
    out, counts = tubes.paint_tubes(volume, grid, [item], ids_t, ids_t, device)
    return out, counts, grid, poly, radius


@pytest.mark.parametrize("device", devices())
def test_margin_field_matches_brute_force(device):
    angle = np.linspace(0, 2.0, 9)
    pts = np.stack(
        [0.03 + 0.02 * np.sin(angle), 0.03 + 0.02 * (1 - np.cos(angle)), 0.01 * angle + 0.01], 1
    )
    tube = make_tube(pts, np.linspace(0.004, 0.002, len(pts)), device=device)
    poly, radius = tube.sample(tube.control_ref, tube.dense(0.001))
    lo, field = tubes.tube_margin(poly, radius, H, (70, 80, 40), 0.002)
    ix = torch.stack(
        torch.meshgrid(*[torch.arange(n, device=device) for n in field.shape], indexing="ij"), -1
    ).reshape(-1, 3)
    centres = (ix + torch.tensor(lo, device=device) + 0.5).double() * H
    brute = tubes.margin_bruteforce(centres, poly, radius).reshape(field.shape)
    near = brute < 0.002
    assert near.sum() > 1000
    assert (field[near].double() - brute[near]).abs().max() < 2e-6
    assert (field[~near] >= 0.002 - 2e-6).all()  # nothing reaches below the reach elsewhere


@pytest.mark.parametrize("device", devices())
def test_batched_margin_equals_the_per_segment_reference(device):
    angle = np.linspace(0, 2.0, 9)
    pts = np.stack(
        [0.03 + 0.02 * np.sin(angle), 0.03 + 0.02 * (1 - np.cos(angle)), 0.01 * angle + 0.01], 1
    )
    tube = make_tube(pts, np.linspace(0.004, 0.002, len(pts)), device=device)
    poly, radius = tube.sample(tube.control_ref, tube.dense(0.001))
    lo, field = tubes.tube_margin(poly, radius, H, (70, 80, 40), 0.002, pair_budget=50_000)
    ref_lo, reference = tubes.tube_margin_by_segment(poly, radius, H, (70, 80, 40), 0.002)
    assert lo == ref_lo
    assert torch.equal(field, reference)  # same float32 terms, exact minimum


@pytest.mark.parametrize("device", devices())
def test_straight_tube_voxel_counts_and_protection(device):
    r, wall, length = 0.005, 0.002, 0.04
    tube = make_tube([[0.01, 0.02, 0.02], [0.01 + length, 0.02, 0.02]], [r, r], wall, device)
    protected = (slice(30, 35), slice(10, 30), slice(10, 30))
    out, counts, *_ = paint_one(tube, (70, 40, 40), device, protected=protected)
    ids = mesh_parts.part_ids()
    lumen, wall_n = counts[ids["scene:vessel_lumen"]], counts[ids["scene:vessel_wall"]]
    # cylinder plus two hemispherical caps, minus the protected slab
    clear = out.clone()
    assert (out[protected] == 30).all()  # never overwritten
    assert clear[0, 0, 0] == 0
    unprotected_fraction = 1 - 5 / (length / H + 2 * r / H)
    expected = (math.pi * r**2 * length + 4 / 3 * math.pi * r**3) / H**3 * unprotected_fraction
    assert abs(lumen - expected) / expected < 0.06
    shell = 4 / 3 * math.pi * ((r + wall) ** 3 - r**3) + math.pi * ((r + wall) ** 2 - r**2) * length
    assert abs(wall_n - shell / H**3 * unprotected_fraction) / (shell / H**3) < 0.1


@pytest.mark.parametrize("device", devices())
def test_curved_tube_volume_and_writable_set(device):
    radius, r = 0.02, 0.004
    angle = np.linspace(0, math.pi, 40)
    pts = np.stack(
        [0.03 + radius * np.sin(angle), 0.03 + radius * (1 - np.cos(angle)), 0.015 + 0 * angle], 1
    )
    tube = make_tube(pts, [r] * len(pts), 0.0015, device)
    out, counts, grid, poly, _ = paint_one(tube, (70, 80, 30), device)
    arc = float((poly[1:] - poly[:-1]).norm(dim=1).sum())
    expected = (math.pi * r**2 * arc + 4 / 3 * math.pi * r**3) / H**3
    assert abs(counts[mesh_parts.part_ids()["scene:vessel_lumen"]] - expected) / expected < 0.05
    # only id 0 may be written: with another id everywhere nothing is written
    full = torch.full((70, 80, 30), 60, dtype=torch.int32, device=device)
    ids_t = torch.tensor([0], dtype=torch.int32, device=device)
    poly, radius = tube.sample(tube.control_ref, tube.dense(0.001))
    item = tubes.PaintItem(poly, radius, 0.0015, 2301, 2305)
    out, counts = tubes.paint_tubes(full, grid, [item], ids_t, ids_t, device)
    assert (out == 60).all() and sum(counts.values()) == 0


def test_catmull_rom_interpolates_controls_and_paths():
    points, s = tubes.build_path(
        np.zeros(3), np.array([0, 0, 1.0]), np.array([1.0, 0, 0]),
        [
            {"kind": "straight", "length_m": 0.02},
            {"kind": "arc", "radius_m": 0.03, "angle_deg": 90},
        ],
        0.003, overlap_m=0.004,
    )  # fmt: skip
    assert s[0] == pytest.approx(-0.004) and s[np.argmin(abs(s))] == pytest.approx(0, abs=1e-12)
    tube = make_tube(points, np.full(len(points), 0.003))
    dense = tube.dense(0.001)
    curve = tubes.catmull_rom(tube.control_ref, dense)
    assert torch.allclose(curve[0], tube.control_ref[0]) and torch.allclose(
        curve[-1], tube.control_ref[-1]
    )
    end = points[-1]  # after the 90 degree arc the path has turned from +z toward +x
    assert end[0] == pytest.approx(0.03, abs=1e-9) and end[2] == pytest.approx(
        0.02 + 0.03, abs=1e-9
    )


@pytest.mark.parametrize("device", devices())
def test_transmitted_displacement_decay_and_exact_anchor(device):
    s = torch.tensor([-0.004, 0.0, 0.03, 0.06], dtype=torch.float64, device=device)
    d = torch.tensor([0.001, -0.002, 0.003], dtype=torch.float64, device=device)
    out = tubes.transmitted_displacement(d, s, 0.03)
    assert torch.equal(out[0], d) and torch.equal(out[1], d)  # exact at the anchor and behind it
    assert torch.allclose(out[2], d * math.exp(-1)) and torch.allclose(out[3], d * math.exp(-2))


def vessel_scene(device, shift=(0.0, 0.0, 0.0)):
    points = np.array([[0.0, 0.0, k * 0.003] for k in range(-1, 12)])
    s = torch.tensor(np.maximum(0, np.arange(-1, 12) * 0.003), dtype=torch.float64, device=device)
    s[0] = -0.003
    tube = make_tube(points, np.full(len(points), 0.004), 0.001, device, s=s)
    reference = torch.zeros(6, 3, dtype=torch.float64, device=device)
    scene = vessels.VesselScene(
        vessels.load_vessel_spec(), {}, {}, [tube], ["a"], [0.02],
        {"a": torch.tensor([0, 1, 2], device=device)}, reference, {},
    )  # fmt: skip
    layer = vessels.VesselLayer(scene, "mesh", 400)
    positions = reference.cpu().numpy() + np.array(shift)
    positions[3:] += np.array([9.0, 9.0, 9.0])  # nodes outside the anchor are ignored
    return layer, make_frame(positions, 0.0)


@pytest.mark.parametrize("device", devices())
@pytest.mark.parametrize("sac_part", [2001, 2002, 2003, 2004])
def test_vessel_priority_removes_sac_from_lumen_and_preserves_native_anatomy(device, sac_part):
    layer, frame = vessel_scene(device)
    grid = VoxelGrid((-0.02, -0.02, -0.01), H, (40, 40, 60))
    original = torch.full(grid.shape, sac_part, dtype=torch.int32, device=device)
    protected = torch.tensor([30, 31, 35, 39, 131, 2601], dtype=torch.int32, device=device)
    original[20, 20, 18:24] = protected
    painted, _ = layer.paint(original, grid, frame)
    torch.testing.assert_close(painted[20, 20, 18:24], protected)
    assert painted[20, 20, 25] == mesh_parts.part_ids()["scene:vessel_lumen"]
    assert painted[0, 0, 0] == sac_part
    assert original[20, 20, 25] == sac_part


@pytest.mark.parametrize("device", devices())
def test_added_vessel_point_ownership_matches_lumen_wall_and_filters_pericardial_sources(device):
    from types import SimpleNamespace

    from cardioforger.imaging.scene.layer import LayerScatterers
    from cardioforger.imaging.scene.passage_exclusion import PassageExclusion

    layer, frame = vessel_scene(device)
    q = torch.tensor(
        [[0, 0, 0.015], [0.0045, 0, 0.015], [0.006, 0, 0.015]], dtype=torch.float64, device=device
    )
    assert layer.contains_material(q, frame).tolist() == [True, False, False]
    assert layer.contains_material(q, frame, include_wall=True).tolist() == [True, True, False]
    parts = SimpleNamespace(
        cells=torch.empty((0, 4), dtype=torch.long, device=device),
        labels=torch.empty(0, dtype=torch.int32, device=device),
        node_count=6,
        mesh_identity="vessel-exclusion",
    )
    exclusion = PassageExclusion(parts, frame, (), vessel_layers=(layer,))
    cloud = LayerScatterers(
        torch.full((3,), 2001, dtype=torch.int32, device=device),
        {"scene:epicardial_fat": 3},
        7,
        lambda f: q,
    )
    kept = exclusion.filter_cloud(cloud)
    assert kept.counts_by_part["scene:epicardial_fat"] == 1
    torch.testing.assert_close(kept.move(frame), q[2:])


@pytest.mark.parametrize("device", devices())
def test_vessel_layer_follows_anchor_and_decays(device):
    layer, frame = vessel_scene(device, (0.002, -0.001, 0.0005))
    assert isinstance(layer, SceneLayer)
    (controls,) = layer.controls(frame)
    shift = controls - layer.tubes[0].control_ref
    d = torch.tensor([0.002, -0.001, 0.0005], dtype=torch.float64, device=device)
    s = layer.tubes[0].s
    assert torch.allclose(shift[:2], d.expand(2, 3))  # anchor and overlap: exact
    assert torch.allclose(shift, d[None] * torch.exp(-s.clamp(min=0) / 0.02)[:, None])
    assert shift[-1].norm() < 0.2 * d.norm()  # far end (1.65 L) mostly static
    same = layer.controls(vessel_scene(device, (0.002, -0.001, 0.0005))[1])
    assert torch.equal(same[0], controls)


@pytest.mark.parametrize("device", devices())
def test_vessel_layer_paint_scatterers_interfaces(device):
    layer, frame = vessel_scene(device, (0.001, 0.0, 0.0))
    grid = VoxelGrid((-0.02, -0.02, -0.01), H, (40, 40, 60))
    volume = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    volume[:, :, :3] = 1031  # protected
    out, counts = layer.paint(volume, grid, frame)
    assert counts["scene:vessel_lumen"] > 500 and counts["scene:vessel_wall"] > 100
    assert (out[:, :, :3] == 1031).all() and set(counts) == set(layer.part_names)
    cloud = layer.scatterers(5.0, 3)
    assert cloud.counts_by_part["scene:vessel_lumen"] > 100
    ref_frame = make_frame(np.zeros((6, 3)), 0.0)
    shifted = make_frame(np.full((6, 3), 0.0) + np.array([0.01, 0, 0]), 0.1)
    at_rest = cloud.move(ref_frame)
    tube = layer.tubes[0]
    poly, radius = tube.sample(tube.control_ref, tube.dense(0.001))
    margin = tubes.margin_bruteforce(at_rest, poly, radius)
    assert (margin < tube.wall_m + 1e-9).all()  # lumen and wall points lie in the tube
    moved = cloud.move(shifted)  # the root follows the anchor displacement, the far end less
    first = (at_rest[:, 2] < 0.004).nonzero().squeeze(1)
    far = (at_rest[:, 2] > 0.03).nonzero().squeeze(1)
    assert torch.allclose(
        moved[first, 0] - at_rest[first, 0],
        torch.full((len(first),), 0.01, dtype=torch.float64, device=device),
        atol=0.0055,
    )  # rings tilt with the decaying displacement
    assert (moved[far, 0] - at_rest[far, 0]).abs().max() < 0.7 * 0.01
    inner, outer = layer.interfaces(ref_frame)
    assert (inner.first_role, inner.second_role) == ("blood", "vessel_wall")
    assert (outer.first_role, outer.second_role) == ("vessel_wall", "fat")
    assert len(inner.positions) == 400
    tri = inner.triangles
    a, b, c = (inner.positions[tri[:, i]] for i in range(3))
    radial = ((a + b + c) / 3)[:, :2]
    assert ((torch.cross(b - a, c - a, dim=1)[:, :2] * radial).sum(1) > 0).all()  # outward
    layer_small = vessels.VesselLayer(layer.scene, "mesh", 10)
    # A mesh with fewer nodes than the surface has vertices gets runs of whole triangles, each
    # with one row per node, and together the same triangles.
    small = layer_small.interfaces(ref_frame)
    assert len(small) > 2 and {len(item.positions) for item in small} == {10}
    for face, whole in (("lumen", inner), ("outer", outer)):
        runs = [item for item in small if f":{face}:" in item.name]
        assert sum(len(item.triangles) for item in runs) == len(whole.triangles)
        assert all(int(item.triangles.max()) < 10 for item in runs)
        corners = torch.cat([item.positions[item.triangles].reshape(-1, 3) for item in runs])
        assert torch.allclose(
            corners.sort(0).values, whole.positions[whole.triangles].reshape(-1, 3).sort(0).values
        )


# ---------------------------------------------------------------- coronaries on a hollow block


def block_coronary(device, shift=(0.0, 0.0, 0.0)):
    parts, positions, pericardium = block(
        device, uniform_spec(fat_base_m=0.003, fat_av_groove_m=0.003, fat_iv_groove_m=0.003)
    )
    surface = pericardium.surface
    t = np.linspace(0.015, 0.065, 12)
    pts = torch.as_tensor(np.stack([t, np.full_like(t, 0.04), np.zeros_like(t)], 1), device=device)
    tri, bary, gap = coronaries.project_to_surface(pts, surface.triangles, positions)
    corners = surface.triangles[tri]
    base = (bary[..., None] * positions[corners]).sum(1)
    normal = tubes.unit((bary[..., None] * surface.normals[corners]).sum(1))
    lift = torch.full((len(pts),), 0.0015, dtype=torch.float64, device=device)
    world = base + lift[:, None] * normal
    seg = (world[1:] - world[:-1]).norm(dim=1)
    s = torch.cat([seg.new_zeros(1), torch.cumsum(seg, 0)])
    tube = tubes.Tube(
        "lad",
        "scene:coronary_lumen",
        "scene:coronary_wall",
        world,
        s,
        torch.linspace(0.0015, 0.0007, 12, dtype=torch.float64, device=device),
        0.0005,
    )
    spec = coronaries.load_coronary_spec()
    scene = coronaries.CoronaryScene(spec, pericardium, [tube], [(tri, bary, lift)], {}, {})
    layer = coronaries.CoronaryLayer(scene, parts.mesh_identity, parts.node_count)
    moved = positions.cpu().numpy() + np.array(shift)
    return layer, make_frame(moved, 0.0), positions, gap


@pytest.mark.parametrize("device", devices())
def test_coronary_polyline_on_epicardium_and_rides_the_mesh(device):
    layer, frame, _, gap = block_coronary(device)
    assert gap.max() < 1e-9  # the sample points lie on the block surface (z = 0 face)
    (controls,) = layer.controls(frame)
    # the sampled face is z = 0 with outward normal -z: controls sit 1.5 mm outside
    assert torch.allclose(controls[:, 2], torch.full_like(controls[:, 2], -0.0015), atol=1e-9)
    layer2, frame2, _, _ = block_coronary(device, (0.01, -0.02, 0.005))
    (moved,) = layer2.controls(frame2)
    assert torch.allclose(
        moved - controls,
        torch.tensor([0.01, -0.02, 0.005], dtype=torch.float64, device=device).expand_as(moved),
        atol=1e-12,
    )
    assert isinstance(layer, SceneLayer) and layer.name == "coronary_arteries"


@pytest.mark.parametrize("device", devices())
def test_coronary_paint_overwrites_fat_not_shell_or_myocardium(device):
    layer, frame, _, _ = block_coronary(device)
    grid = VoxelGrid((-0.02, 0.0, -0.02), H, (120, 100, 40))
    ids = mesh_parts.part_ids()
    volume = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    volume[:, :, 20:] = 30  # myocardium for z >= 0
    volume[:, :, 17:20] = ids["scene:epicardial_fat"]
    volume[:, :, 15:17] = ids["scene:pericardium"]
    out, counts = layer.paint(volume, grid, frame)
    assert counts["scene:coronary_lumen"] > 10 and counts["scene:coronary_plaque"] == 0
    assert (out[:, :, 20:] == 30).all() and (out[:, :, 15:17] == ids["scene:pericardium"]).all()
    assert (out[:, :, 17:20] == ids["scene:coronary_lumen"]).sum() > 0


@pytest.mark.parametrize("device", devices())
def test_coronary_plaque_replaces_inner_shell(device):
    layer, frame, *_ = block_coronary(device)
    layer.plaque = {"lad": [(0.02, 0.03, 0.0004)]}
    grid = VoxelGrid((-0.02, 0.0, -0.02), 0.0005, (240, 200, 80))
    volume = torch.zeros(grid.shape, dtype=torch.int32, device=device)
    _out, counts = layer.paint(volume, grid, frame)
    assert counts["scene:coronary_plaque"] > 0 and counts["scene:coronary_lumen"] > 0


# ---------------------------------------------------------------- parts, roles, specs


def test_parts_registered_and_roles_validate_in_all_catalogs():
    ids, names = mesh_parts.part_ids(), mesh_parts.part_names()
    assert set(ids) == set(names) and len(set(ids.values())) == len(ids)
    for name in (*mesh_parts.VESSEL_PART_NAMES, *mesh_parts.CORONARY_PART_NAMES):
        assert name in ids and ids[name] > mesh_parts.PROXY_ID_OFFSET + 39
    assert (
        tuple(n for n in mesh_parts.SCENE_PART_NAMES if "vessel" not in n)
        == mesh_parts.SCENE_PART_NAMES
    )
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    expected = {
        "scene:vessel_lumen": ("blood", "aorta"),
        "scene:vessel_lumen_pulmonary_artery": ("blood", "RV"),
        "scene:vessel_lumen_vena_cava": ("blood", "RA"),
        "scene:vessel_lumen_pulmonary_vein": ("blood", "LA"),
        "scene:vessel_wall": ("vessel_wall", None),
        "scene:coronary_lumen": ("blood", "aorta"),
        "scene:coronary_wall": ("vessel_wall", None),
        "scene:coronary_plaque": ("rib", None),
    }
    for name, (role, compartment) in expected.items():
        assert (
            roles.parts[name].role == role and roles.parts[name].contrast_compartment == compartment
        )
    for loader, name in (
        (load_ct_materials, "ct_materials_default.json"),
        (load_mr_materials, "mr_materials_default.json"),
        (load_acoustic_materials, "acoustic_materials_default.json"),
    ):
        MaterialSet(roles, loader(default_config_path(name)))
    values = roles.to_dict()  # optional: an assignment without them still validates
    for name in expected:
        del values["parts"][name]
    type(roles).from_dict(values)


def test_specs_validate():
    vs = vessels.load_vessel_spec()
    assert vs.sha256 and set(vs.vessels) >= {"aorta", "pulmonary_trunk", "superior_vena_cava"}
    values = vs.to_dict()
    for mutate in (
        lambda v: v.pop("provenance"),
        lambda v: v["vessels"]["aorta"].update(anchor="nowhere"),
        lambda v: v["vessels"]["aorta"].update(lumen_part="scene:vessel_wall"),
        lambda v: v["vessels"]["right_pulmonary_artery"].update(parent="later"),
        lambda v: v.update(ring_points=2),
    ):
        bad = json.loads(json.dumps(values))
        mutate(bad)
        with pytest.raises(ValueError):
            vessels.VesselSpec.from_dict(bad)
    cs = coronaries.load_coronary_spec()
    values = cs.to_dict()
    for mutate in (
        lambda v: v["vessels"]["lad"].update(origin="rca"),
        lambda v: v["vessels"]["lad"].update(legs=[["moon", "iv"]]),
        lambda v: v["vessels"]["lad"].update(radius_m=[0.0005, 0.001]),
        lambda v: v["plaque"].append({"vessel": "none", "s_m": 0, "length_m": 1, "thickness_m": 1}),
    ):
        bad = json.loads(json.dumps(values))
        mutate(bad)
        with pytest.raises(ValueError):
            coronaries.CoronarySpec.from_dict(bad)


# ---------------------------------------------------------------- the real case


@pytest.mark.parametrize("device", devices())
def test_coronary_scatterers_and_interfaces_ride_the_mesh(device):
    shift = torch.tensor([0.01, -0.02, 0.005], dtype=torch.float64, device=device)
    layer, frame, _, _ = block_coronary(device)
    moved, moved_frame, _, _ = block_coronary(device, tuple(shift.tolist()))
    cloud = layer.scatterers(200.0, 5)
    assert cloud.counts_by_part["scene:coronary_lumen"] > 20
    delta = cloud.move(moved_frame) - cloud.move(frame)
    assert torch.allclose(delta, shift.expand_as(delta), atol=1e-12)
    inner, _outer = layer.interfaces(frame)
    inner2, _ = moved.interfaces(moved_frame)
    live = inner.positions.abs().sum(1) > 0
    assert torch.allclose(
        (inner2.positions - inner.positions)[live], shift.expand(int(live.sum()), 3), atol=1e-12
    )


def test_vessel_coronary_thorax_part_id_ranges_do_not_collide():
    groups = (
        mesh_parts.THORAX_PART_IDS,
        mesh_parts.VESSEL_PART_IDS,
        mesh_parts.CORONARY_PART_IDS,
    )
    ranges = [(min(g.values()), max(g.values())) for g in groups]
    assert ranges == [(2101, 2111), (2301, 2305), (2401, 2403)]
    all_ids = [v for g in groups for v in g.values()]
    assert len(set(all_ids)) == len(all_ids)
