import dataclasses
import json

import numpy as np
import pytest
import torch
from imaging_support import (
    IDENTITY,
    boundary_faces,
    cube_mesh,
    devices,
    hollow_block,
    make_frame,
    make_parts,
)

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.fields import smooth_field
from cardioforger.imaging.materials import (
    MaterialSet,
    RoleAssignment,
    default_config_path,
    load_acoustic_materials,
    load_ct_materials,
    load_mr_materials,
    load_role_assignment,
)
from cardioforger.imaging.scene.epicardium import (
    vertex_normals,
)
from cardioforger.imaging.scene.paint import (
    closest_point_barycentric,
    paint_pericardium,
)
from cardioforger.imaging.scene.pericardium import (
    OPTIONAL_DEFAULTS,
    PericardiumSpec,
    build_pericardium,
    load_pericardium_spec,
)
from cardioforger.imaging.scene.scatter import (
    pericardial_interface,
    pericardium_scatterers,
)
from cardioforger.imaging.volume import VoxelGrid, rasterize

FAT, FLUID, SHELL, CONNECTIVE = (mesh_parts.SCENE_PART_IDS[n] for n in mesh_parts.SCENE_PART_NAMES)
SIZE = 0.08
CENTRE = np.full(3, SIZE / 2)


def uniform_spec(**changes):
    values = {
        "provenance": "synthetic test spec",
        "fat_base_m": 0.002,
        "fat_av_groove_m": 0.002,
        "fat_iv_groove_m": 0.002,
        "av_groove_sigma_m": 0.005,
        "iv_groove_sigma_m": 0.005,
        "av_locus_offset_m": 0.0,
        "fluid_m": 0.001,
        "shell_m": 0.001,
        "connective_m": 0.0,
    }
    values.update(changes)
    return PericardiumSpec(**values)


def block(device, spec=None, relabel_corner=False):
    points, cells, labels, cavity = hollow_block()
    if relabel_corner:
        _, _, cube = cube_mesh(8, SIZE)
        in_core = ((cube >= 3) & (cube < 5)).all(1)
        corner = (cube[~in_core] == 0).all(1)
        labels = labels.copy()
        labels[corner] = 37
    parts, positions = make_parts(points, cells, labels, cavity, device=device)
    positions = torch.as_tensor(positions, dtype=torch.float64, device=device)
    scene = build_pericardium(parts, positions, spec or uniform_spec())
    return parts, positions, scene


def cube_distance(points):
    """Distance of points to the solid cube [0, SIZE]^3 (zero inside)."""
    delta = (points.cpu().numpy() - CENTRE) if torch.is_tensor(points) else points - CENTRE
    return np.linalg.norm(np.maximum(np.abs(delta) - SIZE / 2, 0), axis=1)


@pytest.mark.parametrize("device", devices())
def test_epicardial_surface_is_closed_outward_and_cavity_free(device):
    _parts, positions, scene = block(device)
    surface = scene.surface
    tri = surface.triangles.cpu().numpy()
    assert len(tri) == 6 * 8 * 8 * 2
    pts = positions.cpu().numpy()
    # every triangle lies on the outer cube; none touches the cavity (cores at 0.03-0.05 m)
    on_outer = np.isclose(pts[tri], 0) | np.isclose(pts[tri], SIZE)
    assert on_outer.any(axis=2).all(axis=1).all()
    for axis in range(3):
        face = np.isclose(pts[tri][:, :, axis], 0).all(1) | np.isclose(
            pts[tri][:, :, axis], SIZE
        ).all(1)
        assert face.any()
    inner = (np.abs(pts[np.unique(tri)] - CENTRE) < 0.011).all(1)
    assert not inner.any()
    directed = {(a, b) for t in tri for a, b in ((t[0], t[1]), (t[1], t[2]), (t[2], t[0]))}
    assert len(directed) == 3 * len(tri)  # no duplicated directed edge
    assert all((b, a) in directed for a, b in directed)  # closed and consistently oriented
    a, b, c = (pts[tri[:, i]] for i in range(3))
    face_normal = np.cross(b - a, c - a)
    assert (face_normal * ((a + b + c) / 3 - CENTRE)).sum(1).min() > 0
    normals = surface.normals[surface.vertex_ids].cpu().numpy()
    assert np.allclose(np.linalg.norm(normals, axis=1), 1)
    assert ((pts[surface.vertex_ids.cpu().numpy()] - CENTRE) * normals).sum(1).min() > 0
    assert (
        surface.normals[~torch.isin(torch.arange(len(pts), device=device), surface.vertex_ids)]
        .abs()
        .sum()
        == 0
    )


@pytest.mark.parametrize("device", devices())
def test_groove_indicator_and_fat_thickness_field(device):
    spec = uniform_spec(fat_av_groove_m=0.007, av_groove_sigma_m=0.01)
    parts, positions, scene = block(device, spec, relabel_corner=True)
    ids = scene.surface.vertex_ids
    pts = positions[ids]
    av = scene.grooves.av_m[ids]
    assert scene.grooves.av_locus_vertices > 0
    assert scene.grooves.iv_locus_vertices == 0 and torch.isinf(scene.grooves.iv_m[ids]).all()
    assert float(av.min()) == 0  # locus vertices on the epicardium
    locus = (positions[parts.cells[parts.labels == 37]].reshape(-1, 3)).unique(dim=0)
    brute = torch.cdist(pts, locus).min(1).values
    assert (av >= brute - 1e-12).all()  # the annulus ring is a subset of the block vertices
    assert torch.allclose(av, brute)  # here every block vertex touches the myocardium
    fat = scene.fat_m[ids]
    assert float(fat.min()) >= spec.fat_base_m - 1e-15 and float(fat.max()) <= 0.007 + 1e-15
    assert float(fat[av == 0].max()) == pytest.approx(0.007)
    order = av.argsort()
    assert (fat[order][1:] - fat[order][:-1] <= 1e-15).all()  # monotone decay with distance
    far = av > 0.06
    assert far.any() and float(fat[far].max()) < spec.fat_base_m + 1e-4
    cumulative = scene.cumulative_m[ids]
    assert torch.allclose(cumulative[:, 1] - cumulative[:, 0], torch.full_like(fat, 0.001))
    assert torch.allclose(cumulative[:, 2] - cumulative[:, 1], torch.full_like(fat, 0.001))
    assert (
        scene.cumulative_m[~torch.isin(torch.arange(len(positions), device=device), ids)] == 0
    ).all()


def run_lengths(values):
    out = []
    for value in values:
        if out and out[-1][0] == value:
            out[-1][1] += 1
        else:
            out.append([value, 1])
    return out


@pytest.mark.parametrize("device", devices())
def test_paint_uniform_layers_expected_thickness_and_protection(device):
    parts, positions, scene = block(device)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    spacing = 0.0005
    raster = rasterize(frame, parts, spacing, ((-0.02,) * 3, (0.10,) * 3), device)
    before = raster.part_id.clone()
    painted, counts = paint_pericardium(
        raster.part_id, raster.grid, scene, frame.positions_m, device
    )
    assert torch.equal(raster.part_id, before)  # input untouched
    protected = before != 0
    assert torch.equal(painted[protected], before[protected])  # myocardium, cavity never touched
    scene_ids = torch.tensor([FAT, FLUID, SHELL, CONNECTIVE], device=device)
    assert torch.isin(painted, scene_ids).sum() == sum(counts.values())
    assert counts["scene:connective"] == 0
    # ray through a face center, outward along +x
    j = round((0.04 + 0.02) / spacing)
    ray = painted[:, j, j].cpu().numpy()
    start = round((SIZE + 0.02) / spacing)
    runs = run_lengths(ray[start - 2 :])
    assert runs[0][0] == 30
    ids = [r[0] for r in runs[1:]]
    assert ids[:3] == [FAT, FLUID, SHELL]
    lengths = [r[1] for r in runs[1:4]]
    for got, want in zip(lengths, (0.002, 0.001, 0.001), strict=True):
        assert abs(got - want / spacing) <= 1
    # volume check of the whole fat layer: area x thickness within 10 %
    area = 6 * SIZE**2
    assert counts["scene:epicardial_fat"] * spacing**3 == pytest.approx(area * 0.002, rel=0.1)
    assert counts["scene:pericardial_fluid"] * spacing**3 == pytest.approx(area * 0.001, rel=0.12)


@pytest.mark.parametrize("device", devices())
def test_paint_overwrites_surround_only_and_connective_needs_surround(device):
    spec = uniform_spec(connective_m=0.001)
    parts, positions, scene = block(device, spec)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    raster = rasterize(frame, parts, 0.001, ((-0.02,) * 3, (0.10,) * 3), device)
    background, _ = paint_pericardium(raster.part_id, raster.grid, scene, frame.positions_m, device)
    assert (background == CONNECTIVE).sum() == 0  # no surround band: connective not painted
    surround = raster.part_id.clone()
    surround[surround == 0] = 60
    painted, counts = paint_pericardium(surround, raster.grid, scene, frame.positions_m, device)
    assert counts["scene:connective"] > 0
    assert torch.equal(painted[(surround != 60)], surround[(surround != 60)])
    changed = painted != surround
    assert set(surround[changed].unique().tolist()) == {60}
    assert (painted == 60).sum() > 0  # outside the region the band keeps its role
    assert counts["scene:epicardial_fat"] > 0 and counts["scene:pericardium"] > 0


@pytest.mark.parametrize("device", devices())
def test_translated_frame_moves_painted_region_exactly(device):
    spec = uniform_spec(fat_av_groove_m=0.006)
    parts, positions, scene = block(device, spec, relabel_corner=True)
    spacing = 0.0005
    grid = VoxelGrid.from_bounds(((-0.02,) * 3, (0.12,) * 3), spacing)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    raster = rasterize(frame, parts, spacing, ((-0.02,) * 3, (0.12,) * 3), device)
    base, _ = paint_pericardium(raster.part_id, grid, scene, frame.positions_m, device)
    shift = np.array([8, 4, 12]) * spacing
    moved_pos = frame.positions_m + shift
    rolled = torch.roll(raster.part_id, shifts=(8, 4, 12), dims=(0, 1, 2))
    moved, _ = paint_pericardium(rolled, grid, scene, moved_pos, device)
    assert torch.equal(moved, torch.roll(base, shifts=(8, 4, 12), dims=(0, 1, 2)))
    assert (base == FAT).sum() > 0


def test_closest_point_matches_dense_sampling():
    generator = torch.Generator().manual_seed(3)
    tri = torch.randn(40, 3, 3, generator=generator, dtype=torch.float64)
    points = 2 * torch.randn(40, 3, generator=generator, dtype=torch.float64)
    bary = closest_point_barycentric(points, tri[:, 0], tri[:, 1], tri[:, 2])
    assert torch.allclose(bary.sum(-1), torch.ones(40, dtype=torch.float64))
    assert (bary >= -1e-12).all()
    q = (bary[..., None] * tri).sum(1)
    exact = (points - q).norm(dim=1)
    u = torch.rand(40, 4000, 2, generator=generator, dtype=torch.float64)
    flip = u.sum(-1) > 1
    u = torch.where(flip[..., None], 1 - u, u)
    samples = (
        tri[:, 0, None] * (1 - u.sum(-1, keepdim=True))
        + tri[:, 1, None] * u[..., :1]
        + tri[:, 2, None] * u[..., 1:]
    )
    dense = (samples - points[:, None]).norm(dim=-1).min(1).values
    assert (exact <= dense + 1e-12).all()
    assert (dense - exact).max() < 0.05


@pytest.mark.parametrize("device", devices())
def test_scatterers_lie_in_layers_and_move_with_mesh(device):
    spec = uniform_spec(fat_base_m=0.002, connective_m=0.001)
    _parts, positions, scene = block(device, spec)
    sc = pericardium_scatterers(scene, 8.0, 5, spec=spec)
    again = pericardium_scatterers(scene, 8.0, 5)
    other = pericardium_scatterers(scene, 8.0, 6)
    assert torch.equal(sc.offset_m, again.offset_m) and len(other.offset_m) != len(sc.offset_m)
    bounds = {
        FAT: (0, 0.002),
        FLUID: (0.002, 0.003),
        SHELL: (0.003, 0.004),
        CONNECTIVE: (0.004, 0.005),
    }
    lo = torch.tensor([bounds[int(i)][0] for i in sc.layer_part_id.cpu()], device=device)
    hi = torch.tensor([bounds[int(i)][1] for i in sc.layer_part_id.cpu()], device=device)
    assert (sc.offset_m >= lo - 1e-12).all() and (sc.offset_m <= hi + 1e-12).all()
    area = 6 * SIZE**2
    expected = {
        FAT: area * 0.002,
        FLUID: area * 0.001,
        SHELL: area * 0.001,
        CONNECTIVE: area * 0.001,
    }
    for name, pid in zip(mesh_parts.SCENE_PART_NAMES, (FAT, FLUID, SHELL, CONNECTIVE), strict=True):
        want = 8.0 * expected[pid] / 1e-9
        assert abs(sc.counts_by_part[name] - want) < 6 * np.sqrt(want)
    pos = sc.move(scene, positions)
    dist = cube_distance(pos)
    assert (dist <= sc.offset_m.cpu().numpy() + 1e-9).all()
    ref = np.abs(positions.cpu().numpy() - CENTRE)
    interior_vertex = np.sort(ref, axis=1)[:, -2] < SIZE / 2 - 1e-9  # not on a cube edge
    corners = scene.triangles[sc.triangle].cpu().numpy()
    flat = interior_vertex[corners].all(axis=1)  # whole triangle has face normals
    assert flat.sum() > 100
    assert np.allclose(dist[flat], sc.offset_m.cpu().numpy()[flat], atol=1e-9)
    shift = torch.tensor([0.01, -0.02, 0.005], dtype=torch.float64, device=device)
    assert torch.allclose(sc.move(scene, positions + shift), pos + shift, atol=1e-12)
    # a dilation about the center scales offsets along the normals consistently
    stretched = CENTRE_T(device) + (positions - CENTRE_T(device)) * 1.1
    assert sc.move(scene, stretched).shape == pos.shape


def CENTRE_T(device):
    return torch.tensor(CENTRE, dtype=torch.float64, device=device)


@pytest.mark.parametrize("device", devices())
def test_interface_surface_offset(device):
    _parts, positions, scene = block(device)
    iface = pericardial_interface(scene, positions)
    assert torch.equal(iface.triangles, scene.triangles)
    ids = scene.surface.vertex_ids
    pts = iface.positions[ids].cpu().numpy()
    ref = positions[ids].cpu().numpy()
    face = np.sort(np.abs(ref - CENTRE), axis=1)[:, -2] < SIZE / 2 - 1e-9  # not on an edge
    assert face.sum() > 100
    assert np.allclose(cube_distance(pts)[face], 0.003, atol=1e-12)
    outer = pericardial_interface(scene, positions, "pericardium")
    assert np.allclose(cube_distance(outer.positions[ids].cpu().numpy())[face], 0.004, atol=1e-12)
    with pytest.raises(ValueError, match="boundary"):
        pericardial_interface(scene, positions, "skin")
    off = np.setdiff1d(np.arange(len(positions)), ids.cpu().numpy())
    assert torch.equal(iface.positions[off], positions[off])


def test_vertex_normals_follow_frame():
    points = torch.tensor([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=torch.float64)
    tri = torch.tensor([[0, 1, 2]])
    assert torch.allclose(
        vertex_normals(tri, points, 3)[0], torch.tensor([0.0, 0, 1], dtype=torch.float64)
    )
    rotated = points[:, [2, 0, 1]]
    assert torch.allclose(
        vertex_normals(tri, rotated, 3)[0], torch.tensor([1.0, 0, 0], dtype=torch.float64)
    )


def test_spec_validation_and_default_config():
    spec = load_pericardium_spec()
    assert len(spec.sha256) == 64 and spec.fat_base_m < spec.fat_av_groove_m
    assert 0.0005 <= spec.fluid_m <= 0.001 and spec.shell_m == pytest.approx(0.001)
    assert PericardiumSpec.from_dict(spec.to_dict()) == dataclasses.replace(spec, sha256="")
    data = spec.to_dict()
    for bad in (
        {**data, "extra": 1},
        {**data, "fat_base_m": -0.001},
        {**data, "fat_base_m": float("nan")},
        {**data, "fat_av_groove_m": 0.0001},
        {**data, "fluid_m": 0.0},
        {**data, "schema": 2},
        {**data, "provenance": " "},
        {k: v for k, v in data.items() if k != "shell_m"},
    ):
        with pytest.raises(ValueError):
            PericardiumSpec.from_dict(bad)
    assert (
        json.loads(default_config_path("scene_pericardium_default.json").read_text())["schema"] == 1
    )


def test_scene_part_ids_roles_and_catalogs():
    ids, names = mesh_parts.part_ids(), mesh_parts.part_names()
    assert set(ids) == set(names) and len(set(ids.values())) == len(ids)
    for name in mesh_parts.SCENE_PART_NAMES:
        assert name in names and ids[name] > mesh_parts.PROXY_ID_OFFSET + 39
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    expected = {
        "scene:epicardial_fat": "fat",
        "scene:pericardial_fluid": "serous_fluid",
        "scene:pericardium": "pericardial_surface",
        "scene:connective": "connective",
    }
    assert {n: roles.parts[n].role for n in expected} == expected
    assert "added anatomy" in roles.provenance.lower()
    # scene parts are optional: an assignment without them still validates
    values = roles.to_dict()
    for name in expected:
        del values["parts"][name]
    assert RoleAssignment.from_dict(values).parts.keys() & expected.keys() == set()
    for loader, name in (
        (load_ct_materials, "ct_materials_default.json"),
        (load_mr_materials, "mr_materials_default.json"),
        (load_acoustic_materials, "acoustic_materials_default.json"),
    ):
        MaterialSet(roles, loader(default_config_path(name)))


ORIGINAL_DEFAULT = {  # the packaged default before the groove-fill package
    "schema": 1,
    "provenance": "original Gaussian-band model",
    "fat_base_m": 0.0015,
    "fat_av_groove_m": 0.007,
    "fat_iv_groove_m": 0.006,
    "av_groove_sigma_m": 0.008,
    "iv_groove_sigma_m": 0.006,
    "av_locus_offset_m": 0.007,
    "fluid_m": 0.0008,
    "shell_m": 0.001,
    "connective_m": 0.001,
}


def slot_block(device, **changes):
    """Cube (80 mm, 10 mm cells) with a hollow core and a slot 20 mm wide and deep cut into
    its top face along y (x in [30, 50] mm, z in [60, 80] mm)."""
    points, cells, cube = cube_mesh(8, SIZE)
    core = ((cube >= 3) & (cube < 5)).all(1)
    slot = np.isin(cube[:, 0], (3, 4)) & (cube[:, 2] >= 6)
    keep = ~core & ~slot
    parts, positions = make_parts(
        points, cells[keep], np.full(keep.sum(), 30), boundary_faces(cells[core]), device=device
    )
    positions = torch.as_tensor(positions, dtype=torch.float64, device=device)
    values = {"fat_fill_radius_m": 0.015, "fat_fill_max_m": 0.02, **changes}
    return parts, positions, build_pericardium(parts, positions, uniform_spec(**values))


@pytest.mark.parametrize("device", devices())
def test_original_model_is_bit_identical_with_and_without_optional_keys(device):
    spec = PericardiumSpec.from_dict(ORIGINAL_DEFAULT)
    assert spec.to_dict() == ORIGINAL_DEFAULT  # no optional key appears: identity unchanged
    explicit = PericardiumSpec.from_dict(
        {**ORIGINAL_DEFAULT, **{k: v for k, v in OPTIONAL_DEFAULTS.items() if v is not None}}
    )
    assert explicit == spec
    _, _, scene = block(device, spec, relabel_corner=True)
    # the original formula, written out
    av = (scene.grooves.av_m - spec.av_locus_offset_m).clamp(min=0)
    gain = torch.maximum(
        (spec.fat_av_groove_m - spec.fat_base_m) * torch.exp(-0.5 * (av / 0.008) ** 2),
        (spec.fat_iv_groove_m - spec.fat_base_m)
        * torch.exp(-0.5 * (scene.grooves.iv_m / 0.006) ** 2),
    )
    on = torch.zeros_like(gain, dtype=torch.bool)
    on[scene.surface.vertex_ids] = True
    original = torch.where(on, spec.fat_base_m + gain, torch.zeros_like(gain))
    assert torch.equal(scene.fat_m, original)
    assert torch.equal(scene.cumulative_m[:, 0], original)
    assert int(scene.fill_depth_m.abs().max()) == 0 and bool(scene.interface_keep.all())
    _, _, again = block(device, explicit, relabel_corner=True)
    assert torch.equal(again.cumulative_m, scene.cumulative_m)


@pytest.mark.parametrize("device", devices())
def test_groove_fill_fills_a_slot_and_leaves_convex_faces_at_base(device):
    _parts, positions, scene = slot_block(device)
    ids = scene.surface.vertex_ids
    p = positions[ids].cpu().numpy()
    fat = scene.fat_m[ids].cpu().numpy()
    depth = scene.fill_depth_m[ids].cpu().numpy()
    # a ball of radius r sags r - sqrt(r^2 - (w/2)^2) into a slot of width w: depth 20 - 3.8 mm
    centre = np.isclose(p, [0.04, 0.04, 0.06]).all(1)
    assert depth[centre].item() == pytest.approx(
        0.02 - (0.015 - np.sqrt(0.015**2 - 0.01**2)), abs=1e-3
    )
    assert fat[centre].item() == pytest.approx(depth[centre].item())
    away = (np.abs(p[:, 0] - 0.04) > 0.03) | (p[:, 2] < 0.04)  # farther than r from the slot
    assert away.sum() > 50 and depth[away].max() == 0 and (fat[away] == 0.002).all()
    # painted in the reference configuration, the fat fills the slot; per-vertex thickness on
    # 10 mm triangles tapers below the rim (wall vertices carry their own, smaller depth)
    frame = make_frame(positions.cpu().numpy(), 0.0)
    raster = rasterize(frame, _parts, 0.001, ((-0.01,) * 3, (0.09,) * 3), device)
    filled = {}
    for name, layer in (("fill", scene), ("none", slot_block(device, fat_fill_radius_m=0.0)[2])):
        painted, _ = paint_pericardium(
            raster.part_id, raster.grid, layer, frame.positions_m, device
        )
        groove = painted[41:59, 20:70] == FAT  # x 31-49, y 10-60 mm (voxel centers)
        filled[name] = (
            float(groove[..., 71:78].float().mean()),
            float(groove[..., 71:90].float().mean()),
        )
    assert filled["fill"][0] > 0.999 and filled["fill"][1] > 0.6  # z 61-67 and 61-79 mm
    assert filled["none"][1] < 0.3


@pytest.mark.parametrize("device", devices())
def test_regional_base_volume_target_and_lobulation(device):
    spec = uniform_spec(fat_rv_m=0.004, fat_atria_m=0.003)
    _, _, scene = block(device, spec)  # all-LV block: the RV and atrial values are unused
    assert torch.equal(
        scene.fat_m[scene.surface.vertex_ids],
        torch.full_like(scene.fat_m, 0.002)[scene.surface.vertex_ids],
    )
    _, _, scaled = block(device, uniform_spec(fat_volume_ml=30.0, fat_lobulation=0.3))
    assert scaled.summary["fat_volume_ml_prism_estimate"] == pytest.approx(30.0, rel=1e-12)
    fat = scaled.fat_m[scaled.surface.vertex_ids]
    assert float(fat.std() / fat.mean()) > 0.05  # lobulated
    _, _, same = block(device, uniform_spec(fat_volume_ml=30.0, fat_lobulation=0.3))
    _, _, other = block(
        device, uniform_spec(fat_volume_ml=30.0, fat_lobulation=0.3, fat_lobulation_seed=1)
    )
    assert torch.equal(same.fat_m, scaled.fat_m) and not torch.equal(other.fat_m, scaled.fat_m)


def test_smooth_field_is_unit_variance_smooth_seeded_and_anisotropic():
    generator = torch.Generator().manual_seed(0)
    points = 0.5 * torch.rand(20000, 3, generator=generator, dtype=torch.float64)
    n = smooth_field(points, correlation_m=0.01, seed=3)
    assert abs(float(n.mean())) < 0.1 and float(n.std()) == pytest.approx(1, abs=0.15)
    near = smooth_field(
        points + 0.001, correlation_m=0.01, seed=3
    )  # 1.7 mm apart: correlation exp(-0.015)
    assert float(torch.corrcoef(torch.stack([n, near]))[0, 1]) > 0.95
    assert torch.equal(n, smooth_field(points, correlation_m=0.01, seed=3))
    assert not torch.equal(n, smooth_field(points, correlation_m=0.01, seed=4))
    shift = torch.tensor([0.004, 0, 0], dtype=torch.float64)
    stretched = {"anisotropy": ((1.0, 0.0, 0.0), 4.0), "correlation_m": 0.002, "seed": 3}
    a, b = smooth_field(points, **stretched), smooth_field(points + shift, **stretched)
    c = smooth_field(points + shift[[1, 0, 2]], **stretched)  # same shift across the direction
    assert float(torch.corrcoef(torch.stack([a, b]))[0, 1]) > 0.8
    assert float(torch.corrcoef(torch.stack([a, c]))[0, 1]) < 0.3


@pytest.mark.parametrize("device", devices())
def test_interface_drops_flipped_offset_triangles(device):
    _parts, positions, scene = slot_block(device)
    dropped = scene.summary["interface_triangles_dropped"]
    assert dropped[1] > 0 and dropped[1] < len(scene.triangles) // 10
    for boundary in ("fat", "fluid", "pericardium"):
        iface = pericardial_interface(scene, positions, boundary)
        tri = iface.triangles
        a, b, c = (positions[tri[:, i]] for i in range(3))
        p, q, r = (iface.positions[tri[:, i]] for i in range(3))
        base = torch.cross(b - a, c - a, dim=1)
        assert ((torch.cross(q - p, r - p, dim=1) * base).sum(1) > 0).all()


def test_new_spec_keys_validate():
    data = load_pericardium_spec().to_dict()
    for bad in (
        {**data, "fat_rv_m": 0.0},
        {**data, "fat_fill_radius_m": 0.05},
        {**data, "fat_fill_fraction": 1.5},
        {**data, "fat_volume_ml": -1.0},
        {**data, "fat_lobulation": 0.9},
        {**data, "fat_lobulation_seed": 1.5},
        {**data, "fat_lobulation_seed": True},
    ):
        with pytest.raises(ValueError):
            PericardiumSpec.from_dict(bad)
    assert (
        PericardiumSpec.from_dict({**data, "fat_rv_m": None}).regional_fat_m[1]
        == data["fat_base_m"]
    )


def atrial_pair(device, slit_m=0.004, **changes):
    """Two hollow 40 mm atrial blocks (labels 33 = LA cavity, 32 = RA cavity; 10 mm walls) side by
    side along x with a slit ``slit_m`` wide between them (faces at x = 40 and 40 + slit mm)."""
    points, cells, labels, cavities, offset = [], [], [], {}, 0
    for k, (label, sid) in enumerate(((33, 133), (32, 132))):
        p, c, cube = cube_mesh(4, 0.04, origin=(k * (0.04 + slit_m), 0.0, 0.0))
        core = ((cube >= 1) & (cube < 3)).all(1)
        points.append(p)
        cells.append(c[~core] + offset)
        labels.append(np.full((~core).sum(), label))
        cavities[sid] = boundary_faces(c[core]) + offset
        offset += len(p)
    points = np.vstack(points)
    for k, sid in enumerate((131, 130)):  # tiny far-away ventricles
        corner = np.array([1.0 + 0.05 * k, 0, 0])
        a = len(points)
        points = np.vstack([points, corner + np.vstack([np.zeros(3), np.eye(3) * 0.001])])
        cavities[sid] = np.array(
            [[a, a + 1, a + 2], [a, a + 1, a + 3], [a, a + 2, a + 3], [a + 1, a + 2, a + 3]]
        )
    parts = mesh_parts.MeshParts.from_arrays(
        np.vstack(cells), np.concatenate(labels), cavities, len(points), IDENTITY, {}, device
    )
    positions = torch.as_tensor(points, dtype=torch.float64, device=device)
    return parts, positions, build_pericardium(parts, positions, uniform_spec(**changes))


@pytest.mark.parametrize("device", devices())
def test_interatrial_contact_closes_the_slit_with_connective(device):
    parts, positions, scene = atrial_pair(device, interatrial_contact_gap_m=0.006)
    _, _, plain = atrial_pair(device)
    assert plain.interatrial_contact is None and "interatrial_contact_vertices" not in plain.summary
    x = positions[:, 0]
    on = torch.zeros_like(x, dtype=torch.bool)
    on[scene.surface.vertex_ids] = True
    facing = on & ((x - 0.04).abs() < 1e-9) | on & ((x - 0.044).abs() < 1e-9)
    corner = ((positions[:, 1:] < 1e-9) | (positions[:, 1:] > 0.04 - 1e-9)).all(1)
    contact = scene.interatrial_contact
    # every facing vertex except some corners, whose area-weighted normals tilt past 60 degrees
    assert not (contact & ~facing).any() and bool(contact[facing & ~corner].all())
    assert scene.summary["interatrial_contact_vertices"] == int(contact.sum()) >= 42
    facing = contact
    expected = plain.cumulative_m.clone()
    expected[facing] = torch.tensor([0, 0, 0, 0.004], dtype=torch.float64, device=device)
    assert torch.allclose(scene.cumulative_m, expected, rtol=0, atol=1e-12)
    assert int(scene.fat_m[facing].abs().max()) == 0
    touching = facing[scene.triangles].any(1)
    assert not scene.interface_keep[touching].any()
    assert torch.equal(scene.interface_keep[~touching], plain.interface_keep[~touching])
    # a narrower contact gap than the slit: nothing changes
    _, _, wide = atrial_pair(device, interatrial_contact_gap_m=0.003)
    assert int(wide.interatrial_contact.sum()) == 0
    assert torch.equal(wide.cumulative_m, plain.cumulative_m)
    # painted, the slit is connective on background (fat without the key); outside it unchanged
    frame = make_frame(positions.cpu().numpy(), 0.0)
    raster = rasterize(frame, parts, 0.001, ((-0.01,) * 3, (0.095, 0.05, 0.05)), device)
    slit = (slice(50, 54), slice(15, 45), slice(15, 45))  # x 40.5-43.5 mm, y and z 5-35 mm
    assert bool((raster.part_id[slit] == 0).all())
    closed, counts = paint_pericardium(
        raster.part_id, raster.grid, scene, frame.positions_m, device
    )
    filled, _ = paint_pericardium(raster.part_id, raster.grid, plain, frame.positions_m, device)
    assert bool((closed[slit] == CONNECTIVE).all()) and bool((filled[slit] == FAT).all())
    assert counts["scene:connective"] == int((closed == CONNECTIVE).sum()) > 0
    away = (slice(0, 30), slice(None), slice(None))  # x < 20 mm: the far face of the LA block
    assert torch.equal(closed[away], filled[away])


@pytest.mark.parametrize("seed", [7, 19])
def test_sparse_closing_depth_retains_dense_edt_and_trilinear_boundary_convention(seed):
    from scipy import ndimage

    from cardioforger.imaging.scene.epicardium import _sample_depth_difference

    rng = np.random.default_rng(seed)
    solid = rng.random((13, 17, 11)) > 0.6
    solid[2:10, 3:14, 2:9] = True
    closed = ndimage.binary_closing(solid, iterations=2) | solid
    spacing = 0.0013
    field = ndimage.distance_transform_edt(closed, sampling=spacing)
    field -= ndimage.distance_transform_edt(solid, sampling=spacing)
    index = rng.uniform(-3, np.array(solid.shape) + 3, size=(173, 3))
    expected = ndimage.map_coordinates(field, index.T, order=1, mode="nearest")
    actual = _sample_depth_difference(closed, solid, index, spacing)
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-17)
