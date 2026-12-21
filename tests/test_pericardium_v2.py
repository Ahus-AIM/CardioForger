"""Pericardium composition v2: regional fat, pericoronary fat without a sleeve, open ostia.

The default recipe, its envelope construction and its scene layers are pinned unchanged; the v2
recipe is selected only by its own file.
"""

import hashlib
import json
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.anatomy import coronary_v2 as C
from cardioforger.anatomy import pericardium_v2 as V
from cardioforger.anatomy.vascular import Junction, Segment, VascularNetwork

DEFAULT_RECIPE_SHA256 = "524ef24df8a8f8d6d4a1c238d31682968ff971b689fd26ab67175e9628254187"
DEFAULT_FAT_PRIOR_SHA256 = "7d7fa9db3b44604f1645dd324f4f7bba89b439a5bbcef38f9cce558a280cd6e3"
# Frozen output of the default construction on the synthetic heart below (SciPy EDT, FP32 levels).
DEFAULT_REFERENCE_HASHES = {
    "labels": "995e006d8ff15dcd89a6cf995ca815f9374e931c985f67dfcc7b60bf006199c2",
    "level": "b0836e45bb5a77a450100e38da704fe2b41ea6d87219233353e777c10c2648e8",
    "fluid_weight": "a54449af2b16f4aae69a48b786592121bd58ff9e9d3576e6ce3c39618e360afc",
}

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")


def sha(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


# ---------------------------------------------------------------- the old recipe is unchanged


def test_v2_recipe_is_separate_and_validated(tmp_path):
    recipe = V.load_recipe()
    assert recipe.data["policy"] == V.POLICY and recipe.sha256 != DEFAULT_RECIPE_SHA256
    assert set(recipe.regions_mm) == set(V.REGIONS)
    bad = json.loads(V.DEFAULT_RECIPE.read_text())
    bad["policy"] = "normal-envelope-v1"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(bad))
    with pytest.raises(ValueError, match="pericardium-composition-v2"):
        V.load_recipe(path)
    # Area scaling: the fluid prior follows the area, thickness targets stay in millimetres.
    spec = recipe.reference_spec(0.81)
    assert spec.fluid_volume_ml == pytest.approx(0.81 * recipe.data["envelope"]["fluid_volume_ml"])
    # the fat volume is an explicit input: the default is used as is, never scaled by the area
    assert recipe.default_fat_volume_ml == 66.0 and recipe.fat_volume_tolerance == 0.02
    assert recipe.regions_mm == V.load_recipe().regions_mm


# ---------------------------------------------------------------- regional thickness ordering


def synthetic_heart():
    """Cavity clusters along +z (LV, LA below it), the RV towards +x, and epicardial vertices."""
    nodes, cav, labels = [], {}, {}

    def add(name, positions):
        start = len(nodes)
        nodes.extend(positions)
        cav[name] = torch.arange(start, start + len(positions) - len(positions) % 3).reshape(-1, 3)
        labels[name] = list(range(start, start + len(positions)))

    z = np.linspace(0.005, 0.10, 24)
    add("LV", [(0.0, 0.0, v) for v in z])
    add("LA", [(0.0, 0.0, v) for v in np.linspace(-0.03, -0.01, 12)])
    add("RV", [(0.04, 0.0, v) for v in np.linspace(0.02, 0.07, 12)])
    add("RA", [(0.04, 0.0, v) for v in np.linspace(-0.03, -0.01, 12)])
    spots = {
        "lateral": ((-0.04, 0.0, 0.045), 0, np.inf, np.inf),
        "apex": ((-0.01, 0.0, 0.098), 0, np.inf, np.inf),
        "rv": ((0.065, 0.0, 0.045), 1, np.inf, np.inf),
        "atria": ((0.0, -0.04, -0.03), -1, np.inf, np.inf),
        "av": ((-0.04, 0.0, 0.0), 0, 0.007, np.inf),
        "iv": ((0.02, 0.04, 0.045), 0, np.inf, 0.0),
    }
    base = len(nodes)
    ids = {}
    side = torch.full((len(nodes) + len(spots),), -1, dtype=torch.int8)
    av = torch.full((len(side),), float("inf"), dtype=torch.float64)
    iv = av.clone()
    for k, (name, (x, s, a, i)) in enumerate(spots.items()):
        nodes.append(x)
        ids[name] = base + k
        side[base + k], av[base + k], iv[base + k] = s, a, i
    points = torch.tensor(np.array(nodes), dtype=torch.float64)
    parts = SimpleNamespace(cavity_triangles=cav)
    surface = SimpleNamespace(vertex_ids=torch.tensor(sorted(ids.values())))
    grooves = SimpleNamespace(side=side, av_m=av, iv_m=iv)
    return parts, surface, grooves, points, ids


def test_regional_thickness_follows_the_data_ordering():
    recipe = V.load_recipe()
    parts, surface, grooves, points, ids = synthetic_heart()
    thickness, *_ = V.vertex_thickness_mm(parts, surface, grooves, points, recipe)
    at = {name: float(thickness[list(surface.vertex_ids).index(i)]) for name, i in ids.items()}
    # grooves and RV free wall thick, apex intermediate, atria thin, LV lateral wall thinnest
    # every region takes its own nominal (relative) value: the region assignment is the data
    # pattern, whatever the absolute scale the volume target later gives it
    nominal = recipe.regions_mm
    assert at["atria"] == pytest.approx(nominal["atria"], rel=0.02)
    assert at["lateral"] == pytest.approx(nominal["lv_lateral"], rel=0.05)
    assert at["rv"] == pytest.approx(nominal["rv_free_wall"], rel=0.1)
    assert at["apex"] == pytest.approx(nominal["lv_apex"], rel=0.1)
    assert at["av"] == pytest.approx(nominal["av_groove"], rel=0.1)
    ordering = sorted(set(nominal.values()))
    assert len(set(round(v, 1) for v in at.values())) >= 5 and ordering


def test_thickness_varies_smoothly_between_lateral_wall_and_rv():
    recipe = V.load_recipe()
    parts, surface, grooves, points, _ = synthetic_heart()
    # A walk around the LV at mid height: lateral (cosine 1) to the septal side (cosine -1).
    n = len(points)
    walk = [(-0.04 * np.cos(t), 0.04 * np.sin(t), 0.045) for t in np.linspace(0, np.pi, 40)]
    points = torch.cat([points, torch.tensor(np.array(walk))])
    side = torch.cat([torch.zeros(len(walk), dtype=torch.int8), torch.zeros(0, dtype=torch.int8)])
    inf = torch.full((len(walk),), float("inf"), dtype=torch.float64)
    grooves = SimpleNamespace(
        side=torch.cat([grooves.side, side]),
        av_m=torch.cat([grooves.av_m, inf]),
        iv_m=torch.cat([grooves.iv_m, inf]),
    )
    surface = SimpleNamespace(vertex_ids=torch.arange(n, n + len(walk)))
    thickness, *_ = V.vertex_thickness_mm(parts, surface, grooves, points, recipe)
    assert float(thickness.diff().abs().max()) < 0.2 * float(recipe.regions_mm["lv_anteroinferior"])
    assert float(thickness[0]) == pytest.approx(recipe.regions_mm["lv_lateral"], rel=0.05)


# ---------------------------------------------------------------- GPU fields against SciPy


@cuda
def test_gpu_distance_and_filter_match_the_cpu_construction():
    from scipy import ndimage

    rng = np.random.default_rng(3)
    mask = np.zeros((30, 32, 28), bool)
    mask[3:-3, 3:-3, 3:-3] = ndimage.binary_dilation(rng.random((24, 26, 22)) > 0.995, iterations=4)
    spacing = 0.8
    cpu = (
        ndimage.distance_transform_edt(~mask, sampling=spacing)
        - ndimage.distance_transform_edt(mask, sampling=spacing)
    ).astype(np.float32)
    gpu = V.signed_distance(mask, spacing).get()
    assert float(np.abs(cpu - gpu).max()) < 1e-5
    field = rng.random((30, 32, 28)).astype(np.float32)
    import cupy

    smooth = V.gaussian_filter(cupy.asarray(field), 1.3).get()
    reference = ndimage.gaussian_filter(field, 1.3, mode="nearest", truncate=4.0)
    assert float(np.abs(smooth - reference).max()) < 2e-5
    filled = V.fill_holes(mask).get()
    assert np.array_equal(filled, ndimage.binary_fill_holes(mask))


def sphere_problem(shape=(64, 64, 64), radius=14.0):
    index = np.indices(shape).astype(float)
    centre = (np.array(shape) - 1) / 2
    r = np.sqrt(((index - centre[:, None, None, None]) ** 2).sum(0))
    background = np.full(shape, 63, np.uint16)
    background[r <= radius] = 1030
    direction = np.array([(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1)])
    direction = direction[np.abs(direction).sum(1) > 0] / np.linalg.norm(
        direction[np.abs(direction).sum(1) > 0], axis=1, keepdims=True
    )
    rng = np.random.default_rng(1)
    random = rng.normal(size=(4000, 3))
    random /= np.linalg.norm(random, axis=1, keepdims=True)
    return background, centre, radius, random


def fixture_recipe(**coronary):
    data = json.loads(V.DEFAULT_RECIPE.read_text())
    data["coronary"].update(coronary)
    data["envelope"]["fluid_volume_ml"] = 0.3
    data["fluid"]["scale_with_area"] = False
    data["fat"]["envelope_closing_mm"] = 0.0  # the layered level: the closing has its own tests
    return V.Recipe(data, "synthetic")


@cuda
def test_envelope_matches_the_cpu_formula_and_is_one_connected_fat_body():
    from scipy import ndimage

    background, centre, radius, unit = sphere_problem()
    recipe = fixture_recipe()
    vertices = centre + radius * unit
    envelope, _fields, report = V.build_envelope(
        background,
        np.zeros(background.shape, bool),
        np.zeros(3, int),
        1.0,
        vertices,
        np.full(len(vertices), 3.0),
        recipe,
        fat_volume_ml=7.0,
        expand_codes=(63,),
    )
    gain = report["fat_gain"]
    # the gain is solved for the explicit volume, within the recipe tolerance
    assert abs(report["fat_volume_calibration_ml"] - 7.0) <= 0.02 * 7.0
    assert abs(report["occupied_volume_ml"][str(V.FAT)] - 7.0) <= 0.05 * 7.0
    assert 0.4 < gain < 1.0
    spec = recipe.reference_spec()
    # CPU construction of the same level: distance to the closed core minus the seeded thickness.
    core = ndimage.binary_fill_holes(background == 1030)
    distance = ndimage.distance_transform_edt(~core) - ndimage.distance_transform_edt(core)
    cell = np.rint(vertices).astype(int)
    seeds = np.zeros(core.shape, bool)
    seeds[tuple(cell.T)] = True
    thickness = ndimage.gaussian_filter(
        np.where(seeds, 3.0 * gain, 0.0)[
            tuple(
                ndimage.distance_transform_edt(~seeds, return_indices=True, return_distances=False)
            )
        ],
        recipe.fat["seed_smoothing_mm"],
        mode="nearest",
    )
    level = ndimage.gaussian_filter(distance - thickness, spec.smoothing_mm, mode="nearest")
    gradient = np.sqrt(sum(g**2 for g in np.gradient(level)))
    level = (level / np.maximum(gradient, 0.5)).astype(np.float32)
    assert float(np.abs(envelope.level_mm - level).max()) < 2e-3
    components = V.layer_components(envelope)
    assert components[str(V.FAT)]["components_6_connected"] == 1
    # film volume meets its prior within the calibration tolerance; the lung is displaced only
    # outside the heart
    assert report["occupied_volume_ml"][str(V.FLUID)] == pytest.approx(0.3, rel=0.03)
    codes = V.cell_codes(envelope).cpu().numpy()
    assert np.array_equal(codes[background == 1030], background[background == 1030])
    # order along a ray from the heart: fat, then fluid film, then sac, then lung
    ray = codes[tuple(np.rint(centre[:, None] + np.outer(unit[0], np.arange(10, 30))).astype(int))]
    sequence = [int(c) for i, c in enumerate(ray) if i == 0 or c != ray[i - 1]]
    assert sequence[0] in (1030, 2001) and sequence[-1] == 63
    assert sequence == sorted(sequence, key=[1030, 2001, 2002, 2003, 63].index)


# ---------------------------------------------------------------- coronary: lift and fat bed


def vessel_network(points, radius, name="lad"):
    ostium = Junction("left_ostium", np.array(points[0]), "ostium")
    end = Junction("lad_terminal", np.array(points[-1]), "end")
    edge = Segment(
        "lad",
        name,
        name,
        "coronary_artery",
        "left_ostium",
        "lad_terminal",
        np.array(points),
        np.linspace(radius, 0.6 * radius, len(points)),
        0.0003,
        "synthetic",
    )
    return VascularNetwork(
        {"left_ostium": ostium, "lad_terminal": end}, {"lad": edge}, {"geometry_screen": {}}
    ).validate()


class SphereHeight:
    """Signed distance (mm) to a sphere of radius ``r`` (metres) and its outward normal."""

    def __init__(self, centre, radius):
        self.centre, self.radius = np.asarray(centre), radius

    def __call__(self, points):
        d = points - self.centre
        norm = np.linalg.norm(d, axis=1)
        return (norm - self.radius) * 1e3, d / norm[:, None]


def test_lift_puts_the_vessel_in_a_fat_bed_without_kinks_and_keeps_the_ostium():
    recipe = V.load_recipe()
    centre = np.array([0.0, 0.0, 0.0])
    t = np.linspace(0, 0.9, 120)
    surface = 0.05
    points = np.c_[
        (surface + 0.0003) * np.cos(t), (surface + 0.0003) * np.sin(t), 0 * t
    ]  # on the surface
    network = vessel_network(points, 0.0018)
    context = C.Context(points, np.zeros(len(points)))  # not on LV myocardium
    lifted, summary = C.lift_network(network, SphereHeight(centre, surface), context, recipe)
    moved = lifted.segments["lad"].points_m
    height, _ = SphereHeight(centre, surface)(moved)
    radius = network.segments["lad"].radius_m * 1e3
    gap = height - radius - 0.3
    # proximal vessel: the wanted gap to the myocardium (fat toward the heart), thin tip nearer
    wanted = recipe.coronary["gap_to_myocardium_mm"]["proximal"]
    assert gap[10:40].min() > 0.75 * wanted
    assert gap[-1] < gap[20]
    np.testing.assert_allclose(moved[0], points[0], atol=1e-12)  # ostium fixed
    length_before = np.linalg.norm(np.diff(points, axis=0), axis=1).sum()
    length_after = np.linalg.norm(np.diff(moved, axis=0), axis=1).sum()
    # the path lengthens by the radius ratio of the lifted arc (about 1.12) plus the ramp from the
    # fixed ostium; a zig-zag would add far more
    assert length_after < 1.25 * length_before
    assert summary["lift_mm"]["max"] <= 3 * recipe.coronary["max_lift_mm"] + 1e-9
    second = np.linalg.norm(np.diff(moved, 2, axis=0), axis=1)
    assert second.max() < 0.002


def test_fat_margin_follows_path_calibre_and_local_tissue():
    rc = V.load_recipe().coronary
    arc = np.array([5.0, 20.0, 45.0, 90.0])
    radius = np.array([2.0, 1.6, 1.2, 1.0])
    fraction = C.fat_fraction_target(rc, arc, radius, np.zeros(4))
    assert fraction[1] > fraction[0] > fraction[3] and fraction[3] == pytest.approx(0.44, abs=0.05)
    on_lv = C.fat_fraction_target(rc, arc, radius, np.ones(4))
    assert (on_lv < fraction).all()
    thin = C.fat_fraction_target(rc, np.array([90.0]), np.array([0.3]), np.zeros(1))
    assert thin[0] == pytest.approx(rc["fat_fraction_thin"], abs=0.02)
    margin = C.margin_mm(rc, "lad", arc, radius, np.zeros(4))
    assert (margin >= rc["margin_min_mm"]).all()
    again = C.margin_mm(rc, "lad", arc, radius, np.zeros(4))
    np.testing.assert_array_equal(margin, again)  # deterministic per vessel


@cuda
def test_no_fluid_or_sac_between_a_vessel_and_its_fat():
    background, centre, radius, unit = sphere_problem()
    recipe = fixture_recipe()
    vertices = centre + radius * unit
    # a vessel 4 mm above the surface, running along a great circle, fat cuff radius 3 mm
    t = np.linspace(-0.6, 0.6, 60)
    line = centre + (radius + 3.0) * np.c_[np.cos(t), np.sin(t), 0 * t]
    envelope, _, _ = V.build_envelope(
        background,
        np.zeros(background.shape, bool),
        np.zeros(3, int),
        1.0,
        vertices,
        np.full(len(vertices), 1.5),
        recipe,
        fat_volume_ml=6.0,
        cuff=(line, np.full(len(line), 3.0)),
        expand_codes=(63,),
    )
    codes = V.cell_codes(envelope).cpu().numpy()
    grid = np.indices(codes.shape).reshape(3, -1).T
    distance = np.min(
        np.linalg.norm(grid[:, None, :] - line[None, ::4, :], axis=2), axis=1
    ).reshape(codes.shape)
    near = distance <= 2.4
    assert near.sum() > 100
    assert not np.isin(codes[near], (2002, 2003)).any()  # the fat swells over the vessel
    assert (codes[near] == 2001).mean() > 0.95
    assert V.layer_components(envelope)[str(V.FAT)]["components_6_connected"] == 1
    # The film follows the outer surface of the swollen layer: each film cell has fat within 1.5 mm.
    from scipy import ndimage

    to_fat = ndimage.distance_transform_edt(codes != 2001)
    assert to_fat[codes == 2002].max() <= 1.5 + 1e-6


# ---------------------------------------------------------------- ostium continuity


def ostial_fixture(tmp_path, monkeypatch, *, ostia):
    import torch as t

    from cardioforger.imaging.scene import coronary_tree

    reference = t.tensor([[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]], dtype=t.float64)
    points = [[0.004, 0.010, 0.010], [0.022, 0.010, 0.010]]
    nodes = {
        "left_ostium": Junction("left_ostium", np.array(points[0]), "o"),
        "end": Junction("end", np.array(points[1]), "e"),
    }
    edge = Segment(
        "left_main", "left_main", "left_main", "coronary_artery", "left_ostium", "end",
        np.array(points), np.array([0.0012, 0.0010]), 0.0003, "synthetic",
    )  # fmt: skip
    network = VascularNetwork(
        nodes, {"left_main": edge}, {"geometry_screen": {"status": "verified_limited"}}
    )
    bundle = tmp_path / "network"
    network.save(bundle)
    manifest = bundle / "vascular.json"
    spec = {
        "format": coronary_tree.FORMAT_V2 if ostia else coronary_tree.FORMAT,
        "network": str(manifest),
        "network_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
        "reference_sha256": hashlib.sha256(reference.numpy().tobytes()).hexdigest(),
        "plaque": [],
        "provenance": "synthetic",
    }
    if ostia:
        spec["ostia"] = [
            {
                "segment": "left_main",
                "points_m": [[0.001, 0.010, 0.010], [0.010, 0.010, 0.010], [0.013, 0.010, 0.010]],
                "radius_m": 0.0014,
                "wall_m": 0.0003,
                "opens": "aortic_root_wall",
                "last_root_sample": 40,
            }
        ]
    recipe = tmp_path / "recipe.json"
    recipe.write_text(json.dumps(spec))
    parts = SimpleNamespace(cells=t.zeros((0, 4), dtype=t.long), mesh_identity="x", node_count=3)
    surface = SimpleNamespace(triangles=t.tensor([[0, 1, 2]]))
    monkeypatch.setattr(coronary_tree, "epicardial_surface", lambda *_: surface)
    return coronary_tree.CoronaryTreeLayer.build(parts, reference, recipe), reference


def root_block():
    """Root lumen for x < 8 mm, a 3 mm wall, background beyond; a myocardium block aside."""
    from cardioforger.imaging.parts import part_ids
    from cardioforger.imaging.volume import VoxelGrid

    ids = part_ids()
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.0005, (60, 40, 40))
    volume = torch.zeros(grid.shape, dtype=torch.int32)
    volume[:16] = ids["lumen:LV"]
    volume[16:22] = ids["40"]
    volume[:, :8, :] = ids["31"]  # myocardium well away from the tube
    # a wall far from the ostium (distant to the root lumen): must not be opened
    return grid, volume, ids


def test_ostium_opens_the_root_wall_and_nowhere_else(tmp_path, monkeypatch):
    layer, reference = ostial_fixture(tmp_path, monkeypatch, ostia=True)
    grid, volume, ids = root_block()
    frame = SimpleNamespace(positions_m=reference)
    out, counts = layer.paint(volume.clone(), grid, frame)
    lumen = ids["scene:coronary_lumen"]
    root = ids["lumen:LV"]
    wall = ids["40"]
    painted = out == lumen
    assert painted.any() and counts["scene:coronary_lumen"] > 0
    # the lumen passes through the whole wall and touches the root lumen
    x = torch.nonzero(painted)[:, 0]
    assert int(x.min()) <= 16 and int((painted[16:22].any(dim=(1, 2))).sum()) == 6
    touching = painted[16] & (out[15] == root)
    assert bool(touching.any())
    # the wall outside the tube's reach, myocardium and the root lumen are untouched
    assert torch.equal(out[:, :8, :], volume[:, :8, :])
    assert torch.equal(out == root, volume == root)
    opened = (volume == wall) & (out != wall)
    assert int(opened.sum()) < 0.5 * int((volume == wall).sum())
    centre = torch.tensor([0.010, 0.010]) / 0.0005
    rows = torch.nonzero(opened)
    radial = ((rows[:, 1:].float() + 0.5 - centre) ** 2).sum(1).sqrt() * 0.0005
    assert float(radial.max()) < 0.0014 + 0.0003 + 1e-4


def test_without_ostia_the_root_wall_stays_closed(tmp_path, monkeypatch):
    layer, reference = ostial_fixture(tmp_path, monkeypatch, ostia=False)
    grid, volume, ids = root_block()
    out, _ = layer.paint(volume.clone(), grid, SimpleNamespace(positions_m=reference))
    painted = out == ids["scene:coronary_lumen"]
    assert not bool(painted[:22].any())  # background only beyond the wall: no contact
    assert torch.equal(out[:22], volume[:22])


def test_ostium_entry_must_open_only_the_aortic_root_wall(tmp_path, monkeypatch):
    from cardioforger.imaging.scene import coronary_tree

    _layer, reference = ostial_fixture(tmp_path, monkeypatch, ostia=True)
    recipe = json.loads(next(tmp_path.glob("recipe.json")).read_text())
    recipe["ostia"][0]["opens"] = "myocardium"
    path = tmp_path / "bad.json"
    path.write_text(json.dumps(recipe))
    parts = SimpleNamespace(
        cells=torch.zeros((0, 4), dtype=torch.long), mesh_identity="x", node_count=3
    )
    with pytest.raises(ValueError, match="aortic root wall"):
        coronary_tree.CoronaryTreeLayer.build(parts, reference, path)


# ---------------------------------------------------------------- the placed-heart entry point


def test_entry_point_signature_is_the_documented_interface():
    import inspect

    from cardioforger.anatomy import pericardium_v2_prepare as P

    parameters = inspect.signature(P.compose_placed_heart).parameters
    assert list(parameters) == [
        "heart",
        "chest",
        "template",
        "fat_volume_ml",
        "recipe",
        "device",
        "clock",
        "screen",
        "regional_fat_share",
        "sleeves",
        "sac",
    ]
    assert parameters["sac"].default is None  # a case with a fixed sac of the simulation
    assert parameters["sleeves"].default is None  # the vessels the envelope also encloses
    assert parameters["fat_volume_ml"].default is None and parameters["device"].default == "cuda:0"
    assert set(P.Composition.__dataclass_fields__) == {"envelope", "tree", "report", "fields"}
    # the file-writing wrapper only adds files around it
    assert "fat_volume_ml" in inspect.signature(P.prepare).parameters


def test_swelling_bridges_the_gap_between_a_lifted_vessel_and_the_heart():
    recipe = V.load_recipe()
    rc = recipe.coronary
    surface = 0.05
    n = 40
    t = np.linspace(0, 0.1, n)
    radius_mm = np.full(n, 1.5)
    wall_mm = np.full(n, 0.3)
    centre_height = 1.5 + 0.3 + 3.0  # lumen + wall + a 3 mm fat bed above the surface (mm)
    native = (surface + centre_height * 1e-3) * np.c_[np.cos(t), np.sin(t), 0 * t]
    context = C.Context(native, np.zeros(n))
    centres, radii = C.cuff_samples(
        native,
        native * 1e3,
        radius_mm,
        wall_mm,
        np.linspace(0, 50, n),
        np.full(n, "lad"),
        context,
        recipe,
        SphereHeight([0, 0, 0], surface),
        lambda p: p * 1e3,
    )
    height = np.linalg.norm(centres, axis=1) - surface * 1e3
    # spheres run from the vessel center down to the epicardium, of the vessel's own width
    assert height.min() < 1.0 and height.max() >= centre_height - 0.1
    bridge = radii[height < centre_height - 0.6]
    assert bridge.size and np.allclose(
        bridge, 1.5 + 0.3 + rc["margin_min_mm"] + rc["bridge"]["extra_radius_mm"]
    )
    # along the vessel the swelling is at least the minimum margin over the wall
    on_vessel = radii[height >= centre_height - 0.1]
    assert (on_vessel >= 1.5 + 0.3 + rc["margin_min_mm"] - 1e-9).all()


# ---------------------------------------------------------------- the chest's own regional pattern


def pattern_heart():
    """LV along +z at x=0, LA below it, RV at x=34 mm, RA below it; one triangle per region."""
    nodes, cavity = [], {}

    def cluster(name, xyz):
        start = len(nodes)
        nodes.extend(xyz)
        cavity[name] = torch.arange(start, start + len(xyz) - len(xyz) % 3).reshape(-1, 3)

    cluster("LV", [(0.0, 0.0, v) for v in np.linspace(0.005, 0.10, 24)])
    cluster("LA", [(0.0, 0.0, v) for v in np.linspace(-0.03, -0.01, 12)])
    cluster("RV", [(0.034, 0.0, v) for v in np.linspace(0.02, 0.07, 12)])
    cluster("RA", [(0.034, 0.0, v) for v in np.linspace(-0.03, -0.01, 12)])
    centres = {
        "lv_lateral": (-0.012, 0.0, 0.05),
        "lv_apex": (0.0, 0.0, 0.108),
        "rv_free_wall": (0.046, 0.0, 0.045),
        "atria": (-0.012, 0.0, -0.02),
        "av_groove": (-0.012, 0.0, -0.004),
        "iv_groove": (0.017, 0.0, 0.045),
    }
    triangles, ids, kind = [], [], []
    for name, c in centres.items():
        base = len(nodes)
        nodes.extend([c, (c[0], c[1] + 0.001, c[2]), (c[0], c[1], c[2] + 0.001)])
        triangles.append([base, base + 1, base + 2])
        ids.extend([base, base + 1, base + 2])
        kind.extend([name] * 3)
    points = torch.tensor(np.array(nodes), dtype=torch.float64)
    parts = SimpleNamespace(cavity_triangles=cavity)
    surface = SimpleNamespace(vertex_ids=torch.tensor(ids), triangles=torch.tensor(triangles))
    side = torch.full((len(points),), -1, dtype=torch.int8)
    side_of = {
        "lv_lateral": 0,
        "lv_apex": 0,
        "rv_free_wall": 1,
        "atria": -1,
        "av_groove": 0,
        "iv_groove": 0,
    }
    for v, name in zip(ids, kind, strict=True):
        side[v] = side_of[name]
    av_m = torch.full((len(points),), float("inf"), dtype=torch.float64)
    iv_m = av_m.clone()
    for v, name in zip(ids, kind, strict=True):
        if name == "av_groove":
            av_m[v] = 0.007  # on the AV locus (the recipe offsets it by 7 mm)
        if name == "iv_groove":
            iv_m[v] = 0.0
    grooves = SimpleNamespace(side=side, av_m=av_m, iv_m=iv_m)
    return parts, surface, grooves, points, kind


def test_report_regions_apply_the_tissue_reports_rules_to_vertices():
    parts, surface, _grooves, points, kind = pattern_heart()
    regions = V.report_regions(parts, surface, points).tolist()
    got = {k: V.REGIONS[r] for k, r in zip(kind, regions, strict=True)}
    assert got == {
        "lv_lateral": "lv_lateral",
        "lv_apex": "lv_apex",
        "rv_free_wall": "rv_free_wall",
        "atria": "atria",
        "av_groove": "av_groove",
        "iv_groove": "iv_groove",
    }


def test_regional_shares_set_the_volume_split_on_the_mesh():
    recipe = V.load_recipe()
    parts, surface, grooves, points, _ = pattern_heart()
    area = V.vertex_areas(surface, points)
    assert float(area.sum()) == pytest.approx(6 * 0.5e-6, rel=1e-9)  # six triangles of 0.5 mm^2
    # reachable shares: the recipe's own split with the RV wall's share doubled and the lateral cut
    _, start = V.regions_for_shares(
        parts, surface, grooves, points, recipe, {n: 1.0 for n in V.REGIONS}, iterations=0
    )
    shares = dict(start)
    shares["rv_free_wall"] *= 2.0
    shares["lv_lateral"] *= 0.2
    total = sum(shares.values())
    shares = {k: v / total for k, v in shares.items()}
    regions, achieved = V.regions_for_shares(parts, surface, grooves, points, recipe, shares)
    assert {k: achieved[k] for k in shares} == pytest.approx(shares, abs=0.02)
    assert regions["lv_lateral"] < 0.5 * recipe.regions_mm["lv_lateral"]
    # without a measurement the recipe's own ratios stay the fallback
    thickness, *_ = V.vertex_thickness_mm(parts, surface, grooves, points, recipe)
    assert float(thickness.max()) > 0


def test_fill_holes_fills_the_cavity_and_refuses_a_solid_at_the_box_corner(monkeypatch):
    import scipy.ndimage as ndi

    monkeypatch.setattr(V, "_gpu", lambda: (np, ndi))  # the labeling is host-compatible
    shell = np.zeros((12, 12, 12), bool)
    shell[3:9, 3:9, 3:9] = True
    shell[5:7, 5:7, 5:7] = False  # a closed cavity
    filled = V.fill_holes(shell)
    assert filled[3:9, 3:9, 3:9].all() and filled.sum() == 6**3
    shell[0, 0, 0] = True  # without the check this returned the free space as the solid
    with pytest.raises(ValueError, match="corner"):
        V.fill_holes(shell)
