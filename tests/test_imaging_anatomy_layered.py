"""The layered scanner layer (v2 model): continuous ownership, transport and the moving audit."""

import types
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from anatomy_model_support import model_fixture, scene_spec

from cardioforger.anatomy.layered_scene import LayeredScene, PericardialLayer, Transform
from cardioforger.anatomy.model import AnatomicalModel
from cardioforger.anatomy.pericardial_transport import (
    PericardialTransport,
    TransportSpec,
)
from cardioforger.imaging.scene import anatomy_layered, anatomy_reflectors
from cardioforger.imaging.scene.anatomy import AnatomyLayer
from cardioforger.imaging.scene.anatomy_layered import LayeredAnatomyLayer
from cardioforger.imaging.us.realism import USRealism

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

DEVICE = "cuda:0"
_provider = anatomy_layered.vessel_scene_for_frame
RADIUS_MM, FAT_MM, FLUID_MM, SAC_MM = 30.0, 2.0, 0.5, 0.9
SOFT, RIB, AORTA = 98, 27, 307
CLASSES = {
    str(SOFT): {"name": "Muscle (other)", "category": "muscle"},
    str(RIB): {"name": "Rib 1", "category": "bone"},
    str(AORTA): {"name": "blood: aorta lumen", "category": "blood"},
    "0": {"name": "Air", "category": "air"},
}


def sphere_points(count=2500, radius_m=RADIUS_MM * 1e-3):
    k = np.arange(count) + 0.5
    phi = np.arccos(1 - 2 * k / count)
    theta = np.pi * (1 + 5**0.5) * k
    return radius_m * np.stack(
        [np.cos(theta) * np.sin(phi), np.sin(theta) * np.sin(phi), np.cos(phi)], 1
    )


SOURCE = sphere_points()


def moved(scale, shift=(0.0, 0.0, 0.0)):
    return SOURCE * scale + np.asarray(shift)


def level_function(points_m):
    return points_m.norm(dim=1).float() * 1e3 - RADIUS_MM - FAT_MM


def inside_heart(points_m):
    return points_m.norm(dim=1) < RADIUS_MM * 1e-3


def make_transport():
    spec = TransportSpec(band_lower_mm=-FAT_MM - 1, band_upper_mm=FLUID_MM + SAC_MM + 1)
    return PericardialTransport(
        SOURCE, np.arange(len(SOURCE)), level_function, spec, DEVICE, footprint=inside_heart
    )


class SyntheticChest:
    """A rib plate at z < -38 mm (never yields), yielding tissue elsewhere."""

    def classify(self, points):
        return torch.where(points[:, 2] < -38.0, RIB, SOFT).int()


class SyntheticNative:
    def classify(self, points):
        return torch.where(points.norm(dim=1) < RADIUS_MM * 1e-3, 1031, 0).int()


class SyntheticVessels:
    """A vertical lumen cylinder far from the sac."""

    def __init__(self, x_mm=60.0):
        self.x = x_mm

    def bounds(self):
        lo = torch.tensor([self.x - 6, -6, -20], dtype=torch.float32, device=DEVICE)
        return lo, lo + torch.tensor([12, 12, 40], dtype=torch.float32, device=DEVICE)

    def classify(self, points):
        r = ((points[:, 0] - self.x) ** 2 + points[:, 1] ** 2).sqrt()
        return torch.where(r < 4, AORTA, 0).int(), None


def make_layer(vessels=None):
    """A ``LayeredAnatomyLayer`` over a synthetic scene (sphere heart, rib plate)."""
    n, half = 161, 80.0
    grid = np.indices((n, n, n), dtype=np.float32) - half
    level = (np.linalg.norm(grid, axis=0) - RADIUS_MM - FAT_MM).astype(np.float32)
    pericardium = PericardialLayer(
        level, np.ones_like(level), (-half,) * 3, 1.0, FLUID_MM, SAC_MM, DEVICE
    )
    transform = Transform(1000 * np.eye(3), np.zeros(3), np.zeros(3), np.eye(3), np.zeros(3))
    scene = LayeredScene(
        chest=SyntheticChest(), native=SyntheticNative(), transform=transform, vessels=vessels,
        pericardium=pericardium, eligible=[SOFT], device=DEVICE, classes=CLASSES,
    )  # fmt: skip
    layer = object.__new__(LayeredAnatomyLayer)
    lut = torch.arange(65536, dtype=torch.int64, device=DEVICE)
    lut[65535] = -1
    layer.__dict__.update(
        device=torch.device(DEVICE), scene=scene, surroundings_motion="heart_attached",
        _motion=make_transport(), _eligible=scene.eligible, _code_to_part=lut,
        _pericardial_ids=torch.tensor(anatomy_layered.PERICARDIAL_PART_IDS, device=DEVICE),
        model=SimpleNamespace(document={"classes": CLASSES}),
    )  # fmt: skip
    return layer


def grid_points(half_mm=60.0, step_mm=1.5):
    axis = torch.arange(-half_mm, half_mm + 1e-6, step_mm, dtype=torch.float64, device=DEVICE)
    x, y, z = torch.meshgrid(axis, axis, axis, indexing="ij")
    return torch.stack([x, y, z], -1).reshape(-1, 3) * 1e-3


# -------------------------------------------------------------------------- transport
def test_transport_is_a_diffeomorphism_with_matching_forward_and_inverse():
    transport = make_transport()
    for scale, shift in [(0.8, (0.002, 0.0, 0.0)), (0.7, (0.0, 0.004, -0.002)), (1.15, (0, 0, 0))]:
        positions = moved(scale, shift)
        audit = transport.field(positions).audit
        assert audit["folded_cells_pull_back_band"] == 0 == audit["folded_cells_forward_band"]
        assert audit["min_jacobian_pull_back_band"] > 0.1
        assert audit["fit_residual_median_mm"] < 1.0
        assert audit["round_trip_p99_mm"] < 0.2
        probe = torch.tensor(SOURCE[::97], device=DEVICE)
        forward = transport.forward(probe, positions)
        target = torch.tensor(moved(scale, shift)[::97], device=DEVICE)
        assert float((forward - target).norm(dim=1).median()) < 1e-3
        back = transport.pull_back(forward, positions)
        assert float((back - probe).norm(dim=1).max()) < 2e-4


def test_transport_leaves_points_outside_the_support_box_alone():
    transport = make_transport()
    positions = moved(0.8)
    far = torch.tensor([[0.2, 0.0, 0.0], [0.0, -0.3, 0.1]], device=DEVICE, dtype=torch.float64)
    assert torch.equal(transport.pull_back(far, positions), far)
    assert not bool(transport.current_support(far, positions).any())


# ----------------------------------------------------------------------------- layer
def test_v1_models_keep_the_v1_layer(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    layer = AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    assert type(layer) is AnatomyLayer
    assert getattr(layer.model, "layered_scene", None) is None
    # the v1 layer keeps its behavior: no strength attributes until a protocol sets them
    assert not hasattr(layer, "us_outer_layer_strength")
    # the layered layer holds the USRealism defaults, never a stronger silent fallback
    assert (
        LayeredAnatomyLayer.us_outer_layer_strength,
        LayeredAnatomyLayer.us_inner_layer_strength,
    ) == (USRealism().pericardial_outer_layer, USRealism().pericardial_inner_layers)


def test_models_with_a_layered_scene_select_the_layered_layer(tmp_path, monkeypatch):
    path, context, parts = model_fixture(tmp_path, monkeypatch)
    seen = {}

    def construct(self, *args, **kwargs):
        seen["owner"] = type(self)

    monkeypatch.setattr(AnatomicalModel, "layered_scene", lambda *a, **k: None, raising=False)
    monkeypatch.setattr(LayeredAnatomyLayer, "__init__", construct)
    AnatomyLayer.build(parts, context.case["nodes"], scene_spec(tmp_path, path))
    assert seen["owner"] is LayeredAnatomyLayer


def test_source_frame_ownership_equals_the_layered_query():
    layer = make_layer()
    scene = layer.scene
    points = grid_points()
    codes = layer.compose(points)
    expected = scene.classify_native(points)
    native = scene.native.classify(points) > 0
    assert torch.equal(codes[~native], expected[~native])
    ids = layer._query(points, strict=False)
    assert torch.equal(ids, layer._code_to_part[codes.long()])
    assert torch.equal(layer._query(points, heart=True), native)


def test_a_moving_frame_has_no_folds_no_default_fluid_and_follows_the_epicardium():
    layer = make_layer()
    points = grid_points()
    for scale in (0.8, 0.7):
        positions = moved(scale)
        detail = layer.compose(points, positions, detail=True)
        assert layer.motion.field(positions).audit["folded_cells_pull_back_collar"] == 0
        codes = detail["code"]
        fluid = codes == 2002
        level = detail["pulled"].norm(dim=1) * 1e3 - RADIUS_MM - FAT_MM
        assert int(fluid.sum()) > 0
        assert bool(
            ((level[fluid] >= -0.1) & (level[fluid] <= FLUID_MM + 0.1)).all()
        )  # sampled on a 1 mm grid
        sac = (codes == 2003) & (detail["chest"] == SOFT)
        expected = scale * (RADIUS_MM + FAT_MM + FLUID_MM + SAC_MM / 2)
        assert abs(float((points[sac].norm(dim=1) * 1e3).median()) - expected) < 1.5
        # the vacated shell shows the chest field, not a gap class
        r = points.norm(dim=1) * 1e3
        vacated = (r > expected + 3) & (r < RADIUS_MM + FAT_MM + SAC_MM) & (points[:, 2] > -30e-3)
        assert bool((codes[vacated] == SOFT).all())


def test_rigid_classes_are_not_displaced_and_the_fault_is_reported():
    layer = make_layer()
    points = grid_points()
    detail = layer.compose(points, moved(1.35), detail=True)  # the sac grows into the rib plate
    rib = detail["chest"] == RIB
    assert bool((detail["code"][rib] == RIB).all())
    assert int(detail["suppressed"].sum()) > 0
    assert bool(rib[detail["suppressed"]].all())
    assert int(detail["displaced"].sum()) > 0


def test_forward_positions_and_inverse_ownership_agree():
    layer = make_layer()
    positions = moved(0.75, (0.003, -0.002, 0.001))
    points = grid_points(half_mm=40.0, step_mm=1.0)
    source = layer.compose(points)
    material = points[(source == 2001) & layer.motion.moving(points)]
    assert len(material) > 100
    forward = layer.motion.forward(material, positions)
    assert float((layer.compose(forward, positions) == 2001).double().mean()) > 0.99
    back = layer.motion.pull_back(forward, positions)
    assert float((back - material).norm(dim=1).max()) < 2e-4


def test_only_pericardial_material_follows_the_field():
    layer = make_layer()
    ids = torch.tensor([2001, 2003, 100, 27] * 3, device=DEVICE)
    points = torch.tensor(SOURCE[:12] * 1.05, device=DEVICE)
    moves = layer._moving_scatterers(points, ids)
    assert not bool(moves[~torch.isin(ids, layer._pericardial_ids)].any())
    positions = moved(0.8)
    assert torch.equal(layer._material_source_points(torch.tensor([27]), points, positions), points)
    assert not torch.equal(layer._material_source_points(2003, points, positions), points)
    item = SimpleNamespace(name="anatomy:vessels:aorta")
    assert not bool(layer._moving_interface_vertices(item, points).any())


def test_vessel_state_comes_from_one_provider(monkeypatch):
    layer = make_layer(SyntheticVessels(60.0))
    point = torch.tensor([[0.060, 0.0, 0.0]], dtype=torch.float64, device=DEVICE)
    assert int(layer.compose(point)) == AORTA
    other = SyntheticVessels(0.0)
    monkeypatch.setattr(anatomy_layered, "vessel_scene_for_frame", lambda layer, positions: other)
    assert int(layer.compose(point, moved(0.8))) != AORTA
    assert int(layer.compose(torch.zeros(1, 3, dtype=torch.float64, device=DEVICE))) == AORTA


# ----------------------------------------------------------------------------- audit


# ------------------------------------------------------------------------------- reflectors
LUNG, WALL = 63, 85
ROLES = {
    3080: "lung", 3037: "muscle", 3046: "bone_effective", 2830: "blood", 3003: "vessel_wall",
    2001: "fat", 2002: "serous_fluid", 2003: "pericardial_surface", 2004: "connective",
}  # fmt: skip
PART_OF = {SOFT: 3037, RIB: 3046, LUNG: 3080, AORTA: 2830, WALL: 3003, 0: 3002,
           2001: 2001, 2002: 2002, 2003: 2003}  # fmt: skip


def chest_field():
    from cardioforger.anatomy import chest_field as cf

    size = 161
    g = np.indices((size,) * 3).astype(np.float64) - 80.0
    labels = np.full((size,) * 3, SOFT, np.uint8)
    labels[(((g - np.array([55, 0, 0])[:, None, None, None]) ** 2).sum(0)) <= 12.0**2] = LUNG
    labels[g[2] < -38] = RIB
    codes, index, weight = cf.smoothed_top_two(
        labels, label_origin_mm=np.full(3, -80.0), label_spacing_mm=1.0, grid_shape=(size,) * 3,
        grid_origin_mm=np.full(3, -80.0), grid_spacing_mm=1.0, sigma_mm=0.75, device=DEVICE,
    )  # fmt: skip
    return cf.ChestField(index, weight, codes, np.full(3, -80.0), 1.0)


class FieldChest:
    def __init__(self, field):
        self.field = field

    def classify(self, points, original=None):
        return self.field.classify(points, DEVICE)


class CylinderVessels:
    """A lumen (307) of radius 4 mm inside a wall (85) of 1 mm, along z at x = 60 mm, y = 30 mm."""

    graph = None
    reach_mm = 6.0

    def __init__(self):
        self.state = object()
        self.layer = self

    def bounds(self):
        lo = torch.tensor([50, 20, -30], dtype=torch.float32, device=DEVICE)
        return lo, lo + torch.tensor([20, 20, 60], dtype=torch.float32, device=DEVICE)

    def _r(self, points):
        return ((points[:, 0] - 60) ** 2 + (points[:, 1] - 30) ** 2).sqrt()

    def classify(self, points, state=None):
        r = self._r(points)
        return torch.where(r < 4, AORTA, torch.where(r < 5, WALL, 0)).int(), None

    def distance(self, points, state=None):
        d = (self._r(points) - 4.0)[:, None].expand(-1, 5)
        return SimpleNamespace(distance=d, wall_mm=torch.ones_like(d))

    def surface(self, system, level, state=None, spacing_mm=0.5):
        from cardioforger.anatomy.vessel_surface import SurfaceMesh

        if system != "aorta":
            z = torch.zeros((0, 3), device=DEVICE)
            return SurfaceMesh(z, torch.zeros((0, 3), dtype=torch.int32, device=DEVICE))
        radius = 4.0 if level == "lumen" else 5.0
        n, rings = 96, 61
        theta = torch.arange(n, device=DEVICE) * 2 * np.pi / n
        z = torch.linspace(-30, 30, rings, device=DEVICE)
        vertices = torch.stack(
            [60 + radius * theta.cos().repeat(rings), 30 + radius * theta.sin().repeat(rings),
             z.repeat_interleave(n)], 1,
        )  # fmt: skip
        i = torch.arange((rings - 1) * n, device=DEVICE)
        a, b = i, (i // n) * n + (i + 1) % n
        tri = torch.cat([torch.stack([a, b, a + n], 1), torch.stack([b, b + n, a + n], 1)])
        return SurfaceMesh(vertices, tri.int())  # normals point outward (checked by the layer)


def make_reflector_layer(vessels=None):
    layer = make_layer(vessels)
    layer.scene.eligible = torch.tensor([SOFT, LUNG], dtype=torch.int32, device=DEVICE)
    layer._eligible = layer.scene.eligible
    layer.scene.chest = FieldChest(chest_field())
    lut = torch.full((65536,), -1, dtype=torch.int64, device=DEVICE)
    for code, part in PART_OF.items():
        lut[code] = part
    host = np.full(65536, -1, np.int32)
    for code, part in PART_OF.items():
        host[code] = part
    layer.__dict__.update(
        _code_to_part=lut, _host_code_to_part=host, _roles=dict(ROLES), _native_roles=dict(ROLES),
        node_count=40000, position="ct_mr", _interfaces=None, _interface_motion=None,
        _moved_interfaces=OrderedDict(), _bound_geometry=OrderedDict(),
        model=SimpleNamespace(
            document={"classes": CLASSES}, native_to_volume=lambda x, position: np.asarray(x) * 1000
        ),
    )  # fmt: skip
    layer._continuous_interfaces = lambda: []
    field = layer.scene.chest.field
    layer._chest_set = anatomy_reflectors.chest_candidates(
        layer.scene, field, None, layer._role_of_code, layer.device, step_mm=1.5
    )
    layer._frozen_reflectors = None
    return layer


def frame(scale):
    return SimpleNamespace(positions_m=moved(scale), time_s=float(scale))


def triangle_area_mm2(packets, family):
    total = 0.0
    for item in packets:
        if f":{family}:" not in item.name:
            continue
        p = item.positions[item.triangles] * 1000
        total += float(
            0.5 * torch.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], dim=1).norm(dim=1).sum()
        )
    return total


def test_chest_reflectors_are_level_sets_with_the_analytic_area_and_no_voxel_faces():
    layer = make_reflector_layer()
    packets = layer.interfaces(frame(1.0))
    pairs = {(p.first_role, p.second_role) for p in packets}
    assert ("lung", "muscle") in pairs or ("muscle", "lung") in pairs
    assert any({p.first_role, p.second_role} == {"bone_effective", "muscle"} for p in packets)
    stats = anatomy_reflectors.packet_statistics(layer, packets)
    lung = sum(v[1] for k, v in stats.items() if set(k.split("|")) == {"lung", "muscle"})
    assert (
        abs(lung / (4 * np.pi * 12.0**2) - 1) < 0.08
    )  # the ball (labels are voxelised), not voxel faces
    ball = {k: v for k, v in stats.items() if set(k.split("|")) == {"lung", "muscle"}}
    assert sum(v[2] for v in ball.values()) / lung < 0.05
    for item in packets:
        assert item.normal_first_to_second is True
        assert item.positions.shape == (layer.node_count, 3) and item.triangles.dtype == torch.int64


def test_reflectors_follow_the_layering_of_the_prepared_frame_and_are_frozen_after():
    layer = make_reflector_layer()
    source = triangle_area_mm2(layer.interfaces(frame(1.0)), "chest-near")
    # the renderer freezes interface topology at its preparation: later frames keep the packets
    later = layer.interfaces(frame(1.35))
    assert triangle_area_mm2(later, "chest-near") == source
    names = [p.name for p in later]
    assert names == [p.name for p in layer.interfaces(frame(0.7))]
    # a new preparation at a frame classifies with that frame's layering
    layer.reset_reflectors()
    grown = layer.interfaces(frame(1.35))  # the sac now covers the soft tissue and the lung ball
    covered = triangle_area_mm2(grown, "chest-near")
    assert source > 0 and covered < source  # surfaces under the pericardial complex are hidden
    rib = [p for p in grown if {p.first_role, p.second_role} == {"bone_effective", "muscle"}]
    rib_area = sum(
        float(0.5 * torch.cross(*(lambda q: (q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))(
            p.positions[p.triangles] * 1000), dim=1).norm(dim=1).sum()) for p in rib
    )  # fmt: skip
    assert rib_area > 0.5 * 161 * 40  # the rigid plate is not displaced, only clipped near the sac
    layer.reset_reflectors()
    shrunk = layer.interfaces(frame(0.7))
    assert triangle_area_mm2(shrunk, "chest-near") > 0  # vacated space shows chest tissue again


def test_no_reflector_inside_the_native_heart_and_none_for_pericardial_pairs():
    layer = make_reflector_layer()
    for scale in (1.0, 0.8):
        layer.reset_reflectors()
        packets = layer.interfaces(frame(scale))
        pulled_back_inside = []
        for item in packets:
            used = item.positions[torch.unique(item.triangles)]
            centre = item.positions[item.triangles].mean(1)
            source = layer.motion.pull_back(centre, moved(scale)) if scale != 1.0 else centre
            pulled_back_inside.append(layer.scene.native.classify(source.float()) > 0)
            assert not {item.first_role, item.second_role} & {
                "pericardial_surface",
                "serous_fluid",
                "fat",
            }
            assert len(used)
        assert not bool(torch.cat(pulled_back_inside).any())


def test_vessel_reflectors_come_from_the_vessel_state_and_each_side_is_labelled():
    vessels = CylinderVessels()
    layer = make_reflector_layer(vessels)
    packets = layer.interfaces(frame(1.0))
    lumen = [p for p in packets if (p.first_role, p.second_role) == ("blood", "vessel_wall")]
    wall = [p for p in packets if p.second_role == "muscle" and p.first_role == "vessel_wall"]
    assert lumen and wall
    area = lambda items: sum(  # noqa: E731
        float(0.5 * torch.cross(*(lambda q: (q[:, 1] - q[:, 0], q[:, 2] - q[:, 0]))(
            p.positions[p.triangles] * 1000), dim=1).norm(dim=1).sum()) for p in items)  # fmt: skip
    assert abs(area(lumen) / (2 * np.pi * 4 * 60) - 1) < 0.02
    assert abs(area(wall) / (2 * np.pi * 5 * 60) - 1) < 0.02
    # a different vessel state is another provider answer: the reflectors are rebuilt, not reused
    shifted = CylinderVessels()
    shifted.surface = lambda *a, **k: type(vessels).surface(shifted, *a, **k)
    layer._vessel_sets.clear()
    layer.reset_reflectors()
    anatomy_layered.vessel_scene_for_frame = lambda layer_, positions: shifted
    try:
        assert layer.interfaces(frame(1.0))
    finally:
        anatomy_layered.vessel_scene_for_frame = _provider


# ----------------------------------------------------------------------------- scatterers
def cloud_of(layer, count=1_500_000, seed=3):
    """Rows, mover and visibility of the layered cloud from a uniform draw in the box."""
    layer.ids = {"Air": PART_OF[0]}
    layer.__dict__.setdefault("_heart_query", True)
    rng = torch.Generator(device=DEVICE).manual_seed(seed)
    low = torch.tensor([-0.075, -0.075, -0.075], dtype=torch.float64, device=DEVICE)
    points = torch.rand((count, 3), device=DEVICE, dtype=torch.float64, generator=rng) * 0.15 + low
    xyz, ids = layer._cloud_rows(points)
    moving = torch.nonzero(layer._moving_scatterers(xyz, ids)).flatten()
    anchored = xyz[moving]

    def mover(frame):
        out = xyz.clone()
        out[moving] = layer.motion.forward(anchored, layer._frame_positions(frame))
        return out

    return xyz, ids, mover, layer._cloud_visibility(ids, mover, xyz), points


def test_cloud_has_a_row_for_every_material_that_can_own_a_place():
    layer = make_reflector_layer()
    xyz, ids, *_ = cloud_of(layer)
    counts = layer._cloud_row_counts
    assert counts["pericardial"] > 0 and counts["chest"] > 0
    # chest rows exist inside the heart and under the pericardial complex: they are the hidden ones
    inside = xyz.norm(dim=1) < RADIUS_MM * 1e-3
    assert bool((inside & (ids == PART_OF[SOFT])).any())
    pericardial = torch.isin(ids, layer._pericardial_ids)
    assert bool((xyz[pericardial].norm(dim=1) > RADIUS_MM * 1e-3).all())
    # the draw is the same one: a place is as dense as the uniform draw, whoever owns it
    assert counts["chest"] + counts["pericardial"] + counts["vessel"] == len(xyz)


def test_each_place_has_one_visible_material_and_vacated_chest_is_as_dense_as_undisturbed():
    layer = make_reflector_layer()
    xyz, ids, mover, visible, _points = cloud_of(layer)
    source = frame(1.0)
    at_source = visible(source)
    owner0 = layer._code_to_part[layer.compose(mover(source)).long()]
    assert bool((at_source == ((owner0 == ids) & (xyz.norm(dim=1) >= RADIUS_MM * 1e-3))).all())
    shrunk = frame(0.8)
    present = visible(shrunk)
    where = mover(shrunk)
    positions = layer._frame_positions(shrunk)
    owner = layer._code_to_part[layer.compose(where, positions).long()]
    chest = ids == PART_OF[SOFT]
    # a visible row is on a place its material owns now; a moving-layer row never stays where the
    # layer has left
    assert bool((owner[present] == ids[present]).all())
    pericardial = torch.isin(ids, layer._pericardial_ids)
    assert bool((torch.isin(owner[present & pericardial], layer._pericardial_ids)).all())
    # count per mL of visible chest rows: places the sac vacated against places it never reached
    grid = grid_points(70.0, 1.0)
    grid_source = layer._code_to_part[layer.compose(grid).long()]
    grid_now = layer._code_to_part[layer.compose(grid, layer._frame_positions(shrunk)).long()]
    soft = PART_OF[SOFT]
    outside_heart = grid.norm(dim=1) > RADIUS_MM * 1e-3 * 0.8 * 1.05
    vacated = (grid_now == soft) & (grid_source != soft) & outside_heart
    undisturbed = (grid_now == soft) & (grid_source == soft) & (grid.norm(dim=1) < 0.06)
    assert int(vacated.sum()) > 2000 and int(undisturbed.sum()) > 2000

    cells = torch.round(xyz * 1e3).long() + 70  # 1 mm lattice cell of every row
    inside_box = ((cells >= 0) & (cells < 141)).all(1)
    linear = (cells[:, 0] * 141 + cells[:, 1]) * 141 + cells[:, 2]
    grid_linear = (
        (torch.round(grid * 1e3).long() + 70) * torch.tensor([141 * 141, 141, 1], device=DEVICE)
    ).sum(1)

    def density(region, rows):
        """Visible rows per mL over the lattice cells of ``region`` (each cell is 1 mm^3)."""
        count = torch.bincount(linear[rows & inside_box], minlength=141**3)
        return float(count[grid_linear[region]].double().mean()) * 1e3

    visible_chest = present & chest
    ratio = density(vacated, visible_chest) / density(undisturbed, visible_chest)
    assert 0.8 < ratio < 1.25


def test_support_only_visibility_equals_the_full_query_of_every_row_in_every_frame():
    layer = make_reflector_layer(CylinderVessels())
    xyz, ids, mover, visible, _points = cloud_of(layer, count=400_000)
    reference = layer._cloud_visibility(ids, mover)  # no source points: every row is queried
    queried = []
    original = layer.owners  # the layered query of the rows (part ids)

    def counting(points, *args, **kwargs):
        queried.append(len(points))
        return original(points, *args, **kwargs)

    for scale in (1.0, 0.8, 1.25, 0.9, 0.8):
        step = frame(scale)
        assert bool((visible(step) == reference(step)).all())
    layer.owners = counting
    visible(frame(0.95))  # a new frame: only the support rows are queried
    assert 0 < sum(queried) < 0.5 * len(xyz)


def test_repeated_query_chunks_reuse_the_static_layers_and_change_nothing():
    layer = make_reflector_layer(CylinderVessels())
    points = grid_points(60.0, 3.0)[:100_000].clone()
    first, second = (frame(1.0), frame(0.8))
    pos_a, pos_b = layer._frame_positions(first), layer._frame_positions(second)
    calls = []
    original = layer._chest_class

    def counting(native):
        calls.append(len(native))
        return original(native)

    layer._chest_class = counting
    a = layer.compose(points, pos_a)
    assert calls == [len(points)]
    b = layer.compose(points, pos_b)  # same points, other frame: no chest-field evaluation
    assert calls == [len(points)]
    moved = points.clone()
    moved[-1, 0] += 1e-9
    layer.compose(moved, pos_a)  # one coordinate differs: evaluated again
    assert len(calls) == 2
    # A plane renderer can bypass existing entries without changing other scanners.
    layer.static_memo_chunk = 0
    assert LayeredAnatomyLayer.static_memo_chunk > 0
    calls.clear()
    assert bool((layer.compose(points, pos_a) == a).all())
    assert bool((layer.compose(points, pos_b) == b).all())
    assert calls == [len(points), len(points)]
    layer._static_memo.clear()
    layer.compose(moved, pos_b)
    assert not layer._static_memo


def test_visibility_is_an_optional_scatterer_property():
    from cardioforger.imaging.scene.layer import LayerScatterers

    plain = LayerScatterers(torch.zeros(2, dtype=torch.int32), {}, 1, lambda f: None)
    assert plain.visibility(None) is None
    masked = LayerScatterers(
        torch.zeros(2, dtype=torch.int32), {}, 1, lambda f: None,
        visible=lambda f: torch.tensor([True, False]),
    )  # fmt: skip
    assert masked.visibility(None).tolist() == [True, False]


def test_fitted_vessels_yield_to_the_heart_attached_coronary_tree():
    layer = make_reflector_layer(CylinderVessels())
    host = layer._host_code_to_part.copy()
    host[AORTA], host[WALL] = 2830, 3003  # blood (left) and aorta wall parts of the real table
    layer._host_code_to_part = host
    assert layer.yielding_part_names == (
        "scene:fitted_chest:Aorta",
        "scene:fitted_chest_left_blood",
    )
    assert make_reflector_layer().yielding_part_names == ()  # no vessel layer, nothing yields


def test_cached_support_owner_equals_the_full_layered_query_in_every_frame():
    layer = make_reflector_layer(CylinderVessels())
    grid = ("grid", 1)
    points = grid_points(60.0, 2.0)
    for scale in (1.0, 0.8, 1.25):
        positions = layer._frame_positions(frame(scale))
        index = torch.nonzero(layer.motion.current_support(points, positions)).flatten()
        assert len(index) > 100
        cached = layer._support_owner(grid, points, index, positions)
        full = layer._query(points[index], strict=False, positions=positions)
        assert bool((cached == full).all())


class _CapLayer:
    """Vessel distance of a tube along z whose data ends at z = 0: no support below it."""

    reach_mm = 5.0

    def distance(self, points, state):
        z = points[:, 2]
        d = torch.where(z >= 0.0, points[:, :2].norm(dim=1) - 3.0, torch.full_like(z, 5.0))
        return types.SimpleNamespace(distance=d[:, None])


def test_vessel_cut_flat_at_the_edge_of_its_data_has_no_acoustic_cap():
    mm = torch.tensor(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [3, 0, 1], [3, 0, 3], [3.2, 1, 2]],
        dtype=torch.float64,
        device=DEVICE,
    )  # fmt: skip
    triangles = torch.tensor([[0, 1, 2], [3, 4, 5]], device=DEVICE)  # a flat cap, a side wall
    cap = anatomy_reflectors._truncation_face(_CapLayer(), None, 0, mm, triangles)
    assert cap.tolist() == [True, False]


def test_the_provider_gives_the_accommodation_of_the_frame_or_the_static_state():
    calls = []
    frames = SimpleNamespace(vessel_scene=lambda positions: calls.append(positions) or "frame")
    static = SimpleNamespace(scene=SimpleNamespace(accommodation=None, vessels="static"))
    assert _provider(static, np.zeros((2, 3))) == "static"
    layer = SimpleNamespace(scene=SimpleNamespace(accommodation=frames, vessels="static"))
    assert _provider(layer, None) == "frame" and calls[-1] is None
    assert _provider(layer, torch.ones(2, 3, dtype=torch.float64)) == "frame"
    assert isinstance(calls[-1], np.ndarray) and calls[-1].shape == (2, 3)  # host positions


def sphere_mesh(radius_m, rings=60, sectors=120):
    ring = np.linspace(0, np.pi, rings + 1)
    sector = np.linspace(0, 2 * np.pi, sectors, endpoint=False)
    vertices = [[0, 0, radius_m]]
    for phi in ring[1:-1]:
        vertices.extend(
            radius_m * np.array([np.sin(phi) * np.cos(t), np.sin(phi) * np.sin(t), np.cos(phi)])
            for t in sector
        )
    vertices.append([0, 0, -radius_m])
    faces = [[0, 1 + j, 1 + (j + 1) % sectors] for j in range(sectors)]
    for i in range(rings - 2):
        for j in range(sectors):
            a, b = 1 + i * sectors + j, 1 + i * sectors + (j + 1) % sectors
            c, d = a + sectors, b + sectors
            faces += [[a, c, b], [b, c, d]]
    last = len(vertices) - 1
    faces += [
        [last, last - sectors + (j + 1) % sectors, last - sectors + j] for j in range(sectors)
    ]
    return np.array(vertices), np.array(faces)


def continuous_layer(tmp_path, *, outer, inner):
    """A layered layer whose fat/fluid, fluid/sac and sac/lung level sets are three spheres."""
    radii = {"fat": 0.030, "fluid": 0.031, "sac": 0.032}
    arrays = {}
    for name, radius in radii.items():
        arrays[f"{name}_vertices_m"], arrays[f"{name}_triangles"] = sphere_mesh(radius)
    path = tmp_path / "interfaces.npz"
    np.savez(path, **arrays)
    layer = make_layer()
    layer.model = SimpleNamespace(
        document={"classes": CLASSES, "pericardium": {"interfaces": str(path)}}, path=path
    )
    layer._roles = {2001: "fat", 2002: "serous_fluid", 2003: "pericardial_surface", 7: "lung"}
    layer.ids = {"Heart (fitted)": 1}
    layer.node_count = 10**6

    def query(points, strict=False):
        r = points.norm(dim=1)
        return torch.where(
            r < radii["fat"],
            2001,
            torch.where(r < radii["fluid"], 2002, torch.where(r < radii["sac"], 2003, 7)),
        )

    layer._query = query
    layer.us_outer_layer_strength, layer.us_inner_layer_strength = outer, inner
    return layer


def scales_by_boundary(layer):
    found = {}
    for item in layer._continuous_interfaces():
        found.setdefault(item.name.split(":")[2], set()).add(item.amplitude_scale)
    return found


def test_continuous_pericardial_reflectors_use_the_layers_own_strengths(tmp_path):
    scales = scales_by_boundary(continuous_layer(tmp_path, outer=0.1, inner=0.8))
    assert scales == {"fat": {0.8}, "fluid": {0.8}, "sac": {0.1}}
    assert scales_by_boundary(continuous_layer(tmp_path, outer=0.0, inner=1.0)) == {
        "fat": {1.0},
        "fluid": {1.0},
        "sac": {0.0},  # exactly 0 removes the outer face: no fallback to full strength
    }
    defaults = USRealism()
    unset = continuous_layer(
        tmp_path, outer=defaults.pericardial_outer_layer, inner=defaults.pericardial_inner_layers
    )
    assert scales_by_boundary(unset) == {
        "fat": {defaults.pericardial_inner_layers},
        "fluid": {defaults.pericardial_inner_layers},
        "sac": {defaults.pericardial_outer_layer},
    }


def _stub_layer(fixed):
    """A layer shell with only what the transport hooks read (no model, no GPU)."""
    layer = object.__new__(LayeredAnatomyLayer)
    layer.scene = SimpleNamespace(pericardium=SimpleNamespace(fixed=fixed))
    layer.surroundings_motion = "heart_attached"
    layer._motion = SimpleNamespace(
        moving=lambda points: torch.ones(len(points), dtype=torch.bool),
        pull_back=lambda points, positions: points + 1.0,
    )
    layer._pericardial_ids = torch.tensor(anatomy_layered.PERICARDIAL_PART_IDS)
    return layer


@pytest.mark.parametrize("fixed", [False, True])
def test_a_fixed_complex_does_not_follow_the_heart_but_its_fat_face_does(fixed):
    layer = _stub_layer(fixed)
    points = torch.zeros(3, 3, dtype=torch.float64)
    ids = torch.tensor([2002, 2003, 7])
    followed = layer._moving_scatterers(points, ids).tolist()
    assert followed == ([False, False, False] if fixed else [True, True, False])
    assert torch.equal(
        layer._material_source_points(2002, points, None), points if fixed else points + 1.0
    )
    for face, expected in (("fat", True), ("fluid", not fixed), ("sac", not fixed)):
        item = SimpleNamespace(name=f"anatomy:continuous:{face}:[1, 2]:0")
        assert bool(layer._moving_interface_vertices(item, points).all()) is expected
    other = SimpleNamespace(name="anatomy:chest:[1, 2]:0")
    assert not layer._moving_interface_vertices(other, points).any()
