"""Cross-branch integration: per-family interface gains, engine description in the metadata,
real air/bone/liver roles, the multi-layer scene loader, ultrasound shadowing and the thorax
standoff default."""

import dataclasses
import json

import numpy as np
import pytest
import torch
from imaging_support import make_frame
from test_imaging_scene import block, uniform_spec
from test_imaging_us import roles_and_materials, small_protocol, us_mesh, us_parts

from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.materials import (
    MaterialSet,
    default_config_path,
    load_acoustic_materials,
    load_ct_materials,
    load_mr_materials,
    load_role_assignment,
)
from cardioforger.imaging.raster_cache import raster_key
from cardioforger.imaging.scene import layer as layer_module
from cardioforger.imaging.scene.layer import PericardiumLayer, Scene, load_scene
from cardioforger.imaging.us.probe import DEFAULT_STANDOFF_M
from cardioforger.imaging.us.protocol import USProbe, USSurfaces
from cardioforger.imaging.us.renderer import USRenderer
from cardioforger.imaging.us.surfaces import SurfaceScatterers, describe
from cardioforger.imaging.volume import VoxelGrid

# ---------------------------------------------------------------- per-family gains


def sampled(settings):
    positions, cells, labels, faces = us_mesh()
    roles, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    surfaces = SurfaceScatterers.sample(
        parts, acoustic.roles, positions, settings, 1, "cpu", outside_role="fat"
    )
    return surfaces


def test_surface_weights_use_the_gain_of_each_family():
    base = USSurfaces(enabled=True, density_per_mm2=1.0, interface_gain=1.0)
    split = dataclasses.replace(base, epicardium_gain=3.0, endocardium_gain=0.5)
    plain, tuned = sampled(base), sampled(split)
    assert plain.summary["epicardium"]["gain"] == 1.0
    assert tuned.summary["epicardium"]["gain"] == 3.0
    assert tuned.summary["endocardium:LV"]["gain"] == 0.5
    for group, scale in ((0, 3.0), (1, 0.5), (2, 0.5)):  # same sampling, scaled weights
        a, b = plain.weight[plain.group == group], tuned.weight[tuned.group == group]
        if len(a):
            assert torch.allclose(b, a * scale)
    # an unset family gain falls back to the generic one
    generic = sampled(dataclasses.replace(base, interface_gain=2.0))
    assert generic.summary["epicardium"]["gain"] == 2.0
    assert torch.allclose(generic.weight, plain.weight * 2.0)


def test_describe_lists_epicardium_and_endocardium_gain():
    settings = USSurfaces(
        enabled=True, density_per_mm2=1.0, interface_gain=2.0, epicardium_gain=4.0
    )
    info = describe(sampled(settings), settings)
    assert info["epicardium_gain"] == 4.0 and info["endocardium_gain"] == 2.0
    assert info["interface_gain"] == 2.0


# ---------------------------------------------------------------- roles in all catalogs


def test_real_roles_validate_in_all_catalogs_and_the_role_file():
    from cardioforger.imaging.materials import CORE_ROLES, ROLES

    new = {"air", "bone", "liver"}
    assert new <= set(CORE_ROLES)
    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    for name in (
        "ct_materials_default",
        "ct_materials_gamma_variate",
        "mr_materials_default",
        "acoustic_materials_default",
    ):
        loader = (
            load_acoustic_materials
            if name.startswith("acoustic")
            else load_ct_materials
            if name.startswith("ct")
            else load_mr_materials
        )
        catalog = loader(default_config_path(f"{name}.json"))
        if name == "mr_materials_default":
            # The current MR preset also declares fitted chest-organ roles.
            assert set(CORE_ROLES) <= set(catalog.roles) <= set(ROLES)
        else:
            assert set(catalog.roles) == set(CORE_ROLES)
        assert new <= set(catalog.roles)
        for part in mesh_parts.THORAX_PART_NAMES:
            assert roles.parts[part].role in catalog.roles
    assert roles.parts["scene:air"].role == "air" and roles.parts["scene:liver"].role == "liver"
    assert roles.parts["scene:sternum"].role == roles.parts["scene:spine"].role == "bone"
    assert roles.parts["scene:rib"].role == "rib"


# ---------------------------------------------------------------- multi-layer loader


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path


def test_loader_keeps_the_single_layer_form_and_reads_a_layers_list(tmp_path):
    parts, positions, _ = block("cpu")
    spec = uniform_spec().to_dict()
    old = load_scene(write_json(tmp_path / "old.json", spec), parts, positions)
    assert [x.name for x in old.layers] == ["pericardium"]
    inline = write_json(
        tmp_path / "inline.json", {"layers": [{"layer": "pericardium", "spec": spec}]}
    )
    new = load_scene(inline, parts, positions)
    assert [x.name for x in new.layers] == ["pericardium"]
    assert new.layers[0].scene.spec.fat_base_m == old.layers[0].scene.spec.fat_base_m
    write_json(tmp_path / "peri.json", spec)
    named = load_scene(
        write_json(
            tmp_path / "rel.json", {"layers": [{"layer": "pericardium", "spec": "peri.json"}]}
        ),
        parts,
        positions,
    )
    assert named.layers[0].scene.spec.sha256 == old.layers[0].scene.spec.sha256


def test_loader_dispatches_in_file_order_and_hands_the_pericardium_to_coronaries(
    tmp_path, monkeypatch
):
    calls = []

    class Stub:
        def __init__(self, kind, pericardium):
            self.name, self.pericardium = kind, pericardium
            self.identity, self.part_names = kind, ()
            self.epicardial_outside_role = None

    def fake(kind, parts, positions, spec_path, built, anatomy_model):
        assert anatomy_model is None
        calls.append((kind, spec_path is not None, built.get("pericardium")))
        return Stub(kind, built.get("pericardium"))

    monkeypatch.setattr(layer_module, "_build_layer", fake)
    path = write_json(
        tmp_path / "s.json",
        {
            "layers": [
                {"layer": "pericardium"},
                {"layer": "great_vessels", "spec": {"schema": 1}},
                {"layer": "coronary_arteries"},
                {"layer": "texture", "spec": "scene_texture_default.json"},
            ]
        },
    )
    scene = load_scene(path, None, None)
    assert [x.name for x in scene.layers] == [
        "pericardium",
        "great_vessels",
        "coronary_arteries",
        "texture",
    ]
    assert [c[1] for c in calls] == [False, True, False, True]  # spec path given or default
    assert calls[2][2] is scene.layers[0]  # coronaries got the pericardium layer
    assert calls[0][2] is None


@pytest.mark.parametrize(
    "document",
    [
        {"layers": []},
        {"layers": [{"layer": "heart"}]},
        {"layers": [{"layer": "pericardium"}, {"layer": "pericardium"}]},
        {"layers": [{"layer": "thorax", "extra": 1}]},
        {"layers": [{"layer": "thorax"}], "unknown": 1},
    ],
)
def test_loader_rejects_malformed_layer_lists(tmp_path, monkeypatch, document):
    monkeypatch.setattr(layer_module, "_build_layer", lambda *a: object())
    with pytest.raises(ValueError):
        load_scene(write_json(tmp_path / "bad.json", document), None, None)


def test_full_default_scene_file_lists_the_layers_in_order():
    path = default_config_path("scene_full_default.json")
    raw = json.loads(path.read_text())
    assert [x["layer"] for x in raw["layers"]] == [
        "anatomy",
        "coronary_arteries",
        "texture",
    ]
    assert raw["layers"][0]["spec"]["model"] == "@prepared"
    assert raw["layers"][0]["spec"]["position"] == "ct_mr"
    for entry in raw["layers"][1:]:
        assert layer_module._layer_spec_path(entry["spec"], path.parent, _Stack()).exists()


class _Stack:
    def enter_context(self, value):  # pragma: no cover - paths only
        raise AssertionError("no inline spec expected")


def test_raster_key_carries_the_whole_scene_identity():
    parts, positions, peri = block("cpu")
    frame = make_frame(np.asarray(positions.cpu()), 0.0)
    grid = VoxelGrid((0.0, 0.0, 0.0), 0.01, (4, 4, 4))
    one = PericardiumLayer(peri, parts.mesh_identity)

    class Extra(PericardiumLayer):
        name = "other"

    two = Extra(peri, parts.mesh_identity)
    two.identity = "x"
    keys = {
        raster_key(frame, parts, grid, s)
        for s in (None, Scene([one]), Scene([one, two]), Scene([two, one]))
    }
    assert len(keys) == 4


# ---------------------------------------------------------------- shadowing and standoff


class ShadowLayer(PericardiumLayer):
    """Pericardium layer that also provides ``shadowing`` and the thorax geometry metadata."""

    name = "thorax"
    part_names = ()

    def __init__(self, scene, mesh_identity, factor):
        super().__init__(scene, mesh_identity)
        self.factor, self.calls = factor, []

    def shadowing(self, points, origin, time_s, frequency_hz, alphas=None, baseline_db_cm_mhz=0.0):
        self.calls.append((len(points), origin.clone(), time_s, frequency_hz, baseline_db_cm_mhz))
        return torch.full((len(points),), self.factor, dtype=torch.float64, device=points.device)

    @staticmethod
    def attenuations_from_materials(materials):
        return {"scene:rib": 4.0}

    def metadata(self):
        return {
            **super().metadata(),
            "geometry_m": {"front_outer_v": 0.0525, "apex_v": 0.0125},
        }

    def paint(self, part_id, grid, frame):  # pragma: no cover
        return part_id, {}

    def scatterers(self, density_per_mm3, seed):
        raise NotImplementedError  # replaced below


def run_us(factor, *, cache_static_blood=True):
    positions, cells, labels, faces = us_mesh()
    roles, acoustic = roles_and_materials()
    parts = us_parts(positions, cells, labels, faces, roles.wall_bands_m())
    from cardioforger.imaging.scene.pericardium import build_pericardium

    pericardium = build_pericardium(parts, positions, uniform_spec())
    layer = None
    if factor is not None:
        layer = ShadowLayer(pericardium, parts.mesh_identity, factor)
        layer.scatterers = lambda d, s: PericardiumLayer.scatterers(layer, d, s)
        layer.part_names = mesh_parts.SCENE_PART_NAMES
    scene = None if layer is None else Scene([layer])
    protocol = small_protocol(
        probe=USProbe((0.04, 0.04, -0.01), (0, 0, 1), (1, 0, 0)),
        scatterers_per_mm3=0.2,
        blood_scatterers_per_mm3=0.2,
        transmits=2,
        samples_axial=96,
        lines=24,
        frames=1,
    )
    frames = [make_frame(positions, 0.0, tag="a"), make_frame(positions, 0.002, tag="b")]
    renderer = USRenderer(
        seed=3, blood_without_flow="static", cache_static_blood=cache_static_blood
    )
    prepared = renderer.prepare(
        parts, MaterialSet(roles, acoustic), protocol, "cpu", reference_frame=frames[0], scene=scene
    )
    return renderer.render(prepared, frames), layer, protocol


@pytest.mark.parametrize("cache_static_blood", [False, True])
def test_shadowing_scales_the_envelope_per_transmit_and_is_recorded(cache_static_blood):
    half, layer, protocol = run_us(0.5, cache_static_blood=cache_static_blood)
    full, _, _ = run_us(1.0, cache_static_blood=cache_static_blood)
    # both transmits map to one saved frame: tissue/layer/interface scatterers are shadowed
    # once for that frame; immutable blood may reuse the same factor across both transmits.
    blood = half.metadata()["scatterers"]["blood_count"]
    static = half.metadata()["scatterers"]["tissue_count"]
    assert [call[0] for call in layer.calls][1:] == [blood] * (1 if cache_static_blood else 2)
    assert layer.calls[0][0] >= static  # tissue plus layer and interface scatterers
    _n, origin, _, f0, baseline = layer.calls[0]
    assert f0 == protocol.center_frequency_hz and baseline == protocol.attenuation_db_cm_mhz
    assert torch.allclose(origin, torch.tensor([0.04, 0.04, -0.01], dtype=torch.float64))
    ratio = half.envelope.sum() / full.envelope.sum()
    assert 0.45 < float(ratio) < 0.55  # linear in amplitude (incoherent sums aside)
    shadow = half.metadata()["scatterers"]["scene"]["shadowing"]
    assert shadow["enabled"] and shadow["layer"] == "thorax"
    assert shadow["mean_factor_per_transmit"] == pytest.approx([0.5, 0.5])
    plain, _, _ = run_us(None)
    assert "shadowing" not in plain.metadata()["scatterers"].get("scene", {})
    assert "elevation" in plain.metadata()["engine"] and "transmit" in plain.metadata()["engine"]
    assert "Diverging" not in " ".join(plain.metadata()["assumptions"])


def test_standoff_defaults_to_the_thorax_gap_plus_wall_when_present():
    parts, _positions, peri = block("cpu")
    plain = PericardiumLayer(peri, parts.mesh_identity)
    thorax = ShadowLayer(peri, parts.mesh_identity, 1.0)
    assert USRenderer(1)._standoff(None) == (DEFAULT_STANDOFF_M, "default")
    assert USRenderer(1)._standoff(Scene([plain]))[0] == DEFAULT_STANDOFF_M
    standoff, source = USRenderer(1)._standoff(Scene([plain, thorax]))
    assert standoff == pytest.approx(0.04) and "thorax" in source
    assert USRenderer(1, apical_standoff_m=0.02)._standoff(Scene([thorax])) == (0.02, "explicit")


# ---------------------------------------------------------------- moving flow crops (Lagrangian)


def flow_frame(time_s, origin, shape, value, spacing=0.0015):
    from types import SimpleNamespace

    from cardioforger.imaging.frames import FlowField

    mask = np.ones(shape, dtype=bool)
    velocity = np.full((3, *shape), value, dtype=np.float32)
    return SimpleNamespace(
        flow=FlowField(time_s, velocity, mask, tuple(origin), spacing, f"s{time_s}")
    )


def test_lagrangian_common_grid_unions_moving_crops_and_passes_identical_grids_through():
    from cardioforger.imaging.mr.lagrangian import CommonFlowGrid

    same = CommonFlowGrid(
        [flow_frame(0.0, (0, 0, 0), (4, 4, 4), 1), flow_frame(1.0, (0, 0, 0), (4, 4, 4), 2)]
    )
    assert same.identical and same.shape == (4, 4, 4) and (same.velocity(1) == 2).all()
    a = flow_frame(0.0, (0.0, 0.0, 0.0), (4, 4, 4), 1.0)
    b = flow_frame(1.0, (0.0015 * 2, 0.0, -0.0015), (4, 4, 5), 2.0)  # shifted crop
    grid = CommonFlowGrid([a, b])
    assert not grid.identical and grid.shape == (6, 4, 5)
    assert grid.origin_m == pytest.approx((0.0, 0.0, -0.0015))
    va, vb = grid.velocity(0), grid.velocity(1)
    assert va.shape == vb.shape == (3, 6, 4, 5)
    assert (va[:, :4, :, 1:5] == 1).all() and va[:, 4:].sum() == 0 and va[..., 0].sum() == 0
    assert (vb[:, 2:6, :, 0:5] == 2).all() and vb[:, :2].sum() == 0
    assert grid.fluid_mask.sum() == 4 * 4 * 4 + 4 * 4 * 5 - 2 * 4 * 4
    with pytest.raises(ValueError, match="lattice"):
        CommonFlowGrid([a, flow_frame(1.0, (0.0004, 0, 0), (4, 4, 4), 1.0)])
    with pytest.raises(ValueError, match="spacing"):
        CommonFlowGrid([a, flow_frame(1.0, (0, 0, 0), (4, 4, 4), 1.0, spacing=0.002)])
