"""The merge of a heart with a chest (``anatomy.merged``): one entry, named errors (synthetic)."""

import json

import pytest

from cardioforger.anatomy import chest_registry, merged
from cardioforger.anatomy.model import AnatomicalModel

CASE = b"the case of this heart"
ASSET = b"the manifest of the chest asset"


def _sha(data):
    import hashlib

    return hashlib.sha256(data).hexdigest()


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A native case, a registered chest ``s0011`` with an asset manifest and a fitted folder."""
    case = tmp_path / "mechanics"
    case.mkdir()
    (case / "case.npz").write_bytes(CASE)
    asset = tmp_path / "asset"
    asset.mkdir()
    (asset / "manifest.json").write_bytes(ASSET)
    monkeypatch.setattr(chest_registry, "asset_path", lambda name, **kw: _named(name, asset))
    prepared = tmp_path / "prepared"
    prepared.mkdir()
    (prepared / "scene-ct_mr.json").write_text("{}")
    (prepared / "accommodation-ct_mr.json").write_text(
        json.dumps({"tubes": {"record": {"info": {"aorta_collar_mm": 25.0}}}})
    )
    document = {
        "format": "fitted-anatomical-model-v2",
        "identity": "model-identity",
        "fitted_positions": ["ct_mr"],
        "default_scenes": {"ct_mr": str(prepared / "scene-ct_mr.json")},
        "native": {
            "case_sha256": _sha(CASE),
            "heart_scale": None,
            "time_s": 0.252,
            "sweep_window_s": [0.2, 0.3],
        },
        "chest_asset": {"manifest_sha256": _sha(ASSET)},
        "chest_scale": {"format": "chest-similarity-v1", "scale": 1.111},
        "positions": {
            "ct_mr": {"accommodation": {"document": str(prepared / "accommodation-ct_mr.json")}}
        },
    }
    (prepared / "model.json").write_text("{}")
    state = {"document": document}

    class Loaded:
        @property
        def document(self):
            return state["document"]

    monkeypatch.setattr(AnatomicalModel, "load", classmethod(lambda cls, path: Loaded()))
    return type("World", (), {"case": case, "prepared": prepared, "state": state, "asset": asset})


def _named(name, asset):
    if not isinstance(name, str) or not name:
        raise chest_registry.ChestNotNamed("a chest must be named")
    return asset


def _merge(world, **kw):
    kw.setdefault("chest", "s0011")
    kw.setdefault("native_case", world.case)
    return merged.merged_scene(world.prepared, **kw)


def test_a_verified_scene_carries_the_identity_of_heart_chest_and_scales(world):
    scene = _merge(world)
    identity = scene.identity
    assert identity["heart_case_sha256"] == _sha(CASE) and identity["heart_scale"] == 1.0
    assert identity["chest"] == "s0011" and identity["chest_scale"] == 1.111
    assert identity["chest_asset_manifest_sha256"] == _sha(ASSET)
    assert (
        identity["model_identity"] == "model-identity" and len(identity["fit_config_sha256"]) == 64
    )
    assert _merge(world).identity == identity  # the same inputs, the same identity
    world.state["document"]["chest_scale"]["scale"] = 1.1
    assert _merge(world).identity["fit_config_sha256"] != identity["fit_config_sha256"]


def test_the_chest_has_to_be_named(world):
    for chest in (None, ""):
        with pytest.raises(merged.ChestNotNamed):
            _merge(world, chest=chest)
    with pytest.raises(TypeError):  # and there is no default to fall back to
        merged.merged_scene(world.prepared, native_case=world.case)
    with pytest.raises(merged.ChestNotNamed):
        merged.fit_arguments(world.case, "r", "o", chest=None, route=[], device="cuda:0", name="n")


@pytest.mark.parametrize("scale", [0.9, 0.95, 1.05])
def test_a_model_of_a_scaled_heart_is_refused(world, scale):
    world.state["document"]["native"]["heart_scale"] = scale
    with pytest.raises(merged.HeartScaleRefused, match=str(scale)):
        _merge(world)
    assert merged.require_scale(1.0) == 1.0 and merged.require_scale(None) == 1.0


def test_a_scaled_case_copy_is_refused_before_anything_is_fitted_or_loaded(world, tmp_path):
    (world.case.parent / "heart-scale.json").write_text(json.dumps({"scale": 0.9}))
    with pytest.raises(merged.HeartScaleRefused, match="scaled copy"):
        _merge(world)
    with pytest.raises(merged.HeartScaleRefused):
        merged.fit_arguments(world.case, "r", "o", chest="s0011", route=[], device="d", name="n")


def test_another_heart_or_another_chest_is_an_identity_mismatch(world):
    world.state["document"]["native"]["case_sha256"] = _sha(b"another heart")
    with pytest.raises(merged.IdentityMismatch, match="another heart"):
        _merge(world)
    world.state["document"]["native"]["case_sha256"] = _sha(CASE)
    world.state["document"]["chest_asset"]["manifest_sha256"] = _sha(b"another chest")
    with pytest.raises(merged.IdentityMismatch, match="another chest"):
        _merge(world)
    (world.asset / "manifest.json").write_bytes(b"the chest changed under its name")
    world.state["document"]["chest_asset"]["manifest_sha256"] = _sha(ASSET)
    with pytest.raises(merged.IdentityMismatch):  # the name is not the identity: the content is
        _merge(world)


@pytest.mark.parametrize("scale", [0.79, 1.21, 0.0])
def test_a_chest_scale_outside_the_rule_or_missing_is_refused(world, scale):
    world.state["document"]["chest_scale"]["scale"] = scale
    with pytest.raises(merged.ChestScaleRefused):
        _merge(world)
    del world.state["document"]["chest_scale"]
    with pytest.raises(merged.ChestScaleRefused, match="no chest scale"):
        _merge(world)


def test_a_model_of_both_positions_records_no_fitted_positions_and_is_merged(world):
    """A default fit (ct_mr and us) writes no ``fitted_positions``: both positions are the rule."""
    document = world.state["document"]
    del document["fitted_positions"]
    (world.prepared / "scene-us.json").write_text("{}")
    document["default_scenes"]["us"] = str(world.prepared / "scene-us.json")
    document["positions"]["us"] = {}
    scene = _merge(world)
    assert scene.position_scene("us") == world.prepared / "scene-us.json"
    assert scene.position_scene("ct_mr") == scene.scene_path
    # a ct_mr fit refuses the us scene by name, with the reason it records
    document["fitted_positions"] = ["ct_mr"]
    document["positions"].pop("us")
    document["positions_reason"] = "stopped after ct_mr"
    with pytest.raises(merged.FitMissing, match=r"no us position.*stopped after ct_mr"):
        _merge(world).position_scene("us")


def test_a_model_without_the_ct_mr_scene_or_a_layered_format_is_missing(world):
    world.state["document"]["fitted_positions"] = ["us"]
    with pytest.raises(merged.FitMissing, match="ct_mr"):
        _merge(world)
    world.state["document"]["fitted_positions"] = ["ct_mr"]
    world.state["document"]["format"] = "fitted-anatomical-model-v1"
    with pytest.raises(merged.FitMissing):
        _merge(world)
    world.state["document"]["format"] = "fitted-anatomical-model-v2"
    (world.prepared / "scene-ct_mr.json").unlink()
    with pytest.raises(merged.FitMissing, match="scene"):
        _merge(world)
    with pytest.raises(merged.FitMissing):
        merged.merged_scene(world.prepared / "nowhere", chest="s0011", native_case=world.case)


def test_a_model_whose_aortic_tube_records_no_collar_is_refused(world):
    record = world.prepared / "accommodation-ct_mr.json"
    record.write_text(json.dumps({"tubes": {"record": {"info": {"pulmonary_collar_mm": 20}}}}))
    with pytest.raises(merged.AorticCollarMissing, match="aorta_collar_mm"):
        _merge(world)
    record.write_text(json.dumps({}))
    with pytest.raises(merged.AorticCollarMissing):
        _merge(world)
    world.state["document"]["positions"]["ct_mr"] = {}
    with pytest.raises(merged.AorticCollarMissing, match="accommodation"):
        _merge(world)


def test_a_scene_layer_whose_root_has_no_collar_is_refused_not_left_with_its_wall():
    import torch

    from cardioforger.imaging.scene.anatomy_layered import LayeredAnatomyLayer

    class Lumen:
        lateral_triangles = proximal_triangles = distal_triangles = torch.zeros((1, 3), dtype=int)

    layer = object.__new__(LayeredAnatomyLayer)
    layer.device = "cpu"
    layer.__dict__["_root_lumens"] = {"aortic": Lumen}
    layer.__dict__["_root_reference"] = torch.zeros((4, 3))
    layer.scene = type("S", (), {"accommodation": None})()
    with pytest.raises(merged.AorticCollarMissing, match="second wall"):
        _ = layer._root_stations


def test_the_fit_command_has_the_chest_at_auto_and_no_heart_scale(world):
    arguments = merged.fit_arguments(
        world.case, "/run", "/out", chest="s0011", route=["--positions", "ct_mr"],
        device="cuda:0", name="n", template="/t.json",
    )  # fmt: skip
    assert arguments[0] == "fit-anatomy"
    assert arguments[arguments.index("--chest") + 1] == "s0011"
    assert arguments[arguments.index("--chest-scale") + 1] == "auto"
    assert not {"--scale", "--heart-scale", "--flow"} & set(arguments)
    assert merged.HEART_SCALE == 1.0 and merged.CHEST_SCALE_BOUNDS == (0.80, 1.20)
    identity = merged.inputs_identity(world.case, "s0011", ["--positions", "ct_mr"], "t")
    assert (
        identity["chest"]["asset_manifest_sha256"] == _sha(ASSET) and identity["heart_scale"] == 1.0
    )
