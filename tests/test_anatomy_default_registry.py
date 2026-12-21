"""The one place that names the default anatomical model and the inputs of a default fit."""

import json
from argparse import Namespace

import numpy as np
import pytest

from cardioforger.anatomy import fit as fit_module
from cardioforger.anatomy import model as model_module


def registry():
    return json.loads(model_module.DEFAULT_REGISTRY.read_text())


def test_the_default_is_one_v2_entry_and_the_v1_reference_is_not_the_default():
    models = registry()["models"]
    defaults = [entry for entry in models if entry.get("default")]
    assert len(defaults) == 1
    assert defaults[0]["name"] == "v2-root12-s090"
    assert "anatomy-v2-default" in defaults[0]["model"]
    reference = [e for e in models if e["name"] == registry()["v1_reference"]]
    assert len(reference) == 1 and not reference[0].get("default")
    assert "coronary-default" in reference[0]["model"]
    versions = {(e["case_fingerprint"], model_module.entry_version(e)) for e in models}
    assert len(versions) == len(models)  # an entry is selected by fingerprint and model version


def arguments(tmp_path, **values):
    base = {
        "case": tmp_path / "root12" / "mechanics",
        "run": tmp_path / "root12" / "run",
        "output": tmp_path / "fit",
        "asset": None,
        "chest": "s0011",
        "inherit_from": None,
    }
    return Namespace(**{**base, **values})


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    monkeypatch.setenv("CARDIOFORGER_ARTIFACTS", str(tmp_path / "artifacts"))
    # no chest pack unpacked: with one in the data root the asset is the pack's own directory
    # (``asset``, ``chest_imaging_pack.locate``), which is right but not what these tests pin
    monkeypatch.setenv("CARDIOFORGER_DATA", str(tmp_path / "data"))


def test_a_scaled_case_next_to_its_record_is_refused_by_name(tmp_path, artifacts):
    from cardioforger.anatomy.merged import HeartScaleRefused

    (tmp_path / "root12").mkdir()
    (tmp_path / "root12" / "heart-scale.json").write_text(json.dumps({"scale": 0.9}))
    with pytest.raises(HeartScaleRefused, match="scaled copy"):
        fit_module.resolve_inputs(arguments(tmp_path))


def test_the_fit_has_no_heart_scale_option_and_names_its_chest():
    import argparse

    parser = argparse.ArgumentParser()
    fit_module.add_arguments(parser)
    options = {option for action in parser._actions for option in action.option_strings}
    assert not options & {"--heart-scale", "--scale", "--flow"}
    assert {"--chest", "--chest-scale"} <= options


def test_a_case_with_nothing_asked_for_keeps_the_heart_at_one_and_scales_the_chest(
    tmp_path, artifacts
):
    # Scale selection needs no installed chest. Asset discovery is tested separately.
    asset = tmp_path / "asset"
    asset.mkdir()
    options = dict(chest=None, asset=asset)
    inputs = fit_module.resolve_inputs(arguments(tmp_path, **options))
    assert inputs["chest_scale"] == "auto" and "heart_scale" not in inputs
    assert inputs["case"] == tmp_path / "root12" / "mechanics"
    given = fit_module.resolve_inputs(arguments(tmp_path, chest_scale="1.05", **options))
    assert given["chest_scale"] == "1.05"


def _fake_registry(tmp_path, monkeypatch, first, second):
    """Two entries of one native case (v1 and v2) and one v1-only case, with their model files."""
    artifacts = tmp_path / "artifacts"
    monkeypatch.setenv("CARDIOFORGER_ARTIFACTS", str(artifacts))
    entries = []
    for name, version, fingerprint, default in (
        ("v2-new", 2, first, True),
        ("v1-old", 1, first, False),
        ("v1-only", 1, second, False),
    ):
        folder = artifacts / name
        folder.mkdir(parents=True)
        (folder / "context.json").write_text(
            json.dumps({"identities": {"case_fingerprint": fingerprint}})
        )
        (folder / "model.json").write_text(
            json.dumps({"context": "context.json", "pericardium": {"policy": "normal-envelope-v1"}})
        )
        entries.append(
            {"name": name, "model_version": version, "case_fingerprint": fingerprint,
             "model": f"{name}/model.json", "default": default}
        )  # fmt: skip
    registry = tmp_path / "registry.json"
    registry.write_text(json.dumps({"models": entries}))
    monkeypatch.setattr(model_module, "DEFAULT_REGISTRY", registry)
    return artifacts


def test_a_case_with_a_v1_and_a_v2_model_is_not_ambiguous_and_v1_is_pinned(tmp_path, monkeypatch):
    from cardioforger.anatomy import chest_mesh

    a, b = tmp_path / "a.npz", tmp_path / "b.npz"
    arrays = dict(
        cells=np.arange(4)[None],
        triangles=np.arange(3)[None],
        surface_ids=np.array([132]),
        parameters=np.zeros((1, 11)),
    )
    first = dict(arrays, initial_position=np.eye(4, 3))
    second = dict(arrays, initial_position=2 * np.eye(4, 3))
    np.savez(a, **first)
    np.savez(b, **second)
    artifacts = _fake_registry(
        tmp_path,
        monkeypatch,
        chest_mesh.case_fingerprint(first),
        chest_mesh.case_fingerprint(second),
    )
    assert model_module.default_model_path() == artifacts / "v2-new" / "model.json"
    assert model_module.default_model_path(case_path=a) == artifacts / "v2-new" / "model.json"
    assert (
        model_module.default_model_path(case_path=a, version=1) == artifacts / "v1-old/model.json"
    )
    assert model_module.default_model_path(case_path=b) == artifacts / "v1-only" / "model.json"
    assert model_module.named_model_path("v1-old") == artifacts / "v1-old" / "model.json"
    with pytest.raises(ValueError, match="No unique prepared default"):
        model_module.default_model_path(case_path=b, version=2)
    with pytest.raises(ValueError, match="no unique entry"):
        model_module.named_model_path("nobody")
