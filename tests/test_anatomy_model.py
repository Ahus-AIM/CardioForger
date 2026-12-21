import json
from pathlib import Path

import numpy as np
import pytest
from anatomy_model_support import model_fixture

from cardioforger.anatomy.model import AnatomicalModel, Position


def test_only_two_positions_and_one_readonly_model(tmp_path, monkeypatch):
    path, _, _ = model_fixture(tmp_path, monkeypatch)
    model = AnatomicalModel.load(path)
    assert tuple(Position) == ("ct_mr", "us")
    for position in Position:
        p = np.array([[0.001, 0.002, 0.003]])
        np.testing.assert_allclose(
            model.volume_to_native(model.native_to_volume(p, position), position), p
        )
        assert not model.volume(position).flags.writeable
    for alternative in ("reference", "analytic", "apical", "inward", "behind_heart"):
        with pytest.raises(ValueError):
            model.volume(alternative)


def test_source_bytes_are_not_rehashed_but_volume_shape_is_checked(tmp_path, monkeypatch):
    path, _, _ = model_fixture(tmp_path, monkeypatch)
    volume = path.parent / "us.npy"
    values = np.load(volume)
    values[10, 10, 10] = 27
    np.save(volume, values)
    model = AnatomicalModel.load(path)
    assert model.volume("us")[10, 10, 10] == 27
    np.save(volume, values[:4])
    with pytest.raises(ValueError, match="different grid"):
        AnatomicalModel.load(path)


def test_manifest_with_a_third_position_is_rejected(tmp_path, monkeypatch):
    path, _, _ = model_fixture(tmp_path, monkeypatch)
    doc = json.loads(path.read_text())
    doc["positions"]["probe_contact"] = doc["positions"]["us"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="exactly ct_mr and us"):
        AnatomicalModel.load(path)


def test_resolving_model_metadata_does_not_load_fitted_geometry(tmp_path, monkeypatch):
    from cardioforger.anatomy.context import AnatomyContext

    path, _, _ = model_fixture(tmp_path, monkeypatch)
    monkeypatch.setattr(AnatomyContext, "load", lambda *args: pytest.fail("eager geometry load"))
    model = AnatomicalModel.load(path)
    assert model.dependencies()
    assert model.volume("ct_mr").shape == (24, 24, 24)


def test_patient_axes_use_rigid_contract_without_loading_dense_context(tmp_path, monkeypatch):
    from scipy.spatial.transform import Rotation

    path, _, _ = model_fixture(tmp_path, monkeypatch)
    ct = Rotation.from_euler("z", 23, degrees=True).as_matrix()
    heart = Rotation.from_euler("x", -37, degrees=True).as_matrix()
    placement = {
        "scene_from_ct": {"rotation": ct.tolist(), "translation_mm": [123, 456, -234]},
        "scene_from_heart": {"rotation": heart.tolist(), "translation_mm": [-31, 73, 47]},
    }
    (path.parent / "chest/placement.json").write_text(json.dumps(placement))
    model = AnatomicalModel.load(path)
    # Invert independently through the forward rigid transforms; translation has no effect.
    for direction in np.eye(3):
        native = model.patient_direction_to_native(direction)
        assert native @ heart @ ct.T == pytest.approx(direction, abs=1e-14)
        assert np.linalg.norm(native) == pytest.approx(1)
    assert model._context is None
    with pytest.raises(ValueError, match="nonzero"):
        model.patient_direction_to_native((0, 0, 0))


def _relative_copy(tmp_path, monkeypatch):
    from cardioforger.anatomy.model import relative_document

    path, _, _ = model_fixture(tmp_path, monkeypatch)
    doc = relative_document(json.loads(path.read_text()), path.parent, tmp_path)
    assert doc["positions"]["us"]["volume"] == "us.npy" and "context.json" in doc["files"]
    path.write_text(json.dumps(doc))
    return path


def _assert_absolute_and_present(model, base):
    doc = model.document
    paths = [doc["context"], *doc["files"], *(p["volume"] for p in doc["positions"].values())]
    for name in paths:
        assert Path(name).is_absolute() and Path(name).is_relative_to(base) and Path(name).exists()
    assert doc["classes"]["0"]["name"] == "Air"  # names that are not paths stay unchanged


def test_relative_model_loads_absolute_from_any_cwd_and_any_copy(tmp_path, monkeypatch):
    import shutil

    path = _relative_copy(tmp_path, monkeypatch)
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)
    model = AnatomicalModel.load(path)
    _assert_absolute_and_present(model, path.parent)
    assert model.identity == json.loads(path.read_text())["identity"]
    copy = tmp_path / "copied"
    shutil.copytree(path.parent, copy)
    _assert_absolute_and_present(AnatomicalModel.load(copy / "model.json"), copy)


def test_pinned_us_transport_controls_are_validated(tmp_path, monkeypatch):
    from cardioforger.anatomy.model import _digest, us_transport_controls
    from cardioforger.core.hashing import file_sha256

    path, _, _ = model_fixture(tmp_path, monkeypatch)
    controls = path.parent / "transport-controls.npz"
    np.savez(controls, inverse_displacement_mm=np.zeros((2, 2, 2, 3)))
    grid = {"origin_mm": [0.0, 0.0, 0.0], "spacing_mm": 2.0, "shape": [2, 2, 2]}
    doc = json.loads(path.read_text())
    entry = {"path": str(controls), "sha256": file_sha256(controls), "grid": grid}
    for listed, loads in ((False, False), (True, True)):
        doc["positions"]["us"]["transport_controls"] = entry
        if listed:
            doc["files"][str(controls)] = entry["sha256"]
        doc["identity"] = _digest({k: v for k, v in doc.items() if k != "identity"})
        path.write_text(json.dumps(doc))
        if not loads:
            with pytest.raises(ValueError, match="transport controls"):
                AnatomicalModel.load(path)
    model = AnatomicalModel.load(path)
    assert us_transport_controls(model.document, path.parent) == entry


def test_rendered_view_is_the_owner_query_at_voxel_centres():
    from cardioforger.anatomy.model import rendered
    from cardioforger.anatomy.pericardium import ContinuousEnvelope, ReferenceSpec

    labels = np.full((8, 8, 8), 103, np.uint16)
    background = np.full((4, 4, 4), 1031, np.uint16)
    eligible = np.zeros((4, 4, 4), bool)
    eligible[0] = True
    level = np.full((4, 4, 4), 100.0, np.float32)
    level[0, :2] = -1.0  # below the epicardial fat level
    owner = ContinuousEnvelope(
        background,
        eligible,
        level,
        np.zeros_like(level),
        np.array([2.0, 2, 2]),
        1.0,
        1.0,
        ReferenceSpec(),
    )
    seen, box = rendered(labels, owner)
    assert box == (slice(2, 6),) * 3
    assert (seen[2, 2:4, 2:6] == 2001).all() and (seen[2, 4:6, 2:6] == 1031).all()
    assert (seen[3:6, 2:6, 2:6] == 1031).all() and (seen[:2] == 103).all()
    centres = np.argwhere(np.ones((4, 4, 4), bool)) + 2
    np.testing.assert_array_equal(seen[box].ravel(), owner.query(centres))
    np.testing.assert_array_equal(rendered(labels)[0], labels)


def test_a_recorded_text_that_is_too_long_for_a_file_name_is_not_a_path(tmp_path):
    """The fit records why a collar was refused (``pulmonary_collar_search``): a sentence of more
    than 255 characters with a dot in it. The loader must read it as the text it is."""
    from cardioforger.anatomy.model import absolute_document, relative_document

    text = "no hand-over station meets the clearance: 0.67 mm short after the repairs; " + "x" * 300
    assert len(text) > 300 and "." in text
    (tmp_path / "volume.npy").write_bytes(b"")
    doc = {"search": [{"reason": text}], "volume": "volume.npy", text: 1}
    loaded = absolute_document(doc, tmp_path)
    assert loaded["search"][0]["reason"] == text and text in loaded  # unchanged, no OSError
    assert loaded["volume"] == str(
        (tmp_path / "volume.npy").resolve()
    )  # a real path still resolves
    absolute = {"a": "/" + text, "volume": str((tmp_path / "volume.npy").resolve())}
    written = relative_document(absolute, tmp_path, tmp_path)
    assert written["a"] == "/" + text and written["volume"] == "volume.npy"
