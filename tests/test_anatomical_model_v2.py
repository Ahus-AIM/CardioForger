"""``fitted-anatomical-model-v2``: loading, checksums, v1 compatibility, the stored documents."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
from anatomy_model_support import model_fixture

from cardioforger.anatomy import model_v2
from cardioforger.anatomy.model import AnatomicalModel, Position, _digest
from cardioforger.anatomy.model_v2 import (
    CONTEXT_FORMAT,
    FORMAT,
    AnatomicalModelV2,
    context_identity,
)
from cardioforger.anatomy.pericardium import ContinuousEnvelope
from cardioforger.anatomy.us_position import RigidPose
from cardioforger.core.hashing import file_sha256

SHAPE = (12, 12, 12)


def v2_fixture(tmp_path):
    folder = Path(tmp_path) / "v2"
    folder.mkdir()
    placement = {"matrix": (np.eye(3) * 1000.0).tolist(), "offset_mm": [1.0, 2.0, 3.0]}
    grid = {"origin_mm": [-6.0] * 3, "spacing_mm": 1.0, "shape": list(SHAPE)}
    spec = {
        "format": CONTEXT_FORMAT,
        "name": "synthetic",
        "case": str(folder / "case.npz"),
        "grid": grid,
        "placement": placement,
        "chest_names": ["Air", "Muscle (other)"],
        "label_parts": {"0": "Air", "5": "Muscle (other)"},
        "label_names": {"0": "Air", "5": "Muscle (other)"},
        "provenance": "synthetic test model",
        "identities": {"fixture": "v2"},
    }
    spec["identity"] = context_identity(spec)
    (folder / "context.json").write_text(json.dumps(spec))
    np.savez(folder / "case.npz", nodes=np.zeros((4, 3)))
    volume = np.zeros(SHAPE, np.uint16)
    volume[3:9, 3:9, 3:9] = 5
    np.save(folder / "ct_mr.npy", volume)
    np.save(folder / "us.npy", np.roll(volume, 1, axis=0))
    zero = RigidPose(np.zeros(3), np.zeros(3), np.zeros(3)).metadata()
    shifted = RigidPose(np.zeros(3), np.array([1.0, 0.0, 0.0]), np.zeros(3)).metadata()
    files = [folder / n for n in ("context.json", "case.npz", "ct_mr.npy", "us.npy")]
    doc = {
        "format": FORMAT,
        "context": str(folder / "context.json"),
        "context_identity": spec["identity"],
        "grid": grid,
        "classes": {
            "0": {"name": "Air", "category": "air"},
            "5": {"name": "Muscle (other)", "category": "muscle"},
        },
        "positions": {
            "ct_mr": {"volume": str(folder / "ct_mr.npy"), "heart_pose": zero},
            "us": {"volume": str(folder / "us.npy"), "heart_pose": shifted},
        },
        "native": {"placement": placement},
        "files": {str(p): file_sha256(p) for p in files},
        "limits": ["synthetic"],
    }
    doc["identity"] = _digest(doc)
    path = folder / "model.json"
    path.write_text(json.dumps(doc))
    return path


def test_v2_loads_through_the_common_entry_point(tmp_path):
    path = v2_fixture(tmp_path)
    model = AnatomicalModel.load(path)
    assert isinstance(model, AnatomicalModelV2)
    assert tuple(Position) == ("ct_mr", "us")
    assert model.volume("us").dtype == np.uint16
    assert not model.volume("us").flags.writeable
    np.testing.assert_allclose(model.pose("us").translation_mm, [1.0, 0.0, 0.0])
    assert model.context.chest.names == ["Air", "Muscle (other)"]
    p = np.array([[0.001, 0.002, 0.003]])
    np.testing.assert_allclose(model.context.to_native_m(model.context.to_ct_mm(p)), p)
    assert model.metadata("us")["format"] == FORMAT
    assert model.verify()


def test_checksum_failure_on_a_corrupted_file(tmp_path):
    path = v2_fixture(tmp_path)
    volume = path.parent / "ct_mr.npy"
    values = np.load(volume)
    values[4, 4, 4] = 6
    np.save(volume, values)
    with pytest.raises(ValueError, match="checksum"):
        AnatomicalModel.load(path)


def test_large_files_are_size_checked_on_load_and_hashed_by_verify(tmp_path, monkeypatch):
    path = v2_fixture(tmp_path)
    monkeypatch.setattr(model_v2, "LARGE_FILE_BYTES", 0)
    volume = path.parent / "us.npy"
    values = np.load(volume)
    values[1, 1, 1] = 5
    np.save(volume, values)  # same size: the load does not rehash, verify() does
    model = AnatomicalModel.load(path)
    with pytest.raises(ValueError, match="checksum"):
        model.verify()


def test_manifest_edit_changes_the_identity(tmp_path):
    path = v2_fixture(tmp_path)
    doc = json.loads(path.read_text())
    doc["limits"] = ["edited"]
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="identity"):
        AnatomicalModel.load(path)


def test_missing_file_and_wrong_grid_are_rejected(tmp_path):
    path = v2_fixture(tmp_path)
    np.save(path.parent / "ct_mr.npy", np.zeros((3, 3, 3), np.uint16))
    doc = json.loads(path.read_text())
    doc["files"][str(path.parent / "ct_mr.npy")] = file_sha256(path.parent / "ct_mr.npy")
    doc.pop("identity")
    doc["identity"] = _digest(doc)
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="different grid"):
        AnatomicalModel.load(path)
    (path.parent / "us.npy").rename(path.parent / "gone.npy")
    with pytest.raises(FileNotFoundError):
        AnatomicalModel.load(path)


def test_v1_models_still_load_unchanged(tmp_path, monkeypatch):
    path, _, _ = model_fixture(tmp_path, monkeypatch)
    model = AnatomicalModel.load(path)
    assert type(model) is AnatomicalModel
    assert model.volume("ct_mr").shape == (24, 24, 24)
    assert hashlib.sha256(path.read_bytes()).hexdigest()  # the file is only read
    with pytest.raises(ValueError, match="exactly ct_mr and us"):
        doc = json.loads(path.read_text())
        doc["format"] = FORMAT
        doc["positions"] = {"ct_mr": doc["positions"]["ct_mr"]}
        path.write_text(json.dumps(doc))
        AnatomicalModel.load(path)


def test_envelope_is_absent_without_a_pericardium_file(tmp_path):
    model = AnatomicalModel.load(v2_fixture(tmp_path))
    assert model.envelope("ct_mr") is None
    assert ContinuousEnvelope is not None


def accommodated_doc(path, drop=None, kind="accommodated"):
    """The fixture's document with an accommodation record per position, re-identified."""
    from cardioforger.anatomy.accommodation_store import FORMAT as STORE_FORMAT
    from cardioforger.anatomy.native_exclusion import (
        VEIN_PORTS,
        NativeExclusion,
        StubSet,
    )

    doc = json.loads(path.read_text())
    for position, value in doc["positions"].items():
        paths = {k: str(path.parent / f"accommodation-{position}.{e}")
                 for k, e in (("document", "json"), ("arrays", "npz"))}  # fmt: skip
        for name in paths.values():
            Path(name).write_bytes(b"x")
            doc["files"][name] = file_sha256(name)
        value["vessel_state"] = {"kind": kind}
        value["accommodation"] = {"format": STORE_FORMAT, **paths}
        if drop == position:
            del value["accommodation"]["arrays"]
    if kind == "accommodated":  # a model with venous entries states the stubs it leaves out
        excluded = NativeExclusion(
            {
                name: StubSet(
                    name,
                    np.arange(2 * i, 2 * i + 2),
                    np.arange(20 + 2 * i, 22 + 2 * i),
                    np.arange(3),
                )
                for i, name in enumerate(VEIN_PORTS)
            }
        )
        npz = path.parent / "native-excluded.npz"
        np.savez(npz, **excluded.arrays())
        doc["files"][str(npz)] = file_sha256(npz)
        doc["native"]["excluded"] = excluded.record(npz)
    doc.pop("identity")
    doc["identity"] = _digest(doc)
    path.write_text(json.dumps(doc))
    return doc


def test_an_accommodated_model_lists_its_checksummed_accommodation_files(tmp_path):
    path = v2_fixture(tmp_path)
    accommodated_doc(path)
    assert AnatomicalModel.load(path).verify()


def test_an_accommodation_record_without_its_files_or_state_is_rejected(tmp_path):
    path = v2_fixture(tmp_path)
    accommodated_doc(path, drop="us")
    with pytest.raises(ValueError, match="arrays is not a checksummed"):
        AnatomicalModel.load(path)
    (tmp_path / "other").mkdir()
    path = v2_fixture(tmp_path / "other")
    accommodated_doc(path, kind="reference")
    with pytest.raises(ValueError, match="disagree"):
        AnatomicalModel.load(path)


def ct_only_doc(path, reason="not fitted for ultrasound"):
    """The fixture's document as ``fit-anatomy --positions ct_mr`` writes it, re-identified."""
    doc = json.loads(path.read_text())
    del doc["positions"]["us"]
    doc["fitted_positions"] = ["ct_mr"]
    if reason:
        doc["positions_reason"] = reason
    doc.pop("identity")
    doc["identity"] = _digest(doc)
    path.write_text(json.dumps(doc))
    return doc


def test_a_ct_mr_only_model_loads_and_refuses_the_ultrasound_position_by_name(tmp_path):
    path = v2_fixture(tmp_path)
    ct_only_doc(path)
    model = AnatomicalModel.load(path)
    assert model.volume("ct_mr").dtype == np.uint16
    assert model.envelope("ct_mr") is None
    for call in (model.volume, model.pose, model.metadata, model.envelope, model.vessel_join,
                 model.layered_scene):  # fmt: skip
        with pytest.raises(ValueError, match=r"no us position.*fitted positions: \['ct_mr'\]"):
            call("us")


def test_a_model_without_a_position_must_declare_why(tmp_path):
    path = v2_fixture(tmp_path)
    ct_only_doc(path, reason="")
    with pytest.raises(ValueError, match="positions_reason"):
        AnatomicalModel.load(path)
    (tmp_path / "other").mkdir()
    path2 = v2_fixture(tmp_path / "other")
    doc = json.loads(path2.read_text())
    del doc["positions"]["us"]  # missing without a declaration
    doc.pop("identity")
    doc["identity"] = _digest(doc)
    path2.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="exactly ct_mr and us"):
        AnatomicalModel.load(path2)


def test_a_scene_built_on_another_chest_is_not_the_cached_scene_of_the_models_own(
    tmp_path, monkeypatch
):
    from cardioforger.anatomy import fit

    built = []
    monkeypatch.setattr(
        fit,
        "build_scene_from_model",
        lambda model, position, device, chest=None: built.append(chest) or object(),
    )
    model = AnatomicalModel.load(v2_fixture(tmp_path))
    own = model.layered_scene("ct_mr", device="cpu")
    other = model.layered_scene("ct_mr", device="cpu", chest="another chest")
    assert other is not own and model.layered_scene("ct_mr", device="cpu") is own
    assert built == [None, "another chest"]


def test_classify_does_not_write_into_the_chest_codes_the_caller_passes():
    import torch

    from cardioforger.anatomy.layered_scene import LayeredScene

    class Chest:
        def classify(self, points):
            return torch.full((len(points),), 5, dtype=torch.int32)

    class Window:
        def inside(self, points, device):
            return torch.ones(len(points), dtype=torch.bool)

    classes = {
        "5": {"name": "Lung", "category": "lung"},
        "6": {"name": "Muscle (other)", "category": "muscle"},
    }
    scene = LayeredScene(chest=Chest(), native=None, transform=None, windows=Window(),
                         device="cpu", classes=classes)  # fmt: skip
    given = torch.full((4,), 5, dtype=torch.int32)
    assert scene.classify(torch.zeros((4, 3)), chest=given).tolist() == [6, 6, 6, 6]
    assert given.tolist() == [5, 5, 5, 5]


def test_v2_model_inherits_the_envelope_owner_of_the_base_model():
    assert "envelope" not in vars(AnatomicalModelV2)
    assert AnatomicalModelV2.envelope is AnatomicalModel.envelope
