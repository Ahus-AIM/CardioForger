"""Pinned anatomy inputs and coordinate/ownership contracts, without patient fixtures."""

import json
from pathlib import Path

import numpy as np
import pytest
from test_chest_mesh import PLACEMENT, _synthetic

from cardioforger.anatomy import chest_labels, chest_mesh
from cardioforger.anatomy.context import AnatomyContext, create_contract


def context_fixture(tmp_path):
    _, _, _, _, _, _, _, _, _, grid = _synthetic(tmp_path)
    chest_mesh.pack(
        tmp_path / "chest.html.mesh.npz",
        tmp_path / "final.npz",
        tmp_path / "vessel_mesh.npz",
        PLACEMENT,
        tmp_path / "case.npz",
        grid,
        tmp_path / "packed",
        {"test": True},
    )
    chest_mesh.unpack(tmp_path / "packed", tmp_path / "case.npz", tmp_path / "chest")
    field = np.ones((9, 9, 9), np.uint16)
    field[3:6, 3:6, 3:6] = 2
    chest = chest_mesh.load(tmp_path / "chest")
    origin = chest.placement.heart_to_ct(np.zeros((1, 3)))[0] - 40
    chest_labels.pack(
        field,
        origin,
        10.0,
        {1: "Lung", 2: "Heart"},
        {1: "Lung", 2: "heart"},
        tmp_path / "labels",
        {"provenance": "synthetic nested boxes"},
    )
    return create_contract(
        tmp_path / "context.json",
        name="synthetic",
        chest=tmp_path / "chest",
        labels=tmp_path / "labels",
        case=tmp_path / "case.npz",
        provenance="synthetic only",
    )


def test_round_trip_coordinate_units_and_outside_coverage(tmp_path):
    context = context_fixture(tmp_path)
    native = np.array([[0.0, 0.0, 0.0], [0.001, -0.002, 0.003], [1.0, 2.0, 3.0]])
    np.testing.assert_allclose(context.to_native_m(context.to_ct_mm(native)), native, atol=1e-15)
    labels, inside = context.sample_labels(context.to_ct_mm(native))
    assert labels[0] == 2
    assert inside.tolist() == [True, True, False]
    assert context.metadata()["ownership"]["numerical_surround"].startswith("Labels 60/61")


def test_contract_is_immutable_and_detects_input_changes(tmp_path):
    context = context_fixture(tmp_path)
    with pytest.raises(FileExistsError, match="immutable"):
        create_contract(
            context.path,
            name="overwrite",
            chest="unused",
            labels="unused",
            case="unused",
            provenance="unused",
        )
    case = context.case.copy()
    case["initial_position"] = case["initial_position"].copy()
    case["initial_position"][0, 0] += 1e-4
    np.savez(context.input_path("case"), **case)
    with pytest.raises(ValueError, match="not the heart"):
        AnatomyContext.load(context.path)


def test_relative_paths_and_pinned_identity(tmp_path):
    context = context_fixture(tmp_path)
    spec = context.spec.copy()
    spec.update(
        {k: Path(spec[k]).relative_to(tmp_path).as_posix() for k in ("chest", "case", "labels")}
    )
    context.path.write_text(json.dumps(spec))
    assert AnatomyContext.load(context.path).identity == context.identity
    spec["identities"]["labels_decoded_sha256"] = "changed"
    context.path.write_text(json.dumps(spec))
    with pytest.raises(ValueError, match="pinned identities"):
        AnatomyContext.load(context.path)


def test_raw_context_cannot_select_an_independent_scanner_geometry(tmp_path):
    context = context_fixture(tmp_path)
    with pytest.raises(ValueError, match="AnatomicalModel"):
        context.scanner_spec(regions={}, provenance="test")


def test_placement_metadata_cannot_change_without_a_new_context(tmp_path):
    context = context_fixture(tmp_path)
    manifest = context.input_path("chest") / "manifest.json"
    value = json.loads(manifest.read_text())
    value["placement"]["scene_from_heart"]["translation_mm"][0] += 1.0
    manifest.write_text(json.dumps(value))
    with pytest.raises(ValueError, match="not the heart"):
        AnatomyContext.load(context.path)
