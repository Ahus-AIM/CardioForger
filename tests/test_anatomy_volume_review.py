"""Grouped colors, categorical volume composition and unknown coverage."""

import numpy as np
import pytest

from cardioforger.diagnostics.anatomy_palette import grouped_palette
from cardioforger.diagnostics.anatomy_review import native_blood_entry, tissue_table
from cardioforger.diagnostics.anatomy_volume_review import _sample_tetrahedra, sample


def test_categories_unify_blood_provenance_and_separate_tissue_types():
    table = grouped_palette(
        {
            2175: {"name": "Native aortic root lumen"},
            307: {"name": "blood: aorta lumen"},
            1030: {"name": "Native myocardium"},
            63: {"name": "Upper lobe of lung L"},
            27: {"name": "Rib 1"},
        }
    )
    assert table[2175]["category"] == table[307]["category"] == "blood"
    assert table[2175]["color"] != table[307]["color"]
    assert table[1030]["category"] == "cardiac_muscle"
    assert table[63]["category"] == "lung"
    assert table[27]["category"] == "bone"
    assert abs(table[2175]["hue"] - table[307]["hue"]) < 28


@pytest.mark.parametrize("label", [38, 39])
def test_numerical_closure_and_stub_are_explicit_blood_not_tissue(label):
    from types import SimpleNamespace

    context = SimpleNamespace(labels=SimpleNamespace(names={}, parts={}))
    entry = tissue_table(context)[1000 + label]
    assert entry["material_role"] == "blood"
    assert entry["category"] == "blood"
    assert entry["source_mesh_label"] == label
    assert "Blood passage" in entry["name"]
    renamed = {**native_blood_entry(label), "name": "solid numerical closure / truncated vessel"}
    assert grouped_palette({1000 + label: renamed})[1000 + label]["category"] == "blood"


def test_outside_volume_is_unknown_not_a_clamped_edge():
    field = np.full((4, 4, 4), 307, np.uint16)
    got = sample(
        field, np.zeros(3), 1.0, np.array([[1.0, 1.0, 1.0], [-10.0, 1.0, 1.0], [6.0, 1.0, 1.0]])
    )
    np.testing.assert_array_equal(got, [307, 65535, 65535])


def test_nearest_voxel_ties_match_browser_upper_centre():
    field = np.arange(8, dtype=np.uint16).reshape(2, 2, 2)
    assert sample(field, np.zeros(3), 1.0, np.array([[0.5, 0.5, 0.5]]))[0] == 7


def test_volume_probe_preserves_cell_labels_and_categorical_coverage():
    pytest.importorskip("pyvista")
    points = np.array([[0.0, 0.0, 0.0], [3.0, 0.0, 0.0], [0.0, 3.0, 0.0], [0.0, 0.0, 3.0]])
    region, ids, valid = _sample_tetrahedra(
        points,
        np.array([[0, 1, 2, 3]]),
        np.array([1030]),
        np.full(3, -0.25),
        0.5,
        np.array([9, 9, 9]),
    )
    assert np.count_nonzero(valid) > 0
    assert np.all(ids[valid] == 1030)
    field = np.zeros((9, 9, 9), np.uint16)
    field[region][valid] = ids[valid]
    assert np.any(field == 1030)
