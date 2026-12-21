"""Anatomical diagnostics distinguish unknown coverage, construction and native tissue."""

import base64
import io

import numpy as np
import pytest
from test_anatomy_context import context_fixture

from cardioforger.diagnostics.anatomy_review import (
    CONSTRUCTION,
    UNKNOWN,
    _cavity_polygons,
    _encode_ids,
    _polydata,
    audit_frame,
    plane,
    render_sections,
    tissue_table,
)


def test_id_png_round_trip_retains_all_semantic_ids():
    Image = pytest.importorskip("PIL.Image")
    values = np.array([[0, 1, 1060], [2131, CONSTRUCTION, UNKNOWN]], dtype=np.uint16)
    raw = base64.b64decode(_encode_ids(values).split(",", 1)[1])
    rgb = np.array(Image.open(io.BytesIO(raw))).astype(np.uint16)
    np.testing.assert_array_equal(rgb[..., 0] + rgb[..., 1] * 256, values)


def test_open_cut_is_reported_and_never_artificially_closed():
    pytest.importorskip("pyvista")
    mesh = _polydata(
        np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 1.0], [0.0, 1.0, 1.0]]), np.array([[0, 1, 2]])
    )
    view = plane("test", [0, 0, 0], [1, 0, 0], [0, 1, 0], 10, group="test", note="synthetic")
    loops, count = _cavity_polygons(mesh, view)
    assert not loops
    assert count > 0


def test_signed_tetrahedron_audit_detects_orientation_reversal(tmp_path):
    context = context_fixture(tmp_path)
    pos = context.case["initial_position"].copy()
    frame = {"position": pos, "time_s": 0.2}
    assert audit_frame(context, frame)["orientation_reversals"] == 0
    a, b = context.case["cells"][0, :2]
    pos[[a, b]] = pos[[b, a]]
    assert audit_frame(context, frame)["orientation_reversals"] == 1


def test_construction_labels_are_not_displayed_as_donor_heart(tmp_path):
    table = tissue_table(context_fixture(tmp_path))
    assert 2 not in table
    assert "construction" in table[CONSTRUCTION]["name"]
    assert table[UNKNOWN]["owner"].startswith("unknown")


def test_native_section_owns_source_lung_and_localizes_conflict(tmp_path):
    pytest.importorskip("pyvista")
    Image = pytest.importorskip("PIL.Image")
    from cardioforger.imaging.parts import CHAMBER_SURFACES

    context = context_fixture(tmp_path)
    context.case["parameters"][:, 10] = 30
    context.labels.names[1] = "Upper lobe of lung L"
    # Put all source voxels in lung: the native tetrahedron must still win visibly.
    context.labels.labels[:] = 1
    # Synthetic cube cavity repeated per chamber, all use the same closed surface.
    triangles = context.case["triangles"].copy()
    context.case["triangles"] = np.concatenate([triangles] * 4)
    context.case["surface_ids"] = np.repeat(list(CHAMBER_SURFACES.values()), len(triangles))
    origin = context.to_ct_mm(context.case["initial_position"])[context.case["cells"][0]].mean(0)
    view = plane("test", origin, [1, 0, 0], [0, 1, 0], 70, group="test", note="synthetic")
    entry = render_sections(context, {"position": context.case["initial_position"]}, [view], 128)[0]
    raw = base64.b64decode(entry["ids"].split(",", 1)[1])
    rgb = np.array(Image.open(io.BytesIO(raw))).astype(np.uint16)
    ids = rgb[..., 0] + 256 * rgb[..., 1]
    assert 1030 in ids
    assert entry["checks"]["potential_lung_bone_conflict_pixels"] > 0
    assert entry["checks"]["pixel_spacing_mm"] == 70 / 128
