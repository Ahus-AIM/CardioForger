"""LA-aortic root apposition band: mesh helpers, remeshing and plumbing."""

import json

import numpy as np
import pytest

from cardioforger.core import default_stack, la_apposition, main_model
from cardioforger.core import main_preparation as preparation

# Kuhn subdivision of the unit cube (corner id = x + 2y + 4z): six tetrahedra on 0 -> 7.
KUHN = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
CORNERS = np.array([[i & 1, (i >> 1) & 1, (i >> 2) & 1] for i in range(8)], float)


def volumes(x, cells):
    a, b, c, d = (x[cells[:, k]] for k in range(4))
    return np.einsum("ij,ij->i", np.cross(b - a, c - a), d - a) / 6


def cube_mesh(centre=False, size_m=0.01):
    """A cube as ``mesh`` dict (metres): 6 Kuhn tets, or 12 tets coned from a center node."""
    x, cells = CORNERS.copy(), KUHN.copy()
    fix = volumes(x, cells) < 0
    cells[fix] = cells[fix][:, [0, 2, 1, 3]]
    if centre:
        faces, _, nb = la_apposition.face_neighbours(cells)
        boundary = faces[nb < 0]
        x = np.vstack([x, [[0.5, 0.5, 0.5]]])
        cone = np.c_[boundary, np.full(len(boundary), 8)]
        flip = volumes(x, cone) < 0
        cone[flip] = cone[flip][:, [0, 2, 1, 3]]
        cells = cone
    x = x * size_m
    states = {name: x.copy() for name in ("original", "unloaded", "inflated")}
    n = len(cells)
    return {
        "states": states,
        "cells": cells,
        "labels": np.full(n, la_apposition.BAND),
        "bases": np.tile(np.eye(3), (n, 1, 1)),
        "markers": np.zeros(len(x), np.int32),
        "cell_map": np.arange(n),
    }


def test_constants():
    assert la_apposition.ROOT8_BAND_SLIVER_RATE == 15 / 618
    assert la_apposition.DISPLACED_MM == 0.5
    assert la_apposition.SUFFIX == "+la-apposition-v1"
    assert (la_apposition.WALL, la_apposition.BAND, la_apposition.LA) == (40, 41, 33)


def test_with_suffix_is_idempotent():
    once = la_apposition._with_suffix("x")
    assert once == "x" + la_apposition.SUFFIX
    assert la_apposition._with_suffix(once) == once


def test_face_neighbours_two_tetrahedra_sharing_a_face():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    faces, owner, nb = la_apposition.face_neighbours(cells)
    assert faces.shape == (8, 3)
    np.testing.assert_array_equal(owner, [0] * 4 + [1] * 4)
    shared = [i for i in range(8) if nb[i] >= 0]
    assert len(shared) == 2
    for i in shared:
        assert sorted(faces[i]) == [1, 2, 3]
        assert nb[i] == 1 - owner[i]
    assert (nb[[i for i in range(8) if i not in shared]] == -1).all()
    assert (nb >= 0).sum() == 2 and (nb == -1).sum() == 6


def test_separate_contact_splits_only_wall_la_nodes():
    # wall A (0,1,2,3), LA B (1,2,3,4), other C (3,5,6,7) touching node 3 only.
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [3, 5, 6, 7]])
    labels = np.array([la_apposition.WALL, la_apposition.LA, 50])
    x = np.random.default_rng(0).random((8, 3))
    states = {"original": x.copy(), "inflated": x * 2}
    out, new_states, split, contact = la_apposition.separate_contact(cells, labels, states)
    # Nodes 1 and 2 are exactly {33, 40}; node 3 is also in the other cell, node 0 wall only.
    np.testing.assert_array_equal(split, [1, 2])
    assert len(split) == 2
    np.testing.assert_array_equal(out[0], [0, 8, 9, 3])
    np.testing.assert_array_equal(out[1:], cells[1:])
    for key, y in states.items():
        assert new_states[key].shape == (10, 3)
        np.testing.assert_array_equal(new_states[key][:8], y)
        np.testing.assert_array_equal(new_states[key][8:], y[[1, 2]])
    assert len(contact) == 1
    assert sorted(contact[0]) == [3, 8, 9]


def test_lumen_follows_the_wall_copies_after_separation():
    # wall A (0,1,2,3) with lumen face (0,1,2) on a one-cell-thick wall: nodes 1 and 2 are
    # also LA nodes (cell B), so they are split and the lumen must take the wall copies.
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [3, 5, 6, 7]])
    labels = np.array([la_apposition.WALL, la_apposition.LA, 50])
    x = np.random.default_rng(0).random((8, 3))
    out, _, split, _ = la_apposition.separate_contact(cells, labels, {"inflated": x})
    triangles = np.array([[0, 1, 2], [1, 2, 4]])
    surface_ids = np.array([la_apposition.LUMEN, la_apposition.LA_CAVITY])
    before = la_apposition.unowned_triangles(out, labels, triangles, surface_ids, 10)
    assert before == ({la_apposition.LUMEN: 1}, 1)
    remapped = la_apposition.lumen_on_wall_copies(triangles, surface_ids, split, 8)
    np.testing.assert_array_equal(remapped[0], [0, 8, 9])
    np.testing.assert_array_equal(remapped[1], triangles[1])  # the LA side keeps the originals
    assert la_apposition.unowned_triangles(out, labels, remapped, surface_ids, 10) == ({}, 0)


def test_band_cavities_reports_small_band_component_only():
    big = CORNERS[KUHN[0]] * 20.0
    small = CORNERS[KUHN[0]] + 100.0
    x = np.vstack([big, small])
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    found = la_apposition.band_cavities(
        x, cells, np.array([la_apposition.WALL, la_apposition.BAND])
    )
    assert len(found) == 1
    cavity = found[0]
    assert cavity["faces"] == 4
    assert cavity["owner_materials"] == [la_apposition.BAND]
    assert cavity["nodes"] == [4, 5, 6, 7]
    assert cavity["area_mm2"] < 60.0
    assert abs(cavity["volume_mm3"]) == pytest.approx(1 / 6)
    # Same small component owned by a non-band material is not reported.
    assert not la_apposition.band_cavities(x, cells, np.array([la_apposition.WALL, 50]))


def test_band_cavities_none_for_solid_block():
    x = CORNERS * 10.0
    labels = np.full(len(KUHN), la_apposition.BAND)
    assert la_apposition.band_cavities(x, KUHN, labels) == []


def hinged_mesh(hinge_nodes, labels=None, private_new=True):
    """The Kuhn cube (wall) plus one tetrahedron sharing ``hinge_nodes`` (0, 1 or 2 nodes:
    loose, vertex or edge hinge) with it; the extra cell's other nodes are ids 8.."""
    mesh = cube_mesh()
    x = mesh["states"]["inflated"]
    shared = [7, 6][:hinge_nodes]
    extra = [x[i] for i in shared]
    tip = x[7] + 0.002
    while len(extra) < 4:
        extra.append(tip + 0.003 * np.eye(3)[len(extra) - 1] if len(extra) else tip)
    extra = np.asarray(extra)
    ids = shared + list(range(8, 8 + 4 - hinge_nodes))
    y = np.vstack([x, extra[hinge_nodes:]])
    cell = np.array(ids)
    if volumes(y, cell[None])[0] < 0:
        cell = cell[[0, 2, 1, 3]]
    n = len(mesh["cells"]) + 1
    labels = np.r_[np.full(n - 1, la_apposition.WALL), labels or la_apposition.BAND]
    return (
        {
            "states": {k: y.copy() for k in mesh["states"]},
            "cells": np.vstack([mesh["cells"], cell]),
            "labels": labels,
            "bases": np.tile(np.eye(3), (n, 1, 1)),
            "markers": np.zeros(len(y), np.int32),
            "cell_map": np.arange(n),
        },
        np.r_[np.zeros(n - 1, bool), True],
        (8 if private_new else 99),
    )


def test_face_components_joins_cells_at_a_face_shared_by_three():
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [1, 2, 3, 5], [0, 6, 7, 8]])
    count, comp = la_apposition.face_components(cells)
    assert count == 2
    assert comp[0] == comp[1] == comp[2] != comp[3]


@pytest.mark.parametrize("hinge", [1, 2])
def test_drop_hinged_cells_removes_vertex_and_edge_hinged_groups(hinge):
    mesh, new, n_source = hinged_mesh(hinge)
    count, _ = la_apposition.face_components(mesh["cells"])
    assert count == 2
    out, kept, report = la_apposition.drop_hinged_cells(mesh, new, n_source, log=lambda *a: None)
    assert report["groups"] == 1 and report["cells_removed"] == 1
    assert report["removed"][0]["hinge_nodes"] == hinge
    np.testing.assert_array_equal(out["cells"], mesh["cells"][:-1])
    assert len(out["labels"]) == len(out["bases"]) == len(out["cell_map"]) == len(kept) == 6
    assert la_apposition.face_components(out["cells"])[0] == 1


def test_drop_hinged_cells_keeps_a_face_connected_mesh_and_refuses_source_nodes():
    mesh = cube_mesh()
    new = np.zeros(len(mesh["cells"]), bool)
    out, _, report = la_apposition.drop_hinged_cells(mesh, new, 8, log=lambda *a: None)
    assert report == {"groups": 0, "cells_removed": 0} and out is mesh
    # the hanging cell's own nodes are source nodes (< n_source): never orphaned
    mesh, new, _ = hinged_mesh(1)
    with pytest.raises(RuntimeError, match="source nodes"):
        la_apposition.drop_hinged_cells(mesh, new, 99, log=lambda *a: None)
    # other tissue than wall/band is never removed
    mesh, new, n_source = hinged_mesh(2, labels=la_apposition.LA)
    with pytest.raises(RuntimeError, match="other tissue"):
        la_apposition.drop_hinged_cells(mesh, new, n_source, log=lambda *a: None)


@pytest.mark.parametrize("centre", [False, True])
def test_remesh_hole_refills_the_region_without_steiner_points(centre):
    pytest.importorskip("tetgen")
    mesh = cube_mesh(centre=centre)
    n_nodes = len(mesh["states"]["inflated"])
    region = np.arange(len(mesh["cells"]))
    result = la_apposition._remesh_hole(mesh, region, np.zeros((0, 3), np.int64), "pYQ")
    assert result is not None
    tets, extra = result
    x = mesh["states"]["inflated"]
    assert all(len(v) == 0 for v in extra.values())
    assert set(extra) == set(mesh["states"])
    assert tets.max() < n_nodes
    v = volumes(x, tets)
    assert (v > 0).all()
    assert v.sum() == pytest.approx(1e-6, rel=1e-9)
    if centre:
        assert 8 not in set(tets.ravel().tolist())
        assert len(tets) < len(mesh["cells"]) or len(tets) == 6


def test_remesh_hole_rejects_open_region():
    pytest.importorskip("tetgen")
    mesh = cube_mesh()
    # One tet alone is closed; a face stack with duplicated faces (count > 2) is rejected.
    region = np.array([0, 0, 0])
    assert la_apposition._remesh_hole(mesh, region, np.zeros((0, 3), np.int64), "pYQ") is None


def test_root9_anatomy_and_model_options(monkeypatch, tmp_path):
    assert main_model.ROOT9_ANATOMY == main_model.ROOT8_ANATOMY + "+la-apposition-v1"
    assert default_stack.ROOT9_ANATOMY == main_model.ROOT9_ANATOMY
    seen = []
    monkeypatch.setattr(
        main_model, "_root6_definition_check", lambda data, record: seen.append(1) or {}
    )
    monkeypatch.setattr(
        main_model, "_resolve_rounded_inputs", lambda data, metadata, options: options
    )
    record = {"anatomy": main_model.ROOT9_ANATOMY, "aortic_root_design": main_model.ROOT_DESIGN}
    options = main_model.resolve_model_options(tmp_path, record, {})
    assert options == {"shell-aortic-root-registration": "wall"}
    assert seen
    bad = {"anatomy": main_model.ROOT9_ANATOMY, "aortic_root_design": "other"}
    with pytest.raises(ValueError, match="root design"):
        main_model.resolve_model_options(tmp_path, bad, {})


def test_stack_accepts_root12_and_root11_only(monkeypatch, tmp_path):
    assert default_stack.STACK_ANATOMIES == (main_model.ROOT12_ANATOMY, main_model.ROOT11_ANATOMY)
    assert default_stack.ROOT10_ANATOMY == main_model.ROOT9_ANATOMY + "+fibre-q32-v1"
    assert default_stack.ROOT11_ANATOMY == main_model.ROOT10_ANATOMY + "+ep-canonical-v1"
    assert main_model.REFERENCE_DATA_VERSION == "main-root12"
    monkeypatch.setattr(main_model, "_root6_definition_check", lambda data, record: {})
    ring = {"directory": "ring-dir"}
    monkeypatch.setattr(default_stack, "ring_identity", lambda data: ring)
    for anatomy in default_stack.STACK_ANATOMIES:
        record = {"anatomy": anatomy, "aortic_root_design": main_model.ROOT_DESIGN}
        resolved, identity = default_stack.resolve_stack_options(
            tmp_path, record, {"shell-right-valves": default_stack.TOKEN}
        )
        assert resolved == {"shell-right-valves": "ring-dir"} and identity is ring
    for anatomy in (
        main_model.ROOT7_LABELS_ANATOMY,
        main_model.ROOT8_ANATOMY,
        main_model.ROOT9_ANATOMY,
        main_model.ROOT10_ANATOMY,
    ):
        with pytest.raises(ValueError, match="main-root12"):
            default_stack.resolve_stack_options(tmp_path, {"anatomy": anatomy}, {})


@pytest.mark.parametrize(
    "suffixes",
    [
        "",
        "+tissue-labels-v1",
        "+tissue-labels-v1+la-apposition-v1",
        "+tissue-labels-v1+la-apposition-v1+fibre-q32-v1",
        "+tissue-labels-v1+la-apposition-v1+fibre-q32-v1+ep-canonical-v1",
    ],
)
def test_manifest_accepts_la_apposition_suffix(tmp_path, suffixes):
    model, anatomy = (
        preparation.MODEL
        + "+aortic-root-v1+rounded-av-v1+root-continuity-v1+pulmonary-annulus-v1"
        + "+gv1-pulmonary-trunk-v1",
        "thin-ias-v6+aortic-root-v1+root-continuity-v1+pulmonary-annulus-v1"
        + "+gv1-pulmonary-trunk-v1",
    )
    (tmp_path / "ep").mkdir()
    (tmp_path / "ecg").mkdir()
    record = {
        "schema": 1,
        "status": "complete",
        "model": model + suffixes,
        "anatomy": anatomy + suffixes,
        "electrical": "ep",
        "ecg": "ecg",
    }
    (tmp_path / preparation.MANIFEST).write_text(json.dumps(record))
    assert preparation.read_main_manifest(tmp_path) == record
    record["anatomy"] = anatomy + "+unknown"
    (tmp_path / preparation.MANIFEST).write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unsupported"):
        preparation.read_main_manifest(tmp_path)
