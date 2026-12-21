"""Continuous anatomical variants: parameters, tissue transport and the geometry checks."""

import json

import numpy as np
import pytest

from cardioforger.core import default_stack
from cardioforger.core import shape_variant as sv
from cardioforger.core.main_preparation import strip_shape_variant

SPACING = 0.005
KUHN = ((0, 1, 3, 7), (0, 3, 2, 7), (0, 2, 6, 7), (0, 6, 4, 7), (0, 4, 5, 7), (0, 5, 1, 7))


def _block_mesh():
    """A box with two cavities (LV, RV) and a valve ring cell block; 5 mm structured Kuhn cells."""
    n = (17, 10, 10)
    index = lambda i, j, k: (i * n[1] + j) * n[2] + k  # noqa: E731
    points = np.array(
        [(i, j, k) for i in range(n[0]) for j in range(n[1]) for k in range(n[2])], float
    )
    cells, labels = [], []
    faces = {}
    for i in range(n[0] - 1):
        for j in range(n[1] - 1):
            for k in range(n[2] - 1):
                corner = [
                    index(i + a, j + b, k + c) for a in (0, 1) for b in (0, 1) for c in (0, 1)
                ]
                inner = 3 <= j < 6 and 3 <= k < 6
                if inner and (3 <= i < 7 or 10 <= i < 13):
                    continue
                label = 34 if i < 2 and 3 <= j < 6 and 3 <= k < 6 else 31
                for tet in KUHN:
                    cell = [corner[v] for v in tet]
                    cells.append(cell)
                    labels.append(label)
                    for skip in range(4):
                        face = [cell[v] for v in range(4) if v != skip]
                        sign = -1 if skip % 2 else 1
                        oriented = face if sign > 0 else [face[0], face[2], face[1]]
                        faces.setdefault(tuple(sorted(face)), []).append(oriented)
    triangles, surfaces = [], []
    x = points * SPACING
    for key, owners in faces.items():
        if len(owners) != 1:
            continue
        centre = points[list(key)].mean(0)
        in_lv = 3 <= centre[0] <= 7 and 3 <= centre[1] <= 6 and 3 <= centre[2] <= 6
        in_rv = 10 <= centre[0] <= 13 and 3 <= centre[1] <= 6 and 3 <= centre[2] <= 6
        triangles.append(owners[0])
        on_ring = centre[0] == 0 and 3 <= centre[1] <= 6 and 3 <= centre[2] <= 6
        surfaces.append(
            sv.LV_SURFACE
            if in_lv
            else sv.RV_SURFACE
            if in_rv
            else sv.MITRAL_DISK
            if on_ring
            else 160
        )
    cells = np.array(cells)
    negative = sv.signed_volumes(x, cells) < 0
    cells[negative, 2], cells[negative, 3] = cells[negative, 3], cells[negative, 2].copy()
    triangles = np.array(triangles)
    surfaces = np.array(surfaces)
    # cavities wound outward from the cavity (positive volume), like the prepared surfaces
    for surface in (sv.LV_SURFACE, sv.RV_SURFACE):
        chosen = surfaces == surface
        if sv.cavity_volume_ml(x, triangles[chosen]) < 0:
            triangles[chosen] = triangles[chosen][:, [0, 2, 1]]
    used, inverse = np.unique(cells, return_inverse=True)
    renumber = np.full(len(x), -1)
    renumber[used] = np.arange(len(used))
    return sv.Mesh(
        x=x[used],
        cells=inverse.reshape(cells.shape),
        labels=np.array(labels),
        triangles=renumber[triangles],
        surface_ids=surfaces,
        fixed=np.zeros(len(used), bool),
    )


def test_spec_is_continuous_validated_and_hashed():
    assert sv.ShapeSpec().is_identity()
    assert sv.ShapeSpec(random_seed=9, random_sigma_mm=10).is_identity()
    assert not sv.ShapeSpec(lv_wall_factor=1.01).is_identity()
    assert sv.ShapeSpec(lv_wall_factor=1.3).sha256() != sv.ShapeSpec(lv_wall_factor=1.31).sha256()
    copy = sv.ShapeSpec.from_dict(json.loads(json.dumps(sv.ShapeSpec(twist_deg=4).to_dict())))
    assert copy == sv.ShapeSpec(twist_deg=4)
    with pytest.raises(ValueError, match="Unknown"):
        sv.ShapeSpec.from_dict({"lv_wall": 1.2})
    with pytest.raises(ValueError, match="positive"):
        sv.ShapeSpec(la_volume_factor=0.0)
    with pytest.raises(ValueError, match="finite"):
        sv.ShapeSpec(global_scale=float("nan"))


def test_label_names_only_the_changes():
    assert sv.ShapeSpec().label() == "base shape"
    label = sv.ShapeSpec(lv_wall_factor=1.5, twist_deg=10, random_amplitude_mm=3).label()
    assert label == "LV wall \u00d71.5, twist 10\u00b0, random 3 mm/25 mm seed 0"


def test_frames_stay_orthonormal_and_keep_their_hand():
    g = np.array([[[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]]])
    frame = np.eye(3)[None]
    left = frame.copy()
    left[0, :, 2] *= -1
    for start in (frame, left):
        out = sv.push_frames(start, g)
        assert np.allclose(out[0].T @ out[0], np.eye(3))
        assert np.sign(np.linalg.det(out)) == np.sign(np.linalg.det(start))
    # a fiber across the thickening direction keeps its direction; a slanted one follows the tissue
    slanted = np.array(
        [[[np.sqrt(0.5), -np.sqrt(0.5), 0.0], [0.0, 0.0, 1.0], [np.sqrt(0.5), np.sqrt(0.5), 0.0]]]
    ).transpose(0, 2, 1)
    moved = sv.push_frames(slanted, g)
    assert moved[0, 2, 0] > slanted[0, 2, 0] - 1e-12


def test_polar_rotation_is_proper():
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    g = (rotation @ np.diag([1.5, 0.7, 1.1]))[None]
    assert np.allclose(sv.polar_rotation(g)[0], rotation)


def test_carried_reference_rotates_the_initial_deformation():
    mesh = _block_mesh()
    stretch = np.diag([1.1, 0.95, 1.02])
    rotation = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    edges = (mesh.x[mesh.cells[:, 1:]] - mesh.x[mesh.cells[:, :1]]).transpose(0, 2, 1)
    reference = np.linalg.solve(stretch[None], edges)
    inverse = np.linalg.inv(reference)
    case = {
        "cells": mesh.cells,
        "initial_position": mesh.x,
        "gradient": np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1),
    }
    x = mesh.x @ rotation.T
    new_reference, g = sv.carried_references(case, x)
    new_edges = (x[mesh.cells[:, 1:]] - x[mesh.cells[:, :1]]).transpose(0, 2, 1)
    carried = new_edges @ np.linalg.inv(new_reference)
    assert np.allclose(carried, rotation @ stretch @ rotation.T)
    assert np.allclose(g, rotation)


def test_nodes_of_references_recover_a_compatible_shape():
    mesh = _block_mesh()
    wanted = mesh.x * np.array([0.9, 1.0, 1.1])
    edges = (wanted[mesh.cells[:, 1:]] - wanted[mesh.cells[:, :1]]).transpose(0, 2, 1)
    volume = np.abs(np.linalg.det(edges)) / 6
    out = sv.nodes_of_references(edges, mesh.cells, volume, np.array([0]), wanted[:1])
    assert np.abs(out - wanted).max() < 1e-9


def test_repair_unfolds_cells_and_respects_frozen_nodes():
    mesh = _block_mesh()
    interior = np.setdiff1d(np.arange(len(mesh.x)), np.unique(mesh.triangles))
    node = interior[len(interior) // 2]
    folded = mesh.x.copy()
    folded[node] += np.array([1.0, 1.0, 1.0]) * 2.2 * SPACING
    assert (sv.signed_volumes(folded, mesh.cells) <= 0).any()
    frozen = np.unique(mesh.triangles)
    out = sv.improve_mesh(folded, mesh.x, mesh.cells, frozen, iterations=200)
    assert (sv.signed_volumes(out, mesh.cells) > 0).all()
    assert np.array_equal(out[frozen], folded[frozen])


def test_identity_spec_returns_the_base_exactly():
    mesh = _block_mesh()
    assert np.array_equal(sv.deform(mesh, sv.ShapeSpec(random_seed=3), log=lambda m: None), mesh.x)


@pytest.mark.parametrize("factor", [1.4, 0.8])
def test_wall_factor_reaches_its_target_and_stays_valid(factor):
    mesh = _block_mesh()
    before = sv._median_wall(mesh, mesh.x, "lv")
    x = sv.change_wall(mesh, mesh.x, "lv", factor, sv.ShapeSpec(), "cpu", log=lambda m: None)
    assert sv._median_wall(mesh, x, "lv") == pytest.approx(before * factor, rel=0.04)
    assert (sv.signed_volumes(x, mesh.cells) > 0).all()
    assert np.array_equal(x[mesh.rings()], mesh.x[mesh.rings()])


@pytest.mark.parametrize("factor", [1.5, 0.75])
def test_volume_factor_reaches_its_target_and_stays_valid(factor):
    mesh = _block_mesh()
    triangles = mesh.surface(sv.RV_SURFACE)
    before = sv.cavity_volume_ml(mesh.x, triangles)
    x = sv.change_volume(mesh, mesh.x, "rv", factor, "cpu", log=lambda m: None)
    assert sv.cavity_volume_ml(x, triangles) == pytest.approx(before * factor, rel=0.01)
    assert (sv.signed_volumes(x, mesh.cells) > 0).all()


def test_general_modes_flow_without_folding():
    mesh = _block_mesh()
    spec = sv.ShapeSpec(
        long_axis_factor=1.2,
        short_axis_factor=0.9,
        twist_deg=20,
        apex_shift_mm=(6.0, -4.0),
        random_amplitude_mm=5.0,
        random_sigma_mm=30.0,
        random_seed=1,
    )
    x = sv.change_general(mesh, mesh.x, spec, "cpu", log=lambda m: None)
    assert (sv.signed_volumes(x, mesh.cells) > 0).all()
    assert np.abs(x - mesh.x).max() > 1e-3
    again = sv.change_general(mesh, mesh.x, spec, "cpu", log=lambda m: None)
    assert np.array_equal(x, again)
    other = sv.change_general(
        mesh,
        mesh.x,
        sv.ShapeSpec(random_amplitude_mm=5.0, random_sigma_mm=30.0, random_seed=2),
        "cpu",
        log=lambda m: None,
    )
    assert not np.array_equal(x, other)


def test_global_scale_scales_volume_exactly():
    mesh = _block_mesh()
    x = sv.change_general(mesh, mesh.x, sv.ShapeSpec(global_scale=1.1), "cpu", log=lambda m: None)
    ratio = sv.signed_volumes(x, mesh.cells) / sv.signed_volumes(mesh.x, mesh.cells)
    assert ratio == pytest.approx(1.1**3, rel=1e-3)


def test_gate_refuses_inverted_and_crossing_geometry():
    mesh = _block_mesh()
    report, failed = sv.quality_gate(mesh, mesh.x)
    assert failed == [] and report["inverted_cells"] == 0
    folded = mesh.x.copy()
    interior = np.setdiff1d(np.arange(len(mesh.x)), np.unique(mesh.triangles))
    folded[interior[len(interior) // 2]] += np.array([1.0, 1.0, 1.0]) * 2.2 * SPACING
    report, failed = sv.quality_gate(mesh, folded)
    assert report["inverted_cells"] > 0 and any("inverted" in item for item in failed)
    crossed = mesh.x.copy()
    surface = mesh.surface_nodes(sv.LV_SURFACE)[0]
    crossed[surface] = mesh.x[mesh.surface_nodes(sv.RV_SURFACE)].mean(0) + 1e-3
    assert sv.tissue_crossings(mesh, mesh.x) == {}
    assert sv.quality_gate(mesh, crossed)[1]


def test_tissue_crossings_on_a_mesh_with_fewer_cells_than_neighbours():
    """Two tetrahedra, the second one with a node inside the first: fewer cells than ``k``."""
    x = np.array(
        [[0, 0, 0], [4, 0, 0], [0, 4, 0], [0, 0, 4], [1, 1, 1], [9, 9, 9], [9, 9, 10], [9, 10, 9]],
        float,
    )
    faces = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    mesh = sv.Mesh(
        x=x * 1e-3,
        cells=np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
        labels=np.array([31, 31]),
        triangles=np.vstack([faces, faces + 4]),
        surface_ids=np.zeros(8, np.int64),
        fixed=np.zeros(8, bool),
    )
    crossing = sv.tissue_crossings(mesh, mesh.x)
    assert list(crossing) == [4] and crossing[4] > 0
    one = sv.Mesh(**{**mesh.__dict__, "cells": mesh.cells[:1], "labels": mesh.labels[:1]})
    assert sv.tissue_crossings(one, one.x) == {}


def _two_walls(crossing):
    """Two positive tetrahedra whose edges cross, with no vertex of either inside the other."""
    a = np.array([[0, 0, 0], [2, 0, 0], [1, 2, 0], [1, 0.7, 1.5]], float)
    b = np.array([[1.7495, 0.4299, -0.0813], [0.6904, 2.0412, -0.6125],
                  [-0.4656, 0.3077, 0.1993], [0.7752, 1.4635, 1.2312]])  # fmt: skip
    x = np.vstack([a, b if crossing else b + 10.0]) * 1e-3
    faces = np.array([[1, 2, 3], [0, 2, 3], [0, 1, 3], [0, 1, 2]])
    return sv.Mesh(
        x=x,
        cells=np.array([[0, 1, 2, 3], [4, 5, 6, 7]]),
        labels=np.array([31, 31]),
        triangles=np.vstack([faces, faces + 4]),
        surface_ids=np.zeros(8, np.int64),
        fixed=np.zeros(8, bool),
    )


def test_boundary_crossings_see_walls_that_cross_without_a_node_inside():
    apart, crossed = _two_walls(False), _two_walls(True)
    assert (sv.signed_volumes(crossed.x, crossed.cells) > 0).all()
    assert sv.boundary_crossings(apart, apart.x) == 0
    assert sv.boundary_crossings(crossed, crossed.x) > 0
    # the node test of the gate has nothing to report on the same geometry
    assert sv.tissue_crossings(crossed, crossed.x) == {}
    # the contact sac is a contact state: its cells do not count
    crossed.labels[:] = (31, 60)
    assert sv.boundary_crossings(crossed, crossed.x) == 0


def test_gate_refuses_new_boundary_crossings_only(monkeypatch):
    mesh = _block_mesh()
    report, failed = sv.quality_gate(mesh, mesh.x)
    assert failed == []
    assert report["boundary_crossing_pairs"] == report["boundary_crossing_pairs_base"] == 0
    monkeypatch.setattr(sv, "boundary_crossings", lambda m, x: 3 if x is not mesh.x else 1)
    report, failed = sv.quality_gate(mesh, mesh.x + 0.0)
    assert any("2 new boundary triangle crossings" in item for item in failed)
    # crossings the base already has are not new
    report, failed = sv.quality_gate(mesh, mesh.x + 0.0, base_boundary_crossings=3)
    assert not any("boundary triangle crossings" in item for item in failed)


def test_launcher_recognises_only_declared_variants():
    anatomy = default_stack.STACK_ANATOMY
    assert strip_shape_variant(anatomy + "+shape-variant-v1-0123456789ab") == anatomy
    assert strip_shape_variant(anatomy) == anatomy
    assert strip_shape_variant(anatomy + "+shape-variant-v1-xyz") != anatomy
    record = {"anatomy": anatomy + "+shape-variant-v1-0123456789ab", "shape_variant": {}}
    with pytest.raises(ValueError, match="unqualified"):
        default_stack.resolve_stack_options(None, record, {})


def test_orifice_gate_refuses_an_area_at_its_native_value(tmp_path):
    (tmp_path / "source/JPhys/settings").mkdir(parents=True)
    (tmp_path / "prepared/ring-valves").mkdir(parents=True)
    (tmp_path / "source/JPhys/settings/ultrasound_IV.xml").write_text(
        "<RavValveAreaRef> 15.0 </RavValveAreaRef><PulArtValveAreaRef> 7.0 </PulArtValveAreaRef>"
    )
    np.savez(tmp_path / "prepared/ring-valves/tricuspid.npz", disk_area_m2=11.0e-4)
    np.savez(tmp_path / "prepared/ring-valves/pulmonary.npz", disk_area_m2=4.9e-4)
    sv._right_orifice_gate(tmp_path)
    np.savez(tmp_path / "prepared/ring-valves/tricuspid.npz", disk_area_m2=15.9e-4)
    with pytest.raises(ValueError, match="tricuspid"):
        sv._right_orifice_gate(tmp_path)


def test_corner_node_moves_over_its_face_at_the_same_height():
    # one cell whose apex overhangs the base triangle; its parents are four independent points
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3.0, 0.2, 0.5]])
    cells = np.array([[0, 1, 2, 3]])
    positions = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], float) * 1e-3
    parents = np.tile(np.arange(4), (4, 1))
    frame = positions * 1e3
    weights = np.linalg.solve(np.vstack((frame.T, np.ones(4))), np.vstack((points.T, np.ones(4)))).T
    before = abs(np.linalg.det(points[1:] - points[0]))
    # nodes 0-2 also belong to a second cell, so node 3 is the only corner
    extra = np.array([[0, 2, 1, 4]])
    points = np.vstack((points, [[0.3, 0.3, -1.0]]))
    weights = np.vstack((weights, weights[0]))
    parents = np.vstack((parents, parents[0]))
    both = np.vstack((cells, extra))
    moved, new_weights, report = sv.settle_corner_nodes(points, both, parents, weights, positions)
    assert report["moved"] >= 1
    assert moved[3][2] == pytest.approx(0.5)  # the same height over the face in z = 0
    assert 0 < moved[3][0] < 1 and 0 < moved[3][1] < 1
    assert abs(np.linalg.det(moved[1:4] - moved[0])) == pytest.approx(before)
    assert (positions[parents[3]] * 1e3 * new_weights[3][:, None]).sum(0) == pytest.approx(moved[3])


def test_corner_move_is_dropped_when_another_state_would_fold_the_cell():
    points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [3.0, 0.2, 0.5], [0.3, 0.3, -1.0]])
    cells = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])
    positions = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], float) * 1e-3
    parents = np.tile(np.arange(4), (5, 1))
    weights = np.linalg.solve(
        np.vstack((positions.T * 1e3, np.ones(4))), np.vstack((points.T, np.ones(5)))
    ).T
    # a state that flips the parents' z flips every image: no move can stay positive
    flipped = positions * np.array([1.0, 1.0, -1.0])
    moved, new_weights, report = sv.settle_corner_nodes(
        points, cells, parents, weights, positions, (flipped,)
    )
    assert report["moved"] == 0 and report["kept"] >= 1
    assert moved == pytest.approx(points)
    assert new_weights == pytest.approx(weights)


def test_conductivity_scaling_changes_only_the_named_materials(tmp_path):
    from cardioforger.coupling.feedback import read_conductivity

    path = tmp_path / "material.def"
    path.write_text(
        "[Atria 200 200]\n\nKappa 0 0.2\nAnisotropyX 3.75\n\n"
        "[right 32 000]\n#200\n\n[left 33 000]\n#200\n\n"
        "[Bachmann 75 000]\n\nKappa 0 0.4\nAnisotropyX 9.0\n"
    )
    before = read_conductivity(path)
    link = tmp_path / "linked.def"
    link.symlink_to(path)
    sv.scale_conductivity(link, (33, 75), 0.5)
    after = read_conductivity(link)
    assert after[33] == pytest.approx(before[33] * 0.5)
    assert after[75] == pytest.approx(before[75] * 0.5)
    assert after[32] == pytest.approx(before[32])
    assert after[200] == pytest.approx(before[200])
