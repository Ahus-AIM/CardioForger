"""Manufactured tissue-label topology and material-transfer contracts."""

import numpy as np
import pytest
from scipy import sparse

from cardioforger.core import tissue_labels as tl
from cardioforger.electrical.coarse_prepare import assemble_operators

KUHN = ((0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7))


def _grid(nx, ny, nz, h):
    index = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nx + 1, ny + 1, nz + 1)
    points = np.stack(np.meshgrid(*(np.arange(n + 1) for n in (nx, ny, nz)), indexing="ij"), -1)
    cells = []
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                corner = [
                    index[i + a, j + b, k + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)
                ]
                cells += [[corner[t] for t in tet] for tet in KUHN]
    x = points.reshape(-1, 3).astype(np.float64) * h
    cells = np.asarray(cells)
    v = x[cells]
    volume = np.einsum(
        "ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0]
    )
    cells[volume < 0] = cells[volume < 0][:, [0, 2, 1, 3]]
    return x, cells


def _fan(centre, radius, count, first):
    angle = np.linspace(0, 2 * np.pi, count + 1)[:-1]
    rim = centre + radius * np.c_[np.cos(angle), np.sin(angle), np.zeros(count)]
    points = np.vstack([centre, rim])
    triangles = np.array(
        [[first, first + 1 + i, first + 1 + (i + 1) % count] for i in range(count)]
    )
    return points, triangles


def _two_annuli():
    """A 40 x 20 x 6 mm block of LV myocardium with a mitral and an aortic orifice disk."""
    x, cells = _grid(40, 20, 6, 1e-3)
    centre = x[cells].mean(1)
    mitral_c, aortic_c = np.array([12e-3, 10e-3, 3e-3]), np.array([29e-3, 10e-3, 3e-3])
    blood = (np.linalg.norm((centre - mitral_c)[:, :2], axis=1) < 8e-3) | (
        np.linalg.norm((centre - aortic_c)[:, :2], axis=1) < 6e-3
    )
    cells = cells[~blood]  # the orifices are blood, not tissue
    labels = np.full(len(cells), 31)
    labels[x[cells].mean(1)[:, 2] > 4.5e-3] = 33  # an atrial layer on top
    mitral, tri_m = _fan(mitral_c, 8e-3, 36, len(x))
    aortic, tri_a = _fan(aortic_c, 6e-3, 24, len(x) + len(mitral))
    x = np.vstack([x, mitral, aortic])
    triangles = np.vstack([tri_m, tri_a])
    surface_ids = np.r_[np.full(len(tri_m), 171), np.full(len(tri_a), 173)]
    return x, cells, labels, triangles, surface_ids


def test_rim_loop_orders_a_fan_and_refuses_two_loops():
    _points, triangles = _fan(np.zeros(3), 1.0, 8, 0)
    loop = tl.rim_loop(triangles)
    assert sorted(loop.tolist()) == list(range(1, 9))
    steps = np.abs(np.diff(np.r_[loop, loop[0]]))
    assert set(steps.tolist()) <= {1, 7}
    with pytest.raises(ValueError):
        tl.rim_loop(np.vstack([triangles, triangles + 9]))


def test_closest_on_polyline():
    line = np.array([[0.0, 0, 0], [1, 0, 0], [1, 1, 0]])
    q, d = tl.closest_on_polyline(np.array([[0.5, 0.2, 0], [2, 0.5, 0], [-1, 0, 0]]), line)
    np.testing.assert_allclose(q, [[0.5, 0, 0], [1, 0.5, 0], [0, 0, 0]])
    np.testing.assert_allclose(d, [0.2, 1.0, 1.0])


def test_curtain_is_the_ventricular_tissue_between_the_annuli_and_idempotent():
    x, cells, labels, triangles, surface_ids = _two_annuli()
    selected, report = tl.identify_curtain(x, cells, labels, triangles, surface_ids)
    assert len(selected) and set(labels[selected].tolist()) == {31}
    centre = x[cells[selected]].mean(1)
    # between the mitral rim (x <= 20 mm) and the aortic rim (x >= 23 mm), near y = 10 mm
    assert centre[:, 0].min() > 13.5e-3 and centre[:, 0].max() < 27e-3
    assert np.abs(centre[:, 1] - 10e-3).max() < 8e-3
    middle = (x[cells].mean(1)[:, 0] > 20.5e-3) & (x[cells].mean(1)[:, 0] < 22.5e-3)
    middle &= np.abs(x[cells].mean(1)[:, 1] - 10e-3) < 1e-3
    assert np.isin(np.flatnonzero(middle & (labels == 31)), selected).all()
    assert report["minimum_annular_gap_mm"] == pytest.approx(3.0, abs=0.1)
    assert report["intertrigonal_chord_mm"] < 2 * 8 + 1e-6
    assert report["cells"] == len(selected) and report["volume_ml"] > 0
    relabelled = labels.copy()
    relabelled[selected] = tl.CURTAIN_LABEL
    again, _ = tl.identify_curtain(x, cells, relabelled, triangles, surface_ids)
    assert len(again) == 0
    # a mesh without the orifice disks is refused
    with pytest.raises(ValueError, match="Surface 171"):
        tl.identify_curtain(x, cells, labels, triangles[:1], surface_ids[:1] * 0)


def test_far_annuli_have_no_curtain():
    x, cells, labels, triangles, surface_ids = _two_annuli()
    with pytest.raises(ValueError, match="No bounded aorto-mitral continuity"):
        tl.identify_curtain(x, cells, labels, triangles, surface_ids, {"max_annular_gap_m": 1e-3})


def test_settings_and_elements_are_rewritten_minimally(tmp_path):
    settings = tmp_path / "s.xml"
    settings.write_text("<Materials>\n    <Mat_37>\n    </Mat_37>\n</Materials>\n")
    assert tl.add_curtain_material(settings)
    text = settings.read_text()
    assert "<Mat_42>" in text and "<a>1e6</a>" in text and "<k>650e3</k>" in text
    assert not tl.add_curtain_material(settings)
    assert settings.read_text() == text
    ele = tmp_path / "heartT4.ele"
    ele.write_text("3 4 1\n1 1 2 3 4 31\n2 2 3 4 5 33\n3 3 4 5 6 31\n")
    tl.relabel_elements(ele, [2], 42)
    assert ele.read_text() == "3 4 1\n1 1 2 3 4 31\n2 2 3 4 5 33\n3 3 4 5 6 42\n"


def _case(tmp_path, name, parameters, gradient_scale=1.0):
    x = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], dtype=np.float64) * 1e-3
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    arrays = {
        "nodes": x * 0.99,
        "original_nodes": x,
        "original_basis": np.tile(np.eye(3), (2, 1, 1)),
        "original_gradient": np.ones((2, 4, 3)),
        "original_volume": np.ones(2),
        "initial_position": x,
        "cells": cells,
        "fixed": np.zeros((5, 3), bool),
        "triangles": np.array([[0, 1, 2]]),
        "surface_ids": np.array([131]),
        "gradient": np.full((2, 4, 3), gradient_scale),
        "volume": np.full(2, 7.0),
        "basis": np.tile(np.eye(3), (2, 1, 1)),
        "parameters": parameters,
    }
    path = tmp_path / name
    np.savez(path, **arrays)
    return path


def test_carry_case_keeps_source_and_makes_relabelled_cells_stress_free(tmp_path):
    source_parameters = np.zeros((2, 12))
    source_parameters[:, 10] = 31
    new_parameters = source_parameters.copy()
    new_parameters[1, [0, 1, 10]] = [0, 1e6, 42]
    source = _case(tmp_path, "source.npz", source_parameters, gradient_scale=3.0)
    new = _case(tmp_path, "new.npz", new_parameters)
    report = tl.carry_case(new, source, [1])
    assert report["relabelled_cells_stress_free_at_design"] == 1
    with np.load(new) as case:
        assert np.array_equal(case["parameters"], new_parameters)
        assert np.all(case["gradient"][0] == 3.0) and case["volume"][0] == 7.0
        x, c = case["initial_position"], case["cells"][1]
        deformation = (x[c].T @ case["gradient"][1]).T  # sum_i x_i outer grad_i
        np.testing.assert_allclose(deformation, np.eye(3), atol=1e-12)
        assert case["volume"][1] == pytest.approx(abs(np.linalg.det((x[c[1:]] - x[c[0]]).T)) / 6)
    moved = _case(tmp_path, "moved.npz", new_parameters)
    with np.load(moved) as case:
        arrays = dict(case)
    arrays["initial_position"] = arrays["initial_position"] + 1e-6
    np.savez(moved, **arrays)
    with pytest.raises(ValueError, match="changed the case geometry"):
        tl.carry_case(moved, source, [1])
    other = _case(tmp_path, "other.npz", new_parameters)
    with pytest.raises(ValueError, match="outside the relabelled"):
        tl.carry_case(other, source, [0])


def test_ep_children_of_removed_cells_are_deleted_and_operators_patched():
    mech_x, mech_cells = _grid(2, 2, 2, 2e-3)  # metres, 4 mm block of 2 mm cubes
    ep_points, ep_cells = _grid(4, 4, 4, 1.0)  # millimetres, 1 mm cubes
    material = np.ones(len(ep_cells), dtype=np.int64)
    basis = np.tile(np.eye(3), (len(ep_cells), 1, 1))
    conductivity = np.full((256, 3), np.nan)
    conductivity[1] = [0.2, 0.1, 0.05]
    mass, stiffness = assemble_operators(ep_points, ep_cells, basis, material, conductivity)
    removed = np.flatnonzero((mech_x[mech_cells].mean(1) < 2e-3).all(1))  # the cube at the origin
    fine = {
        "points": ep_points,
        "cells": ep_cells,
        "cell_data": {
            "Fiber": basis[:, :, 0],
            "Sheet": basis[:, :, 1],
            "Sheetnormal": basis[:, :, 2],
            "Material": material,
        },
    }
    stimulation = np.array([[124, 0, 0, 0, 0.0]])  # the far corner node (4, 4, 4)
    out = tl.remove_ep_children(
        fine,
        np.arange(len(ep_points)),
        mech_x,
        mech_cells,
        removed,
        conductivity,
        stiffness,
        mass,
        stimulation,
    )
    centres = ep_points[ep_cells].mean(1)
    gone = (centres < 2.0).all(1)
    assert out["report"]["deleted_ep_cells"] == gone.sum() == 8 * 6
    assert out["report"]["orphan_ep_nodes_removed"] == 8  # interior and corner nodes of the cube
    kept_cells = ep_cells[~gone]
    expected_mass, expected_stiffness = assemble_operators(
        ep_points, kept_cells, basis[~gone], material[~gone], conductivity
    )
    index = out["kept_nodes"]
    for got, expected in ((out["mass"], expected_mass), (out["stiffness"], expected_stiffness)):
        expected = sparse.csr_matrix(expected)[index][:, index]
        assert abs(got - expected).max() < 1e-12 * abs(expected).max()
        assert got.nnz == expected.nnz
    assert np.array_equal(out["points"], ep_points[index])
    assert np.array_equal(out["nodal_labels"], index)
    assert out["stimulation_nodes"][0] == np.flatnonzero(index == 124)[0]
