"""Fit of the finished template carried onto the pre-stub connectivity."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import prestub_transfer as P


def _tet_chain(n):
    nodes = np.array([[i, (i % 2) * 0.5, (i % 3) * 0.3] for i in range(n)], float)
    cells = np.array([[i, i + 1, i + 2, i + 3] for i in range(n - 3)])
    return nodes, cells


def test_shared_nodes_take_the_fit_and_a_moved_node_follows_its_neighbours():
    pre, _ = _tet_chain(10)
    template = np.vstack([pre, [[20.0, 0, 0], [21.0, 0, 0]]])  # the stub's nodes come last
    template[4] += [0.0, 0.0, 0.05]  # the stage moved node 4: not shared
    fitted = template + np.array([1.0, 2.0, 3.0])  # one rigid motion
    out, report = P.transfer(pre, template, fitted)
    assert report["shared_nodes"] == 9 and report["interpolated"] == [4]
    shared = np.setdiff1d(np.arange(10), [4])
    assert np.array_equal(out[shared], fitted[shared])
    assert np.allclose(out[4], pre[4] + [1.0, 2.0, 3.0])  # rigid fit: spread zero
    assert report["max_neighbour_displacement_spread"] == pytest.approx(0.0, abs=1e-12)


def test_a_reindexed_node_is_found_by_its_coordinates():
    pre, _ = _tet_chain(6)
    template = pre[[1, 0, 2, 3, 4, 5]].copy()  # nodes 0 and 1 swapped
    fitted = template * 2.0
    out, report = P.transfer(pre, template, fitted)
    assert report["interpolated_nodes"] == 0
    assert np.allclose(out, pre * 2.0)


def test_nodes_that_are_not_in_the_template_are_refused():
    pre, _ = _tet_chain(5)
    with pytest.raises(ValueError, match="no pre-stub node"):
        P.transfer(pre, pre + 5.0, pre + 5.0)
    with pytest.raises(ValueError, match="same nodes"):
        P.transfer(pre, pre, pre[:3])


def _excised():
    # A remote cell is cut, a new oriented pressure disk and its twin close
    # the cut, and the old sinus has its own cell and retagged mouth.
    x, _ = _tet_chain(8)
    tpl = dict(
        nodes=x,
        cells=np.array([[0, 1, 2, 3], [3, 4, 5, 6], [4, 5, 6, 7]]),
        groups=np.array(["heart", "heart", "CS"]),
        labels=np.array([40, 32, 40]),
        triangles=np.array([[0, 1, 2], [4, 5, 7], [4, 5, 6]]),
        surface_ids=np.array([175, 187, 132]),
        closure_copy=np.zeros(3, bool),
    )
    pre = dict(
        nodes=x[:-1],
        cells=tpl["cells"][:2],
        groups=tpl["groups"][:2],
        labels=tpl["labels"][:2],
        triangles=np.array([[0, 1, 2], [6, 4, 5]]),
        surface_ids=np.array([175, 2401]),
        closure_copy=np.zeros(2, bool),
    )
    ref = dict(
        nodes=x[[7, 3, 4, 5, 6]],
        cells=np.array([[1, 2, 3, 4], [2, 3, 4, 0]]),
        groups=tpl["groups"][1:],
        labels=tpl["labels"][1:],
        triangles=np.array([[2, 3, 0], [2, 3, 4], [3, 2, 1], [1, 2, 3]]),
        surface_ids=np.array([187, 132, 185, 132]),
        closure_copy=np.array([False, False, False, True]),
        vessel_end_nodes=np.array([1, 2, 3]),
    )
    return pre, tpl, ref, dict(ref, nodes=ref["nodes"] + 1)


def test_exact_sinus_transfer_preserves_new_pressure_disks_and_fitted_coordinates():
    pre, tpl, ref, fit = _excised()
    got, report = P.excised_prestub(pre, tpl, ref, fit)
    assert report["interpolated_nodes"] == 0
    np.testing.assert_array_equal(got["nodes"], fit["nodes"][1:])
    np.testing.assert_array_equal(got["cells"], [[0, 1, 2, 3]])
    np.testing.assert_array_equal(got["labels"], [32])
    np.testing.assert_array_equal(got["groups"], ["heart"])
    np.testing.assert_array_equal(got["triangles"], [[2, 1, 0], [0, 1, 2], [3, 1, 2]])
    np.testing.assert_array_equal(got["surface_ids"], [185, 132, 2401])
    np.testing.assert_array_equal(got["closure_copy"], [False, True, False])
    np.testing.assert_array_equal(got["vessel_end_nodes"], [0, 1, 2])


def test_exact_sinus_transfer_refuses_missing_or_ambiguous_parent_and_cut_through_patch():
    pre, tpl, ref, fit = _excised()
    missing = ref["nodes"].copy()
    missing[0, 0] += 1e-12
    with pytest.raises(ValueError, match="parent node"):
        P.excised_prestub(pre, tpl, dict(ref, nodes=missing), fit)
    duplicate = np.vstack((tpl["nodes"], tpl["nodes"][-1]))
    with pytest.raises(ValueError, match="parent node"):
        P.excised_prestub(pre, dict(tpl, nodes=duplicate), ref, fit)
    with pytest.raises(ValueError, match="intersects"):
        P.excised_prestub(pre, tpl, ref, dict(fit, surface_ids=np.array([185, 132, 185, 132])))
    with pytest.raises(ValueError, match="vessel end"):
        P.excised_prestub(pre, tpl, ref, dict(fit, vessel_end_nodes=np.array([0])))
