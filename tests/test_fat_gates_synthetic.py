"""Small synthetic cases of the fat-in-heart report of the shell fat gates and of the fat cell
budget."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import fat_volume as FV


def test_stage_budget_is_the_preparation_rule():

    from cardioforger.components.ct_mesh import fat_budget as FB

    allowed = FB.maximum_fat_tetrahedra(251219)  # the v3 heart
    assert allowed == 44332 and FB.MAXIMUM_SHARE == 0.15
    labels = np.r_[np.full(251219, 30), np.full(allowed, FB.FAT)]
    rep = FB.enforce({"cells": np.zeros((len(labels), 4), int), "labels": labels})
    assert rep["maximum_fat_solver_tetrahedra"] == allowed
    labels = np.r_[labels, FB.FAT]
    with pytest.raises(ValueError, match="budget exceeded"):
        FB.enforce({"cells": np.zeros((len(labels), 4), int), "labels": labels})


def test_thicker_minimum_retreats_the_footprint_but_keeps_vessel_faces():
    from cardioforger.components.ct_mesh import fat_surface as FS

    n = 40
    g = np.stack(np.meshgrid(np.arange(n), np.arange(n), indexing="ij"), -1).reshape(-1, 2) * 1.0
    x = np.c_[g, np.zeros(len(g))]
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = (
        idx[:-1, :-1].ravel(),
        idx[1:, :-1].ravel(),
        idx[1:, 1:].ravel(),
        idx[:-1, 1:].ravel(),
    )
    f = np.vstack([np.c_[a, b, c], np.c_[a, c, d]])
    cx = x[f].mean(1)[:, 0]
    th = np.clip(cx / 10.0, 0, None)  # thickness grows 0.1 mm per mm along x
    allowed = np.ones(len(f), bool)
    keep = (np.abs(x[f].mean(1)[:, 1] - 20) < 1.5) & (cx < 12)  # a vessel running into thin fat
    p = FS.FatSurfaceParameters(dilate_mm=0.0, ventricle_dilate_mm=0.0)
    c05, _ = FS.footprint(x, f, th, allowed, p, keep=keep)
    p15 = FS.FatSurfaceParameters(thickness_min_mm=1.5, dilate_mm=0.0, ventricle_dilate_mm=0.0)
    c15, _ = FS.footprint(x, f, th, allowed, p15, keep=keep)
    thin = ~keep & (cx < 14)
    assert c15.sum() < c05.sum() and (c15 & thin).sum() < (c05 & thin).sum()
    assert c15[keep].mean() > 0.9  # vessel faces survive (clean_rim may trim the strip end)


def _cube_heart():
    """Unit cube split into six tets around the diagonal 0-6; top face z=1 is nodes 4-7."""
    x = np.array(
        [[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0], [0, 0, 1], [1, 0, 1], [1, 1, 1], [0, 1, 1]],
        float,
    )
    cells = np.array(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]]
    )
    return x, cells


def test_fat_in_heart_report_counts_inside_nodes_and_overlapping_tets_not_shared_faces():
    x, cells = _cube_heart()
    loc = FV.HeartLocator(x, cells)
    assert loc.inside(np.array([[0.5, 0.45, 0.3]]))[0]
    assert not loc.inside(np.array([[0.5, 0.5, 1.0], [0.0, 0.0, 0.0], [0.5, 0.5, 1.2]])).any()
    # fat tet on the top face (nodes 4, 5, 6): apex above, then dipped into the heart
    for apex_z, inside in ((1.3, 0), (0.8, 1)):
        P = np.vstack([x, [[0.7, 0.4, apex_z]]])
        FT = np.array([[4, 5, 6, 8]])
        rep = FV.fat_in_heart_report(P, FT, len(x), loc)
        assert rep["fat_only_nodes_inside_heart_tets"] == inside
        assert rep["fat_tets_overlapping_heart_tets"] == inside
