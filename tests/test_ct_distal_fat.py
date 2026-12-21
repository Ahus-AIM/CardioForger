"""Geometry checks for a localized distal support deposit and its surface resolution."""

import numpy as np


def test_independent_solid_cuts_retain_a_subgrid_film():
    from cardioforger.components.ct_mesh.groove_deposits import fat_surface

    x, y, z = np.indices((2, 5, 5), dtype=float)
    roof = 0.95 - np.maximum(abs(y - 2), abs(z - 2))
    myocardium = x - 0.25
    artery = 0.75 - x
    assert not (np.minimum(myocardium, artery) > 0).any()
    film = fat_surface(np.zeros(3), 1.0, roof, myocardium, vessel_gap=artery)
    assert film.n_open_edges == 0
    assert film.volume > 1.0
    np.testing.assert_allclose(film.bounds[:2], [0.25, 0.75], atol=1e-6)


def test_solver_fat_budget_counts_all_final_materials_and_accepts_the_exact_limit():
    import pytest

    from cardioforger.components.ct_mesh import fat_budget

    material = [30] * 11 + [40] * 4 + [2002] * 2
    labels = np.array(material + [fat_budget.FAT] * 3 + [fat_budget.SAC] * 5)
    mesh = dict(labels=labels, cells=np.zeros((len(labels), 4), dtype=int))
    report = fat_budget.enforce(mesh)
    assert report["fat_solver_tetrahedra"] == report["maximum_fat_solver_tetrahedra"] == 3
    assert report["nonfat_solver_tetrahedra"] == 17
    assert report["total_solver_tetrahedra"] == 20
    assert report["fat_fraction_of_total"] == 0.15

    over = dict(labels=np.r_[labels, fat_budget.FAT], cells=np.zeros((26, 4), dtype=int))
    with pytest.raises(ValueError, match=r"4 fat / 21 total.*maximum 3 fat"):
        fat_budget.enforce(over)
