import numpy as np
import pytest

from cardioforger.components.ct_mesh import cap_triangulation as CT
from cardioforger.components.ct_mesh import joint_vessel as V
from cardioforger.components.ct_mesh.cap_gate import disk_numbers


def _ring(n, r=10.0, wobble=0.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rr = r * (1 + wobble * np.cos(5 * a))
    return np.c_[rr * np.cos(a), rr * np.sin(a), np.zeros(n)]


def test_best_triangulation_beats_the_strip_keeps_the_rim_and_has_no_reversed_triangle():
    x = _ring(40, wobble=0.15)
    loop = np.arange(40)
    strip = V.cap_triangles(loop)
    best, q = CT.best_triangulation(x, loop, np.array([0, 0, 1.0]))
    assert len(best) == 38 and np.unique(best).size == 40
    assert q >= CT.quality(x, strip).min() and q == pytest.approx(CT.quality(x, best).min())
    assert disk_numbers(x, best)["reversed"] == 0
    assert CT.rim_loop(best).size == 40


def test_retriangulate_disk_keeps_rim_edges_and_winding():
    x = _ring(30)
    old = V.cap_triangles(np.arange(30))[:, [0, 2, 1]]  # wound against +z
    new = CT.retriangulate_disk(x, old)
    rim = lambda t: {e for f in t for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0]))}  # noqa: E731
    ro, rn = rim(old), rim(new)
    assert {e for e in ro if e[::-1] not in ro} == {e for e in rn if e[::-1] not in rn}


def test_nonconvex_rim_diagonals_stay_inside():
    x = np.array([[0, 0, 0], [4, 0, 0], [4, 4, 0], [2, 1, 0], [0, 4, 0]], float)
    t, _ = CT.best_triangulation(x, np.arange(5), np.array([0, 0, 1.0]))
    assert disk_numbers(x, t)["reversed"] == 0
    a2 = np.cross(x[t[:, 1]] - x[t[:, 0]], x[t[:, 2]] - x[t[:, 0]])[:, 2].sum() / 2
    assert a2 == pytest.approx(10.0)  # the polygon's area: no triangle outside it


def test_unusable_rims_fail_with_numbers():
    x = _ring(12)
    x[::2, 2] = 8.0  # 4 mm off the mid plane at radius 10
    with pytest.raises(CT.CapRepairError, match="out of plane"):
        CT.retriangulate_disk(x, V.cap_triangles(np.arange(12)))
    bow = np.array([[0, 0, 0], [2, 2, 0], [2, 0, 0], [0, 2, 0]], float)
    with pytest.raises(CT.CapRepairError, match="crosses itself"):
        CT.best_triangulation(bow, np.arange(4), np.array([0, 0, 1.0]))


def test_forbidden_triangles_are_not_used():
    x = _ring(8)
    loop = np.arange(8)
    t, _ = CT.best_triangulation(x, loop, np.array([0, 0, 1.0]))
    ban = {tuple(sorted(f)) for f in t.tolist()[:1]}
    t2, _ = CT.best_triangulation(x, loop, np.array([0, 0, 1.0]), ban)
    assert not ({tuple(sorted(f)) for f in t2.tolist()} & ban)
