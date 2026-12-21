"""Cap disk triangulation gate on synthetic disks."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import cap_gate as CG


def _disk(n=10, r=5.0, lift=0.0, fan=True):
    a = 2 * np.pi * np.arange(n) / n
    rim = np.c_[r * np.cos(a), r * np.sin(a), lift * np.cos(2 * a)]
    x = np.vstack([rim, [0, 0, 0]])
    t = np.array([(k, (k + 1) % n, n) for k in range(n)]) if fan else np.array(
        [(0, k, k + 1) for k in range(1, n - 1)]
    )  # fmt: skip
    return dict(nodes=x * 1e-3, triangles=t, surface_ids=np.full(len(t), 176),
                closure_copy=np.zeros(len(t), bool))  # fmt: skip


def test_clean_fan_passes_and_numbers():
    r = CG.check_caps(_disk())["176.0"]
    assert r["reversed"] == 0 and r["under_min_quality"] == 0 and r["fails"] == []
    assert r["rim_deviation_fraction"] == pytest.approx(0.0, abs=1e-12)


def test_reversed_triangle_sliver_and_warped_rim_fail():
    m = _disk()
    m["triangles"][3] = m["triangles"][3][[1, 0, 2]]
    with pytest.raises(CG.CapGateError, match="reversed"):
        CG.check_caps(m)
    with pytest.raises(CG.CapGateError, match="quality"):
        CG.check_caps(_disk(n=40, fan=False))  # rim-only chords: slivers
    with pytest.raises(CG.CapGateError, match="rim_deviation"):
        CG.check_caps(_disk(lift=2.0))
    assert CG.check_caps(_disk(lift=2.0), raise_on_fail=False)["176.0"]["fails"] == [
        "rim_deviation"
    ]


def _rim_only(n, sid=176, best=True):
    from cardioforger.components.ct_mesh import cap_triangulation as CT

    m = _disk(n=n, fan=False)  # rim nodes 0..n-1 plus an unused center node
    x = m["nodes"] * 1e3
    if best:
        m["triangles"] = CT.best_triangulation(x, np.arange(n), np.array([0, 0, 1.0]))[0]
    m["surface_ids"] = np.full(len(m["triangles"]), sid)
    return m


def test_rim_only_disk_passes_at_its_rim_optimum_even_under_the_pipeline_floor():
    m = _rim_only(80)  # a fine rim: no rim-only triangulation reaches q 0.1
    r = CG.check_caps(m, CG.CapGateParameters(rim_only_ids=(176,)), raise_on_fail=False)["176.0"]
    assert r["quality_min"] < 0.1 and r["fails"] == [] and r["criterion"].startswith("rim-only")
    assert r["quality_min"] == pytest.approx(r["rim_optimum_q"])
    with pytest.raises(CG.CapGateError, match="quality"):  # as a pipeline-built cap it fails
        CG.check_caps(m)


def test_rim_only_disk_with_a_poor_triangulation_fails():
    m = _rim_only(40, best=False)  # fan from rim node 0 on an uneven rim: below the optimum
    a = 2 * np.pi * np.arange(40) / 40
    m["nodes"][:40, :2] *= (1 + 0.3 * np.cos(3 * a))[:, None]
    r = CG.check_caps(m, CG.CapGateParameters(rim_only_ids=(176,)), raise_on_fail=False)["176.0"]
    assert "not_rim_optimum" in r["fails"] and r["quality_min"] < r["rim_optimum_q"]


def test_rim_only_valve_disk_has_no_planarity_limit():
    m = _rim_only(30, sid=172)
    m["nodes"][:30:2, 2] += 4e-3  # alternating lift beyond 0.35 of the rim radius (5 mm)
    prm = CG.CapGateParameters(rim_only_ids=(172,))
    r = CG.check_caps(m, prm, raise_on_fail=False)["172.0"]
    assert r["rim_deviation_fraction"] > 0.35 and "rim_deviation" not in r["fails"]
