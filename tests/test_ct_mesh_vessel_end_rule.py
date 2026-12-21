"""Fixed vessel-end nodes by rule (build.distal_vessel_end_nodes) and its contract guard."""

import numpy as np
import pytest

from cardioforger.components.ct_mesh import build as B
from cardioforger.components.ct_mesh import contract

H = 2.0  # mm
NX, NZ = 4, 21  # 4 x 4 nodes across (6 mm), 21 levels along z (0-40 mm)
JUNCTION_Z = 10.0  # atrial myocardium (33) below, passive vessel wall (40) above


def _grid():
    idx = np.arange(NX * NX * NZ).reshape(NZ, NX, NX)
    z, y, x = np.meshgrid(np.arange(NZ), np.arange(NX), np.arange(NX), indexing="ij")
    nodes = np.c_[x.ravel(), y.ravel(), z.ravel()] * H
    cells = []
    for k in range(NZ - 1):
        for j in range(NX - 1):
            for i in range(NX - 1):
                v = [idx[k + a, j + b, i + c] for a in (0, 1) for b in (0, 1) for c in (0, 1)]
                # Freudenthal split of the cube (v0 = 000, v7 = 111): six tetrahedra
                cells.extend(
                    [v[0], v[a], v[a | b], v[7]]
                    for a, b in ((1, 2), (1, 4), (2, 1), (2, 4), (4, 1), (4, 2))
                )
    cells = np.array(cells)
    centre_z = nodes[cells][:, :, 2].mean(1)
    labels = np.where(centre_z < JUNCTION_Z, 33, 40)
    return nodes, cells, labels, idx


def _stub(with_cap=True):
    nodes, cells, labels, idx = _grid()
    top = idx[-1]
    tris = []
    for j in range(NX - 1):
        for i in range(NX - 1):
            a, b, c, d = top[j, i], top[j, i + 1], top[j + 1, i], top[j + 1, i + 1]
            tris += [[a, b, d], [a, d, c]]
    tris = np.array(tris if with_cap else np.empty((0, 3)), np.int64).reshape(-1, 3)
    ids = np.full(len(tris), 181)
    return dict(nodes=nodes, cells=cells, labels=labels, triangles=tris, surface_ids=ids), idx


def _rule(m, ends, report=None):
    return B.distal_vessel_end_nodes(
        m["nodes"],
        m["cells"],
        m["labels"],
        m["triangles"],
        m["surface_ids"],
        np.zeros(len(m["triangles"]), bool),
        ends,
        report=report,
    )


def test_rule_keeps_only_the_distal_end_of_the_vessel_stub():
    m, idx = _stub()
    end = idx[-1].ravel()
    junction = idx[int(JUNCTION_Z / H)].ravel()  # touches atrial cells: the stale junction ring
    middle = idx[12].ravel()  # 24 mm, inside the stub: a stale older end ring
    rep = {}
    kept = _rule(m, np.r_[end, junction, middle], rep)
    assert np.array_equal(kept, np.sort(end))
    assert rep["dropped_non_vessel"] == len(junction)
    assert rep["dropped_not_on_end"] == len(middle)
    assert rep["per_cap"] == {181: len(end)}
    # without given flags the rule still finds the cap rim (here a solid cap: its boundary loop)
    rim = _rule(m, ())
    assert len(rim) == 4 * (NX - 1) and np.isin(rim, end).all()


def test_rule_keeps_a_closed_dome_end_without_cap_rows():
    m, idx = _stub(with_cap=False)
    end, middle = idx[-1].ravel(), idx[12].ravel()
    assert np.array_equal(_rule(m, np.r_[end, middle]), np.sort(end))


def _candidate(m, ends):
    return contract.CandidateMesh(
        nodes=m["nodes"] * 1e-3,
        cells=m["cells"],
        labels=m["labels"],
        triangles=m["triangles"],
        surface_ids=m["surface_ids"],
        basis=None,
        vessel_end_nodes=np.asarray(ends),
    )


@pytest.mark.parametrize("stale_level", [int(JUNCTION_Z / H), 12])
def test_guard_fails_on_stale_end_nodes_and_passes_on_the_rule(stale_level):
    m, idx = _stub()
    end, stale = idx[-1].ravel(), idx[stale_level].ravel()
    bad = contract._fixed_nodes(_candidate(m, np.r_[end, stale]), "candidate")
    assert bad.status == contract.FAIL
    rule = bad.numbers["vessel_end_nodes_rule"]
    assert rule["non_vessel"] + rule["not_on_end"] == len(stale)
    assert rule["clusters"][0]["nodes"] == len(stale)
    assert "distal-end rule" in bad.message
    good = contract._fixed_nodes(_candidate(m, _rule(m, np.r_[end, stale])), "candidate")
    assert good.status == contract.PASS
