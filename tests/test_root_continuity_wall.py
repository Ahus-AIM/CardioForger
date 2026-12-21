"""Root continuity wall: mesh tools without data, and the prepared data version."""

import builtins
import json
from pathlib import Path

import numpy as np
import pytest

from cardioforger.core import root_continuity_wall as rw

DATA = Path(__file__).resolve().parents[1] / "data/main-root6"


def test_tetgen_import_is_guarded_and_names_the_extra(monkeypatch):
    real = builtins.__import__

    def refuse(name, *args, **kwargs):
        if name == "tetgen":
            raise ModuleNotFoundError("no tetgen")
        return real(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", refuse)
    with pytest.raises(ImportError, match="prep-mesh"):
        rw._tetgen()


def test_tetgen_meshes_a_cube():
    pytest.importorskip("tetgen", reason="optional prep-mesh extra (TetGen) not installed")
    points = np.array([[x, y, z] for x in (0, 1) for y in (0, 1) for z in (0, 1)], float)
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    faces = np.array([t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))], np.int32)
    nodes, tets, *_ = rw._tetgen().TetGen(points, faces).tetrahedralize(switches="pq1.5Q")
    volume = np.abs(rw._signed(np.asarray(nodes), np.asarray(tets))).sum()
    assert volume == pytest.approx(1.0)


def test_split_prisms_is_conforming_and_positive():
    bottom = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]], float)
    points = np.vstack([bottom, bottom + np.array([0, 0, 0.5])])
    prisms = np.array([[0, 1, 2, 4, 5, 6], [1, 3, 2, 5, 7, 6]])
    tets = rw.split_prisms(prisms, points)
    assert len(tets) == 6
    assert (rw._signed(points, tets) > 0).all()
    assert rw._signed(points, tets).sum() == pytest.approx(0.5)
    faces, _ = rw._tet_faces(tets)
    _, counts = np.unique(np.sort(faces, 1), axis=0, return_counts=True)
    assert counts.max() == 2  # the shared quad is split the same way from both sides


def test_ear_clip_with_hole_covers_the_annulus():
    outer = np.array([[0, 0], [4, 0], [4, 4], [0, 4]], float)
    hole = np.array([[1, 1], [1, 3], [3, 3], [3, 1]], float)  # clockwise
    q = np.vstack([outer, hole])
    polygon = rw.polygon_with_hole(q, [0, 1, 2, 3], [4, 5, 6, 7])
    triangles = rw.ear_clip(q, polygon)
    area = sum(abs(rw._polygon_area(q[t])) for t in triangles)
    assert area == pytest.approx(16 - 4)
    flipped = rw.delaunay_flip(q, triangles)
    assert len(flipped) == len(triangles)


def test_orifice_ring_connector_closes_the_tunnel():
    from cardioforger.flow.connected_flow_geometry import (
        orifice_ring_connector,
        validate_closed_genus_zero,
    )

    k = 12
    angle = 2 * np.pi * np.arange(k) / k
    ring = lambda z: np.c_[np.cos(angle), np.sin(angle), np.full(k, z)]  # noqa: E731
    reference = np.vstack([ring(0.0), ring(1.0)])
    tunnel = []
    for i in range(k):
        a, b, c, d = i, (i + 1) % k, k + (i + 1) % k, k + i
        tunnel += [(a, b, c), (a, c, d)]  # outward from the axis
    disk = [(k, k + i, k + i + 1) for i in range(1, k - 1)]  # top, normal +z (out of the tunnel)
    faces = np.array(tunnel + disk)
    owners = np.r_[np.full(len(tunnel), 37), np.full(len(disk), -1)]
    disk_mask = np.r_[np.zeros(len(tunnel), bool), np.ones(len(disk), bool)]
    found, section, connector = orifice_ring_connector(faces, owners, disk_mask, 37, reference)
    assert found.sum() == len(tunnel)
    assert len(section) == k - 2
    assert validate_closed_genus_zero(connector)["genus"] == 0
    volume = (
        np.einsum(
            "ij,ij->i",
            reference[connector[:, 0]],
            np.cross(reference[connector[:, 1]], reference[connector[:, 2]]),
        ).sum()
        / 6
    )
    assert volume > 0


def _gradient(x, cells):
    edges = (x[cells[:, 1:]] - x[cells[:, :1]]).transpose(0, 2, 1)
    inverse = np.linalg.inv(edges)
    return np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1), np.abs(
        np.linalg.det(edges)
    ) / 6


def test_match_references_makes_relabelled_cells_stress_free(tmp_path):
    from cardioforger.core.root_continuity_prepare import match_references

    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]], float) * 1e-3
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    inflated = nodes * [1.1, 1.0, 0.95]
    gradient, volume = _gradient(nodes, cells)
    parameters = np.zeros((2, 12))
    parameters[:, 10] = 31
    source = {
        "cells": cells,
        "nodes": nodes,
        "initial_position": inflated,
        "gradient": gradient,
        "volume": volume,
        "basis": np.repeat(np.eye(3)[None], 2, 0),
        "parameters": parameters,
    }
    np.savez(tmp_path / "source.npz", **source)
    case = {**source, "parameters": parameters.copy()}
    case["parameters"][1, 10] = 37  # myocardium relabeled into a widened ring
    np.savez(tmp_path / "case.npz", **case)
    report = match_references(
        tmp_path / "case.npz", tmp_path / "source.npz", np.arange(2), np.arange(5)
    )
    out = np.load(tmp_path / "case.npz")
    deformation = np.einsum("nai,naj->nij", inflated[cells], out["gradient"])
    assert np.array_equal(out["gradient"][0], gradient[0])  # kept, unmoved: exact source reference
    assert np.allclose(deformation[1], np.eye(3), atol=1e-12)  # relabeled: stress-free at design
    assert report["of_which_relabelled_kept_cells"] == 1


def test_rounded_identity_accepts_only_the_recorded_root6_reindex(tmp_path):
    from cardioforger.components.shell_rounded_input import (
        MAIN_ROOT5_AORTIC_FINGERPRINT,
        prepared_rounded_identity,
    )

    registration = {
        "aortic_root": {"shell_registration": {"template_roll_deg": 129.55748132074328}}
    }

    def write(name, provenance):
        metadata = {"fingerprint": "f" * 64, "provenance": {**registration, **provenance}}
        np.savez(tmp_path / name, metadata=json.dumps(metadata))
        return tmp_path / name

    root6 = write(
        "root6.npz",
        {
            "root_continuity_source_fingerprint": MAIN_ROOT5_AORTIC_FINGERPRINT,
            "root_continuity_reindex": "re-indexed",
        },
    )
    identity = prepared_rounded_identity(root6)
    assert identity["root_continuity_source_fingerprint"] == MAIN_ROOT5_AORTIC_FINGERPRINT
    with pytest.raises(ValueError, match="main-root5"):
        prepared_rounded_identity(
            write(
                "other.npz",
                {
                    "root_continuity_source_fingerprint": "0" * 64,
                    "root_continuity_reindex": "re-indexed",
                },
            )
        )


def _tube_wall(rng=None, noise_m=0.0, spike=False):
    """Hollow cylinder of new wall cells (40) with its lumen, an orifice disk (173) on the
    inlet ring and the outlet ring: a small stand-in for the root6 wall capture."""
    from types import SimpleNamespace

    k, m, r = 16, 6, (5e-3, 7e-3)
    idx = lambda a, i, j: (j * k + a % k) * 2 + i  # noqa: E731  (angle, inner/outer, layer)
    x = np.array(
        [
            [r[i] * np.cos(2 * np.pi * a / k), r[i] * np.sin(2 * np.pi * a / k), j * 1.5e-3]
            for j in range(m + 1)
            for a in range(k)
            for i in (0, 1)
        ]
    )
    cells = []
    for j in range(m):
        for a in range(k):
            # Kuhn split of the hexahedron (corner bits: radius, angle, layer): conforming
            corners = {
                (di, da, dj): idx(a + da, di, j + dj)
                for di in (0, 1)
                for da in (0, 1)
                for dj in (0, 1)
            }
            for order in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
                p, tet = [0, 0, 0], [corners[(0, 0, 0)]]
                for axis in order:
                    p[axis] = 1
                    tet.append(corners[tuple(p)])
                cells.append(tet)
    cells = np.array(cells)
    sv = rw._signed(x, cells)
    cells[sv < 0] = cells[sv < 0][:, [0, 1, 3, 2]]
    inner = np.array([idx(a, 0, j) for j in range(m + 1) for a in range(k)])
    if spike:  # a new cell folded over one lumen face (base shared, apex inside the wall)
        a, b, c = idx(3, 0, 2), idx(4, 0, 2), idx(4, 0, 3)
        x = np.vstack([x, (x[a] + x[b] + x[c]) / 3 * 1.06])
        tet = np.array([[a, b, c, len(x) - 1]])
        if rw._signed(x, tet)[0] < 0:
            tet = tet[:, [0, 2, 1, 3]]
        cells = np.vstack([cells, tet])
    if rng is not None:
        x = x + rng.normal(scale=noise_m / np.sqrt(3), size=x.shape)
        cells = cells[rng.permutation(len(cells))]
    n = len(x)
    ring = [idx(a, 0, 0) for a in range(k)]
    disk = np.array([[ring[0], ring[i], ring[i + 1]] for i in range(1, k - 1)])
    lumen = SimpleNamespace(inlet=np.arange(k), outlet=np.arange(m * k, (m + 1) * k))
    out = {
        "states": {"inflated": x},
        "triangles": disk,
        "surface_ids": np.full(len(disk), rw.VESSELS["aortic"]["orifice_surface"]),
    }
    wall = {
        "x": x,
        "cells": cells,
        "labels": np.full(len(cells), 40),
        "cell_source": np.full(len(cells), -1),
        "node_source": np.r_[np.arange(n - spike), np.full(int(spike), -1)],
        "lumen": lumen,
        "lumen_nodes": inner,
    }
    return out, wall


def _tube_capture(out, wall):
    from cardioforger.core.root_continuity import boundary_faces

    faces, owner = boundary_faces(wall["cells"])
    tri = wall["node_source"].argsort()[: len(out["states"]["inflated"])][out["triangles"]]
    return rw.capture_root_lumen(
        wall["x"],
        faces,
        owner,
        wall["labels"],
        tri,
        out["surface_ids"],
        wall["lumen_nodes"],
        wall["lumen"],
        rw.VESSELS["aortic"],
    )


def test_root_lumen_capture_closes_under_permuted_cells_and_50um_noise():
    """The capture is topological: cell order and 50 um coordinate noise do not change the closed
    lumen."""
    out, wall = _tube_wall()
    reference = _tube_capture(out, wall)
    assert not len(reference["open_edges"]) and reference["flood"] == "free boundary"
    key = lambda f: {tuple(sorted(t)) for t in f.tolist()}  # noqa: E731
    for seed in range(4):
        out, wall = _tube_wall(np.random.default_rng(seed), 50e-6)
        assert (rw._signed(wall["x"], wall["cells"]) > 0).all()
        capture = _tube_capture(out, wall)
        assert not len(capture["open_edges"])
        assert key(capture["root_faces"]) == key(reference["root_faces"])
        repaired, report = rw.repair_root_lumen(out, wall)
        assert repaired is wall and report["peeled_cells"] == 0


def test_root_lumen_repair_peels_a_folded_spike_and_keeps_the_gate():
    for rng in (None, np.random.default_rng(7)):
        out, wall = _tube_wall(rng, 50e-6, spike=True)
        assert len(_tube_capture(out, wall)["open_edges"])  # the fold opens the lumen
        repaired, report = rw.repair_root_lumen(out, wall)
        assert report["peeled_cells"] == 1 and report["open_edges_per_round"][-1] == 0
        assert len(repaired["x"]) == len(wall["x"]) - 1  # the spike's own node goes
        assert len(repaired["cells"]) == len(wall["cells"]) - 1
        assert not len(_tube_capture(out, repaired)["open_edges"])
    # without a removable cell the repair leaves the wall as it is (the check then fails)
    out, wall = _tube_wall(spike=True)
    wall = {**wall, "cell_source": np.zeros(len(wall["cells"]), int)}
    repaired, report = rw.repair_root_lumen(out, wall)
    assert report["peeled_cells"] == 0 and report["open_edges_per_round"][-1] > 0
