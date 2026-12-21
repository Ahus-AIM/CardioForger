"""Canonical EP cells (ep-canonical-v1): order, orientation, gap streams and the EP mesh."""

import numpy as np
import pytest

from cardioforger.core import ep_canonical, fibre_code


def _mesh(seed=3, n=200):
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    points = rng.normal(size=(n, 3)).astype(np.float32)
    cells = Delaunay(points.astype(np.float64)).simplices.astype(np.int64)
    return points, rng.permuted(cells, axis=1)[rng.permutation(len(cells))]


def _volume(points, cells):
    x = points.astype(np.float64)[cells]
    return np.einsum("ij,ij->i", x[:, 1] - x[:, 0], np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]))


def test_canonical_cells_are_sorted_positive_and_the_same_tetrahedra():
    points, cells = _mesh()
    canonical, order = ep_canonical.canonical_cells(points, cells)
    assert sorted(order) == list(range(len(cells)))
    assert np.array_equal(np.sort(canonical, axis=1), np.sort(cells[order], axis=1))
    assert (_volume(points, canonical) > 0).all()
    tuples = np.sort(canonical, axis=1)
    assert (np.diff(tuples[:, 0]) >= 0).all()
    swapped = (canonical[:, 2] > canonical[:, 3]).mean()
    assert 0.2 < swapped < 0.8  # the orientation decides, no stored bit
    # Idempotent: canonical cells are their own canonical form, in order.
    again, identity = ep_canonical.canonical_cells(points, canonical)
    assert np.array_equal(again, canonical) and np.array_equal(identity, np.arange(len(cells)))


def test_cell_streams_round_trip_and_reject_other_orders():
    points, cells = _mesh()
    canonical, _ = ep_canonical.canonical_cells(points, cells)
    streams = ep_canonical.encode_cells(points, canonical)
    assert {k: v.dtype for k, v in streams.items()} == {
        "first": np.uint8,
        "gap1": np.uint32,
        "gap2": np.uint32,
        "gap3": np.uint32,
    }
    assert np.array_equal(ep_canonical.decode_cells(points, streams), canonical)
    with pytest.raises(ValueError, match="canonical form"):
        ep_canonical.encode_cells(points, canonical[:, [0, 1, 3, 2]])
    with pytest.raises(ValueError, match="canonical order"):
        ep_canonical.encode_cells(points, canonical[::-1])


def test_degenerate_or_repeated_vertices_are_rejected():
    points = np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0], [0, 1, 0], [0, 0, 1]], np.float32)
    with pytest.raises(ValueError, match="non-degenerate"):
        ep_canonical.canonical_cells(points, np.array([[0, 1, 2, 3]]))
    with pytest.raises(ValueError, match="distinct"):
        ep_canonical.canonical_cells(points, np.array([[0, 1, 1, 4]]))


def test_ep_mesh_carries_material_and_decoded_frames_only(tmp_path):
    import meshio

    points, cells = _mesh(n=40)
    canonical, _ = ep_canonical.canonical_cells(points, cells)
    rng = np.random.default_rng(1)
    q, _ = np.linalg.qr(rng.normal(size=(len(canonical), 3, 3)))
    codes = fibre_code.encode(q)
    frames = fibre_code.decode(codes)
    material = rng.integers(1, 5, len(canonical)).astype(np.float64)
    ep_canonical.write_ep_mesh(tmp_path / "EP.vtu", points, canonical, material, frames)
    mesh = meshio.read(tmp_path / "EP.vtu")
    assert set(mesh.cell_data) == {"Material", "Fiber", "Sheet", "Sheetnormal"}
    assert np.array_equal(mesh.points, points)
    assert np.array_equal(mesh.get_cells_type("tetra"), canonical)
    assert np.array_equal(mesh.cell_data["Material"][0], material)
    for k, name in enumerate(("Fiber", "Sheet", "Sheetnormal")):
        assert np.array_equal(mesh.cell_data[name][0], frames[:, :, k])


def test_stage_refuses_versions_without_the_fibre_code(tmp_path, monkeypatch):
    from cardioforger.core import main_preparation

    record = {"anatomy": "a+la-apposition-v1"}
    monkeypatch.setattr(main_preparation, "read_main_manifest", lambda data: record)
    with pytest.raises(ValueError, match="coded fibre frames"):
        ep_canonical.prepare_ep_canonical(tmp_path / "d", tmp_path / "o")
    record["anatomy"] = "a" + fibre_code.SUFFIX + ep_canonical.SUFFIX
    with pytest.raises(ValueError, match="already carries"):
        ep_canonical.prepare_ep_canonical(tmp_path / "d", tmp_path / "o")
    record["anatomy"] = "a" + fibre_code.SUFFIX
    with pytest.raises(ValueError, match="reverse mapping tolerance"):
        ep_canonical.prepare_ep_canonical(tmp_path / "d", tmp_path / "o")
    (tmp_path / "o").mkdir()
    with pytest.raises(FileExistsError):
        ep_canonical.prepare_ep_canonical(tmp_path / "d", tmp_path / "o")
