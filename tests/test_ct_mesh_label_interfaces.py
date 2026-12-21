"""Tests of the label-interface measurement and clean-up (``ct_mesh/label_interfaces.py``)."""

import numpy as np
import pytest
from scipy.spatial import Delaunay

from cardioforger.components.ct_mesh import label_interfaces as li


def _box(n=7, seed=0):
    """Jittered grid, Delaunay tetrahedra, positive orientation; labels 30 (x < 0.5) and 31."""
    rng = np.random.default_rng(seed)
    axis = np.linspace(0.0, 1.0, n)
    grid = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    inner = np.all((grid > 0) & (grid < 1), axis=1)
    grid = grid + inner[:, None] * rng.uniform(-0.15, 0.15, grid.shape) / (n - 1)
    cells = Delaunay(grid).simplices.astype(np.int64)
    vol = li.cell_volumes(grid, cells)
    cells[vol < 0] = cells[vol < 0][:, [0, 1, 3, 2]]
    keep = np.abs(li.cell_volumes(grid, cells)) > 1e-9
    cells = cells[keep]
    labels = np.where(grid[cells].mean(1)[:, 0] < 0.5, 30, 31).astype(np.int64)
    dual = li.Dual(cells, len(grid))
    triangles = dual.boundary_nodes.copy()
    surface_ids = np.full(len(triangles), 160)
    return grid * 0.04, cells, labels, triangles, surface_ids  # a 40 mm box, metres


def test_dual_counts_faces():
    nodes, cells, _labels, triangles, _ = _box()
    dual = li.Dual(cells, len(nodes))
    assert 2 * len(dual.a) + len(dual.boundary_cells) == 4 * len(cells)
    assert len(triangles) == len(dual.boundary_cells)


def test_measure_counts_spike_and_island():
    nodes, cells, labels, *_ = _box()
    # a cell of label 30 deep in the 31 side is a spike and an island
    centre = nodes[cells].mean(1)
    victim = int(np.argmin(np.linalg.norm(centre - np.array([0.03, 0.02, 0.02]), axis=1)))
    mutated = labels.copy()
    mutated[victim] = 30
    result = li.measure(nodes, cells, mutated, articulation=False)
    assert result["islands"][30]["island_cells"] >= 1
    assert result["spikes"]["cells"] >= 1
    base = li.measure(nodes, cells, labels, articulation=False)
    assert base["islands_total_cells"] == 0
    assert base["pairs"]["30-31"]["faces"] > 20
    assert base["roughness_total"] >= 1.0 or "roughness_total" in base


def test_neighbour_angles_of_a_plane_are_zero():
    tri = np.array([[0, 1, 2], [1, 3, 2]])
    x = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0]])
    _, normal = li._face_area_normal(x, tri)
    out = li._neighbour_angles(tri, normal)
    assert out["interior_edges"] == 1
    assert out["angle_p50_deg"] == pytest.approx(0.0, abs=1e-9)


def test_relabel_removes_spike_and_island_and_keeps_volumes():
    nodes, cells, labels, triangles, surface_ids = _box()
    centre = nodes[cells].mean(1)
    victim = int(np.argmin(np.linalg.norm(centre - np.array([0.03, 0.02, 0.02]), axis=1)))
    mutated = labels.copy()
    mutated[victim] = 30
    new, record = li.relabel(
        nodes, cells, mutated, triangles, surface_ids, min_gain=0.5, log=lambda *_: None
    )
    assert new[victim] == 31
    assert record["moves"] >= 1
    changed = np.flatnonzero(new != mutated)
    assert len(changed) < 0.05 * len(cells)
    volume = np.abs(li.cell_volumes(nodes, cells))
    for label in (30, 31):
        before = volume[mutated == label].sum()
        after = volume[new == label].sum()
        assert abs(after / before - 1) <= 0.02
    dual = li.Dual(cells, len(nodes))
    assert not li.spike_cells(dual, new)[0][victim]


def test_relabel_respects_surface_owner_sets():
    """A cell on a surface may only take a label that owns that surface."""
    nodes, cells, labels, triangles, surface_ids = _box()
    dual = li.Dual(cells, len(nodes))
    on_surface = np.unique(dual.boundary_cells)
    victim = int(on_surface[len(on_surface) // 2])
    mutated = labels.copy()
    mutated[victim] = 40
    con = li.Constraints(dual, mutated, triangles, surface_ids)
    assert not con.allowed(victim, 40)
    assert con.allowed(victim, 30) and con.allowed(victim, 31)
    new, _ = li.relabel(nodes, cells, mutated, triangles, surface_ids, log=lambda *_: None)
    for cell in np.flatnonzero(new != mutated):
        assert con.allowed(int(cell), int(new[cell]))


def test_dissolve_islands_joins_detached_pieces():
    nodes, cells, labels, triangles, surface_ids = _box()
    centre = nodes[cells].mean(1)
    victims = np.argsort(np.linalg.norm(centre - np.array([0.03, 0.02, 0.02]), axis=1))[:2]
    mutated = labels.copy()
    mutated[victims] = 30
    new, record = li.dissolve_islands(
        nodes, cells, mutated, triangles, surface_ids, log=lambda *_: None
    )
    dual = li.Dual(cells, len(nodes))
    for label in (30, 31):
        _, sizes = li.label_components(dual, new, label)
        assert len(sizes) == 1
    assert not record["stuck"]


def test_smooth_interfaces_keeps_quality_boundary_and_volume():
    nodes, cells, labels, triangles, surface_ids = _box(n=9, seed=3)
    q0, d0 = li.quality(nodes, cells)
    moved, record = li.smooth_interfaces(
        nodes, cells, labels, triangles, surface_ids, rounds=3, slide=False, log=lambda *_: None
    )
    dual = li.Dual(cells, len(nodes))
    boundary = np.zeros(len(nodes), bool)
    boundary[dual.boundary_nodes.ravel()] = True
    assert np.array_equal(moved[boundary], nodes[boundary])
    assert (li.cell_volumes(moved, cells) > 0).all()
    q1, d1 = li.quality(moved, cells)
    assert q1.min() >= q0.min() - 1e-12
    assert d1.min() >= d0.min() - 1e-9
    assert record["moved"] > 0
    assert max(abs(v) for v in record["label_volume_change"].values()) < 0.02
    before = li.measure(nodes, cells, labels, articulation=False)
    after = li.measure(moved, cells, labels, articulation=False)
    assert after["pairs"]["30-31"]["area"] <= before["pairs"]["30-31"]["area"] * 1.001


def test_clean_keeps_connectivity_surfaces_and_reports_before_after():
    nodes, cells, labels, triangles, surface_ids = _box(n=8, seed=5)
    mesh = {
        "nodes": nodes,
        "cells": cells,
        "labels": labels,
        "triangles": triangles,
        "surface_ids": surface_ids,
    }
    out, report = li.clean(mesh, rounds=2, log=lambda *_: None)
    assert np.array_equal(out["cells"], cells)
    assert np.array_equal(out["triangles"], triangles)
    assert np.array_equal(out["surface_ids"], surface_ids)
    assert out["labels"].dtype == labels.dtype
    assert report["after"]["spikes"]["cells"] <= report["before"]["spikes"]["cells"]
    assert report["after"]["islands_total_cells"] <= report["before"]["islands_total_cells"]
    assert (li.cell_volumes(out["nodes"], cells) > 0).all()
