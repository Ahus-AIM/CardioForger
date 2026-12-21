"""Fixed hull sac: builder, case surgery, contact against fixed cell-less nodes."""

import itertools
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from cardioforger.components.ct_mesh import contract, fixed_sac, fixed_sac_case
from cardioforger.coupling.fixed_sac import FixedSac
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.mechanics.sliding_contact import SlidingContactBoundary


@pytest.fixture(params=("cpu", "cuda:0"))
def device(request):
    if request.param.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    return request.param


def fixed_slave_faces(device, gap):
    """Moving heart face over a fixed sac face (slave nodes in no cell, fixed)."""
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], device=device, dtype=torch.float64
    )
    nodes = torch.cat((nodes, nodes + nodes.new_tensor([0, 0, gap])))
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3:] = True
    contact = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5]], device=device),
        fixed=fixed,
        alpha=1e8,
    )
    return nodes, contact, fixed


def test_fixed_sac_separation_zero_traction_penetration_pushes_heart_back(device):
    nodes, contact, _ = fixed_slave_faces(device, 0.001)
    torch.testing.assert_close(contact.force(nodes), torch.zeros_like(nodes))
    assert contact.linearize(nodes).indices.numel() == 0
    through = nodes.clone()
    through[:3, 2] += 0.0015  # heart face 0.5 mm beyond the sac
    force = contact.force(through)
    assert bool((force[:3, 2] > 0).all())  # residual sign: the physical force points back (-z)
    assert bool((force[3:] == 0).all())  # the fixed sac carries no force
    torch.testing.assert_close(force[:3, :2], torch.zeros_like(force[:3, :2]), atol=1e-15, rtol=0)
    # the reaction equals the penalty times the penetration depth over the face area
    assert float(force[:3, 2].sum()) == pytest.approx(1e8 * 0.0005 * 0.5e-4, rel=1e-9)


def test_fixed_sac_tangent_matches_finite_difference_and_ignores_fixed_directions(device):
    nodes, contact, fixed = fixed_slave_faces(device, -0.0005)
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    epsilon = 1e-8
    free_direction = direction.masked_fill(fixed, 0)
    numerical = (
        contact.force(nodes + epsilon * free_direction)
        - contact.force(nodes - epsilon * free_direction)
    ) / (2 * epsilon)
    tangent = contact.linearize(nodes).apply(direction)
    torch.testing.assert_close(tangent, numerical, atol=1e-6, rtol=1e-6)
    assert bool((tangent[3:] == 0).all())


def tiny_case(device, extra_sac=True):
    from cardioforger.core.case import MechanicalCase

    x = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.01]], device=device, dtype=torch.float64
    )
    sac = torch.tensor(
        [[-0.01, -0.01, 0.02], [0.03, -0.01, 0.02], [-0.01, 0.03, 0.02]], device=device
    )
    xyz = torch.cat((x, sac.to(x.dtype)))
    cells = torch.tensor([[0, 1, 2, 3]], device=device)
    edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(1, 2)
    inverse = torch.linalg.inv(edges)
    gradient = torch.cat((-inverse.sum(1, keepdim=True), inverse), dim=1)
    params = xyz.new_zeros((1, 12))
    params[:, [1, 2, 9, 11]] = xyz.new_tensor([1e4, 1e5, 1100, -1 / 3])
    params[:, 10] = 31
    fixed = torch.zeros_like(xyz, dtype=torch.bool)
    fixed[4:] = True
    heart_face = torch.tensor([[1, 2, 3]], device=device)
    surfaces = {195: heart_face, 194: torch.tensor([[4, 5, 6]], device=device)}
    metadata = {
        "fixed_sac": {
            "contact_penalty_pa_per_m": 1e8,
            "contact_search_m": 0.02,
            "maximum_contact_penetration_m": 5e-4,
        }
    }
    return MechanicalCase(
        xyz,
        cells,
        gradient,
        torch.linalg.det(edges).abs() / 6,
        torch.eye(3, dtype=xyz.dtype, device=device).repeat(1, 1, 1),
        params,
        fixed,
        surfaces,
        metadata,
    )


def test_fixed_sac_runtime_validation(device):
    case = tiny_case(device)
    space = FixedSac(case)
    contact = space.contact_boundary(case)
    assert contact.alpha == 1e8
    gap, active = contact.signed_gaps(case.nodes)
    assert bool(active.any()) and bool((gap > 0).all())
    assert bool(space.contact_valid(contact, case.nodes))
    pushed = case.nodes.clone()
    pushed[1:4, 2] += 0.02  # heart through the sac by more than the gate allows
    assert not bool(space.contact_valid(contact, pushed))
    assert space.identity["fluid"] == "none"
    # a sac node that belongs to a cell, or a free sac node, is refused
    bad = tiny_case(device)
    bad.fixed[4, 0] = False
    with pytest.raises(ValueError, match="fixed in all directions"):
        FixedSac(bad)
    bad = tiny_case(device)
    bad.cells = torch.tensor([[0, 1, 2, 4]], device=device)
    with pytest.raises(ValueError, match="belong to no cell"):
        FixedSac(bad)
    bad = tiny_case(device)
    bad.surfaces[161] = bad.surfaces[194]
    with pytest.raises(ValueError, match="pad"):
        FixedSac(bad)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mechanics required")
def test_cellless_fixed_sac_nodes_are_harmless_in_the_fem_step():
    from cardioforger.mechanics.fem import Mechanics

    case = tiny_case("cuda:0")
    contact = FixedSac(case).contact_boundary(case)
    mechanics = Mechanics(case, newton_iterations=6, linear_iterations=48)
    state = mechanics.initial_state(settle=False)
    before = state.position.clone()
    # pressure on the heart face pushes it into the sac plane 1 cm away: contact must hold it back
    out, diagnostics = mechanics.advance(state, 0.001, {195: 5e5}, tension=None, boundary=contact)
    assert torch.isfinite(out.position).all()
    assert bool((out.position[4:] == before[4:]).all())
    assert float(diagnostics[1]) > 0


# ---------------------------------------------------------------- builder on a synthetic heart
def synthetic_heart(seed=0):
    rng = np.random.default_rng(seed)
    pts, labels = [], []

    def add(points, label):
        for p in points:
            pts.append(p)
            labels.append(label)

    def sphere(n, scale, centre):
        v = rng.normal(size=(n, 3))
        return centre + scale * v / np.linalg.norm(v, axis=1, keepdims=True)

    add(sphere(600, [0.04, 0.03, 0.05], [0, 0, -0.04]), 31)
    add(sphere(400, [0.03, 0.03, 0.04], [0.05, 0, -0.04]), 30)
    angle = np.linspace(0, 2 * np.pi, 80, endpoint=False)
    ring = np.c_[0.04 * np.cos(angle) + 0.02, 0.03 * np.sin(angle), np.zeros_like(angle)]
    add(ring[:40], 36)
    add(ring[40:], 37)
    dome = sphere(800, [0.04, 0.03, 0.06], [0.02, 0, 0.0])
    add(dome[dome[:, 2] > 0], 32)
    add(rng.normal(size=(60, 3)) * 0.002 + [0.02, 0.0, 0.07], 40)  # a vessel above the atria
    add(
        rng.normal(size=(60, 3)) * 0.002 + [0.082, 0.0, -0.02], 40
    )  # a vessel crossing the side of the hull
    nodes = np.array(pts)
    labels = np.array(labels)
    cells = []
    for lab in np.unique(labels):
        ids = np.nonzero(labels == lab)[0]
        cells.extend(ids[k : k + 4] for k in range(0, len(ids) - 3, 4))
    cells = np.array(cells)
    return nodes, cells, labels[cells[:, 0]]


def test_builder_hull_sac_meets_its_checks_and_leaves_holes_at_vessels():
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None, film_offset_m=0.002, grid_m=0.002, target_triangles=600, workers=1
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    checks = fixed_sac.check_fixed_sac(sac, nodes, cells, labels)
    assert all(c.status == contract.PASS for c in checks), [c.message for c in checks]
    assert sac.record["minimum_faced_gap_mm"] >= 1.0
    assert sac.record["heart_nodes_through"] == 0
    assert sac.record["boundary_loops"] >= 2  # the cut rim and at least one vessel hole
    vessel = nodes[labels_to_nodes(cells, labels, 40)]
    triangle_centres = sac.nodes_m[sac.triangles].mean(1)
    distance = np.linalg.norm(triangle_centres[:, None] - vessel[None], axis=2).min()
    assert distance > parameters.vessel_clearance_m


def heart_with_vessel_through_the_hull(radius=0.02):
    """The synthetic heart with a wide vessel whose wall (a ring of nodes, label 40) crosses the
    side of the hull: its lumen is much wider than the clearance, so the hull sheet inside it is
    more than the clearance from every wall node."""
    nodes, cells, labels = synthetic_heart()
    angle = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    rings = [
        np.c_[np.full_like(angle, x), radius * np.cos(angle), -0.04 + radius * np.sin(angle)]
        for x in (0.0825, 0.0845, 0.0865)
    ]
    ring = np.vstack(rings)
    ids = np.arange(len(nodes), len(nodes) + len(ring))
    nodes = np.vstack([nodes, ring])
    cells = np.vstack([cells, ids[: len(ids) // 4 * 4].reshape(-1, 4)])
    labels = np.concatenate([labels, np.full(len(ids) // 4, 40)])
    return nodes, cells, labels


def test_builder_removes_the_sheet_inside_a_wide_vessel_lumen():
    nodes, cells, labels = heart_with_vessel_through_the_hull()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None, film_offset_m=0.002, grid_m=0.002, target_triangles=3000, workers=1
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    fragments = sac.record["fragments_removed"]
    assert fragments and all(f["triangles"] >= 1 for f in fragments), "no island was produced"
    assert sum(f["area_cm2"] for f in fragments) < 0.1 * sac.record["area_cm2"]
    checks = {c.name: c for c in fixed_sac.check_fixed_sac(sac, nodes, cells, labels)}
    assert all(c.status == contract.PASS for c in checks.values()), [
        c.message for c in checks.values()
    ]
    assert checks["fixed_sac_no_island"].numbers["components"] == 1
    # without the rule the island is the second sheet that the check names
    island = np.array([[0.0, 0.0, 0.0], [0.01, 0.0, 0.0], [0.0, 0.01, 0.0]])
    broken = fixed_sac.FixedSac(
        np.vstack([sac.nodes_m, island + sac.nodes_m.mean(0)]),
        np.vstack([sac.triangles, [len(sac.nodes_m) + np.arange(3)]]),
        sac.frame,
        sac.record,
    )
    named = {c.name: c for c in fixed_sac.check_fixed_sac(broken, nodes, cells, labels)}
    assert named["fixed_sac_no_island"].status == contract.FAIL
    assert named["fixed_sac_no_island"].numbers["components"] == 2


def test_builder_names_a_sac_that_the_vessel_clearance_splits():
    nodes, cells, labels = heart_with_vessel_through_the_hull()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None,
        film_offset_m=0.002,
        grid_m=0.002,
        target_triangles=3000,
        workers=1,
        main_area_fraction=0.9999,
    )
    with pytest.raises(fixed_sac.FixedSacError, match="splits the sac"):
        fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)


def labels_to_nodes(cells, labels, label):
    return np.unique(cells[labels == label])


def test_builder_raises_the_contour_until_the_exact_rest_gap_holds(monkeypatch):
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None,
        film_offset_m=0.002,
        grid_m=0.002,
        target_triangles=60,
        workers=1,
        rest_gap_fraction=0.9,
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    history = sac.record["contour_history"]
    assert sac.record["minimum_faced_gap_mm"] >= 0.9 * 2.0
    assert len(history) >= 1
    assert history[-1]["minimum_faced_gap_mm"] >= 1.8


def test_builder_fails_instead_of_weakening_the_rest_gap():
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None,
        film_offset_m=0.002,
        grid_m=0.002,
        target_triangles=40,
        workers=1,
        rest_gap_fraction=1.5,
        max_iterations=2,
    )
    with pytest.raises(fixed_sac.FixedSacError, match="rest gap"):
        fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)


def test_check_fails_when_the_heart_pushes_through():
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None, grid_m=0.002, target_triangles=600, workers=1
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    moved = nodes.copy()
    moved[labels_to_nodes(cells, labels, 31)] *= 1.3  # the left ventricle grows through the sac
    names = {c.name: c.status for c in fixed_sac.check_fixed_sac(sac, moved, cells, labels)}
    assert names["fixed_sac_rest_gap"] == contract.FAIL
    assert names["fixed_sac_no_node_through"] == contract.FAIL


def test_missing_av_rings_is_a_named_error():
    nodes, cells, labels = synthetic_heart()
    with pytest.raises(fixed_sac.FixedSacError, match="AV plane"):
        fixed_sac.build_fixed_sac(nodes, cells[labels < 36], labels[labels < 36])


# -------------------------------------------------------------------------- case surgery
def case_arrays(trailing=True, fat_after_pad=False):
    n_heart, n_pad = 6, 4
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5], [6, 7, 8, 9]])
    labels = np.array([31, 31, 31, 60])
    if fat_after_pad:  # the whole-model order: heart, pad, fat (a fat cell on heart nodes)
        cells = np.vstack([cells, [[0, 1, 4, 5]]])
        labels = np.append(labels, 2001)
    if not trailing:  # the pad cell borrows a heart node: its nodes are not a separate block
        cells[3] = [6, 7, 8, 5]
    params = np.zeros((len(cells), 12))
    params[:, 10] = labels
    k = len(cells)
    data = {
        "nodes": np.zeros((n_heart + n_pad, 3)),
        "original_nodes": np.zeros((n_heart + n_pad, 3)),
        "initial_position": np.zeros((n_heart + n_pad, 3)),
        "fixed": np.zeros((n_heart + n_pad, 3), bool),
        "cells": cells,
        "parameters": params,
        "original_basis": np.zeros((k, 3, 3)),
        "original_gradient": np.zeros((k, 4, 3)),
        "original_volume": np.zeros(k),
        "gradient": np.zeros((k, 4, 3)),
        "volume": np.zeros(k),
        "basis": np.zeros((k, 3, 3)),
        "triangles": np.array([[0, 1, 2], [6, 7, 8]]),
        "surface_ids": np.array([160, 161]),
    }
    return data


def test_strip_pad_cuts_trailing_pad_cells_nodes_and_surface_161():
    stripped, n_cells, n_nodes = fixed_sac_case.strip_pad(case_arrays())
    assert (n_cells, n_nodes) == (3, 6)
    assert stripped["nodes"].shape == (6, 3) and stripped["cells"].shape == (3, 4)
    assert stripped["surface_ids"].tolist() == [160]


def test_strip_pad_refuses_a_pad_that_is_not_the_trailing_block_of_nodes():
    with pytest.raises(ValueError, match="trailing"):
        fixed_sac_case.strip_pad(case_arrays(trailing=False))


def test_strip_pad_keeps_the_fat_cells_that_follow_the_pad_block():
    data = case_arrays(fat_after_pad=True)
    stripped, n_cells, n_nodes = fixed_sac_case.strip_pad(data)
    assert (n_cells, n_nodes) == (4, 6)
    assert stripped["cells"].tolist()[-1] == [0, 1, 4, 5]  # the fat cell moved up one row
    assert stripped["parameters"][:, 10].tolist() == [31, 31, 31, 2001]
    assert stripped["surface_ids"].tolist() == [160]


def test_exposed_outer_faces_are_the_fat_and_myocardium_boundary_without_the_shared_face():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1.0]])
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    labels = np.array([31, 2001])
    faces, owner = fixed_sac_case.exposed_outer_faces(
        nodes, cells, labels, np.array([[0, 1, 2]]), np.array([131])
    )
    # six boundary faces remain after the shared face (1,2,3) and the tagged cavity face (0,1,2)
    assert len(faces) == 6 - 1 and set(owner) == {31, 2001}
    assert all(set(f) != {1, 2, 3} and set(f) != {0, 1, 2} for f in faces)
    centres = nodes[faces].mean(1)
    normal = np.cross(
        nodes[faces[:, 1]] - nodes[faces[:, 0]], nodes[faces[:, 2]] - nodes[faces[:, 0]]
    )
    inner = nodes[cells[np.searchsorted([31, 2001], owner)]].mean(1)
    assert ((centres - inner) * normal).sum(1).min() > 0  # outward


def test_sac_checks_are_new_and_pad_checks_are_untouched():
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None, grid_m=0.002, target_triangles=600, workers=1
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    names = {c.name for c in fixed_sac.check_fixed_sac(sac, nodes, cells, labels)}
    assert names and all(n.startswith("fixed_sac_") for n in names)
    assert (fixed_sac.SAC_FACE, fixed_sac.HEART_PATCH) == (194, 195)
    assert {194, 195}.isdisjoint(set(contract.KNOWN_SURFACES))
    assert contract.PAD_FACE == 161 and contract.PAD_LABELS == (60, 61)
    assert SimpleNamespace  # keep import used


def test_amg_block_graph_keeps_trailing_nodes_without_elements():
    from cardioforger.mechanics.assembled_operator import csr_topology
    from cardioforger.solvers.aggregation_amg import _block_graph, greedy_aggregates

    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    offsets, columns, _ = csr_topology(cells, 7)  # nodes 5 and 6 belong to no cell
    indptr, indices = _block_graph(offsets, columns, 3)
    assert len(indptr) == 8
    aggregate, count = greedy_aggregates(indptr, indices, 7)
    assert (aggregate >= 0).all() and count == 2 and len(set(aggregate[5:].tolist())) == 1


def test_csr_topology_gives_every_node_a_dense_diagonal_block_and_keeps_meshes_unchanged():
    from cardioforger.mechanics.assembled_operator import (
        csr_topology,
        node_block_columns,
    )

    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    offsets, columns, slots = csr_topology(cells, 5)
    plain = csr_topology(cells, 5)
    assert len(offsets) == 16 and slots.max() == len(columns) - 1
    with_cellless = csr_topology(cells, 7)
    node_offsets, neighbours = node_block_columns(*with_cellless[:2], 3)
    assert len(node_offsets) == 8
    assert neighbours[node_offsets[5] : node_offsets[6]].tolist() == [5]
    # the pattern of the nodes in elements is that of the mesh without the extra nodes
    np.testing.assert_array_equal(with_cellless[0][: len(plain[0])], plain[0])
    np.testing.assert_array_equal(with_cellless[1][: len(plain[1])], plain[1])
    np.testing.assert_array_equal(with_cellless[2], plain[2])


def test_amg_aggregates_isolated_nodes_together():
    from cardioforger.mechanics.assembled_operator import csr_topology
    from cardioforger.solvers.aggregation_amg import _block_graph, greedy_aggregates

    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    indptr, indices = _block_graph(*csr_topology(cells, 12)[:2], 3)  # nodes 5..11 in no cell
    aggregate, _ = greedy_aggregates(indptr, indices, 12)
    assert len(set(aggregate[5:].tolist())) == 1
    assert aggregate[5] not in aggregate[:5]
    plain_indptr, plain_indices = _block_graph(*csr_topology(cells, 5)[:2], 3)
    # ids of the mesh nodes shift by the one shared aggregate; the grouping is unchanged
    plain = greedy_aggregates(plain_indptr, plain_indices, 5)[0]
    np.testing.assert_array_equal(plain + 1, aggregate[:5])


def test_open_sac_free_boundary_is_not_a_contact(device):
    # heart face beside the sac face: the nearest sac feature is its free edge (arbitrary normal)
    def build(flag):
        sac = torch.tensor([[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], dtype=torch.float64)
        heart = torch.tensor(
            [[-0.004, 0.002, 0.0002], [-0.002, 0.002, 0.0002], [-0.003, 0.004, 0.0002]]
        )
        nodes = torch.cat((heart.to(sac.dtype), sac)).to(device)
        fixed = torch.zeros_like(nodes, dtype=torch.bool)
        fixed[3:] = True
        return nodes, SlidingContactBoundary(
            nodes,
            torch.tensor([[0, 1, 2]], device=device),
            torch.tensor([[3, 4, 5]], device=device),
            fixed=fixed,
            alpha=1e8,
            free_boundary_normal_only=flag,
        )

    nodes, off = build(False)
    # without the option the arbitrary edge sign pushes the heart sideways
    assert float(off.force(nodes)[:3, :2].abs().max()) > 0
    nodes, on = build(True)
    force = on.force(nodes)
    torch.testing.assert_close(force[:3, :2], torch.zeros_like(force[:3, :2]), atol=1e-15, rtol=0)
    assert bool((force[:3, 2] > 0).all()) and bool((force[3:] == 0).all())
    # the pull below the face plane is none, continuously
    below = nodes.clone()
    below[:3, 2] = -0.0002
    torch.testing.assert_close(on.force(below), torch.zeros_like(below))
    # the tangent is that of the force
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    direction[3:] = 0
    epsilon = 1e-8
    numerical = (on.force(nodes + epsilon * direction) - on.force(nodes - epsilon * direction)) / (
        2 * epsilon
    )
    torch.testing.assert_close(
        on.linearize(nodes).apply(direction), numerical, atol=1e-6, rtol=1e-6
    )
    # over the face interior it is the ordinary contact
    interior = nodes.clone()
    interior[:3] += interior.new_tensor([0.006, 0.0, 0.0])
    assert float(on.force(interior).abs().max()) > 0


# ---- local film: two-sided normal spring about each point's rest gap ----


def film_faces(device, gap, stiffness=2e5, lateral=0.0):
    """Heart face over a fixed sac face, a film of ``stiffness`` about the construction gap."""
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0]], device=device, dtype=torch.float64
    )
    nodes = torch.cat((nodes, nodes + nodes.new_tensor([0, 0, gap])))
    nodes[:3, 0] += lateral
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3:] = True
    contact = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5]], device=device),
        fixed=fixed,
        alpha=1e8,
        max_distance=1.0,
        film_stiffness=stiffness,
        free_boundary_normal_only=True,
    )
    return nodes, contact, fixed


def test_film_is_zero_at_rest_and_two_sided_about_the_rest_gap(device):
    area = 0.5e-4
    nodes, film, _ = film_faces(device, 3e-3)
    torch.testing.assert_close(film.force(nodes), torch.zeros_like(nodes), atol=1e-12, rtol=0)
    torch.testing.assert_close(film.film_rest_gap, torch.full_like(film.film_rest_gap, 3e-3))
    # gap 1 mm larger: the film pulls the wall towards the sac (+z physical, -z in residual sign)
    away = nodes.clone()
    away[:3, 2] -= 1e-3
    force = film.force(away)
    assert float(force[:3, 2].sum()) == pytest.approx(-2e5 * 1e-3 * area, rel=1e-9)
    assert bool((force[3:] == 0).all())
    torch.testing.assert_close(force[:3, :2], torch.zeros_like(force[:3, :2]), atol=1e-12, rtol=0)
    # gap 1 mm smaller (still positive): it pushes the wall away from the sac
    near = nodes.clone()
    near[:3, 2] += 1e-3
    assert float(film.force(near)[:3, 2].sum()) == pytest.approx(2e5 * 1e-3 * area, rel=1e-9)
    # free sliding: a lateral shift inside the face footprint changes nothing
    slid = nodes.clone()
    slid[:3, 0] += 0.0005
    slid[:3, 1] += 0.0003
    torch.testing.assert_close(film.force(slid), torch.zeros_like(slid), atol=1e-12, rtol=0)
    # through the sac the film acts together with the penalty contact: both push back; the film
    # keeps the sign of the rest state (a plain distance, no free-rim rule), so 0.5 mm through the
    # sac its gap is +0.5 mm and the excess -2.5 mm
    through = nodes.clone()
    through[:3, 2] += 0.0035
    plain = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5]], device=device),
        fixed=film.fixed,
        alpha=1e8,
        free_boundary_normal_only=True,
    )
    extra = film.force(through) - plain.force(through)
    assert float(extra[:3, 2].sum()) == pytest.approx(2e5 * 2.5e-3 * area, rel=1e-9)


def test_film_tangent_matches_central_differences_with_area_term(device):
    nodes, film, fixed = film_faces(device, 3e-3)
    deformed = nodes.clone()
    deformed[:3] += torch.tensor(
        [[0.0004, -0.0002, -0.0012], [-0.0003, 0.0005, 0.0009], [0.0002, 0.0001, -0.0007]],
        device=device,
        dtype=nodes.dtype,
    )
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    free_direction = direction.masked_fill(fixed, 0)
    epsilon = 1e-7
    numerical = (
        film.force(deformed + epsilon * free_direction)
        - film.force(deformed - epsilon * free_direction)
    ) / (2 * epsilon)
    tangent = film.linearize(deformed).apply(direction)
    torch.testing.assert_close(tangent, numerical, atol=1e-5, rtol=1e-6)
    assert bool((tangent[3:] == 0).all())
    # the normal-spring part alone is symmetric and positive: k A/3 n n^T summed over the face
    flat = film.linearize(nodes).apply(torch.ones_like(nodes))
    assert float(flat[:3, 2].sum()) == pytest.approx(2e5 * 0.5e-4, rel=1e-9)


def test_film_penalty_term_adds_to_the_tangent_where_the_wall_is_through(device):
    nodes, film, fixed = film_faces(device, 3e-3)
    through = nodes.clone()
    through[:3, 2] += 0.0035
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).cos().reshape_as(nodes)
    free_direction = direction.masked_fill(fixed, 0)
    epsilon = 1e-9
    numerical = (
        film.force(through + epsilon * free_direction)
        - film.force(through - epsilon * free_direction)
    ) / (2 * epsilon)
    torch.testing.assert_close(
        film.linearize(through).apply(direction), numerical, atol=1e-3, rtol=1e-6
    )


def test_film_has_no_jump_at_the_free_rim_and_keeps_its_partner_far_away(device):
    nodes, film, _ = film_faces(device, 3e-3)
    # sweep the heart face laterally over the sac face edge x = 0 into the open region beyond it;
    # the film acts along the face normal everywhere, so the force is continuous
    sweep = []
    for shift in torch.linspace(-0.004, 0.004, 161).tolist():
        moved = nodes.clone()
        moved[:3, 0] += shift
        moved[:3, 2] -= 5e-4
        sweep.append(film.force(moved)[:3, 2].sum().item())
    jump = max(abs(b - a) for a, b in itertools.pairwise(sweep))
    assert jump < 0.1 * max(abs(v) for v in sweep)
    # far from the sac every point still has a partner when the range reaches it
    far = nodes.clone()
    far[:3, 2] -= 0.5
    assert bool(film.update(far).ge(0).all())
    assert float(film.force(far)[:3, 2].sum()) == pytest.approx(-2e5 * 0.5 * 0.5e-4, rel=1e-9)


def test_film_requires_a_fixed_slave_and_a_partner_everywhere(device):
    nodes = torch.tensor(
        [[0, 0, 0], [0.01, 0, 0], [0, 0.01, 0], [0, 0, 0.02], [0.01, 0, 0.02], [0, 0.01, 0.02]],
        device=device,
        dtype=torch.float64,
    )
    faces = (torch.tensor([[0, 1, 2]], device=device), torch.tensor([[3, 4, 5]], device=device))
    free = torch.zeros_like(nodes, dtype=torch.bool)
    with pytest.raises(ValueError, match="fixed slave"):
        SlidingContactBoundary(nodes, *faces, fixed=free, film_stiffness=1e5)
    fixed = free.clone()
    fixed[3:] = True
    with pytest.raises(ValueError, match="partner"):
        SlidingContactBoundary(nodes, *faces, fixed=fixed, max_distance=5e-3, film_stiffness=1e5)
    with pytest.raises(ValueError, match="positive"):
        SlidingContactBoundary(nodes, *faces, fixed=fixed, film_stiffness=-1.0)


def test_film_off_returns_the_unchanged_penalty_operator(device):
    from cardioforger.mechanics.boundary_tangent import BoundaryTangent

    nodes, contact, _ = fixed_slave_faces(device, -0.0005)
    assert contact.film_stiffness is None and contact.film_rest_gap is None
    assert type(contact.linearize(nodes)) is BoundaryTangent


def test_fixed_sac_film_plumbing_search_identity_and_report(device):
    case = tiny_case(device)
    plain = FixedSac(case)
    assert "film" not in plain.identity and plain.film_stiffness is None
    case.metadata["fixed_sac"]["film_stiffness_pa_per_m"] = 2e5
    case.metadata["fixed_sac"]["contact_search_m"] = 0.001
    film = FixedSac(case)
    contact = film.contact_boundary(case)
    assert contact.film_stiffness == 2e5 and contact.max_distance > 0.04  # the sac's extent
    assert film.identity["film_stiffness_pa_per_m"] == 2e5
    report = film.report(case.nodes, contact)
    assert float(report["film_traction_max_abs_pa"]) == pytest.approx(0.0, abs=1e-6)
    moved = case.nodes.clone()
    moved[1:4, 2] -= 1e-3
    report = film.report(moved, contact)
    assert float(report["film_largest_opening_mm"]) == pytest.approx(1.0, rel=1e-6)
    assert float(report["film_traction_max_abs_pa"]) == pytest.approx(2e5 * 1e-3, rel=1e-6)
    # the receipt shows how loose the sac is: rest gaps beyond 10 and 20 mm are counted
    rest = contact.film_rest_gap.abs()
    assert int(report["film_points"]) == rest.numel()
    assert int(report["film_rest_gap_points_over_10mm"]) == int((rest > 0.010).sum())
    assert int(report["film_rest_gap_points_over_20mm"]) == int((rest > 0.020).sum())
    assert float(report["film_rest_gap_max_mm"]) == pytest.approx(float(rest.max()) * 1e3)
    case.metadata["fixed_sac"]["film_stiffness_pa_per_m"] = -1.0
    with pytest.raises(ValueError, match="film stiffness"):
        FixedSac(case)


def creased_film(device, stiffness=2e6):
    """Heart face under a fixed sac folded by 20 degrees along x = 0 (four sac triangles)."""
    h, rise = 0.02, 0.02 * float(np.tan(np.radians(20)))
    sac = torch.tensor(
        [
            [-0.02, -0.02, h],
            [0.0, -0.02, h],
            [0.0, 0.02, h],
            [-0.02, 0.02, h],
            [0.02, -0.02, h + rise],
            [0.02, 0.02, h + rise],
        ],
        dtype=torch.float64,
    )
    heart = torch.tensor([[-0.002, -0.002, 0.0], [0.002, -0.002, 0.0], [0.0, 0.002, 0.0]])
    nodes = torch.cat((heart.to(sac.dtype), sac)).to(device)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3:] = True
    slave = torch.tensor([[3, 4, 5], [3, 5, 6], [4, 7, 8], [4, 8, 5]], device=device)
    contact = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        slave,
        fixed=fixed,
        alpha=1e8,
        max_distance=1.0,
        film_stiffness=stiffness,
        free_boundary_normal_only=True,
    )
    return nodes, contact, fixed


def test_film_is_continuous_across_a_crease_of_the_sac(device):
    nodes, film, _ = creased_film(device)
    sweep = []
    for shift in torch.linspace(-0.012, 0.012, 241).tolist():
        moved = nodes.clone()
        moved[:3, 0] += shift
        moved[:3, 2] -= 0.003  # gap larger than its rest value: the film pulls
        sweep.append(film.force(moved)[:3].sum(0))
    sweep = torch.stack(sweep)
    steps = (sweep[1:] - sweep[:-1]).norm(dim=1)
    assert float(sweep.norm(dim=1).min()) > 0
    assert float(steps.max()) < 0.05 * float(sweep.norm(dim=1).max())
    # the directions are those of the rest state throughout (like the reference normal of the paper)
    rest = film.film_direction.clone()
    film.force(nodes)
    torch.testing.assert_close(film.film_direction, rest, atol=0, rtol=0)


def test_film_has_no_jump_where_the_nearest_sheet_changes(device):
    # a heart face between two facing sac sheets (a corridor): its nearest sheet changes at the
    # middle plane, where the direction towards the nearest sheet turns by 180 degrees
    def sheet(x, outward):
        points = torch.tensor(
            [[x, -0.05, -0.05], [x, 0.05, -0.05], [x, 0.0, 0.05]], dtype=torch.float64
        )
        normal = torch.linalg.cross(points[1] - points[0], points[2] - points[0])
        return points if float(normal[0]) * outward > 0 else points[[0, 2, 1]]

    heart = torch.tensor([[-0.002, -0.002, 0.0], [0.002, -0.002, 0.0], [0.0, 0.002, 0.0]])
    nodes = torch.cat((heart.double(), sheet(-0.01, -1.0), sheet(0.01, 1.0))).to(device)
    nodes[:3, 0] -= 0.003
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3:] = True
    film = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5], [6, 7, 8]], device=device),
        fixed=fixed,
        alpha=1e8,
        max_distance=1.0,
        film_stiffness=2e6,
    )
    assert float(film.film_direction[0, 0]) < -0.99  # nearest sheet at rest: the left one
    sweep = []
    for shift in torch.linspace(0.0, 0.009, 181).tolist():
        moved = nodes.clone()
        moved[:3, 0] += shift
        sweep.append(film.force(moved)[:3].sum(0))
    sweep = torch.stack(sweep)
    steps = (sweep[1:] - sweep[:-1]).norm(dim=1)
    assert float(sweep.norm(dim=1).max()) > 0
    assert float(steps.max()) < 0.05 * float(sweep.norm(dim=1).max())
    # the tangent is that of the force on both sides of the switch
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    for shift in (0.0023, 0.0063):
        moved = nodes.clone()
        moved[:3, 0] += shift
        free_direction = direction.masked_fill(fixed, 0)
        numerical = (
            film.force(moved + 1e-7 * free_direction) - film.force(moved - 1e-7 * free_direction)
        ) / 2e-7
        torch.testing.assert_close(
            film.linearize(moved).apply(direction), numerical, atol=1e-4, rtol=1e-6
        )


def test_film_tangent_on_a_curved_sac_includes_the_normal_variation(device):
    nodes, film, fixed = creased_film(device)
    moved = nodes.clone()
    moved[:3, 0] += 0.0035  # foot inside the tilted face, normal interpolated between vertices
    moved[:3, 2] -= 0.004
    direction = torch.arange(nodes.numel(), device=device).to(nodes.dtype).sin().reshape_as(nodes)
    free_direction = direction.masked_fill(fixed, 0)
    epsilon = 1e-7
    numerical = (
        film.force(moved + epsilon * free_direction) - film.force(moved - epsilon * free_direction)
    ) / (2 * epsilon)
    tangent = film.linearize(moved).apply(direction)
    torch.testing.assert_close(tangent, numerical, atol=1e-4, rtol=1e-6)
    assert float(numerical.abs().max()) > 1.0


def test_film_has_no_jump_where_a_point_is_equidistant_from_two_rim_edges(device):
    # Two sheets with different tilts end in free edges at x = -d and x = +d. A point above x = 0
    # is equidistant from both edges: the nearest-point search switches sheets there. The free-rim
    # rule of the penalty contact keeps only the separation along the face normal, and the two face
    # normals differ, so a gap built on it would jump across the tie (28 mm gap, 5.6 degrees: 0.14
    # mm in the failed 2e6 run). The film uses the plain distance, which is continuous.
    d, h, small, delta, squeeze = 2e-3, 1e-2, 1e-9, 1e-4, 1e-3
    reach = 0.02

    def sheet(side, tilt):
        edge_x = side * d
        tip = [edge_x + side * reach * math.cos(tilt), 0.0, -reach * math.sin(tilt)]
        corners = [[edge_x, -0.01, 0.0], [edge_x, 0.01, 0.0], tip]
        return corners if side > 0 else corners[::-1]

    master = [[-small, -small, h], [small, -small, h], [0.0, small, h]]
    nodes = torch.tensor(
        master + sheet(-1, math.radians(15.0)) + sheet(+1, math.radians(5.0)),
        device=device,
        dtype=torch.float64,
    )
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    fixed[3:] = True
    contact = SlidingContactBoundary(
        nodes,
        torch.tensor([[0, 1, 2]], device=device),
        torch.tensor([[3, 4, 5], [6, 7, 8]], device=device),
        fixed=fixed,
        alpha=1e8,
        max_distance=1.0,
        film_stiffness=2e6,
        free_boundary_normal_only=True,
    )
    rest_gap = math.hypot(d, h)
    traction = []
    for side in (-1, +1):
        pose = nodes.clone()
        pose[:3, 0] += side * delta
        pose[:3, 2] -= squeeze
        sheets = contact.update(pose).clone()
        assert bool((sheets == (0 if side < 0 else 1)).all())  # the search really switches sheets
        gap = math.hypot(d - delta, h - squeeze)  # to the edge on the point's own side
        expected = 2e6 * (gap - rest_gap)
        assert float(contact.film_traction(pose)[0]) == pytest.approx(expected, rel=1e-6)
        traction.append(float(contact.film_traction(pose)[0]))
    assert traction[0] == pytest.approx(traction[1], rel=1e-6)


# ---- field form: film and global pressure on the gap field


def plane_field(z_sac=0.02, spacing=2e-3, half=0.05):
    axis = np.arange(-half, half + 1e-12, spacing)
    _, _, z = np.meshgrid(axis, axis, axis, indexing="ij")
    return ((z - z_sac).astype(np.float32), (-half, -half, -half), spacing)


def field_case(device, **record):
    case = tiny_case(device)
    case.sac_field = plane_field()
    case.metadata["fixed_sac"] |= {"film_stiffness_pa_per_m": 2e6} | record
    return case


def test_fixed_sac_field_form_plumbing_identity_report_and_failure_gate(device):
    case = field_case(device)
    sac = FixedSac(case)
    contact = sac.contact_boundary(case)
    assert sac.law is not None and sac.law.stiffness == 2e6
    assert (
        "field_law" in sac.identity and sac.identity["field_law"]["film_direction"] == "rest-normal"
    )
    report = sac.report(case.nodes, contact)
    assert float(report["sac_pressure_mmhg"]) == pytest.approx(0.0, abs=1e-9)
    assert float(report["sac_field_outside_points"]) == 0.0
    assert bool(sac.contact_valid(contact, case.nodes))
    # the wall leaves the grid: the step is invalid (named failure through the report)
    far = case.nodes.clone()
    far[1:4, 2] -= 0.2
    assert not bool(sac.contact_valid(contact, far))
    assert float(sac.report(far, contact)["sac_field_outside_points"]) > 0
    # the search form remains selectable on a case that has a field
    case.metadata["fixed_sac"]["film_form"] = "search"
    searched = FixedSac(case)
    assert searched.contact_boundary(case).film_stiffness == 2e6 and searched.law is None
    # 'field' without a field is refused
    plain = tiny_case(device)
    plain.metadata["fixed_sac"] |= {"film_stiffness_pa_per_m": 2e6, "film_form": "field"}
    with pytest.raises(ValueError, match="sac_field"):
        FixedSac(plain).contact_boundary(plain)


def test_fixed_sac_load_ramp_starts_from_the_normal_heart_and_depends_on_time_only(device):
    case = field_case(device, added_fluid_ml=100.0, capacity_reduction_ml=20.0, load_ramp_s=0.2)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    law = sac.law
    assert law.set_time(0.0) is False and law.load_fraction == 0.0
    assert float(law.excess_ml(case.nodes)) == pytest.approx(0.0, abs=1e-9)
    assert law.stiffness == 2e6
    assert law.set_time(0.1) is True and law.load_fraction == pytest.approx(0.5)
    assert float(law.excess_ml(case.nodes)) == pytest.approx(60.0, rel=1e-9)
    assert law.set_time(0.1) is False  # unchanged operator: no reset of the linear accelerators
    law.set_time(0.5)
    assert law.load_fraction == 1.0 and float(law.excess_ml(case.nodes)) == pytest.approx(120.0)
    assert law.stiffness == pytest.approx(2e6 / 2)
    law.set_time(0.1)  # a retry at an earlier time reproduces the same operator
    assert float(law.excess_ml(case.nodes)) == pytest.approx(60.0, rel=1e-9)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mechanics required")
def test_field_law_in_a_fem_step_with_the_backstop_and_global_pressure():
    from cardioforger.mechanics.fem import Mechanics

    case = field_case("cuda:0", added_fluid_ml=60.0)
    sac = FixedSac(case)
    contact = sac.contact_boundary(case)
    mechanics = Mechanics(case, newton_iterations=8, linear_iterations=48)
    state = mechanics.initial_state(settle=False)
    out, _ = mechanics.advance(state, 0.001, {195: 2e3}, tension=None, boundary=contact)
    assert torch.isfinite(out.position).all()
    assert float(sac.report(out.position, contact)["sac_pressure_mmhg"]) != 0.0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA mechanics required")
def test_film_damper_in_a_fem_step_gets_the_newmark_state_and_resists_the_motion():
    from cardioforger.mechanics.fem import Mechanics

    def advance(damping):
        case = field_case(
            "cuda:0", film_damping_pa_s_per_m=damping, backstop="none", crossed_area_limit=0.02
        )
        sac = FixedSac(case)
        boundary = sac.contact_boundary(case)
        mechanics = Mechanics(case, newton_iterations=8, linear_iterations=48)
        state = mechanics.initial_state(settle=False)
        state.velocity[1:4, 2] = 2.0  # the heart face moves towards the sac at 2 m/s
        out, diagnostics = mechanics.advance(state, 0.001, {}, tension=None, boundary=boundary)
        return sac, out, diagnostics

    sac, damped, diagnostics = advance(5e5)
    law = sac.law
    options = NewmarkOptions()
    # the law holds the predictor and the rate of the advance that ran
    assert float(law._rate) == pytest.approx(options.gamma / (options.beta * 0.001))
    assert torch.isfinite(damped.position).all() and float(diagnostics[1]) > 0
    _, free, _ = advance(0.0)
    # the damper takes momentum out of the approach: the face is slower than without it
    assert float(damped.velocity[1:4, 2].mean()) < float(free.velocity[1:4, 2].mean())


# ---------------------------------------------------------------- closing rule and distance field
def lobe(centre, radius, label, seed, n=500):
    """Tetrahedra (Delaunay) of a ball of random points, in millimetres."""
    from scipy.spatial import Delaunay

    rng = np.random.default_rng(seed)
    v = rng.normal(size=(n, 3))
    v *= radius * rng.random((n, 1)) ** (1 / 3) / np.linalg.norm(v, axis=1, keepdims=True)
    pts = np.vstack([centre + v, centre + radius * v / np.linalg.norm(v, axis=1, keepdims=True)])
    return pts, Delaunay(pts).simplices, label


def lobed_heart(third_lobe=True):
    """Two ventricle lobes 6 mm apart (a groove), an atrial lobe above, and a third lobe 50 mm away
    (a broad hollow between the three). Nodes in millimetres, cells, labels."""
    parts = [
        lobe([-23.0, 0, -30], 20, 31, 0),
        lobe([23.0, 0, -30], 20, 30, 1),
        lobe([0.0, 0, 20], 22, 33, 2),
        lobe([0.0, 70, -30], 20, 32, 3),
    ][: 4 if third_lobe else 3]
    nodes, cells, labels, offset = [], [], [], 0
    for pts, simplices, label in parts:
        nodes.append(pts)
        cells.append(simplices + offset)
        labels += [label] * len(simplices)
        offset += len(pts)
    angle = np.linspace(0, 2 * np.pi, 24, endpoint=False)
    ring = np.c_[18 * np.cos(angle), 18 * np.sin(angle), np.full_like(angle, -8.0)]
    ids = offset + np.arange(len(ring))
    nodes.append(ring)
    cells.append(ids.reshape(-1, 4))
    labels += [36] * 3 + [37] * 3
    return np.vstack(nodes), np.vstack(cells), np.array(labels)


def test_closing_bridges_a_narrow_groove_and_follows_a_broad_hollow():
    nodes, cells, labels = lobed_heart()
    probe = {
        "groove": (0.0, 0.0, -30.0),
        "hollow": (0.0, 35.0, -30.0),
        "outside": (0.0, -34.0, -30.0),
    }

    def covered(radius):
        mask, lo, _ = fixed_sac.closed_solid(nodes, cells, labels, None, radius, 1.0, radius + 40.0)
        return {
            k: bool(mask[tuple(np.rint(np.array(v) - lo).astype(int))]) for k, v in probe.items()
        }

    assert covered(0.0) == {"groove": False, "hollow": False, "outside": False}
    assert covered(6.0) == {"groove": True, "hollow": False, "outside": False}  # 6 mm groove, R=6
    assert covered(40.0)["hollow"]  # R tending to infinity is the convex hull


def test_closed_solid_fills_a_cavity_only_when_its_sealing_surface_closes_the_opening():
    n = 11  # a hollow box of 3 mm cubes (one layer thick) with a 12 x 12 mm opening in its top
    axis = 3.0 * np.arange(n)
    nodes = np.stack(np.meshgrid(axis, axis, axis, indexing="ij"), -1).reshape(-1, 3)
    node = lambda i, j, k: (i * n + j) * n + k  # noqa: E731
    cells = []
    for i, j, k in itertools.product(range(n - 1), repeat=3):
        shell = min(i, j, k) == 0 or max(i, j, k) == n - 2
        opening = k == n - 2 and 3 <= i <= 6 and 3 <= j <= 6
        if shell and not opening:
            c = [node(i + a, j + b, k + d) for a, b, d in itertools.product((0, 1), repeat=3)]
            # six tetrahedra around the diagonal 0-7
            path = [
                (0, 1, 3, 7),
                (0, 1, 5, 7),
                (0, 2, 3, 7),
                (0, 2, 6, 7),
                (0, 4, 5, 7),
                (0, 4, 6, 7),
            ]
            cells += [[c[v] for v in tet] for tet in path]
    cells = np.array(cells)
    labels = np.full(len(cells), 31)
    # the sealing disk, in the opening's top layer, as two triangles
    corners = np.array([[8, 8, 28.5], [22, 8, 28.5], [22, 22, 28.5], [8, 22, 28.5]])
    base = len(nodes)
    disc = np.array([[base, base + 1, base + 2], [base, base + 2, base + 3]])
    nodes = np.vstack([nodes, corners])
    _, _, open_info = fixed_sac.closed_solid(nodes, cells, labels, None, 0.0, 1.0, 8.0)
    _, _, info = fixed_sac.closed_solid(
        nodes, cells, labels, (disc, np.full(2, 171)), 0.0, 1.0, 8.0
    )
    assert open_info["cavity_filled_ml"] < 1.0  # the outside flows in through the opening
    assert info["cavity_filled_ml"] == pytest.approx(14.0, rel=0.15)  # 24 mm cube below the disk
    assert info["solid_ml"] > open_info["solid_ml"] + 12.0


def test_closing_builder_names_a_closing_radius_that_leaves_the_heart_in_pieces():
    nodes, cells, labels = lobed_heart()  # the third lobe is 30 mm from the others
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=0.008, solid_grid_m=0.002, target_triangles=1500, workers=1
    )
    with pytest.raises(fixed_sac.FixedSacError, match="pieces that hold heart tissue"):
        fixed_sac.build_fixed_sac(nodes * 1e-3, cells, labels, parameters)


def test_closing_builder_meets_the_checks_and_writes_a_field_on_the_surface():
    nodes, cells, labels = lobed_heart(third_lobe=False)
    nodes = nodes * 1e-3
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=0.008,
        solid_grid_m=0.0015,
        field_grid_m=0.001,
        target_triangles=1500,
        workers=1,
        vessel_clearance_m=0.005,
        smoothing_sigma_m=None,  # the unsmoothed rule keeps its original field-accuracy bounds
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    checks = fixed_sac.check_fixed_sac(sac, nodes, cells, labels)
    assert all(c.status == contract.PASS for c in checks), [c.message for c in checks]
    assert sac.record["shape"]["rule"] == "closing" and sac.record["minimum_faced_gap_mm"] >= 1.0
    # phi: negative inside (the lobe centers), positive far away, zero on the delivered triangles
    field = sac.field
    from scipy.ndimage import map_coordinates

    def phi(points_m):
        index = (points_m - field["origin_m"]) / field["spacing_m"]
        return map_coordinates(field["phi"].astype(float), index.T, order=1)

    assert phi(np.array([[-0.023, 0, -0.03], [0.023, 0, -0.03]])).max() < -0.015
    assert phi(np.array([[0.0, -0.04, -0.03]]))[0] > 0.02
    assert np.abs(phi(sac.nodes_m)).max() < 3e-4  # trilinear error at the vertices (a cone)
    assert sac.record["field"]["abs_phi_at_nodes_mm"]["max"] < 0.3  # well below the 0.5 mm gate
    assert sac.record["field"]["abs_phi_at_triangle_centres_mm"]["max"] < 0.15
    # the field covers the heart with at least 30 mm on every side
    lo = field["origin_m"]
    hi = lo + field["spacing_m"] * (np.array(field["phi"].shape) - 1)
    assert (lo <= nodes.min(0) - 0.03 + 1e-9).all() and (hi >= nodes.max(0) + 0.03 - 1e-9).all()


def test_hull_option_is_unchanged_and_writes_the_exact_distance_field():
    nodes, cells, labels = synthetic_heart()
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=None,
        film_offset_m=0.002,
        grid_m=0.002,
        target_triangles=600,
        workers=1,
        field_grid_m=0.004,
    )
    assert parameters.closing_radius_m is None
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    assert sac.record["shape"] == {"rule": "convex-hull"}
    ids, _ = fixed_sac.hull_point_set(nodes, cells, labels, parameters)
    _, poly = fixed_sac.hull_polydata(nodes[ids] * 1e3)
    probe = nodes[ids][::40] + 0.01
    exact = fixed_sac.signed_distance(poly, probe * 1e3, 1) - sac.record["contour_offset_mm"]
    from scipy.ndimage import map_coordinates

    index = (probe - sac.field["origin_m"]) / sac.field["spacing_m"]
    got = map_coordinates(sac.field["phi"].astype(float), index.T, order=1) * 1e3
    assert np.abs(got - exact).max() < 0.5  # trilinear interpolation of a 4 mm grid


# ----------------------------------------------------------------- flaps, reach, sheet width
def sheet_with_tongue(step=2.0):
    """A 60 x 60 mm flat sheet of triangles with a 4 x 24 mm tongue on its top edge (mm)."""
    nx, ny = 30, 42
    xs, ys = np.arange(nx + 1) * step, np.arange(ny + 1) * step
    points = np.array([[x, y, 0.0] for x in xs for y in ys])
    index = lambda i, j: i * (ny + 1) + j  # noqa: E731
    triangles = []
    for i, j in itertools.product(range(nx), range(ny)):
        a, b, c, d = index(i, j), index(i + 1, j), index(i + 1, j + 1), index(i, j + 1)
        triangles += [[a, b, c], [a, c, d]]
    triangles = np.array(triangles)
    centre = points[triangles].mean(1)
    tongue = (centre[:, 1] > 60.0) & (centre[:, 0] > 28.0) & (centre[:, 0] < 32.0)
    sheet = centre[:, 1] < 60.0
    return points, triangles[sheet | tongue], tongue[sheet | tongue]


def test_sheet_opening_removes_a_narrow_tongue_and_keeps_the_wide_sheet():
    points, triangles, tongue = sheet_with_tongue()
    keep = fixed_sac.sheet_opening(points, triangles, 10.0)
    free = tongue & (points[triangles].mean(1)[:, 1] > 66.0)
    assert not keep[free].any()  # the 4 mm wide tongue is gone (the root stays within half a width)
    assert keep[~tongue].mean() > 0.97  # the 60 mm sheet keeps its shape
    # what is left has nothing narrower than the width (checked with the slack of the check)
    assert fixed_sac.sheet_opening(points, triangles[keep], 10.0, slack=0.7).all()


def test_closing_builder_with_sheet_width_and_atrial_reach_meets_its_checks():
    nodes, cells, labels = lobed_heart(third_lobe=False)
    nodes = nodes * 1e-3
    common = {
        "closing_radius_m": 0.008,
        "solid_grid_m": 0.0015,
        "field_grid_m": 0.003,
        "target_triangles": 1500,
        "workers": 1,
        "smoothing_sigma_m": None,  # compare the cut rules without the smoothing
    }
    plain = fixed_sac.build_fixed_sac(
        nodes,
        cells,
        labels,
        fixed_sac.FixedSacParameters(
            **common, min_sheet_width_m=None, atrial_reach_ring_radii=None
        ),
    )
    parameters = fixed_sac.FixedSacParameters(
        **common, min_sheet_width_m=0.008, atrial_reach_ring_radii=0.6
    )
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    checks = {c.name: c for c in fixed_sac.check_fixed_sac(sac, nodes, cells, labels)}
    assert all(c.status == contract.PASS for c in checks.values()), [
        c.message for c in checks.values()
    ]
    assert "fixed_sac_min_sheet_width" in checks
    assert sac.record["shape"]["atrial_reach_mm"] == pytest.approx(
        0.6 * 18.0, rel=0.1
    )  # ring radius 18 mm
    assert sac.record["trim"]["atrial_reach"] > 0
    assert sac.record["area_cm2"] < plain.record["area_cm2"]
    # nothing of the sac faces atrial wall farther from the AV rings than the reach
    keep, reach = fixed_sac._atrial_reach_rule(
        nodes * 1e3, cells, labels, sac.frame, parameters.atrial_reach_ring_radii
    )
    assert reach == pytest.approx(sac.record["shape"]["atrial_reach_mm"])
    assert keep(sac.nodes_m * 1e3, sac.triangles).all()


def test_patch_loses_the_mouth_faces_and_the_check_names_an_unremoved_one():
    from cardioforger.components.ct_mesh import opening_contact
    from tests.test_opening_contact import _plate_with_bore

    nodes, triangles, ids = _plate_with_bore()
    patch = triangles[ids == 160]
    source = opening_contact.mouth_exclusion(nodes, triangles, ids)
    kept, applied = fixed_sac_case.drop_mouth_faces(nodes, triangles, ids, patch)
    assert applied["patch_faces_removed"] == source["excluded_faces"] > 0
    assert len(kept) == len(patch) - source["excluded_faces"]
    check = fixed_sac_case.mouth_exclusion_check(nodes, triangles, ids, kept, source, applied)
    assert check.status == contract.PASS, check.message
    again = fixed_sac_case.mouth_exclusion_check(nodes, triangles, ids, patch, source, applied)
    assert again.status == contract.FAIL and again.numbers["remaining_faces"] > 0
    nothing = fixed_sac_case.mouth_exclusion_check(
        nodes, triangles, ids, kept, {"openings": []}, applied
    )
    assert nothing.status == contract.FAIL  # the source case records other openings

    empty, empty_record = fixed_sac_case.drop_mouth_faces(nodes, triangles, ids, patch[:0])
    assert empty.shape == (0, 3)
    assert empty_record["patch_faces_removed"] == 0
    assert [o["rim_nodes"] for o in empty_record["openings"]] == [
        o["rim_nodes"] for o in applied["openings"]
    ]


def test_smoothing_keeps_the_checks_and_the_rest_gap_and_is_recorded():
    nodes, cells, labels = lobed_heart(third_lobe=False)
    nodes = nodes * 1e-3
    common = {
        "closing_radius_m": 0.008,
        "solid_grid_m": 0.0015,
        "field_grid_m": 0.003,
        "target_triangles": 1500,
        "workers": 1,
    }
    rough = fixed_sac.build_fixed_sac(
        nodes, cells, labels, fixed_sac.FixedSacParameters(**common, smoothing_sigma_m=None)
    )
    smooth = fixed_sac.build_fixed_sac(
        nodes, cells, labels, fixed_sac.FixedSacParameters(**common, smoothing_sigma_m=0.004)
    )
    checks = fixed_sac.check_fixed_sac(smooth, nodes, cells, labels)
    assert all(c.status == contract.PASS for c in checks), [c.message for c in checks]
    assert smooth.record["minimum_faced_gap_mm"] >= 1.0
    assert smooth.record["shape"]["smoothing_sigma_mm"] == pytest.approx(4.0)
    assert smooth.record["shape"]["smoothing_inward_limit_mm"] == pytest.approx(1.0)
    assert "smoothing_sigma_mm" not in rough.record["shape"]
    # the contour offset (2 mm) only rises for the rest gap, never falls
    assert smooth.record["contour_offset_mm"] >= 2.0 - 1e-9


def test_smoothed_option_keeps_the_field_accurate_on_the_surface_within_its_gate():
    nodes, cells, labels = lobed_heart(third_lobe=False)
    nodes = nodes * 1e-3
    parameters = fixed_sac.FixedSacParameters(
        closing_radius_m=0.008,
        solid_grid_m=0.0015,
        field_grid_m=0.001,
        target_triangles=1500,
        workers=1,
        vessel_clearance_m=0.005,
        smoothing_sigma_m=0.004,  # the declared smoothed rule, given explicitly here
        film_offset_m=0.002,  # the geometry this gate test was qualified at
    )
    # the declared defaults are this geometry (sac_defaults): 4 mm smoothing, 1 mm inward limit,
    # 2 mm offset (the owner's tighter sac); 0 selects the unsmoothed rule
    defaults = fixed_sac.FixedSacParameters()
    assert defaults.smoothing_sigma_m == pytest.approx(0.004)
    assert defaults.smoothing_inward_limit_m == pytest.approx(0.001)
    assert defaults.film_offset_m == pytest.approx(0.002)
    sac = fixed_sac.build_fixed_sac(nodes, cells, labels, parameters)
    assert sac.record["field"]["abs_phi_at_nodes_mm"]["max"] < 0.5  # the gate, not relaxed


def test_wave_files_are_only_carried_onto_a_case_with_the_stiffened_parameters(tmp_path):
    parameters = np.arange(12.0).reshape(6, 2)  # six cells, the last two are pad cells
    keep = np.array([True, True, True, True, False, False])
    stripped = {"parameters": parameters[keep]}
    (tmp_path / "case").mkdir()
    np.savez(tmp_path / "case/case.npz", parameters=parameters)
    assert fixed_sac_case._stiffened_parameters_equal(tmp_path, keep, stripped)
    # a case built from the unstiffened source differs in the wall rows
    unstiffened = {
        "parameters": parameters[keep] * np.array([[1.0, 1.0], [1, 1], [1, 6.5], [1, 1]])
    }
    assert not fixed_sac_case._stiffened_parameters_equal(tmp_path, keep, unstiffened)
    assert not fixed_sac_case._stiffened_parameters_equal(tmp_path / "missing", keep, stripped)


# ---- backstop "none": the film alone, both sides of the sac, crossed area gate (owner)


def strip_law(device, n_faces):
    """A law on ``n_faces`` separate equal triangles over the plane sac at z = 0.02 (gap 20 mm)."""
    from cardioforger.coupling.fixed_sac_law import SacLaw
    from cardioforger.mechanics.sac_field import SacField

    nodes = []
    for k in range(n_faces):
        x, y = -0.04 + 0.008 * (k % 10), -0.04 + 0.008 * (k // 10)
        nodes += [[x, y, 0.0], [x + 0.005, y, 0.0], [x, y + 0.005, 0.0]]
    nodes = torch.tensor(nodes, device=device, dtype=torch.float64)
    patch = torch.arange(3 * n_faces, device=device).reshape(-1, 3)
    fixed = torch.zeros_like(nodes, dtype=torch.bool)
    law = SacLaw(
        SacField(*plane_field(), device=device), patch, nodes, fixed, film_stiffness_pa_per_m=2e6
    )
    return law, nodes


def cross_faces(nodes, faces, depth=0.005):
    """Faces moved past the sac plane (gap -depth at every node)."""
    moved = nodes.clone()
    for k in faces:
        moved[3 * k : 3 * k + 3, 2] = 0.02 + depth
    return moved


def test_backstop_none_film_pushes_back_from_outside_the_sac_and_is_the_only_force(device):
    case = field_case(device, backstop="none", crossed_area_limit=0.02)
    sac = FixedSac(case)
    boundary = sac.contact_boundary(case)
    assert boundary.backstop is False and sac.backstop == "none"
    outside = case.nodes.clone()
    outside[1:4, 2] = 0.025  # the heart face (nodes 1-3) 5 mm beyond the sac plane at z = 0.02
    force = boundary.force(outside)
    # residual sign as in the contact test: a positive z residual is a physical force along -z
    assert bool((force[1:4, 2] > 0).all()) and bool((force[4:] == 0).all())
    torch.testing.assert_close(force, sac.law.force(outside))  # no contact term at all
    assert boundary.linearize(outside) is not None
    # the contact backstop would add its own term on the same pose
    contact_case = field_case(device)
    contact_sac = FixedSac(contact_case)
    contact_boundary = contact_sac.contact_boundary(contact_case)
    assert contact_boundary.backstop is True
    assert not torch.equal(contact_boundary.force(outside), contact_sac.law.force(outside))


def test_backstop_none_force_is_continuous_across_the_sac_surface(device):
    case = field_case(device, backstop="none", crossed_area_limit=0.02)
    sac = FixedSac(case)
    boundary = sac.contact_boundary(case)
    values = []
    for z in (0.02 - 1e-7, 0.02, 0.02 + 1e-7):
        pose = case.nodes.clone()
        pose[1:4, 2] = z
        values.append(boundary.force(pose)[1:4, 2])
    scale = float(values[1].abs().max())
    assert scale > 0
    for side in (values[0], values[2]):
        assert float((side - values[1]).abs().max()) < 1e-4 * scale


@pytest.mark.parametrize("n_faces, crossed, valid", [(51, 1, True), (49, 1, False), (50, 1, True)])
def test_crossed_area_fraction_and_the_two_percent_gate(device, n_faces, crossed, valid):
    law, nodes = strip_law(device, n_faces)
    case = field_case(device, backstop="none", crossed_area_limit=0.02)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    sac.law = law  # the gate reads the law's patch
    fraction, depth = law.crossed(cross_faces(nodes, range(crossed)))
    assert float(fraction) == pytest.approx(crossed / n_faces, rel=1e-12)
    assert float(depth) == pytest.approx(0.005, rel=1e-6)
    assert float(law.crossed(nodes)[0]) == 0.0
    assert bool(sac.contact_valid(None, cross_faces(nodes, range(crossed)))) is valid
    report = sac.report(
        cross_faces(nodes, range(crossed)),
        SimpleNamespace(
            signed_gaps=lambda p: (
                torch.zeros(1, device=device),
                torch.ones(1, dtype=torch.bool, device=device),
            )
        ),
    )
    assert float(report["sac_crossed_area_exceeded"]) == (0.0 if valid else 1.0)
    assert float(report["sac_crossed_depth_mm"]) == pytest.approx(5.0, rel=1e-6)


def test_contact_backstop_configuration_identity_is_unchanged_and_none_names_itself(device):
    contact = FixedSac(field_case(device))
    contact.contact_boundary(field_case(device))
    assert contact.backstop == "contact" and "backstop" not in contact.identity
    assert "crossed_area_limit" not in contact.identity
    assert (
        contact.identity["model"] == "fixed-hull-sac-sliding-contact-v3-free-boundary-normal-only"
    )
    case = field_case(device, backstop="none", crossed_area_limit=0.02)
    none = FixedSac(case)
    none.contact_boundary(case)
    assert none.identity["backstop"] == "none" and none.identity["crossed_area_limit"] == 0.02
    assert {
        k: v for k, v in none.identity.items() if k not in ("backstop", "crossed_area_limit")
    } | {
        "field_law": contact.identity["field_law"]
    } == contact.identity  # nothing else about the model differs


def test_backstop_none_refusals_are_named(device):
    search = field_case(device, backstop="none", crossed_area_limit=0.02, film_form="search")
    with pytest.raises(ValueError, match="SacBackstopNeedsFieldForm"):
        FixedSac(search).contact_boundary(search)
    with pytest.raises(ValueError, match="SacBackstopUnknown"):
        FixedSac(field_case(device, backstop="soft"))
    for limit in (None, 0.0, 1.0, float("nan")):
        with pytest.raises(ValueError, match="SacCrossedAreaLimitInvalid"):
            FixedSac(field_case(device, backstop="none", crossed_area_limit=limit))


# ---- film damper: record, plumbing of the Newmark state, refusals


def test_film_damper_comes_from_the_record_and_is_off_without_it(device):
    plain = FixedSac(field_case(device))
    plain.contact_boundary(field_case(device))
    assert (
        plain.law.base_damping == 0.0
        and "film_damping_pa_s_per_m" not in plain.identity["field_law"]
    )
    case = field_case(device, film_damping_pa_s_per_m=5e3)
    damped = FixedSac(case)
    damped.contact_boundary(case)
    assert damped.law.base_damping == 5e3
    assert damped.identity["field_law"]["film_damping_pa_s_per_m"] == 5e3
    search = field_case(device, film_damping_pa_s_per_m=5e3, film_form="search")
    with pytest.raises(ValueError, match="SacDamperNeedsFieldForm"):
        FixedSac(search).contact_boundary(search)
    with pytest.raises(ValueError, match="damping"):
        FixedSac(field_case(device, film_damping_pa_s_per_m=-1.0))


def test_mechanics_hands_the_newmark_state_only_to_boundaries_with_the_hook():
    from cardioforger.flow.coarse_flow import CombinedFlowContact
    from cardioforger.mechanics.fem import Mechanics

    mechanics = Mechanics.__new__(Mechanics)
    mechanics.newmark_options = options = NewmarkOptions()
    seen = []
    hooked = SimpleNamespace(set_newmark_state=lambda *a: seen.append(a))
    x, v = torch.zeros(2, 3), torch.ones(2, 3)
    mechanics._hand_newmark_state(hooked, x, v, 1e-3)
    assert seen[0][2] == pytest.approx(options.gamma / (options.beta * 1e-3))
    assert seen[0][0] is x and seen[0][1] is v
    mechanics._hand_newmark_state(None, x, v, 1e-3)  # no boundary
    mechanics._hand_newmark_state(SimpleNamespace(), x, v, 1e-3)  # a boundary without the hook
    # the composite with the fluid forwards the hook to the contact, and tolerates one without it
    CombinedFlowContact(hooked, object()).set_newmark_state(x, v, 7.0)
    assert seen[1][2] == 7.0
    CombinedFlowContact(SimpleNamespace(), object()).set_newmark_state(x, v, 7.0)
    CombinedFlowContact(None, object()).set_newmark_state(x, v, 7.0)
    assert len(seen) == 2


def _heart_and_fat_case(device):
    """A heart tet (label 31) and a fat tet (2001) sharing the face (1, 2, 3)."""
    from cardioforger.coupling.fixed_sac import (
        FAT_LABEL,
        _owned_by_label,
        under_fat_faces,
    )

    cells = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4]], device=device)
    parameters = torch.zeros((2, 12), device=device)
    parameters[0, 10], parameters[1, 10] = 31, FAT_LABEL
    case = SimpleNamespace(
        cells=cells, parameters=parameters, nodes=torch.zeros((5, 3), device=device)
    )

    def under(case):
        return torch.as_tensor(
            under_fat_faces(
                case.cells.cpu().numpy(), case.parameters[:, 10].cpu().numpy().astype(int)
            )
        )

    return case, under, _owned_by_label


def test_epicardium_faces_are_the_faces_shared_by_heart_and_fat_cells(device):
    case, under_fat, owned_by = _heart_and_fat_case(device)
    under = under_fat(case)
    assert under.shape == (1, 3) and sorted(under[0].tolist()) == [1, 2, 3]
    outer = torch.tensor(
        [[1, 2, 4], [0, 1, 2]], device=device
    )  # a fat-owned and a heart-owned face
    assert owned_by(case, outer, 2001).tolist() == [True, False]
    # no heart-fat contact: nothing under the fat
    case.parameters[0, 10] = 2001
    assert len(under_fat(case)) == 0


def test_film_scale_and_volume_faces_split_film_and_volume_patch(device):
    from cardioforger.coupling.fixed_sac_law import SacLaw, SacPressureVolume
    from cardioforger.mechanics.sac_field import SacField

    case = tiny_case(device)
    field = SacField(*plane_field(), device=case.nodes.device)
    weak = SacPressureVolume(slope_mmhg_per_ml=1e-12)
    fixed = torch.zeros_like(case.fixed)
    patch = torch.tensor([[1, 2, 3], [0, 1, 2]], device=device)

    def law(patch_, **extra):
        return SacLaw(
            field,
            patch_,
            case.nodes,
            fixed,
            film_stiffness_pa_per_m=2e6,
            pressure_volume=weak,
            **extra,
        )

    split = law(patch, film_scale=[0.0, 1.0], volume_faces=[True, False])
    only_second = law(patch[1:])
    moved = case.nodes.clone()
    moved[2, 2] += 3e-3
    # the film acts on the second face only: same film force as a law on that face alone
    torch.testing.assert_close(split.force(moved), only_second.force(moved), rtol=1e-6, atol=1e-6)
    # the volume term and the crossed-area weights are those of the first face only
    first = law(patch[:1])
    assert float(split.weight0.sum()) == pytest.approx(float(first.weight0.sum()))
    assert float(split.film_weight0[0].sum()) == 0.0
    assert float(split.excess_ml(moved)) == pytest.approx(float(first.excess_ml(moved)))
    with pytest.raises(ValueError, match="volume term has no face"):
        law(patch, volume_faces=[False, False])
    with pytest.raises(ValueError, match="one entry per patch face"):
        law(patch, film_scale=[1.0])


def test_film_patch_option_is_validated(device):
    with pytest.raises(ValueError, match="film_patch is"):
        FixedSac(field_case(device, film_patch="other")).contact_boundary(field_case(device))
    case = field_case(device, film_patch="epicardium")
    labels = case.parameters[:, 10].clone()
    case.parameters[:, 10] = 2001
    with pytest.raises(ValueError, match="no myocardium face under fat"):
        FixedSac(case).contact_boundary(case)
    case.parameters[:, 10] = labels
    # the covered faces are the case's surface 196: the film of the law is the outer patch plus them
    case.surfaces[196] = torch.tensor([[0, 1, 2]], device=device)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert len(sac.law.patch) == len(case.surfaces[195]) + 1
    assert sac.law.group.tolist() == [0, 2]  # bare wall (heart-owned outer face), wall under fat
    case = field_case(device, film_patch="epicardium", film_stiffness_fat_pa_per_m=3e6)
    with pytest.raises(ValueError, match="film_stiffness_fat_pa_per_m"):
        FixedSac(case).contact_boundary(case)


def test_bare_epicardial_film_uses_the_complete_outer_patch(device):
    case = field_case(device, film_patch="epicardium", film_stiffness_fat_pa_per_m=2e5)
    bare = FixedSac(case)
    bare.contact_boundary(case)
    reference_case = field_case(device, film_patch="all")
    reference = FixedSac(reference_case)
    reference.contact_boundary(reference_case)
    torch.testing.assert_close(bare.law.patch, case.surfaces[195])
    moved = case.nodes.clone()
    moved[1:4, 2] += 1e-3
    assert float(torch.linalg.vector_norm(bare.law.force(moved))) > 0
    torch.testing.assert_close(bare.law.force(moved), reference.law.force(moved), rtol=0, atol=0)
    torch.testing.assert_close(
        bare.law.excess_ml(moved), reference.law.excess_ml(moved), rtol=0, atol=0
    )


def test_film_patch_epicardium_has_no_face_twice_and_scales_spring_and_damper_together(device):
    from cardioforger.coupling.fixed_sac_law import SacLaw, SacPressureVolume
    from cardioforger.mechanics.sac_field import SacField

    # a face of the under-fat set is shared by two cells: never a boundary face of the outer surface
    case, under_fat, _ = _heart_and_fat_case(device)
    assert len(under_fat(case)) == 1
    outer_keys = {tuple(sorted(f)) for f in ([1, 2, 4], [0, 1, 2], [0, 1, 3], [0, 2, 3])}
    assert (1, 2, 3) not in outer_keys
    # the film factor of a face multiplies its spring and its dashpot
    tiny = tiny_case(device)
    field = SacField(*plane_field(), device=tiny.nodes.device)
    patch = torch.tensor([[1, 2, 3]], device=device)
    fixed = torch.zeros_like(tiny.fixed)
    moved = tiny.nodes.clone()
    moved[1:4, 2] += 1e-3
    velocity = torch.zeros_like(tiny.nodes)
    velocity[:, 2] = -0.2

    def force(scale):
        law = SacLaw(
            field,
            patch,
            tiny.nodes,
            fixed,
            film_stiffness_pa_per_m=2e6,
            film_damping_pa_s_per_m=5e3,
            film_scale=[scale],
            pressure_volume=SacPressureVolume(slope_mmhg_per_ml=1e-12),
        )
        law.set_newmark_state(moved, velocity, 4000.0)
        return law.force(moved)

    torch.testing.assert_close(force(0.1), 0.1 * force(1.0), rtol=1e-5, atol=1e-8)


def test_crossed_area_is_reported_split_by_face_group_and_adds_up_to_the_gate_fraction(device):
    from cardioforger.coupling.fixed_sac_law import SacLaw
    from cardioforger.mechanics.sac_field import SacField

    law0, nodes = strip_law(device, 10)
    group = torch.tensor([0, 0, 0, 0, 0, 1, 1, 1, 2, 2], device=device)
    carries = group != 2  # the wall under the fat carries no volume or crossed-area weight
    law = SacLaw(
        SacField(*plane_field(), device=device),
        law0.patch,
        nodes,
        torch.zeros_like(nodes, dtype=torch.bool),
        film_stiffness_pa_per_m=2e6,
        volume_faces=carries,
        face_group=group,
        group_names=("wall", "fat", "wall_under_fat"),
    )
    # cross one bare-wall face (3 mm), two fat faces (5 mm, 2 mm) and one under-fat face (7 mm)
    moved = cross_faces(nodes, [0], depth=0.003)
    moved = cross_faces(moved, [5], depth=0.005)
    moved = cross_faces(moved, [6], depth=0.002)
    moved = cross_faces(moved, [8], depth=0.007)
    fraction, depth = law.crossed(moved)
    split = law.crossed_by_group(moved)
    assert float(fraction) == pytest.approx(3 / 8, rel=1e-12)  # 8 faces carry the gate area
    assert float(split["wall"][0]) == pytest.approx(1 / 8, rel=1e-12)
    assert float(split["fat"][0]) == pytest.approx(2 / 8, rel=1e-12)
    assert float(split["wall_under_fat"][0]) == 0.0
    assert float(split["wall"][0] + split["fat"][0]) == pytest.approx(float(fraction), rel=1e-12)
    assert float(split["wall"][1]) == pytest.approx(0.003, rel=1e-6)
    assert float(split["fat"][1]) == pytest.approx(0.005, rel=1e-6)
    assert float(split["wall_under_fat"][1]) == pytest.approx(0.007, rel=1e-6)
    assert float(depth) == pytest.approx(0.007, rel=1e-6)  # the total depth is unchanged
    assert law0.crossed_by_group(moved) == {}  # no groups: no split
    with pytest.raises(ValueError, match="face_group needs one entry"):
        SacLaw(
            SacField(*plane_field(), device=device),
            law0.patch,
            nodes,
            torch.zeros_like(nodes, dtype=torch.bool),
            film_stiffness_pa_per_m=2e6,
            face_group=[0],
        )


def test_the_backstop_none_report_carries_the_crossed_split_and_the_gate_is_the_total(device):
    case = field_case(device, backstop="none", crossed_area_limit=0.02)
    sac = FixedSac(case)
    contact = sac.contact_boundary(case)
    pose = case.nodes.clone()
    pose[1:4, 2] = 0.025  # the single bare heart face crosses the plane by 5 mm
    gaps = SimpleNamespace(
        signed_gaps=lambda p: (
            torch.zeros(1, device=device),
            torch.ones(1, dtype=torch.bool, device=device),
        )
    )
    report = sac.report(pose, gaps)
    assert float(report["sac_crossed_area_fraction"]) == 1.0
    assert float(report["sac_crossed_area_fraction_wall"]) == 1.0
    assert float(report["sac_crossed_area_fraction_fat"]) == 0.0
    assert float(report["sac_crossed_depth_mm_wall"]) == pytest.approx(5.0, rel=1e-6)
    assert float(report["sac_crossed_depth_mm_fat"]) == 0.0
    assert "sac_crossed_area_fraction_wall_under_fat" not in report
    assert float(report["sac_crossed_depth_mm_wall_under_fat"]) == 0.0
    assert contact is not None


def test_the_under_fat_film_faces_follow_the_coverage_rule_of_the_outer_patch():
    from cardioforger.components.ct_mesh.fixed_sac_case import covered_under_fat_faces

    # three heart/fat tetrahedron pairs, each sharing one face: under the sac plate (covered),
    # beside it (its nearest sac point is on the plate rim: not faced) and above the cut plane
    centres = [(0.0, 0.0, 0.010), (0.080, 0.0, 0.010), (0.0, 0.0, 0.040)]
    nodes, cells = [], []
    for k, (x, y, z) in enumerate(centres):
        base = 5 * k
        nodes += [
            [x, y, z - 0.004],
            [x - 0.003, y - 0.003, z],
            [x + 0.003, y - 0.003, z],
            [x, y + 0.004, z],
            [x, y, z + 0.004],
        ]
        cells += [[base, base + 1, base + 2, base + 3], [base + 1, base + 2, base + 3, base + 4]]
    labels = np.array([31, 2001] * 3)
    # the sac: a plate at z = 0.025 over the first pair
    plate = np.array(
        [[-0.03, -0.03, 0.025], [0.03, -0.03, 0.025], [0.03, 0.03, 0.025], [-0.03, 0.03, 0.025]]
    )
    sac = SimpleNamespace(
        nodes_m=plate,
        triangles=np.array([[0, 1, 2], [0, 2, 3]]),
        frame={"centre_m": [0.0, 0.0, 0.0], "normal": [0.0, 0.0, 1.0], "z_cut_m": 0.03},
    )
    kept, record = covered_under_fat_faces(
        np.array(nodes),
        np.array(cells),
        labels,
        np.zeros((0, 3), np.int64),
        np.zeros(0, np.int64),
        sac,
    )
    assert record["faces_shared_by_heart_and_fat"] == 3 and record["covered_faces"] == 1
    assert sorted(kept[0].tolist()) == [1, 2, 3]
    assert record["below_the_cut_plane_not_faced_by_the_sac"]["faces"] == 1  # beside the plate
    assert record["above_the_cut_plane"]["faces"] == 1  # the face above z_cut
    assert record["in_vessel_mouth_zones"]["faces"] == 0
    assert record["covered_area_cm2"] > 0


def test_patch_statistics_without_under_fat_faces_preserve_bare_wall_gap():
    nodes = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]) * 0.01
    wall = np.array([[0, 1, 2]])
    sac = SimpleNamespace(
        field={"phi": np.full((2, 2, 2), -0.001), "origin_m": [0, 0, 0], "spacing_m": 0.01}
    )
    stats = fixed_sac_case.patch_statistics(
        nodes,
        np.array([[0, 1, 2, 3]]),
        np.array([31]),
        wall,
        np.array([160]),
        wall,
        sac,
        wall[:0],
        {},
    )
    assert stats["film_faces"]["wall_under_fat"]["rest_gap_centroid_mm"] is None
    assert stats["film_faces"]["wall_under_fat"]["faces"] == 0
    assert stats["rest_gap_patch_nodes_mm"]["min"] == pytest.approx(1.0)
    assert stats["patch_area_on_bare_wall_cm2"] == pytest.approx(0.5)


def test_the_bilinear_film_has_its_own_ratio_on_the_fat_faces_and_is_named_in_the_identity(device):
    from cardioforger.coupling.fixed_sac import FAT_LABEL

    def build(**record):
        case = field_case(device, film_patch="epicardium", **record)
        case.surfaces[196] = torch.tensor([[0, 1, 2]], device=device)
        return case

    plain = FixedSac(build())
    plain.contact_boundary(build())
    assert plain.law.outward_extra is None and not plain.bilinear
    assert "film_outward_stiffness_ratio" not in plain.identity
    bilinear = {"film_outward_stiffness_ratio": 5.0, "film_outward_blend_width_m": 2e-4}
    case = build(**bilinear)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert sac.law.group.tolist() == [0, 2]  # bare wall, wall under fat: muscle ratio on both
    assert sac.law.outward_extra[:, 0].tolist() == [4.0, 4.0]
    assert sac.identity["film_outward_stiffness_ratio_fat"] == 1.0
    # fat faces (outer faces owned by a fat cell) take the fat ratio, 1 = the plain spring there
    case = build(**bilinear)
    case.parameters[:, 10] = FAT_LABEL
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert sac.law.group.tolist() == [1, 2]
    assert sac.law.outward_extra[:, 0].tolist() == [0.0, 4.0]
    case = build(**bilinear, film_outward_stiffness_ratio_fat=2.5)
    case.parameters[:, 10] = FAT_LABEL
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert sac.law.outward_extra[:, 0].tolist() == [1.5, 4.0]
    # the fat alone may carry the bilinear film (no fat face here: the plain spring everywhere)
    case = build(film_outward_stiffness_ratio_fat=2.5, film_outward_blend_width_m=2e-4)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert sac.bilinear and sac.law.outward_extra is None
    assert sac.identity["film_outward_stiffness_ratio_fat"] == 2.5
    case = build(film_outward_stiffness_ratio_fat=2.5, film_outward_blend_width_m=2e-4)
    case.parameters[:, 10] = FAT_LABEL
    sac = FixedSac(case)
    sac.contact_boundary(case)
    assert sac.law.outward_extra[:, 0].tolist() == [1.5, 0.0]
    for bad, match in (
        ({"film_outward_stiffness_ratio": 0.5}, "FilmOutwardRatioInvalid"),
        ({"film_outward_stiffness_ratio_fat": float("nan")}, "FilmOutwardRatioInvalid"),
        ({"film_outward_stiffness_ratio": 5.0}, "FilmOutwardBlendWidthInvalid"),
    ):
        with pytest.raises(ValueError, match=match):
            FixedSac(build(**bad))
    # the bilinear film belongs to the field form
    searched = build(**bilinear, film_form="search")
    with pytest.raises(ValueError, match="SacOutwardNeedsFieldForm"):
        FixedSac(searched).contact_boundary(searched)


def walled_case(device, **record):
    """Three cells on the plane-field sac: wall A (label 30), a fat cell B and wall C (label 31).

    Film faces: bare 30 (0,1,2), bare 31 (3,4,5), outer fat (1,2,4), and the faces under the fat of
    wall 30 (1,2,3) and of wall 31 (2,3,4)."""
    from cardioforger.core.case import MechanicalCase

    generator = torch.Generator().manual_seed(3)
    heart = (0.012 * torch.rand((6, 3), generator=generator, dtype=torch.float64)).to(device)
    heart[:, 2] -= 0.004
    sac = torch.tensor(
        [[-0.01, -0.01, 0.02], [0.03, -0.01, 0.02], [-0.01, 0.03, 0.02]],
        device=device,
        dtype=torch.float64,
    )
    xyz = torch.cat((heart, sac))
    cells = torch.tensor([[0, 1, 2, 3], [1, 2, 3, 4], [2, 3, 4, 5]], device=device)
    edges = (xyz[cells[:, 1:]] - xyz[cells[:, :1]]).transpose(1, 2)
    inverse = torch.linalg.inv(edges)
    gradient = torch.cat((-inverse.sum(1, keepdim=True), inverse), dim=1)
    params = xyz.new_zeros((3, 12))
    params[:, 10] = xyz.new_tensor([30, 2001, 31])
    fixed = torch.zeros_like(xyz, dtype=torch.bool)
    fixed[6:] = True
    surfaces = {
        195: torch.tensor([[0, 1, 2], [3, 4, 5], [1, 2, 4]], device=device),
        196: torch.tensor([[1, 2, 3], [2, 3, 4]], device=device),
        194: torch.tensor([[6, 7, 8]], device=device),
    }
    metadata = {
        "fixed_sac": {
            "contact_penalty_pa_per_m": 1e8,
            "contact_search_m": 0.02,
            "maximum_contact_penetration_m": 5e-4,
            "film_stiffness_pa_per_m": 2e6,
            "film_patch": "epicardium",
            "film_stiffness_fat_pa_per_m": 2e5,
            "film_damping_pa_s_per_m": 5e3,
            "backstop": "none",
            "crossed_area_limit": 0.5,
            "film_form": "field",
            **record,
        }
    }
    case = MechanicalCase(
        xyz,
        cells,
        gradient,
        torch.linalg.det(edges).abs() / 6,
        torch.eye(3, dtype=xyz.dtype, device=device).repeat(3, 1, 1),
        params,
        fixed,
        surfaces,
        metadata,
    )
    case.sac_field = plane_field()
    return case


def test_an_empty_film_map_is_the_uniform_film_bit_for_bit(device):
    plain = walled_case(device)
    named = walled_case(device, film_stiffness_by_label={})
    a, b = FixedSac(plain), FixedSac(named)
    a.contact_boundary(plain)
    b.contact_boundary(named)
    assert not b.label_map and "film_stiffness_by_label" not in b.identity
    assert b.identity == a.identity
    assert torch.equal(a.law.film_scale, b.law.film_scale)
    assert a.law.film_scale.tolist() == pytest.approx([1.0, 1.0, 0.1, 1.0, 1.0])
    x = plain.nodes + 3e-4 * torch.randn_like(plain.nodes).masked_fill(plain.fixed, 0)
    # the same arithmetic; on CUDA the scatter adds in a nondeterministic order (rounding only)
    same = torch.equal if str(device) == "cpu" else lambda u, v: torch.allclose(u, v, 1e-12, 1e-12)
    assert same(a.law.force(x), b.law.force(x))
    direction = torch.randn_like(x)
    assert same(a.law.linearize(x).apply(direction), b.law.linearize(x).apply(direction))


def test_the_film_map_lands_on_the_bare_and_under_fat_faces_of_its_label_only(device):
    from cardioforger.components.ct_mesh import sac_defaults

    record = {
        "film_stiffness_by_label": sac_defaults.film_stiffness_by_label_record({30: (1e7, 1.0)}),
        "film_outward_stiffness_ratio": 2.5,
        "film_outward_blend_width_m": 2e-4,
    }
    case = walled_case(device, **record)
    sac = FixedSac(case)
    sac.contact_boundary(case)
    # faces: bare 30, bare 31, outer fat, under 30, under 31
    assert sac.law.group.tolist() == [0, 0, 1, 2, 2]
    assert sac.law.film_scale.tolist() == pytest.approx([5.0, 1.0, 0.1, 5.0, 1.0])
    # label 30 keeps ratio 1 (stiff both ways), the rest the global ratio, the fat its own (1)
    assert sac.law.outward_extra[:, 0].tolist() == pytest.approx([0.0, 1.5, 0.0, 0.0, 1.5])
    assert sac.identity["film_stiffness_by_label"] == record["film_stiffness_by_label"]
    assert sac.law.identity["film_outward_stiffness_ratio_faces"] == [1.0, 2.5]
    # a ratio on a labeled wall switches the bilinear film on without a global ratio
    only = walled_case(
        device,
        film_stiffness_by_label=sac_defaults.film_stiffness_by_label_record({31: (4e6, 3.0)}),
        film_outward_blend_width_m=2e-4,
    )
    sac = FixedSac(only)
    sac.contact_boundary(only)
    assert sac.bilinear
    assert sac.law.film_scale.tolist() == pytest.approx([1.0, 2.0, 0.1, 1.0, 2.0])
    assert sac.law.outward_extra[:, 0].tolist() == pytest.approx([0.0, 2.0, 0.0, 0.0, 2.0])
    # the whole outer surface (film patch 'all'): the bare faces of the label only
    whole = walled_case(device, film_patch="all", **record)
    sac = FixedSac(whole)
    sac.contact_boundary(whole)
    assert sac.law.film_scale.tolist() == pytest.approx([5.0, 1.0, 1.0])
    # invalid entries are named
    for bad in (
        {"40": {"stiffness_pa_per_m": 1e7}},
        {"30": {"stiffness_pa_per_m": -1.0}},
        {"30": {"stiffness_pa_per_m": 1e7, "outward_ratio": 0.5}},
    ):
        with pytest.raises(ValueError, match="FilmStiffnessByLabelInvalid"):
            FixedSac(walled_case(device, film_stiffness_by_label=bad))


def test_the_film_map_tangent_matches_central_differences_of_the_force(device):
    from cardioforger.components.ct_mesh import sac_defaults

    case = walled_case(
        device,
        film_stiffness_by_label=sac_defaults.film_stiffness_by_label_record(
            {30: (1e7, 1.0), 31: (5e6, 4.0)}
        ),
        film_outward_stiffness_ratio=2.5,
        film_outward_blend_width_m=2e-4,
    )
    sac = FixedSac(case)
    sac.contact_boundary(case)
    law = sac.law
    generator = torch.Generator().manual_seed(5)
    predicted = case.nodes + 1e-3 * torch.randn(case.nodes.shape, generator=generator).to(
        device=device, dtype=case.nodes.dtype
    ).masked_fill(case.fixed, 0)
    velocity = 0.2 * torch.randn(case.nodes.shape, generator=generator).to(
        device=device, dtype=case.nodes.dtype
    )
    law.set_newmark_state(predicted, velocity, 0.5 / (0.25 * 1e-3))
    x = case.nodes.clone()
    # a retreat on some faces and an approach on the others: both sides of the blend
    x[:3, 2] += torch.tensor([-1.5e-3, 1.0e-3, -0.4e-3], device=device, dtype=x.dtype)
    x[3:6, 2] += torch.tensor([0.8e-3, -1.2e-3, 0.3e-3], device=device, dtype=x.dtype)
    direction = torch.randn(x.shape, generator=generator).to(device=device, dtype=x.dtype)
    direction = direction.masked_fill(case.fixed, 0)
    h = 1e-7
    numeric = (law.force(x + h * direction) - law.force(x - h * direction)) / (2 * h)
    analytic = law.linearize(x).apply(direction)
    assert float((analytic - numeric).abs().max()) < 2e-5 * float(numeric.abs().max()) + 1e-3
    assert float(numeric.abs().max()) > 0
