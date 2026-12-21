"""Interatrial septum remodeling: slit closure, thinning and the nested EP mesh."""

import numpy as np
import pytest
from scipy import sparse

from cardioforger.core import septum
from cardioforger.electrical.coarse_prepare import refine_tetrahedra

KUHN = np.array(
    [[0, 1, 3, 7], [0, 1, 5, 7], [0, 2, 3, 7], [0, 2, 6, 7], [0, 4, 5, 7], [0, 4, 6, 7]]
)
FAST = {"ray_step_m": 2e-4, "ray_half_width_m": 24e-3, "ray_depth_m": 14e-3, "increments": 6}


def _block(xs, ys, zs, label, nodes, index):
    """Kuhn-split hexahedra on a tensor grid; ``index`` merges coincident nodes."""
    ids = np.empty((len(xs), len(ys), len(zs)), dtype=np.int64)
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            for k, z in enumerate(zs):
                key = (round(x, 9), round(y, 9), round(z, 9))
                if key not in index:
                    index[key] = len(nodes)
                    nodes.append((x, y, z))
                ids[i, j, k] = index[key]
    cells = []
    for i in range(len(xs) - 1):
        for j in range(len(ys) - 1):
            for k in range(len(zs) - 1):
                corner = [ids[i + a, j + b, k + c] for c in (0, 1) for b in (0, 1) for a in (0, 1)]
                cells += [[corner[v] for v in tet] for tet in KUHN]
    return cells, [label] * len(cells)


def atrial_pair():
    """RA wall (z 8-12 mm) under an LA wall (12-16 mm). They share nodes for
    x >= 12 mm; for x < 12 mm the LA bottom is lifted to 13 mm, a 1 mm slit
    whose wedge closes at x = 12 mm. Cavities below and above are void."""
    grid = np.arange(0, 42, 2.0) * 1e-3
    nodes, index = [], {}
    ra, ra_labels = _block(grid, grid, np.array([8, 10, 12]) * 1e-3, 32, nodes, index)
    la, la_labels = _block(grid, grid, np.array([12, 14, 16]) * 1e-3, 33, nodes, index)
    x = np.array(nodes)
    cells = np.array(ra + la)
    labels = np.array(ra_labels + la_labels)
    # Duplicate LA bottom nodes where the slit opens and lift them by 1 mm.
    bottom = np.unique(cells[labels == 33])
    slit = bottom[(np.isclose(x[bottom, 2], 12e-3)) & (x[bottom, 0] < 12e-3 - 1e-9)]
    copies = {int(n): len(x) + k for k, n in enumerate(slit)}
    # Lift by 1 mm; interior slit nodes also shift sideways so the two facing grids
    # are not cospherical, as in a real mesh.
    interior = (x[slit, 0] < 10e-3 - 1e-9) & (x[slit, 1] > 1e-9) & (x[slit, 1] < 40e-3 - 1e-9)
    lifted = x[slit] + [0, 0, 1e-3] + np.where(interior, 1, 0)[:, None] * [0.6e-3, 0.4e-3, 0]
    lifted[(x[slit, 0] < 1e-9), 0] = 0
    # Jitter both slit faces off their planes: coplanar quads leave the Delaunay
    # diagonal arbitrary, which a curved anatomical surface does not.
    rng = np.random.default_rng(3)
    lifted[interior, 2] += rng.uniform(-0.15e-3, 0.15e-3, interior.sum())
    top = np.isclose(x[:, 2], 12e-3) & (x[:, 0] < 10e-3 - 1e-9) & (x[:, 0] > 1e-9)
    top &= (x[:, 1] > 1e-9) & (x[:, 1] < 40e-3 - 1e-9)
    x[top, 2] += rng.uniform(-0.15e-3, 0.15e-3, top.sum())
    x = np.vstack([x, lifted])
    la_cells = cells[labels == 33]
    cells[labels == 33] = np.vectorize(lambda n: copies.get(int(n), n))(la_cells)
    volume = septum.signed_volumes(x, cells)
    cells[volume < 0] = cells[volume < 0][:, [0, 1, 3, 2]]
    faces, owner, _ = septum.boundary_faces(cells)
    centre = x[faces].mean(1)
    outward = np.cross(x[faces[:, 1]] - x[faces[:, 0]], x[faces[:, 2]] - x[faces[:, 0]])
    inward = (centre - x[cells[owner]].mean(1)) * outward
    faces[inward.sum(1) < 0] = faces[inward.sum(1) < 0][:, [0, 2, 1]]
    ids = np.full(len(faces), 160)
    ids[np.isclose(centre[:, 2], 8e-3)] = 132
    ids[np.isclose(centre[:, 2], 16e-3)] = 133
    listed = ids != 160
    listed |= (centre[:, 0] < 1e-9) | (centre[:, 0] > 40e-3 - 1e-9)
    listed |= (centre[:, 1] < 1e-9) | (centre[:, 1] > 40e-3 - 1e-9)
    return x, cells, labels, faces[listed], ids[listed]


@pytest.fixture(scope="module")
def remodelled():
    x, cells, labels, triangles, ids = atrial_pair()
    bases = np.tile(np.eye(3), (len(cells), 1, 1))
    states = {"original": x, "unloaded": x * 0.97, "inflated": x + np.array([1e-3, 0, 0])}
    result = septum.remodel_mechanics(states, cells, labels, bases, triangles, ids, FAST)
    return (x, cells, labels, triangles, ids, states), result


def test_slit_is_closed_with_conforming_filler(remodelled):
    (x, cells, _labels, *_), (_, new_cells, new_labels, new_bases, report, _) = remodelled
    filler = new_cells[len(cells) :]
    assert report["rays_before"]["narrow_slit_area_mm2"] > 100
    assert report["filler"]["filler_cells"] == len(filler) > 0
    assert report["filler"]["candidate_method"] == "cayley"
    # Only the sub-millimetre wedge tip may stay open.
    assert (
        report["rays_filled"]["narrow_slit_area_mm2"]
        < 0.06 * report["rays_before"]["narrow_slit_area_mm2"]
    )
    assert not len(septum.enclosed_tetrahedral_voids(new_cells))
    # Existing vertices only, positive, and the union keeps a two-manifold boundary.
    assert filler.max() < len(x) and (septum.signed_volumes(x, filler) > 0).all()
    assert not septum._nonconforming(x, cells, filler, *septum.boundary_faces(cells)[::2])
    assert set(new_labels[len(cells) :]) <= {32, 33}
    np.testing.assert_allclose(np.linalg.det(new_bases[len(cells) :]), 1, atol=1e-9)


def test_septum_is_thinned_to_one_fossa_wall_without_inversion(remodelled):
    (x, _cells, _, _triangles, _ids, states), (moved, new_cells, *_rest) = remodelled
    report = _rest[2]
    after = report["rays_after"]
    assert after["single_wall_thickness_mm_p10_p50_p90"][0] <= 2.3
    assert after["single_wall_area_mm2_by_thickness_mm"]["<=2.5"] > 30
    assert report["rays_before"]["single_wall_area_mm2_by_thickness_mm"]["<=2.5"] == 0
    for name, state in states.items():
        ratio = septum.signed_volumes(moved[name], new_cells) / septum.signed_volumes(
            state, new_cells
        )
        assert ratio.min() > 0.1, name
    # Both endocardia move into the septum (toward each other), never into the cavities.
    for label, sign in ((132, 1), (133, -1)):
        nodes = np.unique(_triangles[_ids == label])
        shift = (moved["original"][nodes] - x[nodes])[:, 2] * sign
        assert shift.min() > -1e-9 and shift.max() > 2e-3
    # The outer surface only follows the septum, much less than the endocardium moves.
    side = np.unique(_triangles[_ids == 160])
    motion = np.linalg.norm(moved["original"] - x, axis=1)
    assert motion[side].max() < 0.6 * motion.max()


def test_nested_ep_nodes_follow_parents_and_filler_shares_face_nodes():
    parents = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    x = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2.0]])
    fine_points, fine_cells, _parent, _ = refine_tetrahedra(x[:4], parents[:1])
    fine_points, fine_cells, _parent2, _ = refine_tetrahedra(fine_points, fine_cells)
    count = len(fine_points)
    weights = np.zeros((count, 4))
    for k, point in enumerate(fine_points):
        edges = (x[parents[0, 1:]] - x[parents[0, 0]]).T
        w = np.linalg.solve(edges, point - x[parents[0, 0]])
        weights[k] = (1 - w.sum(), *w)
    moved = x.copy()
    moved[0] += [-0.3, -0.2, -0.1]
    # Half the fine wall is a specialized tract (Bachmann's bundle, 75); the septal
    # filler must still take plain wall material and labels.
    tract = fine_points[fine_cells].mean(1)[:, 0] > np.median(fine_points[fine_cells].mean(1)[:, 0])
    fine = {
        "points": fine_points.astype(np.float32),
        "cells": fine_cells,
        "cell_data": {"Material": np.where(tract, 75.0, 32.0)},
    }
    labels = np.where(fine_points[:, 0] > np.median(fine_points[:, 0]), 75, 32)
    mesh = septum.remodel_electrical(
        fine, labels, np.tile(parents[0], (count, 1)), weights, x, moved, parents[1:]
    )
    assert (mesh["cell_data"]["Material"][mesh["new_cells"]] == 32).all()
    assert (mesh["nodal_labels"][count:] == 32).all()
    expected = np.einsum("nk,nkj->nj", weights, moved[parents[0]][None].repeat(count, 0))
    np.testing.assert_allclose(mesh["points"][:count], expected, atol=1e-6)
    # Shared face 1-2-3 carries 15 fine nodes; the filler reuses all of them.
    assert mesh["report"]["filler_nodes_shared_with_existing"] == 15
    assert mesh["report"]["new_nodes"] == 35 - 15
    assert (septum.signed_volumes(mesh["points"], mesh["cells"]) > 0).all()
    np.testing.assert_allclose(
        septum.signed_volumes(mesh["points"], mesh["cells"]).sum(),
        septum.signed_volumes(moved, parents).sum(),
    )


def test_operator_patch_keeps_unchanged_cells_and_matches_full_assembly(tmp_path):
    from cardioforger.electrical.coarse_prepare import assemble_operators

    x = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2], [4, 0, 0.0]])
    cells = np.array([[0, 1, 2, 3], [1, 2, 3, 4], [1, 5, 2, 4]])
    cells[septum.signed_volumes(x, cells) < 0] = cells[septum.signed_volumes(x, cells) < 0][
        :, [0, 1, 3, 2]
    ]
    basis = np.tile(np.eye(3), (3, 1, 1))
    conductivity = np.zeros((256, 3))
    conductivity[32] = (0.3, 0.1, 0.05)
    material = np.array([32, 32, 32])
    upstream_m, upstream_k = assemble_operators(
        x[:5], cells[:2], basis[:2], material[:2], conductivity
    )
    upstream_k = upstream_k * 1.07  # a different upstream convention for unchanged cells
    moved = x.copy()
    moved[0] -= 0.2
    mesh = {
        "points": moved,
        "cells": cells,
        "cell_data": {
            "Fiber": basis[:, :, 0],
            "Sheet": basis[:, :, 1],
            "Sheetnormal": basis[:, :, 2],
            "Material": material.astype(float),
        },
        "changed_cells": np.array([0]),
        "new_cells": np.array([2]),
    }
    m, k = septum.patched_operators(upstream_k, upstream_m, x[:5], mesh, conductivity)
    full_m, _full_k = assemble_operators(moved, cells, basis, material, conductivity)

    # Unchanged cells keep their upstream entries bit for bit (here scaled by 1.07);
    # moved cells swap their identity-formula term old -> new; filler cells add theirs.
    def formula(points, index):
        return assemble_operators(points, cells[index], basis[index], material[index], conductivity)

    expected_k = sparse.csr_matrix(upstream_k)
    expected_k.resize((6, 6))
    old = np.vstack([x[:5], np.zeros((1, 3))])
    expected_k = expected_k - formula(old, [0])[1] + formula(moved, [0, 2])[1]
    np.testing.assert_allclose(k.toarray(), expected_k.toarray(), atol=1e-14)
    unchanged = formula(x[:5], [1])[1].toarray() * 1.07
    np.testing.assert_allclose(k.toarray()[4, 4], unchanged[4, 4] + formula(moved, [2])[1][4, 4])
    np.testing.assert_allclose(m.toarray(), full_m.toarray(), atol=1e-20)
    assert np.array_equal(m.indptr, k.indptr) and np.array_equal(m.indices, k.indices)
    septum.write_petsc_matrix(tmp_path / "k.mat", k)
    septum.write_petsc_vector(tmp_path / "v.vec", np.arange(6.0))
    from cardioforger.electrical.ep_prepare import read_petsc_matrix, read_petsc_vector

    np.testing.assert_array_equal(read_petsc_matrix(tmp_path / "k.mat").toarray(), k.toarray())
    np.testing.assert_array_equal(read_petsc_vector(tmp_path / "v.vec"), np.arange(6.0))


def _boundary_keys(cells):
    faces, _, _ = septum.boundary_faces(cells)
    return {tuple(sorted(f)) for f in faces}


def _bipyramid(h):
    """Equilateral 1 mm triangle with apexes at +-h mm over its centroid."""
    a, b, c = [0, 0, 0], [1, 0, 0], [0.5, np.sqrt(3) / 2, 0]
    centre = np.array([0.5, np.sqrt(3) / 6, 0])
    up = np.array([0, 0, h])
    return np.array([a, b, c, centre + up, centre - up]) * 1e-3


TWO = np.array([[0, 1, 2, 3], [0, 2, 1, 4]])  # positive for apex 3 above, 4 below
THREE = np.array([[4, 3, 0, 1], [4, 3, 1, 2], [4, 3, 2, 0]])


def test_filler_flips_raise_quality_without_changing_the_filled_region():
    # Two flat tetrahedra on either side of a triangle: a 2-3 flip around the short
    # apex-apex edge replaces them by three better ones with the same union.
    x = _bipyramid(0.2)
    sheared = x + x[:, 2:3] * np.array([0.3, 0, 0])
    assert (septum.signed_volumes(x, TWO) > 0).all()
    improved, report = septum.improve_filler(
        [x, sheared], np.zeros((0, 4), np.int64), TWO, threshold=0.5
    )
    assert report["flips"]["2-3"] == 1 and len(improved) == 3
    assert report["min_mean_ratio_before_after"][1] > report["min_mean_ratio_before_after"][0]
    for state in (x, sheared):
        assert (septum.signed_volumes(state, improved) > 0).all()
        assert septum.signed_volumes(state, improved).sum() == pytest.approx(
            septum.signed_volumes(state, TWO).sum()
        )
    assert _boundary_keys(improved) == _boundary_keys(TWO)


def test_filler_three_two_flip_and_rejected_non_convex_union():
    x = _bipyramid(0.8)  # tall: two cells are better than three around the axis
    assert (septum.signed_volumes(x, THREE) > 0).all()
    merged, report = septum.improve_filler([x], np.zeros((0, 4), np.int64), THREE, 0.6)
    assert report["flips"]["3-2"] == 1 and len(merged) == 2
    assert _boundary_keys(merged) == _boundary_keys(THREE)
    # Apexes moved off the axis so that segment de misses triangle abc: no 2-3 flip.
    skew = _bipyramid(0.2)
    skew[3:, 0] += 0.6e-3
    assert (septum.signed_volumes(skew, TWO) > 0).all()
    flipped = np.array([[4, 3, 0, 1], [4, 3, 1, 2], [4, 3, 2, 0]])
    assert (septum.signed_volumes(skew, flipped) <= 0).any()
    kept, report = septum.improve_filler([skew], np.zeros((0, 4), np.int64), TWO, 0.9)
    assert report["flips"]["2-3"] == 0
    np.testing.assert_array_equal(kept, TWO)


def test_filler_flips_never_touch_source_edges():
    x = _bipyramid(0.2)
    # A source cell already owning the apex-apex edge forbids the 2-3 flip.
    unchanged, report = septum.improve_filler([x], np.array([[3, 4, 5, 6]]), TWO, 0.5)
    assert report["flips"]["2-3"] == 0
    np.testing.assert_array_equal(unchanged, TWO)


def test_remodel_filler_flips_are_optional_and_keep_the_filler_conforming(remodelled):
    (x, cells, labels, triangles, ids, states), (_, plain_cells, *_r) = remodelled
    assert _r[2].get("filler_flips") is None  # default: the v6 filler
    bases = np.tile(np.eye(3), (len(cells), 1, 1))
    _, new_cells, *_rest = septum.remodel_mechanics(
        states, cells, labels, bases, triangles, ids, {**FAST, "filler_flip_quality": 0.3}
    )
    report = _rest[2]
    flips = report["filler_flips"]
    before, after = flips["min_mean_ratio_before_after"]
    assert after >= before
    assert report["filler"]["filler_cells"] == flips["cells_before_after"][1]
    filler = new_cells[len(cells) :]
    assert not septum._nonconforming(x, cells, filler, *septum.boundary_faces(cells)[::2])
    assert not len(septum.enclosed_tetrahedral_voids(new_cells))
    assert _boundary_keys(new_cells) == _boundary_keys(plain_cells)


def test_filler_children_take_their_mechanical_parents_material():
    parents = np.array([[0, 1, 2, 3], [1, 2, 3, 4]])
    x = np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2], [2, 2, 2.0]])
    fine_points, fine_cells, _, _ = refine_tetrahedra(x[:4], parents[:1])
    fine_points, fine_cells, _, _ = refine_tetrahedra(fine_points, fine_cells)
    count = len(fine_points)
    weights = np.zeros((count, 4))
    for k, point in enumerate(fine_points):
        w = np.linalg.solve((x[parents[0, 1:]] - x[parents[0, 0]]).T, point - x[parents[0, 0]])
        weights[k] = (1 - w.sum(), *w)
    # The source wall is a patchwork of plain RA (32) and LA (33) wall.
    centre = fine_points[fine_cells].mean(1)
    fine = {
        "points": fine_points.astype(np.float32),
        "cells": fine_cells,
        "cell_data": {"Material": np.where(centre[:, 1] > centre[:, 0], 33.0, 32.0)},
    }
    labels = np.full(count, 32)
    args = (fine, labels, np.tile(parents[0], (count, 1)), weights, x, x, parents[1:])
    mixed = septum.remodel_electrical(*args)
    assert len(np.unique(mixed["cell_data"]["Material"][mixed["new_cells"]])) == 2
    for tag in (32, 33):
        mesh = septum.remodel_electrical(*args, filler_materials=np.array([tag]))
        assert (mesh["cell_data"]["Material"][mesh["new_cells"]] == tag).all()
        np.testing.assert_array_equal(mesh["cells"], mixed["cells"])
    with pytest.raises(ValueError, match="material 75"):
        septum.remodel_electrical(*args, filler_materials=np.array([75]))


def test_canonical_filler_order_ignores_generation_order_and_keeps_orientation():
    """The slit filler's numbering follows only its set of oriented cells: on an AVX2-only
    machine qhull emitted the same 252 cells in another order."""
    from cardioforger.core.septum import canonical_cells

    rng = np.random.default_rng(4)
    x = rng.random((60, 3))
    cells = np.array([rng.choice(60, 4, replace=False) for _ in range(300)])
    negative = septum.signed_volumes(x, cells) < 0
    cells[negative] = cells[negative][:, [0, 1, 3, 2]]
    canonical = canonical_cells(cells)
    assert (septum.signed_volumes(x, canonical) > 0).all()
    assert {tuple(sorted(c)) for c in canonical.tolist()} == {
        tuple(sorted(c)) for c in cells.tolist()
    }
    # any row order and any even permutation within rows give the same array
    even = np.array([[1, 2, 0, 3], [0, 2, 3, 1], [1, 0, 3, 2], [2, 3, 0, 1]])
    shuffled = cells[rng.permutation(len(cells))]
    shuffled = shuffled[np.arange(len(cells))[:, None], even[rng.integers(0, 4, len(cells))]]
    assert np.array_equal(canonical_cells(shuffled), canonical)
    assert (canonical[:, 0] == canonical.min(1)).all()
    assert canonical_cells(np.zeros((0, 4), int)).shape == (0, 4)
