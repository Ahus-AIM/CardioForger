"""Mesh-only quantities computed once per stage (``mesh_reuse.MeshReuse``): the stored values are
those of a recomputation, a changed mesh is never served from them, and the local-subset forms of
the face ownership and sharing searches equal the whole-mesh searches they replaced."""

import itertools

import numpy as np
import pytest
from scipy.spatial import cKDTree

from cardioforger.components.ct_mesh import bores as Bo
from cardioforger.components.ct_mesh import cap_rims as C
from cardioforger.components.ct_mesh import coronary_terminal as T
from cardioforger.components.ct_mesh import cs_stub as CS
from cardioforger.components.ct_mesh import joint_remesh as J
from cardioforger.components.ct_mesh import mesh_reuse as M
from cardioforger.components.ct_mesh import stub_pose_stage as SP

SIZE, HEIGHT, HOLE = 7, 3, (2, 4)  # hexahedra per side and in height; the through bore's columns
KUHN = [(0, 1, 3, 7), (0, 1, 5, 7), (0, 2, 3, 7), (0, 2, 6, 7), (0, 4, 5, 7), (0, 4, 6, 7)]


def bore_slab():
    """A slab of tetrahedra (Kuhn split of a hexahedral grid, millimetres scaled to metres) with a
    square through bore: the bore wall carries surface 2401, the bottom (cavity) 132, the top
    (exterior) 160, the other sides 1, and a cell-less cap 187 closes the bore at the bottom."""
    n = SIZE + 1
    ijk = np.array(list(itertools.product(range(n), range(n), range(HEIGHT + 1))))
    index = {tuple(p): k for k, p in enumerate(ijk)}
    cells = []
    for i, j, k in itertools.product(range(SIZE), range(SIZE), range(HEIGHT)):
        if HOLE[0] <= i < HOLE[1] and HOLE[0] <= j < HOLE[1]:
            continue
        corner = [index[(i + a, j + b, k + c)] for c in (0, 1) for b in (0, 1) for a in (0, 1)]
        cells += [[corner[v] for v in tet] for tet in KUHN]
    cells = np.array(cells)
    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    key = np.sort(faces, 1)
    _, inverse, count = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    boundary = faces[count[inverse.ravel()] == 1]
    p = ijk[boundary]
    in_hole = ((p[..., :2] >= HOLE[0]).all(-1) & (p[..., :2] <= HOLE[1]).all(-1)).all(1) & ~(
        p[..., 2] == p[:, :1, 2]
    ).all(1)  # a hole face is not in a z plane
    on_bottom, on_top = (p[..., 2] == 0).all(1), (p[..., 2] == HEIGHT).all(1)
    sid = np.where(on_bottom, 132, np.where(on_top, 160, np.where(in_hole, 2401, 1)))
    cap = []
    for i, j in itertools.product(range(HOLE[0], HOLE[1]), repeat=2):
        a, b, c, d = (index[(i + u, j + v, 0)] for u, v in ((0, 0), (1, 0), (1, 1), (0, 1)))
        cap += [[a, b, c], [a, c, d]]
    triangles = np.vstack([boundary, cap])
    surface_ids = np.r_[sid, np.full(len(cap), 187)]
    return dict(
        nodes=ijk * np.array([1.0, 1.0, 1.3]) * 1e-3,
        cells=cells,
        labels=np.ones(len(cells), int),
        triangles=triangles,
        surface_ids=surface_ids,
        closure_copy=np.zeros(len(triangles), bool),
        vessel_end_nodes=np.array([0]),
    )


def same(a, b):
    """Equal nested dict/list/array values."""
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and np.array_equal(a, b)
    return a == b


def test_the_synthetic_slab_has_one_bore_with_its_cap():
    found = Bo.find_bores(bore_slab(), Bo.BoreParameters())
    assert len(found) == 1 and len(found[0]["inner"]) == 8 and found[0]["length_mm"] > 0


def test_the_stored_quantities_are_those_of_a_recomputation_and_computed_once():
    mesh, prm = bore_slab(), Bo.BoreParameters()
    reuse = M.MeshReuse(mesh)
    for _ in range(3):
        assert same(J.constraints(mesh, reuse=reuse), J.constraints(mesh))
        assert same(C.caps(mesh, reuse=reuse), C.caps(mesh))
        assert same(Bo.find_bores(mesh, prm, reuse=reuse), Bo.find_bores(mesh, prm))
    assert reuse.computed == {"constraints": 1, "caps": 1, "bores": 1}
    assert reuse.served["bores"] == 2 and reuse.served["constraints"] >= 2
    other = Bo.BoreParameters(wall_id=2402)  # another parameter set is another value
    assert Bo.find_bores(mesh, other, reuse=reuse) == []
    assert reuse.computed["bores"] == 2


def test_the_stored_arrays_are_read_only_so_a_shared_result_cannot_be_edited_in_place():
    mesh = bore_slab()
    reuse = M.MeshReuse(mesh)
    with pytest.raises(ValueError, match="read-only"):
        J.constraints(mesh, reuse=reuse)["btri"][0, 0] = 99
    bore = Bo.find_bores(mesh, Bo.BoreParameters(), reuse=reuse)[0]
    with pytest.raises(ValueError, match="read-only"):
        bore["wall_faces"][0, 0] = 99
    with pytest.raises(ValueError, match="read-only"):
        bore["axis"][0] = 99.0


@pytest.mark.parametrize("key", M.KEYS)
def test_a_changed_mesh_is_never_served_from_the_stored_values(key):
    mesh, prm = bore_slab(), Bo.BoreParameters()
    reuse = M.MeshReuse(mesh)
    Bo.find_bores(mesh, prm, reuse=reuse)  # everything is stored
    changed = dict(mesh)
    value = np.array(mesh[key])
    flat = value.reshape(-1)
    flat[0] = flat[0] + (np.spacing(flat[0]) if value.dtype.kind == "f" else 1)  # one entry
    changed[key] = value
    for use in (
        lambda m: J.constraints(m, reuse=reuse),
        lambda m: C.caps(m, reuse=reuse),
        lambda m: Bo.find_bores(m, prm, reuse=reuse),
    ):
        with pytest.raises(M.MeshChanged):
            use(changed)
        use(mesh)  # the original is still served


def test_an_edit_in_place_after_the_object_was_made_is_caught_too():
    mesh = bore_slab()
    reuse = M.MeshReuse(mesh)
    reuse.constraints(mesh)
    mesh["nodes"][5, 1] += 1e-9
    with pytest.raises(M.MeshChanged):
        reuse.constraints(mesh)


def test_an_equal_copy_of_the_mesh_is_served():
    mesh = bore_slab()
    reuse = M.MeshReuse(mesh)
    first = reuse.constraints(mesh)
    copy = {k: np.array(v) for k, v in mesh.items()}
    assert reuse.constraints(copy) is first


def test_the_stub_build_hands_one_reuse_of_the_pre_stub_mesh_to_every_candidate_pose(
    monkeypatch, tmp_path
):
    from cardioforger.components.ct_mesh import volume_gate

    mesh = bore_slab()
    template = dict(mesh, nodes=mesh["nodes"] + 1e-6)
    np.savez(tmp_path / "template.npz", **template)
    np.savez(tmp_path / "pre.npz", **mesh)
    seen = []

    def build(mesh, prm, *a, reuse=None, **k):
        seen.append(reuse)
        raise CS.StubGateError("length", "fake", {})

    monkeypatch.setattr(volume_gate, "repair_clusters", lambda m, work, remesh, **kw: (m, {}))
    monkeypatch.setattr(SP.T, "transfer", lambda a, b, c: (np.asarray(c), dict(interpolated=[])))
    monkeypatch.setattr(SP.S, "solid_field_near", lambda *a, **k: None)
    monkeypatch.setattr(SP.CS, "build_cs_stub", build)
    heart = dict(mesh, nodes=mesh["nodes"] + 2e-6)
    with pytest.raises(SP.StubPoseError, match="pose"):
        SP.choose_pose_for_fitted_heart(
            heart, dict(seconds={}), template=tmp_path / "template.npz",
            prestub=tmp_path / "pre.npz", log=lambda *a: None,
        )  # fmt: skip
    assert len(seen) > 5 and all(r is seen[0] for r in seen) and seen[0] is not None
    # the object belongs to the mesh the poses are built on (the fit moved onto the pre-stub mesh)
    seen[0].check(dict(mesh, nodes=heart["nodes"]))
    assert seen[0].computed["bores"] == 1 and seen[0].computed["constraints"] == 1


# ------------------------------------------------------------------ local-subset searches


def _orient_reference(x, cells, faces):
    from cardioforger.components.ct_mesh import joint_remesh as J

    owner = {}
    for t, cell in enumerate(cells):
        for f in J._FACES:
            owner.setdefault(tuple(sorted(cell[list(f)])), []).append((t, cell[list(f)]))
    out = []
    for f in faces:
        own = owner.get(tuple(sorted(f)))
        if not own or len(own) != 1:
            raise ValueError("new surface face is not a boundary face of exactly one tet")
        out.append(own[0][1])
    return np.array(out, np.int64)


def test_orienting_faces_by_their_owner_equals_the_index_over_every_tet():
    mesh = bore_slab()
    cells = mesh["cells"]
    boundary = mesh["triangles"][mesh["surface_ids"] == 2401]
    rng = np.random.default_rng(0)
    shuffled = boundary[rng.permutation(len(boundary))][:, rng.permutation(3)]
    for faces in (boundary, shuffled, boundary[:1]):
        assert np.array_equal(
            Bo._orient_faces(mesh["nodes"], cells, faces),
            _orient_reference(mesh["nodes"], cells, faces),
        )
    interior = cells[0][[0, 1, 2]][None]  # an interior face: two owners, or none outside the mesh
    outside = np.array([[0, 1, 2]])
    for faces in (interior, outside, np.array([[0, 1, 3]])):
        try:
            expected = _orient_reference(mesh["nodes"], cells, faces)
        except ValueError:
            with pytest.raises(ValueError, match="boundary face"):
                Bo._orient_faces(mesh["nodes"], cells, faces)
        else:
            assert np.array_equal(Bo._orient_faces(mesh["nodes"], cells, faces), expected)


def _gap_reference(X, stub_cells, triangles, kd, c0, a, g, Rb, turn, all_cells, bin_mm=0.5):
    F = stub_cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    k = np.sort(F, 1)
    A = np.sort(all_cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3), 1)
    au, ac = np.unique(A, axis=0, return_counts=True)
    shared = {tuple(r) for r in au[ac > 1].tolist()}
    named = {tuple(r) for r in np.sort(triangles, 1).tolist()}
    bnd = F[np.array([tuple(r) not in named and tuple(r) not in shared for r in k.tolist()])]
    w = np.random.default_rng(1).dirichlet([1, 1, 1], (len(bnd), 4))
    q = np.vstack([(w[..., None] * X[bnd][:, None]).sum(2).reshape(-1, 3), X[np.unique(bnd)]])
    phi = np.linspace(0, turn, 400)
    P, _, _ = CS.centreline_frame(c0, a, g, Rb, phi)
    s = Rb * phi[cKDTree(P).query(q)[1]]
    d = kd.query(q)[0]
    edges = np.arange(0, Rb * turn + bin_mm, bin_mm)
    b = np.digitize(s, edges) - 1
    keep = np.unique(b)
    return (edges[keep] + 0.5 * bin_mm), np.array([d[b == i].min() for i in keep])


def test_the_outer_wall_gap_counts_shared_faces_among_the_cells_that_touch_the_stub_only():
    mesh = bore_slab()
    X = mesh["nodes"] * 1e3
    cells = mesh["cells"]
    x = X[cells].mean(1)
    stub = np.flatnonzero(x[:, 0] > 5.0)[::2]  # a ragged set of cells: shared and free faces
    rng = np.random.default_rng(3)
    kd = cKDTree(rng.uniform(0, 8, (200, 3)))
    a, g = np.array([0.0, 0, 1]), np.array([1.0, 0, 0])
    for triangles in (mesh["triangles"][:50], mesh["triangles"][:0].reshape(0, 3)):
        got = CS.outer_wall_gap(X, cells[stub], triangles, kd, np.zeros(3), a, g, 4.0, 1.4, cells)
        want = _gap_reference(X, cells[stub], triangles, kd, np.zeros(3), a, g, 4.0, 1.4, cells)
        assert np.array_equal(got[0], want[0]) and np.array_equal(got[1], want[1])


def _wall_points_reference(heart, group="CS", spacing_mm=0.25):
    cells = np.asarray(heart["cells"])
    x = np.asarray(heart["nodes"], float) * 1e3
    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    owner = np.repeat(np.arange(len(cells)), 4)
    _, inverse, count = np.unique(
        np.sort(faces, 1), axis=0, return_inverse=True, return_counts=True
    )
    free = (count[inverse.ravel()] == 1) & (np.asarray(heart["groups"]) == group)[owner]
    corners = x[faces[free]]
    lattice, out = {}, []
    for a, b, c in corners:
        n = max(
            1,
            int(np.ceil(max(np.linalg.norm(b - a), np.linalg.norm(c - b), np.linalg.norm(a - c))
                        / spacing_mm)),
        )  # fmt: skip
        if n not in lattice:
            ij = np.array([(i, j) for i in range(n + 1) for j in range(n + 1 - i)], float) / n
            lattice[n] = ij
        ij = lattice[n]
        out.append(a + ij[:, :1] * (b - a) + ij[:, 1:] * (c - a))
    return np.vstack(out)


def test_the_stub_wall_points_equal_those_of_the_search_over_every_cell():
    mesh = bore_slab()
    x = (mesh["nodes"] * 1e3)[mesh["cells"]].mean(1)
    groups = np.where((x[:, 0] > 4.0) & (x[:, 1] < 4.5), "CS", "RA")
    heart = dict(mesh, groups=groups)
    assert 0 < (groups == "CS").sum() < len(groups)
    assert np.array_equal(T.stub_wall_points(heart), _wall_points_reference(heart))
    assert np.array_equal(
        T.stub_wall_points(heart, spacing_mm=0.6), _wall_points_reference(heart, spacing_mm=0.6)
    )


# ------------------------------------------------------------------ flips of the stub build


def _squashed_slab():
    """The slab with its nodes moved at random, so that some tetrahedra are under the floor."""
    mesh = bore_slab()
    rng = np.random.default_rng(7)
    return mesh["cells"], mesh["nodes"] * 1e3 + rng.normal(0, 0.45, mesh["nodes"].shape)


def test_the_node_to_cells_lists_are_those_of_a_loop_over_every_cell():
    from cardioforger.components.ct_mesh import joint_vessel as V

    cells, _ = _squashed_slab()
    reference = {}
    for i in range(len(cells)):
        for v in cells[i]:
            reference.setdefault(int(v), []).append(int(i))
    lists = V._NodeCells(cells)
    assert all(lists[node] == reference[node] for node in reference)
    assert all(
        list(set(lists[a]) & set(lists[b])) == list(set(reference[a]) & set(reference[b]))
        for a, b in cells[:200, :2]
    )


def test_the_under_floor_editable_cells_are_those_of_the_quality_of_every_cell():
    from cardioforger.components.ct_mesh import joint_vessel as V

    cells, x = _squashed_slab()
    rng = np.random.default_rng(1)
    for editable in (
        np.ones(len(cells), bool),
        rng.random(len(cells)) < 0.3,
        np.zeros(len(cells), bool),
    ):
        ok, _ = V._quality_ok(x, cells, 4.0, 0.04)
        want = np.flatnonzero(~ok & editable)
        got = V._bad_editable(x, cells, editable, 4.0, 0.04)
        assert np.array_equal(got, want) and got.dtype == want.dtype
    assert (
        len(want) == 0 and len(V._bad_editable(x, cells, np.ones(len(cells), bool), 4.0, 0.04)) > 0
    )


def test_reused_stub_quality_is_keyed_by_mesh_and_floor():
    mesh = bore_slab()
    reuse = M.MeshReuse(mesh)
    expected = J.below_floor(mesh["nodes"] * 1e3, mesh["cells"], 4.0, 0.04)
    got = reuse.below_floor(mesh, 4.0, 0.04)
    np.testing.assert_array_equal(got, expected)
    assert not got.flags.writeable
    assert reuse.below_floor(mesh, 4.0, 0.04) is got
    assert reuse.below_floor(mesh, 4.0, 2.0).all()
    mesh["nodes"][0, 0] += 0.001
    with pytest.raises(M.MeshChanged):
        reuse.below_floor(mesh, 4.0, 0.04)
