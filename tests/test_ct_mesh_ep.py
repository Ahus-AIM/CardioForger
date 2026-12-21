"""Synthetic checks of the CT-mesh EP stage rules (no GPU, no prepared data)."""

import json

import numpy as np
import pytest

from cardioforger.components.ct_mesh import ep, ep_check

KUHN = (
    (0, 1, 3, 7),
    (0, 1, 5, 7),
    (0, 2, 3, 7),
    (0, 2, 6, 7),
    (0, 4, 5, 7),
    (0, 4, 6, 7),
)


def grid(nx, ny, nz, x0=0.0, step=1.0):
    """Nodes and Kuhn tetrahedra of a box of unit cubes."""
    ids = np.arange((nx + 1) * (ny + 1) * (nz + 1)).reshape(nz + 1, ny + 1, nx + 1)
    zz, yy, xx = np.meshgrid(*(np.arange(n + 1) for n in (nz, ny, nx)), indexing="ij")
    nodes = np.column_stack([xx.ravel() + x0, yy.ravel(), zz.ravel()]) * step
    cells = []
    for iz in range(nz):
        for iy in range(ny):
            for ix in range(nx):
                corner = [
                    ids[iz + ((c >> 2) & 1), iy + ((c >> 1) & 1), ix + (c & 1)] for c in range(8)
                ]
                cells += [[corner[v] for v in tet] for tet in KUHN]
    return nodes, np.array(cells, np.int64)


def plane_faces(nodes, cells, x):
    faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
    return faces[np.isclose(nodes[faces][:, :, 0], x).all(1)]


def two_chambers(with_cap=True):
    """Ventricular slab (label 31, x in 0..3) touching an atrial block (x in 3..6; label 32 for
    y < 2, 33 otherwise) at the plane x = 3, where the mechanics mesh shares its nodes."""
    nodes_v, cells_v = grid(3, 4, 4)
    nodes_a, cells_a = grid(3, 4, 4, x0=3.0)
    # merge the shared plane x = 3 nodes
    key = {tuple(p): i for i, p in enumerate(nodes_v)}
    remap = np.empty(len(nodes_a), np.int64)
    extra = []
    for i, p in enumerate(nodes_a):
        j = key.get(tuple(p))
        if j is None:
            remap[i] = len(nodes_v) + len(extra)
            extra.append(p)
        else:
            remap[i] = j
    nodes = np.vstack([nodes_v, np.array(extra)])
    cells = np.vstack([cells_v, remap[cells_a]])
    labels = np.r_[
        np.full(len(cells_v), 31), np.where(nodes[remap[cells_a]].mean(1)[:, 1] < 2, 32, 33)
    ]
    depth = nodes[:, 2] / 4.0  # 0 at z = 0 (endocardium) to 1 at z = 4 (epicardium)
    fields = {"d_lv": depth, "d_rv": depth.copy(), "lv_fraction": np.ones(len(nodes))}
    basis = np.tile(np.eye(3), (len(cells), 1, 1))
    # RA cavity: faces of the RA on the plane x = 6; cap 181: two of them
    cavity = plane_faces(nodes, cells[labels == 32], 6.0)
    tri, ids = [cavity], [np.full(len(cavity), ep.RA_CAVITY)]
    if with_cap:
        tri.append(cavity[:2])
        ids.append(np.full(2, ep.SVC_CAP))
    # LA cavity (needed to tell whose cap it is): faces of the LA on x = 6
    plane_la = plane_faces(nodes, cells[labels == 33], 6.0)
    tri.append(plane_la)
    ids.append(np.full(len(plane_la), ep.LA_CAVITY))
    # tricuspid ring cells (label 36) for the fallback: a single tetrahedron at the ventricular side
    ring = cells[labels == 31][:1]
    cells = np.vstack([cells, ring])
    labels = np.r_[labels, 36]
    basis = np.tile(np.eye(3), (len(cells), 1, 1))
    return ep.EPInputs(
        nodes_mm=nodes,
        cells=cells,
        labels=labels,
        basis=basis,
        triangles=np.vstack(tri),
        surface_ids=np.concatenate(ids),
        fields=fields,
    )


def test_red_refinement_conforms_conserves_volume_and_interpolates():
    nodes, cells = grid(2, 1, 1)
    field = (nodes @ np.array([1.0, 2.0, 3.0]))[:, None]
    coarse = np.sort(cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], axis=2)
    _, coarse_counts = np.unique(coarse.reshape(-1, 3), axis=0, return_counts=True)
    boundary_faces = int((coarse_counts == 1).sum())
    for level in (1, 2):
        points, values, children, parent = ep.red_refine(nodes, cells, level, field)
        assert len(children) == len(cells) * 8**level
        assert np.array_equal(np.bincount(parent), np.full(len(cells), 8**level))
        assert np.allclose(values[:, 0], points @ np.array([1.0, 2.0, 3.0]))
        volumes = ep._signed_volumes(points, children)
        assert (volumes > 0).all()
        assert np.isclose(volumes.sum(), 2.0)
        # conforming: every interior face is shared by two cells, boundary faces by one
        faces = np.sort(children[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]], axis=2)
        _, counts = np.unique(faces.reshape(-1, 3), axis=0, return_counts=True)
        assert counts.max() == 2
        assert (counts == 1).sum() == boundary_faces * 4**level


def test_layers_follow_depth_and_central_children_take_the_parent_id():
    inp = two_chambers()
    rules = ep.EPRules()
    mesh = ep.build_ep_mesh(inp, 1, rules)
    ventricular = np.isin(mesh.material, ep.VENTRICULAR_IDS)
    assert ventricular.sum() == 8 * (inp.labels == 31).sum()
    # no node is shared by an atrial and a ventricular EP cell, though the mechanics mesh shares
    # the plane x = 3 between them
    on_plane = np.isclose(mesh.points_mm[:, 0], 3.0)
    atrial_nodes = np.unique(mesh.cells[~ventricular])
    ventricular_nodes = np.unique(mesh.cells[ventricular])
    assert not np.intersect1d(atrial_nodes, ventricular_nodes).size
    assert on_plane[atrial_nodes].any() and on_plane[ventricular_nodes].any()
    # ids by depth: monotone in z, all three present, endo at the endocardial plane
    z = mesh.points_mm[mesh.cells[ventricular]].mean(1)[:, 2]
    material = mesh.material[ventricular]
    assert set(material) == {1, 2, 3}
    assert z[material == 1].max() < z[material == 2].min() + 0.5
    assert z[material == 3].min() > z[material == 2].max() - 0.5
    # the four central children of every parent share the parent's id
    mech_ventricular = np.flatnonzero(inp.labels == 31)
    parent_depth = ep.ventricular_depth(
        inp.fields["d_lv"], inp.fields["d_rv"], inp.fields["lv_fraction"], rules
    )[inp.cells[mech_ventricular]].mean(1)
    expected = ep.layer_ids(parent_depth, rules)
    centroid = inp.nodes_mm[inp.cells[mech_ventricular]].mean(1)
    for k in (0, len(mech_ventricular) // 2, len(mech_ventricular) - 1):
        parent = mech_ventricular[k]
        children = np.flatnonzero(mesh.parent == parent)
        corners = mesh.points_mm[mesh.cells[children]]
        edges = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        tail = np.linalg.solve(edges, (centroid[k] - corners[:, 0])[..., None])[..., 0]
        bary = np.column_stack([1 - tail.sum(1), tail])
        touching = bary.min(1) >= -1e-9
        assert touching.sum() >= 4
        assert (mesh.material[children[touching]] == expected[k]).all()
    # atrial ids from the parent label
    atrial = ~ventricular
    assert set(mesh.material[atrial]) == {32, 33}
    assert np.array_equal(mesh.material[atrial], inp.labels[mesh.parent[atrial]])
    assert (mesh.volumes_mm3 > 0).all()


def test_layer_rule_boundaries_and_missing_rv_field():
    rules = ep.EPRules()
    depth = np.array([0.0, 0.1699, 0.17, 0.5, 0.7899, 0.79, 1.0])
    assert ep.layer_ids(depth, rules).tolist() == [1, 1, 2, 2, 2, 3, 3]
    lv = np.array([0.2, 0.9])
    assert np.allclose(ep.ventricular_depth(lv, np.full(2, np.nan), np.ones(2), rules), lv)
    # septal weight: LV depth for lv_fraction 1, RV depth for 0, both equal at the middle
    d_lv, d_rv = np.array([0.1, 0.1, 0.1]), np.array([0.9, 0.9, 0.9])
    got = ep.ventricular_depth(d_lv, d_rv, np.array([1.0, 0.0, 0.5]), rules)
    assert np.allclose(got, [0.1, 0.9, 0.5])


def test_node_labels_take_the_lowest_incident_id():
    inp = two_chambers()
    mesh = ep.build_ep_mesh(inp, 1)
    labels = ep.node_labels(mesh)
    assert set(labels) <= {1, 2, 3, 32, 33}
    for k in range(4):
        assert (labels[mesh.cells[:, k]] <= mesh.material).all()
    # each node's label is attained by an incident cell
    attained = np.zeros(len(labels), bool)
    for k in range(4):
        hit = labels[mesh.cells[:, k]] == mesh.material
        attained[mesh.cells[hit, k]] = True
    assert attained.all()


def test_sinus_site_uses_an_ra_cap_and_reports_the_fallback_otherwise():
    rules = ep.EPRules(sinus_lumped_volume_mm3=1.5)
    inp = two_chambers(with_cap=True)
    mesh = ep.build_ep_mesh(inp, 1, rules)
    rows, info = ep.sinus_stimulus(inp, mesh, rules)
    assert info["rule"] == "svc_cap" and info["fallback"] is False
    nodes = rows[:, 0].astype(int)
    in_ra = np.unique(mesh.cells[mesh.material == ep.RIGHT_ATRIUM_ID])
    assert np.isin(nodes, in_ra).all()
    volume = ep.nodal_volumes_mm3(mesh)
    assert volume[nodes].sum() >= 1.5
    # the smallest set: dropping the farthest node falls below the target
    distance = np.linalg.norm(mesh.points_mm[nodes] - np.array(info["site_mm"]), axis=1)
    assert volume[nodes].sum() - volume[nodes[np.argmax(distance)]] < 1.5
    assert np.allclose(rows[:, 1:], np.array(rules.sinus_row))
    # the same mesh with its cap numbered for the LA (pulmonary vein) or absent: reported fallback
    no_cap = two_chambers(with_cap=False)
    _, info = ep.sinus_stimulus(no_cap, ep.build_ep_mesh(no_cap, 1, rules), rules)
    assert info["rule"] == "farthest_from_tricuspid_ring" and info["fallback"] is True
    la_cap = two_chambers(with_cap=True)
    # cap triangles that lie in the LA cavity, not the RA cavity, are not an RA cap
    la_cap.triangles = la_cap.triangles.copy()
    la_cap.triangles[la_cap.surface_ids == ep.SVC_CAP] = la_cap.triangles[
        la_cap.surface_ids == ep.LA_CAVITY
    ][:2]
    assert ep.ra_cap(la_cap, ep.SVC_CAP) is None


def test_ra_cap_geometry():
    inp = two_chambers(with_cap=True)
    cap = ep.ra_cap(inp, ep.SVC_CAP)
    assert cap is not None
    assert np.isclose(cap["centroid_mm"][0], 6.0)
    area = np.pi * cap["radius_mm"] ** 2
    assert np.isclose(area, cap["area_mm2"])


def test_stage_files_round_trip(tmp_path):
    from cardioforger.electrical.ep_prepare import read_petsc_vector

    source = tmp_path / "source"
    (source / "source/JPhys/materialFiles").mkdir(parents=True)
    (source / "source/JPhys/settings").mkdir(parents=True)
    (source / "source/cell-fixtures").mkdir(parents=True)
    (source / "source/JPhys/materialFiles/materialIntra.def").write_text("[Bath 0 0]\n")
    (source / "source/JPhys/settings/IV.aclt").write_text("DTCell 1e-5\n")
    (source / "source/cell-fixtures/ohara_endo.bin").write_bytes(b"x")
    labels = np.array([1, 2, 3, 32, 33])
    rows = np.array([[3, 80.0, 0.8, 0.003, 0.0], [4, -80.0, 0.8, 0.003, 0.16]])
    stage = tmp_path / "stage"
    hashes = ep.write_source_files(stage, source, None, labels, rows, None)
    assert read_petsc_vector(stage / "source/JPhys/geoFiles/heart.vec").tolist() == labels.tolist()
    table = np.loadtxt(stage / "source/JPhys/stimFiles/stimulation.acnd", usecols=range(5), ndmin=2)
    assert np.allclose(table, rows)
    assert set(hashes) == {
        "materialFiles/materialIntra.def",
        "settings/IV.aclt",
        "geoFiles/heart.vec",
        "stimFiles/stimulation.acnd",
    }
    assert (stage / "source/cell-fixtures/ohara_endo.bin").read_bytes() == b"x"


def test_fresh_output_is_required(tmp_path):
    (tmp_path / "occupied").mkdir()
    (tmp_path / "occupied/file").write_text("x")
    with pytest.raises(FileExistsError):
        ep.prepare_ep(tmp_path, tmp_path / "occupied")


def test_refinement_sizes_count_the_next_level_exactly():
    inp = two_chambers()
    mesh1 = ep.build_ep_mesh(inp, 1)
    sizes = ep.refinement_sizes(mesh1)
    mesh2 = ep.build_ep_mesh(inp, 2)
    assert sizes["2"]["cells"] == len(mesh2.cells)
    assert sizes["2"]["nodes"] == len(mesh2.points_mm)


def overlapping_sheets(rotation_deg=70.0, overlap=True):
    """Two ventricular sheets that interpenetrate in the original geometry (no shared node) plus a
    small atrial block; in the reference configuration sheet B is rotated about its corner.
    Returns the inputs, the EP mesh and a prepared-style directory writer."""
    nodes_a, cells_a = grid(2, 2, 2)
    nodes_b, cells_b = grid(2, 2, 2, x0=0.3 if overlap else 5.0)
    nodes_b = nodes_b + np.array([0.0, 0.35, 0.45])
    nodes_c, cells_c = grid(1, 1, 1, x0=20.0)
    nodes = np.vstack([nodes_a, nodes_b, nodes_c])
    cells = np.vstack([cells_a, cells_b + len(nodes_a), cells_c + len(nodes_a) + len(nodes_b)])
    labels = np.r_[np.full(len(cells_a) + len(cells_b), 31), np.full(len(cells_c), 32)]
    depth = np.full(len(nodes), 0.5)
    inp = ep.EPInputs(
        nodes_mm=nodes,
        cells=cells,
        labels=labels,
        basis=np.tile(np.eye(3), (len(cells), 1, 1)),
        triangles=np.zeros((0, 3), np.int64),
        surface_ids=np.zeros(0, np.int64),
        fields={"d_lv": depth, "d_rv": depth, "lv_fraction": np.ones(len(nodes))},
    )
    mesh = ep.build_ep_mesh(inp, 1)
    sheet_b = slice(len(nodes_a), len(nodes_a) + len(nodes_b))
    original = nodes * 1e-3
    reference = original.copy()
    angle = np.radians(rotation_deg)
    rotation = np.array(
        [[np.cos(angle), -np.sin(angle), 0], [np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
    )
    reference[sheet_b] = (original[sheet_b] - 1e-3) @ rotation.T + 1e-3
    return inp, mesh, original, reference


def write_prepared(root, inp, mesh, original, reference, initial=None):
    """A run directory (``case/case.npz``) and an EP directory with the production mapping."""
    from cardioforger.coupling.mapping import reverse_point_mapping

    owner, points, weights, mapped = reverse_point_mapping(
        mesh.points_mm.astype(np.float32),
        original,
        inp.cells,
        np.ones(len(inp.cells), bool),
        policy="minimum-extrapolation",
        tolerance=1e-3,
    )
    run, ep_dir = root / "run", root / "ep"
    (run / "case").mkdir(parents=True)
    parameters = np.zeros((len(inp.cells), 12))
    parameters[:, 10] = inp.labels
    np.savez(
        run / "case/case.npz",
        original_nodes=original,
        nodes=reference,
        cells=inp.cells,
        parameters=parameters,
        initial_position=original if initial is None else initial,
    )
    for sub in ("electrical", "feedback", "mapping"):
        (ep_dir / "prepared" / sub).mkdir(parents=True)
    np.save(ep_dir / "prepared/electrical/points.npy", mesh.points_mm.astype(np.float32))
    np.save(ep_dir / "prepared/feedback/cells.npy", mesh.cells.astype(np.int32))
    np.savez(
        ep_dir / "prepared/mapping/mapping.npz",
        reverse_elements=owner,
        reverse_points=points,
        reverse_weights=weights,
        reverse_mapped=mapped,
    )
    (ep_dir / "prepared/mapping/mapping.json").write_text(json.dumps({"mapping_sha256": "stale"}))
    return run, ep_dir


def test_overlapping_sheets_invert_the_reference_and_the_owner_fix_removes_it(tmp_path):
    inp, mesh, original, reference = overlapping_sheets()
    run, ep_dir = write_prepared(tmp_path, inp, mesh, original, reference)
    before = ep_check.launch_validity(run, ep_dir)
    assert before["reference_invalid"] > 0 and before["launch_would_stop"] is True
    assert before["current_invalid"] > 0 and before["volume_reference"]["min_mm3"] < 0
    assert before["volume_original"]["non_positive"] == 0
    mapping = ep_dir / "prepared/mapping"
    audit = ep.own_parent_reverse_owners(mapping, mesh, run / "case/case.npz")
    assert audit["reference_invalid_before"] == before["reference_invalid"]
    assert audit["reference_invalid_after"] == 0 and audit["reassigned"] > 0
    after = ep_check.launch_validity(run, ep_dir)
    assert after["reference_invalid"] == 0 and after["current_invalid"] == 0
    assert after["launch_would_stop"] is False and after["reasons"] == []
    import hashlib

    recorded = json.loads((mapping / "mapping.json").read_text())
    assert (
        recorded["mapping_sha256"]
        == hashlib.sha256((mapping / "mapping.npz").read_bytes()).hexdigest()
    )
    assert recorded["reverse_owner_reassigned_to_own_parent"]["reassigned"] == audit["reassigned"]
    # reassigned nodes still sit inside their new owner's cell (signed weights sum to one)
    with np.load(mapping / "mapping.npz") as stored:
        np.testing.assert_allclose(stored["reverse_weights"].sum(1), 1.0, atol=1e-9)


def test_a_conforming_mesh_keeps_the_production_mapping_byte_for_byte(tmp_path):
    inp, mesh, original, reference = overlapping_sheets(rotation_deg=0.0, overlap=False)
    run, ep_dir = write_prepared(tmp_path, inp, mesh, original, reference)
    mapping = ep_dir / "prepared/mapping"
    stored = (mapping / "mapping.npz").read_bytes()
    audit = ep.own_parent_reverse_owners(mapping, mesh, run / "case/case.npz")
    assert audit["reassigned"] == 0 and audit["reference_invalid_before"] == 0
    assert (mapping / "mapping.npz").read_bytes() == stored
    assert json.loads((mapping / "mapping.json").read_text()) == {"mapping_sha256": "stale"}


def test_launch_validity_reports_counts_below_the_limit_and_stops_above_it(tmp_path):
    inp, mesh, original, reference = overlapping_sheets(rotation_deg=0.0, overlap=False)
    # a start state mirrored in x inverts every cell against a valid reference
    mirrored = original * np.array([-1.0, 1.0, 1.0])
    run, ep_dir = write_prepared(tmp_path, inp, mesh, original, reference, initial=mirrored)
    everything = len(mesh.cells)
    tolerated = ep_check.launch_validity(run, ep_dir, limit=everything)
    assert tolerated["reference_invalid"] == 0 and tolerated["current_invalid"] == everything
    assert tolerated["launch_would_stop"] is False  # between 1 and the limit: reported, tolerated
    refused = ep_check.launch_validity(run, ep_dir, limit=everything - 1)
    assert refused["launch_would_stop"] is True and "exceed the limit" in refused["reasons"][0]
    assert refused["volume_initial"]["non_positive"] == everything


# ----------------------------------------------------------------- the SVC-RA junction anchor

ATRIUM_RADIUS, TUBE_RADIUS, WALL_MM = 12.0, 4.0, 2.2


def _lumen_distance(points):
    """Signed distance to the lumen: a sphere (the atrium) with a tube (the vein) along +z."""
    sphere = np.linalg.norm(points, axis=1) - ATRIUM_RADIUS
    radial = np.linalg.norm(points[:, :2], axis=1) - TUBE_RADIUS
    tube = np.where(points[:, 2] > 0, radial, np.linalg.norm(points, axis=1))
    return np.minimum(sphere, tube)


def atrium_with_tube(cap_z, vessel_wall_above=None):
    """EPInputs of a spherical atrium (cells 32) with a vein tube along +z ending in the cell-less
    cap at ``cap_z``; the tube cells above ``vessel_wall_above`` carry the vessel wall 40."""
    lo, hi = -16, int(cap_z)  # whole millimetres, so that the cap lies on grid nodes
    nx = 32
    nodes, cells = grid(nx, nx, hi - lo, step=1.0)
    nodes = nodes - np.array([nx / 2, nx / 2, -lo])
    centroid = nodes[cells].mean(1)
    wall = (_lumen_distance(centroid) > 0) & (_lumen_distance(centroid) <= WALL_MM)
    wall &= centroid[:, 2] < cap_z
    cells = cells[wall]
    labels = np.full(len(cells), 32)
    if vessel_wall_above is not None:
        labels[nodes[cells].mean(1)[:, 2] > vessel_wall_above] = 40
    faces = cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    _, first, count = np.unique(
        np.sort(faces, axis=1), axis=0, return_index=True, return_counts=True
    )
    boundary = faces[first[count == 1]]
    inner = boundary[_lumen_distance(nodes[boundary].mean(1)) < 0.6]
    # the cap: the rim of the lumen at z = cap_z, fanned from its first node
    on_lumen = np.unique(inner)
    rim = on_lumen[np.isclose(nodes[on_lumen][:, 2], cap_z)]
    rim = rim[np.argsort(np.arctan2(nodes[rim][:, 1], nodes[rim][:, 0]))]
    cap = np.column_stack([np.full(len(rim) - 2, rim[0]), rim[1:-1], rim[2:]])
    far = inner[np.argmin(nodes[inner].mean(1)[:, 2])][None]  # any triangle: surface 133 exists
    # a left ventricular cavity point on the -x side fixes the lateral direction (+x)
    lv = np.full((1, 3), np.unique(inner)[np.argmin(nodes[np.unique(inner)][:, 0])])
    triangles = np.vstack([inner, cap, far, lv])
    ids = np.r_[
        np.full(len(inner), ep.RA_CAVITY),
        np.full(len(cap), ep.SVC_CAP),
        ep.LA_CAVITY,
        ep.LV_CAVITY,
    ]
    return ep.EPInputs(
        nodes_mm=nodes,
        cells=cells,
        labels=labels,
        basis=np.tile(np.eye(3), (len(cells), 1, 1)),
        triangles=triangles,
        surface_ids=ids,
        fields={},
    ), rim


def _atrial_mesh(inp):
    ra = inp.cells[inp.labels == ep.RIGHT_ATRIUM_ID]
    points, _, cells, parent = ep.red_refine(inp.nodes_mm, ra, 1)
    return ep.EPMesh(
        points, cells, np.full(len(cells), 32), parent, np.ones(len(points), np.int8), None, None, 1
    )


@pytest.fixture(scope="module")
def junction_cases():
    rules = ep.EPRules(sinus_lumped_volume_mm3=2.0)
    out = {}
    for name, cap_z, extension in (
        ("short", 21.0, None),
        ("long", 36.0, None),
        ("long_vessel_wall", 36.0, 24.0),
    ):
        inp, _ = atrium_with_tube(cap_z, extension)
        mesh = _atrial_mesh(inp)
        site, _, info = ep.sinus_site(inp, mesh, rules)
        out[name] = (inp, mesh, site, info)
    return rules, out


def test_the_junction_anchor_does_not_move_with_the_stub_length(junction_cases):
    _, cases = junction_cases
    sites = {name: np.array(info["site_mm"]) for name, (_, _, _, info) in cases.items()}
    for name, (_, _, _, info) in cases.items():
        assert info["rule"] == "svc_junction", name
    mouths = np.array([info["mouth_centre_mm"][2] for *_, info in cases.values()])
    # the mouth is where the lumen opens into the sphere (z about 11), not at the cap
    assert np.all(np.abs(mouths - 11.0) < 3.0), mouths
    for name in ("long", "long_vessel_wall"):
        assert np.linalg.norm(sites[name] - sites["short"]) < 3.0, (name, sites)
    assert np.allclose(sites["long"], sites["long_vessel_wall"], atol=1e-9)
    # the old cap rule follows the cap: it differs by the stub length
    legacy = {n: np.array(i["cap_rule_site_mm"]) for n, (*_, i) in cases.items()}
    assert legacy["long"][2] - legacy["short"][2] > 10.0


def test_the_junction_site_is_a_conducting_atrial_node_on_the_atrial_side(junction_cases):
    rules, cases = junction_cases
    for name, (inp, mesh, site, info) in cases.items():
        atrial = np.unique(mesh.cells[mesh.material == ep.RIGHT_ATRIUM_ID])
        assert site in atrial, name
        # in the atrial wall at the mouth rim, on the atrial side of the mouth plane
        centre, axis = np.array(info["mouth_centre_mm"]), -np.array(info["mouth_axis"])
        assert (mesh.points_mm[site] - centre) @ axis <= rules.mouth_vein_slack_mm + 1e-9, name
        assert mesh.points_mm[site][2] < 14.0, name
        rows, _ = ep.sinus_stimulus(inp, mesh, rules)
        assert np.isin(rows[:, 0].astype(int), atrial).all()
    # the vessel-wall variant has no EP node above the mouth region at all
    inp, mesh, _, _ = cases["long_vessel_wall"]
    assert mesh.points_mm[np.unique(mesh.cells)][:, 2].max() < 25.0
    assert inp.cells[inp.labels == 40].size


def test_the_lateral_direction_picks_the_rim_side(junction_cases):
    _, cases = junction_cases
    for name, (_, _, _, info) in cases.items():
        assert info["lateral_direction"][0] > 0.9, name
        assert info["site_mm"][0] > 1.0, name  # on the +x side of the mouth axis (x = 0)


def test_a_stub_too_short_to_show_a_tube_uses_the_cap_rule():
    inp, _ = atrium_with_tube(15.0)  # the cap 4 mm above the sphere: no reference stations
    mesh = _atrial_mesh(inp)
    _, _, info = ep.sinus_site(inp, mesh, ep.EPRules(sinus_lumped_volume_mm3=2.0))
    assert info["rule"] == "svc_cap" and "junction_unavailable" in info


def test_a_mesh_without_a_followable_lumen_falls_back_to_the_cap_rule():
    rules = ep.EPRules(sinus_lumped_volume_mm3=1.5)
    inp = two_chambers(with_cap=True)
    _, _, info = ep.sinus_site(inp, ep.build_ep_mesh(inp, 1, rules), rules)
    assert info["rule"] == "svc_cap" and "junction_unavailable" in info


def test_caval_cap_ids_are_svc_181_and_ivc_182():
    from cardioforger.components.ct_mesh import contract, morph_template

    assert (ep.SVC_CAP, ep.IVC_CAP) == (181, 182)
    assert contract.VEIN_CAPS_RIGHT == (181, 182)
    assert morph_template.CAPS_RA == {"SVC": 181, "IVC": 182}


def test_the_cap_rule_axis_runs_from_the_ivc_cap_to_the_svc_cap():
    inp, _ = atrium_with_tube(20.0)
    cap = ep.ra_cap(inp, ep.SVC_CAP)
    assert cap is not None and np.isclose(cap["centroid_mm"][2], 20.0)
    ra_centroid = inp.nodes_mm[ep._surface_nodes(inp, ep.RA_CAVITY)].mean(0)
    target, origin = ep._cap_rule_target(inp, cap, ra_centroid, ep.EPRules())
    assert origin == "RA cavity centroid"  # no IVC cap in this mesh
    assert target[2] > cap["centroid_mm"][2]  # beyond the SVC cap, away from the atrium


# ----------------------------------------------------------------------------- weak tips

MATERIAL_DEF = """[Ventricle_myo 100 100]
Kappa 0 0.28
AnisotropyX 1.0
AnisotropyY 0.65
AnisotropyZ 0.35
[Atria_myo 200 200]
Kappa 0 0.1823
AnisotropyX 3.75
[Ventricle_endo 101 101]
Kappa 0 0.84
AnisotropyX 1.0
AnisotropyY 0.65
AnisotropyZ 0.35
[Ventrikel_endo 1 000]
#101
[Ventrikel_rechts 2 000]
#100
[Ventrikel_links 3 000]
#100
[right_atrium 32 000]
#200
[left_atrium 33 000]
#200
"""


@pytest.fixture(scope="module")
def material_file(tmp_path_factory):
    path = tmp_path_factory.mktemp("materials") / "source/JPhys/materialFiles/materialIntra.def"
    path.parent.mkdir(parents=True)
    path.write_text(MATERIAL_DEF)
    return path


@pytest.fixture(autouse=True)
def default_material_file(material_file, monkeypatch):
    """The default material file is in a data package that a fresh checkout has not unpacked."""
    monkeypatch.setattr(ep, "DEFAULT_SOURCE", material_file.parents[3])


def with_flat_tip(inp, apex_offset=(1.26, 1.26, 0.04)):
    """``inp`` plus a flat tetrahedron (label 31) hanging on a boundary face of the slab's top
    plane by one face: its apex lies beyond the opposite side, 0.04 above the plane, so its
    stiffness row has positive off-diagonal entries above the diagonal."""
    top = inp.nodes_mm[:, 2].max()
    base, origin, u, v = None, None, None, None
    for cell in inp.cells[inp.labels == 31]:
        face = [n for n in cell if np.isclose(inp.nodes_mm[n, 2], top)]
        if len(face) != 3:
            continue
        for k in range(3):
            p, q, r = (inp.nodes_mm[face[(k + i) % 3]] for i in range(3))
            if np.isclose(np.linalg.norm(q - p), 1.0) and np.isclose(np.linalg.norm(r - p), 1.0):
                base, origin, u, v = np.array(face), p, q - p, r - p
                break
        if base is not None:
            break
    assert base is not None, "no right-angled top face in the test slab"
    apex = origin + apex_offset[0] * u + apex_offset[1] * v + np.array([0, 0, apex_offset[2]])
    nodes = np.vstack([inp.nodes_mm, apex])
    new = np.array([[base[0], base[1], base[2], len(inp.nodes_mm)]])
    if np.linalg.det(nodes[new[0, 1:]] - nodes[new[0, 0]]) < 0:
        new = new[:, [0, 2, 1, 3]]
    extend = lambda a: np.concatenate([a, a[-1:]])  # noqa: E731
    fields = {name: extend(values) for name, values in inp.fields.items()}
    return ep.EPInputs(
        nodes_mm=nodes,
        cells=np.vstack([inp.cells, new]),
        labels=np.r_[inp.labels, 31],
        basis=np.concatenate([inp.basis, np.eye(3)[None]]),
        triangles=inp.triangles,
        surface_ids=inp.surface_ids,
        fields=fields,
    )


def test_a_regular_mesh_loses_no_cell_to_the_weak_tip_rule(material_file):
    inp = two_chambers()
    plain = ep.build_ep_mesh(inp, 1, prune=False, material_file=material_file)
    pruned = ep.build_ep_mesh(inp, 1, material_file=material_file)
    assert np.array_equal(plain.cells, pruned.cells)
    assert all(a["removed_cells"] == 0 for a in pruned.pruning.values())


def test_a_flat_tip_loses_its_corner_cell_and_nothing_else(material_file):
    inp = with_flat_tip(two_chambers())
    plain = ep.build_ep_mesh(inp, 1, prune=False, material_file=material_file)
    pruned = ep.build_ep_mesh(inp, 1, material_file=material_file)
    used = np.unique(inp.cells[np.isin(inp.labels, ep.VENTRICULAR_PARENTS)])
    apex = int(np.flatnonzero(used == len(inp.nodes_mm) - 1)[0])  # EP numbers the family's nodes
    valence = np.bincount(plain.cells.ravel(), minlength=len(plain.points_mm))
    assert valence[apex] == 1  # the apex is a corner of one child only
    from cardioforger.coupling.feedback import read_conductivity

    conductivity = read_conductivity(material_file)
    before = ep.stiffness_row_ratios(
        plain.points_mm, plain.cells, plain.frames, plain.material, conductivity, [apex]
    )[0]
    assert before > ep.EPRules().tip_ratio_floor
    removed = pruned.pruning["ventricle"]
    assert removed["removed_cells"] == 1 and removed["nodes_before"] - removed["nodes_after"] == 1
    assert len(pruned.cells) == len(plain.cells) - 1
    assert len(pruned.points_mm) == len(plain.points_mm) - 1
    # no node is shared between the families and every remaining cell keeps its own parent and id
    assert (ep._signed_volumes(pruned.points_mm, pruned.cells) > 0).all()
    assert np.bincount(pruned.cells.ravel()).min() >= 1
    survivors = np.flatnonzero(valence[plain.cells].min(1) > 1)
    assert np.array_equal(pruned.parent, plain.parent[survivors])
    assert np.array_equal(pruned.material, plain.material[survivors])
    shared = np.intersect1d(
        np.unique(pruned.cells[np.isin(pruned.material, ep.VENTRICULAR_IDS)]),
        np.unique(pruned.cells[~np.isin(pruned.material, ep.VENTRICULAR_IDS)]),
    )
    assert not len(shared)


def test_the_parent_centroid_query_point_still_lies_in_an_ep_cell(material_file):
    """The forward mapping queries the centroid of every mechanics cell; the cells that carry it
    (the central children) are never tips."""
    inp = with_flat_tip(two_chambers())
    pruned = ep.build_ep_mesh(inp, 1, material_file=material_file)
    vent = np.flatnonzero(np.isin(inp.labels, ep.VENTRICULAR_PARENTS))
    for parent in vent[-3:]:  # the last ones include the flat tetrahedron
        centroid = inp.nodes_mm[inp.cells[parent]].mean(0)
        own = np.flatnonzero(pruned.parent == parent)
        assert ep._contains_point(
            pruned.points_mm, pruned.cells[own], np.tile(centroid, (len(own), 1))
        ).any()


def test_a_removal_that_would_split_the_mesh_is_not_made():
    """Two blocks joined by a single flat tetrahedron whose apex belongs to nobody else."""
    nodes = np.array(
        [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [3, 0, 0], [4, 0, 0], [3, 1, 0], [3, 0, 1.0]]
    )
    cells = np.array([[0, 1, 2, 3], [4, 5, 6, 7]])
    # a bridge tetrahedron between the faces' nodes 1 and 4 with a hanging node 8 would be a tip;
    # the guard is the component test itself
    label = ep._node_components(cells, len(nodes))
    assert len(np.unique(label)) == 2
    bridged = np.vstack([cells, [[1, 4, 2, 6]]])
    assert len(np.unique(ep._node_components(bridged, len(nodes)))) == 1
    assert (ep._node_components(cells[:1], len(nodes))[4:] == -1).all()


# ------------------------------------------------------------------- His-Purkinje surface walks


def slit_surface(width_mm):
    """Two parallel plates 10 x 10 mm, ``width_mm`` apart, the normals pointing away from the gap
    between them (out of the cavity), and a distant lone plate with its normal up."""
    nodes, triangles = [], []

    def plate(z, up, x0=0.0):
        base = len(nodes)
        nodes.extend([x0 + x, y, z] for y in (0.0, 5.0, 10.0) for x in (0.0, 5.0, 10.0))
        for i in range(2):
            for j in range(2):
                a = base + 3 * j + i
                quad = [a, a + 1, a + 4, a + 3]
                tri = [[quad[0], quad[1], quad[2]], [quad[0], quad[2], quad[3]]]
                triangles.extend(t if up else t[::-1] for t in tri)

    plate(0.0, up=False)  # cavity above it: the outward normal points down
    plate(width_mm, up=True)  # cavity below it: the outward normal points up
    plate(50.0, up=True, x0=100.0)
    return np.array(nodes), np.array(triangles)


def test_thin_recess_triangles_are_those_facing_a_wall_across_less_than_the_gap():
    nodes, triangles = slit_surface(2.5)
    corners = nodes[triangles]
    normal = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    assert (normal[:8, 2] < 0).all() and (normal[8:16, 2] > 0).all()
    narrow = ep.thin_recess_triangles(nodes, triangles, 3.0)
    assert narrow[:16].all() and not narrow[16:].any()
    assert not ep.thin_recess_triangles(nodes, triangles, 2.0).any()  # the slit is wider
    wide, wide_triangles = slit_surface(20.0)
    assert not ep.thin_recess_triangles(wide, wide_triangles, 5.0).any()


def _walk_case(tmp_path, width_mm=2.5):
    nodes, triangles = slit_surface(width_mm)
    path = tmp_path / "case.npz"
    np.savez(
        path,
        original_nodes=nodes / 1000.0,
        triangles=triangles,
        surface_ids=np.full(len(triangles), 130),
        cells=np.zeros((1, 4), np.int64),
    )
    return path


def test_the_walkable_case_drops_only_the_recess_triangles_of_the_named_chamber(tmp_path):
    case = _walk_case(tmp_path)
    audit = ep.write_walkable_case(case, tmp_path / "out/case.npz", {"RV": 3.0})
    assert audit["RV"]["dropped"] == 16 and audit["RV"]["triangles"] == 24
    with np.load(tmp_path / "out/case.npz") as copy, np.load(case) as original:
        assert len(copy["triangles"]) == 8 and len(copy["surface_ids"]) == 8
        assert np.array_equal(copy["original_nodes"], original["original_nodes"])
        assert np.array_equal(copy["cells"], original["cells"])
    with np.load(case) as untouched:
        assert len(untouched["triangles"]) == 24  # the source is not rewritten


def test_a_failed_surface_walk_is_retried_on_a_surface_without_the_recess(tmp_path):
    case = _walk_case(tmp_path, width_mm=3.5)
    calls = []

    def prepare(electrical, handed, config, output):
        calls.append(str(handed))
        with np.load(handed) as data:
            if len(data["triangles"]) == 24:
                raise ValueError("Surface walk on the RV did not reach its target")
            if len(data["triangles"]) == 8:
                return
        raise AssertionError("unexpected surface")

    rules = ep.EPRules()
    attempts = ep.prepare_conduction_walkable(
        prepare, tmp_path, case, "config", tmp_path / "conduction", tmp_path / "stage", rules
    )
    # 3.0 mm does not release a 3.5 mm slit (the fake keeps failing on 24 triangles only when the
    # recess is untouched), 4.0 mm does
    assert len(calls) >= 2 and calls[0] == str(case)
    assert attempts[0]["next"]["RV"]["gap_mm"] == 3.0
    assert "stage/conduction-case/case.npz" in calls[-1]


def test_other_errors_and_an_exhausted_ladder_are_not_swallowed(tmp_path):
    case = _walk_case(tmp_path)

    def other(*args):
        raise ValueError("No LV septal endocardium")

    with pytest.raises(ValueError, match="septal"):
        ep.prepare_conduction_walkable(
            other, tmp_path, case, "c", tmp_path / "o", tmp_path / "s", ep.EPRules()
        )

    def always(*args):
        raise ValueError("Surface walk on the LV did not reach its target")

    with pytest.raises(ValueError, match="LV did not reach"):
        ep.prepare_conduction_walkable(
            always, tmp_path, case, "c", tmp_path / "o", tmp_path / "s", ep.EPRules()
        )


def _prepared_operator(tmp_path, mesh, material_file):
    """Files the operator audit reads: points, feedback cells and the stiffness of the mesh."""
    from scipy import sparse

    from cardioforger.coupling.feedback import read_conductivity
    from cardioforger.electrical.coarse_prepare import assemble_operators

    main, feedback = tmp_path / "prepared/electrical-main", tmp_path / "prepared/feedback"
    main.mkdir(parents=True)
    feedback.mkdir(parents=True)
    _, stiffness = assemble_operators(
        mesh.points_mm,
        mesh.cells,
        mesh.frames,
        mesh.material.astype(np.int64),
        read_conductivity(material_file),
    )
    sparse.save_npz(main / "stiffness.npz", stiffness)
    np.save(main / "points.npy", mesh.points_mm)
    np.save(feedback / "cells.npy", mesh.cells)
    return tmp_path


def test_operator_audit_names_the_flat_tip_as_the_worst_row(tmp_path, material_file):
    inp = with_flat_tip(two_chambers())
    mesh = ep.build_ep_mesh(inp, 1, prune=False, material_file=material_file)
    audit = ep_check.operator_audit(_prepared_operator(tmp_path, mesh, material_file))
    assert audit["informational"] is True
    assert audit["nodes_in_one_cell"] >= 1 and audit["nodes_ratio_above_floor"] >= 1
    worst = audit["worst_rows"][0]
    assert worst["ratio"] > 1.0 and worst["cells_at_node"] == 1
    assert worst["cell_dihedral_deg"][1] > 150  # the flat cell has an obtuse dihedral angle
    # the pruned mesh has no row above the floor that belongs to a weak tip
    pruned = ep.build_ep_mesh(inp, 1, material_file=material_file)
    after = ep_check.operator_audit(_prepared_operator(tmp_path / "p", pruned, material_file))
    assert after["nodes_in_one_cell"] == audit["nodes_in_one_cell"] - 1
    assert after["worst_rows"][0]["ratio"] < worst["ratio"]
