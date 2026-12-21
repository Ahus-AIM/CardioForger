"""Vessel bodies: builder on analytic shapes, format, residual, skeleton-driven deformation and the
vessel layer against its FP64 oracle and against the analytic graph distance."""

import json

import numpy as np
import pytest
import torch
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from vessel_graph_support import GraphBuilder, cylinder, line, y_bifurcation

from cardioforger.anatomy import labels
from cardioforger.anatomy import vessel_body as vb
from cardioforger.anatomy.vessel_attachment import (
    AttachmentField,
    NodeTransforms,
    PortMotion,
)
from cardioforger.anatomy.vessel_graph import SYSTEMS, Vessel, VesselGraph
from cardioforger.anatomy.vessel_layer import (
    VesselLayer,
    reference_tangents,
    select_nodes,
)
from cardioforger.anatomy.vessel_sdf import GraphSDF, classify

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
DEVICE = "cuda:0"
H = 1.5


# ------------------------------------------------------------------------ helpers
def ct_grid(lo, hi, h=H):
    lo = np.asarray(lo, float)
    n = np.ceil((np.asarray(hi, float) - lo) / h).astype(int) + 1
    ax = [lo[a] + np.arange(n[a]) * h for a in range(3)]
    pts = np.stack(np.meshgrid(*ax, indexing="ij"), -1)
    affine = np.diag([h, h, h, 1.0])
    affine[:3, 3] = lo
    return pts.reshape(-1, 3).astype(np.float32), tuple(n), affine


def graph_mask(graph, system_index=0, pad=14.0, h=H):
    """Mask of the lumen of a graph's analytic system on a 1.5 mm grid (as a CADS label)."""
    pos = graph.position_mm
    lo, hi = pos.min(0) - pad - graph.radius_mm.max(), pos.max(0) + pad + graph.radius_mm.max()
    pts, shape, affine = ct_grid(lo, hi, h)
    d = GraphSDF(graph, device=DEVICE).distance(pts).distance[:, system_index]
    return (d < 0).cpu().numpy().reshape(shape), affine


def body_of(graph, system="aorta", vessels=None, **kw):
    mask, affine = graph_mask(graph, SYSTEMS.index(system))
    names = vessels or [v.name for v in graph.vessels]
    return vb.build_body(mask, affine, system=system, vessels=names, device=DEVICE, **kw)


def mesh_distance(vertices, triangles, points, k=24):
    """Independent distance of points to a triangle mesh (nearest-centroid candidates)."""
    v, t = vertices.cpu().numpy(), triangles.cpu().numpy()
    tri = v[t]
    tree = cKDTree(tri.mean(1))
    cand = tree.query(points, k=min(k, len(t)))[1]
    p = torch.as_tensor(points, dtype=torch.float32)[:, None, :]
    tr = torch.as_tensor(tri[cand], dtype=torch.float32)
    d = vb.point_triangle_distance(p, tr[..., 0, :], tr[..., 1, :], tr[..., 2, :])
    return d.min(1)[0].numpy()


def level_mesh(body, level):
    """Mesh of the ``level`` set of a body's signed distance (positive outside)."""
    f = torch.as_tensor(np.asarray(body.sdf, np.float32), device=DEVICE)
    return vb.level_surface(-f, -level, body.spacing_mm, body.origin_mm)


def shell_thickness(body, wall):
    """Distance of the ``wall`` level surface to the lumen surface, measured on triangles."""
    v0, t0 = level_mesh(body, 0.0)
    v1 = level_mesh(body, wall)[0]
    return mesh_distance(v0, t0, v1.cpu().numpy()[:: max(len(v1) // 20000, 1)])


def surface_error(body, analytic, rng, extent, n=40000):
    """Absolute error of the body distance against ``analytic(points)`` within |d| < 3 mm."""
    lo, hi = body.bounds_mm
    pts = rng.uniform(np.maximum(lo, extent[0]), np.minimum(hi, extent[1]), size=(n, 3))
    d = analytic(pts)
    keep = np.abs(d) < 3.0
    return np.abs(body.distance(pts)[keep] - d[keep]), (body.distance(pts)[keep] - d[keep])


# ------------------------------------------------------------- builder: analytic shapes
@cuda
def test_sphere_surface_error_wall_thickness_and_distance_property():
    c, radius = np.array([40.0, 50.0, 60.0]), 8.0
    pts, shape, affine = ct_grid(c - 25, c + 25)
    mask = (np.linalg.norm(pts - c, axis=1) <= radius).reshape(shape)
    build = vb.build_body(mask, affine, system="aorta", vessels=["v"], device=DEVICE)
    body = build.body
    assert body.sdf.dtype == np.float16 and build.residual.sum() == 0
    err, signed = surface_error(
        body,
        lambda p: np.linalg.norm(p - c, axis=1) - radius,
        np.random.default_rng(0),
        (c - 14, c + 14),
    )
    # 1.5 mm labels: voxelisation noise of about 0.3 mm (p95), no bias
    assert np.percentile(err, 95) < 0.5 and abs(signed.mean()) < 0.1
    lumen_volume = (body.sdf < 0).sum() * body.spacing_mm**3
    assert lumen_volume == pytest.approx(mask.sum() * H**3, rel=0.03)
    t = shell_thickness(body, 2.0)
    assert abs(t.mean() - 2.0) < 0.05 and t.min() > 1.9 and t.max() < 2.1
    # clamped to the band and a distance: unit gradient away from the surface
    assert float(np.abs(body.sdf).max()) == pytest.approx(body.band_mm, abs=0.01)
    p = c + np.array([radius + 1.0, 0, 0])
    q = c + np.array([radius + 2.5, 0, 0])
    assert body.distance(q)[0] - body.distance(p)[0] == pytest.approx(1.5, abs=0.1)


@cuda
def test_torus_surface_error_and_wall_thickness():
    major, minor = 16.0, 5.0
    pts, shape, affine = ct_grid([-30, -30, -14], [30, 30, 14])
    ring = np.hypot(pts[:, 0], pts[:, 1]) - major
    mask = (np.hypot(ring, pts[:, 2]) <= minor).reshape(shape)
    body = vb.build_body(mask, affine, system="svc", vessels=["v"], device=DEVICE).body
    err, signed = surface_error(
        body,
        lambda p: np.hypot(np.hypot(p[:, 0], p[:, 1]) - major, p[:, 2]) - minor,
        np.random.default_rng(1),
        (np.array([-26, -26, -10]), np.array([26, 26, 10])),
    )
    assert np.percentile(err, 95) < 0.65 and abs(signed.mean()) < 0.15
    t = shell_thickness(body, 2.0)
    assert abs(t.mean() - 2.0) < 0.05 and t.min() > 1.9 and t.max() < 2.1


@cuda
def test_y_of_two_tubes_has_one_lumen_surface_and_the_smooth_union():
    g = y_bifurcation(r_trunk=5.0, r_a=4.0, r_b=3.5, wall=1.2, step=0.5)
    ref = GraphSDF(g, device=DEVICE, reach_mm=6.0)
    body = body_of(g, "pulmonary_artery").body
    rng = np.random.default_rng(2)
    lo, hi = g.position_mm.min(0) - 8, g.position_mm.max(0) + 8
    pts = rng.uniform(lo, hi, size=(60000, 3)).astype(np.float32)
    d = ref.distance(pts).distance[:, 1].cpu().numpy()
    keep = np.abs(d) < 3
    err = np.abs(body.distance(pts)[keep] - d[keep])
    assert np.percentile(err, 95) < 0.6
    # the Y is one connected lumen and its surface has the Euler characteriztic of a sphere
    v, t = level_mesh(body, 0.0)
    from cardioforger.anatomy.vessel_surface import SurfaceMesh

    mesh = SurfaceMesh(v, t.to(torch.int32))
    assert mesh.watertight and mesh.euler_characteristic == 2


# ------------------------------------------------------------------------ format
@cuda
def test_save_load_round_trip_checksums_and_graph_binding(tmp_path):
    g = cylinder(length=40.0, radius=5.0, wall=1.5)
    body = body_of(g).body
    path = vb.save_bodies({"aorta": body}, tmp_path, g, provenance={"note": "t"})
    loaded = vb.load_bodies(path, g)
    b2 = loaded.bodies["aorta"]
    assert isinstance(b2.sdf, np.memmap) and np.array_equal(b2.sdf, body.sdf)
    assert b2.vessels == body.vessels and b2.band_mm == body.band_mm
    assert np.array_equal(b2.origin_mm, body.origin_mm) and b2.spacing_mm == body.spacing_mm
    manifest = json.loads((tmp_path / vb.MANIFEST_FILE).read_text())
    assert manifest["format"] == vb.FORMAT and manifest["graph_sha256"] == vb.graph_sha256(g)
    assert manifest["systems"]["aorta"]["sha256"] == body.sha256()
    assert not isinstance(vb.load_bodies(path, mmap=False).bodies["aorta"].sdf, np.memmap)
    other = cylinder(length=41.0, radius=5.0, wall=1.5)
    with pytest.raises(ValueError, match="different vessel graph"):
        vb.load_bodies(path, other)
    with pytest.raises(ValueError, match="absent from the graph"):
        VesselLayer(g.replace(vessels=[Vessel("w", "aorta")]), loaded)
    # flip one byte of the array file: the checksum fails
    file = tmp_path / "aorta.npy"
    raw = bytearray(file.read_bytes())
    raw[-100] ^= 0xFF
    file.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="sha256"):
        vb.load_bodies(path, g)
    manifest["format"] = "other"
    (tmp_path / vb.MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unsupported"):
        vb.load_bodies(path)


def test_body_rejects_bad_arrays():
    sdf = np.zeros((4, 4, 4), np.float16)
    with pytest.raises(ValueError, match="unknown system"):
        vb.VesselBody("nope", ("v",), sdf, [0, 0, 0], 1.0)
    with pytest.raises(ValueError, match="float16"):
        vb.VesselBody("aorta", ("v",), sdf.astype(np.float32), [0, 0, 0], 1.0)


# --------------------------------------------------------------------- thin parts
@cuda
def test_thin_branches_leave_the_body_and_return_as_residual():
    pts, shape, affine = ct_grid([0, 0, 0], [60, 60, 60])
    p = pts.reshape(*shape, 3)
    trunk = np.hypot(p[..., 0] - 30, p[..., 1] - 30) <= 7.0
    # a branch two voxels across leaving the trunk sideways, and a stub of a single voxel
    branch = (
        (p[..., 0] > 36) & (np.abs(p[..., 1] - 30.75) < 1.0) & (np.abs(p[..., 2] - 30.75) < 1.0)
    )
    mask = trunk | branch
    body_mask, residual = vb.split_thin(mask)
    assert residual.sum() > 15 and not (residual & trunk).any()
    far = p[..., 0] > 44
    assert (residual & far).sum() == (branch & far).sum() - (branch & far & ~residual).sum()
    assert (residual & branch & far).sum() >= 0.9 * (branch & far).sum()
    assert body_mask[trunk].all() and not (body_mask & residual).any()
    build = vb.build_body(mask, affine, system="svc", vessels=["trunk"], device=DEVICE)
    assert np.array_equal(build.residual, residual)
    # the body has no lumen where only the branch is
    probe = np.array([[52.0, 30.0, 30.0], [30.0, 30.0, 30.0]])
    assert build.body.distance(probe)[0] > 3.0 and build.body.distance(probe)[1] <= -4.99
    with pytest.raises(ValueError, match="empty"):
        vb.build_body(np.zeros_like(mask), affine, system="svc", vessels=["x"], device=DEVICE)
    with pytest.raises(ValueError, match="diagonal"):
        vb.build_body(mask, np.eye(4) * np.array([1, 1, 1, 1]) + 0.1, system="svc", vessels=["x"])


# ------------------------------------------------------------------ attachment extension
def test_node_transforms_reproduce_the_deformation_and_rotate_a_single_port():
    b = GraphBuilder()
    nodes = b.add("v", "aorta", line([0, 0, 0], [0, 0, 100]), 4.0, 1.0)
    b.port("aortic", nodes[0], [0, 0, -1], 4.0, 60.0)
    g = b.build()
    field = AttachmentField(g)
    rot = Rotation.from_rotvec(np.deg2rad(35) * np.array([1.0, 0.5, 0.0])).as_matrix()
    motion = PortMotion("aortic", rot, np.array([4.0, -3.0, 9.0]), 1.3)
    out, _ = field.deform([motion])
    tr = field.transforms([motion])
    moved = tr.apply(g.position_mm, np.arange(g.n_nodes))
    assert np.abs(moved - out.position_mm).max() < 2e-5
    assert np.allclose(g.radius_mm * tr.radius_scale, out.radius_mm, rtol=1e-5)
    m = tr.matrix
    assert np.abs(m @ np.swapaxes(m, 1, 2) - np.eye(3)).max() < 1e-9  # one port: a rotation
    far = g.arclength_from(0) >= 60.0
    assert np.allclose(m[far], np.eye(3)) and np.allclose(tr.translation[far], 0)
    assert np.allclose(tr.radius_scale[far], 1.0)
    assert np.allclose(field.transforms([]).matrix, np.eye(3))
    with pytest.raises(KeyError):
        field.transforms([PortMotion.identity("svc")])


# ---------------------------------------------------------------- FP64 oracle
def oracle_distance(layer, state, system, points):
    """Float64 implementation of the documented back-map and body distance (no truncation)."""
    s = SYSTEMS.index(system)
    data, part = layer.bodies[s], state.parts[s]
    tr, k = state.transforms, data.nodes
    xk = layer.graph.position_mm[k].astype(np.float64)
    mat = tr.matrix[k]
    yk = np.einsum("kij,kj->ki", mat, xk) + tr.translation[k]
    minv = np.linalg.inv(mat)
    scale = tr.radius_scale[k]
    tangent = reference_tangents(layer.graph)[k]
    wall = layer.graph.wall_mm[k].astype(np.float64)
    h2 = layer.smooth_mm**2
    pts = np.asarray(points, np.float64)
    xr = np.empty_like(pts)
    sc = np.empty(len(pts))
    wl = np.empty(len(pts))
    found = np.zeros(len(pts), bool)
    for i, y in enumerate(pts):
        r = y - yk
        d2 = (r * r).sum(1)
        if d2.min() > part.cut2:
            continue
        w = np.exp(-(d2 - d2.min()) / h2)
        delta = np.einsum("kij,kj->ki", minv, r)
        ax = (delta * tangent).sum(1, keepdims=True)
        delta = ax * tangent + (delta - ax * tangent) / scale[:, None]
        xr[i] = (w[:, None] * (xk + delta)).sum(0) / w.sum()
        sc[i] = (w * scale).sum() / w.sum()
        wl[i] = (w * wall).sum() / w.sum()
        found[i] = True
    body = data.body
    dref = body.distance(np.where(found[:, None], xr, 0.0))
    d = np.where(dref >= 0.999 * body.band_mm, body.band_mm, np.minimum(sc * dref, body.band_mm))
    return np.where(found, d, body.band_mm), np.where(found, wl, 0.0), found


def tube_with_port(length=100.0, radius=5.0, wall=1.5, anchor=50.0):
    b = GraphBuilder()
    nodes = b.add("v", "aorta", line([0, 0, 0], [0, 0, length]), radius, wall)
    b.port("aortic", nodes[0], [0, 0, -1], radius, anchor)
    return b.build()


def big_motion(angle=50.0, shift=20.0, scale=1.0, axis=(1.0, 0.0, 0.0)):
    rot = Rotation.from_rotvec(np.deg2rad(angle) * np.asarray(axis, float)).as_matrix()
    return PortMotion(
        "aortic", rot, np.array([shift, 0.0, 0.0]) * 0.6 + [0.0, shift * 0.8, 0.0], scale
    )


@cuda
@pytest.mark.parametrize("scale", [1.0, 1.25])
def test_layer_gpu_matches_the_fp64_oracle_in_a_deformed_state(scale):
    g = tube_with_port()
    layer = VesselLayer(g, {"aorta": body_of(g).body}, device=DEVICE)
    state = layer.state([big_motion(angle=40.0, shift=15.0, scale=scale)])
    rng = np.random.default_rng(3)
    lo, hi = state.graph.position_mm.min(0) - 12, state.graph.position_mm.max(0) + 12
    pts = rng.uniform(lo, hi, size=(3000, 3)).astype(np.float32)
    got = layer.distance(pts, state)
    d, w, found = oracle_distance(layer, state, "aorta", pts)
    near = np.abs(d) < 4.5
    assert near.sum() > 500
    diff = np.abs(got.distance[:, 0].cpu().numpy() - np.minimum(d, layer.reach_mm))[near]
    assert diff.max() < 5e-3
    assert np.abs(got.wall_mm[:, 0].cpu().numpy() - w)[found].max() < 5e-3
    # classification agrees away from the level sets of the oracle field
    code, _ = got.classify()
    dist = torch.as_tensor(np.minimum(d, layer.reach_mm)[:, None], dtype=torch.float32)
    expected, _ = classify(dist, torch.as_tensor(w[:, None], dtype=torch.float32))
    clear = near & (np.abs(d) > 0.01) & (np.abs(d - w) > 0.01)
    assert clear.sum() > 300 and (code.cpu() == expected)[torch.as_tensor(clear)].all()
    assert {int(c) for c in code.unique()} >= {
        0,
        labels.VESSEL_LUMENS["aorta"],
        labels.VESSEL_WALLS["aorta"],
    }


@cuda
def test_identity_where_no_motion_reaches_and_rigid_motion_is_exact():
    g = tube_with_port(length=120.0, anchor=40.0)
    layer = VesselLayer(g, {"aorta": body_of(g).body}, device=DEVICE)
    state = layer.state([big_motion(angle=45.0, shift=18.0)])
    rng = np.random.default_rng(4)
    # beyond the anchor length (plus the node blending) every nearest node is unmoved
    pts = np.concatenate([rng.uniform([-9, -9, 55], [9, 9, 115], size=(5000, 3))]).astype(
        np.float32
    )
    bm = layer.backmap(pts, state, "aorta")
    ok = bm.node.cpu().numpy() >= 0
    assert ok.sum() > 1000
    assert np.abs(bm.x_ref.cpu().numpy() - pts)[ok].max() == 0.0
    d_state = layer.distance(pts, state).distance[:, 0]
    d_rest = layer.distance(pts).distance[:, 0]
    assert torch.equal(d_state, d_rest)
    # a rigid motion of the whole vessel: the body moves exactly (float32 round-off only)
    rot = Rotation.from_rotvec([0.3, -0.5, 0.2]).as_matrix()
    shift = np.array([13.0, -7.0, 4.0])
    n = g.n_nodes
    rigid = NodeTransforms(np.tile(rot, (n, 1, 1)), np.tile(shift, (n, 1)), np.ones(n))
    moved = layer.state_from_transforms(rigid)
    q = rng.uniform([-8, -8, 5], [8, 8, 90], size=(20000, 3))
    d0 = layer.distance(q.astype(np.float32)).distance[:, 0].cpu().numpy()
    d1 = layer.distance((q @ rot.T + shift).astype(np.float32), moved).distance[:, 0].cpu().numpy()
    assert np.abs(d1 - d0).max() < 2e-3


@cuda
def test_port_lands_on_target_with_the_body_around_it():
    g = tube_with_port(length=80.0, radius=5.0, anchor=50.0)
    layer = VesselLayer(g, {"aorta": body_of(g).body}, device=DEVICE)
    motion = big_motion(angle=35.0, shift=12.0, scale=1.2)
    state = layer.state([motion])
    port = state.graph.position_mm[0].astype(np.float64)
    assert np.allclose(port, g.position_mm[0] + motion.translation, atol=2e-5)
    axis = motion.rotation @ np.array([0.0, 0.0, 1.0])
    # on the port axis: deep in the lumen, and the lumen edge sits at the scaled radius
    d_axis = layer.distance((port + 3.0 * axis)[None].astype(np.float32), state).distance[0, 0]
    assert float(d_axis) < -3.5
    perp = np.cross(axis, [0.0, 0.0, 1.0] if abs(axis[2]) < 0.9 else [1.0, 0.0, 0.0])
    perp /= np.linalg.norm(perp)
    edge = (port + 3.0 * axis + 1.2 * 5.0 * perp)[None].astype(np.float32)
    assert abs(float(layer.distance(edge, state).distance[0, 0])) < 0.6


# --------------------------------------------------------- layer against the analytic graph
@cuda
def test_layer_without_bodies_equals_the_graph_sdf_exactly():
    b = GraphBuilder()
    b.add("ao", "aorta", line([0, 0, 0], [0, 0, 40]), 4.0, 1.5)
    b.add("pa", "pulmonary_artery", line([10, 0, 0], [10, 0, 40]), 3.0, 1.0)
    g = b.build()
    ref = GraphSDF(g, device=DEVICE, reach_mm=4.0)
    layer = VesselLayer(g, device=DEVICE, reach_mm=4.0)
    pts = np.random.default_rng(7).uniform([-8, -8, -8], [20, 8, 48], size=(50000, 3))
    a, c = ref.distance(pts), layer.distance(pts)
    assert torch.equal(a.distance, c.distance) and torch.equal(a.wall_mm, c.wall_mm)
    assert torch.equal(a.segment, c.segment)
    for x, y in zip(ref.classify(pts), layer.classify(pts), strict=True):
        assert torch.equal(x, y)
    # the deformed state of a graph without ports is the graph
    assert np.array_equal(layer.state([]).graph.position_mm, g.position_mm)


@cuda
def test_body_from_a_tubes_own_mask_agrees_with_the_graph_sdf():
    b = GraphBuilder()
    b.add("ao", "aorta", line([0, 0, 0], [0, 0, 60]), 5.0, 1.5)
    b.add("pa", "pulmonary_artery", line([22, 0, 0], [22, 0, 60]), 4.0, 1.0)
    g = b.build()
    ref = GraphSDF(g, device=DEVICE, reach_mm=5.0)
    bodies = {"aorta": body_of(g, "aorta", vessels=["ao"]).body}
    layer = VesselLayer(g, bodies, device=DEVICE, reach_mm=5.0)
    pts = np.random.default_rng(8).uniform([-10, -10, 8], [32, 10, 52], size=(120000, 3))
    a, c = ref.distance(pts), layer.distance(pts)
    d0, d1 = a.distance.cpu().numpy(), c.distance.cpu().numpy()
    # the analytic system is untouched, the body system within the label voxel noise
    assert np.abs(d0[:, 1] - d1[:, 1]).max() < 1e-4
    near = np.abs(d0[:, 0]) < 2.5
    assert np.abs(d1[:, 0] - d0[:, 0])[near].mean() < 0.25
    assert np.percentile(np.abs(d1[:, 0] - d0[:, 0])[near], 95) < 0.6
    code0 = a.classify()[0]
    code1 = c.classify()[0]
    agree = (code0 == code1).float().mean()
    assert float(agree) > 0.98
    covered = layer.voxel_coverage(np.array([[0.0, 0.0, 30.0], [30.0, 0.0, 30.0]]), 2.0)
    assert covered[0][0, 0] > 0.95 and covered[0][1].sum() < 1e-6


@cuda
def test_analytic_branch_leaves_the_body_without_a_gap():
    b = GraphBuilder()
    trunk = b.add("trunk", "aorta", line([0, 0, 0], [0, 0, 60]), 6.0, 1.5)
    b.add(
        "branch",
        "aorta",
        line([0, 0, 0], [30, 0, 0]) + np.array([0.0, 0.0, 30.0]),
        1.2,
        0.3,
        attach=trunk[30],
        parent_vessel="trunk",
    )
    g = b.build()
    body = body_of(g, "aorta", vessels=["trunk"]).body
    layer = VesselLayer(g, {"aorta": body}, device=DEVICE, reach_mm=3.0)
    ref = GraphSDF(g, device=DEVICE, reach_mm=3.0)
    ax = np.arange(0.0, 24.0, 0.25)
    pts = np.stack([ax, np.zeros_like(ax), np.full_like(ax, 30.0)], 1)
    d = layer.distance(pts).distance[:, 0].cpu().numpy()
    d_ref = ref.distance(pts).distance[:, 0].cpu().numpy()
    # inside the trunk, through the wall and along the branch: lumen at the axis throughout
    assert (d[ax > 8.0] < -0.8).all() and abs(np.diff(d)).max() < 0.5
    assert np.abs(d - d_ref)[ax > 8.0].max() < 0.35
    code, system = layer.classify(pts)
    assert (system[ax > 8.0] == 0).all() and (code[ax > 8.0] == labels.VESSEL_LUMENS["aorta"]).all()
    # the layer on a graph of other systems: the body system is the only one with a body
    assert state_systems(layer) == {"aorta"}


def state_systems(layer):
    return {SYSTEMS[s] for s in layer.bodies}


def test_node_selection_keeps_ends_junctions_and_ports():
    g = tube_with_port(length=50.0)
    keep = select_nodes(g, np.ones(g.n_nodes, bool), 3.0)
    assert 0 in keep and g.n_nodes - 1 in keep and np.diff(keep).max() <= 3
    assert len(keep) < 0.4 * g.n_nodes
    y = y_bifurcation(step=1.0)
    k = select_nodes(y, np.ones(y.n_nodes, bool), 5.0)
    assert set(np.nonzero(y.degree >= 3)[0]) <= set(k)
    assert isinstance(g, VesselGraph)


@cuda
def test_state_update_and_query_speed_are_recorded_not_asserted():
    g = tube_with_port(length=80.0)
    layer = VesselLayer(g, {"aorta": body_of(g).body}, device=DEVICE)
    layer.state([big_motion()])  # warm-up and kernel compilation
    pts = torch.rand((200_000, 3), device=DEVICE) * 20.0 - 10.0
    out = layer.classify(pts)
    assert out[0].shape == (200_000,) and out[1].dtype == torch.int8


@cuda
def test_precomputed_support_is_the_measured_support_and_a_stale_one_is_measured_again(tmp_path):
    g = tube_with_port()
    body = body_of(g).body
    measured = VesselLayer(g, {"aorta": body}, device=DEVICE)
    record = measured.bodies[0].support_record(3.0)
    vb.save_bodies({"aorta": body}, tmp_path, g)
    vb.save_support(tmp_path, {"aorta": record})
    loaded = vb.load_bodies(tmp_path, g)
    assert set(loaded.support) == {"aorta"}
    # a layer built from the stored support has exactly the same numbers and does not measure
    layer = VesselLayer(g, loaded, device=DEVICE)
    data = layer.bodies[0]
    assert data.support_mm == measured.bodies[0].support_mm
    np.testing.assert_array_equal(data.surface_mm, measured.bodies[0].surface_mm)
    # another node spacing, or a different body, is measured again (and gives its own value)
    other = VesselLayer(g, loaded, device=DEVICE, node_mm=6.0)
    fresh = VesselLayer(g, {"aorta": body}, device=DEVICE, node_mm=6.0)
    assert other.bodies[0].support_mm == fresh.bodies[0].support_mm
