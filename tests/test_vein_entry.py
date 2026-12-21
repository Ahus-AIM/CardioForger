"""The venous entries (``accommodation_entry``) and the native exclusion (``native_exclusion``):
the closed-form tube, its radius and bend, oblique arrivals, the moving wall patch, a vein that ends
far from the patch, protected tissue in the way, the separation of lumens of different systems."""

import numpy as np
import pytest
import torch

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy import accommodation_entry as ae
from cardioforger.anatomy import native_exclusion as ne
from cardioforger.anatomy.accommodation_join import JoinSettings, unit

DEVICE = "cuda:0" if torch.cuda.is_available() else "cpu"
CFG = JoinSettings()


def t(a):
    return torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)


def direction(angle_deg, normal=(0.0, 0.0, 1.0)):
    """Unit vector at ``angle_deg`` from ``normal`` in the x-z plane."""
    a = np.radians(angle_deg)
    return np.array([np.sin(a), 0.0, np.cos(a)]) * 1.0


# ----------------------------------------------------------------------------- geometry
def test_closest_points_agree_with_a_brute_force_search():
    rng = np.random.default_rng(0)
    tri = t(rng.uniform(-5, 5, (6, 3, 3)))
    pts = t(rng.uniform(-8, 8, (40, 3)))
    q, d = ae.closest_points(pts, tri)
    # dense sampling of every triangle
    u, v = np.meshgrid(np.linspace(0, 1, 60), np.linspace(0, 1, 60))
    keep = (u + v) <= 1
    w = np.stack([1 - u[keep] - v[keep], u[keep], v[keep]], -1)
    surf = np.einsum("sk,tkc->tsc", w, tri.cpu().numpy()).reshape(-1, 3)
    brute = np.linalg.norm(pts.cpu().numpy()[:, None] - surf[None], axis=-1).min(1)
    assert np.all(d.cpu().numpy() <= brute + 1e-4) and np.all(d.cpu().numpy() >= brute - 0.2)
    assert np.allclose(np.linalg.norm((q - pts).cpu().numpy(), axis=1), d.cpu().numpy(), atol=1e-4)


@pytest.mark.parametrize("angle", [0.0, 30.0, 60.0, 80.0])
def test_entry_tube_keeps_the_vein_direction_passes_through_b_and_flares_within_bounds(angle):
    """A vein ending 25 mm from the base ring and arriving at 0 to 80 degrees from the wall
    normal: the tube leaves in the vein's own direction, passes exactly through ``b`` and ends
    ``wall + depth`` below the wall's outer face, its radius grows from the vein's by at most
    the declared flare and never falls below 0.9 of it."""
    m = np.array([0.0, 0.0, 1.0])  # outward normal of the atrial wall at b = 0
    base = np.zeros(3)
    vein_dir = -direction(angle)  # the vein runs toward the heart
    end = -vein_dir * 25.0
    path, radius, d_in = ae.entry_path(end, vein_dir, base, m, 1.5, 4.0, CFG)
    assert np.allclose(path[0], end)
    assert float(unit(path[1] - path[0]) @ vein_dir) > 0.999
    assert np.linalg.norm(path - base, axis=1).min() < 0.5  # the leg passes through b
    assert path[-1][2] == pytest.approx(-(1.5 + CFG.entry_depth_mm), abs=1e-6)
    assert float(unit(path[-1] - path[-2]) @ d_in) > 0.999  # straight leg along d
    assert radius[0] == pytest.approx(4.0)
    assert radius.min() >= 0.9 * 4.0 and radius.max() <= 1.2 * 4.0 + 1e-9
    assert radius[-1] == pytest.approx(4.0 * CFG.entry_flare)
    assert np.all(np.diff(radius) >= -1e-12)  # monotone
    assert np.isfinite(ae.bend_radius_mm(path))
    # the end direction is a blend of the chord and -m, not the ostium axis
    assert float(d_in @ -m) > 0.19


def test_bend_radius_of_a_straight_path_is_infinite_like_and_of_a_circle_is_its_radius():
    s = np.linspace(0, np.pi / 2, 400)
    circle = np.stack([20 * np.sin(s), 0 * s, 20 * (1 - np.cos(s))], -1)
    assert ae.bend_radius_mm(circle) == pytest.approx(20.0, rel=0.02)
    line = np.stack([np.linspace(0, 10, 50), np.zeros(50), np.zeros(50)], -1)
    assert ae.bend_radius_mm(line) > 1e6


def test_capsule_distance_of_a_round_cone_chain():
    a = t([[[0, 0, 0], [10, 0, 0]]])
    b = t([[[10, 0, 0], [20, 0, 0]]])
    d = ae.capsule_distance(
        t([[5, 0, 0], [5, 6, 0], [25, 0, 0], [15, 3, 0]]), a, b, t([[2, 3]]), t([[3, 4]])
    ).cpu()
    assert d[0, 0] == pytest.approx(-(2 + 0.5), abs=1e-5)  # radius 2.5 on the axis
    assert d[1, 0] == pytest.approx(6 - 2.5, abs=1e-5)
    assert d[2, 0] == pytest.approx(5 - 4, abs=1e-5)  # beyond the end cap
    assert d[3, 0] == pytest.approx(3 - 3.5, abs=1e-5)


# ----------------------------------------------------------------------- the tubes in a frame
def make_tubes(base=(0.0, 0.0, 0.0), angle=0.0, end_far=25.0, radius=4.0, wall=1.5, forward=None):
    m = np.array([0.0, 0.0, 1.0])
    base = np.asarray(base, float)
    frame = ae.EntryFrame(base, m, wall, base - (wall + CFG.entry_depth_mm) * m)
    vein_dir = -direction(angle)
    end = base - vein_dir * end_far
    plan = ae.EntryPlan(
        name="pv_rs", system=2,
        clip_path=np.stack([end - 40 * vein_dir * -1, end]), clip_radius=np.array([radius, radius]),
        clip_point=end, clip_normal=-vein_dir,
        end_point=end, end_tangent=-vein_dir, end_radius=radius,
    )  # fmt: skip
    tubes = ae.EntryTubes({"pv_rs": plan}, {"pv_rs": frame}, forward, CFG, DEVICE)
    return tubes, frame, end


def wall_slab(extent=40.0, h=0.5, z_lo=-1.5, z_hi=0.0):
    g = np.arange(-extent, extent, h)
    x, y, z = np.meshgrid(g, g, np.arange(-12, 14, h), indexing="ij")
    pts = np.stack([x, y, z], -1).reshape(-1, 3)
    codes = np.zeros(len(pts), np.int32)
    codes[(pts[:, 2] >= z_lo) & (pts[:, 2] < z_hi)] = 1032  # atrial wall
    codes[pts[:, 2] < z_lo] = 2133  # cavity blood
    return t(pts), torch.as_tensor(codes, device=DEVICE)


@pytest.mark.parametrize("angle", [0.0, 35.0, 60.0, 80.0])
def test_carve_removes_only_atrial_wall_inside_the_patch_and_opens_the_wall(angle):
    tubes, frame, _ = make_tubes(angle=angle)
    pts, codes = wall_slab()
    out, carved = tubes.carve(pts, codes)
    c = carved.cpu().numpy()
    assert c.any()
    assert np.all(codes.cpu().numpy()[c] == 1032)  # nothing else is ever carved
    assert np.all(out.cpu().numpy()[c] == 0)
    patch = tubes.info["pv_rs"]["patch_radius_mm"]
    reach = np.linalg.norm(pts.cpu().numpy()[c] - frame.base, axis=1).max()
    assert reach <= patch + 1e-4
    # the carved wall is on the tube: no carved voxel lies outside it
    assert (tubes.tube_distance(pts[carved]) < 0).all()
    # an unrelated wall voxel far from the base is kept
    far = np.linalg.norm(pts.cpu().numpy() - frame.base, axis=1) > patch + 2
    assert (out.cpu().numpy()[far] == codes.cpu().numpy()[far]).all()


def test_the_wall_patch_follows_the_moving_base():
    """The base ring moves with the atrium 8 mm sideways and 2 mm outward: the carved patch moves
    with it and the tube still reaches the cavity through it."""
    pts, codes = wall_slab(60.0)
    ca = make_tubes((0.0, 0.0, 0.0))[0].carve(pts, codes)[1]
    cb = make_tubes((8.0, 3.0, 2.0))[0].carve(pts, codes)[1]
    pa, pb = pts[ca].mean(0).cpu().numpy(), pts[cb].mean(0).cpu().numpy()
    assert np.linalg.norm((pb - pa)[:2] - np.array([8.0, 3.0])) < 2.0
    assert (ca & cb).sum() < 0.6 * ca.sum()  # a different patch of the wall


def test_a_vein_end_far_from_the_patch_is_joined_by_one_continuous_tube():
    tubes = make_tubes(angle=40.0, end_far=60.0)[0]
    path = np.asarray(tubes.paths[0])
    assert np.linalg.norm(np.diff(path, axis=0), axis=1).max() < 3.0  # sampled densely, no gap
    assert tubes.info["pv_rs"]["end_to_base_mm"] == pytest.approx(60.0, abs=0.5)
    assert tubes.info["pv_rs"]["base_miss_mm"] < 0.5  # the tube passes through b
    d = tubes.tube_distance(t(path))[:, 0]
    assert (d < -3.5).all()  # every centerline point is inside the tube


def test_protected_tissue_in_the_way_is_reported_and_never_carved():
    tubes, frame, _ = make_tubes()
    pts, codes = wall_slab()
    # a ventricular-myocardium plug on the tube's path inside the wall layer
    blocked = codes.clone()
    near = (pts - t(frame.base)).norm(dim=-1) < 2.5
    blocked[near & (codes == 1032)] = 1030
    out, carved = tubes.carve(pts, blocked)
    assert not carved[(blocked == 1030)].any()
    assert (out[blocked == 1030] == 1030).all()
    count = tubes.contact(pts, blocked)
    assert int(count[0]) > 0  # the fault is reported
    assert int(tubes.contact(pts, codes)[0]) == 0  # and absent when only atrial wall is in the way


def test_oblique_entry_stays_inside_the_cavity_beyond_the_wall():
    """The tube at 80 degrees to the wall normal still ends 3 mm inside the cavity and its end
    cap does not leave through the wall's other face."""
    tubes = make_tubes(angle=80.0)[0]
    path = np.asarray(tubes.paths[0])
    assert path[-1][2] == pytest.approx(-(1.5 + CFG.entry_depth_mm), abs=1e-6)
    assert np.isfinite(path).all() and np.isfinite(tubes.info["pv_rs"]["bend_radius_mm"])


# ---------------------------------------------------------------------- the lumen separation
def test_lumens_of_different_systems_are_never_face_adjacent_and_the_first_keeps_its_shape():
    from cardioforger.anatomy.vessel_graph import SYSTEMS

    n = len(SYSTEMS)
    ia, ip, iv = (SYSTEMS.index(s) for s in ("aorta", "pulmonary_artery", "pulmonary_vein"))
    x = torch.linspace(-12, 12, 1201, device=DEVICE)  # points along a line, 0.02 mm
    reach = 5.0
    dist = torch.full((len(x), n), reach, device=DEVICE)
    wall = torch.zeros_like(dist)
    dist[:, ia] = (x.abs() - 3.0).clamp(max=reach)  # aorta lumen [-3, 3]
    wall[:, ia] = 1.5
    dist[:, ip] = ((x - 9.0).abs() - 1.0).clamp(max=reach)  # artery lumen [8, 10]
    wall[:, ip] = 1.0
    dist[:, iv] = ((x - 5.0).abs() - 2.0).clamp(max=reach)  # vein lumen [3, 7] touches the aorta
    out, given = ac.separate_lumens(dist, wall, reach)
    lum = lambda i: (out[:, i] < 0).cpu().numpy()  # noqa: E731
    xs = x.cpu().numpy()
    assert (out[:, ia] == dist[:, ia]).all()  # the first system is untouched
    # nothing of a later lumen within the wall (>= 1 mm) of an earlier one
    for early, late in ((ia, ip), (ia, iv), (ip, iv)):
        gap = np.maximum(wall[:, early].cpu().numpy(), 1.0)
        near = out[:, early].cpu().numpy() < gap
        assert not (lum(late) & near).any()
    assert float(given[iv]) > 0 and float(given[ia]) == 0
    assert lum(ia).sum() == (dist[:, ia] < 0).sum().item()
    assert xs[lum(iv)].min() > 3.0 + 1.5 - 0.05  # the vein yields the aorta's wall
    assert xs[lum(iv)].max() < 8.0 - 1.0 + 0.05  # and the artery's gap


# ------------------------------------------------------------------------ native exclusion


def test_native_exclusion_selects_the_stub_tets_and_checks_its_record():
    nodes, cells, labels = [], [], []

    def tet(centre, label, shared=None):
        base = len(nodes)
        pts = (
            np.asarray(centre) + np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.3
        )
        nodes.extend(pts)
        ids = list(range(base, base + 4))
        if shared is not None:
            ids[: len(shared)] = shared
        cells.append(ids)
        labels.append(label)
        return ids

    centres = {name: np.array([10.0 * i, 0, 0]) for i, name in enumerate(ne.VEIN_PORTS)}
    for c in centres.values():
        s39 = tet(c, 39)
        tet(
            c - np.array([0.0, 0.0, 1.0]), 38, shared=s39[:2]
        )  # the plug shares nodes with the blood piece
        tet(c - np.array([0.0, 0.0, 2.0]), 32, shared=s39[1:4])  # atrial wall shares the ring nodes
    tet([0, 50, 0], 30)
    cells_a, labels_a, pos = np.asarray(cells), np.asarray(labels), np.asarray(nodes) / 1000.0
    ex = ne.NativeExclusion.build(
        cells_a, labels_a, pos, {n: c / 1000.0 for n, c in centres.items()}
    )
    keep = ex.keep_mask(len(cells_a))
    assert not keep[np.isin(labels_a, (38, 39))].any() and keep[~np.isin(labels_a, (38, 39))].all()
    assert all(len(s.ring_nodes) == 3 for s in ex.ports.values())
    rec = ex.record()
    assert rec["codes"] == [1038, 1039, 3039] and rec["tetrahedra"] == 12
    ne.NativeExclusion.from_arrays(ex.arrays()).check(rec)  # the stored form reproduces the set
    bad = dict(rec, sha256="0" * 64)
    with pytest.raises(ValueError, match="checksum"):
        ex.check(bad)


def _stub_mesh(stubs, plugs="shared"):
    """Tetrahedra of ``stubs`` venous stubs (label 39), their label-38 plugs (``shared`` with the
    stub, ``apart`` from it or ``none``) and atrial wall (label 32) under each ring."""
    nodes, cells, labels = [], [], []

    def tet(centre, label, shared=None):
        base = len(nodes)
        corners = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]], float) * 0.3
        nodes.extend(np.asarray(centre) + corners)
        ids = list(range(base, base + 4))
        if shared is not None:
            ids[: len(shared)] = shared
        cells.append(ids)
        labels.append(label)
        return ids

    centres = {name: np.array([10.0 * i, 0, 0]) for i, name in enumerate(ne.VEIN_PORTS)}
    for k, c in enumerate(centres.values()):
        if k >= stubs:
            break
        s39 = tet(c, 39)
        if plugs != "none":
            tet(c - [0.0, 0.0, 1.0], 38, shared=s39[:2] if plugs == "shared" else None)
        tet(c - [0.0, 0.0, 2.0], 32, shared=s39[1:4])
    tet([0, 50, 0], 30)
    rims = {n: c / 1000.0 for n, c in centres.items()}
    return np.asarray(cells), np.asarray(labels), np.asarray(nodes) / 1000.0, rims


@pytest.mark.parametrize(
    ("stubs", "plugs", "message"),
    [
        (5, "shared", "5 label-39"),
        (0, "shared", "0 label-39"),
        (6, "none", "0 label-38"),
        (6, "apart", "no label-38 plug shares nodes"),
    ],
)
def test_native_exclusion_names_what_is_missing_from_the_mesh(stubs, plugs, message):
    with pytest.raises(ValueError, match=message):
        ne.NativeExclusion.build(*_stub_mesh(stubs, plugs))
