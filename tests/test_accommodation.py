"""Accommodation warp on synthetic cases with known answers: a sphere "patient heart" with two tubes
mapped onto a larger shifted ellipsoid "simulated heart" with openings elsewhere."""

import math

import numpy as np
import pytest
import torch
from accommodation_support import (
    DEVICE,
    PATIENT_TUBES,
    SIM_AXES,
    SIM_CENTRE,
    TUBE_RADIUS,
    ellipsoid_sdf,
    world,
)
from vessel_graph_support import GraphBuilder, line

from cardioforger.anatomy import accommodation as ac
from cardioforger.anatomy.layered_scene import LayeredScene, VesselScene
from cardioforger.anatomy.vessel_layer import VesselLayer

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.fixture(scope="module")
def case():
    problem = world()
    return problem, ac.build(problem, ac.AccommodationSettings(spacing_mm=2.0, steps=64), DEVICE)


def t(a):
    return torch.as_tensor(np.asarray(a, np.float32), device=DEVICE)


# ------------------------------------------------------------------------- numerics
def test_settings_are_frozen_recorded_and_validated():
    s = ac.AccommodationSettings()
    assert s.to_dict()["min_jacobian"] == 0.2 and s.to_dict()["max_stretch"] == 3.0
    with pytest.raises(AttributeError):
        s.steps = 3
    with pytest.raises(ValueError, match="well below"):
        ac.AccommodationSettings(step_mm=3.0, smoothing_mm=5.0)


def test_signed_distance_of_a_sphere_is_exact_to_a_voxel():
    h = 1.0
    g = torch.stack(
        torch.meshgrid(*[torch.arange(41, device=DEVICE).float()] * 3, indexing="ij"), -1
    )
    r = (g - 20.0).norm(dim=-1)
    sdf = ac.signed_distance(r <= 9.0, h)
    assert float((sdf - (r - 9.0)).abs()[(r - 9.0).abs() < 4].max()) < 0.6
    assert float(sdf[20, 20, 20]) < -7.0  # the medial point is smoothed, still deep inside


def test_regularity_limits_hold_and_nothing_folds(case):
    _, acc = case
    reg = acc.audit["regularity"]
    assert reg["phi"]["folded_cells"] == 0 and reg["psi"]["folded_cells"] == 0
    assert reg["visible"]["min_determinant"] > 0.2
    assert reg["visible"]["max_principal_stretch"] < 3.0
    assert reg["phi"]["min_determinant"] > 0.05  # the hidden interior keeps the map invertible


def test_regularity_of_a_map_that_moves_no_rendered_tissue_is_empty_not_an_error(case):
    _, acc = case
    assert acc.visible_cells is not None
    none = torch.zeros(acc.forward_field.shape[1:], dtype=torch.bool, device=DEVICE)
    reg = acc.regularity(region=none)
    assert reg["phi"] == {"cells": 0} and reg["psi"] == {"cells": 0}
    assert reg["visible"] == {"cells": 0}


def test_forward_and_inverse_round_trip(case):
    problem, acc = case
    g = torch.Generator(device=DEVICE).manual_seed(3)
    lo, hi = np.asarray(problem.lattice.origin) + 8, problem.lattice.high - 8
    x = torch.rand((20000, 3), device=DEVICE, generator=g) * t(hi - lo) + t(lo)
    err = acc.round_trip(x)
    assert float(torch.quantile(err, 0.99)) < 0.8 and float(err.max()) < 2.5
    p = acc.inverse(x)
    assert float((acc.forward(p) - x).norm(dim=1).median()) < 0.05


def test_identity_at_rigid_tissue_and_far_from_the_heart(case):
    problem, acc = case
    nodes = problem.lattice.nodes(DEVICE)
    rigid = nodes[..., 1] < -45.0 + acc.settings.rigid_margin_mm  # the rigid half space and margin
    assert bool(rigid.any())
    assert float(acc.forward_field.norm(dim=0)[rigid].max()) == 0.0  # exactly the identity
    assert float(acc.inverse_field.norm(dim=0)[rigid].max()) == 0.0
    assert float(acc.forward_field.norm(dim=0).max()) > 3.0  # while the rest moves
    far = nodes.reshape(-1, 3)
    d = torch.minimum(
        (far - t(np.zeros(3))).norm(dim=1) - 20, ellipsoid_sdf(far, t(SIM_CENTRE), t(SIM_AXES))
    )
    assert float(acc.forward_field.reshape(3, -1).norm(dim=0)[d > 40].max()) < 1e-5
    outside = t([[500.0, 500.0, 500.0], [-300.0, 0.0, 0.0]])
    assert torch.equal(acc.forward(outside), outside) and torch.equal(acc.inverse(outside), outside)


# ----------------------------------------------------------------------------- joins
def test_tubes_arrive_at_their_openings(case):
    problem, acc = case
    lm = problem.landmarks
    image = acc.forward(t(lm.p)).cpu().numpy()
    centre = [i for i, g in enumerate(lm.group) if g.startswith("tube_")]
    resid = np.linalg.norm(image[centre] - lm.q[centre], axis=1)
    assert resid.max() < 2.0
    rings = [i for i, g in enumerate(lm.group) if g.startswith("ring_")]
    assert np.linalg.norm(image[rings] - lm.q[rings], axis=1).mean() < 2.0


def test_nothing_of_the_patient_lies_inside_the_new_heart(case):
    _, acc = case
    for k, (start, axis, length) in PATIENT_TUBES.items():
        s = np.arange(5.0, length, 2.0)
        ring = np.array(
            [[np.cos(a), np.sin(a)] for a in np.linspace(0, 2 * math.pi, 8, endpoint=False)]
        )
        e1 = np.cross(axis, [0, 1, 0] if abs(axis[1]) < 0.9 else [1, 0, 0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(axis, e1)
        pts = (
            start
            + s[:, None, None] * axis
            + 0.9 * TUBE_RADIUS[k] * (ring[None, :, :1] * e1 + ring[None, :, 1:] * e2)
        ).reshape(-1, 3)
        warped = acc.forward(t(pts))
        sdf = ellipsoid_sdf(warped, t(SIM_CENTRE), t(SIM_AXES))
        assert float(sdf.min()) > -1.5, (k, float(sdf.min()))


# ------------------------------------------------------------------------- the wrappers
def linear_map(scale, centre=(0.0, 0.0, 30.0), extent=60.0):
    """A hand-made dilation about ``centre`` inside a box (tapered to zero at the faces)."""
    lat = ac.Lattice.around(np.asarray(centre) - 20, np.asarray(centre) + 20, 2.0, 20.0)
    x = lat.nodes(DEVICE)
    rel = x - t(centre)
    w = ac.smoothstep((extent / 2 - rel.norm(dim=-1)) / (extent / 4)).unsqueeze(-1)
    forward = ((scale - 1) * rel * w).permute(3, 0, 1, 2).contiguous()
    acc = ac.Accommodation(
        lat, forward, torch.zeros_like(forward), ac.AccommodationSettings(), device=DEVICE
    )
    # inverse by fixed point on the lattice
    inv = torch.zeros_like(forward)
    for _ in range(40):
        inv = -lat.sample(forward, (x + inv.permute(1, 2, 3, 0)).reshape(-1, 3)).T.reshape(
            forward.shape
        )
    acc.inverse_field = inv.contiguous()
    return acc


def straight_vessel():
    b = GraphBuilder()
    pts = line([0, 0, 15], [0, 0, 45], 1.0)
    nodes = b.add("aorta", "aorta", pts, 4.0, 1.5)
    b.port("aortic", nodes[0], [0, 0, 1], 4.0, 80.0)
    return b.build()


def test_vessel_scene_wrapper_has_the_scene_interface_and_plugs_into_the_layered_scene():
    acc = linear_map(1.1)
    layer = VesselLayer(straight_vessel(), None, device=DEVICE)
    scene = ac.AccommodatedVesselScene(ac.AccommodatedVesselLayer(layer, acc), 1.0)
    reference = VesselScene(layer, layer.rest_state, 1.0)
    for name in ("classify", "distance", "bounds", "voxel_codes", "graph", "device"):
        assert hasattr(scene, name) and hasattr(reference, name), name
    lo, hi = scene.bounds()
    inside = t([[0.0, 0.0, 30.0]])
    assert bool(((inside >= lo) & (inside <= hi)).all()) and int(scene.classify(inside)[0]) == 307
    idx, codes = scene.voxel_codes(np.array([-12.0, -12.0, 20.0]), (25, 25, 21), 1.0)
    assert len(idx) == len(codes) and int((codes == 307).sum()) > 100

    class Chest:
        def classify(self, p, original=None):
            return torch.full((len(p),), 100, dtype=torch.int32, device=p.device)

    layered = LayeredScene(chest=Chest(), native=None, transform=None, vessels=scene, device=DEVICE)
    out = layered.classify(torch.tensor([[0.0, 0.0, 30.0], [30.0, 30.0, 30.0]], device=DEVICE))
    assert out.tolist() == [307, 100]


def test_chest_wrapper_moves_yielding_classes_and_never_rigid_ones():
    acc = linear_map(1.25)

    class Chest:  # yielding slab 100 inside yielding 101, rigid class 6 beyond 16 mm
        def classify(self, p, original=None):
            off = (p[:, 2] - 30.0).abs()
            return torch.where(off < 6.0, 100, torch.where(off < 16.0, 101, 6)).to(torch.int32)

    wrapped = ac.AccommodatedChest(Chest(), acc, [100, 101], DEVICE)
    z = torch.tensor(
        [[0.0, 0.0, 30.0 + d] for d in (4.0, 6.5, 7.4, 8.5, 15.0, 20.0)], device=DEVICE
    )
    # the dilation by 1.25 about z = 30 widens the slab to +- 7.5; the rigid class keeps its place
    assert wrapped.classify(z).tolist() == [100, 100, 100, 101, 101, 6]
    assert wrapped.classify(z.cpu().numpy()).dtype == np.uint16
    rigid_here = torch.tensor([[0.0, 0.0, 30.0 + 17.0]], device=DEVICE)
    assert wrapped.classify(rigid_here).tolist() == [6]


# ----------------------------------------------------------------------------- per frame
class MmTransform:
    """Chest millimetres <-> native metres of the synthetic frame."""

    @staticmethod
    def to_native(p, device):
        return p.double() / 1000.0

    @staticmethod
    def to_chest(m, device):
        return (m.double() * 1000.0).float()


def test_frame_field_is_smooth_fold_free_decaying_and_fast():
    rng = np.random.default_rng(0)
    d = rng.normal(size=(3000, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    surface = SIM_CENTRE + d * SIM_AXES  # drivers on the ellipsoid
    opening = np.array([0.9, -0.35, 0.25]) / np.linalg.norm([0.9, -0.35, 0.25])
    shell = SIM_CENTRE + d * (SIM_AXES + 32.0)
    anchors = t(shell[::6])
    level = lambda p: ellipsoid_sdf(p, t(SIM_CENTRE), t(SIM_AXES))  # noqa: E731
    field = ac.FrameField(
        surface / 1000.0, np.arange(len(surface)), anchors, level, MmTransform, DEVICE,
        spec=None,
    )  # fmt: skip
    near_opening = np.exp(-(((d - opening) ** 2).sum(1)) / 0.3)  # a patch that moves 4 mm
    moved = (surface + 4.0 * near_opening[:, None] * opening) / 1000.0
    import time

    field.at(moved)
    t0 = time.perf_counter()
    other = (surface + 3.0 * near_opening[:, None] * opening) / 1000.0
    frame = field.at(other)
    torch.cuda.synchronize()
    assert time.perf_counter() - t0 < 0.5
    audit = field.transport.field(field._augment(other)).audit
    assert audit["folded_cells_pull_back_band"] == 0 and audit["min_jacobian_pull_back_band"] > 0.3
    q = SIM_CENTRE + opening * SIM_AXES * 1.01
    near = t(q[None])
    far = t((SIM_CENTRE + opening * (SIM_AXES + 45.0))[None])
    assert 0.5 < float((frame.pull_back(near) - near).norm()) < 4.5  # follows the moving opening
    assert float((frame.pull_back(far) - far).norm()) < 0.2  # decays within 45 mm
    back = frame.forward(frame.pull_back(near))
    assert float((back - near).norm()) < 0.5  # forward and pull-back agree


# ---------------------------------------------------------------- clip and elbow (joins)
def identity_map():
    lat = ac.Lattice.around(np.full(3, -60.0), np.full(3, 120.0), 2.0, 10.0)
    zeros = torch.zeros((3, *lat.shape), device=DEVICE)
    return ac.Accommodation(lat, zeros, zeros.clone(), ac.AccommodationSettings(), device=DEVICE)


class Provider:
    """Rim provider of one fixed rim (the synthetic heart has no native mesh)."""

    def __init__(self, rims):
        self.rims = rims

    def at(self, positions=None):
        return self.rims


def joined(name, system, theta, rim=None, settings=None, rho=18.0):
    from accommodation_support import join_case

    from cardioforger.anatomy import accommodation_join as aj

    layer, path, rim, _ = join_case(name, system, theta, rho=rho, rim=rim)
    acc = identity_map()
    base = ac.AccommodatedVesselLayer(layer, acc)
    cls = lambda p: base.classify(p.to(DEVICE).float())[0]  # noqa: E731
    targets = aj.elbow_targets({name: path}, {name: rim}, cls, settings)
    plan = aj.plan_joins({name: path}, {name: rim}, targets, cls, cls, settings)
    frames = ac.AccommodationFrames(acc, layer, 1.0, None, plan, Provider({name: rim}))
    return frames.vessel_scene(), plan, rim, path, layer


def polygon_distance(uv, polygon):
    """Signed distance (negative inside) of 2D points to one polygon."""
    from cardioforger.anatomy import accommodation_join as aj

    poly = torch.as_tensor(np.asarray(polygon), dtype=torch.float32, device=uv.device)
    return aj.polygon_distance_batch(uv, poly[None].expand(len(uv), -1, -1))


def rim_points(rim, h=0.3, offset=0.3):
    """Points of the rim polygon interior and of the ring of one wall thickness around it."""
    from cardioforger.anatomy import accommodation_join as aj

    e1, e2 = aj.basis(rim.axis)
    poly = rim.uv(rim.polygon)
    lo, hi = poly.min(0) - 3, poly.max(0) + 3
    gx, gy = np.meshgrid(np.arange(lo[0], hi[0], h), np.arange(lo[1], hi[1], h), indexing="ij")
    q = np.stack([gx.ravel(), gy.ravel()], 1)
    d2 = polygon_distance(t(q), poly).cpu().numpy()
    base = rim.centre + q[:, :1] * e1 + q[:, 1:] * e2 + offset * rim.axis
    return base[d2 < 0], base[(d2 >= 0.3) & (d2 <= rim.wall_mm - 0.1)]


@pytest.mark.parametrize("theta", [30.0, 80.0, 110.0])
def test_elbow_is_tangent_at_both_ends_respects_the_bend_bound_and_tapers_monotonically(theta):
    from accommodation_support import rim_ellipse

    from cardioforger.anatomy import accommodation_join as aj

    cfg, rim = aj.JoinSettings(), rim_ellipse()
    th = np.radians(theta)
    d = aj.unit(np.cos(th) * rim.axis + np.sin(th) * aj.basis(rim.axis)[0])
    for cap in (20.0, 30.0):
        el = aj.make_elbow(rim, d, 3.0, 1.0, cap, cfg)
        pts, tan, _ = el.arc_points(80)
        assert float(tan[0] @ rim.axis) == pytest.approx(1.0, abs=1e-6)  # tangent to the rim normal
        assert float(tan[-1] @ d) == pytest.approx(1.0, abs=1e-6)  # and to the vessel at the end
        assert el.theta_deg == pytest.approx(theta, abs=1e-6)
        centre = pts[0] + el.rho_mm * el.bend  # a circle of radius rho in the (axis, d) plane
        assert np.allclose(np.linalg.norm(pts - centre, axis=1), el.rho_mm, atol=1e-6)
        assert np.abs((pts - rim.centre) @ np.cross(rim.axis, el.bend)).max() < 1e-6
        outer = max(rim.support_mm(el.bend), 3.0) + max(rim.wall_mm, 1.0)
        assert el.rho_mm >= cfg.rho_factor * outer - 1e-6  # the bound holds (it wins over the cap)
        assert el.length_mm <= cap + 1e-6 or el.limited
    # the section area goes monotonically from the opening's polygon to the circle
    poly = rim.uv(rim.polygon)
    for r_far in (2.5, 9.0):
        g = np.linspace(0, 1, 40)
        sections, _ = aj.morph_sections(poly, r_far, g)
        area = aj._area(sections)
        assert area[0] == pytest.approx(aj._area(poly))
        assert area[-1] == pytest.approx(np.pi * r_far**2, rel=1e-6)
        assert np.all(np.diff(area) * np.sign(area[-1] - area[0]) >= -1e-9)
        assert np.allclose(sections[0], poly)


@pytest.mark.parametrize(
    ("name", "system", "theta"),
    [
        ("pulmonary", "pulmonary_artery", 30.0),
        ("aortic", "aorta", 80.0),
        ("pulmonary", "pulmonary_artery", 110.0),
    ],
)
def test_elbow_seals_the_rim_face_and_its_wall_ring_on_a_non_circular_opening(name, system, theta):
    """An oblique elliptical opening and a vessel leaving it by 30, 80 or 110 degrees: the rim
    face is vessel lumen, the ring of one wall thickness around it vessel wall, the lumen is
    connected from the rim to the vessel, and none lies behind the opening's own footprint."""
    from scipy import ndimage as ndi

    from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS, WALL_CODE

    scene, _, rim, path, _ = joined(name, system, theta)
    lumen, wall = int(LUMEN_CODE[SYSTEMS.index(system)]), int(WALL_CODE[SYSTEMS.index(system)])
    inside, ring = rim_points(rim)
    assert (scene.classify(t(inside))[0] == lumen).float().mean() > 0.995
    assert (scene.classify(t(ring))[0] == wall).float().mean() > 0.97
    h = 0.8
    gx, gy, gz = (np.arange(lo, hi, h) for lo, hi in ((-60.0, 60.0), (-40.0, 40.0), (-25.0, 90.0)))
    pts = np.stack(np.meshgrid(gx, gy, gz, indexing="ij"), -1).reshape(-1, 3)
    code = scene.classify(t(pts))[0].cpu().numpy().reshape(len(gx), len(gy), len(gz))
    mask = code == lumen
    lab, _ = ndi.label(mask)

    def near(p):
        return tuple(int(np.argmin(abs(ax - c))) for ax, c in zip((gx, gy, gz), p, strict=True))

    seed = near(rim.centre + 0.5 * rim.axis)
    far = near(path.position[-20])
    assert lab[seed] > 0 and lab[seed] == lab[far]
    uv = rim.uv(pts)
    s = (pts - rim.centre) @ rim.axis

    footprint = polygon_distance(t(uv), rim.uv(rim.polygon)).cpu().numpy() < rim.wall_mm
    assert (mask.reshape(-1) & footprint & (s < -1.25)).sum() * h**3 < 2.0  # mm^3
    other = rim.centre + np.array([0.0, 40.0, 50.0])  # the second vessel of the system is untouched
    assert int(scene.classify(t(other[None]))[0]) == lumen
    info = scene.layer.joins.info[name]
    assert info["area_monotone"] and info["slope_max"] <= 0.6
    collar = scene.layer.joins.collars[name]
    assert float(collar["t_tan"][1].cpu().numpy() @ rim.axis) == pytest.approx(1.0, abs=1e-5)
    # the cut station may lie within the vessel's own bend: the elbow turns by part of it
    assert 0.15 * theta <= info["elbow_angle_deg"] <= theta + 10.0


def test_clip_removes_the_vessel_upstream_on_its_own_path_only():
    from cardioforger.anatomy.vessel_graph import LUMEN_CODE, SYSTEMS

    scene, plan, rim, _, layer = joined("aortic", "aorta", 35.0)
    lumen = int(LUMEN_CODE[SYSTEMS.index("aorta")])
    up = rim.centre - 12.0 * rim.axis  # upstream of the port station, behind the rim plane
    assert int(layer.classify(t(up[None]))[0][0]) == lumen  # the unclipped CT vessel is there
    assert int(scene.classify(t(up[None]))[0][0]) != lumen  # and the clipped one is not
    cut = plan.ports["aortic"].record["cut_station_mm"]
    path_pt = plan.ports["aortic"].far_point + 12.0 * plan.ports["aortic"].far_tangent
    assert cut > 0 and int(scene.classify(t(path_pt[None]))[0][0]) == lumen  # past the cut: vessel
    other = rim.centre + np.array([0.0, 40.0, 50.0])
    assert int(layer.classify(t(other[None]))[0][0]) == int(scene.classify(t(other[None]))[0][0])


def test_calibre_taper_and_wall_of_the_elbow_follow_the_declared_values():
    scene, _, rim, _, _ = joined("aortic", "aorta", 40.0)
    info = scene.layer.joins.info["aortic"]
    assert info["slope_max"] <= 0.5 + 1e-6 or "limit" in info
    wall = scene.layer.joins.collars["aortic"]["wall"]
    assert wall[1] == pytest.approx(rim.wall_mm) and abs(wall[-1] - 1.0) < 0.5


# ---------------------------------------------------------- no vessel material away from vessels
class SaturatingLayer:
    """A layer whose distance jumps to the reach at 2 mm outside the surface (a band edge)."""

    device = torch.device(DEVICE)
    reach_mm = 5.0
    bodies = None
    graph = None

    def distance(self, points, state=None):
        from cardioforger.anatomy.vessel_layer import LayerResult

        r = (points - t([0.0, 0.0, 0.0])).norm(dim=-1) - 6.0
        d = torch.where(r < 2.0, r, torch.full_like(r, self.reach_mm))[:, None]
        wall = torch.full_like(d, 1.5)
        return LayerResult(d, wall, torch.zeros_like(d, dtype=torch.int32))


def test_distance_outside_the_band_is_outside_not_a_shell():
    layer = ac.AccommodatedVesselLayer(SaturatingLayer(), identity_map(), graph=object())
    g = np.linspace(-12, 12, 97)
    pts = t(np.stack(np.meshgrid(g, g, g, indexing="ij"), -1).reshape(-1, 3))
    d = layer.distance(pts)
    r = (pts.norm(dim=-1) - 6.0).cpu().numpy()
    material = (d.distance[:, 0] < d.wall_mm[:, 0]).cpu().numpy()
    assert not material[r >= 1.7].any()  # beyond the wall plus the margin nothing is material
    assert material[r < 0.5].all()


# ----------------------------------------------------------------- zero displacement at rigid
def test_frame_field_displacement_is_exactly_zero_at_rigid_tissue():
    rng = np.random.default_rng(3)
    d = rng.normal(size=(2500, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    heart = d * 20.0
    shell = d[::5] * 52.0
    level = lambda p: p.norm(dim=-1) - 20.0  # noqa: E731
    lat = ac.Lattice.around(np.full(3, -80.0), np.full(3, 80.0), 2.0, 0.0)
    nodes = lat.nodes(torch.device(DEVICE)).reshape(-1, 3)
    rigid_values = (nodes[:, 0] + 36.0).reshape(lat.shape)
    rigid = ac.GridField(rigid_values.clamp_min(0.0), lat.origin, lat.spacing, DEVICE)
    field = ac.FrameField(
        heart / 1000.0, np.arange(len(heart)), t(shell), level, ac.ChestMillimetres, DEVICE,
        rigid=rigid,
    )  # fmt: skip
    pose = field.at((heart + np.array([6.0, -4.0, 2.0])) / 1000.0)
    x = t(rng.uniform([-60, -40, -40], [-37.0, 40, 40], size=(400, 3)))  # rigid up to x = -36
    assert bool(torch.equal(pose.pull_back(x), x)) and bool(torch.equal(pose.forward(x), x))
    moved = t(heart[:5] + np.array([6.0, -4.0, 2.0]))
    assert float((pose.pull_back(moved) - t(heart[:5])).norm(dim=1).max()) < 1.0  # still moves


def test_a_transported_position_stays_within_the_regularity_limits(case):
    """The map followed by the transport to another position: determinant and stretch of the
    composition on the cells the scanner sees stay within the limits of the static map."""
    _, acc = case
    rng = np.random.default_rng(1)
    d = rng.normal(size=(2500, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    heart = d * 20.0
    shell = d[::5] * 52.0
    level = lambda p: p.norm(dim=-1) - 20.0  # noqa: E731
    field = ac.FrameField(
        heart / 1000.0, np.arange(len(heart)), t(shell), level, ac.ChestMillimetres, DEVICE
    )
    pose = field.at((heart + np.array([4.0, -3.0, 2.0])) / 1000.0)
    nodes = acc.lattice.nodes(torch.device(DEVICE)).reshape(-1, 3)
    img = acc.forward(nodes)
    cols = []
    for a in range(3):
        e = torch.zeros(3, device=DEVICE)
        e[a] = 0.5
        cols.append((pose.forward(img + e) - pose.forward(img - e)) / 1.0)
    jc = ac.displacement_jacobian(acc.forward_field, acc.lattice.spacing)
    jt = torch.stack(cols, -1) @ jc.reshape(3, 3, -1).permute(2, 0, 1)
    vis = acc.visible_cells.reshape(-1)
    det, ev = torch.linalg.det(jt), torch.linalg.svdvals(jt)[:, 0]
    assert float(det[vis].min()) > 0.2 and float(ev[vis].max()) < 3.0


# ------------------------------------------------------------------ transport to a position
def test_position_transport_moves_the_vessels_with_the_heart_and_fixes_the_far_field():
    rng = np.random.default_rng(1)
    d = rng.normal(size=(2500, 3))
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    heart = d * 20.0
    shift = np.array([6.0, -4.0, 2.0])
    shell = d[::5] * 52.0
    level = lambda p: p.norm(dim=-1) - 20.0  # noqa: E731
    field = ac.FrameField(
        heart / 1000.0, np.arange(len(heart)), t(shell), level, ac.ChestMillimetres, DEVICE
    )
    pose = field.at((heart + shift) / 1000.0)
    on = t(heart[:5] + shift)
    assert float((pose.pull_back(on) - t(heart[:5])).norm(dim=1).max()) < 1.0
    far = t([[90.0, 0.0, 0.0]])
    assert float((pose.pull_back(far) - far).norm()) < 0.1
    back = pose.forward(pose.pull_back(on))
    assert float((back - on).norm(dim=1).max()) < 0.5
    from vessel_graph_support import GraphBuilder, line

    from cardioforger.anatomy.vessel_layer import VesselLayer

    b = GraphBuilder()
    b.add("v", "aorta", line([24, 0, -10], [24, 0, 30], 1.0), 3.0, 1.0)
    layer = VesselLayer(b.build(), None, device=DEVICE)
    frames = ac.AccommodationFrames(identity_map(), layer, 1.0, None, pose=pose)
    p = t([[24.0, 0.0, 10.0]])
    assert int(frames.vessel_scene().classify(p + t(shift))[0][0]) == int(layer.classify(p)[0][0])


# ---------------------------------------------------------------------------------- the seam
class FlatChest:
    """A chest classifier whose class is 5 at x < 0 and 7 elsewhere (yielding code 5)."""

    def classify(self, points, original=None):
        p = torch.as_tensor(points)
        return torch.where(p[:, 0] < 0, 5, 7).to(torch.int32)


def test_the_seam_function_wires_the_position_frames_and_the_frame_provider(monkeypatch):
    """``accommodate`` returns the static vessel scene and chest of the position's
    ``AccommodationFrames`` and a ``frame(time_s)`` whose scene is that of the frame's positions
    (the case's data come from ``build_position``, replaced here by a synthetic frames object)."""
    from vessel_graph_support import GraphBuilder, line

    from cardioforger.anatomy import accommodation_fit as af
    from cardioforger.anatomy.vessel_layer import VesselLayer

    b = GraphBuilder()
    b.add("v", "aorta", line([0, 0, -20], [0, 0, 30], 1.0), 3.0, 1.0)
    layer = VesselLayer(b.build(), None, device=DEVICE)
    shift = torch.tensor([2.0, 0.0, 0.0], device=DEVICE)

    class MovingField:
        """Per-frame field of a rigid shift (stand-in of ``FrameField``) keyed by the positions."""

        def __init__(self):
            self.transport = type("T", (), {"_last_key": (0, "k")})()

        def at(self, positions):
            self.transport._last_key = (0, f"k{float(np.sum(positions)):.1f}")
            offset = shift * float(np.sum(positions))

            class Pose:
                def pull_back(self, p):
                    return p - offset

                def forward(self, p):
                    return p + offset

            return Pose()

    frames = ac.AccommodationFrames(identity_map(), layer, 1.0, MovingField(), None, None)
    calls = []

    def positions_at(time_s):
        calls.append(time_s)
        return np.array([time_s])

    inputs = {
        "ct_mr": af.PositionInputs(
            patient=None, vessel_layer=layer, native_layer=None, ports={}, tubes={}, rims=None,
            entries=None,
            source_positions_m=np.zeros(1), beat_positions_m=[], positions_at=positions_at,
            drivers=None, classes={"5": {"name": "Lung", "category": "lung"}},
        )
    }  # fmt: skip
    built = af.Built(frames, {"method": "x"}, None, None, {}, None, None, None)
    monkeypatch.setattr(af, "build_position", lambda *a, **k: built)
    monkeypatch.setattr(ac, "yielding_codes", lambda classes: [5])
    result = af.accommodate(
        "ct_mr", placement=None, envelope=None, chest=FlatChest(),
        grid={"spacing_mm": 1.0}, device=DEVICE, inputs=inputs,
    )  # fmt: skip
    static = frames.vessel_scene()
    p = t([[0.0, 0.0, 5.0], [10.0, 0.0, 5.0], [0.0, 0.0, 60.0]])
    assert torch.equal(result.vessels.classify(p)[0], static.classify(p)[0])
    assert result.report["method"] == "x" and result.built is built
    v, c = result.frame(3.0)  # a frame: the vessel is carried by the frame's pose (x + 2 * 3)
    assert calls == [3.0]
    moved = t([[6.0, 0.0, 5.0], [0.0, 0.0, 5.0]])
    assert int(v.classify(moved)[0][0]) == int(static.classify(t([[0.0, 0.0, 5.0]]))[0][0])
    assert int(v.classify(moved)[0][1]) == 0  # nothing of the vessel is left at the old place
    assert c.classify(t([[1.0, 0.0, 0.0]])).shape == (1,)


class SphereHeart:
    """A swept heart (positive outside) of a sphere, as ``accommodation.GridField`` would give."""

    def __init__(self, centre, radius):
        self.centre, self.radius = t(centre), radius

    def sample(self, points):
        return (points - self.centre).norm(dim=-1) - self.radius


def unit_vector(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def test_the_accommodated_vessel_scene_ends_at_the_data_box():
    from vessel_graph_support import GraphBuilder, line

    from cardioforger.anatomy.vessel_layer import VesselLayer

    b = GraphBuilder()
    b.add("v", "aorta", line([0, 0, -20], [0, 0, 30], 1.0), 3.0, 1.0)
    layer = VesselLayer(b.build(), None, device=DEVICE)
    box = (np.array([-50.0, -50.0, -50.0]), np.array([50.0, 50.0, 10.0]))
    frames = ac.AccommodationFrames(identity_map(), layer, 1.0, None, clip_mm=box)
    scene = frames.vessel_scene()
    p = t([[0.0, 0.0, 5.0], [0.0, 0.0, 15.0]])
    assert [int(c) for c in scene.classify(p)[0]] == [int(layer.classify(p)[0][0]), 0]
    assert float(scene.bounds()[1][2]) <= 10.0
