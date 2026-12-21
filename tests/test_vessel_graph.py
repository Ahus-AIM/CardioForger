"""Vessel graph: format, analytic signed distance, attachment, clearance and surfaces."""

import itertools
import json

import numpy as np
import pytest
import torch
from scipy import ndimage
from scipy.spatial.transform import Rotation
from vessel_graph_support import (
    GraphBuilder,
    cone,
    cylinder,
    line,
    torus_arc,
    y_bifurcation,
)

from cardioforger.anatomy import labels
from cardioforger.anatomy.vessel_attachment import (
    AttachmentField,
    PortMotion,
    bend_over_radius,
    rotation_between,
    smooth_decay,
)
from cardioforger.anatomy.vessel_graph import (
    ARRAYS_FILE,
    MANIFEST_FILE,
    SYSTEMS,
    Port,
    Vessel,
    VesselGraph,
)
from cardioforger.anatomy.vessel_sdf import GraphSDF, classify
from cardioforger.anatomy.vessel_surface import extract_surface, surface_error

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
DEVICE = "cuda:0"
BLEND = 0.5


# ------------------------------------------------------------------ FP64 CPU oracle
def oracle(graph, points, reach, blend=BLEND):
    """Independent float64 implementation of the documented distance and wall per system."""
    pts = np.asarray(points, np.float64)
    pos = graph.position_mm.astype(np.float64)
    segs = []
    for i in np.nonzero(graph.parent >= 0)[0]:
        p = graph.parent[i]
        same = graph.vessel[p] == graph.vessel[i]
        ra = graph.radius_mm[p] if same else graph.radius_mm[i]
        wa = graph.wall_mm[p] if same else graph.wall_mm[i]
        segs.append(
            (
                graph.node_system[i],
                graph.vessel[i],
                i,
                pos[p],
                pos[i],
                ra,
                graph.radius_mm[i],
                wa,
                graph.wall_mm[i],
            )
        )
    segs.sort(key=lambda s: s[:3])
    dist = np.full((len(pts), len(SYSTEMS)), reach)
    wall = np.zeros_like(dist)
    for system in range(len(SYSTEMS)):
        acc = None
        for vessel in sorted({s[1] for s in segs if s[0] == system}):
            best = None
            for s in (s for s in segs if s[0] == system and s[1] == vessel):
                _, _, _, a, b, ra, rb, wa, wb = s
                ab = b - a
                len2 = ab @ ab
                t = np.clip((pts - a) @ ab / len2, 0, 1) if len2 > 1e-10 else np.zeros(len(pts))
                r = ra + t * (rb - ra)
                d = np.linalg.norm(pts - (a + t[:, None] * ab), axis=1) - r
                cand = np.stack([d, wa + t * (wb - wa), r], 1)
                best = cand if best is None else np.where((cand[:, :1] < best[:, :1]), cand, best)
            if acc is None:
                acc = best
                continue
            k = blend * np.minimum(acc[:, 2], best[:, 2])
            h = np.clip(0.5 + 0.5 * (best[:, 0] - acc[:, 0]) / k, 0, 1)
            d = best[:, 0] * (1 - h) + acc[:, 0] * h - k * h * (1 - h)
            w = best[:, 1] * (1 - h) + acc[:, 1] * h
            r = best[:, 2] * (1 - h) + acc[:, 2] * h
            acc = np.stack([d, w, r], 1)
        if acc is not None:
            dist[:, system] = np.minimum(acc[:, 0], reach)
            wall[:, system] = acc[:, 1]
    return dist, wall


def gpu_distance(graph, points, **kw):
    sdf = GraphSDF(graph, device=DEVICE, **kw)
    r = sdf.distance(np.asarray(points, np.float32))
    return sdf, r.distance.cpu().numpy(), r.wall_mm.cpu().numpy(), r.segment.cpu().numpy()


def random_graph(seed=0):
    """Five systems, branches at junctions, varying radius: a generic test of the kernel."""
    rng = np.random.default_rng(seed)
    b = GraphBuilder()
    for k, system in enumerate(SYSTEMS):
        origin = rng.uniform(-8, 8, 3)
        direction = rng.normal(size=3)
        direction /= np.linalg.norm(direction)
        pts = [origin]
        for _ in range(25):
            direction = direction + 0.25 * rng.normal(size=3)
            direction /= np.linalg.norm(direction)
            pts.append(pts[-1] + direction)
        nodes = b.add(f"{system}0", system, pts, np.linspace(2.5, 1.2, 26) + 0.3 * k, 0.4 + 0.2 * k)
        for j in (6, 14):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d)
            branch = [pts[j] + d * 0.8 * (m + 1) for m in range(12)]
            b.add(
                f"{system}{j}",
                system,
                branch,
                1.0 + 0.1 * j / 14,
                0.3,
                attach=nodes[j],
                parent_vessel=f"{system}0",
            )
    return b.build()


def near_points(graph, n, spread=4.0, seed=1):
    rng = np.random.default_rng(seed)
    return graph.position_mm[rng.integers(0, graph.n_nodes, n)] + rng.normal(size=(n, 3)) * spread


# ------------------------------------------------------------------------ format
def test_round_trip_and_checksum(tmp_path):
    g = y_bifurcation()
    b = GraphBuilder()
    nodes = b.add("ao", "aorta", line([0, 0, 0], [0, 0, 20]), 3.0, 2.0)
    b.port("aortic", nodes[0], [0, 0, 1], 3.0, 80.0)
    g = b.build()
    g.provenance["note"] = "unit"
    manifest_path = g.save(tmp_path)
    back = VesselGraph.load(tmp_path)
    for name in ("position_mm", "radius_mm", "wall_mm", "parent", "vessel", "origin"):
        assert np.array_equal(getattr(g, name), getattr(back, name))
        assert getattr(back, name).dtype == getattr(g, name).dtype
    assert back.vessels == g.vessels and back.ports == g.ports and back.provenance == g.provenance
    manifest = json.loads(manifest_path.read_text())
    assert manifest["format"] == "vessel-graph-v1" and len(manifest["arrays_sha256"]) == 64
    assert manifest["systems"]["aorta"] == [
        labels.VESSEL_LUMENS["aorta"],
        labels.VESSEL_WALLS["aorta"],
    ]
    assert VesselGraph.load(tmp_path / ARRAYS_FILE).n_nodes == g.n_nodes

    arrays = dict(np.load(tmp_path / ARRAYS_FILE))
    arrays["radius_mm"] = arrays["radius_mm"] + np.float32(0.01)
    np.savez_compressed(tmp_path / ARRAYS_FILE, **arrays)
    with pytest.raises(ValueError, match="sha256"):
        VesselGraph.load(tmp_path)
    manifest.pop("arrays_sha256")
    (tmp_path / MANIFEST_FILE).write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum"):
        VesselGraph.load(tmp_path)


def test_validation_rejects_bad_graphs():
    base = cylinder(length=5)
    kw = {
        k: getattr(base, k)
        for k in ("position_mm", "radius_mm", "wall_mm", "parent", "vessel", "origin")
    }
    vessels = [Vessel("v", "aorta")]

    def make(**change):
        return VesselGraph(**{"vessels": vessels, **kw, **change})

    def with_port(node):
        return make(ports=[Port("aortic", node, (0, 0, 1), 3.0, 80.0)])

    with pytest.raises(ValueError, match="parent index"):
        make(parent=np.array([1, 0, 1, 2, 3, 4]))
    with pytest.raises(ValueError, match="radius"):
        make(radius_mm=np.where(np.arange(6) == 3, -1.0, 3.0))
    with pytest.raises(ValueError, match="radius"):
        make(radius_mm=np.where(np.arange(6) == 3, np.nan, 3.0))
    with pytest.raises(ValueError, match="unknown system"):
        make(vessels=[Vessel("v", "coronary")])
    with pytest.raises(ValueError, match="vessel index"):
        make(vessel=np.ones(6))
    with pytest.raises(ValueError, match="not a vessel end"):
        with_port(2)
    with pytest.raises(ValueError, match="does not exist"):
        with_port(9)
    assert with_port(5).port("aortic").node == 5


def test_system_codes_come_from_labels():
    assert tuple(labels.VESSEL_LUMENS) == SYSTEMS


# ------------------------------------------------------------------ signed distance
@cuda
def test_cylinder_distance_is_exact_and_matches_oracle():
    g = cylinder(length=40, radius=3.0, wall=1.0)
    rng = np.random.default_rng(3)
    pts = np.column_stack(
        [rng.uniform(-6, 6, 4000), rng.uniform(-6, 6, 4000), rng.uniform(4, 36, 4000)]
    )
    sdf, d, w, _ = gpu_distance(g, pts)
    rho = np.linalg.norm(pts[:, :2], axis=1)
    inside = rho - 3.0 < sdf.reach_mm - 1e-3
    assert np.abs(d[inside, 0] - (rho - 3.0)[inside]).max() < 2e-5
    assert np.allclose(w[inside, 0], 1.0)
    ref, _ = oracle(g, pts, sdf.reach_mm)
    assert np.abs(d[:, 0] - ref[:, 0]).max() < 2e-5
    assert (d[:, 1:] == sdf.reach_mm).all()


@cuda
def test_cone_distance_matches_oracle_and_taper():
    g = cone(length=40, r0=4.0, r1=2.0)
    rng = np.random.default_rng(4)
    pts = np.column_stack(
        [rng.uniform(-6, 6, 4000), rng.uniform(-6, 6, 4000), rng.uniform(2, 38, 4000)]
    )
    sdf, d, _, _ = gpu_distance(g, pts)
    ref, _ = oracle(g, pts, sdf.reach_mm)
    assert np.abs(d[:, 0] - ref[:, 0]).max() < 3e-5
    # on the taper the lumen radius at height z is 4 - z/20: the surface lies there
    z = np.array([5.0, 20.0, 35.0])
    on = np.column_stack([4.0 - z / 20, 0 * z, z])
    d_on = sdf.distance(on.astype(np.float32)).distance[:, 0].cpu().numpy()
    assert np.abs(d_on).max() < 5e-3  # cone slope 0.05: the distance is exact up to slope^2


@cuda
def test_torus_arc_has_no_gap_along_the_bend():
    g = torus_arc(major=20.0, radius=3.0, sweep=np.pi)
    rng = np.random.default_rng(5)
    phi = rng.uniform(0.05, np.pi - 0.05, 6000)
    rho = rng.uniform(0, 5, 6000)
    psi = rng.uniform(0, 2 * np.pi, 6000)
    ring = 20.0 + rho * np.cos(psi)
    pts = np.column_stack([ring * np.cos(phi), ring * np.sin(phi), rho * np.sin(psi)])
    sdf, d, _, _ = gpu_distance(g, pts)
    exact = rho - 3.0
    near = np.abs(exact) < sdf.reach_mm - 0.1
    assert np.abs(d[near, 0] - exact[near]).max() < 0.02  # chord sag of 1 mm nodes on R = 20
    assert (d[exact < -0.05, 0] < 0).all()  # no gap inside the tube


@cuda
def test_bifurcation_is_one_lumen_without_interior_wall_or_crease():
    g = y_bifurcation(r_trunk=4.0, r_a=3.0, r_b=2.0, wall=1.0)
    sdf = GraphSDF(g, device=DEVICE, cell_mm=2.0)
    h = 0.25
    axis = np.arange(-12.0, 12.0 + h, h)
    gx, gy, gz = np.meshgrid(
        axis, axis[(abs(axis) <= 7.5)], np.arange(-12.0, 14.0, h), indexing="ij"
    )
    pts = np.stack([gx, gy, gz], -1).reshape(-1, 3).astype(np.float32)
    code, _ = sdf.classify(pts)
    code = code.cpu().numpy().reshape(gx.shape)
    lumen = code == labels.VESSEL_LUMENS["pulmonary_artery"]
    _, n = ndimage.label(lumen)
    assert n == 1
    # the trunk section is one open disc up to the split: no wall inside it
    trunk_rho = np.hypot(gx, gy)
    section = (gz < -0.25) & (gz > -12) & (trunk_rho < 3.7)
    assert lumen[section].all()
    # the crotch between the branches: the segment from the trunk end to each branch axis
    for direction in ([np.sin(0.5236), 0, np.cos(0.5236)], [-np.sin(0.5236), 0, np.cos(0.5236)]):
        path = np.array(direction) * np.linspace(0, 8, 200)[:, None]
        path = np.vstack([path, [[0, 0, z] for z in np.linspace(-8, 0, 100)]]).astype(np.float32)
        assert (sdf.classify(path)[0] == labels.VESSEL_LUMENS["pulmonary_artery"]).all().item()
    # continuity: no step along random short lines (Lipschitz about one)
    rng = np.random.default_rng(6)
    start = rng.uniform(-6, 6, (20000, 3)) * [1, 0.5, 1]
    step = rng.normal(size=(20000, 3))
    step *= 0.01 / np.linalg.norm(step, axis=1, keepdims=True)
    d0 = sdf.distance(start.astype(np.float32)).distance[:, 1].cpu().numpy()
    d1 = sdf.distance((start + step).astype(np.float32)).distance[:, 1].cpu().numpy()
    near = np.abs(d0) < 1.5
    assert near.sum() > 5000
    assert np.abs(d1 - d0)[near].max() < 0.01 * 1.2


@cuda
def test_gpu_matches_fp64_oracle_on_random_multi_system_graph():
    g = random_graph()
    pts = near_points(g, 20000)
    sdf, d, w, seg = gpu_distance(g, pts)
    ref, ref_w = oracle(g, pts, sdf.reach_mm)
    live = ref < sdf.reach_mm - 1e-3
    assert live.any()
    assert np.abs(d - ref)[live].max() < 5e-5
    assert np.abs(w - ref_w)[live].max() < 5e-4
    assert (seg[live] >= 0).all()
    # classification: equal except within the numerical tolerance of an interface
    code, _ = sdf.classify(pts)
    rc, _ = classify(
        torch.as_tensor(ref, device=DEVICE).float(), torch.as_tensor(ref_w, device=DEVICE).float()
    )
    differ = (code != rc).cpu().numpy()
    margin = np.minimum(np.abs(ref).min(1), np.abs(ref - ref_w).min(1))
    assert differ.sum() <= 3 and (margin[differ] < 1e-4).all()
    assert set(np.unique(code.cpu().numpy())) <= {
        0,
        *labels.VESSEL_LUMENS.values(),
        *labels.VESSEL_WALLS.values(),
    }


@cuda
def test_far_points_return_the_reach_without_a_segment():
    g = cylinder()
    sdf = GraphSDF(g, device=DEVICE)
    far = np.array([[100.0, 0, 20], [0, 0, 500], [-300, 5, -9]], np.float32)
    r = sdf.distance(far)
    assert (r.distance == sdf.reach_mm).all() and (r.segment == -1).all()
    code, system = sdf.classify(far)
    assert (code == 0).all() and (system == -1).all()
    assert sdf.distance(np.zeros((0, 3), np.float32)).distance.shape == (0, len(SYSTEMS))


@cuda
def test_a_wall_is_written_after_every_lumen_and_separates_overlapping_vessels():
    b = GraphBuilder()
    b.add("ao", "aorta", line([0, 0, 0], [0, 0, 30]), 3.0, 2.0)
    b.add("pa", "pulmonary_artery", line([4.5, 0, 0], [4.5, 0, 30]), 2.0, 1.2)
    sdf = GraphSDF(b.build(), device=DEVICE)
    # x = 3.5 is in the aortic wall (0.5 mm out) and in the pulmonary lumen (1 mm in): the wall
    # wins, the pulmonary lumen is pinched; x = 1 is aortic lumen, x = -4 aortic wall
    code, _ = sdf.classify(np.array([[3.5, 0, 15], [-4.0, 0, 15], [1.0, 0, 15]], np.float32))
    assert code.tolist() == [
        labels.VESSEL_WALLS["aorta"],
        labels.VESSEL_WALLS["aorta"],
        labels.VESSEL_LUMENS["aorta"],
    ]
    # along the line through both axes the two bloods never meet: a wall lies between them
    xs = np.linspace(-1.0, 7.0, 321, dtype=np.float32)
    along, _ = sdf.classify(np.stack([xs, np.zeros_like(xs), np.full_like(xs, 15.0)], axis=1))
    along = along.tolist()
    ao, pa = labels.VESSEL_LUMENS["aorta"], labels.VESSEL_LUMENS["pulmonary_artery"]
    assert ao in along and pa in along
    runs = [c for k, c in enumerate(along) if k == 0 or c != along[k - 1]]
    for left, right in itertools.pairwise(runs):
        assert {left, right} != {ao, pa}


@cuda
def test_voxel_coverage_matches_analytic_volumes():
    g = cylinder(length=40, radius=3.0, wall=1.0)
    sdf = GraphSDF(g, device=DEVICE)
    h = 1.0
    ax = np.arange(-6.5, 6.5, h)
    az = np.arange(8.0, 32.0, h)  # away from the caps
    c = np.stack(np.meshgrid(ax, ax, az, indexing="ij"), -1).reshape(-1, 3) + 0.5
    lumen, wall = sdf.voxel_coverage(c, h, subsamples=5)
    length = len(az) * h
    assert lumen[:, 0].sum().item() == pytest.approx(np.pi * 9 * length, rel=0.01)
    assert wall[:, 0].sum().item() == pytest.approx(np.pi * (16 - 9) * length, rel=0.02)
    assert (lumen + wall).max().item() <= 1.0 + 1e-6
    assert (lumen[:, 1:] == 0).all()


# --------------------------------------------------------------------- attachment
def arch_graph(radius=12.0, anchor=80.0, major=50.0):
    t = np.linspace(0, 3.0, int(major * 3.0) + 1)
    b = GraphBuilder()
    nodes = b.add(
        "arc",
        "aorta",
        np.stack([major * np.cos(t) - major, major * np.sin(t), 0 * t], 1),
        radius,
        2.0,
    )
    b.port("aortic", nodes[0], [0, 1, 0], radius, anchor)
    return b.build()


def test_port_lands_on_target_and_far_nodes_do_not_move():
    g = arch_graph()
    field = AttachmentField(g)
    rng = np.random.default_rng(7)
    for _ in range(10):
        axis = rng.normal(size=3)
        rot = Rotation.from_rotvec(
            axis / np.linalg.norm(axis) * np.deg2rad(rng.uniform(5, 50))
        ).as_matrix()
        shift = rng.normal(size=3)
        shift *= rng.uniform(5, 30) / np.linalg.norm(shift)
        scale = rng.uniform(0.8, 1.3)
        out, audit = field.deform([PortMotion("aortic", rot, shift, scale)])
        x0, x1 = g.position_mm.astype(np.float64), out.position_mm.astype(np.float64)
        assert np.abs(x1[0] - (x0[0] + shift)).max() < 2e-5
        assert out.radius_mm[0] == pytest.approx(g.radius_mm[0] * scale, rel=1e-6)
        s = g.arclength_from(0)
        far = s >= 80.0
        assert far.any() and np.array_equal(out.position_mm[far], g.position_mm[far])
        assert np.array_equal(out.radius_mm[far], g.radius_mm[far])
        assert np.array_equal(out.wall_mm, g.wall_mm)
        # the axis leaving the port turns with the port rotation
        tangent = (x1[1] - x1[0]) / np.linalg.norm(x1[1] - x1[0])
        assert tangent @ (rot @ np.array(g.port("aortic").axis)) > 0.997
        assert audit.injective and not audit.kink and audit.min_length_ratio > 0.3


def test_motion_from_frames_and_to_stub():
    g = arch_graph()
    stub_pos, stub_axis = np.array([5.0, -3.0, 2.0]), np.array([1.0, 0.0, 1.0]) / np.sqrt(2)
    m = PortMotion.to_stub(g, "aortic", stub_pos, stub_axis, 10.0)
    out, _ = AttachmentField(g).deform([m])
    assert np.allclose(out.position_mm[0], stub_pos, atol=2e-5)
    assert out.radius_mm[0] == pytest.approx(10.0, rel=1e-6)
    assert np.allclose(m.rotation @ np.array(g.port("aortic").axis), stub_axis, atol=1e-9)
    frames = PortMotion.from_frames(
        "aortic",
        [0, 0, 0],
        np.eye(3),
        [1, 2, 3],
        Rotation.from_euler("z", 30, degrees=True).as_matrix(),
    )
    assert np.allclose(frames.translation, [1, 2, 3]) and np.allclose(
        np.linalg.det(frames.rotation), 1
    )
    assert np.allclose(rotation_between([0, 0, 1], [0, 0, -1]) @ [0, 0, 1], [0, 0, -1])


def test_no_kink_over_the_stated_range():
    g = arch_graph(radius=12.0, anchor=80.0)
    field = AttachmentField(g)
    rng = np.random.default_rng(8)
    worst_bend, worst_ratio = np.inf, np.inf
    for _ in range(80):
        axis = rng.normal(size=3)
        rot = Rotation.from_rotvec(
            axis / np.linalg.norm(axis) * np.deg2rad(rng.uniform(0, 50))
        ).as_matrix()
        shift = rng.normal(size=3)
        shift *= rng.uniform(0, 30) / np.linalg.norm(shift)
        _, audit = field.deform([PortMotion("aortic", rot, shift, 1.0)])
        assert audit.injective and not audit.kink
        worst_bend = min(worst_bend, audit.min_bend_over_radius)
        worst_ratio = min(worst_ratio, audit.min_length_ratio)
    assert worst_bend > 1.0 and worst_ratio > 0.4
    assert bend_over_radius(g).min() == pytest.approx(50.0 / 12.0, rel=0.02)


def test_two_ports_blend_continuously_and_keep_their_own_motion():
    b = GraphBuilder()
    nodes = b.add("v", "pulmonary_vein", line([0, 0, 0], [0, 0, 40]), 3.0, 1.0)
    b.port("pv_rs", nodes[0], [0, 0, 1], 3.0, 30.0)
    b.port("pv_ri", nodes[-1], [0, 0, -1], 3.0, 30.0)
    g = b.build()
    field = AttachmentField(g)
    up, down = np.array([0, 0, 0.0]), np.array([4.0, 0, 0])
    out, audit = field.deform(
        [
            PortMotion("pv_rs", np.eye(3), up + np.array([0, 5, 0.0]), 1.0),
            PortMotion("pv_ri", np.eye(3), down, 1.5),
        ]
    )
    assert np.allclose(out.position_mm[0], [0, 5, 0], atol=1e-5)
    assert np.allclose(out.position_mm[-1], [4, 0, 40], atol=1e-5)
    assert out.radius_mm[0] == pytest.approx(3.0) and out.radius_mm[-1] == pytest.approx(
        4.5, rel=1e-6
    )
    # in the overlap (nodes 10..30) the shift lies between the two port shifts, without jumps
    shift = out.position_mm - g.position_mm
    assert np.abs(np.diff(shift, axis=0)).max() < 1.0 and audit.injective
    assert (
        smooth_decay(0.0, 30.0) == 1.0
        and smooth_decay(30.0, 30.0) == 0.0
        and smooth_decay(np.inf, 30.0) == 0.0
    )
    with pytest.raises(KeyError):
        field.deform([PortMotion.identity("svc")])


# ---------------------------------------------------------------------- clearance
def converging_pair(port_gap=14.0, final_gap=6.5, hold_ports=True):
    b = GraphBuilder()
    a = b.add("ao", "aorta", line([0, 0, 0], [0, 0, 60]), 3.0, 2.0)
    pa = np.concatenate(
        [
            line([port_gap, 0, 0], [port_gap, 0, 10]),
            line([port_gap, 0, 10], [final_gap, 0, 25])[1:],
            line([final_gap, 0, 25], [final_gap, 0, 60])[1:],
        ]
    )
    p = b.add("pa", "pulmonary_artery", pa, 2.0, 1.2)
    if hold_ports:
        b.port("aortic", a[0], [0, 0, 1], 3.0, 40.0)
        b.port("pulmonary", p[0], [0, 0, 1], 2.0, 40.0)
    return b.build()


def audit_smooth(graph):
    return bend_over_radius(graph).min() > 1.0


# ---------------------------------------------------------------------- surfaces
@cuda
@pytest.mark.parametrize("level", ["lumen", "wall"])
def test_bifurcation_surface_is_closed_and_follows_the_distance(level):
    g = y_bifurcation()
    mesh = extract_surface(g, "pulmonary_artery", level, spacing_mm=0.5, device=DEVICE)
    assert mesh.watertight and mesh.euler_characteristic == 2  # one closed sphere-like surface
    assert mesh.volume_mm3() > 0
    err = surface_error(mesh, g, "pulmonary_artery", level, device=DEVICE)
    assert err["vertex_max_mm"] < 1e-3 and err["face_max_mm"] < 0.06
    assert mesh.vertices.shape[0] > 10000


@cuda
def test_cylinder_surface_area_and_volume_match_the_capsule():
    g = cylinder(length=40, radius=3.0, wall=1.0)
    mesh = extract_surface(g, "aorta", "lumen", spacing_mm=0.4, device=DEVICE)
    r, length = 3.0, 40.0
    assert mesh.watertight and mesh.euler_characteristic == 2
    assert mesh.area_mm2() == pytest.approx(2 * np.pi * r * length + 4 * np.pi * r**2, rel=0.01)
    assert mesh.volume_mm3() == pytest.approx(
        np.pi * r**2 * length + 4 / 3 * np.pi * r**3, rel=0.01
    )
    wall = extract_surface(g, "aorta", "wall", spacing_mm=0.4, device=DEVICE)
    assert wall.volume_mm3() > mesh.volume_mm3()
    empty = extract_surface(g, "ivc", "lumen", spacing_mm=0.5, device=DEVICE)
    assert len(empty.triangles) == 0


@cuda
def test_a_vein_and_an_artery_are_never_face_to_face_at_the_audit_raster():
    from cardioforger.anatomy.vessel_sdf import separate_circuits

    b = GraphBuilder()
    b.add("pv", "pulmonary_vein", line([0, 0, 0], [0, 0, 30]), 2.0, 0.0)  # a vein: no wall band
    b.add("pa", "pulmonary_artery", line([4.2, 0, 0], [4.2, 0, 30]), 2.0, 0.0)  # no wall either
    b.add(
        "ao", "aorta", line([0, 6.5, 0], [0, 6.5, 30]), 2.0, 0.0
    )  # the left circuit beside the vein
    sdf = GraphSDF(b.build(), device=DEVICE)

    def classify(points):
        return sdf.classify(points.cpu().numpy())

    x = np.arange(-4.0, 9.0, 0.5, dtype=np.float32)
    pts = torch.as_tensor(
        np.stack([x, np.zeros_like(x), np.full_like(x, 15.0)], axis=1), device=DEVICE
    )
    code, _ = separate_circuits(classify, pts, *classify(pts))
    code = code.tolist()
    side = {labels.VESSEL_LUMENS["pulmonary_vein"]: 0, labels.VESSEL_LUMENS["aorta"]: 0}
    side[labels.VESSEL_LUMENS["pulmonary_artery"]] = 1
    for first, second in itertools.pairwise(code):
        assert not (first in side and second in side and side[first] != side[second])
    assert labels.VESSEL_LUMENS["pulmonary_vein"] in code
    assert labels.VESSEL_LUMENS["pulmonary_artery"] in code
    assert labels.VESSEL_WALLS["pulmonary_vein"] in code  # the vein's wall class stands between
    # the same circuit may touch itself: the vein and the aorta along y keep their lumens
    y = np.arange(-1.0, 8.0, 0.5, dtype=np.float32)
    along = torch.as_tensor(
        np.stack([np.zeros_like(y), y, np.full_like(y, 15.0)], axis=1), device=DEVICE
    )
    kept, _ = separate_circuits(classify, along, *classify(along))
    assert labels.VESSEL_LUMENS["aorta"] in kept.tolist()


def test_a_field_that_jumps_to_its_reach_beside_a_lumen_still_gets_its_wall():
    import torch

    from cardioforger.anatomy.vessel_sdf import separate_circuits

    pa, pv = labels.VESSEL_LUMENS["pulmonary_artery"], labels.VESSEL_LUMENS["pulmonary_vein"]

    def classify(points):  # the artery below x = 0, the vein from x = 0.5: nothing between
        x = points[:, 0]
        code = torch.where(x < 0.0, pa, torch.where(x >= 0.5, pv, 0)).to(torch.int32)
        system = torch.where(x < 0.0, 1, torch.where(x >= 0.5, 2, -1)).to(torch.int8)
        return code, system

    x = torch.arange(-2.0, 3.0, 0.5)
    pts = torch.stack([x, torch.zeros_like(x), torch.zeros_like(x)], dim=1)
    code, _ = separate_circuits(classify, pts, *classify(pts))
    codes = code.tolist()
    first_pa = max(i for i, c in enumerate(codes) if c == pa)
    first_pv = min(i for i, c in enumerate(codes) if c == pv)
    assert first_pv - first_pa >= 3  # 1 mm of wall on each side of the 0.5 mm gap
    assert labels.VESSEL_WALLS["pulmonary_artery"] in codes
    assert labels.VESSEL_WALLS["pulmonary_vein"] in codes
