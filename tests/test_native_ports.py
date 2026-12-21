"""Native ports: rims from the case topology, frames and motions of a known synthetic motion."""

import itertools
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy.spatial.transform import Rotation
from vessel_graph_support import GraphBuilder, line

from cardioforger.anatomy import native_ports as npt
from cardioforger.anatomy.vessel_attachment import AttachmentField
from cardioforger.anatomy.vessel_graph import PORT_NAMES

M = 12  # nodes per ring
BAND = 0.001
EQUIVALENT = np.sqrt(M * np.sin(2 * np.pi / M) / (2 * np.pi))
"""Area-equivalent radius of a regular M-gon with circumradius 1."""
cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")

CASE = Path("/nonexistent/external-fixture")
RUN = Path("/nonexistent/external-fixture")
COPY = Path("/nonexistent/external-fixture")
needs_case = pytest.mark.skipif(
    not (CASE / "case.npz").exists() or not (RUN / "beat-manifest.json").exists(),
    reason="the external root12 case and healthy run are not available",
)
needs_copy = pytest.mark.skipif(
    not (COPY / "mechanics/case.npz").exists() or not (RUN / "beat-manifest.json").exists(),
    reason="the external 0.90 heart copy is not available",
)


# ------------------------------------------------------------------ synthetic native mesh
def frame_of(axis):
    axis = np.asarray(axis, float) / np.linalg.norm(axis)
    helper = np.eye(3)[np.argmin(np.abs(axis))]
    u = np.cross(axis, helper)
    u /= np.linalg.norm(u)
    return u, np.cross(axis, u), axis


class Synthetic:
    """Eight tubes in one tetra mesh: six solid vein stubs (label 39, each with a label 38 slab
    on its proximal side) and two hollow roots (label 40) with their lumen disc surfaces."""

    def __init__(self):
        self.nodes, self.cells, self.labels = [], [], []
        self.pieces = {}
        self.cavity = {}
        self.lumens = {}

    def add(self, points):
        first = sum(len(p) for p in self.nodes)
        self.nodes.append(np.asarray(points, float))
        return np.arange(first, first + len(points))

    def extrude(self, triangles, layers, label):
        """Kuhn split of each triangular prism between consecutive layers (conforming)."""
        for lo, hi in itertools.pairwise(layers):
            for tri in triangles:
                p, q, r = sorted(tri)
                self.cells += [
                    [lo[p], lo[q], lo[r], hi[r]],
                    [lo[p], lo[q], hi[q], hi[r]],
                    [lo[p], hi[p], hi[q], hi[r]],
                ]
                self.labels += [label] * 3

    def vein(self, name, chamber, opening, axis, radius, length=0.02, nz=2, back=0.004):
        u, v, a = frame_of(axis)
        angle = 2 * np.pi * np.arange(M) / M
        ring = lambda s, r: (  # noqa: E731
            np.asarray(opening)[None]
            + s * a[None]
            + r * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
        )
        section = lambda s: np.vstack([np.asarray(opening) + s * a, ring(s, radius)])  # noqa: E731
        tris = [(0, 1 + i, 1 + (i + 1) % M) for i in range(M)]
        stub = [self.add(section(length * k / nz)) for k in range(nz + 1)]
        slab = [self.add(section(-back)), stub[0]]
        self.extrude(tris, stub, 39)
        self.extrude(tris, slab, 38)
        # a cavity triangle just behind the opening so that the nearest chamber is this one
        c = np.asarray(opening) - (back + 0.002) * a
        self.cavity.setdefault(chamber, []).append(self.add([c, c + 0.002 * u, c + 0.002 * v]))
        self.pieces[name] = (np.asarray(opening, float), a, radius, length)

    def root(self, name, chamber, base, axis, r_in, r_out, length=0.04, nz=4):
        u, v, a = frame_of(axis)
        angle = 2 * np.pi * np.arange(M) / M
        d = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
        base = np.asarray(base, float)
        layer = lambda s: np.vstack(  # noqa: E731
            [base + s * a + r_in * d, base + s * a + r_out * d]
        )
        tris = []
        for i in range(M):
            j = (i + 1) % M
            tris += [(i, j, M + j), (i, M + j, M + i)]
        layers = [self.add(layer(length * k / nz)) for k in range(nz + 1)]
        self.extrude(tris, layers, 40)
        lateral = []
        for lo, hi in itertools.pairwise(layers):
            for i in range(M):
                j = (i + 1) % M
                lateral += [[lo[i], lo[j], hi[j]], [lo[i], hi[j], hi[i]]]
        centre = lambda s: self.add([base + s * a])[0]  # noqa: E731
        c0, c1 = centre(0.0), centre(length)
        disc = lambda ring, c: [[c, ring[i], ring[(i + 1) % M]] for i in range(M)]  # noqa: E731
        self.lumens[name] = SimpleNamespace(
            distal_triangles=np.array(disc(layers[-1][:M], c1)),
            proximal_triangles=np.array(disc(layers[0][:M], c0)),
            lateral_triangles=np.array(lateral),
        )
        self.pieces[name] = (base, a, r_in, length, r_out)
        # a ventricular cavity triangle at the base fixes the chamber centroid
        self.cavity.setdefault(chamber, []).append(
            self.add([base - 0.01 * a, base - 0.01 * a + 0.002 * u, base - 0.01 * a + 0.002 * v])
        )

    def finish(self):
        for k in ("RA", "LA", "LV", "RV"):
            if isinstance(self.cavity[k], list):
                ids = np.concatenate(self.cavity[k]).reshape(-1, 3)
                self.cavity[k] = ids
        nodes = np.vstack(self.nodes)
        return nodes


def build():
    s = Synthetic()
    s.vein("svc", "RA", (-0.030, 0.0, 0.030), (0.05, 0.0, 1.0), 0.008)
    s.vein("ivc", "RA", (-0.030, 0.0, 0.010), (0.0, -0.08, -1.0), 0.010)
    s.vein("pv_rs", "LA", (-0.020, 0.045, 0.030), (-1.0, 0.3, 0.2), 0.006)
    s.vein("pv_ri", "LA", (-0.020, 0.045, 0.010), (-1.0, 0.2, -0.3), 0.006)
    s.vein("pv_ls", "LA", (0.020, 0.045, 0.030), (1.0, 0.3, 0.2), 0.006)
    s.vein("pv_li", "LA", (0.020, 0.045, 0.010), (1.0, 0.2, -0.3), 0.006)
    s.root("aortic", "LV", (0.030, -0.005, -0.020), (0.1, 0.0, 1.0), 0.011, 0.013)
    s.root("pulmonary", "RV", (0.000, -0.030, -0.020), (0.0, -0.1, 1.0), 0.012, 0.0138)
    # ventricles: cavity triangles must not disturb the artery chambers above (they are the
    # LV/RV cavities themselves; RA/LA cavities are the ones behind the venous openings)
    nodes = s.finish()
    cells = np.array(s.cells)
    labels = np.array(s.labels)
    return s, nodes, cells, labels


def define(s, nodes, cells, labels, band=BAND):
    return npt.define_ports(
        cells, labels, nodes, s.cavity, s.lumens, wall_band_m=band, ostium_spec=None
    )


def move_ports(s, nodes, motions):
    """Nodes after a per-port similarity: ``x -> c0 + R (radial_scale about the axis through c0 +
    axial part) + t`` applied to all nodes of the port's tube (independent components)."""
    out = nodes.copy()
    for name, (rot, shift, scale) in motions.items():
        info = s.pieces[name]
        members = s.members[name]
        axis = info[1]
        c0 = ports_rest_centre(s, name)
        rel = nodes[members] - c0
        axial = (rel @ axis)[:, None] * axis
        moved = axial + scale * (rel - axial)
        out[members] = c0 + moved @ rot.T + shift
    return out


def ports_rest_centre(s, name):
    return s.rest_centres[name]


def prepare(s, nodes, cells, labels, band=BAND):
    """Port set plus per-port node membership and rest centers on ``s``."""
    ports = define(s, nodes, cells, labels, band)
    s.members = {}
    s.rest_centres = {}
    n = len(nodes)
    for sec in ports.sections:
        s.rest_centres[sec.name] = nodes[sec.rim_nodes].mean(0)
    _, comp = npt._components(cells, n)
    comp_of_node = np.full(n, -1)
    for c, comp_id in zip(cells, comp, strict=True):
        comp_of_node[c] = comp_id
    for sec in ports.sections:
        s.members[sec.name] = np.nonzero(comp_of_node == comp_of_node[sec.rim_nodes[0]])[0]
    return ports


def measure(ports, trajectory, reference, device="cpu"):
    return ports.measure(ports.select(trajectory), ports.select(reference), device=device)


# ------------------------------------------------------------------ definition
def test_definition_finds_rims_names_and_chambers():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    assert ports.names == PORT_NAMES
    for sec in ports.sections:
        origin, axis, _, length = s.pieces[sec.name][:4]
        assert len(sec.rim_nodes) == M and len(sec.rim_edges) == M
        centre = nodes[sec.rim_nodes].mean(0)
        end = origin + length * axis
        assert np.linalg.norm(centre - end) < 1e-12
        assert sec.direction @ axis > 0.999  # away from the heart
        assert sec.chamber == {"aortic": "LV", "pulmonary": "RV"}.get(
            sec.name, "RA" if sec.name in ("svc", "ivc") else "LA"
        )
    assert ports.section("aortic").source == "lumen" and ports.section("svc").source == "outer"
    assert len(ports.section("aortic").annulus_faces) == 2 * M and not len(
        ports.section("svc").annulus_faces
    )


def test_radius_wall_and_axis_at_rest():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    fr = measure(ports, nodes[None], nodes)
    for j, name in enumerate(PORT_NAMES):
        origin, axis, radius, length = s.pieces[name][:4]
        d = fr.data
        assert np.allclose(d["axes"][0, j, :, 2].numpy(), axis / np.linalg.norm(axis), atol=1e-12)
        assert np.allclose(d["centre"][0, j].numpy(), origin + length * axis, atol=1e-12)
        assert abs(float(d["ellipticity"][0, j]) - 1.0) < 1e-6
        assert float(d["planarity_rms"][0, j]) < 1e-12 and float(d["residual_rigid"][0, j]) < 1e-12
        if name in ("aortic", "pulmonary"):
            r_in, r_out = s.pieces[name][2], s.pieces[name][4]
            assert abs(float(d["radius_lumen"][0, j]) - EQUIVALENT * r_in) < 1e-12
            assert abs(float(d["wall"][0, j]) - EQUIVALENT * (r_out - r_in)) < 1e-12
        else:  # rim on the outer wall: lumen radius is the rim radius minus the declared band
            assert abs(float(d["radius_rim"][0, j]) - EQUIVALENT * radius) < 1e-12
            assert abs(float(d["radius_lumen"][0, j]) - (EQUIVALENT * radius - BAND)) < 1e-12
            assert float(d["wall"][0, j]) == BAND
        # axes are a right-handed orthonormal frame
        e = d["axes"][0, j].numpy()
        assert np.allclose(e.T @ e, np.eye(3), atol=1e-12) and np.linalg.det(e) > 0


def random_motion(rng, scale_range=(0.9, 1.15)):
    rot = Rotation.from_rotvec(rng.normal(size=3) * 0.15).as_matrix()
    return rot, rng.normal(size=3) * 0.004, float(rng.uniform(*scale_range))


def test_known_rigid_motion_and_pulsation_are_recovered():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    rng = np.random.default_rng(3)
    motions = {name: random_motion(rng) for name in PORT_NAMES}
    moved = move_ports(s, nodes, motions)
    fr = measure(ports, moved[None], nodes)
    arrays = fr.motion_arrays()
    for j, name in enumerate(PORT_NAMES):
        rot, shift, scale = motions[name]
        assert np.allclose(arrays["rotation"][0, j].numpy(), rot, atol=1e-9)
        assert np.allclose(arrays["translation"][0, j].numpy(), shift, atol=1e-9)
        r0 = float(fr.reference["radius_lumen"][j])
        r_rim = float(fr.reference["radius_rim"][j])
        expect = (
            scale if name in ("aortic", "pulmonary") else (scale * r_rim - BAND) / (r_rim - BAND)
        )
        assert abs(float(arrays["radius_scale"][0, j]) - expect) < 1e-9
        assert abs(float(fr.data["radius_lumen"][0, j]) / r0 - expect) < 1e-9
        # rigid fit of a rigid motion plus radial pulsation leaves no residual beyond the pulsation
        assert float(fr.data["residual_rigid_scaled"][0, j]) < 1e-10
        # objects carry the same numbers
        motion = fr.motions(0)[j]
        assert motion.port == name and np.allclose(motion.rotation, rot, atol=1e-9)


def test_twist_and_swing_are_separated():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    j = PORT_NAMES.index("ivc")
    axis = s.pieces["ivc"][1] / np.linalg.norm(s.pieces["ivc"][1])
    twist = Rotation.from_rotvec(np.radians(25.0) * axis).as_matrix()
    perp = np.cross(axis, [0.3, 0.2, 0.9])
    perp /= np.linalg.norm(perp)
    swing = Rotation.from_rotvec(np.radians(10.0) * perp).as_matrix()
    fr = measure(
        ports,
        np.stack(
            [
                move_ports(s, nodes, {"ivc": (twist, np.zeros(3), 1.0)}),
                move_ports(s, nodes, {"ivc": (swing, np.zeros(3), 1.0)}),
            ]
        ),
        nodes,
    )
    twist_deg, swing_deg = fr.twist_deg()[:, j].numpy(), fr.swing_deg()[:, j].numpy()
    assert np.allclose([twist_deg[0], swing_deg[0]], [25.0, 0.0], atol=1e-7)
    assert np.allclose([twist_deg[1], swing_deg[1]], [0.0, 10.0], atol=1e-7)
    # the in-plane axis follows the material: e1 turns with the twist
    e1 = fr.data["axes"][0, j, :, 0].numpy()
    e1_0 = fr.reference["axes"][j, :, 0].numpy()
    assert abs(np.degrees(np.arccos(e1 @ e1_0)) - 25.0) < 1e-6


def dense_ellipticity(nodes, ports, j, fr):
    """Independent oracle: densely sampled rim polyline, in-plane covariance eigenvalue ratio."""
    sec = ports.sections[j]
    a, b = nodes[sec.rim_edges[:, 0]], nodes[sec.rim_edges[:, 1]]
    t = (np.arange(400) + 0.5) / 400
    points = (a[:, None] * (1 - t)[None, :, None] + b[:, None] * t[None, :, None]).reshape(-1, 3)
    weight = np.repeat(np.linalg.norm(b - a, axis=1), 400)
    mean = (weight[:, None] * points).sum(0) / weight.sum()
    e = fr.data["axes"][0, j].numpy()[:, :2]
    xy = (points - mean) @ e
    cov = (weight[:, None, None] * xy[:, :, None] * xy[:, None, :]).sum(0) / weight.sum()
    low, high = np.linalg.eigvalsh(cov)
    return float(np.sqrt(high / low))


def test_non_rigid_deformation_is_reported():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    j = PORT_NAMES.index("pv_ls")
    rim = ports.sections[j].rim_nodes
    centre = nodes[rim].mean(0)
    u, v, _ = frame_of(s.pieces["pv_ls"][1])
    squeezed = nodes.copy()
    rel = nodes[s.members["pv_ls"]] - centre
    squeezed[s.members["pv_ls"]] = (
        centre + rel + ((1.2 - 1) * (rel @ u))[:, None] * u + ((0.9 - 1) * (rel @ v))[:, None] * v
    )
    fr = measure(ports, squeezed[None], nodes)
    assert (
        abs(float(fr.data["ellipticity"][0, j]) - dense_ellipticity(squeezed, ports, j, fr)) < 1e-6
    )
    assert 1.15 < float(fr.data["ellipticity"][0, j]) < 1.35
    radius = float(fr.reference["radius_rim"][j])
    assert 0.05 * radius < float(fr.data["residual_rigid"][0, j]) < 0.2 * radius
    assert (
        float(fr.data["residual_rigid"][0, j]) > float(fr.data["residual_rigid_scaled"][0, j]) * 0.5
    )
    # a rigid motion alone has no residual
    rigid = move_ports(s, nodes, {"pv_ls": random_motion(np.random.default_rng(0), (1, 1))})
    assert float(measure(ports, rigid[None], nodes).data["residual_rigid"][0, j]) < 1e-12


# ------------------------------------------------------------------ naming
def atrium(rotation=None, shuffle=None):
    rotation = np.eye(3) if rotation is None else rotation
    centres = np.array(
        [
            [-0.03, 0.0, 0.05],  # svc
            [-0.03, 0.0, -0.01],  # ivc
            [-0.06, 0.05, 0.03],  # pv_rs
            [-0.06, 0.05, 0.005],  # pv_ri
            [0.05, 0.05, 0.035],  # pv_ls
            [0.05, 0.05, 0.01],  # pv_li
        ]
    )
    chambers = ["RA", "RA", "LA", "LA", "LA", "LA"]
    names = ["svc", "ivc", "pv_rs", "pv_ri", "pv_ls", "pv_li"]
    ventricle_atrium = np.array([-0.02, 0.03, 0.05]) @ rotation.T
    left_hint = np.array([0.06, 0.0, -0.02]) @ rotation.T
    order = np.arange(6) if shuffle is None else np.asarray(shuffle)
    return (
        centres[order] @ rotation.T,
        [chambers[i] for i in order],
        ventricle_atrium,
        left_hint,
        [names[i] for i in order],
    )


@pytest.mark.parametrize("seed", range(5))
def test_vein_naming_is_invariant_to_orientation_and_order(seed):
    rng = np.random.default_rng(seed)
    rotation = Rotation.random(random_state=seed).as_matrix()
    centres, chambers, up, left, expected = atrium(rotation, rng.permutation(6))
    names, report = npt.name_veins(centres, chambers, up, left)
    assert names == expected
    assert report["left_right_gap_m"] > 0 and report["pv_r_superior_gap_m"] > 0
    assert report["pv_l_superior_gap_m"] > 0
    assert np.allclose(np.cross(report["superior"], report["left"]), report["posterior"])


def test_vein_naming_needs_two_and_four_pieces():
    centres, chambers, up, left, _ = atrium()
    chambers[2] = "RA"
    with pytest.raises(ValueError, match="2 stubs at the RA"):
        npt.name_veins(centres, chambers, up, left)


# ------------------------------------------------------------------ scale equivariance
@pytest.mark.parametrize("band_scales", [True, False])
def test_scale_equivariance_about_a_centre(band_scales):
    s, nodes, cells, labels = build()
    scale, centre = 0.9, np.array([0.004, -0.02, 0.01])
    rng = np.random.default_rng(7)
    motions = {name: random_motion(rng) for name in PORT_NAMES}
    ports = prepare(s, nodes, cells, labels)
    moved = move_ports(s, nodes, motions)
    a = measure(ports, moved[None], nodes)
    # the same mesh and motion, scaled about ``centre`` (and the band too, if it scales)
    small = centre + scale * (nodes - centre)
    s2, _, cells2, labels2 = build()
    band = BAND * scale if band_scales else BAND
    ports2 = prepare(s2, small, cells2, labels2, band)
    moved2 = centre + scale * (moved - centre)
    b = measure(ports2, moved2[None], small)
    assert all(
        np.array_equal(x.rim_nodes, y.rim_nodes) and x.chamber == y.chamber
        for x, y in zip(ports.sections, ports2.sections, strict=True)
    )
    c = torch.as_tensor(centre)
    assert float((b.data["centre"] - (c + scale * (a.data["centre"] - c))).abs().max()) < 1e-12
    assert float((b.data["axes"] - a.data["axes"]).abs().max()) < 1e-12
    assert float((b.data["radius_rim"] - scale * a.data["radius_rim"]).abs().max()) < 1e-12
    assert float((b.data["residual_rigid"] - scale * a.data["residual_rigid"]).abs().max()) < 1e-12
    deviation = (b.data["radius_lumen"] - scale * a.data["radius_lumen"]).abs()
    assert float(deviation[:, :2].max()) < 1e-12  # arteries: lumen from the rim, scales exactly
    expected = 0.0 if band_scales else (1 - scale) * BAND  # veins: the band is not geometry
    assert abs(float(deviation[:, 2:].max()) - expected) < 1e-12
    assert float((b.radius_scale() - a.radius_scale())[:, :2].abs().max()) < 1e-12


# ------------------------------------------------------------------ chest coordinates, attachment
def similarity(points):
    rot = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    return 1000.0 * (np.asarray(points) @ rot.T) + np.array([10.0, -20.0, 300.0])


def test_chest_millimetres_are_a_similarity_of_the_native_frames():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    moved = move_ports(s, nodes, {"svc": random_motion(np.random.default_rng(1))})
    fr = measure(ports, moved[None], nodes)
    mm = fr.to_chest_mm(similarity)
    rot = Rotation.from_rotvec([0.3, -0.2, 0.5]).as_matrix()
    assert mm.unit == "mm"
    assert np.allclose(mm.data["centre"].numpy(), similarity(fr.data["centre"].numpy()), atol=1e-9)
    assert np.allclose(mm.data["axes"][..., 2].numpy(), fr.data["axes"][..., 2].numpy() @ rot.T)
    assert np.allclose(mm.data["radius_lumen"].numpy(), 1000 * fr.data["radius_lumen"].numpy())
    a, b = fr.motion_arrays(), mm.motion_arrays()
    assert np.allclose(b["translation"].numpy(), 1000 * a["translation"].numpy() @ rot.T, atol=1e-9)
    assert np.allclose(b["rotation"].numpy(), rot @ a["rotation"].numpy() @ rot.T, atol=1e-12)
    assert np.allclose(b["radius_scale"].numpy(), a["radius_scale"].numpy())
    with pytest.raises(ValueError, match="similarity"):
        fr.to_chest_mm(lambda p: np.asarray(p) * np.array([1.0, 2.0, 3.0]))
    with pytest.raises(ValueError, match="similarity"):  # a mirror is orthogonal, not rigid
        fr.to_chest_mm(lambda p: 1000.0 * np.asarray(p) * np.array([-1.0, 1.0, 1.0]))


def test_motions_drive_the_attachment_field():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    j = PORT_NAMES.index("svc")
    moved = move_ports(s, nodes, {"svc": random_motion(np.random.default_rng(2))})
    mm = measure(ports, moved[None], nodes).to_chest_mm(similarity)
    centre = mm.reference["centre"][j].numpy()
    axis = mm.reference["axes"][j, :, 2].numpy()
    radius = float(mm.reference["radius_lumen"][j])
    b = GraphBuilder()
    nodes_ = b.add("v", "svc", centre + line([0, 0, 0], 60 * axis, 1.0), radius, 1.0)
    b.port("svc", nodes_[0], axis, radius, 50.0)
    graph = b.build()
    deformed, audit = AttachmentField(graph).deform([m for m in mm.motions(0) if m.port == "svc"])
    now = mm.at(0, "svc")
    assert np.allclose(deformed.position_mm[0], now["centre"], atol=1e-3)
    assert abs(float(deformed.radius_mm[0]) - now["radius_lumen"]) < 1e-3
    tangent = deformed.position_mm[1] - deformed.position_mm[0]
    tangent /= np.linalg.norm(tangent)
    assert (
        np.degrees(np.arccos(np.clip(tangent @ now["axis"], -1, 1))) < 1.5
    )  # translation decays along the vessel
    assert audit.injective and not audit.kink


def test_batched_frames_equal_single_frames():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    rng = np.random.default_rng(5)
    frames = np.stack(
        [move_ports(s, nodes, {n: random_motion(rng) for n in PORT_NAMES}) for _ in range(4)]
    )
    both = measure(ports, frames, nodes)
    for f in range(4):
        one = measure(ports, frames[f : f + 1], nodes)
        for key in ("centre", "axes", "radius_lumen", "ellipticity", "rigid_rotation"):
            assert np.allclose(both.data[key][f].numpy(), one.data[key][0].numpy(), atol=1e-12)


@cuda
def test_cuda_matches_cpu():
    s, nodes, cells, labels = build()
    ports = prepare(s, nodes, cells, labels)
    rng = np.random.default_rng(6)
    moved = move_ports(s, nodes, {n: random_motion(rng) for n in PORT_NAMES})
    cpu = measure(ports, moved[None], nodes)
    gpu = measure(ports, moved[None], nodes, device="cuda:0")
    for key in ("centre", "axes", "radius_lumen", "wall", "residual_rigid", "ellipticity"):
        assert np.allclose(cpu.data[key].numpy(), gpu.data[key].cpu().numpy(), atol=1e-12)


def test_ostium_patch_follows_the_root():
    s, nodes, cells, labels = build()
    spec = {
        side: {"height_fraction": 0.5, "toward": {"left": 1.0, "posterior": 0.0}, "radius_m": 0.004}
        for side in ("left", "right")
    }
    spec["right"]["toward"] = {"left": -1.0, "posterior": 0.0}
    axes = {"left": [1.0, 0, 0], "posterior": [0, 1.0, 0], "superior": [0, 0, 1.0]}
    ports = npt.define_ports(
        cells,
        labels,
        nodes,
        s.cavity,
        s.lumens,
        wall_band_m=BAND,
        ostium_spec=spec,
        ostium_axes=axes,
    )
    base, axis, r_in, length, _ = s.pieces["aortic"]
    left, right = ports.ostia
    for patch, sign in ((left, 1.0), (right, -1.0)):
        rel = patch.point_m - base
        along = rel @ axis
        radial = rel - along * axis
        assert abs(along - 0.5 * length) < 1.5e-3  # template: halfway up the root
        assert abs(np.linalg.norm(radial) - EQUIVALENT * r_in) < 1e-9  # at the lumen radius
        assert (radial @ np.array([1.0, 0, 0])) * sign > 0
        assert patch.surface_gap_m < 0.002 and len(patch.faces) >= 1
    # rigid motion of every aortic node: the template point follows exactly
    _, comp = npt._components(cells, len(nodes))
    aortic = np.zeros(len(nodes), bool)
    aortic[np.unique(cells[labels == 40][comp[labels == 40] == comp[labels == 40][0]])] = True
    aortic[np.unique(s.lumens["aortic"].lateral_triangles)] = True
    rot = Rotation.from_rotvec([0.1, 0.2, -0.1]).as_matrix()
    moved = nodes.copy()
    moved[aortic] = (nodes[aortic] - base) @ rot.T + base + np.array([0.003, 0, -0.002])
    fr = ports.measure(ports.select(moved[None]), ports.select(nodes), device="cpu")
    for i, patch in enumerate(ports.ostia):
        on_surface = fr.reference["ostium_point"][i].numpy()
        expect = (on_surface - base) @ rot.T + base + np.array([0.003, 0, -0.002])
        assert np.linalg.norm(on_surface - patch.point_m) == pytest.approx(patch.surface_gap_m)
        assert np.allclose(fr.data["ostium_point"][0, i].numpy(), expect, atol=1e-9)
        normal0 = fr.reference["ostium_normal"][i].numpy()
        assert np.allclose(fr.data["ostium_normal"][0, i].numpy(), rot @ normal0, atol=1e-9)
        assert normal0 @ (patch.point_m - base - ((patch.point_m - base) @ axis) * axis) > 0


# ------------------------------------------------------------------ real case topology
def _load(case, run):
    from cardioforger.imaging.inputs import load_inputs
    from cardioforger.imaging.materials import default_config_path, load_role_assignment

    roles = load_role_assignment(default_config_path("roles_karlsruhe_default.json"))
    return load_inputs(str(run), str(case), roles, "cpu")


def _frames(rec, ports, steps):
    """Node table positions of ``steps`` and of the pinned source step 101."""
    rows = {
        k: np.asarray(next(rec.iter_arrays(("position",), start=k, stop=k + 1))["position"])
        for k in (*steps, 101)
    }
    return ports.select(np.stack([rows[k] for k in steps])), ports.select(rows[101])
