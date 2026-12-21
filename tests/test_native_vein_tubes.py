"""Veins that are wall tubes ending in cap disks: detection, port geometry, exclusion, blood.

The CT-fitted heart meshes have no vein cells of their own (no label 38, no label 39). A vein is
a tube of atrial wall tetrahedra (labels 32 and 33) whose blood is a part of the atrium's closed
cavity surface and whose open end is closed by a cell-less cap disk (surface ids 181-186). A
synthetic mesh of six such tubes, each widening into a body of the atrium, goes through the
layout rule, the tube finder (``native_vein_roots.find_tube_roots``), ``native_ports.define_ports``,
the native exclusion and the scanner's raster. The real case is an external fixture.
"""

import itertools
import sys

import numpy as np
import pytest
import torch
from imaging_support import IDENTITY, cube_mesh, make_frame
from test_native_ports import BAND, M, Synthetic, frame_of
from test_native_vein_roots import VEINS, build_roots

from cardioforger.anatomy import native_ports as npt
from cardioforger.anatomy.native_exclusion import (
    EXCLUDED_CODES_TUBES,
    FORMAT_TUBES,
    NativeExclusion,
)
from cardioforger.imaging import native_vein_roots as nvr
from cardioforger.imaging import parts as mesh_parts
from cardioforger.imaging.parts import MeshParts
from cardioforger.imaging.volume import rasterize

LENGTH = 0.016
"""From the start of the tube (where the body of the atrium narrows into it) to the cap."""
LAYERS = (  # (axial position from the start, lumen radius, outer radius)
    (-0.012, 0.0080, 0.0098),
    (-0.006, 0.0080, 0.0098),
    (-0.003, 0.0080, 0.0098),
    (0.0, 0.0055, 0.0071),
    (0.004, 0.0055, 0.0071),
    (0.008, 0.0055, 0.0071),
    (0.012, 0.0055, 0.0071),
    (LENGTH, 0.0055, 0.0071),
)
R_TUBE = LAYERS[-1][1]
EQUIVALENT_TUBE = np.sqrt(M * np.sin(2 * np.pi / M) / (2 * np.pi)) * R_TUBE
"""Equivalent radius of the cap, a regular M-gon of circumradius ``R_TUBE``."""


class Tubes(Synthetic):
    """Wall tubes with caps, in the places of the native roots of ``test_native_vein_roots``."""

    def __init__(self):
        super().__init__()
        self.lids, self.walls = {}, {}

    def wall_tube(self, name, chamber, start, axis, lid_id):
        u, v, a = frame_of(axis)
        angle = 2 * np.pi * np.arange(M) / M
        d = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
        base = np.asarray(start, float)

        def layer(s, r_in, r_out):
            return np.vstack([base + s * a + r_in * d, base + s * a + r_out * d])

        layers = [self.add(layer(*row)) for row in LAYERS]
        ring = []
        for i in range(M):
            j = (i + 1) % M
            ring += [(i, j, M + j), (i, M + j, M + i)]
        before = len(self.cells)
        self.extrude(ring, layers, 32 if chamber == "RA" else 33)
        self.walls[name] = np.arange(before, len(self.cells))
        # the blood: the inner surface (normals out of the cavity), a closure at the body's end
        # and the cap at the tube's end; the centers are nodes of no cell
        inner = [layer_ids[:M] for layer_ids in layers]
        triangles = []
        for lo, hi in itertools.pairwise(inner):
            for i in range(M):
                j = (i + 1) % M
                triangles += [(lo[i], lo[j], hi[j]), (lo[i], hi[j], hi[i])]
        centre_bottom = self.add([base + LAYERS[0][0] * a])[0]
        centre_cap = self.add([base + LENGTH * a])[0]
        closure = [(centre_bottom, inner[0][(i + 1) % M], inner[0][i]) for i in range(M)]
        cap = np.array([(centre_cap, inner[-1][i], inner[-1][(i + 1) % M]) for i in range(M)])
        self.lids[lid_id] = cap
        self.cavity.setdefault(chamber, []).append(
            np.concatenate([np.array(triangles + closure).ravel(), cap.ravel()])
        )
        self.pieces[name] = (base, a, R_TUBE, LENGTH, LAYERS[-1][2])


def build_tubes(arteries=True):
    s = Tubes()
    for k, (name, chamber, start, axis) in enumerate(VEINS):
        s.wall_tube(name, chamber, start, axis, mesh_parts.VEIN_CAP_SURFACES[k])
    if arteries:
        s.root("aortic", "LV", (0.030, -0.005, -0.020), (0.1, 0.0, 1.0), 0.011, 0.013)
        s.root("pulmonary", "RV", (0.000, -0.030, -0.020), (0.0, -0.1, 1.0), 0.012, 0.0138)
    else:
        for chamber in ("LV", "RV"):
            s.cavity.setdefault(chamber, [])
    nodes = s.finish() if arteries else np.vstack(s.nodes)
    return s, nodes, np.array(s.cells), np.array(s.labels)


def cavities(s):
    return {k: np.asarray(v).reshape(-1, 3) for k, v in s.cavity.items() if len(v)}


# ------------------------------------------------------------------------------- the layout rule
def test_layout_rule_tells_the_three_layouts_apart():
    s, nodes, cells, labels = build_tubes()
    assert nvr.is_cap_tube_veins(cells, labels, s.lids, len(nodes))
    assert not nvr.is_native_vein_roots(cells, labels, s.lids, len(nodes))
    assert nvr.vein_layout(cells, labels, s.lids, len(nodes)) == nvr.LAYOUT_TUBES
    # native roots (lumen piece behind the lid) and stubs (label 38) keep their own layouts
    roots, root_nodes, root_cells, root_labels = build_roots()
    assert not nvr.is_cap_tube_veins(root_cells, root_labels, roots.lids, len(root_nodes))
    assert nvr.vein_layout(root_cells, root_labels, roots.lids, len(root_nodes)) == "roots"
    from test_native_ports import build

    _, stub_nodes, stub_cells, stub_labels = build()
    assert nvr.vein_layout(stub_cells, stub_labels, {}, len(stub_nodes)) == "stubs"
    # a vein cell anywhere (label 38 or 39) makes it another layout
    for label in (38, 39):
        marked = labels.copy()
        marked[0] = label
        assert not nvr.is_cap_tube_veins(cells, marked, s.lids, len(nodes))
    # five caps are not the six veins; a cap that is a face of a cell is no cap
    fewer = dict(s.lids)
    fewer.pop(next(iter(fewer)))
    assert not nvr.is_cap_tube_veins(cells, labels, fewer, len(nodes))
    glued = dict(s.lids)
    glued[next(iter(glued))] = cells[labels == 32][0][[0, 1, 2]][None]
    assert not nvr.is_cap_tube_veins(cells, labels, glued, len(nodes))


def test_a_tube_mesh_has_no_lumen_surfaces_to_add():
    s, nodes, cells, labels = build_tubes()
    # the blood is already a part of the cavity surface: nothing is painted in addition
    assert nvr.lumen_surfaces(cells, labels, s.lids, cavities(s), len(nodes)) == {}


# ------------------------------------------------------------------------------- the finder
def roots_of_tubes(s, nodes, cells, labels):
    return nvr.find_tube_roots(cells, labels, nodes, s.lids, cavities(s))


@pytest.mark.parametrize("passive", [False, True])
def test_port_is_the_cap_and_mouth_is_where_the_lumen_opens(passive):
    s, nodes, cells, labels = build_tubes()
    if passive:
        for wall in s.walls.values():
            labels[wall[-2 * 6 * M :]] = 40
    roots = roots_of_tubes(s, nodes, cells, labels)
    assert [r.lid for r in roots] == sorted(s.lids)
    for root, (_name, chamber, start, axis) in zip(roots, VEINS, strict=True):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        assert root.layout == nvr.LAYOUT_TUBES and root.chamber == chamber
        end = np.asarray(start) + LENGTH * a
        assert np.allclose(root.port_centre, end, atol=1e-12)
        assert root.port_normal @ a > 0.999999  # away from the atrium
        area = 0.5 * M * R_TUBE**2 * np.sin(2 * np.pi / M)
        assert abs(root.port_area - area) < 1e-12
        assert len(root.rim_nodes) == M and len(root.rim_edges) == M
        # the cap's faces are wound out of the lumen, the rim directed to match
        assert (nvr._vector_area(root.port_faces, nodes) @ a > 0).all()
        assert len(root.annulus_faces) == 2 * M  # the end faces of the wall around the cap
        # nothing is a lumen piece: the tube has no cells of its own
        assert len(root.tets) == 0
        # the mouth: the last section before the calibre has grown by OPENING_GROWTH, on the cone
        # that widens into the body, 1.3 to 2.3 mm before the start of the tube
        along = (root.mouth_centre - np.asarray(start)) @ a
        assert -0.0035 < along < -0.0005
        assert np.linalg.norm((root.mouth_centre - np.asarray(start)) - along * a) < 3e-4
        assert root.mouth_normal @ a > 0.99  # into the lumen: towards the cap
        assert abs(root.length_m - (LENGTH - along)) < 5e-4
        assert nvr._vector_area(root.lid_faces, nodes).sum(0) @ a > 0
        assert len(root.lid_nodes) >= 6
        assert root.report["stop"] == "calibre_grew"
        assert root.report["cap_axis_angle_deg"] < 2.0 and root.report["cap_flatness_mm"] < 1e-6


def test_calibre_and_arc_along_the_tube():
    s, nodes, cells, labels = build_tubes()
    for root, (_name, _chamber, start, axis) in zip(
        roots_of_tubes(s, nodes, cells, labels), VEINS, strict=True
    ):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        # stations from the mouth to the cap: arc from 0 along the axis, the calibre of the tube
        # (rays meet the M-gon between its corners: the section's area-equivalent radius is
        # 98.5 percent of the circumradius)
        assert root.axis_arc_m[0] == pytest.approx(0.0, abs=1e-12)
        assert np.all(np.diff(root.axis_arc_m) > 0) and root.axis_arc_m[-1] <= root.length_m
        along = (root.axis_centre_m - np.asarray(start)) @ a
        tube = along > 0.001
        assert tube.sum() >= 10
        assert np.allclose(root.axis_radius_m[tube], R_TUBE * 0.985, rtol=0.02)
        assert np.allclose(
            root.axis_radius_m[along < -0.0025], LAYERS[0][1] * 0.985, rtol=0.03
        ) or (not (along < -0.0025).any())  # the march ended before the body
        # the nodes of the tube: arcs from the mouth to the cap, the rim at the cap's end
        assert len(root.nodes) == len(root.arc) and root.arc.min() >= 0
        assert root.arc.max() == pytest.approx(root.length_m)
        assert np.isin(root.rim_nodes, root.nodes).all()


def test_ports_of_tubes_are_the_caps_with_the_wall_of_the_tube():
    s, nodes, cells, labels = build_tubes()
    roots = roots_of_tubes(s, nodes, cells, labels)
    ports = npt.define_ports(
        cells, labels, nodes, cavities(s), s.lumens, wall_band_m=BAND, vein_roots=roots
    )
    seen = {sec.name: sec for sec in ports.sections if sec.name not in ("aortic", "pulmonary")}
    assert set(seen) == {n for n, *_ in VEINS}
    for name, chamber, start, axis in VEINS:
        sec = seen[name]
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        assert sec.source == npt.SOURCE_LUMEN and sec.chamber == chamber
        assert (
            np.linalg.norm(nodes[sec.rim_nodes].mean(0) - (np.asarray(start) + LENGTH * a)) < 1e-12
        )
        assert sec.direction @ a > 0.999999
        assert len(sec.rim_nodes) == M and len(sec.annulus_faces) == 2 * M
    frames = ports.measure(ports.select(nodes)[None], ports.select(nodes), device="cpu")
    for j, name in enumerate(ports.names):
        if name in ("aortic", "pulmonary"):
            continue
        radius = float(frames.data["radius_lumen"][0, j])
        wall = float(frames.data["wall"][0, j])
        # the lumen radius of a cap is its own; the wall is the annulus of the tube's wall
        assert radius == pytest.approx(EQUIVALENT_TUBE, rel=1e-9)
        outer = EQUIVALENT_TUBE * LAYERS[-1][2] / R_TUBE
        assert wall == pytest.approx(outer - EQUIVALENT_TUBE, abs=1e-12)


# ------------------------------------------------------------------------------- the exclusion
def test_exclusion_of_tubes_leaves_nothing_out():
    s, nodes, cells, labels = build_tubes()
    roots = roots_of_tubes(s, nodes, cells, labels)
    rims = {name: nodes[r.rim_nodes].mean(0) for (name, *_), r in zip(VEINS, roots, strict=True)}
    exclusion = NativeExclusion.build_roots(labels, nodes, rims, roots)
    assert exclusion.kind == "tubes" and exclusion.native_veins
    assert exclusion.codes == EXCLUDED_CODES_TUBES == ()
    record = exclusion.record()
    assert record["format"] == FORMAT_TUBES and record["kind"] == "tubes"
    assert record["labels"] == [] and record["tetrahedra"] == 0
    assert exclusion.keep_mask(len(cells)).all()  # the tube wall and its blood stay native
    for stub in exclusion.ports.values():
        assert len(stub.tets_38) == 0 and len(stub.tets_39) == 0 and len(stub.ring_nodes) >= 6
    # the ring that the vein's entry follows is the mouth of its tube
    ring = exclusion.ports["svc"].ring_nodes
    assert np.array_equal(ring, roots[0].lid_nodes)
    # it round-trips as its own kind and the other kinds refuse it
    again = NativeExclusion.from_arrays(exclusion.arrays(), "tubes")
    again.check(record)
    for kind in ("roots", "stubs"):
        with pytest.raises(ValueError):
            NativeExclusion.from_arrays(exclusion.arrays(), kind).check(record)
    # roots of different layouts are not one exclusion
    other, other_nodes, other_cells, other_labels = build_roots()
    mixed = nvr.find_roots(
        other_cells,
        other_labels,
        other_nodes,
        other.lids,
        {k: np.asarray(v).reshape(-1, 3) for k, v in other.cavity.items()},
    )
    with pytest.raises(ValueError):
        NativeExclusion.build_roots(labels, nodes, rims, roots[:3] + mixed[3:])


# ------------------------------------------------------------------------------- blood in the tubes
def parts_of_tubes():
    """``MeshParts`` of the tube mesh: the atria's cavity surfaces are the tubes with their caps;
    the ventricles are two closed boxes far from the veins."""
    s, nodes, cells, labels = build_tubes(arteries=False)
    points = [nodes]
    surfaces = {}
    for chamber, sid in (("RA", 132), ("LA", 133)):
        surfaces[sid] = np.asarray(s.cavity[chamber]).reshape(-1, 3)
    surfaces.update(s.lids)
    for sid, origin in ((130, (0.1, 0.0, 0.0)), (131, (0.15, 0.0, 0.0))):
        x, c, _ = cube_mesh(1, 0.004, origin)
        faces = np.array([f for f in _box_faces(c)]) + sum(len(p) for p in points)
        surfaces[sid] = faces
        points.append(x)
    x = np.vstack(points)
    parts = MeshParts.from_arrays(
        cells, labels, surfaces, len(x), IDENTITY, {}, reference_positions=x
    )
    return s, x, parts


def _box_faces(cells):
    from imaging_support import boundary_faces

    return boundary_faces(cells)


def test_the_blood_of_a_tube_is_its_atriums_and_no_placeholder_is_left():
    _s, x, parts = parts_of_tubes()
    roots = nvr.roots_of(parts)
    assert [r.layout for r in roots] == ["tubes"] * 6
    assert parts.vein_lumen_triangles == {}  # no lumen surfaces: the cavity surface has the blood
    assert not np.isin(parts.labels.numpy(), (38, 39)).any()
    for name, chamber, start, axis in VEINS:
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        lo = np.minimum(start, np.asarray(start) + LENGTH * a) - 0.014
        hi = np.maximum(start, np.asarray(start) + LENGTH * a) + 0.014
        raster = rasterize(make_frame(x, 0.0), parts, 0.0007, (tuple(lo), tuple(hi)), "cpu")
        part = raster.part_id.numpy() if hasattr(raster.part_id, "numpy") else raster.part_id

        def at(p, lo=lo, part=part):
            index = np.floor((np.asarray(p) - lo) / 0.0007).astype(int)
            return int(part[tuple(index)])

        blood = mesh_parts.CHAMBER_SURFACES[chamber]
        wall = 32 if chamber == "RA" else 33
        for k in (0.2, 0.5, 0.8):  # on the axis of the tube: the atrium's blood
            assert at(np.asarray(start) + k * LENGTH * a) == blood, (name, k)
        u, _, _ = frame_of(axis)
        for k in (0.3, 0.7):  # in the wall of the tube
            assert at(np.asarray(start) + k * LENGTH * a + 0.0063 * u) == wall, (name, k)
        # beyond the cap there is nothing of the heart: no vein blood, no placeholder
        assert at(np.asarray(start) + (LENGTH + 0.004) * a) == 0
        assert not np.isin(np.unique(part), (38, 39)).any()


def test_exclusion_parts_are_the_same_mesh():
    _s, x, parts = parts_of_tubes()
    roots = nvr.roots_of(parts)
    rims = {name: x[r.rim_nodes].mean(0) for (name, *_), r in zip(VEINS, roots, strict=True)}
    exclusion = NativeExclusion.build_roots(parts.labels.numpy(), x, rims, roots)
    kept = exclusion.parts_without(parts)
    assert torch.equal(kept.cells, parts.cells) and torch.equal(kept.labels, parts.labels)
    assert kept.derived["vein_roots"] is roots  # the roots travel with the mesh
    assert len(kept.derived[nvr_blocked()]) == 0 and len(kept.derived[nvr_opening()]) == 0
    assert exclusion.parts_without(kept) is kept


def nvr_blocked():
    from cardioforger.anatomy.native_exclusion import BLOCKED_KEYS

    return BLOCKED_KEYS


def nvr_opening():
    from cardioforger.anatomy.native_exclusion import OPENING_KEYS

    return OPENING_KEYS


def test_a_cap_without_a_tube_is_refused_by_name():
    s, nodes, cells, labels = build_tubes()
    broken = dict(s.lids)
    sid = sorted(broken)[2]
    # a cap whose rim is not on atrial wall
    far = broken[sid].copy()
    far[0, 1] = 0
    broken[sid] = far
    with pytest.raises(ValueError, match=str(sid)):
        nvr.find_tube_roots(cells, labels, nodes, broken, cavities(s))


# ------------------------------------------------------------------------------- the real case
CT_RUN = "/nonexistent/external-fixture"
CT_CASE = "/nonexistent/external-fixturemorph3/pipe/250/250/launch-prepared/mechanics"


def _flat_atrial_cap(monkeypatch):
    # A cap on a broad atrial surface. Immediately inside the opening the
    # measured cavity radius is much larger than any short native vein.
    monkeypatch.setattr(sys.modules[__name__], "LENGTH", 0.0)
    monkeypatch.setattr(
        sys.modules[__name__],
        "LAYERS",
        (
            (-0.012, 0.036, 0.039),
            (-0.003, 0.036, 0.039),
            (0.0, 0.006, 0.008),
        ),
    )
    mesh = Tubes()
    mesh.wall_tube("svc", "RA", (0.0, 0.0, 0.0), (0.0, 0.0, 1.0), 181)
    nodes, cells, labels = np.vstack(mesh.nodes), np.asarray(mesh.cells), np.asarray(mesh.labels)
    # Match the cavity wall to this tetrahedralization's actual face
    # diagonals. The general tube fixture only needs the same surface shape.
    inner = np.concatenate([np.arange(i * 2 * M, i * 2 * M + M) for i in range(len(LAYERS))])
    faces, opposite, _ = nvr._cell_faces(cells)
    _, index, counts = np.unique(
        nvr._face_keys(faces, len(nodes)), return_counts=True, return_index=True
    )
    free = index[counts == 1]
    walls = free[np.isin(faces[free], inner).all(axis=1)]
    walls = nvr._outward(faces[walls], opposite[walls], nodes)[:, ::-1]
    former = cavities(mesh)["RA"]
    disks = former[~np.isin(former, inner).all(axis=1)]
    mesh.cavity["RA"] = [np.vstack((walls, disks)).ravel()]
    return mesh, nodes, cells, labels


def test_material_backed_atrial_ostium_admits_the_native_rim_without_a_tube(monkeypatch):
    mesh, nodes, cells, labels = _flat_atrial_cap(monkeypatch)
    (root,) = nvr.find_tube_roots(cells, labels, nodes, mesh.lids, cavities(mesh))
    assert root.is_atrial_ostium
    assert root.length_m == 0
    assert root.tets.size == 0
    assert root.report["atrial_wall_supported_rim_edges"] == M
    assert root.report["cavity_side_probes"] > 0
    assert np.array_equal(root.lid_nodes, root.rim_nodes)
    assert np.array_equal(root.lid_faces, root.port_faces)
    np.testing.assert_array_equal(root.port_centre, root.mouth_centre)
    np.testing.assert_allclose(root.port_normal, [0, 0, 1], atol=1e-14)
    with pytest.raises(ValueError, match="no native vessel centreline"):
        nvr.centreline(root)


def test_missing_atrial_material_cannot_replace_a_tube_with_a_flat_cap(monkeypatch):
    mesh, nodes, cells, labels = _flat_atrial_cap(monkeypatch)
    labels[:] = 40
    with pytest.raises(ValueError, match="no tube behind vein cap 181"):
        nvr.find_tube_roots(cells, labels, nodes, mesh.lids, cavities(mesh))
