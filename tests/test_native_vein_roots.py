"""Native vein roots: detection from the mesh content, anchors, lumen surfaces and ports.

A synthetic mesh whose six veins leave the atria as hollow tubes (a cell-less lid, a label-39 lumen
piece, a wall of atrial labels 32 and 33, no label 38) goes through the root finder, the closed
lumen surfaces and ``native_ports.define_ports``. A stub mesh (label-38 closures) must not be taken
for one, and the exclusion record of the two kinds stays apart.
"""

import numpy as np
import pytest
from test_native_ports import BAND, M, Synthetic, frame_of

from cardioforger.anatomy import native_ports as npt
from cardioforger.anatomy.native_exclusion import (
    EXCLUDED_CODES_ROOTS,
    FORMAT_ROOTS,
    NativeExclusion,
)
from cardioforger.imaging import native_vein_roots as nvr
from cardioforger.imaging import parts as mesh_parts

LENGTH = 0.016
R_IN, R_OUT = 0.007, 0.0088
VEINS = (
    ("svc", "RA", (-0.030, 0.0, 0.030), (0.05, 0.0, 1.0)),
    ("ivc", "RA", (-0.030, 0.0, 0.010), (0.0, -0.08, -1.0)),
    ("pv_rs", "LA", (-0.020, 0.045, 0.030), (-1.0, 0.3, 0.2)),
    ("pv_ri", "LA", (-0.020, 0.045, 0.010), (-1.0, 0.2, -0.3)),
    ("pv_ls", "LA", (0.020, 0.045, 0.030), (1.0, 0.3, 0.2)),
    ("pv_li", "LA", (0.020, 0.045, 0.010), (1.0, 0.2, -0.3)),
)


class Roots(Synthetic):
    """The two arterial roots of ``Synthetic`` and six native vein roots."""

    def __init__(self):
        super().__init__()
        self.lids = {}
        self.lumen_tets = {}

    def native_vein(self, name, chamber, opening, axis, lid_id, nz=3):
        u, v, a = frame_of(axis)
        angle = 2 * np.pi * np.arange(M) / M
        d = np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v
        base = np.asarray(opening, float)

        def layer(s):
            return np.vstack([base + s * a, base + s * a + R_IN * d, base + s * a + R_OUT * d])

        layers = [self.add(layer(LENGTH * k / nz)) for k in range(nz + 1)]
        fan = [(0, 1 + i, 1 + (i + 1) % M) for i in range(M)]
        ring = []
        for i in range(M):
            j = (i + 1) % M
            ring += [(1 + i, 1 + j, 1 + M + j), (1 + i, 1 + M + j, 1 + M + i)]
        before = len(self.cells)
        self.extrude(fan, layers, 39)
        self.lumen_tets[name] = np.arange(before, len(self.cells))
        self.extrude(ring, layers, 32 if chamber == "RA" else 33)
        lid = np.array([[layers[0][k] for k in tri] for tri in fan])
        self.lids[lid_id] = lid
        self.cavity.setdefault(chamber, []).append(lid.ravel())
        self.pieces[name] = (base, a, R_IN, LENGTH, R_OUT)


def build_roots():
    s = Roots()
    for k, (name, chamber, opening, axis) in enumerate(VEINS):
        s.native_vein(name, chamber, opening, axis, mesh_parts.VEIN_CAP_SURFACES[k])
    s.root("aortic", "LV", (0.030, -0.005, -0.020), (0.1, 0.0, 1.0), 0.011, 0.013)
    s.root("pulmonary", "RV", (0.000, -0.030, -0.020), (0.0, -0.1, 1.0), 0.012, 0.0138)
    nodes = s.finish()
    return s, nodes, np.array(s.cells), np.array(s.labels)


def cavities(s):
    return {k: np.asarray(v).reshape(-1, 3) for k, v in s.cavity.items()}


def test_content_rule_accepts_roots_and_rejects_stubs():
    s, nodes, cells, labels = build_roots()
    assert nvr.is_native_vein_roots(cells, labels, s.lids, len(nodes))
    # a label-38 closure anywhere makes it a stub mesh
    marked = labels.copy()
    marked[0] = nvr.CLOSURE_LABEL
    assert not nvr.is_native_vein_roots(cells, marked, s.lids, len(nodes))
    # five lids are not the six veins of the rule
    fewer = dict(s.lids)
    fewer.pop(next(iter(fewer)))
    assert not nvr.is_native_vein_roots(cells, labels, fewer, len(nodes))
    # a lid that is not a free face of the mesh is no lid
    inside = dict(s.lids)
    key = next(iter(inside))
    wall_face = cells[labels == 32][0][[0, 1, 2]]
    inside[key] = np.vstack([inside[key], wall_face])
    assert not nvr.is_native_vein_roots(cells, labels, inside, len(nodes))
    assert not nvr.is_native_vein_roots(cells, labels, {}, len(nodes))
    # the stub synthetic mesh of the port tests is not a root mesh
    from test_native_ports import build

    _stubs, stub_nodes, stub_cells, stub_labels = build()
    assert not nvr.is_native_vein_roots(stub_cells, stub_labels, {}, len(stub_nodes))


def test_anchors_mouth_port_and_length():
    s, nodes, cells, labels = build_roots()
    roots = nvr.find_roots(cells, labels, nodes, s.lids, cavities(s))
    assert [r.lid for r in roots] == sorted(s.lids)
    disc = 0.5 * M * R_IN**2 * np.sin(2 * np.pi / M)  # area of the M-gon of circumradius R_IN
    for root, (_name, chamber, opening, axis) in zip(roots, VEINS, strict=True):
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        assert root.chamber == chamber
        assert np.allclose(root.mouth_centre, opening, atol=1e-12)
        assert np.allclose(root.port_centre, np.asarray(opening) + LENGTH * a, atol=1e-12)
        assert root.mouth_normal @ a > 0.999999 and root.port_normal @ a > 0.999999
        assert abs(root.mouth_area - disc) < 1e-12 and abs(root.port_area - disc) < 1e-12
        assert abs(root.length_m - LENGTH) < 1e-9  # the geodesic of the lumen's own edges
        assert len(root.rim_nodes) == M and len(root.lid_nodes) == M + 1
        # the lid is wound into the lumen, the port out of it
        assert (nvr._vector_area(root.lid_faces, nodes).sum(0) @ a) > 0
        assert (nvr._vector_area(root.port_faces, nodes).sum(0) @ a) > 0
        assert len(root.annulus_faces) == 2 * M  # the end faces of the wall around the port


def test_lumen_surfaces_are_closed_and_enclose_the_tubes():
    s, nodes, cells, labels = build_roots()
    surfaces = nvr.lumen_surfaces(cells, labels, s.lids, cavities(s), len(nodes))
    assert set(surfaces) == {"RA", "LA"}
    for chamber, tri in surfaces.items():
        edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
        _, counts = np.unique(edges, axis=0, return_counts=True)
        assert (counts == 2).all()  # closed: every edge of two triangles
        names = [n for n, ch, _, _ in VEINS if ch == chamber]
        # per root: the lid (M faces), the port (M) and nz = 3 layers of M quads (2M faces each)
        assert len(tri) == len(names) * (2 * M + 3 * 2 * M)
        used = np.unique(tri)
        expected = np.unique(np.concatenate([cells[s.lumen_tets[n]].ravel() for n in names]))
        assert set(used) <= set(expected)  # only nodes of the lumen pieces
    # a mesh with stubs has no lumen surfaces
    from test_native_ports import build

    _, stub_nodes, stub_cells, stub_labels = build()
    assert nvr.lumen_surfaces(stub_cells, stub_labels, {}, {}, len(stub_nodes)) == {}


def test_ports_of_roots_come_from_the_lumen_not_a_stub():
    s, nodes, cells, labels = build_roots()
    roots = nvr.find_roots(cells, labels, nodes, s.lids, cavities(s))
    ports = npt.define_ports(
        cells, labels, nodes, cavities(s), s.lumens, wall_band_m=BAND, vein_roots=roots
    )
    seen = {}
    for sec in ports.sections:
        if sec.name in ("aortic", "pulmonary"):
            continue
        assert sec.source == npt.SOURCE_LUMEN
        assert len(sec.rim_nodes) == M
        seen[sec.name] = sec
    assert set(seen) == {n for n, *_ in VEINS}
    for name, chamber, opening, axis in VEINS:
        sec = seen[name]
        a = np.asarray(axis, float) / np.linalg.norm(axis)
        end = np.asarray(opening) + LENGTH * a
        assert np.linalg.norm(nodes[sec.rim_nodes].mean(0) - end) < 1e-12
        assert sec.direction @ a > 0.999999  # away from the heart
        assert sec.chamber == chamber
        assert len(sec.annulus_faces) == 2 * M  # the wall of the root is the tube's wall


def test_exclusion_of_roots_is_a_separate_record():
    s, nodes, cells, labels = build_roots()
    roots = nvr.find_roots(cells, labels, nodes, s.lids, cavities(s))
    rims = {name: nodes[r.rim_nodes].mean(0) for (name, *_), r in zip(VEINS, roots, strict=True)}
    exclusion = NativeExclusion.build_roots(labels, nodes, rims, roots)
    assert exclusion.kind == "roots" and exclusion.codes == EXCLUDED_CODES_ROOTS
    record = exclusion.record()
    assert record["format"] == FORMAT_ROOTS and record["kind"] == "roots"
    assert record["labels"] == [39] and record["tetrahedra"] == int((labels == 39).sum())
    assert all(p["tets_38"] == 0 for p in record["ports"].values())
    keep = exclusion.keep_mask(len(cells))
    assert (~keep).sum() == (labels == 39).sum() and not keep[labels == 39].any()
    assert keep[labels != 39].all()  # the tube wall stays native
    # the record round-trips through its arrays, and a reader of the other kind refuses it
    again = NativeExclusion.from_arrays(exclusion.arrays(), "roots")
    again.check(record)
    with pytest.raises(ValueError):
        NativeExclusion.from_arrays(exclusion.arrays(), "stubs").check(record)


# ------------------------------------------------ external fixtures: the stub mesh and the rebuild
REBUILD = "/nonexistent/external-fixture"
REBUILD_MODEL = "/nonexistent/external-fixture"
ROOT12 = "/nonexistent/external-fixture"
PLACEHOLDERS = (38, 39, 1038, 1039, 3039)


LAYOUT_DIGESTS = {
    "stubs": "deeb9767642b22d19f152f1dfb7de2c0e77f95561f5e9ef8b80be5d48be91a94",
    "roots": "6123d08109804c596a48aa44fdf6ee4789dc24039dc785ae65b380d6717cbdba",
}
"""``layout_digest`` of the two reference hearts as of origin/main f6258e51, before the wall-tube
layout existed: the ports, anchors and exclusion of the two older layouts must not move."""


def layout_digest(parts):
    """SHA-256 of the ports, anchors and exclusion of a mesh's veins (floats to 8 decimals)."""
    import hashlib
    import json

    from cardioforger.anatomy.native_exclusion import VEIN_PORTS
    from cardioforger.imaging.scene import vessels

    x = parts.reference_positions_m.numpy()
    ports = npt.define_ports_from_parts(parts)
    h = hashlib.sha256()

    def put(a):
        a = np.asarray(a)
        a = a if a.dtype.kind in "iu" else np.round(a.astype(np.float64), 8) + 0.0
        h.update(str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())

    for sec in ports.sections:
        h.update(f"{sec.name}{sec.chamber}{sec.source}".encode())
        for a in (sec.rim_nodes, sec.rim_edges, sec.annulus_faces, sec.piece_nodes, sec.direction):
            put(a)
    anchors, _, _ = vessels.find_anchors(parts, parts.reference_positions_m, 0.0025)
    for name in sorted(anchors):
        for a in (anchors[name].nodes, anchors[name].centre, anchors[name].direction,
                  anchors[name].radius_m):  # fmt: skip
            put(a)
    rims = {n: x[ports.section(n).rim_nodes].mean(0) for n in VEIN_PORTS}
    roots = nvr.roots_of(parts)
    labels = parts.labels.numpy()
    exclusion = (
        NativeExclusion.build(parts.cells.numpy(), labels, x, rims)
        if roots is None
        else NativeExclusion.build_roots(labels, x, rims, roots)
    )
    h.update(exclusion.checksum().encode())
    h.update(json.dumps(exclusion.record(), sort_keys=True).encode())
    return h.hexdigest()
