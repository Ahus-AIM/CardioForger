"""Passive coronary sinus wall stub from a prescribed centerline (experimental).

The coronary sinus (CS) leaves the right atrium through the largest vein-entry bore (wall
2401, cavity-rim cap 187, ``bores``) and in life runs along the atrioventricular groove, almost
tangent to the wall. This stage gives it a short passive tube (label 40, group ``CS``):

* centerline by rule: from the bore's outer mouth center along the bore axis (wall normal),
  a circular arc of bend radius ``r_vessel / max_curvature_x_radius`` (the generator's bend
  rule) turning in the plane of the axis and the groove tangent until it is tangent to the
  groove (groove tangent: principal direction of the tricuspid ring nodes (label 36) within
  ``groove_window_mm`` of the nearest ring node, orthogonalised to the axis, signed towards the
  mitral ring (label 37) centroid, the direction the sinus comes from);
* lumen: regular N-gon rings continuing the bore polygon (same N, same circumradius, same
  angles), ring 0 = the bore's outer ring itself; outer rings at inscribed wall thickness
  ``wall_mm``; stations at about the polygon edge along the centerline;
* junction: the epicardial faces (160) within ``junction_margin_mm`` of the outer radius
  around the mouth are kept bit-identical and become the interface to the atrial wall; a strip
  joins their outer loop to the first outer ring (``joint_stub.zip_by_angle``);
* the closed shell is filled by TetGen with its boundary kept;
* surfaces: the CS bore wall (2401) and the tube lumen become right atrial cavity (132), the
  old cavity-rim cap 187 and its closure copy are removed, the far end ring is closed by a
  cell-less cap 187 with its closure copy in 132, the outer wall and end annulus carry no id
  (as every stub). 187 is not an outlet cap (``build.END_CAP_IDS``), so the end stays free.

Gates (named ``StubGateError``, nothing is moved to pass): the length within
``length_mm``; the gap between the outer wall and the epicardium at least ``min_gap_mm`` for
stations beyond outer radius + ``gap_exempt_mm`` from the mouth; a junction patch that is one
annulus. The report gives the stub's end ring (center, axis, inscribed radius) for the venous
tree's root.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from . import bores as Bo
from . import cap_rims as C
from . import joint_remesh as J
from . import joint_vessel as V
from .joint_stub import zip_by_angle

LUMEN_ID, EXTERIOR_ID, WALL_ID, CAP_ID = 132, 160, 2401, 187


@dataclass
class CSStubParameters:
    vessel_radius_mm: float | None = None  # None: from the bore (inscribed - margin)
    margin_mm: float = 0.15
    wall_mm: float = 1.0
    max_curvature_x_radius: float = 0.5  # bend radius = vessel radius / this
    groove_window_mm: float = 8.0
    ring_label: int = 36
    far_ring_label: int = 37
    station_mm: float | None = None  # None: the polygon edge
    length_mm: tuple = (10.0, 15.0)
    turn_deg: float | None = None  # None: until tangent to the groove (90 deg from the bore axis)
    roll_deg: float = 0.0  # groove direction turned about the bore axis (plane of the arc)
    min_gap_mm: float = 0.3
    gap_exempt_mm: float = 1.0  # gap gated from outer radius + this along the centerline
    mmg_target_mm: float | None = None  # MMG pass on the stub cells; None: no MMG pass
    mmg_surfaces: tuple = (1, 132)  # re-meshed: id-less outer wall and the tube lumen; the end
    # ring (cap 187), the junction and the bore wall (cells shared with the atrium) stay exact
    hausd_mm: float = 0.05
    switches: str = "pYq1.4"
    label: int = 40
    group: str = "CS"
    relax_zone_mm: float = (
        2.5  # tets still below the floor after flips and re-tet: nodes this close may move
    )
    relax_old_mm: float = (
        0.2  # ... old (epicardial, atrial) nodes by at most this (the stubs stage cap)
    )
    relax_new_mm: float = 0.6  # ... the stub's own nodes by at most this


class StubGateError(ValueError):
    def __init__(self, gate, message, numbers):
        super().__init__(f"CS stub gate {gate}: {message}")
        self.gate, self.numbers = gate, numbers


def centreline_frame(c0, a, g, bend_radius, phi):
    """Point, tangent, in-plane normal (towards the curvature center) of the arc at turn ``phi``
    (array), starting at ``c0`` along ``a`` and turning towards ``g`` (unit, normal to ``a``)."""
    phi = np.atleast_1d(phi)[:, None]
    p = c0 + bend_radius * np.sin(phi) * a + bend_radius * (1 - np.cos(phi)) * g
    t = np.cos(phi) * a + np.sin(phi) * g
    n = -np.sin(phi) * a + np.cos(phi) * g
    return p, t, n


def groove_tangent(x, cells, labels, point, a, prm: CSStubParameters):
    ring = np.unique(cells[labels == prm.ring_label])
    d = np.linalg.norm(x[ring] - point, axis=1)
    near = x[ring[d < d.min() + prm.groove_window_mm]]
    g = np.linalg.svd(near - near.mean(0))[2][0]
    far = x[np.unique(cells[labels == prm.far_ring_label])].mean(0)
    g = g - (g @ a) * a
    g /= np.linalg.norm(g)
    return g if g @ (far - point) > 0 else -g


def _patch(x, tri160, mouth, rounds=6):
    """Junction patch: the epicardial faces sharing a node with the mouth loop, grown by the
    faces around any border node where the border pinches (more than two border edges), with
    enclosed holes filled, until the border is one simple loop; (face indices, outer loop)."""
    n = len(x)
    e = np.sort(np.concatenate([tri160[:, [0, 1]], tri160[:, [1, 2]], tri160[:, [2, 0]]]), 1)
    f = np.tile(np.arange(len(tri160)), 3)
    key = e[:, 0] * n + e[:, 1]
    order = np.argsort(key)
    same = key[order][1:] == key[order][:-1]
    a, b = f[order][:-1][same], f[order][1:][same]
    adj = coo_matrix((np.ones(len(a)), (a, b)), shape=(len(tri160),) * 2).tocsr()
    sel = np.isin(tri160, mouth).any(1)
    mouth_set = set(mouth.tolist())
    for _ in range(rounds):
        rest = np.flatnonzero(~sel)
        _, rc = connected_components(adj[rest][:, rest], directed=False)
        touch = np.isin(tri160[rest], tri160[sel]).any(1)
        small = np.isin(rc, np.unique(rc[touch])) & (rc != np.bincount(rc).argmax())
        sel[rest[small]] = True  # enclosed holes (pieces bordering the patch only)
        t = tri160[sel]
        ed, cnt = np.unique(
            np.sort(np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]), 1),
            axis=0, return_counts=True,
        )  # fmt: skip
        border = np.array(
            [q for q in ed[cnt == 1] if not (q[0] in mouth_set and q[1] in mouth_set)]
        )
        deg = np.bincount(border.ravel(), minlength=n)
        pinch = np.flatnonzero(deg > 2)
        if not len(pinch):
            return np.flatnonzero(sel), Bo._ordered_loop(border)
        sel |= np.isin(tri160, pinch).any(1)
    raise StubGateError("junction", "junction patch border is not one simple loop", {})


def prism_tets(bot, top):
    """Three tets of the prism (bot[0..2] under top[0..2]), each quad split along the diagonal
    through its smallest node id, so neighboring prisms conform."""
    v = [*bot, *top]
    m = int(np.argmin(v))
    rot = {0: (0, 1, 2, 3, 4, 5), 1: (1, 2, 0, 4, 5, 3), 2: (2, 0, 1, 5, 3, 4),
           3: (3, 5, 4, 0, 2, 1), 4: (4, 3, 5, 1, 0, 2), 5: (5, 4, 3, 2, 1, 0)}[m]  # fmt: skip
    a, b, c, d, e, f = (v[i] for i in rot)
    if min(b, f) < min(c, e):
        return [(a, b, c, f), (a, b, f, e), (a, e, f, d)]
    return [(a, b, c, e), (a, e, c, f), (a, e, f, d)]


def outer_wall_gap(X, stub_cells, triangles, kd, c0, a, g, Rb, turn, all_cells, bin_mm=0.5):
    """Smallest distance (``kd``: epicardium samples) of the stub's id-less outer wall per
    ``bin_mm`` bin of centerline arc length s; returns (bin centers, gaps)."""
    F = stub_cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    k = np.sort(F, 1)
    # a face of a stub cell is shared when another cell has it, and such a cell has all three of its
    # nodes: only the cells touching a stub node are counted (the same faces, the same counts)
    all_cells = all_cells[np.isin(all_cells, np.unique(stub_cells)).any(1)]
    A = np.sort(all_cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3), 1)
    au, ac = np.unique(A, axis=0, return_counts=True)
    shared = {tuple(r) for r in au[ac > 1].tolist()}  # faces between two cells
    # Only a triangle made entirely of stub vertices can name a stub face.
    named_faces = triangles[np.isin(triangles, np.unique(stub_cells)).all(1)]
    named = {tuple(r) for r in np.sort(named_faces, 1).tolist()}
    bnd = F[np.array([tuple(r) not in named and tuple(r) not in shared for r in k.tolist()])]
    w = np.random.default_rng(1).dirichlet([1, 1, 1], (len(bnd), 4))
    q = np.vstack([(w[..., None] * X[bnd][:, None]).sum(2).reshape(-1, 3), X[np.unique(bnd)]])
    phi = np.linspace(0, turn, 400)
    P, _, _ = centreline_frame(c0, a, g, Rb, phi)
    s = Rb * phi[cKDTree(P).query(q)[1]]
    d = kd.query(q)[0]
    edges = np.arange(0, Rb * turn + bin_mm, bin_mm)
    b = np.digitize(s, edges) - 1
    keep = np.unique(b)
    return (edges[keep] + 0.5 * bin_mm), np.array([d[b == i].min() for i in keep])


def build_cs_stub(
    mesh,
    prm: CSStubParameters | None = None,
    bore_prm=None,
    log=print,
    workdir=None,
    remesh=None,
    reuse=None,
    check_ring=None,
    *,
    reverse_junction=False,
):
    """The mesh with the CS stub; returns (mesh, report). See the module docstring. ``reuse``: the
    ``mesh_reuse.MeshReuse`` of ``mesh`` (builds of several poses on one mesh share its bores)."""
    import tetgen

    prm = prm or CSStubParameters()
    bp = bore_prm or Bo.BoreParameters()
    x = mesh["nodes"] * 1e3
    cells, labels = mesh["cells"], mesh["labels"]
    tri, sid = mesh["triangles"], mesh["surface_ids"]
    clo = np.asarray(mesh["closure_copy"], bool)
    found = Bo.find_bores(mesh, bp, reuse=reuse)
    bore = max(found, key=lambda b: b["radius_mm"])
    mouth = np.asarray(bore["outer"], np.int64)
    N = len(mouth)
    a, c0 = bore["axis"], bore["c_out"]
    rel = x[mouth] - c0
    R = float(np.linalg.norm(rel - np.outer(rel @ a, a), axis=1).mean())  # circumradius
    r_in = R * np.cos(np.pi / N)
    r_v = prm.vessel_radius_mm or r_in - prm.margin_mm
    Ro = (r_in + prm.wall_mm) / np.cos(np.pi / N)
    Rb = r_v / prm.max_curvature_x_radius
    g = groove_tangent(x, cells, labels, c0, a, prm)
    if prm.roll_deg:
        rho = np.radians(prm.roll_deg)
        g = np.cos(rho) * g + np.sin(rho) * np.cross(a, g)
    turn = float(np.arccos(np.clip(abs(g @ a), -1, 1)))  # g is normal to a: pi / 2
    turn = np.pi / 2 if turn > 0 else turn
    if prm.turn_deg is not None:
        turn = float(np.radians(prm.turn_deg))
    length = Rb * turn
    if not prm.length_mm[0] <= length <= prm.length_mm[1]:
        raise StubGateError(
            "length", f"arc length {length:.2f} mm outside {prm.length_mm}",
            {"length_mm": length, "bend_radius_mm": Rb},
        )  # fmt: skip
    edge = 2 * R * np.sin(np.pi / N)
    K = max(2, int(np.ceil(length / (prm.station_mm or edge))))
    phi = np.linspace(0, turn, K + 1)
    P, Tt, Nn = centreline_frame(c0, a, g, Rb, phi)
    # The lumen stays pinned during repair. Use exactly the same rounded ring for
    # the optional early rejection and the final clearance measurement.
    end_ring = dict(
        c=P[K].round(4).tolist(),
        axis=Tt[K].round(5).tolist(),
        r_in=r_in,
        margin_mm=prm.margin_mm,
        tree="venous",
    )
    if check_ring is not None:
        check_ring(end_ring)
    b = np.cross(a, g)
    th = np.arctan2(rel @ g, rel @ b)  # mouth angles in (b, g) about a
    order = np.argsort(th)
    mouth, th = mouth[order], th[order]

    def ring(k, radius):
        return P[k] + radius * (np.cos(th)[:, None] * b + np.sin(th)[:, None] * Nn[k])

    newx = [ring(k, R) for k in range(1, K + 1)] + [ring(k, Ro) for k in range(1, K + 1)]
    X = np.vstack([x, *newx])
    base = len(x)
    lum = [mouth] + [base + (k - 1) * N + np.arange(N) for k in range(1, K + 1)]
    out_r = [base + K * N + (k - 1) * N + np.arange(N) for k in range(1, K + 1)]
    # junction patch on the epicardium
    i160 = np.flatnonzero((sid == EXTERIOR_ID) & ~clo)
    psel, jloop = _patch(x, tri[i160], mouth)
    patch = tri[i160[psel]]

    def band(r0, r1):
        f = []
        for j in range(N):
            j1 = (j + 1) % N
            f += [(r0[j], r0[j1], r1[j1]), (r0[j], r1[j1], r1[j])]
        return np.array(f, np.int64)

    # tube from station 1 to K: structured, each wall hexahedron split into two prisms and
    # each prism into three tets by the smallest-index rule (conforming across all faces)
    tube = []
    for k in range(1, K):
        for jj in range(N):
            j1 = (jj + 1) % N
            L = (lum[k][jj], lum[k][j1], lum[k + 1][j1], lum[k + 1][jj])
            Q = (out_r[k - 1][jj], out_r[k - 1][j1], out_r[k][j1], out_r[k][jj])
            tube += prism_tets((L[0], L[1], L[2]), (Q[0], Q[1], Q[2]))
            tube += prism_tets((L[0], L[2], L[3]), (Q[0], Q[2], Q[3]))
    tube = np.array(tube, np.int64)
    tf = tube[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    tk, tcnt = np.unique(np.sort(tf, 1), axis=0, return_counts=True)
    tb = tk[tcnt == 1]
    start = tb[np.isin(tb, np.r_[lum[1], out_r[0]]).all(1)]  # ring-1 cross-section
    # junction: patch, strip to outer ring 1, ring-1 cross-section, lumen band 0 -> 1
    strip = zip_by_angle(X, list(jloop), list(out_r[0]), c0, a)
    # Interchanging the rings flips the quad diagonals. Reverse winding too
    # so the lumen still faces the same way and every rim edge stays fixed.
    lumen0 = band(lum[1], lum[0])[:, ::-1] if reverse_junction else band(lum[0], lum[1])
    plc = np.vstack([patch, strip, start, lumen0])
    ek = np.sort(np.concatenate([plc[:, [0, 1]], plc[:, [1, 2]], plc[:, [2, 0]]]), 1)
    _, cnt = np.unique(ek, axis=0, return_counts=True)
    if (cnt != 2).any():
        raise StubGateError(
            "shell", "junction shell not closed", {"edge_use": np.bincount(cnt).tolist()}
        )
    used, inv = np.unique(plc, return_inverse=True)
    try:
        tn, te = tetgen.TetGen(X[used], inv.reshape(-1, 3).astype(np.int32)).tetrahedralize(
            switches=prm.switches + "Q"
        )[:2]
    except RuntimeError as err:
        raise StubGateError("tetgen", str(err), {}) from err
    tn, te = np.asarray(tn), np.asarray(te, np.int64)
    gid = np.r_[used, len(X) + np.arange(len(tn) - len(used))]
    X = np.vstack([X, tn[len(used) :]])
    junction_tets = len(te)
    new_cells = np.vstack([gid[te], tube])
    allf = new_cells[:, [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]]].reshape(-1, 3)
    ak, acnt = np.unique(np.sort(allf, 1), axis=0, return_counts=True)
    bnd = ak[acnt == 1]
    ring_nodes = np.concatenate(lum)
    lumen = bnd[np.isin(bnd, ring_nodes).all(1)]
    pp = X[new_cells]
    vol = np.einsum(
        "ij,ij->i", np.cross(pp[:, 1] - pp[:, 0], pp[:, 2] - pp[:, 0]), pp[:, 3] - pp[:, 0]
    )
    new_cells[vol < 0] = new_cells[vol < 0][:, [1, 0, 2, 3]]
    # repairs (as the stubs stage): flips, then local re-tet, on the new cells and the atrial
    # cells under the junction patch (a patch dent can only leave a flat tet on the patch
    # otherwise); every cell keeps the label of the nearest cell centroid before the repair
    fl = J.RemeshParameters()
    cells_pre = np.vstack([cells, new_cells])
    lab_pre = np.r_[labels, np.full(len(new_cells), prm.label)]
    grp_pre = (
        np.r_[mesh["groups"], np.full(len(new_cells), prm.group)].astype(
            np.result_type(mesh["groups"].dtype, np.array(prm.group).dtype)
        )
        if "groups" in mesh
        else None
    )
    under = np.isin(cells, np.unique(patch)).sum(1) >= 3
    edit = np.r_[under, np.ones(len(new_cells), bool)]
    below0 = int(J.below_floor(X, new_cells, fl.floor_dihedral_deg, fl.floor_ratio).sum())
    cells2, edit, n_flips = V.flip_improve(
        X, cells_pre, edit, fl.floor_dihedral_deg, fl.floor_ratio
    )
    nx = len(X)
    X, cells2, edit, n_retet = V.retet_bad(X, cells2, edit, fl.floor_dihedral_deg, fl.floor_ratio)
    relax_moved = 0
    floor = (fl.floor_dihedral_deg, fl.floor_ratio)
    if reuse is None:
        left = J.below_floor(X, cells2, *floor)
    else:
        # Flips and local re-tetrahedrations preserve every noneditable cell in
        # order and only append nodes. Relaxation has not yet moved any vertex.
        left = np.empty(len(cells2), bool)
        left[~edit] = reuse.below_floor(mesh, *floor)[~under]
        left[edit] = J.below_floor(X, cells2[edit], *floor)
    if left.any():  # as the stubs stage: bounded relaxation of the nodes around what is left
        # lumen, cap and end ring nodes stay exact (calibre, venous root); the epicardial and
        # other old nodes move at most ``relax_old_mm``, the stub's own at most ``relax_new_mm``
        near = cKDTree(X[np.unique(cells2[left])]).query(X)[0] < prm.relax_zone_mm
        pin = np.zeros(len(X), bool)
        pin[tri[np.isin(sid, (LUMEN_ID, CAP_ID, WALL_ID))].ravel()] = True
        pin[mesh["vessel_end_nodes"]] = True
        pin[np.unique(np.concatenate(lum))] = (
            True  # the mouth and the stub's lumen rings (not yet tagged)
        )
        X, rr = V.relax_slivers(
            X, cells2, pin | ~near, np.arange(len(X)) < len(x), 5.0, 0.05, prm.relax_old_mm,
            prm.relax_new_mm, normal_cap_rel=0.05, samples=1500,
        )  # fmt: skip
        relax_moved = len(rr["moved_nodes"])
    j = cKDTree(X[cells_pre].mean(1)).query(X[cells2].mean(1))[1]
    lab2 = lab_pre[j]
    stub = lab2 == prm.label
    if grp_pre is not None:
        stub &= grp_pre[j] == prm.group
    order = np.r_[np.flatnonzero(~stub), np.flatnonzero(stub)]
    cells2, lab2 = cells2[order], lab2[order]
    old_lab = lab2[: int((~stub).sum())]
    old_grp = grp_pre[j][order][: int((~stub).sum())] if grp_pre is not None else None
    new_cells = cells2[int((~stub).sum()) :]
    atrial_edited = int(edit[order][: int((~stub).sum())].sum())
    # surfaces
    keys = lambda t: [tuple(sorted(r)) for r in np.asarray(t).tolist()]  # noqa: E731
    pk = set(keys(patch))
    cap_rows = np.r_[bore["cap"]["triangles"], bore["cap"]["twins"]].astype(int)
    old_cap = tri[bore["cap"]["triangles"]]
    cap_n = np.cross(x[old_cap[:, 1]] - x[old_cap[:, 0]], x[old_cap[:, 2]] - x[old_cap[:, 0]]).sum(
        0
    )
    sign = 1.0 if cap_n @ a > 0 else -1.0
    drop = np.zeros(len(tri), bool)
    drop[cap_rows] = True
    near_patch = np.flatnonzero((sid == EXTERIOR_ID) & np.isin(tri, patch).all(1))
    drop[near_patch] |= np.array([k in pk for k in keys(tri[near_patch])], bool)
    wall_rows = np.flatnonzero(sid == WALL_ID)
    wk = set(keys(bore["wall_faces"]))
    wall_rows = wall_rows[[k in wk for k in keys(tri[wall_rows])]]
    retag = Bo._orient_faces(X, cells2, tri[wall_rows])[:, [0, 2, 1]]  # 132 points into tissue
    lum_new = Bo._orient_faces(X, new_cells, lumen)[:, [0, 2, 1]]
    disk = C.disk_from_loop(X, list(lum[K]), sign * Tt[K])
    keep = ~drop
    keep[wall_rows] = False
    T2 = np.vstack([tri[keep], retag, lum_new, disk, disk])
    S2 = np.r_[sid[keep], np.full(len(retag) + len(lum_new), LUMEN_ID), np.full(len(disk), CAP_ID),
               np.full(len(disk), LUMEN_ID)]  # fmt: skip
    C2 = np.r_[clo[keep], np.zeros(len(retag) + len(lum_new) + len(disk), bool),
               np.ones(len(disk), bool)]  # fmt: skip
    out = dict(mesh)
    out.update(
        nodes=X * 1e-3, cells=cells2,
        labels=np.r_[old_lab, np.full(len(new_cells), prm.label)],
        triangles=T2, surface_ids=S2, closure_copy=C2,
    )  # fmt: skip
    if "groups" in mesh:
        gr = mesh["groups"]
        out["groups"] = np.r_[old_grp, np.full(len(new_cells), prm.group)].astype(
            np.result_type(gr.dtype, np.array(prm.group).dtype)
        )
    if "source_node" in mesh:
        out["source_node"] = np.r_[mesh["source_node"], -np.ones(len(X) - len(x), np.int64)]
    mmg = None
    if prm.mmg_target_mm and workdir is not None:
        from dataclasses import replace

        n_before = len(out["cells"])
        cs = out["labels"] == prm.label
        cs &= np.asarray(out.get("groups", np.full(len(cs), prm.group))) == prm.group
        free_v = np.zeros(len(X), bool)
        free_v[out["cells"][cs]] = True
        size = np.where(free_v, prm.mmg_target_mm, np.inf)
        rp = replace(
            remesh or J.RemeshParameters(), exterior_refs=prm.mmg_surfaces, hausd_mm=prm.hausd_mm,
            role_surface=None, fine_surface_labels=(), coarsen_surface_refs=(),
            ridge_angle_deg=None,
        )  # fmt: skip
        Path(workdir).mkdir(parents=True, exist_ok=True)
        src = out.get("source_node")
        out = J._band_pass(
            {k: v for k, v in out.items() if k != "source_node"}, workdir, rp, free_v, "cs_stub",
            freeze_required_star=False, size_override=size,
        )  # fmt: skip
        if src is not None:
            d, j = cKDTree(X).query(out["nodes"] * 1e3)
            out["source_node"] = np.where(d < 1e-9, src[j], -1)
        X = out["nodes"] * 1e3
        cs = out["labels"] == prm.label
        if "groups" in out:
            cs &= out["groups"] == prm.group
        new_cells = out["cells"][cs]
        mmg = dict(cells_before=n_before, cells_after=len(out["cells"]), stub_tets=int(cs.sum()))
    # gap of the outer wall to the remaining epicardium, per station
    rest = tri[(sid == EXTERIOR_ID) & ~clo & ~drop]
    w = np.random.default_rng(0).dirichlet([1, 1, 1], (len(rest), 6))
    kd = cKDTree((w[..., None] * x[rest][:, None]).sum(2).reshape(-1, 3))
    s_st = Rb * phi
    sb, gaps = outer_wall_gap(X, new_cells, out["triangles"], kd, c0, a, g, Rb, turn, out["cells"])
    gated = sb >= Ro + prm.gap_exempt_mm
    gaps = gaps.tolist()
    q_cells = J.below_floor(X, new_cells, fl.floor_dihedral_deg, fl.floor_ratio)
    rep = dict(
        bore_centre_out_mm=c0.round(3).tolist(), axis=a.round(4).tolist(), groove=g.round(4).tolist(),
        sides=N, circumradius_mm=R, inscribed_mm=r_in, vessel_radius_mm=r_v, outer_circumradius_mm=Ro,
        bend_radius_mm=Rb, turn_deg=float(np.degrees(turn)), length_mm=length, stations=K,
        station_mm=float(length / K), inner_side_outer_spacing_mm=float((Rb - Ro) * turn / K),
        inner_side_lumen_spacing_mm=float((Rb - R) * turn / K),
        junction_faces=len(patch), junction_tets=junction_tets, tube_tets=len(tube), junction_loop_nodes=len(jloop), new_tets=len(new_cells),
        steiner_points=int(len(tn) - len(used)), station_s_mm=s_st[1:].round(3).tolist(), gap_s_mm=sb.tolist(),
        gap_mm=gaps, gap_gated=gated.tolist(),
        min_gated_gap_mm=float(min(np.array(gaps)[gated])) if gated.any() else None,
        mmg=mmg, new_below_floor_before_repair=below0, atrial_cells_in_repair=atrial_edited, flips=n_flips, retet=n_retet,
        **({"relax_moved": relax_moved} if relax_moved else {}),
        added_nodes_retet=int(len(X) - nx), new_below_floor=int(q_cells.sum()),
        end_ring=end_ring,
    )  # fmt: skip
    if gated.any() and min(np.array(gaps)[gated]) < prm.min_gap_mm:
        raise StubGateError("gap", f"outer wall {min(np.array(gaps)[gated]):.3f} mm from the "
                            f"epicardium (limit {prm.min_gap_mm})", rep)  # fmt: skip
    log("cs_stub", {k: v for k, v in rep.items() if k not in ("gap_mm", "gap_gated")})
    return out, rep
