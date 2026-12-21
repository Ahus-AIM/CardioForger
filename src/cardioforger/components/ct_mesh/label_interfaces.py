"""Label interfaces of a tetrahedral heart mesh: measurement and clean-up (experimental).

``measure`` quantifies the interfaces (area, roughness, angles between neighboring interface
faces, spike cells, islands, thin bridges, direct atrium-ventricle contact); ``clean`` removes the
spikes and islands by relabeling cells (``relabel``) and then flattens the interface by moving the
interface-only nodes (``smooth_interfaces``) under an element-quality guard. Positions of nodes on
the outer, cavity, cap, disk and vessel-end sets never change; surface ids and connectivity never
change; cell volumes stay positive.
"""

from __future__ import annotations

from collections import deque

import numpy as np
from scipy import sparse
from scipy.sparse import csgraph

from cardioforger.components.ct_mesh import contract

FACES = contract.FACES
VENTRICULAR = (30, 31)
ATRIAL = (32, 33)
# labels the cleaner may touch; the arterial wall and rings take part, pad labels never do
PAD_LABELS = contract.PAD_LABELS
# a boundary-surface id is a rendering/solver contract: cells owning its faces keep a label of the
# owner set (contract ``WALL_OWNERS`` for the cavities, the chamber walls for the epicardium)
SURFACE_OWNERS = {
    **{k: set(v) for k, v in contract.WALL_OWNERS.items()},
    contract.EPICARDIUM: set(contract.MYOCARDIUM),
}


# ------------------------------------------------------------------------------------ topology
class Dual:
    """Face adjacency of the cells of a mesh."""

    def __init__(self, cells, n_nodes):
        cells = np.asarray(cells, dtype=np.int64)
        self.cells, self.n_nodes = cells, n_nodes
        faces = cells[:, FACES].reshape(-1, 3)
        owner = np.repeat(np.arange(len(cells)), 4)
        local = np.tile(np.arange(4), len(cells))
        s = np.sort(faces, axis=1)
        key = (s[:, 0] * n_nodes + s[:, 1]) * n_nodes + s[:, 2]
        order = np.argsort(key, kind="stable")
        ks = key[order]
        same = np.flatnonzero(ks[1:] == ks[:-1])
        if len(np.unique(ks[same])) != len(same):
            raise ValueError("a face is shared by more than two cells")
        first, second = order[same], order[same + 1]
        self.a, self.b = owner[first], owner[second]
        self.face_nodes = faces[first]  # winding outward of ``a``
        self.local_a, self.local_b = local[first], local[second]
        shared = np.zeros(len(faces), bool)
        shared[first] = shared[second] = True
        self.boundary_cells = owner[~shared]
        self.boundary_local = local[~shared]
        self.boundary_nodes = faces[~shared]

    def adjacency(self, mask=None):
        """Sparse symmetric face adjacency, optionally restricted to the cells in ``mask``."""
        a, b = self.a, self.b
        if mask is not None:
            keep = mask[a] & mask[b]
            a, b = a[keep], b[keep]
        n = len(self.cells)
        return sparse.coo_matrix(
            (np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), shape=(n, n)
        ).tocsr()


def arterial_lumen_owner(mesh, dual):
    """Assign shared material 40 to its nearest labeled arterial lumen through the wall."""
    tissue = mesh["labels"] == 40
    groups = mesh.get("groups")
    if groups is not None:
        tissue &= groups == "heart"
    centres = mesh["nodes"][mesh["cells"]].mean(axis=1)
    shared = tissue[dual.a] & tissue[dual.b]
    a, b = dual.a[shared], dual.b[shared]
    dist = np.linalg.norm(centres[a] - centres[b], axis=1)
    graph = sparse.coo_matrix(
        (np.tile(dist, 2), (np.r_[a, b], np.r_[b, a])), shape=(len(tissue), len(tissue))
    ).tocsr()
    n = len(mesh["nodes"])
    keys = _tri_keys(dual.boundary_nodes, n)
    distances = []
    for label in (175, 178):
        lumen = mesh["triangles"][mesh["surface_ids"] == label]
        at_surface = np.isin(keys, _tri_keys(lumen, n))
        seeds = np.unique(dual.boundary_cells[at_surface & tissue[dual.boundary_cells]])
        distances.append(csgraph.dijkstra(graph, indices=seeds, min_only=True)[tissue])
    distances = np.asarray(distances)
    # Unseeded passive cuffs remain obstacles. Extended aorta and PA segments retain
    # their explicit identities on meshes carrying the integrated outlet groups.
    owner = np.zeros(len(tissue), dtype=np.uint8)
    connected = np.isfinite(distances.min(axis=0))
    wall_ids = np.flatnonzero(tissue)[connected]
    owner[wall_ids] = np.array([175, 178])[distances[:, connected].argmin(axis=0)]
    if groups is not None:
        owner[groups == "AO"] = 175
        owner[groups == "PA"] = 178
    return owner


def cell_volumes(nodes, cells):
    v = nodes[cells]
    det = np.einsum("ij,ij->i", np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0]), v[:, 3] - v[:, 0])
    return det / 6.0


def _face_area_normal(nodes, tri):
    x = nodes[tri]
    n = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    norm = np.linalg.norm(n, axis=1)
    return 0.5 * norm, n / np.maximum(norm, 1e-300)[:, None]


def label_components(dual, labels, label):
    """Face-connected pieces of the cells of ``label``: (piece id per cell or -1, sizes)."""
    mask = labels == label
    ids = np.flatnonzero(mask)
    piece = np.full(len(labels), -1)
    if not len(ids):
        return piece, np.zeros(0, int)
    graph = dual.adjacency(mask)[ids][:, ids]
    count, comp = csgraph.connected_components(graph, directed=False)
    piece[ids] = comp
    return piece, np.bincount(comp, minlength=count)


# ----------------------------------------------------------------------------------- measures


def spike_cells(dual, labels):
    """Cells with at least three interior faces on cells of another label.

    Returns a bool mask and the number of such faces per cell."""
    n_other = np.zeros(len(labels), np.int8)
    differ = labels[dual.a] != labels[dual.b]
    np.add.at(n_other, dual.a[differ], 1)
    np.add.at(n_other, dual.b[differ], 1)
    return n_other >= 3, n_other


def _tail_cells(dual, labels):
    """Cells with at most one face neighbor of their own label that also touch another label:
    a one-face tip of the label body."""
    same = labels[dual.a] == labels[dual.b]
    n_same = np.zeros(len(labels), np.int8)
    np.add.at(n_same, dual.a[same], 1)
    np.add.at(n_same, dual.b[same], 1)
    return n_same


def _articulation_cells(dual, labels, label, piece_floor=20, cap=400):
    """Cells of ``label`` whose removal splits its piece; ``bridges`` leave at least two pieces of
    ``piece_floor`` cells or more, ``spurs`` cut off only pieces smaller than that."""
    import networkx as nx

    mask = labels == label
    keep = mask[dual.a] & mask[dual.b]
    graph = nx.Graph()
    graph.add_nodes_from(np.flatnonzero(mask).tolist())
    graph.add_edges_from(zip(dual.a[keep].tolist(), dual.b[keep].tolist(), strict=True))
    adjacency = {v: list(graph.adj[v]) for v in graph}
    bridges = spurs = 0
    for c in nx.articulation_points(graph):
        sizes = []
        seen_global = set()
        for start in adjacency[c]:
            if start in seen_global:
                continue
            queue, seen = deque([start]), {start}
            while queue and len(seen) < cap:
                u = queue.popleft()
                for w in adjacency[u]:
                    if w != c and w not in seen:
                        seen.add(w)
                        queue.append(w)
            seen_global |= seen
            sizes.append(len(seen))
        big = sum(s >= piece_floor for s in sizes)
        if big >= 2:
            bridges += 1
        else:
            spurs += 1
    return {"bridges": bridges, "spurs": spurs}


def _interface_surface(nodes, dual, labels, p, q, fixed_nodes):
    """Triangles of the interface of labels (p, q), oriented from p to q, with rim/fixed flags."""
    lp, lq = labels[dual.a], labels[dual.b]
    sel = ((lp == p) & (lq == q)) | ((lp == q) & (lq == p))
    tri = dual.face_nodes[sel].copy()
    flip = labels[dual.a[sel]] == q  # winding outward of a: a is q -> points from q to p
    tri[flip] = tri[flip][:, [0, 2, 1]]
    return tri, sel


def smooth_vertices(nodes, tri, fixed, iterations=30, lam=0.5, mu=-0.53):
    """Taubin smoothing of a triangle patch: patch vertices move in the surface (rim vertices along
    the rim), ``fixed`` vertices stay. Returns the new positions of all nodes of ``nodes``."""
    n = len(nodes)
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    srt = np.sort(edges, axis=1)
    key = srt[:, 0].astype(np.int64) * n + srt[:, 1]
    uniq, count = np.unique(key, return_counts=True)
    ua, ub = uniq // n, uniq % n
    manifold = count == 2
    rim_edge = ~manifold
    rim_vertex = np.zeros(n, bool)
    rim_vertex[ua[rim_edge]] = rim_vertex[ub[rim_edge]] = True

    def operator(use):
        row = np.concatenate([ua[use], ub[use]])
        col = np.concatenate([ub[use], ua[use]])
        adj = sparse.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
        deg = np.asarray(adj.sum(1)).ravel()
        return adj, deg

    adj_all, deg_all = operator(np.ones(len(uniq), bool))
    adj_rim, deg_rim = operator(rim_edge)
    x = nodes.copy()
    free = ~fixed
    for _ in range(iterations):
        for factor in (lam, mu):
            mean_all = adj_all @ x / np.maximum(deg_all, 1)[:, None]
            mean_rim = adj_rim @ x / np.maximum(deg_rim, 1)[:, None]
            mean = np.where(rim_vertex[:, None], mean_rim, mean_all)
            has = np.where(rim_vertex, deg_rim, deg_all) > 0
            move = free & has
            x[move] += factor * (mean[move] - x[move])
    return x


def _outer_nodes(dual, labels, nodes_n):
    """Nodes on the boundary of the cell complex (outer, cavity, cap rims, vessel ends)."""
    out = np.zeros(nodes_n, bool)
    out[dual.boundary_nodes.ravel()] = True
    return out


def measure(
    nodes,
    cells,
    labels,
    *,
    fixed_nodes=None,
    exclude_labels=PAD_LABELS,
    smoothing_iterations=10,
    min_faces=50,
    articulation=True,
):
    """Interface metrics of a mesh (SI or any consistent unit; areas in unit^2, volumes unit^3).

    ``fixed_nodes``: bool mask of nodes that do not move when the interface is smoothed (default:
    every node on the boundary of the cell set, i.e. outer, cavity and cap nodes).
    """
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells, np.int64)
    labels = np.asarray(labels, np.int64)
    keep = ~np.isin(labels, exclude_labels)
    if not keep.all():
        remap = np.cumsum(keep) - 1
        cells = cells[keep]
        labels = labels[keep]
        used = np.unique(cells)
        lut = np.full(len(nodes), -1)
        lut[used] = np.arange(len(used))
        cells = lut[cells]
        nodes = nodes[used]
        if fixed_nodes is not None:
            fixed_nodes = fixed_nodes[used]
        del remap
    dual = Dual(cells, len(nodes))
    volume = np.abs(cell_volumes(nodes, cells))
    present = np.unique(labels)
    fixed = _outer_nodes(dual, labels, len(nodes))
    if fixed_nodes is not None:
        fixed = fixed | fixed_nodes
    out = {
        "labels": {
            int(v): {"cells": int((labels == v).sum()), "volume": float(volume[labels == v].sum())}
            for v in present
        }
    }
    # interfaces
    lp, lq = labels[dual.a], labels[dual.b]
    area_all, _ = _face_area_normal(nodes, dual.face_nodes)
    pairs = {}
    for p in present:
        for q in present:
            if q <= p:
                continue
            tri, _sel = _interface_surface(nodes, dual, labels, p, q, fixed)
            if not len(tri):
                continue
            area, normal = _face_area_normal(nodes, tri)
            x_s = smooth_vertices(nodes, tri, fixed, smoothing_iterations)
            area_s, _ = _face_area_normal(x_s, tri)
            record = {"faces": len(tri), "area": float(area.sum())}
            if len(tri) >= min_faces:  # tiny patches shrink to nothing under any smoothing
                record["smoothed_area"] = float(area_s.sum())
                record["roughness"] = float(area.sum() / max(area_s.sum(), 1e-300))
            record.update(_neighbour_angles(tri, normal))
            pairs[f"{int(p)}-{int(q)}"] = record
    out["pairs"] = pairs
    out["interface_area_total"] = float(sum(r["area"] for r in pairs.values()))
    rated = [r for r in pairs.values() if "roughness" in r]
    out["roughness_total"] = float(
        sum(r["area"] for r in rated) / max(sum(r["smoothed_area"] for r in rated), 1e-300)
    )
    # spikes
    spike, n_other = spike_cells(dual, labels)
    n_same = _tail_cells(dual, labels)
    detached = n_same == 0
    out["spikes"] = {
        "cells": int(spike.sum()),
        "volume": float(volume[spike].sum()),
        "four_faces": int((n_other == 4).sum()),
        "detached_cells": int(detached.sum()),
        "detached_volume": float(volume[detached].sum()),
        "by_label": {
            int(v): {
                "cells": int((spike & (labels == v)).sum()),
                "volume": float(volume[spike & (labels == v)].sum()),
            }
            for v in present
            if (spike & (labels == v)).any()
        },
        "fraction_of_cells": float(spike.mean()),
    }
    # islands and bridges
    islands, bridges = {}, {}
    total_island_cells = 0
    for v in present:
        piece, sizes = label_components(dual, labels, v)
        main = int(np.argmax(sizes))
        small = [i for i in range(len(sizes)) if i != main]
        cells_in = int(sum(sizes[i] for i in small))
        total_island_cells += cells_in
        vol = float(sum(volume[piece == i].sum() for i in small))
        islands[int(v)] = {
            "pieces": len(sizes),
            "main_cells": int(sizes[main]),
            "island_pieces": len(small),
            "island_cells": cells_in,
            "island_volume": vol,
            "largest_island_cells": int(max((sizes[i] for i in small), default=0)),
        }
        if articulation:
            bridges[int(v)] = _articulation_cells(dual, labels, v)
    out["islands"] = islands
    out["islands_total_cells"] = total_island_cells
    out["bridges"] = bridges
    # direct contact of conducting atrial and ventricular cells
    vent = np.isin(labels, VENTRICULAR)
    atr = np.isin(labels, ATRIAL)
    direct = (vent[dual.a] & atr[dual.b]) | (atr[dual.a] & vent[dual.b])
    out["atrium_ventricle_contact"] = {
        "faces": int(direct.sum()),
        "area": float(area_all[direct].sum()),
        "by_pair": _count_pairs(lp[direct], lq[direct]),
    }
    return out


def _count_pairs(p, q):
    out = {}
    lo, hi = np.minimum(p, q), np.maximum(p, q)
    for a, b in {(int(i), int(j)) for i, j in zip(lo, hi, strict=True)}:
        out[f"{a}-{b}"] = int(((lo == a) & (hi == b)).sum())
    return out


def _neighbour_angles(tri, normal):
    """Angles (deg) between the normals of interface triangles sharing an edge of exactly two."""
    n = int(tri.max()) + 1
    edges = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    srt = np.sort(edges, axis=1)
    key = srt[:, 0].astype(np.int64) * n + srt[:, 1]
    owner = np.tile(np.arange(len(tri)), 3)
    order = np.argsort(key, kind="stable")
    ks, owner = key[order], owner[order]
    start = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
    count = np.diff(np.r_[start, len(ks)])
    two = start[count == 2]
    angle = np.degrees(
        np.arccos(np.clip(np.einsum("ij,ij->i", normal[owner[two]], normal[owner[two + 1]]), -1, 1))
    )
    out = {"nonmanifold_edges": int((count > 2).sum()), "interior_edges": len(two)}
    if len(angle):
        q = np.percentile(angle, [50, 90, 99])
        out.update(
            {
                "angle_p50_deg": float(q[0]),
                "angle_p90_deg": float(q[1]),
                "angle_p99_deg": float(q[2]),
                "fraction_above_60deg": float((angle > 60).mean()),
                "fraction_above_90deg": float((angle > 90).mean()),
            }
        )
    return out


def quality(nodes, cells):
    """Mean ratio and minimum dihedral (deg) of every cell."""
    mean_ratio, min_dihedral, _ = contract.element_quality(np.asarray(nodes), np.asarray(cells))
    return mean_ratio, min_dihedral


# ------------------------------------------------------------------------------------ relabel
def _tri_keys(tri, n):
    s = np.sort(np.asarray(tri, np.int64), axis=1)
    return (s[:, 0] * n + s[:, 1]) * n + s[:, 2]


def boundary_surface_ids(dual, triangles, surface_ids):
    """Surface id of every boundary face of the cell complex (-1: in no surface)."""
    n = dual.n_nodes
    kb = _tri_keys(dual.boundary_nodes, n)
    kt = _tri_keys(triangles, n)
    order = np.argsort(kt, kind="stable")
    pos = np.minimum(np.searchsorted(kt[order], kb), len(kt) - 1)
    hit = kt[order][pos] == kb
    return np.where(hit, np.asarray(surface_ids)[order][pos], -1)


def cell_less_nodes(dual, triangles, n_nodes, rim_only=False, surface_ids=None, only=None):
    """Nodes of surface triangles that are no face of a cell (disks, caps, outlets); with
    ``rim_only`` the nodes on boundary edges of those triangle sets (edge used by one triangle);
    ``only`` restricts the triangles to those surface ids."""
    n = dual.n_nodes
    kb = _tri_keys(dual.boundary_nodes, n)
    kt = _tri_keys(triangles, n)
    free = ~np.isin(kt, kb)
    if only is not None:
        free &= np.isin(np.asarray(surface_ids), only)
    tri = np.asarray(triangles)[free]
    mask = np.zeros(n_nodes, bool)
    if not rim_only:
        mask[tri.ravel()] = True
        return mask
    e = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    key = e[:, 0] * n + e[:, 1]
    uniq, count = np.unique(key, return_counts=True)
    rim = uniq[count == 1]
    mask[rim // n] = True
    mask[rim % n] = True
    return mask


class Constraints:
    """What a cell may become: owner sets of the surfaces it touches and the frozen set."""

    def __init__(
        self, dual, labels, triangles, surface_ids, vessel_end_nodes=None, frozen_extra=None
    ):
        self.dual = dual
        self.start_labels = np.asarray(labels).copy()
        face_sid = boundary_surface_ids(dual, triangles, surface_ids)
        owners = {}
        for s, c in zip(face_sid.tolist(), dual.boundary_cells.tolist(), strict=True):
            owners.setdefault(s, set()).add(int(labels[c]))
        for s, allowed in SURFACE_OWNERS.items():
            if s in owners:
                # the contract's owner sets, restricted to what the mesh already uses plus the
                # sets of the contract (a ring or wall that the contract admits on that surface)
                owners[s] = (
                    (owners[s] | allowed) if s in contract.CAVITY_SURFACES else owners[s] & allowed
                )
        self.owners = owners
        by_cell = {}
        for s, c in zip(face_sid.tolist(), dual.boundary_cells.tolist(), strict=True):
            by_cell.setdefault(int(c), set()).add(int(s))
        self.cell_surfaces = by_cell
        node_frozen = cell_less_nodes(
            dual,
            triangles,
            dual.n_nodes,
            rim_only=True,
            surface_ids=surface_ids,
            only=tuple(contract.ORIFICE_DISKS),
        )
        # a ring cell that holds a rim node of an orifice disk keeps its label (contract: the rim
        # lies in the ring); other cells may join the ring
        self.frozen = node_frozen[dual.cells].any(axis=1) & np.isin(labels, tuple(contract.RINGS))
        if vessel_end_nodes is not None and len(vessel_end_nodes):
            ends = np.zeros(dual.n_nodes, bool)
            ends[np.asarray(vessel_end_nodes)] = True
            self.frozen |= ends[dual.cells].any(axis=1)
        if frozen_extra is not None:
            self.frozen |= frozen_extra

    def allowed(self, cell, label):
        if self.frozen[cell]:
            return False
        surfaces = self.cell_surfaces.get(cell, ())
        if not all(label in self.owners[s] for s in surfaces):
            return False
        # a boundary face of a myocardial cell in neither a cavity surface nor 160 (id-less, or a
        # root lumen) counts against the epicardium coverage (contract): a cell may not become
        # myocardium there
        if label in contract.MYOCARDIUM and any(
            s not in (*contract.CAVITY_SURFACES, contract.EPICARDIUM) for s in surfaces
        ):
            return int(self.start_labels[cell]) in contract.MYOCARDIUM
        return True


def _node_cells(cells, n_nodes):
    flat = cells.ravel()
    order = np.argsort(flat, kind="stable")
    start = np.searchsorted(flat[order], np.arange(n_nodes + 1))
    return start, order // 4


def _label_matrix(labels, values):
    lut = {int(v): i for i, v in enumerate(values)}
    col = np.fromiter((lut[int(v)] for v in labels), np.int64, len(labels))
    return sparse.csr_matrix(
        (np.ones(len(labels)), (np.arange(len(labels)), col)), shape=(len(labels), len(values))
    )


def relabel(
    nodes,
    cells,
    labels,
    triangles,
    surface_ids,
    *,
    vessel_end_nodes=None,
    max_sweeps=60,
    min_gain=0.0,
    volume_tolerance=0.02,
    log=print,
):
    """Area-minimizing relabeling of cells under the constraints of ``Constraints``.

    The gain of giving a cell the label of some face neighbors is the area of its faces on cells
    of that label minus the area of its faces on cells of its own label (the decrease of the total
    interface area, in units of the median face area; a spike of three faces on the other label
    against one on its own gains about 2). A cell takes the label of the largest gain above
    ``min_gain`` if the move keeps the surface owner sets, keeps the old label's face connectivity
    (local star test), creates no new direct face contact between conducting atrial and ventricular
    cells, and keeps every label's volume within ``volume_tolerance`` of its start. Cells that share
    a node with a cell moved in this sweep wait for the next sweep.
    """
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells, np.int64)
    labels = np.asarray(labels, np.int64).copy()
    dual = Dual(cells, len(nodes))
    con = Constraints(dual, labels, triangles, surface_ids, vessel_end_nodes)
    vol = np.abs(cell_volumes(nodes, cells))
    area, _ = _face_area_normal(nodes, dual.face_nodes)
    unit = float(np.median(area))
    adjacency = dual.adjacency().tocsr()
    indptr, indices = adjacency.indptr, adjacency.indices
    # face area per adjacency entry (same ordering as csr data after building with areas)
    weights = sparse.coo_matrix(
        (np.concatenate([area, area]), (np.r_[dual.a, dual.b], np.r_[dual.b, dual.a])),
        shape=(len(cells),) * 2,
    ).tocsr()
    n_start, n_owner = _node_cells(cells, len(nodes))
    values = np.unique(labels)
    start_volume = {int(v): float(vol[labels == v].sum()) for v in values}
    volume = dict(start_volume)
    history = []
    for sweep in range(max_sweeps):
        onehot = _label_matrix(labels, values)
        faces_area = (weights @ onehot).toarray() / unit  # (cells, labels): face area per label
        own = faces_area[np.arange(len(labels)), np.searchsorted(values, labels)]
        gain = faces_area - own[:, None]
        gain[np.arange(len(labels)), np.searchsorted(values, labels)] = -np.inf
        best = gain.argmax(1)
        best_gain = gain[np.arange(len(labels)), best]
        candidates = np.flatnonzero(best_gain > min_gain + 1e-12)
        candidates = candidates[np.argsort(-best_gain[candidates], kind="stable")]
        locked = np.zeros(len(labels), bool)
        moves = 0
        for c in candidates:
            if locked[c]:
                continue
            p = int(labels[c])
            nb = indices[indptr[c] : indptr[c + 1]]
            # best allowed label by gain order
            order = np.argsort(-gain[c], kind="stable")
            for k in order:
                if gain[c, k] <= min_gain + 1e-12:
                    break
                q = int(values[k])
                if not con.allowed(int(c), q):
                    continue
                if abs(volume[p] - vol[c] - start_volume[p]) > volume_tolerance * start_volume[p]:
                    continue
                if abs(volume[q] + vol[c] - start_volume[q]) > volume_tolerance * start_volume[q]:
                    continue
                if not _keeps_connected(c, nb, labels, p, cells, n_start, n_owner, indptr, indices):
                    continue
                if _contact_change(labels, nb, p, q) > 0:
                    continue
                labels[c] = q
                volume[p] -= vol[c]
                volume[q] += vol[c]
                around = np.concatenate([n_owner[n_start[v] : n_start[v + 1]] for v in cells[c]])
                locked[around] = True
                moves += 1
                break
        history.append(moves)
        log(f"relabel sweep {sweep}: {moves} moves ({len(candidates)} candidates)")
        if moves == 0:
            break
    return labels, {
        "moves": int(sum(history)),
        "sweeps": history,
        "frozen_cells": int(con.frozen.sum()),
    }


def dissolve_islands(
    nodes,
    cells,
    labels,
    triangles,
    surface_ids,
    *,
    vessel_end_nodes=None,
    volume_tolerance=0.02,
    log=print,
):
    """Remove every face-connected piece of a label that is not its largest piece.

    First the island is peeled from outside: its cell with most face area on other labels takes the
    allowed label with most face area (same constraints as ``relabel`` but the old label's
    connectivity is not tested; the contact rule and the volume budget are). An island that cannot
    be peeled is joined to the main piece instead, by relabeling the shortest chain of allowed
    cells between them to the island's label. Returns (labels, record)."""
    nodes = np.asarray(nodes, float)
    cells = np.asarray(cells, np.int64)
    labels = np.asarray(labels, np.int64).copy()
    dual = Dual(cells, len(nodes))
    con = Constraints(dual, labels, triangles, surface_ids, vessel_end_nodes)
    vol = np.abs(cell_volumes(nodes, cells))
    area, _ = _face_area_normal(nodes, dual.face_nodes)
    adjacency = dual.adjacency().tocsr()
    indptr, indices = adjacency.indptr, adjacency.indices
    face_area = sparse.coo_matrix(
        (np.concatenate([area, area]), (np.r_[dual.a, dual.b], np.r_[dual.b, dual.a])),
        shape=(len(cells),) * 2,
    ).tocsr()
    values = np.unique(labels)
    start_volume = {int(v): float(vol[labels == v].sum()) for v in values}
    volume = dict(start_volume)
    record = {"peeled": 0, "bridged": 0, "stuck": []}

    def islands():
        out = []
        for v in values:
            piece, sizes = label_components(dual, labels, v)
            main = int(np.argmax(sizes))
            out.extend(
                (int(v), np.flatnonzero(piece == i), int(np.flatnonzero(piece == main)[0]))
                for i in range(len(sizes))
                if i != main
            )
        return out

    for _ in range(50):
        todo = islands()
        if not todo:
            break
        progress = False
        for label, ids, _main_cell in todo:
            remaining = set(int(c) for c in ids)
            while remaining:
                best = None
                for c in remaining:
                    nb = indices[indptr[c] : indptr[c + 1]]
                    other = [int(m) for m in nb if labels[m] != label]
                    if not other:
                        continue
                    row = face_area.getrow(c)
                    by_label = {}
                    for m, a in zip(row.indices, row.data, strict=True):
                        if labels[m] != label:
                            by_label[int(labels[m])] = by_label.get(int(labels[m]), 0.0) + a
                    for q in sorted(by_label, key=lambda key: -by_label[key]):
                        if not con.allowed(c, q):
                            continue
                        if (
                            abs(volume[label] - vol[c] - start_volume[label])
                            > volume_tolerance * start_volume[label]
                        ):
                            continue
                        if (
                            abs(volume[q] + vol[c] - start_volume[q])
                            > volume_tolerance * start_volume[q]
                        ):
                            continue
                        if _contact_change(labels, nb, label, q) > 0:
                            continue
                        score = sum(by_label.values())
                        if best is None or score > best[0]:
                            best = (score, c, q)
                        break
                if best is None:
                    break
                _, c, q = best
                volume[label] -= vol[c]
                volume[q] += vol[c]
                labels[c] = q
                remaining.discard(c)
                record["peeled"] += 1
                progress = True
            if remaining:
                # join to the main piece through allowed cells
                chain = _bridge(dual, labels, con, label, sorted(remaining), indptr, indices)
                if chain is not None:
                    for c in chain:
                        volume[int(labels[c])] -= vol[c]
                        volume[label] += vol[c]
                        labels[c] = label
                    record["bridged"] += 1
                    progress = True
        if not progress:
            break
    record["stuck"] = [
        {"label": label, "cells": [int(c) for c in ids]} for label, ids, _ in islands()
    ]
    log(
        f"dissolve_islands: peeled {record['peeled']}, bridged {record['bridged']}, "
        f"stuck {len(record['stuck'])}"
    )
    return labels, record


def _bridge(dual, labels, con, label, island, indptr, indices):
    """Shortest chain of cells (other labels, allowed to take ``label``) from an island to the main
    piece of ``label``; None if there is none."""
    piece, sizes = label_components(dual, labels, label)
    main = int(np.argmax(sizes))
    in_island = set(int(c) for c in island)
    parent = {int(c): None for c in island}
    queue = deque(parent)
    while queue:
        u = queue.popleft()
        for w in indices[indptr[u] : indptr[u + 1]]:
            w = int(w)
            if w in parent:
                continue
            if labels[w] == label and piece[w] == main:
                chain, v = [], u
                while v is not None and v not in in_island:
                    chain.append(v)
                    v = parent[v]
                return chain
            if labels[w] != label and con.allowed(w, label):
                parent[w] = u
                queue.append(w)
    return None


def _contact_change(labels, neighbours, p, q):
    """Change in the number of direct conducting atrium-ventricle faces when a cell goes p -> q."""

    def contact(label):
        if label in VENTRICULAR:
            return int(np.isin(labels[neighbours], ATRIAL).sum())
        if label in ATRIAL:
            return int(np.isin(labels[neighbours], VENTRICULAR).sum())
        return 0

    return contact(q) - contact(p)


def _keeps_connected(c, face_neighbours, labels, p, cells, n_start, n_owner, indptr, indices):
    same = [int(n) for n in face_neighbours if labels[n] == p]
    if len(same) <= 1:
        return True
    star = set()
    for k in cells[c]:
        for o in n_owner[n_start[k] : n_start[k + 1]]:
            if o != c and labels[o] == p:
                star.add(int(o))
    seen = {same[0]}
    queue = deque([same[0]])
    targets = set(same[1:])
    while queue and targets:
        u = queue.popleft()
        for w in indices[indptr[u] : indptr[u + 1]]:
            if w in star and w not in seen:
                seen.add(int(w))
                targets.discard(int(w))
                queue.append(int(w))
    return not targets


# ------------------------------------------------------------------------------- node smoothing
def interface_complex(dual, labels):
    """Triangles between cells of different labels and the classes of their nodes.

    Returns ``tri`` (faces of the interface), ``junction_edges`` ((E, 2) edges of three or more
    interface triangles), and the edge multiplicity table."""
    differ = labels[dual.a] != labels[dual.b]
    tri = dual.face_nodes[differ]
    n = dual.n_nodes
    edges = np.sort(np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]]), axis=1)
    key = edges[:, 0] * n + edges[:, 1]
    uniq, count = np.unique(key, return_counts=True)
    return tri, np.column_stack([uniq // n, uniq % n]), count


def _quality_arrays(nodes, cells):
    mean_ratio, min_dihedral, _ = contract.element_quality(nodes, cells)
    return mean_ratio, min_dihedral


SLIDE_SURFACES = (130, 131, 132, 133, 160)


def _slide_nodes(dual, face_sid, nodes, fixed, flat_deg):
    """Boundary nodes that may slide within their surface: all incident boundary faces carry the
    one id of ``SLIDE_SURFACES`` and their normals stay within ``flat_deg`` of the mean normal.
    Returns (bool mask, (n, 3) mean unit normals)."""
    n = len(nodes)
    tri = dual.boundary_nodes
    area, normal = _face_area_normal(nodes, tri)
    # winding of boundary faces is outward of their cell: ``normal`` is outward
    sid_min = np.full(n, 10**6)
    sid_max = np.full(n, -(10**6))
    accum = np.zeros((n, 3))
    for k in range(3):
        np.minimum.at(sid_min, tri[:, k], face_sid)
        np.maximum.at(sid_max, tri[:, k], face_sid)
        np.add.at(accum, tri[:, k], normal * area[:, None])
    mean = accum / np.maximum(np.linalg.norm(accum, axis=1), 1e-300)[:, None]
    worst = np.ones(n)
    for k in range(3):
        cosine = np.einsum("ij,ij->i", normal, mean[tri[:, k]])
        np.minimum.at(worst, tri[:, k], cosine)
    ok = (sid_min == sid_max) & np.isin(sid_min, SLIDE_SURFACES)
    ok &= worst >= np.cos(np.radians(flat_deg))
    ok &= ~np.asarray(fixed, bool)
    return ok, mean


def _independent_batches(cells, free, n_nodes, rng):
    """Batches of free nodes, no two of a batch in a common cell (random-priority peeling)."""
    priority = rng.permutation(n_nodes).astype(np.int64)
    remaining = free.copy()
    batches = []
    while remaining.any():
        cell_min = np.where(remaining[cells], priority[cells], np.iinfo(np.int64).max).min(axis=1)
        chosen = remaining.copy()
        for k in range(4):
            node = cells[:, k]
            lose = remaining[node] & (priority[node] != cell_min)
            chosen[node[lose]] = False
        batches.append(np.flatnonzero(chosen))
        remaining &= ~chosen
        # nodes of a common cell with a chosen node wait in the next batch (they stay in remaining)
    return batches


def relax_free_nodes(x, cells, free, floor_r, floor_d, *, passes=4, seed=0):
    """Move the ``free`` nodes toward the mean of their edge neighbors where that raises the worst
    mean ratio of their cells without taking any cell below its floor. Returns the new nodes."""
    x = x.copy()
    n = len(x)
    rng = np.random.default_rng(seed)
    flat = cells.ravel()
    order = np.argsort(flat, kind="stable")
    start = np.searchsorted(flat[order], np.arange(n + 1))
    star_cell = order // 4
    pairs = np.concatenate(
        [
            cells[:, a : a + 1] * n + cells[:, b : b + 1]
            for a in range(4)
            for b in range(4)
            if a != b
        ]
    )
    pairs = np.unique(pairs.ravel())
    adj = sparse.csr_matrix((np.ones(len(pairs)), (pairs // n, pairs % n)), shape=(n, n))
    deg = np.asarray(adj.sum(1)).ravel()
    batches = _independent_batches(cells, free, n, rng)
    for _ in range(passes):
        for batch in batches:
            mean = (adj[batch] @ x) / deg[batch][:, None]
            for blend in (1.0, 0.5):
                cand = x[batch] + blend * (mean - x[batch])
                pair_node = np.repeat(np.arange(len(batch)), start[batch + 1] - start[batch])
                pair_cell = np.concatenate([star_cell[start[b] : start[b + 1]] for b in batch])
                pts = x[cells[pair_cell]].copy()
                slot = (cells[pair_cell] == batch[pair_node][:, None]).argmax(1)
                new_pts = pts.copy()
                new_pts[np.arange(len(pair_cell)), slot] = cand[pair_node]
                local = np.arange(4 * len(pair_cell)).reshape(-1, 4)
                r_old, _ = _quality_arrays(pts.reshape(-1, 3), local)
                r_new, d_new = _quality_arrays(new_pts.reshape(-1, 3), local)
                vol_new = cell_volumes(new_pts.reshape(-1, 3), local)
                vol_old = cell_volumes(pts.reshape(-1, 3), local)
                ok_cell = (
                    (r_new >= floor_r[pair_cell])
                    & (d_new >= floor_d[pair_cell])
                    & (vol_new * np.sign(vol_old) > 0)
                )
                better = np.full(len(batch), np.inf)
                worse = np.full(len(batch), np.inf)
                np.minimum.at(worse, pair_node, r_old)
                np.minimum.at(better, pair_node, r_new)
                ok = np.ones(len(batch), bool)
                np.logical_and.at(ok, pair_node, ok_cell)
                accept = ok & (better > worse)
                x[batch[accept]] = cand[accept]
    return x


def label_volumes(nodes, cells, labels, values):
    vol = np.abs(cell_volumes(nodes, cells))
    return np.array([vol[labels == v].sum() for v in values])


class _VolumeCorrector:
    """Shift the interior interface nodes of every label pair along the interface normal so that
    the label volumes return to their start values (first order: the swept volume of a patch is
    its area times the mean normal shift)."""

    def __init__(self, dual, labels, x0, values, nodes_ok, junction_node):
        self.values = values
        self.labels = labels
        la, lb = labels[dual.a], labels[dual.b]
        differ = la != lb
        self.tri = dual.face_nodes[differ]
        lo = np.minimum(la[differ], lb[differ])
        hi = np.maximum(la[differ], lb[differ])
        self.flip = la[differ] != lo  # winding is outward of a: points from a to b
        self.pair_lo = np.searchsorted(values, lo)
        self.pair_hi = np.searchsorted(values, hi)
        k = len(values)
        self.pair_id = self.pair_lo * k + self.pair_hi
        pairs = np.unique(self.pair_id)
        self.pairs = pairs
        self.pair_of_node = np.full(len(x0), -1)
        for corner in range(3):
            self.pair_of_node[self.tri[:, corner]] = self.pair_id
        self.pair_of_node[~nodes_ok | junction_node] = -1
        self.nodes_ok = nodes_ok & ~junction_node
        self.k = k
        self.v0 = label_volumes(x0, dual.cells, labels, values)
        self.dual = dual

    def normals(self, x):
        area, normal = _face_area_normal(x, self.tri)
        normal = np.where(self.flip[:, None], -normal, normal)
        accum = np.zeros((len(x), 3))
        weight = area[:, None] * normal
        for corner in range(3):
            np.add.at(accum, self.tri[:, corner], weight)
        length = np.linalg.norm(accum, axis=1)
        accum = accum / np.maximum(length, 1e-300)[:, None]
        return accum, area

    def correct(self, x, target):
        """Return the displacement ``target`` plus normal shifts that restore the label volumes."""
        v_new = label_volumes(target, self.dual.cells, self.labels, self.values)
        dv = self.v0 - v_new  # volume to restore per label
        normal, area = self.normals(target)
        # swept area per unit shift: a face moves with the share of its nodes that can be shifted
        shiftable = (self.pair_of_node[self.tri] == self.pair_id[:, None]).sum(axis=1) / 3.0
        pair_area = np.bincount(self.pair_id, weights=area * shiftable, minlength=self.k * self.k)
        use = [pid for pid in self.pairs if pair_area[pid] > 1e-12]
        matrix = np.zeros((self.k, len(use)))
        for j, pid in enumerate(use):
            lo, hi = divmod(pid, self.k)
            # shifting the interface by delta along the normal (lo -> hi): lo +A delta, hi -A delta
            matrix[lo, j] += pair_area[pid]
            matrix[hi, j] -= pair_area[pid]
        delta, *_ = np.linalg.lstsq(matrix, dv, rcond=None)
        shift = np.zeros(len(x))
        for j, pid in enumerate(use):
            shift[self.pair_of_node == pid] = delta[j]
        return target + shift[:, None] * normal


def smooth_interfaces(
    nodes,
    cells,
    labels,
    triangles,
    surface_ids,
    fixed=None,
    *,
    slide=False,
    flat_deg=25.0,
    rounds=6,
    iterations=20,
    lam=0.5,
    mu=-0.53,
    soft_ratio=0.18,
    soft_dihedral=12.0,
    relax_radius=2,
    volume_correct=True,
    log=print,
):
    """Move interface nodes onto a Taubin-smoothed interface complex under a quality guard.

    Interior surface nodes move in the interface, junction nodes (three or more labels) along their
    junction curve. Boundary nodes never move by default (the outer, cavity and cap surfaces stay
    exactly as they are; measured on the template, sliding them changes the roughness by 0.002 and
    the surfaces by up to 0.46 mm). With ``slide=True`` boundary nodes on one smooth cavity or
    epicardial surface (all incident boundary faces of one id of ``SLIDE_SURFACES``, normals within
    ``flat_deg``) move
    along the curve where the interface meets that surface, within the tangent plane. Every other
    boundary node, ``fixed`` node, junction point with other than two curve neighbors and node
    off the interface stays during the interface step. A displacement is cut back by halving for
    every node of a cell whose mean ratio or minimum dihedral falls below
    ``max(min(0.97 old, soft), worst old)`` (old: the input mesh), so the worst cell never gets
    worse; cell volumes stay positive. After each interface step the free interior nodes within
    ``relax_radius`` edges of the interface relax toward better cell quality under the same floors.
    Returns (nodes, record).
    """
    x0 = np.asarray(nodes, float).copy()
    cells = np.asarray(cells, np.int64)
    labels = np.asarray(labels, np.int64)
    n = len(x0)
    dual = Dual(cells, n)
    fixed_mask = np.zeros(n, bool) if fixed is None else np.asarray(fixed, bool).copy()
    fixed_mask |= cell_less_nodes(dual, triangles, n, rim_only=True)  # every cap and disk rim
    boundary = np.zeros(n, bool)
    boundary[dual.boundary_nodes.ravel()] = True
    face_sid = boundary_surface_ids(dual, triangles, surface_ids)
    tri, edges, count = interface_complex(dual, labels)
    key_all = edges[:, 0] * n + edges[:, 1]
    be = np.sort(
        np.concatenate(
            [
                dual.boundary_nodes[:, [0, 1]],
                dual.boundary_nodes[:, [1, 2]],
                dual.boundary_nodes[:, [2, 0]],
            ]
        ),
        axis=1,
    )
    boundary_key = np.unique(be[:, 0] * n + be[:, 1])
    on_boundary_edge = np.isin(key_all, boundary_key)
    junction_edge = (count >= 3) & ~on_boundary_edge
    rim_edge = on_boundary_edge
    surface_edge = ~on_boundary_edge & (count >= 2)

    def build(e):
        row = np.concatenate([e[:, 0], e[:, 1]])
        col = np.concatenate([e[:, 1], e[:, 0]])
        adj = sparse.coo_matrix((np.ones(len(row)), (row, col)), shape=(n, n)).tocsr()
        return adj, np.asarray(adj.sum(1)).ravel()

    adj_all, deg_all = build(edges[surface_edge | junction_edge | rim_edge])
    adj_jun, deg_jun = build(edges[junction_edge])
    adj_rim, deg_rim = build(edges[rim_edge])
    interface_node = np.zeros(n, bool)
    interface_node[tri.ravel()] = True
    on_junction = deg_jun > 0
    slidable, normal = _slide_nodes(dual, face_sid, x0, fixed_mask, flat_deg)
    if not slide:
        slidable[:] = False
    interior = interface_node & ~boundary & ~fixed_mask
    movable_interior = interior & (~on_junction | (deg_jun == 2))
    movable_slide = interface_node & boundary & slidable & (deg_rim == 2)
    movable = movable_interior | movable_slide
    log(
        f"smooth_interfaces: {int(movable_interior.sum())} interior + "
        f"{int(movable_slide.sum())} sliding "
        f"of {int(interface_node.sum())} interface nodes"
    )
    # nodes the relaxation may move: interior, off the interface, within relax_radius edges of it
    mesh_adj = sparse.csr_matrix(
        (
            np.ones(len(cells) * 12),
            (np.repeat(cells, 3, axis=1).ravel(), np.tile(cells, (1, 3)).ravel()),
        ),
        shape=(n, n),
    )
    near = interface_node.copy()
    for _ in range(relax_radius):
        near = near | ((mesh_adj @ near.astype(float)) > 0)
    free = near & ~boundary & ~fixed_mask & ~interface_node
    ratio0, dih0 = _quality_arrays(x0, cells)
    floor_r = np.maximum(np.minimum(0.97 * ratio0, soft_ratio), ratio0.min())
    floor_d = np.maximum(np.minimum(0.97 * dih0, soft_dihedral), dih0.min())
    sign0 = np.sign(cell_volumes(x0, cells))

    def guarded_move(x, target, allowed):
        """Move toward ``target`` (nodes in ``allowed``), halving the move of every node of a cell
        that would fall below its floor; returns the new nodes."""
        scale = np.where(allowed, 1.0, 0.0)
        for r_ in range(40):
            xt_ = x + scale[:, None] * (target - x)
            ratio, dih = _quality_arrays(xt_, cells)
            bad = (ratio < floor_r) | (dih < floor_d) | (cell_volumes(xt_, cells) * sign0 <= 0)
            if not bad.any():
                return xt_
            culprits = np.unique(cells[bad])
            scale[culprits] = scale[culprits] * 0.5 if r_ < 12 else 0.0
        raise RuntimeError("quality guard did not converge")

    x = x0.copy()
    history = []
    values = np.unique(labels)
    corrector = _VolumeCorrector(dual, labels, x0, values, movable_interior, on_junction)
    for rnd in range(rounds):
        xs = x.copy()
        for _ in range(iterations):
            for factor in (lam, mu):
                mean_all = adj_all @ xs / np.maximum(deg_all, 1)[:, None]
                mean_jun = adj_jun @ xs / np.maximum(deg_jun, 1)[:, None]
                mean_rim = adj_rim @ xs / np.maximum(deg_rim, 1)[:, None]
                mean = np.where(on_junction[:, None], mean_jun, mean_all)
                mean = np.where(movable_slide[:, None], mean_rim, mean)
                xs[movable] += factor * (mean[movable] - xs[movable])
        d = xs - x
        along = np.einsum("ij,ij->i", d, normal)
        d[movable_slide] -= along[movable_slide, None] * normal[movable_slide]
        x = guarded_move(x, x + d, movable)
        if volume_correct:
            for _ in range(4):
                x = guarded_move(x, corrector.correct(x, x), movable_interior & ~on_junction)
        x = relax_free_nodes(x, cells, free, floor_r, floor_d, seed=rnd)
        history.append(label_volumes(x, cells, labels, values) / corrector.v0 - 1)
    moved = np.linalg.norm(x - x0, axis=1)
    v_end = label_volumes(x, cells, labels, values)
    return x, {
        "label_volume_change": {
            int(v): float(e / b - 1) for v, e, b in zip(values, v_end, corrector.v0, strict=True)
        },
        "interior_movable": int(movable_interior.sum()),
        "sliding_movable": int(movable_slide.sum()),
        "relaxable": int(free.sum()),
        "moved": int((moved > 0).sum()),
        "max_label_volume_change_per_round": [float(np.abs(h).max()) for h in history],
        "max_move_mm": float(moved.max() * 1e3),
        "mean_move_mm": float(moved[movable].mean() * 1e3),
        "max_slide_mm": float(moved[movable_slide].max() * 1e3) if movable_slide.any() else 0.0,
    }


# ------------------------------------------------------------------------------------- clean
def clean(
    mesh,
    *,
    labels=None,
    min_gain=0.5,
    volume_tolerance=0.01,
    smooth=True,
    slide=False,
    rounds=6,
    soft_ratio=0.18,
    soft_dihedral=12.0,
    log=print,
):
    """Clean the label interfaces of a builder mesh dict (``nodes`` in metres, ``cells``,
    ``labels``, ``triangles``, ``surface_ids``, optional ``vessel_end_nodes``).

    1. ``relabel``: spikes (cells with at least two more faces on another label than on their own)
       take the label of their neighbors;
    2. ``dissolve_islands``: face-disconnected pieces of a label are peeled or bridged;
    3. ``smooth_interfaces`` (``smooth=True``): interface nodes move onto a smoothed interface under
       the quality guard.

    ``labels``: the labels of a cleaned mesh of the same connectivity (for example the cleaned
    template, transferred by cell id to a fitted heart): steps 1 and 2 are skipped and these labels
    are used. Connectivity, surface ids and rows other than ``labels`` and ``nodes`` are unchanged.
    Applies to the template and every variant of it with the same label and surface conventions.
    Returns (new dict, report dict)."""
    out = dict(mesh)
    nodes = np.asarray(mesh["nodes"], float)
    cells = np.asarray(mesh["cells"], np.int64)
    labels0 = np.asarray(mesh["labels"], np.int64)
    ends = mesh.get("vessel_end_nodes")
    triangles, sids = mesh["triangles"], mesh["surface_ids"]
    report = {"before": measure(nodes, cells, labels0, articulation=False)}
    if labels is None:
        new, report["relabel"] = relabel(
            nodes,
            cells,
            labels0,
            triangles,
            sids,
            vessel_end_nodes=ends,
            min_gain=min_gain,
            volume_tolerance=volume_tolerance,
            log=log,
        )
        new, report["islands"] = dissolve_islands(
            nodes,
            cells,
            new,
            triangles,
            sids,
            vessel_end_nodes=ends,
            volume_tolerance=volume_tolerance,
            log=log,
        )
    else:
        new = np.asarray(labels, np.int64).copy()
        if new.shape != labels0.shape:
            raise ValueError("transferred labels do not match the cells")
        report["relabel"] = {"transferred": True}
    x = nodes
    if smooth:
        fixed = np.zeros(len(nodes), bool)
        if ends is not None and len(ends):
            fixed[np.asarray(ends)] = True
        x, report["smooth"] = smooth_interfaces(
            nodes,
            cells,
            new,
            triangles,
            sids,
            fixed,
            slide=slide,
            rounds=rounds,
            soft_ratio=soft_ratio,
            soft_dihedral=soft_dihedral,
            log=log,
        )
    out["labels"] = new.astype(np.asarray(mesh["labels"]).dtype)
    out["nodes"] = x
    report["after"] = measure(x, cells, new)
    report["changed_cells"] = int((new != labels0).sum())
    return out, report
