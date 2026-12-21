"""Prescribed blood flow of the vessels outside the simulated heart: ``vessel-flow-v2``.

A cheap, post hoc, rigid-vessel flow for the layered anatomical model (v2). It is not a solve:
there is no pressure, no wave delay, no storage and no feedback. The simulated heart gives the
flow through its eight ports over the saved beats (``vessel_flow_ports``); this module shares it
over the centerline graph of the patient's vessels and turns the share of a branch into a
velocity field of the lumen.

Record (a directory, ``write`` / ``VesselFlowRecord.load``): ``vessel-flow.json`` (identities,
provenance, rules, timing, ``arrays_sha256``) and ``vessel-flow.npz``:

* ``time_s`` [T] and ``port_flow_m3_s`` [T, 8] (``PORT_NAMES`` order, positive in the physiological
  direction: out of the heart through ``aortic`` and ``pulmonary``, into it through the rest);
* per graph node ``outlet``: the share of the port flow that leaves through the open end of a
  vessel there (the CT crop, or a resolved end), so that the shares of the outlets of a port sum
  to one;
* per graph node ``n`` the segment ``parent[n] -> n``: ``weight`` (its share of the port flow,
  mass-conserving at every bifurcation), ``sign`` (+1 when the flow runs ``parent -> n``) and
  ``port`` (index into ``PORT_NAMES``, -1 where no port feeds it). ``Q_segment(t) = weight *
  port_flow(t)[port]``;
* per node the section of the CT body perpendicular to the centerline: ``section_area_mm2``,
  ``delta_ref_mm`` (largest wall distance in the section) and ``profile_integral_mm2`` (the
  integral of the profile over the section), which make the section flux exactly ``Q``.

Split rule. Starting at the port node, the flow divides at every node between the daughters that
leave it in proportion to the Murray capacity of each (the smaller of its own radius cubed and the
sum of the capacities of what it feeds, terminals counting their own radius cubed); the weights
of the daughters sum to the weight of the segment that feeds the node. A system that fills the
heart (cavae, veins) uses the same shares for the tributaries (flow runs the other way). The
total flow into the heart through the two cavae and through the four pulmonary veins is split
between their ports by the same rule applied at the port level (``venous_split_fractions``: the
capacity of the subtree below each port), not by the area of the native caps the replay uses:
the CT veins have their own calibres, and the native venous stubs are replaced. The rule used is
written to the manifest (``port_split``).

Field. Inside a lumen (negative signed distance of the vessel body, ``vessel_layer``) the
velocity is ``v = sum_j w_j(x) * Q_j(t) * P(delta / delta_ref_j) / N_j * t_j``: the graph gives the
nearest segments ``j`` (station, direction ``t_j``) blended by a softmax of their calibre-scaled
distance so that the field is continuous at bifurcations and segment joins; ``P`` is the profile,
``delta = -distance`` the distance to the wall, ``N_j`` its section integral. The section flux is
``Q_j`` and the section mean ``Q_j / A_j``; the velocity is zero at the wall and outside every
lumen. Profile: ``P(rho) = 1 - (1 - rho) ** 8``, ``rho = delta / delta_ref`` (``1 - rho`` is the
relative radius of a round section): the blunt, wall-anchored profile of the large pulsatile
arteries and veins (Womersley number far above one: a flat core inside a thin wall layer), with
zero value and finite slope at the wall and a mean of 0.8 of the center value in a round section.
``delta_ref`` is the largest wall distance of the section, at most the 5 mm band of the body
distance, so a vessel wider than 10 mm has a flat core inside a 5 mm wall layer. A section that
a junction, a bend or the crop face cuts to a sliver would give several times the velocity of
its vessel; its integral is therefore not allowed below 0.6 of the round section of the graph
radius (the flux there is then less than ``Q``; ``manifest["sections"]`` counts them).
"""

import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy.vessel_flow_ports import (
    OUTFLOW_PORTS,
    SYSTEM_OF_PORT,
    heart_port_flows,
)
from cardioforger.anatomy.vessel_graph import PORT_NAMES, SYSTEMS, VesselGraph
from cardioforger.core.hashing import file_sha256, sha256_arrays

FORMAT = "vessel-flow-v2"
MANIFEST_FILE = "vessel-flow.json"
ARRAYS_FILE = "vessel-flow.npz"
PROFILE_POWER = 8
"""``P(rho) = 1 - (1 - rho) ** PROFILE_POWER``."""
BLEND = 0.06
"""Softmax length of the segment blend in units of the local graph radius (short: a longer
blend averages the section integral of neighbouring stations of a tapering vessel)."""
NEAREST = 12
"""Segments that enter a blend (the 13th carries a weight below exp(-12) of the best)."""
MAX_SAMPLES = 64
MIN_SAMPLES = 24
SECTION_HALF_FACTOR = 1.6
SECTION_HALF_EXTRA_MM = 2.0
"""Margin of the section grid around the lumen; a vessel thinner than 1.5 mm takes 0.5 mm plus its
radius, so that its grid spacing stays a tenth of its radius."""
SECTION_REACH_FACTOR = 1.5
SECTION_REACH_EXTRA_MM = 2.0
"""A section holds the samples within this many graph radii (plus the extra) of its node: a
bend or an arch passes the plane a second time farther away."""
ROUND_PROFILE_MEAN = 1 - 2 / (PROFILE_POWER + 2)
BAND_MM = 5.0
SECTION_FLOOR = 0.6
"""A section near a junction or a vessel end holds at least this fraction of the round section of
the graph radius (the integral of its profile): a plane cut by a junction, a bend or the crop face
holds a sliver of the lumen and would give several times the velocity of its vessel."""
SECTION_FLOOR_STRAIGHT = 0.15
"""The floor away from junctions and vessel ends: there the measured section is the lumen, and a
narrow one is narrow (it only guards against a centreline that leaves the lumen)."""
SECTION_NEAR_FACTOR = 1.5
SECTION_NEAR_EXTRA_MM = 1.0
"""A node is near a junction or end within this many radii plus the extra."""
COLLAR_DEPTH_MM = 0.1
"""Wall distance given to a point of the collar of ``stencil`` (blood outside the smooth body)."""

LIMITATIONS = (
    "prescribed rigid-vessel flow: no pressure, no wave delay, no storage, no solve",
    "every vessel carries the port flow of the same instant (no propagation delay)",
    "daughter shares follow the Murray capacity rule of the resolved tree, not measured perfusion",
    "fixed profile, no secondary flow or separation",
    "the atrial inflow jets of the simulated cavity flow are unchanged",
)


def profile(rho):
    """The fixed blunt profile of the wall distance fraction ``rho`` in [0, 1] (numpy or torch)."""
    return 1 - (1 - rho) ** PROFILE_POWER


# ----------------------------------------------------------------------------- the shares
def segment_radii(graph: VesselGraph):
    """Radius of both ends of every segment ``parent -> node`` (rule of ``vessel_sdf``)."""
    seg = graph.segment_nodes
    par = graph.parent[seg]
    same = graph.vessel[par] == graph.vessel[seg]
    rb = graph.radius_mm[seg].astype(np.float64)
    ra = np.where(same, graph.radius_mm[par], rb).astype(np.float64)
    return ra, rb


def branch_shares(graph: VesselGraph, ports=PORT_NAMES):
    """Share of the port flow in every segment, its direction and its port.

    Returns ``weight`` [N] (indexed by the child node of the segment, 0 elsewhere), ``sign`` [N]
    (+1: the flow runs parent -> node; -1: node -> parent), ``port`` [N] (index into
    ``PORT_NAMES`` of the port whose flow feeds it, -1 if none), ``outlet`` [N] (share of the port
    flow that leaves through the open end at a node) and a report.

    Rule (Murray, as the MR vessel forests ``conservative_coefficients``): walking from the port,
    the flow that reaches a node divides between the segments that leave it in proportion to the
    *capacity* of each: the smaller of its own calibre cubed and the sum of the capacities of
    what it feeds, a vessel that ends in the data (CT crop, resolution) counting as an outlet of
    at least its own radius cubed. A thin neck therefore cannot take the flow of a large subtree
    and thin twigs hung on the cut end of a large vessel cannot take all its flow.
    """
    n = graph.n_nodes
    seg = graph.segment_nodes
    neighbours = [[] for _ in range(n)]
    for s in seg.tolist():
        p = int(graph.parent[s])
        neighbours[p].append((s, s, +1))  # (other node, segment id, direction parent->child)
        neighbours[s].append((p, s, -1))
    radius = graph.radius_mm.astype(np.float64)
    ra, rb = segment_radii(graph)
    weight = np.zeros(n)
    outlet = np.zeros(n)
    direction = np.zeros(n, np.int8)
    port_of = np.full(n, -1, np.int8)
    report = {}
    present = {p.name for p in graph.ports}
    for name in ports:
        if name not in present:  # a graph with fewer ports (a fragment) carries no flow of it
            continue
        port = graph.port(name)
        feed = -1 if name in OUTFLOW_PORTS else +1
        order, walk_parent, via = [port.node], {port.node: -1}, {port.node: -1}
        for node in order:  # breadth first from the port; a loop would revisit a node
            for other, s, along in neighbours[node]:
                if s == via[node]:
                    continue
                if other in walk_parent:
                    raise ValueError(f"vessel graph has a loop at node {other}")
                walk_parent[other], via[other] = node, s
                direction[s] = along * (-feed)  # arteries: walk direction; veins: reversed
                order.append(other)
        # capacity of what hangs below a node, and of the segment that reaches it: a segment
        # cannot carry more than its own calibre cubed nor more than its subtree can take
        below_of = {
            node: [
                (o, s)
                for o, s, _ in neighbours[node]
                if walk_parent.get(o) == node and s != via[node]
            ]
            for node in order
        }
        calibre = {s: 0.5 * float(ra[k] + rb[k]) for k, s in enumerate(seg.tolist())}
        below, reach, open_end = {}, {}, {}
        for node in reversed(order):
            kids = below_of[node]
            below[node] = sum(reach[o] for o, _ in kids)
            open_end[node] = 0.0
            ends = not any(graph.vessel[o] == graph.vessel[node] for o, _ in kids)
            if via[node] >= 0 and ends:
                # a vessel that ends here continues beyond the data (crop, resolution): its own
                # radius cubed is the least it can pass, whatever twigs the graph hangs on it;
                # what the twigs cannot take leaves through the open end
                open_end[node] = max(0.0, float(radius[node]) ** 3 - below[node])
                below[node] += open_end[node]
            if via[node] >= 0:
                reach[node] = min(calibre[via[node]] ** 3, below[node])
        carried = {port.node: 1.0}
        for node in order:
            kids = below_of[node]
            total = sum(reach[o] for o, _ in kids) + open_end[node]
            if node != port.node:
                outlet[node] = carried[node] * open_end[node] / total
            for o, s in kids:
                weight[s] = carried[node] * reach[o] / total
                carried[o] = weight[s]
                port_of[s] = PORT_NAMES.index(name)
        capacity = below
        port_radius = max(
            (calibre[s] for o, s in below_of[port.node]), default=float(radius[port.node])
        )
        report[name] = {
            "segments": len(order) - 1,
            "terminals": int(sum(1 for node in order if len(neighbours[node]) == 1) - 1),
            "capacity_mm3": capacity[port.node],
            "trunk_radius_mm": float(port_radius),
            "outlet_sum": float(sum(outlet[node] for node in order)),
        }
    return weight, direction, port_of, outlet, report


def verify_conservation(graph, weight, outlet):
    """Largest mismatch over every node between the weight of the segment that feeds it (the
    heaviest incident one) and the sum of the weights of the others plus what leaves through its
    open end (zero up to rounding), and the largest deviation of the total outlet from 1."""
    incident = [[] for _ in range(graph.n_nodes)]
    for s in graph.segment_nodes.tolist():
        incident[s].append(s)
        incident[int(graph.parent[s])].append(s)
    worst = 0.0
    for node, segments in enumerate(incident):
        fed = sorted((weight[s] for s in segments if weight[s] > 0), reverse=True)
        if len(fed) > 1 or outlet[node] > 0:
            worst = max(worst, abs(fed[0] - sum(fed[1:]) - outlet[node]))
    return worst


CAVAE = ("svc", "ivc")
PULMONARY_VEINS = ("pv_rs", "pv_ri", "pv_ls", "pv_li")
PORT_SPLIT_RULES = ("capacity", "trunk_calibre")


def venous_split_fractions(shares, rule="capacity"):
    """Fractions of the caval and of the pulmonary-venous total that enter each port.

    ``capacity`` (default): the Murray capacity of what hangs below the port, the rule of the
    bifurcations (the smaller of the trunk calibre cubed and the summed capacity of its subtree,
    ``shares[port]["capacity_mm3"]``). ``trunk_calibre``: the radius of the trunk cubed, which
    ignores how far the CT traced the tree. Returns ``{port: fraction}`` over the two groups."""
    if rule not in PORT_SPLIT_RULES:
        raise ValueError(f"port split rule must be one of {PORT_SPLIT_RULES}")
    out = {}
    for group in (CAVAE, PULMONARY_VEINS):
        have = [n for n in group if n in shares]
        key = (
            (lambda n: shares[n]["capacity_mm3"])
            if rule == "capacity"
            else (lambda n: shares[n]["trunk_radius_mm"] ** 3)
        )
        total = sum(key(n) for n in have)
        for n in have:
            out[n] = key(n) / total
    return out


def split_venous_totals(flows, totals, shares, rule="capacity"):
    """Port flows [T, 8] with the cavae and the pulmonary veins split by vessel capacity.

    ``totals`` holds ``caval_total_m3_s`` and ``pv_total_m3_s`` [T]; the arterial columns of
    ``flows`` are kept. Returns ``(flows, fractions)``."""
    fractions = venous_split_fractions(shares, rule)
    out = np.array(flows, np.float64, copy=True)
    for group, key in ((CAVAE, "caval_total_m3_s"), (PULMONARY_VEINS, "pv_total_m3_s")):
        for n in group:
            if n in fractions:
                out[:, PORT_NAMES.index(n)] = np.asarray(totals[key], np.float64) * fractions[n]
    return out, fractions


# ----------------------------------------------------------------------------- the record
@dataclass(eq=False)
class VesselFlowRecord:
    time_s: np.ndarray
    port_flow_m3_s: np.ndarray
    weight: np.ndarray
    sign: np.ndarray
    port: np.ndarray
    section_area_mm2: np.ndarray
    delta_ref_mm: np.ndarray
    profile_integral_mm2: np.ndarray
    section_valid: np.ndarray
    outlet: np.ndarray
    manifest: dict
    directory: Path | None = None

    ARRAYS = (
        "time_s",
        "port_flow_m3_s",
        "weight",
        "sign",
        "port",
        "section_area_mm2",
        "delta_ref_mm",
        "profile_integral_mm2",
        "section_valid",
        "outlet",
    )

    def arrays(self):
        return {k: getattr(self, k) for k in self.ARRAYS}

    @property
    def identity(self):
        """The checksum a consumer records: arrays plus the graph and run bindings."""
        body = {k: self.manifest[k] for k in ("format", "arrays_sha256", "bindings")}
        return hashlib.sha256(json.dumps(body, sort_keys=True).encode()).hexdigest()

    def port_flow_at(self, time_s):
        """Port flows [..., 8] by linear interpolation in the record clock."""
        t = np.asarray(time_s, np.float64)
        if (t < self.time_s[0] - 1e-9).any() or (t > self.time_s[-1] + 1e-9).any():
            raise ValueError("vessel flow query outside the recorded beats")
        i = np.clip(np.searchsorted(self.time_s, t, side="right") - 1, 0, len(self.time_s) - 2)
        f = np.clip((t - self.time_s[i]) / (self.time_s[i + 1] - self.time_s[i]), 0, 1)
        return (
            self.port_flow_m3_s[i] * (1 - f)[..., None] + self.port_flow_m3_s[i + 1] * f[..., None]
        )

    def segment_flow_at(self, time_s):
        """Flow [..., N] through every segment (child-node indexed) at ``time_s``, m3/s, signed
        along ``parent -> node``."""
        q = self.port_flow_at(time_s)
        return np.where(self.port >= 0, self.weight * q[..., np.clip(self.port, 0, None)], 0.0) * (
            self.sign
        )

    def write(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=False)
        arrays = self.arrays()
        np.savez_compressed(directory / ARRAYS_FILE, **arrays)
        self.manifest["arrays_sha256"] = sha256_arrays(arrays)
        self.manifest["arrays_file_sha256"] = file_sha256(directory / ARRAYS_FILE)
        (directory / MANIFEST_FILE).write_text(json.dumps(self.manifest, indent=1, default=float))
        self.directory = directory
        return directory / MANIFEST_FILE

    @classmethod
    def load(cls, path):
        path = Path(path)
        directory = path if path.is_dir() else path.parent
        manifest = json.loads((directory / MANIFEST_FILE).read_text())
        if manifest.get("format") != FORMAT:
            raise ValueError(f"unsupported format {manifest.get('format')!r}")
        with np.load(directory / ARRAYS_FILE) as z:
            arrays = {k: z[k] for k in cls.ARRAYS}
        if sha256_arrays(arrays) != manifest["arrays_sha256"]:
            raise ValueError("vessel flow arrays sha256 mismatch")
        return cls(**arrays, manifest=manifest, directory=directory)


# ---------------------------------------------------------------------------- the sections
def node_tangents(graph, weight):
    """Unit tangent of every node along its own vessel (zero where none)."""
    seg = graph.segment_nodes
    par = graph.parent[seg]
    pos = graph.position_mm.astype(np.float64)
    d = pos[seg] - pos[par]
    d /= np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-12)
    t = np.zeros((graph.n_nodes, 3))
    same_child = graph.vessel[seg]
    for node_of in (seg, par):
        ok = graph.vessel[node_of] == same_child
        np.add.at(t, node_of[ok], d[ok])
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    return np.where(norm > 1e-9, t / np.maximum(norm, 1e-12), 0.0)


def _plane_basis(t):
    helper = np.where(np.abs(t[:, [2]]) < 0.9, np.array([[0.0, 0.0, 1.0]]), np.array([[1.0, 0, 0]]))
    e1 = np.cross(t, helper)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    return e1, np.cross(t, e1)


def round_section(radius_mm, band_mm=BAND_MM):
    """``(delta_ref, profile integral)`` of a round section of the given radii: the wall layer is
    at most the band of the body distance."""
    r = np.asarray(radius_mm, np.float64)
    ref = np.minimum(r, band_mm)
    depth = (np.arange(400) + 0.5) / 400
    delta = depth[None, :] * r[:, None]
    p = profile(np.clip(delta / np.maximum(ref, 1e-9)[:, None], 0, 1))
    return ref, (p * 2 * np.pi * (r[:, None] - delta) * (r / 400)[:, None]).sum(1)


def segment_caps(graph: VesselGraph):
    """Which ends of every segment are flat (not owned past the end plane).

    A branch starts at a junction node, and a segment that ends at a node where another branch
    starts or where the vessel forks ends there. The rounded cap of such a segment would claim
    the lumen of the parent behind the junction (within a radius of the node) and leave the
    parent with a sliver of its own section; a flat cap leaves that lumen to the parent. Returns
    ``(flat_start, flat_end)`` over ``graph.segment_nodes``."""
    seg = graph.segment_nodes
    par = graph.parent[seg]
    flat_start = graph.vessel[par] != graph.vessel[seg]
    children = {}
    for s in seg.tolist():
        children.setdefault(int(graph.parent[s]), []).append(int(s))
    flat_end = np.zeros(len(seg), bool)
    for i, s in enumerate(seg.tolist()):
        kids = children.get(int(s), [])
        flat_end[i] = len(kids) >= 2 or any(graph.vessel[k] != graph.vessel[s] for k in kids)
    return flat_start, flat_end


def segment_excess(points, a, b, ra, rb, flat_start, flat_end):
    """Calibre-scaled excess distance ``(d - r) / (BLEND r)`` of points to segments, and the
    clamped axial fraction ``u``. ``points`` [..., 3] broadcasts against ``a, b`` [..., 3];
    ``ra, rb`` the end radii; ``flat_start, flat_end`` booleans (``segment_caps``). Past a flat
    end the distance is that to the axis plus the axial overshoot (the excess grows over one
    ``BLEND`` radius there, so the field stays continuous across the end plane)."""
    ab = b - a
    len2 = (ab * ab).sum(-1).clamp_min(1e-10)
    raw = ((points - a) * ab).sum(-1) / len2
    u = raw.clamp(0, 1)
    flat = (flat_start & (raw < 0)) | (flat_end & (raw > 1))
    foot = a + torch.where(flat, raw, u)[..., None] * ab
    dist = (points - foot).norm(dim=-1)
    overshoot = torch.where(flat, (raw - u).abs() * len2.sqrt(), torch.zeros_like(raw))
    rad = ra + u * (rb - ra)
    scale = BLEND * rad.clamp_min(1e-3)
    return (dist - rad + overshoot) / scale, u


class SegmentOwner:
    """Which segment owns a point: the one with the smallest calibre-scaled excess distance
    ``(distance to its axis - local radius) / (BLEND * radius)``, the rule of the field's blend.
    The section tables use it so that a section integrates exactly the lumen that the field gives
    to its own vessel; the candidates of a node are the ``CANDIDATES`` segments with the nearest
    midpoint (a lumen point belongs to a segment of its own neighborhood)."""

    CANDIDATES = 64

    def __init__(self, graph, device):
        seg = graph.segment_nodes
        pos = graph.position_mm.astype(np.float64)
        par = graph.parent[seg]
        ra, rb = segment_radii(graph)
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        self.a, self.b, self.ra, self.rb = f(pos[par]), f(pos[seg]), f(ra), f(rb)
        self.vessel = torch.as_tensor(graph.vessel[seg].astype(np.int64), device=device)
        fs, fe = segment_caps(graph)
        self.flat_start = torch.as_tensor(fs, device=device)
        self.flat_end = torch.as_tensor(fe, device=device)
        self.tree = cKDTree(0.5 * (pos[par] + pos[seg]))
        self.device = torch.device(device)

    def candidates(self, nodes_mm):
        k = min(self.CANDIDATES, self.tree.n)
        _, idx = self.tree.query(nodes_mm, k=k, workers=-1)
        return torch.as_tensor(np.asarray(idx).reshape(len(nodes_mm), k), device=self.device)

    def vessel_of_owner(self, points, candidates):
        """Vessel of the owning segment of ``points`` [B, M, 3] among ``candidates`` [B, K]."""
        c = candidates
        e, _ = segment_excess(
            points[:, :, None],
            self.a[c][:, None],
            self.b[c][:, None],
            self.ra[c][:, None],
            self.rb[c][:, None],
            self.flat_start[c][:, None],
            self.flat_end[c][:, None],
        )
        return self.vessel[candidates.gather(1, e.argmin(-1))]


def section_tables(graph, layer, weight, *, device, chunk_points=300_000):
    """Section area, largest wall distance and profile integral at every fed node.

    The section of node ``k`` is the plane through it perpendicular to the tangent of its vessel,
    sampled on a square grid of the lumen of the body of ``k``'s system; samples that the field
    gives to another vessel (``SegmentOwner``, the blend's own ownership rule) are not part of the
    section."""
    n = graph.n_nodes
    pos = graph.position_mm.astype(np.float64)
    tangent = node_tangents(graph, weight)
    fed = np.zeros(n, bool)
    seg = graph.segment_nodes
    ok = weight[seg] > 0
    fed[seg[ok]] = True
    fed[graph.parent[seg[ok]]] = True
    nodes = np.nonzero(fed & (np.linalg.norm(tangent, axis=1) > 0.5))[0]
    system = graph.node_system
    radius = graph.radius_mm.astype(np.float64)
    half = SECTION_HALF_FACTOR * radius + np.minimum(SECTION_HALF_EXTRA_MM, 0.5 + radius)
    count = np.clip(np.ceil(2 * half / (np.maximum(radius, 0.3) / 10)), MIN_SAMPLES, MAX_SAMPLES)
    count = (2 * (count // 2)).astype(int)  # even
    owner = SegmentOwner(graph, device)
    area = np.zeros(n)
    dref = np.zeros(n)
    integral = np.zeros(n)
    valid = np.zeros(n, bool)
    for m in np.unique(count[nodes]):
        group = nodes[count[nodes] == m]
        grid1 = (np.arange(m) + 0.5) / m * 2 - 1
        gu, gv = np.meshgrid(grid1, grid1, indexing="ij")
        gu, gv = gu.ravel(), gv.ravel()
        per_batch = max(1, chunk_points // (m * m))
        for lo in range(0, len(group), per_batch):
            g = group[lo : lo + per_batch]
            e1, e2 = _plane_basis(tangent[g])
            step = 2 * half[g] / m
            pts = (
                pos[g][:, None, :]
                + (half[g][:, None] * gu[None])[..., None] * e1[:, None, :]
                + (half[g][:, None] * gv[None])[..., None] * e2[:, None, :]
            )
            flat = pts.reshape(-1, 3)
            res = layer.distance(flat)
            d = res.distance.gather(
                1, torch.as_tensor(np.repeat(system[g], m * m), device=device)[:, None].long()
            )[:, 0]
            d = d.cpu().numpy().reshape(len(g), m * m).astype(np.float64)
            points = torch.as_tensor(
                flat.reshape(len(g), m * m, 3), dtype=torch.float32, device=device
            )
            owning = owner.vessel_of_owner(points, owner.candidates(pos[g])).cpu().numpy()
            mine = owning == graph.vessel[g][:, None]
            reach = SECTION_REACH_FACTOR * radius[g] + SECTION_REACH_EXTRA_MM
            mine &= (np.hypot(gu[None], gv[None]) * half[g][:, None]) <= reach[:, None]
            delta = np.where(mine, -d, -np.inf)
            top = delta.max(1)
            has = top > 0
            soft = np.clip(0.5 - np.where(mine, d, np.inf) / step[:, None], 0, 1)
            area[g] = (soft * step[:, None] ** 2).sum(1)
            dref[g] = np.where(has, top, 0)
            rho = np.clip(delta / np.where(has, top, 1)[:, None], 0, 1)
            integral[g] = (profile(rho) * step[:, None] ** 2).sum(1)
            valid[g] = has & (integral[g] > 0)
    # nodes the grid could not measure keep the analytic round section of their graph radius
    round_ = fed & ~valid
    area[round_] = np.pi * radius[round_] ** 2
    dref[round_], integral[round_] = round_section(radius[round_])
    # a section cut by a junction, a bend or the crop face holds only a sliver of the lumen: the
    # velocity there would be several times the one of the vessel; the integral is not allowed
    # below a fraction of the round section of the graph radius
    round_dref, round_integral = round_section(radius)
    special = np.nonzero(graph.degree != 2)[0]  # junctions, vessel ends and roots
    near = np.zeros(n, bool)
    if len(special):
        dist, _ = cKDTree(pos[special]).query(pos)
        near = dist < SECTION_NEAR_FACTOR * radius + SECTION_NEAR_EXTRA_MM
    floor = np.where(near, SECTION_FLOOR, SECTION_FLOOR_STRAIGHT)
    low = fed & valid & (integral < floor * round_integral)
    integral[low] = (floor * round_integral)[low]
    short = fed & valid & (dref < 0.5 * round_dref)
    dref[short] = (0.5 * round_dref)[short]
    return area, dref, integral, valid, fed, int(low.sum())


# ------------------------------------------------------------------------------ building
def check_port_flows(times, flows):
    """Refuse a clock or flows that the record cannot interpolate: fewer than two instants, a clock
    that is not finite and strictly increasing (``port_flow_at`` divides by its steps), flows of
    another shape than ``[T, 8]`` or a non-finite flow (it would run through every segment)."""
    t, q = np.asarray(times, np.float64), np.asarray(flows, np.float64)
    if t.ndim != 1 or len(t) < 2:
        raise ValueError("vessel flow needs a clock of at least two instants")
    if not np.isfinite(t).all() or (np.diff(t) <= 0).any():
        raise ValueError("vessel flow clock must be finite and strictly increasing")
    if q.shape != (len(t), len(PORT_NAMES)):
        raise ValueError(f"port flows must have shape [{len(t)}, {len(PORT_NAMES)}], got {q.shape}")
    if not np.isfinite(q).all():
        raise ValueError("port flows contain non-finite values")


def record_from_flows(
    graph,
    layer,
    times,
    flows,
    *,
    bindings,
    device="cuda:0",
    extra=None,
    ports=PORT_NAMES,
    venous_totals=None,
    port_split="capacity",
):
    """The record of port flows ``flows`` [T, 8] (``PORT_NAMES`` order) over ``times`` on
    ``graph`` whose lumens ``layer`` (a ``VesselLayer``) answers; returns ``(record, timing)``.
    With ``venous_totals`` (``caval_total_m3_s``, ``pv_total_m3_s``) the cavae and the pulmonary
    veins of ``flows`` are re-split by ``port_split`` (``split_venous_totals``)."""
    check_port_flows(times, flows)
    timing = {}
    t1 = time.perf_counter()
    weight, direction, port_of, outlet, shares = branch_shares(graph, ports)
    fractions = None
    if venous_totals is not None:
        flows, fractions = split_venous_totals(flows, venous_totals, shares, port_split)
    conservation = verify_conservation(graph, weight, outlet)
    timing["branch_shares_s"] = time.perf_counter() - t1
    t3 = time.perf_counter()
    area, dref, integral, valid, fed, floored = section_tables(graph, layer, weight, device=device)
    timing["sections_s"] = time.perf_counter() - t3
    bindings = {"graph_arrays_sha256": sha256_arrays(graph.arrays()), **bindings}
    manifest = {
        "format": FORMAT,
        "bindings": bindings,
        "systems": {name: SYSTEM_OF_PORT[name] for name in PORT_NAMES},
        "time_s": [float(times[0]), float(times[-1]), len(times)],
        "units": "m3/s; positive out of the heart through aortic/pulmonary, into it otherwise",
        "split_rule": (
            "daughters of a node share the flow in proportion to their Murray capacity (the "
            "smaller of the daughter radius cubed and the summed capacity of what it feeds, a "
            "vessel end counting at least its own radius cubed); "
            + (
                f"the totals of the two cavae and of the four pulmonary veins are split between "
                f"their ports by the same rule at the port level ({port_split}: "
                + (
                    "capacity of the subtree below each port, the smaller of trunk radius cubed "
                    "and the summed capacity of its subtree"
                    if port_split == "capacity"
                    else "trunk radius cubed"
                )
                + ")"
                if fractions
                else "the port flows are as given"
            )
        ),
        "port_split": None
        if fractions is None
        else {
            "rule": port_split,
            "fractions": fractions,
            "capacity_mm3": {n: shares[n]["capacity_mm3"] for n in fractions},
            "trunk_radius_mm": {n: shares[n]["trunk_radius_mm"] for n in fractions},
            "alternative_fractions": {
                r: venous_split_fractions(shares, r) for r in PORT_SPLIT_RULES if r != port_split
            },
            "native_cap_area_split_is_not_used": True,
        },
        "profile": {
            "law": "1 - (1 - rho) ** 8; rho = wall distance / largest wall distance of the "
            "section (at most the 5 mm band)",
            "round_section_mean_over_centre": ROUND_PROFILE_MEAN,
        },
        "blend": {
            "softmax_length_in_radii": BLEND,
            "nearest_segments": NEAREST,
            "ownership": "smallest calibre-scaled excess distance; flat end caps where a branch "
            "starts or a vessel forks (segment_caps), so a parent keeps its whole section up to "
            "the junction node",
        },
        "shares": shares,
        "conservation_max_abs": conservation,
        "unfed_segments": int(((weight == 0) & (graph.parent >= 0)).sum()),
        "sections": {
            "nodes": int(fed.sum()),
            "measured": int(valid.sum()),
            "analytic_round_fallback": int((fed & ~valid).sum()),
            "integral_floored_to_round_fraction": {
                "near_junction_or_end": SECTION_FLOOR,
                "straight": SECTION_FLOOR_STRAIGHT,
            },
            "integral_floored": floored,
        },
        "timing_s": timing,
        "limitations": list(LIMITATIONS),
        **(extra or {}),
    }
    record = VesselFlowRecord(
        time_s=np.asarray(times, np.float64),
        port_flow_m3_s=np.asarray(flows, np.float64),
        weight=weight,
        sign=direction.astype(np.int8),
        port=port_of,
        section_area_mm2=area.astype(np.float32),
        delta_ref_mm=dref.astype(np.float32),
        profile_integral_mm2=integral.astype(np.float32),
        section_valid=valid,
        outlet=outlet,
        manifest=manifest,
    )
    return record, timing


def build_record(model, run, case, *, device="cuda:0", log=print, port_split="capacity"):
    """Compute the ``vessel-flow-v2`` record of ``model`` (a v2 ``AnatomicalModel``) for the saved
    beats of ``run``/``case``; returns ``(VesselFlowRecord, timing)``."""
    t0 = time.perf_counter()
    graph = model.vessel_graph()
    times, flows, facts = heart_port_flows(run, case)
    heart_s = time.perf_counter() - t0
    t2 = time.perf_counter()
    layer = model.vessel_layer(device)
    layer_s = time.perf_counter() - t2
    run = Path(run).resolve()
    bindings = {
        "model_identity": model.identity,
        "bodies_sha256": model.document["vessels"]["body_sha256"],
        "run_manifest_sha256": file_sha256(run / "beat-manifest.json"),
        "case_sha256": file_sha256(case),
        "port_names": list(PORT_NAMES),
    }
    extra = {
        "run": str(run),
        "case": str(Path(case).resolve()),
        "model": str(model.path),
        "heart": {
            k: v
            for k, v in facts.items()
            if k not in ("cap_area_m2", "caval_total_m3_s", "pv_total_m3_s")
        },
    }
    totals = {k: facts[k] for k in ("caval_total_m3_s", "pv_total_m3_s")}
    record, timing = record_from_flows(
        graph,
        layer,
        times,
        flows,
        bindings=bindings,
        device=device,
        extra=extra,
        venous_totals=totals,
        port_split=port_split,
    )
    timing = {"heart_ports_s": heart_s, "vessel_layer_s": layer_s, **timing}
    timing["total_s"] = time.perf_counter() - t0
    record.manifest["timing_s"] = timing
    log(f"vessel flow: {timing}")
    return record, timing


# --------------------------------------------------------------------------------- the field
@dataclass
class Stencil:
    """Per point the nearest segments and what multiplies their flow: ``v = sum coeff * Q[index]``
    (coefficients in 1/m2, vectors in the frame of the query points)."""

    index: torch.Tensor
    coeff: torch.Tensor


class VesselFlowField:
    """The velocity field of a record in the chest frame (CT millimetres, m/s)."""

    def __init__(self, record: VesselFlowRecord, graph: VesselGraph, layer, device="cuda:0"):
        self.record, self.graph, self.layer = record, graph, layer
        self.device = torch.device(device)
        seg = graph.segment_nodes
        par = graph.parent[seg]
        pos = graph.position_mm.astype(np.float64)
        ra, rb = segment_radii(graph)
        t = pos[seg] - pos[par]
        t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=self.device)  # noqa: E731
        self.segment_nodes = seg
        self.a, self.b = f(pos[par]), f(pos[seg])
        self.ra, self.rb = f(ra), f(rb)
        flat_start, flat_end = segment_caps(graph)
        self.flat_start = torch.as_tensor(flat_start, device=self.device)
        self.flat_end = torch.as_tensor(flat_end, device=self.device)
        self.direction = f(t)  # parent -> node; the segment flow carries the sign
        self.system = torch.as_tensor(graph.node_system[seg], device=self.device)
        # the first segment of a branch is a cylinder of the branch's own section at both ends
        start = np.where(graph.vessel[par] == graph.vessel[seg], par, seg)
        self.integral = [f(record.profile_integral_mm2[start]), f(record.profile_integral_mm2[seg])]
        self.dref = [f(record.delta_ref_mm[start]), f(record.delta_ref_mm[seg])]
        self.by_system = {s: torch.nonzero(self.system == s)[:, 0] for s in range(len(SYSTEMS))}
        self.node_index = {int(n): i for i, n in enumerate(seg)}

    def segment_flow(self, time_s):
        """Flow [S] (m3/s, signed along ``parent -> node``) of every segment at ``time_s``."""
        q = self.record.segment_flow_at(time_s)[self.segment_nodes]
        return torch.as_tensor(q, dtype=torch.float32, device=self.device)

    def stencil(self, points_mm, block=4096, collar_mm=0.0) -> Stencil:
        """Nearest-segment stencil of lumen points; zero coefficients elsewhere.

        ``collar_mm`` (a number or one value per point) extends the lumen outward for the points
        that a caller knows to be blood by another source (the CT label of a raster voxel): the
        smooth body of a system sits up to 0.7 mm inside the labeled voxels, so a labeled voxel
        center can lie just outside it. Such a point is evaluated at the wall distance
        ``COLLAR_DEPTH_MM`` (the profile is small there, not zero); points deeper than the collar
        outside the body, and every point with ``collar_mm = 0``, are not lumen."""
        pts = torch.as_tensor(points_mm, dtype=torch.float32, device=self.device).reshape(-1, 3)
        m = len(pts)
        index = torch.zeros((m, NEAREST), dtype=torch.int32, device=self.device)
        coeff = torch.zeros((m, NEAREST, 3), dtype=torch.float32, device=self.device)
        distance = self.layer.distance(pts).distance
        dmin, system = distance.min(1)
        collar = torch.as_tensor(collar_mm, dtype=torch.float32, device=self.device).expand(m)
        inside = dmin < collar.clamp_min(0)
        dmin = torch.where((dmin >= 0) & inside, torch.full_like(dmin, -COLLAR_DEPTH_MM), dmin)
        for s, candidates in self.by_system.items():
            rows = torch.nonzero(inside & (system == s))[:, 0]
            if not len(rows) or not len(candidates):
                continue
            a, b = self.a[candidates], self.b[candidates]
            ra, rb = self.ra[candidates], self.rb[candidates]
            flat_start, flat_end = self.flat_start[candidates], self.flat_end[candidates]
            per = max(1, min(int(8e6 // len(candidates)), block * 16))
            for lo in range(0, len(rows), per):
                r = rows[lo : lo + per]
                p = pts[r]
                e, u = segment_excess(
                    p[:, None, :], a[None], b[None], ra[None], rb[None], flat_start, flat_end
                )
                k = min(NEAREST, len(candidates))
                e_k, j = torch.topk(e, k, dim=1, largest=False)
                w = torch.softmax(-(e_k - e_k[:, :1]), dim=1)
                seg_j = candidates[j]
                u_k = u.gather(1, j)
                n0, n1 = self.integral[0][seg_j], self.integral[1][seg_j]
                d0, d1 = self.dref[0][seg_j], self.dref[1][seg_j]
                big_n = (n0 + u_k * (n1 - n0)).clamp_min(1e-6) * 1e-6  # mm2 -> m2
                delta_ref = (d0 + u_k * (d1 - d0)).clamp_min(1e-4)
                rho = (-dmin[r][:, None] / delta_ref).clamp(0, 1)
                profile_value = profile(rho)
                scale = (w * profile_value / big_n)[..., None] * self.direction[seg_j]
                index[r, :k] = seg_j.to(torch.int32)
                coeff[r, :k] = scale
        return Stencil(index, coeff)

    @staticmethod
    def apply(stencil: Stencil, segment_flow):
        """Velocity [M, 3] from a stencil and the segment flows [S]."""
        q = segment_flow[stencil.index.long()]
        return (stencil.coeff * q[..., None]).sum(1)

    def velocity(self, points_mm, time_s):
        """Velocity [M, 3] (m/s, chest frame) at points and one time."""
        return self.apply(self.stencil(points_mm), self.segment_flow(time_s))


def native_frame(model, position, *, check=1e-6):
    """``(A, b)`` of a position of ``model``: native metres ``x`` -> chest-frame metres
    ``x @ A + b`` (both positions of a layered model place the heart rigidly, so the map is
    affine; this is verified on a few points and a nonaffine map raises)."""
    b = np.asarray(model.native_to_volume(np.zeros((1, 3)), position))[0] * 1e-3
    a = np.asarray(model.native_to_volume(np.eye(3), position)) * 1e-3 - b
    probe = np.array([[0.03, -0.02, 0.01], [-0.05, 0.04, 0.07], [0.0, 0.1, -0.06]])
    if (
        np.abs(np.asarray(model.native_to_volume(probe, position)) * 1e-3 - (probe @ a + b)).max()
        > check
    ):
        raise ValueError("the native-to-volume map of this position is not affine")
    return a, b


def velocity_native(field, points_m, time_s, a, b):
    """Velocity (m/s, native axes) at native-metre points: chest-frame query, vector back by
    ``A`` (``d(chest) = d(native) @ A``). ``a, b`` come from ``native_frame`` of either
    position, so ``ct_mr`` and ``us`` share the one static vessel field."""
    ct_mm = (np.asarray(points_m, np.float64) @ a + b) * 1e3
    v = field.velocity(ct_mm, time_s).cpu().numpy().astype(np.float64)
    return v @ np.linalg.inv(a)


# ------------------------------------------------------------------------------ command line
def add_arguments(parser):
    parser.add_argument("--model", type=Path, required=True, help="layered anatomical model (v2)")
    parser.add_argument("--run", type=Path, required=True, help="saved run (beat record)")
    parser.add_argument("--case", type=Path, required=True, help="native mechanics case directory")
    parser.add_argument("--output", type=Path, required=True, help="fresh output directory")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument(
        "--port-split",
        choices=PORT_SPLIT_RULES,
        default="capacity",
        help="how the caval and pulmonary-venous totals divide between their ports",
    )


def main(args):
    from cardioforger.anatomy.model import AnatomicalModel

    model = AnatomicalModel.load(args.model)
    if not hasattr(model, "vessel_graph"):
        raise ValueError(
            "vessel-flow needs a layered anatomical model (fitted-anatomical-model-v2)"
        )
    case = Path(args.case)
    case = case / "case.npz" if case.is_dir() else case
    record, timing = build_record(
        model, args.run, case, device=args.device, port_split=args.port_split
    )
    path = record.write(args.output)
    print(json.dumps({"record": str(path), "identity": record.identity, "timing_s": timing}))
    return 0
