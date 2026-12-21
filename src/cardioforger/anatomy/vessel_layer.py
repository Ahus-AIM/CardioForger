"""The vessel layer: a vessel graph plus the smooth bodies of some of its systems, as one object.

``VesselLayer(graph, bodies)`` answers "what vessel is at point x" for a deformed state of the
graph. A system with a body takes its lumen shape from the body's signed distance, carried by the
skeleton: the nodes of the body's vessels move with the attachment deformation of
``vessel_attachment`` and a query point is mapped back to the reference state by a blend of the
inverse node maps of the nearest deformed nodes (``vessel_body.cu``). The vessels of the graph
without a body (thin branches, systems without a body) stay analytic (``vessel_sdf.GraphSDF``);
where an analytic branch leaves a body the two distances are joined by a polynomial smooth
minimum of length ``join_mm``. ``classify`` follows ``GraphSDF.classify`` exactly. Distances are
FP32 on the GPU and saturate at ``reach_mm`` (default: twice the thickest wall plus 1 mm, so
that two walls and a margin fit before the saturation).

Node maps: ``AttachmentField.transforms`` gives every node its linear part, translation and
radius scale. Body nodes are thinned to about ``node_mm`` of arclength (plus ports, ends and
junctions); the blend weights are ``exp(-(d_k^2 - d_0^2) / h^2)`` with ``h = smooth_mm``.
"""

from dataclasses import dataclass
from functools import cache
from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from cardioforger.anatomy.device_constants import cupy_view, device_constant
from cardioforger.anatomy.vessel_attachment import (
    AttachmentField,
    DeformationAudit,
    NodeTransforms,
    audit_deformation,
)
from cardioforger.anatomy.vessel_body import BodySet, VesselBody
from cardioforger.anatomy.vessel_graph import SYSTEMS, VesselGraph
from cardioforger.anatomy.vessel_sdf import GraphSDF, classify, voxel_coverage
from cardioforger.anatomy.vessel_surface import SurfaceMesh, extract_field_surface

SOURCE = Path(__file__).with_name("vessel_body.cu")
THREADS = 128
POINT_CHUNK = 8_000_000
MIN_CELL_MM = 4.0


@cache
def _kernel(device_index):
    import cupy

    with cupy.cuda.Device(device_index):
        return cupy.RawKernel(SOURCE.read_text(), "body_distance")


def reference_tangents(graph: VesselGraph):
    """Unit tangent of every node: the mean direction of the segments that meet there."""
    seg = graph.segment_nodes
    edge = graph.position_mm[seg].astype(np.float64) - graph.position_mm[graph.parent[seg]]
    edge /= np.maximum(np.linalg.norm(edge, axis=1, keepdims=True), 1e-12)
    t = np.zeros((graph.n_nodes, 3))
    np.add.at(t, seg, edge)
    np.add.at(t, graph.parent[seg], edge)
    norm = np.linalg.norm(t, axis=1, keepdims=True)
    return np.where(norm > 1e-9, t / np.maximum(norm, 1e-12), np.array([0.0, 0.0, 1.0]))


def select_nodes(graph: VesselGraph, in_body, spacing_mm):
    """Indices of the body nodes kept as transform nodes: roots, ends, junctions, ports and a
    node whenever ``spacing_mm`` of arclength has passed since the last kept one."""
    parent, length, degree = graph.parent, graph.edge_length_mm, graph.degree
    ports = {p.node for p in graph.ports}
    keep = np.zeros(graph.n_nodes, bool)
    since = np.zeros(graph.n_nodes)
    for i in np.nonzero(in_body)[0]:
        acc = 0.0 if parent[i] < 0 else since[parent[i]] + length[i]
        if parent[i] < 0 or degree[i] != 2 or i in ports or acc >= spacing_mm:
            keep[i], since[i] = True, 0.0
        else:
            since[i] = acc
    return np.nonzero(keep)[0]


@dataclass(frozen=True)
class LayerResult:
    """Per system s (channel order ``SYSTEMS``) at M points; as ``vessel_sdf.SdfResult``.

    distance: signed distance to the lumen surface, saturated at the reach (negative inside).
    wall_mm: wall thickness at the nearest node or segment (0 where nothing was evaluated).
    segment: nearest segment child node (analytic) or body node, -1 where nothing was evaluated.
    """

    distance: torch.Tensor
    wall_mm: torch.Tensor
    segment: torch.Tensor

    def classify(self):
        return classify(self.distance, self.wall_mm)


@dataclass(frozen=True)
class BackMap:
    """Reference point ``x_ref`` [M,3], blended scale [M] and nearest node [M] (-1: not mapped)."""

    x_ref: torch.Tensor
    node: torch.Tensor


class _BodyData:
    """Static data of one body: device grid, transform nodes and the support radii."""

    def __init__(self, graph, body: VesselBody, tangents, node_mm, device, support=None):
        self.body = body
        self.system = SYSTEMS.index(body.system)
        names = set(body.vessels)
        in_body = np.isin(graph.vessel, [i for i, n in enumerate(graph.vessel_names) if n in names])
        self.body_nodes = np.nonzero(in_body)[0]
        if not len(self.body_nodes):
            raise ValueError(f"{body.system} body names no vessel with nodes")
        self.nodes = select_nodes(graph, in_body, node_mm)
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=device)  # noqa: E731
        self.sdf = torch.as_tensor(np.ascontiguousarray(body.sdf), device=device)
        self.x_ref = graph.position_mm[self.nodes].astype(np.float64)
        self.tangent_t = f(tangents[self.nodes])
        self.wall_t = f(graph.wall_mm[self.nodes])
        self.origin = body.origin_mm.astype(np.float32)
        if (
            support is not None
            and support["node_mm"] == float(node_mm)
            and support["body_sha256"] == body.sha256()
            and len(support["surface_mm"]) == len(self.body_nodes)
        ):
            self.support_mm = float(support["support_mm"])
            self.surface_mm = np.asarray(support["surface_mm"], np.float64)
        else:
            self._support(graph)

    def support_record(self, node_mm):
        """What ``BodySet.support`` stores of this body (the asset builds it once)."""
        return {
            "node_mm": float(node_mm),
            "body_sha256": self.body.sha256(),
            "support_mm": float(self.support_mm),
            "surface_mm": self.surface_mm,
        }

    def _support(self, graph):
        """Largest distance of a band voxel to its nearest transform node (the cut radius) and,
        per body node, of a surface voxel to it (to size surface extraction blocks)."""
        body = self.body
        sdf = np.asarray(body.sdf)
        wall_max = float(graph.wall_mm[self.body_nodes].max())
        tree_sel = cKDTree(self.x_ref)
        tree_all = cKDTree(graph.position_mm[self.body_nodes].astype(np.float64))
        rho = 0.0
        surface = np.zeros(len(self.body_nodes))
        lim = min(wall_max + body.spacing_mm, 0.99 * body.band_mm)
        for i0 in range(0, sdf.shape[0], 32):
            slab = sdf[i0 : i0 + 32].astype(np.float32)
            idx = np.argwhere(np.abs(slab) < 0.99 * body.band_mm)
            if not len(idx):
                continue
            idx[:, 0] += i0
            pts = body.origin_mm + idx * body.spacing_mm
            rho = max(rho, float(tree_sel.query(pts)[0].max()))
            v = slab[idx[:, 0] - i0, idx[:, 1], idx[:, 2]]
            near = (v >= -body.spacing_mm) & (v <= lim)
            if near.any():
                d, k = tree_all.query(pts[near])
                np.maximum.at(surface, k, d)
        self.support_mm = rho
        self.surface_mm = surface


@dataclass
class _BodyState:
    data: _BodyData
    y: torch.Tensor
    shift: torch.Tensor
    minv: torch.Tensor
    scale: torch.Tensor
    cell_start: torch.Tensor
    entries: torch.Tensor
    origin: np.ndarray
    dims: tuple
    cell_mm: float
    cut2: float


@dataclass
class LayerState:
    """A deformed state: graph, audit, node maps and the per-system query structures."""

    graph: VesselGraph
    audit: DeformationAudit
    transforms: NodeTransforms
    parts: dict
    analytic: GraphSDF | None
    analytic_nodes: np.ndarray


class _Classifier:
    """The ``classify`` and size of a layer at one state, as ``voxel_coverage`` expects."""

    def __init__(self, layer, state):
        self.device, self.n_systems = layer.device, len(SYSTEMS)
        self._layer, self._state = layer, state

    def classify(self, points):
        return self._layer.classify(points, self._state)


class VesselLayer:
    """Vessel graph plus bodies: states, distances, classification, coverage and surfaces."""

    def __init__(
        self,
        graph: VesselGraph,
        bodies=None,
        *,
        device="cuda:0",
        reach_mm=None,
        blend=0.5,
        join_mm=1.0,
        node_mm=3.0,
        smooth_mm=3.0,
    ):
        self.graph = graph
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("VesselLayer runs on a CUDA device")
        support = {}
        if isinstance(bodies, BodySet):
            bodies.check(graph)
            support = bodies.support
            bodies = bodies.bodies
        bodies = dict(bodies or {})
        probe = BodySet(bodies)
        probe.check(graph)
        wall_max = float(graph.wall_mm.max()) if graph.n_nodes else 0.0
        self.reach_mm = float(reach_mm if reach_mm is not None else 2.0 * wall_max + 1.0)
        self.blend, self.join_mm = float(blend), float(join_mm)
        self.smooth_mm = float(smooth_mm)
        self.field = AttachmentField(graph)
        tangents = reference_tangents(graph)
        self.bodies = {
            SYSTEMS.index(system): _BodyData(
                graph, body, tangents, node_mm, self.device, support.get(system)
            )
            for system, body in bodies.items()
        }
        covered = np.zeros(graph.n_nodes, bool)
        for data in self.bodies.values():
            covered[data.body_nodes] = True
        self._covered = covered
        self._rest = None

    # ------------------------------------------------------------------------ states
    @property
    def rest_state(self) -> LayerState:
        if self._rest is None:
            self._rest = self.state(())
        return self._rest

    def state(self, port_motions=()) -> LayerState:
        """Deform the graph by the port motions and prepare every query structure."""
        motions = list(port_motions)
        deformed, audit = self.field.deform(motions, device=self.device)
        tr = self.field.transforms(motions, device=self.device)
        return self._assemble(deformed, audit, tr)

    def state_from_transforms(self, transforms: NodeTransforms) -> LayerState:
        """State of an externally given deformation (node maps of every graph node)."""
        g = self.graph
        index = np.arange(g.n_nodes)
        deformed = g.replace(
            position_mm=transforms.apply(g.position_mm, index),
            radius_mm=g.radius_mm * transforms.radius_scale,
        )
        return self._assemble(deformed, audit_deformation(g, deformed), transforms)

    def _assemble(self, deformed, audit, tr) -> LayerState:
        parts = {}
        for s, data in self.bodies.items():
            k = data.nodes
            y = tr.apply(data.x_ref, k)
            scale = tr.radius_scale[k]
            cut = data.support_mm * max(1.0, float(scale.max())) * 1.05 + 1.0
            cell = max(cut, MIN_CELL_MM)
            minv = np.linalg.inv(tr.matrix[k])
            parts[s] = self._node_grid(data, y, data.x_ref - y, minv, scale, cell, cut)
        analytic, nodes = self._analytic(deformed)
        return LayerState(deformed, audit, tr, parts, analytic, nodes)

    def _node_grid(self, data, y, shift, minv, scale, cell, cut):
        dev = self.device
        lo = y.min(0) - cell
        n = np.floor((y.max(0) + cell - lo) / cell).astype(np.int64) + 2
        lo = lo.astype(np.float32).astype(np.float64)
        c = np.clip(np.floor((y - lo) / cell).astype(np.int64), 0, n - 1)
        lin = torch.as_tensor((c[:, 0] * n[1] + c[:, 1]) * n[2] + c[:, 2], device=dev)
        order = torch.argsort(lin)
        counts = torch.bincount(lin, minlength=int(np.prod(n)))
        start = torch.zeros(int(np.prod(n)) + 1, dtype=torch.int32, device=dev)
        start[1:] = torch.cumsum(counts, 0)
        f = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev).contiguous()  # noqa: E731
        return _BodyState(
            data,
            f(y),
            f(shift),
            f(minv.reshape(-1, 9)),
            f(scale),
            start,
            order.to(torch.int32).contiguous(),
            lo,
            tuple(int(v) for v in n),
            float(cell),
            float(cut) ** 2,
        )

    def _analytic(self, deformed: VesselGraph):
        """GraphSDF of the vessels without a body (and the body nodes they start from)."""
        g = self.graph
        free = ~self._covered
        seg_free = free & (g.parent >= 0)
        keep = free | np.isin(np.arange(g.n_nodes), g.parent[seg_free])
        if not seg_free.any():
            return None, np.zeros(0, np.int64)
        index = np.nonzero(keep)[0]
        new = np.full(g.n_nodes, -1)
        new[index] = np.arange(len(index))
        parent = np.where(free[index] & (g.parent[index] >= 0), new[g.parent[index]], -1)
        sub = deformed.replace(
            position_mm=deformed.position_mm[index],
            radius_mm=deformed.radius_mm[index],
            wall_mm=deformed.wall_mm[index],
            parent=parent,
            vessel=deformed.vessel[index],
            origin=deformed.origin[index],
            ports=(),
        )
        return GraphSDF(sub, device=self.device, reach_mm=self.reach_mm, blend=self.blend), index

    # ---------------------------------------------------------------------- queries
    def _body_distance(self, pts, st: _BodyState, want_xref=False):
        import cupy

        d, data = st.data, st.data.body
        m = len(pts)
        dist = torch.empty(m, dtype=torch.float32, device=self.device)
        wall = torch.empty_like(dist)
        node = torch.empty(m, dtype=torch.int32, device=self.device)
        xref = torch.empty((m, 3), dtype=torch.float32, device=self.device) if want_xref else None
        if m:
            stream = torch.cuda.current_stream(self.device)
            f32, i32 = np.float32, np.int32
            h2 = self.smooth_mm**2
            nx, ny, nz = st.dims
            sx, sy, sz = data.shape
            null = np.uint64(0)
            with (
                cupy.cuda.Device(self.device.index),
                cupy.cuda.ExternalStream(stream.cuda_stream),
            ):
                dl = cupy.from_dlpack
                static = lambda owner, name: cupy_view(owner, name, getattr(owner, name))  # noqa: E731
                _kernel(self.device.index)(
                    ((m + THREADS - 1) // THREADS,),
                    (THREADS,),
                    (
                        dl(pts),
                        i32(m),
                        static(st, "y"),
                        static(st, "shift"),
                        static(st, "minv"),
                        static(d, "tangent_t"),
                        static(st, "scale"),
                        static(d, "wall_t"),
                        static(st, "cell_start"),
                        static(st, "entries"),
                        f32(st.origin[0]),
                        f32(st.origin[1]),
                        f32(st.origin[2]),
                        f32(1.0 / st.cell_mm),
                        i32(nx),
                        i32(ny),
                        i32(nz),
                        f32(st.cut2),
                        f32(1.0 / h2),
                        f32(9.0 * h2),
                        static(d, "sdf"),
                        i32(sx),
                        i32(sy),
                        i32(sz),
                        f32(d.origin[0]),
                        f32(d.origin[1]),
                        f32(d.origin[2]),
                        f32(1.0 / data.spacing_mm),
                        f32(data.band_mm),
                        dl(dist),
                        dl(wall),
                        dl(node),
                        dl(xref) if want_xref else null,
                    ),
                )
        return dist, wall, node, xref

    def distance(self, points, state: LayerState | None = None) -> LayerResult:
        """Signed distance per system at ``points`` [M,3] (any float array; run in float32)."""
        state = state or self.rest_state
        pts = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        pts = pts.contiguous()
        m, s = len(pts), len(SYSTEMS)
        if state.analytic is not None:
            r = state.analytic.distance(pts)
            dist, wall, seg = r.distance, r.wall_mm, r.segment
        else:
            dist = torch.full((m, s), self.reach_mm, dtype=torch.float32, device=self.device)
            wall = torch.zeros_like(dist)
            seg = torch.full((m, s), -1, dtype=torch.int32, device=self.device)
            r = None
        if state.analytic is not None:
            lookup = device_constant(
                state, "analytic_nodes", state.analytic_nodes, self.device, torch.int32
            )
            seg = torch.where(seg >= 0, lookup[seg.long().clamp_min(0)], seg)
        for sys_index, st in state.parts.items():
            db, wb, nb, _ = self._body_distance(pts, st)
            da, wa, ga = dist[:, sys_index], wall[:, sys_index], seg[:, sys_index]
            found, has_a = nb >= 0, ga >= 0
            k = self.join_mm
            h = (0.5 + 0.5 * (da - db) / k).clamp(0.0, 1.0)
            both = found & has_a
            d = torch.where(
                both, da * (1 - h) + db * h - k * h * (1 - h), torch.where(found, db, da)
            )
            w = torch.where(both, wa * (1 - h) + wb * h, torch.where(found, wb, wa))
            body_node = device_constant(st.data, "nodes", st.data.nodes, self.device)[
                nb.long().clamp_min(0)
            ].int()
            g = torch.where(found & (~has_a | (h > 0.5)), body_node, ga)
            dist[:, sys_index] = d.clamp(max=self.reach_mm)
            wall[:, sys_index] = w
            seg[:, sys_index] = g
        return LayerResult(dist, wall, seg)

    def classify(self, points, state: LayerState | None = None):
        """(class code int32 [M], system int8 [M]; 0 and -1 where nothing), as GraphSDF."""
        r = self.distance(points, state)
        return classify(r.distance, r.wall_mm)

    def voxel_coverage(
        self,
        centres,
        spacing_mm,
        state: LayerState | None = None,
        subsamples=4,
        chunk_points=8_000_000,
    ):
        """Lumen and wall volume fraction per system of voxels given by their centers."""
        adapter = _Classifier(self, state or self.rest_state)
        return voxel_coverage(adapter, centres, spacing_mm, subsamples, chunk_points)

    def backmap(self, points, state: LayerState, system) -> BackMap:
        """Reference-state point of every query point for the body of ``system``."""
        s = SYSTEMS.index(system)
        pts = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        _, _, node, xref = self._body_distance(pts.contiguous(), state.parts[s], want_xref=True)
        return BackMap(xref, node)

    def backmap_jacobian(self, points, state: LayerState, system, step_mm=0.25):
        """Determinant of the back-map Jacobian by central differences (nan where a stencil
        point is not mapped)."""
        s = SYSTEMS.index(system)
        st = state.parts[s]
        pts = torch.as_tensor(points, dtype=torch.float32, device=self.device).reshape(-1, 3)
        cols, ok = [], torch.ones(len(pts), dtype=torch.bool, device=self.device)
        for a in range(3):
            e = torch.zeros(3, device=self.device)
            e[a] = step_mm
            hi = self._body_distance((pts + e).contiguous(), st, True)
            lo = self._body_distance((pts - e).contiguous(), st, True)
            cols.append((hi[3].double() - lo[3].double()) / (2 * step_mm))
            ok &= (hi[2] >= 0) & (lo[2] >= 0)
        jac = torch.stack(cols, -1)
        det = torch.linalg.det(jac)
        return torch.where(ok, det, torch.full_like(det, float("nan")))

    # ---------------------------------------------------------------------- surfaces
    def surface(self, system, level="lumen", state: LayerState | None = None, spacing_mm=0.5):
        """Closed level-set mesh of the lumen or outer wall of ``system`` in ``state``."""
        if level not in ("lumen", "wall"):
            raise ValueError("level must be 'lumen' or 'wall'")
        state = state or self.rest_state
        s = SYSTEMS.index(system)

        def field(points):
            r = self.distance(points, state)
            d = r.distance[:, s]
            return d if level == "lumen" else d - r.wall_mm[:, s]

        graph = state.graph
        radius = graph.radius_mm.astype(np.float64).copy()
        if s in self.bodies:
            data = self.bodies[s]
            scale = state.transforms.radius_scale[data.body_nodes]
            radius[data.body_nodes] = np.maximum(radius[data.body_nodes], data.surface_mm * scale)
            graph = graph.replace(radius_mm=radius)
        return extract_field_surface(graph, system, field, spacing_mm, self.device)


__all__ = ["BackMap", "LayerResult", "LayerState", "SurfaceMesh", "VesselLayer"]
