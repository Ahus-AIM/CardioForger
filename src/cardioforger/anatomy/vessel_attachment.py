"""Attachment deformation of a vessel graph: ports follow the heart, the vessel follows its ports.

Every port carries a rigid motion (rotation about the port position, then a translation) and a
radius scale. A node receives the motion of a port scaled by a smooth weight that is 1 at the port
and 0 beyond its anchor length along the tree (rotation scaled through its rotation vector). A
node reached by several ports takes the weight-normalized mean of their scaled motions with
``omega_p = w_p * prod_{q != p}(1 - w_q)``, which reproduces a single port exactly and gives every
port node its own motion. The audit reports whether the map stayed injective along the
centerlines and how sharply they bend against the lumen radius.
"""

from dataclasses import dataclass

import numpy as np
import torch
from scipy.spatial.transform import Rotation

from cardioforger.anatomy.vessel_graph import VesselGraph

KINK_RATIO = 1.0
"""A bend radius below the lumen radius is a kink."""
MAX_STRIDE = 32


def smooth_decay(arclength_mm, anchor_mm):
    """C1 weight: 1 at the port, 0 from the anchor length on (and for unreachable nodes)."""
    u = np.clip(np.asarray(arclength_mm, np.float64) / anchor_mm, 0.0, 1.0)
    return 1.0 - u * u * (3.0 - 2.0 * u)


def rotation_between(u, v):
    """Smallest rotation matrix taking unit vector ``u`` to unit vector ``v``."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    u, v = u / np.linalg.norm(u), v / np.linalg.norm(v)
    c = float(u @ v)
    if c < -1 + 1e-9:
        helper = np.eye(3)[np.argmin(np.abs(u))]
        axis = np.cross(u, helper)
        return Rotation.from_rotvec(np.pi * axis / np.linalg.norm(axis)).as_matrix()
    return Rotation.align_vectors([v], [u])[0].as_matrix()


@dataclass(frozen=True)
class PortMotion:
    """Rigid motion x -> x_port + rotation (x - x_port) + translation, and a radius scale."""

    port: str
    rotation: np.ndarray
    translation: np.ndarray
    radius_scale: float = 1.0

    @classmethod
    def identity(cls, port):
        return cls(port, np.eye(3), np.zeros(3), 1.0)

    @classmethod
    def from_frames(
        cls, port, current_origin, current_axes, target_origin, target_axes, radius_scale=1.0
    ):
        """Frame change: axes are 3x3 matrices whose columns are the frame axes."""
        rot = np.asarray(target_axes, float) @ np.asarray(current_axes, float).T
        shift = np.asarray(target_origin, float) - np.asarray(current_origin, float)
        return cls(port, rot, shift, radius_scale)

    @classmethod
    def to_stub(cls, graph: VesselGraph, port, position, axis, radius_mm):
        """Motion that puts the named port at ``position`` with axis ``axis`` and ``radius_mm``."""
        p = graph.port(port)
        here = graph.position_mm[p.node].astype(np.float64)
        rot = rotation_between(p.axis, axis)
        return cls(port, rot, np.asarray(position, float) - here, radius_mm / p.radius_mm)


@dataclass(frozen=True)
class DeformationAudit:
    """Injectivity and bend measures of a deformed graph against the rest graph."""

    max_displacement_mm: float
    min_length_ratio: float
    max_length_ratio: float
    min_tangent_cosine: float
    min_bend_over_radius: float
    min_bend_over_radius_rest: float
    kink: bool
    injective: bool


def bend_over_radius(graph: VesselGraph, position_mm=None):
    """Per node: circumradius of the node and its k-th and 2k-th ancestors over the lumen radius
    there, k = ceil(radius / segment length) so that the triplet spans about the lumen scale.
    ``inf`` where the triplet does not exist inside one vessel or is straight."""
    pos = (graph.position_mm if position_mm is None else position_mm).astype(np.float64)
    n = graph.n_nodes
    parent = graph.parent
    stride = np.clip(
        np.ceil(graph.radius_mm / np.maximum(graph.edge_length_mm, 0.1)), 1, MAX_STRIDE
    ).astype(int)
    index = np.arange(n)

    def climb(start, steps):
        node = start.copy()
        for s in range(int(steps.max(initial=0))):
            go = (s < steps) & (node >= 0)
            node = np.where(go, parent[np.maximum(node, 0)], node)
        return node

    mid = climb(index, stride)
    mid = np.where(mid == index, -1, mid)
    far = climb(np.maximum(mid, 0), stride)
    ok = (mid >= 0) & (far >= 0) & (far != mid)
    ok &= graph.vessel[index] == graph.vessel[np.maximum(far, 0)]
    out = np.full(n, np.inf)
    p0, p1, p2 = pos[np.maximum(far, 0)], pos[np.maximum(mid, 0)], pos
    cross = np.linalg.norm(np.cross(p1 - p0, p2 - p1), axis=1)
    sides = (
        np.linalg.norm(p1 - p0, axis=1)
        * np.linalg.norm(p2 - p1, axis=1)
        * np.linalg.norm(p2 - p0, axis=1)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        radius = np.where(cross > 1e-12, sides / (2.0 * cross), np.inf)
    out[ok] = (radius / graph.radius_mm[np.maximum(mid, 0)])[ok]
    return out


def audit_deformation(rest: VesselGraph, deformed: VesselGraph) -> DeformationAudit:
    seg = rest.segment_nodes
    par = rest.parent[seg]
    same = rest.vessel[seg] == rest.vessel[par]
    x0 = rest.position_mm.astype(np.float64)
    x1 = deformed.position_mm.astype(np.float64)
    e0, e1 = x0[seg] - x0[par], x1[seg] - x1[par]
    l0, l1 = np.linalg.norm(e0, axis=1), np.linalg.norm(e1, axis=1)
    ok = same & (l0 > 1e-9)
    ratio = l1[ok] / l0[ok]
    # consecutive segments of one vessel: child segment against the parent's own segment
    child = np.nonzero(same & (rest.parent[par] >= 0))[0]
    grand = np.full(len(seg), -1)
    where = np.full(rest.n_nodes, -1)
    where[seg] = np.arange(len(seg))
    grand[child] = where[par[child]]
    child = child[grand[child] >= 0]
    a, b = e1[child], e1[grand[child]]
    na, nb = np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1)
    cos = (a * b).sum(1) / np.maximum(na * nb, 1e-12)
    min_cos = float(cos.min()) if len(cos) else 1.0
    bend, bend_rest = bend_over_radius(deformed), bend_over_radius(rest)
    min_bend = float(bend.min()) if len(bend) else np.inf
    min_ratio = float(ratio.min()) if len(ratio) else 1.0
    return DeformationAudit(
        max_displacement_mm=float(np.linalg.norm(x1 - x0, axis=1).max(initial=0.0)),
        min_length_ratio=min_ratio,
        max_length_ratio=float(ratio.max()) if len(ratio) else 1.0,
        min_tangent_cosine=min_cos,
        min_bend_over_radius=min_bend,
        min_bend_over_radius_rest=float(bend_rest.min()) if len(bend_rest) else np.inf,
        kink=bool(min_bend < KINK_RATIO),
        injective=bool(min_ratio > 0.0 and min_cos > 0.0),
    )


def _rotation_matrices(vec):
    """Rodrigues rotations of rotation vectors [N,3] (float64)."""
    angle = vec.norm(dim=1)
    small = angle < 1e-6
    safe = torch.where(small, torch.ones_like(angle), angle)
    sinc = torch.where(small, 1.0 - angle**2 / 6.0, torch.sin(safe) / safe)
    cosc = torch.where(small, 0.5 - angle**2 / 24.0, (1.0 - torch.cos(safe)) / safe**2)
    zero = torch.zeros_like(angle)
    k = torch.stack(
        [zero, -vec[:, 2], vec[:, 1], vec[:, 2], zero, -vec[:, 0], -vec[:, 1], vec[:, 0], zero], 1
    ).reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=vec.dtype, device=vec.device)
    return eye + sinc[:, None, None] * k + cosc[:, None, None] * (k @ k)


@dataclass(frozen=True)
class NodeTransforms:
    """Per-node map of the attachment deformation: ``x' = matrix @ x + translation`` and the
    cross-section scale ``radius_scale`` (float64 arrays [N,3,3], [N,3], [N]).

    Where one port reaches a node ``matrix`` is exactly a rotation; where several do it is the
    weight-normalized mean of their rotations (the same mean the node positions take), which is
    near a rotation for the small differences the weights allow. A node no motion reaches has
    the identity and scale 1. ``matrix @ position + translation`` reproduces the node position
    of ``AttachmentField.deform``."""

    matrix: np.ndarray
    translation: np.ndarray
    radius_scale: np.ndarray

    def apply(self, points, index):
        """Move ``points`` [P,3] with the transforms of nodes ``index`` [P]."""
        p = np.asarray(points, np.float64)
        return np.einsum("pij,pj->pi", self.matrix[index], p) + self.translation[index]


class AttachmentField:
    """Rest-state port weights of a graph; ``deform`` applies port motions to it every frame."""

    def __init__(self, graph: VesselGraph):
        self.graph = graph
        self.weights = np.zeros((graph.n_nodes, len(graph.ports)))
        for j, port in enumerate(graph.ports):
            self.weights[:, j] = smooth_decay(graph.arclength_from(port.node), port.anchor_mm)

    def deform(self, motions, device="cpu"):
        """Deformed graph and its audit; ports without a motion hold still."""
        graph = self.graph
        by_name = {m.port: m for m in motions}
        unknown = set(by_name) - {p.name for p in graph.ports}
        if unknown:
            raise KeyError(f"motion for unknown ports {sorted(unknown)}")
        if not graph.ports:
            return graph, audit_deformation(graph, graph)
        tens = lambda x: torch.as_tensor(np.array(x, np.float64), device=device)  # noqa: E731
        x = tens(graph.position_mm)
        w = tens(self.weights)
        omega = torch.empty_like(w)
        for j in range(w.shape[1]):
            others = torch.cat([1.0 - w[:, :j], 1.0 - w[:, j + 1 :]], 1)
            omega[:, j] = w[:, j] * others.prod(1)
        total = omega.sum(1)
        live = total > 1e-12
        shift = torch.zeros_like(x)
        factor = torch.zeros(len(x), dtype=torch.float64, device=device)
        for j, port in enumerate(graph.ports):
            m = by_name.get(port.name) or PortMotion.identity(port.name)
            rotvec = tens(Rotation.from_matrix(np.asarray(m.rotation, float)).as_rotvec())
            rel = x - x[port.node]
            rot = _rotation_matrices(w[:, j, None] * rotvec[None])
            moved = (rot @ rel[:, :, None])[:, :, 0] - rel + w[:, j, None] * tens(m.translation)
            shift += omega[:, j, None] * moved
            factor += omega[:, j] * ((1.0 - w[:, j]) + w[:, j] * m.radius_scale)
        shift = torch.where(live[:, None], shift / total.clamp_min(1e-12)[:, None], 0.0)
        factor = torch.where(live, factor / total.clamp_min(1e-12), 1.0)
        deformed = graph.replace(
            position_mm=(x + shift).cpu().numpy(),
            radius_mm=(tens(graph.radius_mm) * factor).cpu().numpy(),
        )
        return deformed, audit_deformation(graph, deformed)

    def transforms(self, motions, device="cpu"):
        """``NodeTransforms`` of the same deformation ``deform`` applies to the node positions."""
        graph = self.graph
        by_name = {m.port: m for m in motions}
        unknown = set(by_name) - {p.name for p in graph.ports}
        if unknown:
            raise KeyError(f"motion for unknown ports {sorted(unknown)}")
        n = graph.n_nodes
        eye = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
        if not graph.ports:
            return NodeTransforms(eye, np.zeros((n, 3)), np.ones(n))
        tens = lambda x: torch.as_tensor(np.array(x, np.float64), device=device)  # noqa: E731
        x = tens(graph.position_mm)
        w = tens(self.weights)
        omega = torch.empty_like(w)
        for j in range(w.shape[1]):
            others = torch.cat([1.0 - w[:, :j], 1.0 - w[:, j + 1 :]], 1)
            omega[:, j] = w[:, j] * others.prod(1)
        total = omega.sum(1)
        live = total > 1e-12
        norm = total.clamp_min(1e-12)
        ident = torch.eye(3, dtype=torch.float64, device=device)
        matrix = ident.expand(n, 3, 3).clone()
        translation = torch.zeros_like(x)
        factor = torch.zeros(n, dtype=torch.float64, device=device)
        for j, port in enumerate(graph.ports):
            m = by_name.get(port.name) or PortMotion.identity(port.name)
            rotvec = tens(Rotation.from_matrix(np.asarray(m.rotation, float)).as_rotvec())
            rot = _rotation_matrices(w[:, j, None] * rotvec[None])
            pivot = x[port.node]
            c = torch.where(live, omega[:, j] / norm, 0.0)
            matrix += c[:, None, None] * (rot - ident)
            # x + (R (x - p) - (x - p) + w t) = R x + (p - R p + w t)
            shift = (
                pivot[None]
                - (rot @ pivot[None, :, None])[:, :, 0]
                + w[:, j, None] * tens(m.translation)
            )
            translation += c[:, None] * shift
            factor += omega[:, j] * ((1.0 - w[:, j]) + w[:, j] * m.radius_scale)
        factor = torch.where(live, factor / norm, 1.0)
        return NodeTransforms(matrix.cpu().numpy(), translation.cpu().numpy(), factor.cpu().numpy())
