"""Opt-in, one-way conservative contact with exact prescribed native lumen facets."""

import hashlib
import math
from dataclasses import replace

import numpy as np
import torch

_IDENTITY = "prescribed-native-wall-leaflet-penalty-v5"
_BARRIER_IDENTITY = "prescribed-native-wall-leaflet-multifacet-barrier-v6"
_THICKNESS_BARRIER_IDENTITY = "prescribed-native-wall-leaflet-thickness-barrier-v7"
_BARYCENTRIC = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0.5, 0.5, 0],
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [1 / 3] * 3,
        [0.6, 0.2, 0.2],
        [0.2, 0.6, 0.2],
        [0.2, 0.2, 0.6],
    ]
)
_QUADRATURE_WEIGHTS = np.array([113 / 2500] * 3 + [226 / 1875] * 3 + [441 / 1250] + [1 / 20] * 3)


def prepare_leaflet_wall_contact(
    geometry,
    source_wall_triangles,
    *,
    rationale,
    penalty_scale=1.0,
    law="finite_penalty",
    thickness_barrier_range=0.1,
):
    """Record an exact oriented source wall patch and an explicit finite penalty.

    A positive ten-point degree-three rule includes vertices, edge midpoints,
    three symmetric interior points and centroid, weighted by reference facet area. Contact starts
    one leaflet thickness from the wall with stiffness E_leaflet/thickness per
    unit area. This is deliberately a finite cushion, not a hard constraint or
    frictional contact. The annular attachment strip r<=0.1 is reported separately.
    """
    faces = np.asarray(source_wall_triangles)
    if law not in ("finite_penalty", "multifacet_barrier", "sampled_thickness_barrier"):
        raise ValueError("Unknown explicit native-wall contact law")
    if (
        not math.isfinite(thickness_barrier_range)
        or not 0.025 <= thickness_barrier_range <= 0.2
        or (law != "sampled_thickness_barrier" and thickness_barrier_range != 0.1)
    ):
        raise ValueError("Explicit thickness-barrier range in [0.025,0.2] required")
    if not math.isfinite(penalty_scale) or not 1 <= penalty_scale <= 1024:
        raise ValueError("Bounded contact-penalty refinement scale in [1,1024] required")
    if (
        faces.ndim != 2
        or faces.shape[1] != 3
        or not len(faces)
        or faces.dtype.kind not in "iu"
        or faces.min() < 0
        or faces.max() >= len(geometry.reference_source_nodes_m)
    ):
        raise ValueError("Exact oriented global source-wall triangles required")
    if not isinstance(rationale, str) or not rationale.strip():
        raise ValueError("Explicit wall-contact rationale required")
    if "leaflet_wall_contact" in geometry.provenance:
        raise ValueError("Wall-contact preparation is immutable")
    tri = geometry.reference_source_nodes_m[faces]
    if np.any(
        np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) < 1e-14
    ):
        raise ValueError("Degenerate source-wall facet")
    provenance = dict(geometry.provenance)
    provenance["leaflet_wall_contact"] = {
        "identity": _IDENTITY,
        "source_wall_triangles": faces.tolist(),
        "reference_source_sha256": hashlib.sha256(
            geometry.reference_source_nodes_m.tobytes()
        ).hexdigest(),
        "source_wall_triangles_sha256": hashlib.sha256(
            np.ascontiguousarray(faces, dtype=np.int64).tobytes()
        ).hexdigest(),
        "quadrature": "positive degree-three vertex/edge/interior/centroid rule per facet; "
        "vertex113/2500, edge226/1875, interior1/20, centroid441/1250, times reference area",
        "attachment_strip_maximum_radial": 0.1,
        "onset_distance_leaflet_thicknesses": 1.0,
        "penalty_scale": float(penalty_scale),
        "solver_policy": "Finite energy trials; accepted sample clearance >=0",
        "penalty_stiffness_per_area": "penalty_scale * E_leaflet / leaflet_thickness (N/m3)",
        "distance_sign": "Closest face, edge-sum or angle-weighted vertex pseudonormal",
        "rationale": rationale,
        "limitations": "One-way prescribed source wall, no source-heart reaction; "
        "finite penalty, local patch and sampled contact, no global swept certificate",
    }
    if law in ("multifacet_barrier", "sampled_thickness_barrier"):
        provenance["leaflet_wall_contact"].update(
            {
                "identity": _BARRIER_IDENTITY,
                "potential": "0.5*penalty_scale*E_leaflet/thickness*sum(reference_sample_area*"
                "sum_faces(-(d-thickness)^2*log(d/thickness))) for0<d<thickness; zero beyond onset",
                "contact_aggregation": "All point-triangle pairs within one leaflet thickness; "
                "capacity overflow invalidates the state instead of truncating interactions",
                "solver_policy": "Strict positive globally signed sample clearance; "
                "infinite energy outside that barrier domain; finite safe AD extension of logs",
                "barrier_source": "https://ipc-sim.github.io/file/IPC-paper-fullRes.pdf",
                "limitations": "Prescribed local native-wall patch, no source-heart reaction; "
                "sampled point-triangle barriers only, "
                "no edge-edge/CCD/swept certificate or full IPC. "
                "Finite barrier compliance depends on native wall tessellation; "
                "wall-mesh/quadrature/strength refinement and independent thickness audit required",
            }
        )
    if law == "sampled_thickness_barrier":
        provenance["leaflet_wall_contact"].update(
            {
                "identity": _THICKNESS_BARRIER_IDENTITY,
                "onset_distance_leaflet_thicknesses": 0.1,
                "thickness_sampling": "Facet-normal offsets[-h/2,0,+h/2] with Simpson "
                "weights[1/6,2/3,1/6]; current normals participate in exact force/tangent",
                "potential": "0.5*penalty_scale*E_leaflet/h*sum(reference_sample_area*"
                "thickness_weight*sum_faces(-(d-0.1h)^2*log(d/(0.1h)))) "
                "for0<d<0.1h; zero beyond onset",
                "contact_aggregation": "All actual thickness-sample/triangle pairs within0.1h; "
                "strict positive signed gap and capacity overflow rejection at every sample",
                "limitations": "Prescribed local native-wall patch, no source-heart reaction; "
                "sampled finite-thickness barrier, not a full solid/contact or swept certificate. "
                "Activation-range, quadrature/wall-mesh refinement and independent "
                "wall/thickness audits required",
            }
        )
        if thickness_barrier_range != 0.1:
            provenance["leaflet_wall_contact"].update(
                {
                    "onset_distance_leaflet_thicknesses": float(thickness_barrier_range),
                    "potential": "0.5*penalty_scale*E_leaflet/h*sum(reference_sample_area*"
                    "thickness_weight*sum_faces(-(d-delta)^2*log(d/delta))) "
                    "for0<d<delta; delta=onset_distance_leaflet_thicknesses*h; zero beyond onset",
                    "contact_aggregation": "All actual thickness-sample/triangle pairs within "
                    "the explicitly declared activation range; strict positive signed gap "
                    "and capacity overflow rejection at every sample",
                }
            )
    return replace(geometry, provenance=provenance)


def _closest_on_triangles(points, triangles):
    """Broadcast exact face/edge closest points; all calculations stay on device."""
    a, b, c = triangles.unbind(-2)
    ab, ac = b - a, c - a
    relative = points - a
    aa, bb, cc = (ab * ab).sum(-1), (ab * ac).sum(-1), (ac * ac).sum(-1)
    ra, rc = (relative * ab).sum(-1), (relative * ac).sum(-1)
    determinant = (aa * cc - bb.square()).clamp_min(1e-30)
    u, v = (ra * cc - rc * bb) / determinant, (rc * aa - ra * bb) / determinant
    projected = a + u[..., None] * ab + v[..., None] * ac
    inside = (u >= 0) & (v >= 0) & (u + v <= 1)
    candidates, distances = (
        [projected],
        [((points - projected).square().sum(-1)).masked_fill(~inside, torch.inf)],
    )
    for left, right in ((a, b), (b, c), (c, a)):
        edge = right - left
        t = ((points - left) * edge).sum(-1) / edge.square().sum(-1).clamp_min(1e-30)
        foot = left + t.clamp(0, 1)[..., None] * edge
        candidates.append(foot)
        distances.append((points - foot).square().sum(-1))
    candidate = torch.stack(candidates, -2)
    best = torch.stack(distances, -1).argmin(-1)
    return torch.gather(candidate, -2, best[..., None, None].expand(*best.shape, 1, 3)).squeeze(-2)


class LeafletWallContact:
    def __init__(
        self,
        geometry,
        *,
        young_modulus_pa,
        device,
        dtype,
        search_backend="reference",
        pair_capacity=16,
    ):
        if search_backend not in ("reference", "cuda"):
            raise ValueError("Unknown wall-search execution backend")
        self.search_backend = search_backend
        if dtype != torch.float64 or not math.isfinite(young_modulus_pa) or young_modulus_pa <= 0:
            raise ValueError("Wall contact requires float64 and positive finite tissue modulus")
        design = geometry.provenance["leaflet_wall_contact"]
        self.is_thickness_barrier = design["identity"] == _THICKNESS_BARRIER_IDENTITY
        self.is_barrier = design["identity"] in (_BARRIER_IDENTITY, _THICKNESS_BARRIER_IDENTITY)
        if not isinstance(pair_capacity, int) or not 1 <= pair_capacity <= 128:
            raise ValueError("Bounded active wall-pair execution capacity required")
        self.pair_capacity = pair_capacity
        faces = np.asarray(design["source_wall_triangles"], dtype=np.int64)
        expected = hashlib.sha256(np.ascontiguousarray(faces).tobytes()).hexdigest()
        if (
            design["identity"] not in (_IDENTITY, _BARRIER_IDENTITY, _THICKNESS_BARRIER_IDENTITY)
            or expected != design["source_wall_triangles_sha256"]
            or hashlib.sha256(geometry.reference_source_nodes_m.tobytes()).hexdigest()
            != design["reference_source_sha256"]
            or design["attachment_strip_maximum_radial"] != 0.1
            or not (
                0.025 <= design["onset_distance_leaflet_thicknesses"] <= 0.2
                if self.is_thickness_barrier
                else design["onset_distance_leaflet_thicknesses"] == 1.0
            )
        ):
            raise ValueError("Invalid immutable leaflet-wall contact design")
        self.wall_faces = torch.tensor(faces, dtype=torch.long, device=device)
        opposite_edges = faces[:, [[1, 2], [2, 0], [0, 1]]]
        edges, edge_inverse = np.unique(
            np.sort(opposite_edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True
        )
        vertices, vertex_inverse = np.unique(faces, return_inverse=True)
        self.edge_ids = torch.tensor(edge_inverse.reshape(-1, 3), dtype=torch.long, device=device)
        self.vertex_ids = torch.tensor(
            vertex_inverse.reshape(-1, 3), dtype=torch.long, device=device
        )
        self.edge_count, self.vertex_count = len(edges), len(vertices)
        self.leaflet_faces = torch.tensor(geometry.triangles, dtype=torch.long, device=device)
        self.barycentric = torch.tensor(_BARYCENTRIC, dtype=dtype, device=device)
        tri = geometry.vertices_m[geometry.triangles]
        area = np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1) / 2
        radial = geometry.radial_coordinates[geometry.triangles] @ _BARYCENTRIC.T
        selected = np.flatnonzero((radial > 0.1).ravel())
        self.sample_ids = torch.tensor(selected, dtype=torch.long, device=device)
        self.weights = torch.tensor(
            (area[:, None] * _QUADRATURE_WEIGHTS).ravel()[selected], dtype=dtype, device=device
        )
        self.thickness = geometry.thickness_m
        self.onset = geometry.thickness_m * design["onset_distance_leaflet_thicknesses"]
        if self.is_thickness_barrier:
            self.layer_offsets = torch.tensor([-0.5, 0.0, 0.5], device=device, dtype=dtype)
            layer_weights = torch.tensor([1 / 6, 2 / 3, 1 / 6], device=device, dtype=dtype)
            self.weights = (self.weights[:, None] * layer_weights).flatten()
        if not 1 <= design["penalty_scale"] <= 1024:
            raise ValueError("Invalid bounded contact-penalty scale")
        self.stiffness_per_area = young_modulus_pa / geometry.thickness_m * design["penalty_scale"]

    def _queries(self, vertices):
        triangles = vertices[self.leaflet_faces]
        queries = torch.einsum("qv,fvj->fqj", self.barycentric, triangles)
        points = queries.reshape(-1, 3)[self.sample_ids]
        if self.is_thickness_barrier:
            normal = torch.linalg.cross(
                triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]
            )
            normal = normal / normal.norm(dim=1, keepdim=True).clamp_min(1e-20)
            normal = normal[:, None].expand(-1, len(self.barycentric), -1)
            normal = normal.reshape(-1, 3)[self.sample_ids]
            points = points[:, None] + (
                self.thickness * self.layer_offsets[None, :, None] * normal[:, None]
            )
            points = points.reshape(-1, 3)
        return points

    def clearance(self, vertices, source):
        points = self._queries(vertices)
        wall = source[self.wall_faces]
        wall_valid = (
            torch.isfinite(wall).all()
            & (
                torch.linalg.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0]).norm(dim=-1)
                >= 1e-14
            ).all()
        )
        # Broad-phase selection does not differentiate a correspondence index.
        # The selected exact closest-point branch is differentiated below.
        detached = points.detach()[:, None]
        if self.search_backend == "cuda":
            from cardioforger.valves.wall_search import nearest_wall_face_cuda

            index = nearest_wall_face_cuda(points, wall)
        else:
            closest = _closest_on_triangles(detached, wall.detach()[None])
            index = (detached - closest).square().sum(-1).argmin(-1)
        return self._signed_clearance(points, wall, index, wall_valid)

    def _signed_clearance(self, points, wall, index, wall_valid):
        selected = wall[index]
        foot = _closest_on_triangles(points, selected)
        normal = self._pseudonormal(points.detach(), wall.detach(), index, foot.detach())
        offset = points - foot
        distance = offset.square().sum(-1).clamp_min(1e-30).sqrt()
        clearance = torch.where((offset * normal).sum(-1) > 0, -distance, distance)
        return torch.where(wall_valid, clearance, torch.full_like(clearance, torch.nan))

    def _barrier_search(self, vertices, source):
        points = self._queries(vertices)
        wall = source[self.wall_faces]
        if self.search_backend == "cuda":
            from cardioforger.valves.wall_search import active_wall_faces_cuda

            packed = active_wall_faces_cuda(
                points, wall, onset=self.onset, capacity=self.pair_capacity
            )
            indices, counts, nearest = packed[:, :-2], packed[:, -2], packed[:, -1]
        else:
            detached = points.detach()[:, None]
            feet = _closest_on_triangles(detached, wall.detach()[None])
            distance = (detached - feet).square().sum(-1)
            active = distance < self.onset**2
            counts, nearest = active.sum(-1), distance.argmin(-1)
            face_ids = torch.arange(len(wall), device=wall.device)[None].expand(len(points), -1)
            ordered = (
                torch.where(active, face_ids, len(wall))
                .topk(min(self.pair_capacity, len(wall)), dim=-1, largest=False, sorted=True)
                .values
            )
            indices = torch.where(ordered < len(wall), ordered, -1)
            if len(wall) < self.pair_capacity:
                indices = torch.cat(
                    (
                        indices,
                        torch.full(
                            (len(points), self.pair_capacity - len(wall)),
                            -1,
                            dtype=torch.long,
                            device=wall.device,
                        ),
                    ),
                    dim=-1,
                )
        wall_valid = (
            torch.isfinite(wall).all()
            & (
                torch.linalg.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0]).norm(dim=-1)
                >= 1e-14
            ).all()
        )
        clearance = self._signed_clearance(points, wall, nearest, wall_valid)
        domain = (clearance > 0).all() & (counts <= self.pair_capacity).all()
        return points, wall, indices, counts, clearance, domain

    def barrier_domain(self, vertices, source):
        return self._barrier_search(vertices, source)[-1]

    def _pseudonormal(self, points, wall, index, foot):
        normal = torch.linalg.cross(wall[:, 1] - wall[:, 0], wall[:, 2] - wall[:, 0])
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-20)
        edge_normal = wall.new_zeros((self.edge_count, 3)).index_add(
            0, self.edge_ids.flatten(), normal.repeat_interleave(3, dim=0)
        )
        angles = []
        for vertex in range(3):
            a = wall[:, (vertex + 1) % 3] - wall[:, vertex]
            b = wall[:, (vertex + 2) % 3] - wall[:, vertex]
            angles.append(torch.atan2(torch.linalg.cross(a, b).norm(dim=-1), (a * b).sum(-1)))
        weighted = normal[:, None] * torch.stack(angles, 1)[..., None]
        vertex_normal = wall.new_zeros((self.vertex_count, 3)).index_add(
            0, self.vertex_ids.flatten(), weighted.reshape(-1, 3)
        )
        tri = wall[index]
        a, b = tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]
        relative = foot - tri[:, 0]
        aa, ab, bb = (a * a).sum(-1), (a * b).sum(-1), (b * b).sum(-1)
        ra, rb = (relative * a).sum(-1), (relative * b).sum(-1)
        determinant = (aa * bb - ab.square()).clamp_min(1e-30)
        u, v = (ra * bb - rb * ab) / determinant, (rb * aa - ra * ab) / determinant
        barycentric = torch.stack((1 - u - v, u, v), 1)
        zeros = (barycentric.abs() < 1e-8).sum(-1)
        edge = self.edge_ids[index].gather(1, barycentric.abs().argmin(-1)[:, None]).squeeze(1)
        vertex = self.vertex_ids[index].gather(1, barycentric.argmax(-1)[:, None]).squeeze(1)
        return torch.where(
            (zeros >= 2)[:, None],
            vertex_normal[vertex],
            torch.where((zeros == 1)[:, None], edge_normal[edge], normal[index]),
        )

    def energy(self, vertices, source):
        if self.is_barrier:
            points, wall, indices, _, _, domain = self._barrier_search(vertices, source)
            valid = indices >= 0
            paired = wall[indices.clamp_min(0)]
            foot = _closest_on_triangles(points[:, None], paired)
            distance = (points[:, None] - foot).square().sum(-1).clamp_min(1e-30).sqrt()
            overlap = (self.onset - distance).clamp_min(0)
            barrier = -overlap.square() * (distance / self.onset).clamp_min(1e-12).log()
            value = (
                0.5
                * self.stiffness_per_area
                * (self.weights[:, None] * torch.where(valid, barrier, 0)).sum()
            )
            return torch.where(domain, value, value.new_full((), torch.inf))
        overlap = (self.onset - self.clearance(vertices, source)).clamp_min(0)
        return 0.5 * self.stiffness_per_area * (self.weights * overlap.square()).sum()
