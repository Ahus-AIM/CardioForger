"""Opt-in prescribed native-wall contact for the experimental leaflet shell.

Artificial closure caps certify boundary coverage but never exert contact forces.
The wall is one-way prescribed geometry; no reaction is added to the heart.
"""

import hashlib

import numpy as np
import torch

from cardioforger.valves.leaflet_wall_contact import _closest_on_triangles


def setup_index_add_(target, dim, index, source):
    """``target.index_add_`` for one-time setup sums (masses, areas, normals).

    CUDA ``index_add_`` adds in an order set by the GPU scheduler, so a prepared sum
    could differ at roundoff between processes. A CUDA target is therefore summed on the
    host in index order and copied back: prepared quantities are identical in every
    process (same terms, fixed summation order).
    """
    if target.device.type == "cuda":
        host = target.cpu().index_add_(dim, index.cpu(), source.cpu())
        return target.copy_(host)
    return target.index_add_(dim, index, source)


class NativeWallCoverageError(RuntimeError):
    """The bounded cache cannot certify the accepted mechanical replay."""


class NativeShellWall:
    """Signed closest-feature distance penalty, with an exact dense search oracle.

    ``boundary_triangles`` must form the actual connected closed lumen, including its explicitly
    identified artificial port caps. ``physical_face_mask`` selects only physical wall faces. Inward
    winding is required. Open boundaries are allowed only for labeled component fixtures, never
    native runs. External domain checks remain required; physical contact deliberately does not
    close ports with fictitious cap forces.
    """

    identity = "native-wall-signed-closest-feature-distance-v1"

    _state_names = (
        "positions",
        "velocities",
        "candidates",
        "margin",
        "path_bound",
        "start_distance",
        "start_inside",
    )

    def __init__(
        self,
        vertices,
        boundary_triangles,
        physical_face_mask,
        *,
        device,
        dtype,
        node_count,
        batch=1,
        candidates=16,
        closed_boundary=True,
        refresh_policy="full",
        full_search_backend="reference",
    ):
        vertices = np.asarray(vertices, dtype=np.float64)
        boundary = np.asarray(boundary_triangles, dtype=np.int64)
        mask = np.asarray(physical_face_mask, dtype=bool)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or not np.isfinite(vertices).all():
            raise ValueError("Finite wall vertices require shape (W,3)")
        if boundary.ndim != 2 or boundary.shape[1] != 3 or mask.shape != (len(boundary),):
            raise ValueError("Boundary triangles and physical face mask are incompatible")
        if not len(boundary) or boundary.min() < 0 or boundary.max() >= len(vertices):
            raise ValueError("Wall triangle indices are invalid")
        edges = {}
        for face, triangle in enumerate(boundary):
            for a, b in zip(triangle, np.roll(triangle, -1), strict=True):
                edges.setdefault(tuple(sorted((int(a), int(b)))), []).append((face, int(a), int(b)))
        if closed_boundary:
            if any(len(pair) != 2 or pair[0][1:] == pair[1][1:] for pair in edges.values()):
                raise ValueError("Native wall requires a consistently wound closed boundary")
            neighbors = [set() for _ in boundary]
            for pair in edges.values():
                left, right = pair[0][0], pair[1][0]
                neighbors[left].add(right)
                neighbors[right].add(left)
            reached, pending = set(), [0]
            while pending:
                face = pending.pop()
                if face not in reached:
                    reached.add(face)
                    pending.extend(neighbors[face] - reached)
            if len(reached) != len(boundary):
                raise ValueError("Native wall boundary must be connected")
            p = vertices[boundary]
            volume = np.einsum("ij,ij->i", p[:, 0], np.cross(p[:, 1], p[:, 2])).sum() / 6
            if volume >= 0:
                raise ValueError("Native closed boundary must have inward winding")
        physical = boundary[mask]
        if not len(physical):
            raise ValueError("At least one physical contact face is required")
        p = vertices[physical]
        if np.any(np.linalg.norm(np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=1) <= 0):
            raise ValueError("Degenerate physical wall face")
        if candidates is not None and (not isinstance(candidates, int) or candidates < 1):
            raise ValueError("Wall candidate count must be positive or None for dense mode")
        if dtype not in (torch.float32, torch.float64) or node_count < 1 or batch < 1:
            raise ValueError("Wall contact requires float32/float64 and positive cache dimensions")
        self.execution_backend = "reference"
        self._execution = None
        self._execution_captured = False
        self._full_search_backend = "reference"
        self.refresh_policy = "full"
        self._selective_refresh = None
        self.device, self.dtype = torch.device(device), dtype
        self.positions = torch.tensor(vertices, device=self.device, dtype=torch.float64)
        if not bool(torch.isfinite(self.positions.to(dtype)).all()):
            raise ValueError("Wall vertices must be finite in the dynamics dtype")
        self.velocities = torch.zeros_like(self.positions)
        self.triangles = torch.tensor(physical, device=self.device, dtype=torch.long)
        self.wall_vertex_ids = torch.tensor(
            np.unique(physical), device=self.device, dtype=torch.long
        )
        self.physical_face_ids = np.flatnonzero(mask)
        self.reference_identity = {
            "law": self.identity,
            "vertices_sha256": hashlib.sha256(vertices.tobytes()).hexdigest(),
            "boundary_triangles_sha256": hashlib.sha256(boundary.tobytes()).hexdigest(),
            "physical_face_mask_sha256": hashlib.sha256(mask.tobytes()).hexdigest(),
        }
        self.closed_boundary = closed_boundary
        k = len(physical) if candidates is None else min(candidates, len(physical))
        self.candidates = torch.zeros((batch, node_count, k), device=self.device, dtype=torch.long)
        self.active_nodes = torch.ones(node_count, device=self.device, dtype=torch.bool)
        self.margin = torch.zeros((batch, node_count), device=self.device, dtype=torch.float64)
        self.path_bound = torch.zeros((batch, node_count), device=self.device, dtype=torch.float64)
        self.start_distance = torch.zeros_like(self.path_bound)
        self.start_inside = torch.zeros_like(self.path_bound, dtype=torch.bool)
        # Shell attachment supplies local half thickness; standalone oracles
        # conservatively disable the inactive-contact certificate by default.
        self.half_thickness = torch.full((node_count,), float("inf"), device=self.device)
        self.all_faces = k == len(physical)
        # For every physical edge, exclude artificial-cap normals. A port rim's
        # closest-feature normal therefore remains the physical wall normal.
        wall_edges = {}
        for face, triangle in enumerate(physical):
            for opposite in range(3):
                key = tuple(
                    sorted((int(triangle[(opposite + 1) % 3]), int(triangle[(opposite + 2) % 3])))
                )
                wall_edges.setdefault(key, []).append(face)
        adjacency = []
        for face, triangle in enumerate(physical):
            row = []
            for opposite in range(3):
                key = tuple(
                    sorted((int(triangle[(opposite + 1) % 3]), int(triangle[(opposite + 2) % 3])))
                )
                adjacent = wall_edges[key]
                if len(adjacent) > 2:
                    raise ValueError("Nonmanifold physical wall edge")
                row.append([face, adjacent[-1] if adjacent[0] == face else adjacent[0]])
            adjacency.append(row)
        self.edge_faces = torch.tensor(adjacency, device=self.device, dtype=torch.long)
        if refresh_policy != "full":
            self.set_execution_backend("static_closest_cached")
            self.set_refresh_policy(refresh_policy)

        if full_search_backend != "reference":
            self.set_full_search_backend(full_search_backend)

    @property
    def full_search_backend(self):
        return self._full_search_backend

    def set_full_search_backend(self, backend):
        """Select FULL discovery only; reference force/AD/moving geometry remain."""
        if backend not in ("reference", "cuda_fp64_full"):
            raise ValueError("Unknown FULL native-wall search backend")
        if backend == self._full_search_backend:
            return
        if self._execution_captured:
            raise ValueError("Select FULL search before graph capture")
        if self.execution_backend != "reference" or self.refresh_policy != "full":
            raise ValueError("Independent FULL search requires reference forces/FULL refresh")
        if backend == "cuda_fp64_full":
            if self.positions.device.type != "cuda":
                raise ValueError("CUDA FULL search requires CUDA; retain explicit reference on CPU")
            from cardioforger.components.shell_wall_full_search import (
                execution_identity,
                prepare,
            )

            prepare(self.positions.device)
            self.reference_identity = {
                **self.reference_identity,
                "full_search_execution": execution_identity(),
            }
        else:
            self.reference_identity = {
                key: value
                for key, value in self.reference_identity.items()
                if key != "full_search_execution"
            }
        self._full_search_backend = backend

    def set_refresh_policy(self, policy):
        """Explicit static execution fork; FULL/default layout remains unchanged."""
        if policy == self.refresh_policy:
            return
        if policy != "static_certified" or self._selective_refresh is not None:
            raise ValueError("Refresh-policy changes require a new wall")
        if self._execution_captured:
            raise ValueError("Select refresh policy before graph capture")
        from cardioforger.components.shell_wall_refresh import (
            STATE_NAMES,
            StaticSelectiveRefresh,
        )

        self._selective_refresh = StaticSelectiveRefresh(self)
        self._state_names = type(self)._state_names + STATE_NAMES
        self.refresh_policy = policy
        self.reference_identity = {
            **self.reference_identity,
            "refresh_execution": self._selective_refresh.identity,
        }

    def invalidate_refresh_epoch(self):
        """Invalidate an opt-in cache for a new owner/query epoch, without recovery."""
        if self._selective_refresh is not None:
            self._selective_refresh.invalidate()

    def accumulate_world_path(self, query_increment, wall_increment=0):
        """Consume a conservative WORLD bound, including optional P1 control bounds."""
        if self._selective_refresh is None:
            self.path_bound.add_(query_increment)
            if isinstance(wall_increment, torch.Tensor) or wall_increment != 0:
                self.path_bound.add_(wall_increment)
        else:
            self._selective_refresh.accumulate(query_increment, wall_increment)

    def refresh_report(self):
        if self._selective_refresh is None:
            return dict(
                policy="full", full_queries=self.candidates.shape[0] * self.candidates.shape[1]
            )
        full, reused, ledger, ties = self.refresh_statistics.detach().cpu().tolist()
        return dict(
            policy=self.refresh_policy,
            full_queries=full,
            reused_queries=reused,
            ledger_full_queries=ledger,
            tie_full_queries=ties,
            inactive_only_reuse=False,
        )

    def set_execution_backend(self, backend):
        """Select execution only; static acceleration rejects moving prescribed walls."""
        if backend not in (
            "reference",
            "static_geometry",
            "static_closest",
            "static_closest_cached",
        ):
            raise ValueError("Unknown native wall execution backend")
        if self._full_search_backend != "reference" and backend != "reference":
            raise ValueError("Independent FULL search preserves the reference force backend")
        if self._selective_refresh is not None and backend != "static_closest_cached":
            raise ValueError("Selective refresh requires immutable cached geometry")
        if self._execution_captured:
            if backend == self.execution_backend:
                return
            raise ValueError("Wall execution changes require a new wall before graph capture")
        if backend == "reference":
            self._execution = None
        else:
            from cardioforger.components.shell_wall_execution import StaticWallExecution

            execution = StaticWallExecution(
                self,
                fused=backend in ("static_closest", "static_closest_cached"),
                cache_geometry=backend == "static_closest_cached",
            )
            self._execution = execution
        self.execution_backend = backend
        self.invalidate_refresh_epoch()

    def _geometry(self):
        return (
            self._execution.geometry if self._execution is not None else self._reference_geometry()
        )

    def _reference_geometry(self, *, setup=False):
        """Wall triangles and face/edge/vertex normals. ``setup``: a one-time (cached)
        evaluation, whose vertex-normal sum follows ``setup_index_add_``."""
        triangle = self.positions.to(self.dtype)[self.triangles]
        a, b, c = triangle.unbind(1)
        normal = torch.linalg.cross(b - a, c - a)
        normal = normal / normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        edge_normal = normal[self.edge_faces].sum(-2)
        edge_normal = edge_normal / edge_normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        vertex_normal = torch.zeros_like(self.positions, dtype=self.dtype)
        for corner in range(3):
            left = triangle[:, (corner + 1) % 3] - triangle[:, corner]
            right = triangle[:, (corner + 2) % 3] - triangle[:, corner]
            cosine = (left * right).sum(-1) / (left.norm(dim=-1) * right.norm(dim=-1)).clamp_min(
                1e-30
            )
            angle = cosine.clamp(-1, 1).acos()
            if setup:
                setup_index_add_(
                    vertex_normal, 0, self.triangles[:, corner], normal * angle[:, None]
                )
            else:
                vertex_normal.index_add_(0, self.triangles[:, corner], normal * angle[:, None])
        vertex_normal = vertex_normal / vertex_normal.norm(dim=-1, keepdim=True).clamp_min(1e-30)
        return triangle, normal, edge_normal, vertex_normal

    @torch.no_grad()
    def update_candidates(self, x):
        """Exact GPU closest-feature search, in bounded face chunks, outside capture."""
        if self._selective_refresh is not None:
            return self._selective_refresh.update(x)
        if self._execution is not None:
            self._execution.refresh()
        triangle = (
            self._execution._search_triangle
            if self.execution_backend == "static_closest_cached"
            else self.positions[self.triangles]
        )
        if self._full_search_backend == "cuda_fp64_full":
            from cardioforger.components.shell_wall_full_search import candidate_distances

            distance = candidate_distances(self, x)
        else:
            distance = (
                self._execution.candidate_distances(x)
                if self.execution_backend in ("static_closest", "static_closest_cached")
                and self.device.type == "cuda"
                else None
            )
        if distance is None:
            distances = []
            query = x.to(torch.float64)[:, :, None]
            for chunk in triangle.split(256):
                foot = _closest_on_triangles(query, chunk[None, None])
                distances.append((query - foot).norm(dim=-1))
            distance = torch.cat(distances, -1)
        k = self.candidates.shape[-1]
        value, ids = distance.topk(min(k + 1, len(triangle)), dim=-1, largest=False)
        self.candidates.copy_(ids[..., :k])
        scale = torch.maximum(x.abs().max(), self.positions.abs().max())
        # Nearest-face selection in the force dtype may differ from the double
        # search within coordinate roundoff. Remove that uncertainty from the
        # sufficient coverage margin rather than silently treating it as zero.
        roundoff = 8 * np.sqrt(3) * torch.finfo(self.dtype).eps * scale
        self.margin.copy_(
            torch.full_like(value[..., 0], float("inf"))
            if self.all_faces
            else (value[..., -1] - value[..., 0] - roundoff).clamp_min(0)
        )
        self.margin.masked_fill_(~self.active_nodes[None], float("inf"))
        self.start_distance.copy_((value[..., 0] - roundoff).clamp_min(0))
        self.start_inside.copy_(self._pairs(x.to(self.dtype))[0] > 0)
        self.path_bound.zero_()

    def exhausted(self):
        """(B, N) mask of the queries whose candidate certificate is spent: neither the nearest
        omitted face is farther than twice the path (``margin > 2 path``) nor is the query
        inactive. Dense search and the selective refresh policy (own bookkeeping) have none."""
        if self.all_faces or self._selective_refresh is not None:
            return torch.zeros_like(self.path_bound, dtype=torch.bool)
        return ~(self.margin > 2 * self.path_bound) & ~self._inactive() & self.active_nodes[None]

    @torch.no_grad()
    def rebuild_exhausted(self, x):
        """Neighbour-list rule: rebuild, at the positions ``x``, the candidates of every query
        whose certificate is spent, by the same exact search as ``update_candidates`` restricted
        to those queries, and reset their path. Queries within their margin are not touched
        (their candidates, margin and path stay bit for bit). After the call every nearest-face
        query at ``x`` equals the dense search. Returns the number of rebuilt queries."""
        rows = self.exhausted().nonzero()
        if not len(rows):
            return 0
        if self._execution is not None:
            self._execution.refresh()
        batch_ids, node_ids = rows[:, 0], rows[:, 1]
        triangle = (
            self._execution._search_triangle
            if self.execution_backend == "static_closest_cached"
            else self.positions[self.triangles]
        )
        query = x.to(torch.float64)[batch_ids, node_ids]
        distance = None
        if (
            self._full_search_backend != "cuda_fp64_full"
            and self.execution_backend in ("static_closest", "static_closest_cached")
            and self.device.type == "cuda"
        ):
            flat = (batch_ids * x.shape[1] + node_ids).contiguous()
            distance = self._execution.candidate_distances(x, query_ids=flat)
            distance = None if distance is None else distance[0]
        if distance is None:
            parts = []
            for chunk in triangle.split(256):
                foot = _closest_on_triangles(query[:, None], chunk[None])
                parts.append((query[:, None] - foot).norm(dim=-1))
            distance = torch.cat(parts, -1)
        k = self.candidates.shape[-1]
        value, ids = distance.topk(min(k + 1, len(triangle)), dim=-1, largest=False)
        scale = torch.maximum(x.abs().max(), self.positions.abs().max())
        roundoff = 8 * np.sqrt(3) * torch.finfo(self.dtype).eps * scale
        self.candidates[batch_ids, node_ids] = ids[..., :k]
        self.margin[batch_ids, node_ids] = (value[..., -1] - value[..., 0] - roundoff).clamp_min(0)
        self.start_distance[batch_ids, node_ids] = (value[..., 0] - roundoff).clamp_min(0)
        self.path_bound[batch_ids, node_ids] = 0
        # The sign of the closest-feature distance uses the new candidates of these rows.
        self.start_inside[batch_ids, node_ids] = (
            self._pairs(x.to(self.dtype))[0][batch_ids, node_ids] > 0
        )
        return len(rows)

    def _pairs(self, x, *, dense=False):
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            self._execution_captured = True
        if self._execution is not None and self.execution_backend in (
            "static_closest",
            "static_closest_cached",
        ):
            return self._execution.pairs(x, dense=dense)
        return self._reference_pairs(x, dense=dense)

    def _reference_pairs(self, x, *, dense=False):
        triangle, normal, edge_normal, vertex_normal = self._geometry()
        if dense:
            ids = torch.arange(len(triangle), device=self.device)[None, None].expand(
                *x.shape[:2], -1
            )
        else:
            ids = self.candidates
        selected = triangle[ids]
        query = x[:, :, None]
        foot = _closest_on_triangles(query, selected)
        nearest = (query - foot).square().sum(-1).argmin(-1)
        gather = nearest[..., None, None]
        closest = foot.gather(-2, gather.expand(*nearest.shape, 1, 3)).squeeze(-2)
        face_ids = ids.gather(-1, nearest[..., None]).squeeze(-1)
        face = triangle[face_ids]
        a, b, c = face.unbind(-2)
        ab, ac, ap = b - a, c - a, closest - a
        aa, bb, cc = ab.square().sum(-1), (ab * ac).sum(-1), ac.square().sum(-1)
        ar, cr = (ap * ab).sum(-1), (ap * ac).sum(-1)
        denominator = (aa * cc - bb.square()).clamp_min(1e-30)
        u, v = (ar * cc - cr * bb) / denominator, (cr * aa - ar * bb) / denominator
        weights = torch.stack((1 - u - v, u, v), -1)
        feature_normal = normal[face_ids]
        for opposite in range(3):
            feature_normal = torch.where(
                (weights[..., opposite] <= 1e-5)[..., None],
                edge_normal[face_ids, opposite],
                feature_normal,
            )
        vertex = weights.argmax(-1)
        vertex_ids = self.triangles[face_ids].gather(-1, vertex[..., None]).squeeze(-1)
        feature_normal = torch.where(
            (weights.max(-1).values >= 1 - 1e-5)[..., None],
            vertex_normal[vertex_ids],
            feature_normal,
        )
        delta = x - closest
        projection = (delta * feature_normal).sum(-1)
        distance = delta.norm(dim=-1)
        sign = torch.where(projection >= 0, 1.0, -1.0)
        # Exact closest-feature signed distance away from the wall. At exactly
        # zero distance the normal-plane branch supplies a nonzero gradient;
        # norm(0) alone would incorrectly exert no penalty force on the wall.
        signed = torch.where(distance > 0, sign * distance, projection)
        normal = torch.where(
            (distance > 0)[..., None],
            sign[..., None] * delta / distance[..., None].clamp_min(1e-30),
            feature_normal,
        )
        return signed, normal, face_ids, weights

    def energy(self, x, nodal_area, vertex_thickness, fixed, stiffness, *, dense=False):
        signed, _, _, _ = self._pairs(x, dense=dense)
        penetration = (0.5 * vertex_thickness[None] - signed).clamp_min(0)
        # A far inactive query need not retain its nearest facet. Do not let an
        # unrelated cached facet's oriented sign manufacture a force there.
        penetration = torch.where(self._inactive(), torch.zeros_like(penetration), penetration)
        return 0.5 * stiffness * (nodal_area[None] * penetration.square() * ~fixed[None]).sum()

    def damp(self, x, v, vertex_thickness, fixed, rate, dt):
        """Normal relative-velocity relaxation against the prescribed wall."""
        signed, normal, ids, weights = self._pairs(x.to(self.dtype))
        active = (signed < 0.5 * vertex_thickness[None]) & ~fixed[None] & ~self._inactive()
        wall_velocity = (self.velocities[self.triangles[ids]] * weights.to(v.dtype)[..., None]).sum(
            -2
        )
        normal = normal.to(v.dtype)
        relative = ((v - wall_velocity) * normal).sum(-1, keepdim=True) * normal
        theta = 1 - np.exp(-rate * dt)
        return v - theta * torch.where(active[..., None], relative, torch.zeros_like(relative))

    def accumulate_motion(self, old_x, new_x, dt):
        """Accumulate this query owner's path without advancing shared geometry."""
        increment = (new_x - old_x).norm(dim=-1).detach()
        if self._selective_refresh is None:
            self.path_bound.add_(increment)
        else:
            self.accumulate_world_path(increment)
        if self.execution_backend != "static_closest_cached":
            self.path_bound.add_(
                dt * self.velocities.index_select(0, self.wall_vertex_ids).norm(dim=-1).max()
            )

    def advance_geometry(self, dt):
        """Advance one explicit geometry owner, preserving older signed zeros."""
        if self.execution_backend == "static_closest_cached":
            if not self._execution.zero_advance_is_noop:
                self.positions.add_(dt * self.velocities)
            return
        self.positions.add_(dt * self.velocities)

    def advance(self, old_x, new_x, dt):
        """Older composite: original query/wall path order, then geometry once."""
        self.accumulate_motion(old_x, new_x, dt)
        self.advance_geometry(dt)

    def candidate_coverage(self):
        """Sufficient contact correctness certificate over the entire replay.

        Each point-to-moving-triangle distance is 1-Lipschitz in the sum of
        query and maximum wall-vertex path lengths P. Hence a nearest/omitted
        margin >2P preserves inclusion. Independently, an initially inside point
        with global physical-wall distance > half thickness +P cannot touch the
        wall, so every candidate contact force remains exactly zero. Coordinate
        roundoff has already been subtracted from both search distances.
        """
        if self._selective_refresh is not None:
            return self._selective_refresh.coverage()
        nearest_preserved = self.margin > 2 * self.path_bound
        return (nearest_preserved | self._inactive()).all()

    def _inactive(self):
        return self.start_inside & (
            self.start_distance > self.half_thickness[None] + self.path_bound
        )

    def state_dict(self):
        return {name: getattr(self, name).clone() for name in self._state_names}

    def load_state_dict(self, state):
        names = self._state_names
        if set(state) != set(names):
            raise ValueError("Incompatible wall state fields")
        staged = {}
        for name in names:
            target = getattr(self, name)
            raw = torch.as_tensor(state[name], device=self.device)
            if name == "start_inside" and raw.dtype != torch.bool:
                raise ValueError("Wall inside state must be boolean")
            if name == "candidates" and raw.dtype not in (torch.int32, torch.int64):
                raise ValueError("Wall candidate state must contain integer indices")
            if self._selective_refresh is not None:
                if (
                    name
                    in ("search_inside", "search_mask", "refresh_reused", "search_path_invalid")
                    and raw.dtype != torch.bool
                ):
                    raise ValueError("Selective mask state must be boolean")
                if name in (
                    "search_epoch",
                    "search_row_epoch",
                    "refresh_statistics",
                ) and raw.dtype not in (torch.int32, torch.int64):
                    raise ValueError("Selective epoch/statistics state must be integer")
            value = torch.as_tensor(state[name], device=self.device, dtype=target.dtype)
            if value.shape != target.shape:
                raise ValueError("Incompatible wall state shape")
            staged[name] = value.detach().clone()
        # Infinity is the exact all-faces coverage margin, not physical data.
        finite = all(
            bool(torch.isfinite(staged[name].to(self.dtype)).all())
            for name in ("positions", "velocities", "path_bound", "start_distance")
        )
        if (
            not finite
            or bool((staged["candidates"] < 0).any())
            or bool((staged["candidates"] >= len(self.triangles)).any())
        ):
            raise ValueError("Invalid wall state values")
        if (
            bool(torch.isnan(staged["margin"]).any())
            or bool((staged["margin"] < 0).any())
            or (
                not self.all_faces
                and bool(torch.isinf(staged["margin"][:, self.active_nodes]).any())
            )
            or bool((staged["path_bound"] < 0).any())
            or bool((staged["start_distance"] < 0).any())
        ):
            raise ValueError("Invalid wall coverage margin")
        if self._execution is not None and bool((staged["velocities"] != 0).any()):
            raise ValueError("Static wall execution requires zero prescribed wall velocity")
        if self._execution is not None:
            self._execution.validate_restore(staged)
        if self._selective_refresh is not None:
            self._selective_refresh.validate_state(staged)
        for name, value in staged.items():
            getattr(self, name).copy_(value)
        if self._execution is not None:
            self._execution.refresh()

    def set_motion(self, positions, velocities):
        state = self.state_dict()
        state["positions"], state["velocities"] = positions, velocities
        self.load_state_dict(state)
        # A changed wall invalidates the old bounded search certificate. Replay
        # refreshes it from the current leaflet state before using the graph.
        if not self.all_faces:
            self.margin.zero_()
        self.path_bound.zero_()
        self.invalidate_refresh_epoch()
