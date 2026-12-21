"""Opt-in positive P1 quadrature of the unchanged native-wall potential.

Only conservative spatial sampling changes. Material reference area, the nodal
P1 thickness field and penalty stiffness remain unchanged. Existing nodal wall
normal damping is separate. Fully kinematic queries have an explicit ledger;
mixed queries affect free degrees of freedom and report fixed reactions.
"""

import hashlib
import json

import numpy as np
import torch

POLICY = "native-wall-positive-p1-potential-v1"
RULE_BARYCENTRIC = np.array(
    [
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0.5, 0.5, 0],
        [0, 0.5, 0.5],
        [0.5, 0, 0.5],
        [1 / 3, 1 / 3, 1 / 3],
    ],
    dtype=np.float64,
)
RULE_WEIGHTS = np.array([1 / 24] * 3 + [1 / 6] * 3 + [3 / 8], dtype=np.float64)
RULE_BARYCENTRIC.setflags(write=False)
RULE_WEIGHTS.setflags(write=False)


class P1WallQuadrature:
    """Unique geometric queries, retaining every per-face nonlinear incidence."""

    def __init__(self, reference_vertices, triangles, vertex_thickness, fixed, *, device="cpu"):
        x, tri = np.asarray(reference_vertices, float), np.asarray(triangles)
        h, fixed = np.asarray(vertex_thickness, float), np.asarray(fixed)
        if x.ndim != 2 or x.shape[1] != 3 or not np.isfinite(x).all():
            raise ValueError("Finite reference vertices (N,3) required")
        if tri.ndim != 2 or tri.shape[1] != 3 or tri.dtype.kind not in "iu" or not len(tri):
            raise ValueError("Nonempty integer triangle topology required")
        if tri.min() < 0 or tri.max() >= len(x) or len(np.unique(tri)) != len(x):
            raise ValueError("Every control vertex must belong to valid triangle topology")
        if h.shape != (len(x),) or not np.isfinite(h).all() or (h <= 0).any():
            raise ValueError("One positive finite nodal physical thickness required")
        if fixed.shape != (len(x),) or fixed.dtype != np.bool_:
            raise ValueError("One boolean fixed prescription per control vertex required")
        corners = x[tri]
        area = 0.5 * np.linalg.norm(
            np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]), axis=1
        )
        if (area <= 0).any():
            raise ValueError("Positive reference triangle material areas required")
        triangle_edges = tri[:, [[0, 1], [1, 2], [2, 0]]]
        edges, inverse = np.unique(
            np.sort(triangle_edges.reshape(-1, 2), axis=1), axis=0, return_inverse=True
        )
        n, e, t = len(x), len(edges), len(tri)
        query_corners = np.concatenate(
            (
                np.repeat(np.arange(n)[:, None], 3, axis=1),
                np.column_stack((edges, edges[:, 1])),
                tri,
            ),
            axis=0,
        )
        query_weights = np.concatenate(
            (np.tile([1.0, 0, 0], (n, 1)), np.tile([0.5, 0.5, 0], (e, 1)), np.full((t, 3), 1 / 3)),
            axis=0,
        )
        incidence_ids = np.column_stack((tri, n + inverse.reshape(t, 3), n + e + np.arange(t)))
        incidence_half_h = 0.5 * (h[tri] @ RULE_BARYCENTRIC.T)
        query_half_h = np.zeros(n + e + t)
        np.maximum.at(query_half_h, incidence_ids.ravel(), incidence_half_h.ravel())
        query_free = ((~fixed[query_corners]) & (query_weights > 0)).any(1)
        self.device = torch.device(device)
        self.node_count, self.query_count = n, n + e + t
        self.corners = torch.tensor(query_corners, device=device, dtype=torch.long)
        self.weights = torch.tensor(query_weights, device=device, dtype=torch.float64)
        self.incidence_ids = torch.tensor(incidence_ids, device=device, dtype=torch.long)
        self.incidence_area = torch.tensor(area[:, None] * RULE_WEIGHTS, device=device)
        self.incidence_half_thickness = torch.tensor(incidence_half_h, device=device)
        self.query_half_thickness = torch.tensor(query_half_h, device=device)
        self.query_free = torch.tensor(query_free, device=device)
        self.incidence_free = self.query_free[self.incidence_ids]
        self.fixed = torch.tensor(fixed, device=device)
        self.reference_area = torch.tensor(area, device=device)
        digest = hashlib.sha256()
        for value in (x.astype("<f8"), tri.astype("<i8"), h.astype("<f8"), fixed):
            digest.update(str((value.dtype.str, value.shape)).encode())
            digest.update(value.tobytes())
        self.reference_identity = {
            "policy": POLICY,
            "source_sha256": digest.hexdigest(),
            "queries": self.query_count,
            "rule_weights": RULE_WEIGHTS.tolist(),
            "rule_barycentric": RULE_BARYCENTRIC.tolist(),
            "thickness": "P1 interpolation of the original nodal physical thickness field",
            "support_partition": "Only queries with a free control DOF enter dynamic energy; "
            "all-fixed queries retain separate kinematic energy/reaction bookkeeping",
        }
        self.identity = hashlib.sha256(
            json.dumps(self.reference_identity, sort_keys=True).encode()
        ).hexdigest()

    @classmethod
    def from_shell(cls, shell):
        return cls(
            shell.mesh.vertices,
            shell.mesh.triangles,
            shell.vertex_thickness.detach().cpu().numpy(),
            shell.fixed.detach().cpu().numpy(),
            device=shell.device,
        )

    def interpolate(self, control):
        """Exact P1 interpolation for batched vector or scalar control fields."""
        if control.shape[-2] != self.node_count or control.device != self.device:
            raise ValueError("P1 control field dimensions/device differ")
        gathered = control.index_select(-2, self.corners.flatten()).reshape(
            *control.shape[:-2], self.query_count, 3, control.shape[-1]
        )
        return (gathered * self.weights.to(control.dtype)[..., None]).sum(-2)

    def transpose(self, query_gradient):
        """Transpose P1 scatter; includes reactions on prescribed control nodes."""
        if query_gradient.shape[-2] != self.query_count or query_gradient.device != self.device:
            raise ValueError("P1 query gradient dimensions/device differ")
        result = query_gradient.new_zeros(
            *query_gradient.shape[:-2], self.node_count, query_gradient.shape[-1]
        )
        contribution = (
            query_gradient[..., :, None, :] * self.weights.to(query_gradient.dtype)[..., None]
        )
        return result.index_add_(
            -2,
            self.corners.flatten(),
            contribution.reshape(*query_gradient.shape[:-2], -1, query_gradient.shape[-1]),
        )


class _P1WorldPotentialLaw:
    """Shared per-incidence WORLD arithmetic; no placement or motion policy."""

    def _query_components(self, world_query, stiffness):
        q = self.quadrature
        if world_query.dtype != self.wall.dtype or world_query.device != self.wall.device:
            raise ValueError("P1 potential energy requires the explicit wall force dtype/device")
        signed = self.wall._pairs(world_query)[0]
        incidence = signed[:, q.incidence_ids]
        raw = q.incidence_half_thickness.to(incidence.dtype)[None] - incidence
        penetration = raw.clamp_min(0)
        inactive = self.wall._inactive()[:, q.incidence_ids]
        penetration = torch.where(inactive, 0, penetration)
        values = 0.5 * stiffness * q.incidence_area.to(incidence.dtype)[None] * penetration.square()
        return (
            torch.where(q.incidence_free[None], values, 0).sum(),
            torch.where(q.incidence_free[None], 0, values).sum(),
        )

    def world_energy_components(self, world_control, stiffness):
        """The same constitutive core on actual WORLD control vertices.

        No map, inertia, rest geometry or prescribed-motion policy is selected
        here. Reference wall geometry permits AD of prescribed wall positions;
        cached static distance execution provides query VJPs only.
        """
        if world_control.shape[-2:] != (self.quadrature.node_count, 3):
            raise ValueError("WORLD P1 potential needs one3D position per control vertex")
        return self._query_components(self.quadrature.interpolate(world_control), stiffness)

    def world_energy(self, world_control, stiffness, *, include_kinematic=False):
        free, support = self.world_energy_components(world_control, stiffness)
        return free + support if include_kinematic else free

    def world_gradients(self, world_control, stiffness, *, include_kinematic=False):
        """Return WORLD-control and query gradients, with no coordinate pullback."""
        return self._world_component_gradients(
            world_control, stiffness, "total" if include_kinematic else "dynamic"
        )

    def world_kinematic_gradients(self, world_control, stiffness):
        return self._world_component_gradients(world_control, stiffness, "kinematic")

    def _world_component_gradients(self, world_control, stiffness, component):
        with torch.enable_grad():
            query = (
                self.quadrature.interpolate(world_control.detach()).detach().requires_grad_(True)
            )
            free, support = self._query_components(query, stiffness)
            energy = {"dynamic": free, "kinematic": support, "total": free + support}[component]
            gradient_query = torch.autograd.grad(energy, query)[0]
        gradient_world = self.quadrature.transpose(gradient_query)
        return gradient_world, gradient_query


class FrozenP1WallPotential(_P1WorldPotentialLaw):
    """Static WORLD wall evaluated on the material sheet, with exact pullback."""

    def __init__(self, quadrature, wall, matrix, offsets, *, registration_identity):
        self.quadrature, self.wall = quadrature, wall
        self.matrix = torch.as_tensor(
            np.array(matrix, copy=True), device=wall.device, dtype=torch.float64
        )
        self.offsets = torch.as_tensor(
            np.array(offsets, copy=True), device=wall.device, dtype=torch.float64
        )
        if self.matrix.shape != (3, 3) or self.offsets.shape != (quadrature.node_count, 3):
            raise ValueError("P1 wall requires G(3,3) and per-control-vertex offsets")
        if not torch.isfinite(self.matrix).all() or not torch.isfinite(self.offsets).all():
            raise ValueError("Finite P1 frozen registration required")
        if torch.linalg.det(self.matrix) <= 0 or not registration_identity:
            raise ValueError("Orientation-preserving registration with provenance required")
        if wall.candidates.shape[1] != quadrature.query_count or wall.device != quadrature.device:
            raise ValueError("WORLD wall needs one candidate cache per unique P1 query")
        if bool((wall.velocities != 0).any()):
            raise ValueError("P1 prototype supports one stationary world phase only")
        wall.active_nodes.copy_(quadrature.query_free)
        # Cache inactivity needs an upper bound for every nonlinear incidence,
        # not an averaged reach or a rounded-down physical thickness. This only
        # bounds search coverage; the energy below uses each actual P1 value.
        bound = quadrature.query_half_thickness.to(wall.half_thickness.dtype)
        bound = torch.where(
            bound.double() < quadrature.query_half_thickness,
            torch.nextafter(bound, torch.full_like(bound, float("inf"))),
            bound,
        )
        wall.half_thickness.copy_(bound)
        self.reference_identity = {
            "policy": POLICY,
            "quadrature": quadrature.reference_identity,
            "registration": registration_identity,
            "wall": wall.reference_identity,
            "damping": "Unchanged separate nodal wall-normal damping; no P1 damping redesign",
            "pressure_internal_material": "Unchanged",
            "fixed_reactions": "Mixed-query gradients include fixed control reactions. "
            "All-fixed query energies/reactions are separate kinematic bookkeeping; "
            "their moving-support work remains unqualified.",
        }

    def world_control(self, local):
        return local @ self.matrix.to(local.dtype) + self.offsets.to(local.dtype)

    def world(self, local):
        return self.quadrature.interpolate(self.world_control(local))

    def update_candidates(self, local):
        self.wall.update_candidates(self.world(local))

    def advance(self, old_local, new_local, dt):
        self.wall.advance(self.world(old_local), self.world(new_local), dt)

    def energy_components(self, local, stiffness):
        """Return (free-dependent energy, all-fixed kinematic energy)."""
        return self.world_energy_components(self.world_control(local), stiffness)

    def energy(self, local, stiffness, *, include_kinematic=False):
        free, support = self.energy_components(local, stiffness)
        return free + support if include_kinematic else free

    def gradients(self, local, stiffness, *, include_kinematic=False):
        """Local-control, world-control and query energy gradients, respectively.

        The transpose scatter precedes G.T. Fixed components are not discarded:
        the dynamics constraint holds them; offline callers report reactions.
        """
        return self._component_gradients(
            local, stiffness, "total" if include_kinematic else "dynamic"
        )

    def kinematic_gradients(self, local, stiffness):
        """Direct support-only ledger gradient, avoiding subtraction of reductions."""
        return self._component_gradients(local, stiffness, "kinematic")

    def _component_gradients(self, local, stiffness, component):
        gradient_world, gradient_query = self._world_component_gradients(
            self.world_control(local.detach()), stiffness, component
        )
        return (
            gradient_world @ self.matrix.to(gradient_world.dtype).T,
            gradient_world,
            gradient_query,
        )
