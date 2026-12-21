"""Explicit reference-only P1 potential for physical WORLD shell coordinates.

One native wall owns prescribed geometry. This potential owns only its distinct
query histories; it never advances geometry or applies a placement transform.
"""

import copy

import torch

from cardioforger.components.p1_wall_potential import (
    POLICY,
    P1WallQuadrature,
    _P1WorldPotentialLaw,
)


class WorldP1WallPotential(_P1WorldPotentialLaw):
    POLICY = "native-wall-positive-p1-world-motion-reference-v1"

    def __init__(self, quadrature, wall, *, geometry_owner, source_identity):
        if wall is geometry_owner or not source_identity:
            raise ValueError("Separate P1 query owner and authenticated source identity required")
        for owner in (wall, geometry_owner):
            if owner.execution_backend != "reference" or owner.refresh_policy != "full":
                raise ValueError("Moving WORLD P1 requires reference/FULL wall execution")
        if (
            wall.device != quadrature.device
            or wall.device != geometry_owner.device
            or wall.dtype != geometry_owner.dtype
            or geometry_owner.candidates.shape[1] != quadrature.node_count
            or wall.candidates.shape[1] != quadrature.query_count
            or wall.candidates.shape[0] != geometry_owner.candidates.shape[0]
        ):
            raise ValueError("P1 query cache dimensions/device/dtype differ")
        if (
            wall.reference_identity != geometry_owner.reference_identity
            or not torch.equal(wall.positions, geometry_owner.positions)
            or not torch.equal(wall.triangles, geometry_owner.triangles)
        ):
            raise ValueError("P1 and nodal owners must describe the same native geometry")
        self.quadrature, self.wall, self.geometry_owner = quadrature, wall, geometry_owner
        # Bind once, before capture. The coordinator writes these buffers in place.
        wall.positions, wall.velocities = geometry_owner.positions, geometry_owner.velocities
        self._geometry_buffers = (wall.positions, wall.velocities)
        # Ledger geometry is used too: certify all queries, not only free dynamics.
        wall.active_nodes.fill_(True)
        bound = quadrature.query_half_thickness.to(wall.half_thickness.dtype)
        bound = torch.where(
            bound.double() < quadrature.query_half_thickness,
            torch.nextafter(bound, torch.full_like(bound, float("inf"))),
            bound,
        )
        wall.half_thickness.copy_(bound)
        self.reference_identity = {
            "policy": self.POLICY,
            "physical_law": POLICY,
            "quadrature": copy.deepcopy(quadrature.reference_identity),
            "source": copy.deepcopy(source_identity),
            "wall": copy.deepcopy(wall.reference_identity),
            "coordinates": "Physical WORLD controls; no G or offset mapping",
            "geometry": "One explicit native owner; P1 query history never advances geometry",
            "coverage": "All queries, including all-fixed kinematic ledger",
            "damping": "Original separate nodal normal damping",
            "work": "No implicit work ledger; optional actual-gradient/projection diagnostics",
        }

        self._constants = tuple(
            (name, value, value._version)
            for name, value in vars(quadrature).items()
            if isinstance(value, torch.Tensor)
        )

    def bind_shell(self, shell):
        if (
            self.geometry_owner is not shell.native_wall
            or self.quadrature.identity != P1WallQuadrature.from_shell(shell).identity
            or self.wall.candidates.shape[0] != shell.batch
        ):
            raise ValueError("WORLD P1 potential differs from shell/geometry/material identity")
        self.validate()

    def validate(self):
        if any(
            getattr(self.quadrature, n) is not v or v._version != version
            for n, v, version in self._constants
        ):
            raise ValueError("WORLD P1 material/quadrature inputs changed")
        if any(
            owner.execution_backend != "reference" or owner.refresh_policy != "full"
            for owner in (self.wall, self.geometry_owner)
        ):
            raise ValueError("Moving WORLD potential excludes cached/selective execution")
        for name, pinned in zip(("positions", "velocities"), self._geometry_buffers, strict=True):
            if (
                getattr(self.wall, name) is not pinned
                or getattr(self.geometry_owner, name) is not pinned
            ):
                raise ValueError("Shared WORLD geometry owner/buffer changed")

    def energy_components(self, world_control, stiffness):
        return self.world_energy_components(world_control, stiffness)

    def energy(self, world_control, stiffness, *, include_kinematic=False):
        return self.world_energy(world_control, stiffness, include_kinematic=include_kinematic)

    def update_candidates(self, world_control):
        self.validate()
        self.wall.update_candidates(self.quadrature.interpolate(world_control))

    def accumulate_motion(self, old_world, new_world, dt):
        """Both actual query and prescribed-wall paths; geometry advances elsewhere."""
        self.wall.accumulate_motion(
            self.quadrature.interpolate(old_world), self.quadrature.interpolate(new_world), dt
        )

    def query_state_dict(self):
        return {
            name: getattr(self.wall, name).clone()
            for name in self.wall._state_names
            if name not in ("positions", "velocities")
        }

    def load_query_state_dict(self, state):
        expected = set(self.wall._state_names) - {"positions", "velocities"}
        if set(state) != expected:
            raise ValueError("Incompatible P1 query-history fields")
        self.wall.load_state_dict(
            {
                **state,
                "positions": self.geometry_owner.positions,
                "velocities": self.geometry_owner.velocities,
            }
        )
