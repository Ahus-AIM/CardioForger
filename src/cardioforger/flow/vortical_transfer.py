"""Physical MAC interpolation and adjoint mixed boundary trace constraints.

CBS4/3 uses a cubic B-spline along each velocity component and quadratic
B-splines transversely. Its continuous divergence equals the native MAC
divergence interpolated with cell-centered quadratic tensor B-splines. This
property establishes incompressibility of interpolation, not impermeability of
an independently specified anatomical surface.
"""

import math

import torch

from cardioforger.diagnostics.gpu_profile import annotate
from cardioforger.flow import vortical_kernels as kernels


class _NormalBlock:
    """Fused cached normal-block preconditioner; ``tensors`` are its replaceable inputs."""

    def __init__(self, transfer, length_squared, eigenvalue, diagonal, regularization):
        self.transfer = transfer
        self.regularization = regularization
        self.length_squared = length_squared.reshape(-1).contiguous()
        self.eigenvalue = eigenvalue.reshape(-1).contiguous()
        self.diagonal = diagonal.contiguous()

    @property
    def tensors(self):
        return (self.length_squared, self.eigenvalue, self.diagonal)

    def __call__(self, residual):
        transfer = self.transfer
        return kernels.normal_block(
            residual,
            transfer.normal,
            self.length_squared,
            self.eigenvalue,
            transfer.normal_only,
            self.diagonal,
            self.regularization,
        )


class CompositeBSplineTransfer:
    """36-point physical MAC interpolation and its exact algebraic adjoint."""

    def __init__(self, solver, position, *, periodic_axes=()):
        # Anatomical replay keeps the original interior margins. Explicit periodic
        # component fixtures may cross named box seams; the existing CBS indices
        # and their adjoint spread already wrap on every axis below.
        periodic_axes = tuple(periodic_axes)
        if len(set(periodic_axes)) != len(periodic_axes) or any(
            type(axis) is not int or axis not in (0, 1, 2) for axis in periodic_axes
        ):
            raise ValueError("Periodic marker axes must be distinct integers in0..2")
        self.profile_ranges = getattr(solver, "profile_ranges", False)
        self.shape = solver.shape
        self.count = math.prod(self.shape)
        self.position = torch.as_tensor(position, device=solver.device, dtype=solver.dtype)
        if self.position.ndim != 2 or self.position.shape[1] != 3:
            raise ValueError("Boundary positions must have shape (markers, 3)")
        margin_invalid = None
        if periodic_axes:
            coordinate = (self.position - solver.origin_m) / solver.spacing_m
            checked = [axis for axis in range(3) if axis not in periodic_axes]
            margin_invalid = bool(
                (
                    (coordinate[:, checked] < 2)
                    | (coordinate[:, checked] > coordinate.new_tensor(self.shape)[checked] - 2)
                ).any()
            )
        self.fused = getattr(solver, "fused_kernels", False)
        # Fused non-periodic tables are in cell-sorted marker order for memory locality (the
        # per-marker arithmetic and the external marker order are unchanged) and spread through
        # shared memory; a TraceTransfer over them fuses its trace projection into the spread
        # and interpolation kernels (``trace_fusion``). Periodic fixtures keep unsorted tables.
        self.cbs_order = self.cbs_keys = None
        self.trace_fusion = False
        self.spacing_f32 = getattr(solver, "spacing_f32", None)
        if self.fused:
            if not periodic_axes:
                self.cbs_keys, self.cbs_order = kernels.cbs_sort(
                    self.position, solver.origin_f32, solver.spacing_f32, self.shape
                )
            self.cbs_weights, self.cbs_bases, self.diagonal, flags = kernels.cbs_setup(
                self.position, solver.origin_f32, solver.spacing_f32, self.shape, self.cbs_order
            )
            self.trace_fusion = self.cbs_order is not None
            pending = getattr(solver, "_pending_marker_flags", None)
            if pending is not None and not periodic_axes:
                # Deferred check (solver.deferred_marker_checks): OR on the device, read once
                # per advance interval. Bases wrap periodically, so no access is out of range.
                pending.bitwise_or_(flags)
                return
            flags = int(flags)
            if flags & 1:
                raise ValueError("Marker positions must be finite")
            if (flags & 2) if margin_invalid is None else margin_invalid:
                raise ValueError("CBS markers need a two-cell margin inside the periodic box")
            return
        if not bool(torch.isfinite(self.position).all()):
            raise ValueError("Marker positions must be finite")
        coordinate = (self.position - solver.origin_m) / solver.spacing_m
        if (
            bool(((coordinate < 2) | (coordinate > coordinate.new_tensor(self.shape) - 2)).any())
            if margin_invalid is None
            else margin_invalid
        ):
            raise ValueError("CBS markers need a two-cell margin inside the periodic box")
        indices, weights = [], []
        for component in range(3):
            offset = coordinate.new_full((3,), 0.5)
            offset[component] = 0
            point = coordinate - offset
            lower = torch.floor(point + 0.5).long()
            lower[:, component] = torch.floor(point[:, component]).long()
            extents = [range(-1, 3) if axis == component else range(-1, 2) for axis in range(3)]
            corner = torch.tensor(
                [[i, j, k] for i in extents[0] for j in extents[1] for k in extents[2]],
                device=solver.device,
                dtype=torch.long,
            )
            raw = lower[:, None] + corner
            distance = (point[:, None] - raw).abs()
            cubic = torch.where(
                distance < 1,
                2 / 3 - distance.square() + 0.5 * distance.pow(3),
                torch.where(distance < 2, (2 - distance).pow(3) / 6, 0),
            )
            quadratic = torch.where(
                distance < 0.5,
                0.75 - distance.square(),
                torch.where(distance < 1.5, 0.5 * (1.5 - distance).square(), 0),
            )
            quadratic[..., component] = cubic[..., component]
            index = raw % raw.new_tensor(self.shape)
            indices.append(
                (index[..., 0] * self.shape[1] + index[..., 1]) * self.shape[2] + index[..., 2]
            )
            weights.append(quadratic.prod(-1))
        self.index, self.weight = torch.stack(indices), torch.stack(weights)
        self.diagonal = self.weight.square().sum(-1).T

    @property
    def tensors(self):
        """Tensors a fused operator reads; a captured graph refreshes them in place."""
        if self.cbs_order is not None:
            return (self.cbs_weights, self.cbs_bases, self.cbs_order, self.cbs_keys)
        return (self.cbs_weights, self.cbs_bases)

    def spread_trace(self, value, normal, normal_only, weights):
        """spread(trace_project(value)) with the projection fused (sorted tables only)."""
        return kernels.cbs_spread_sorted(
            value,
            self.cbs_weights,
            self.cbs_bases,
            self.cbs_order,
            self.cbs_keys,
            self.count,
            self.shape,
            trace=(normal, normal_only, weights),
        )

    def interpolate_trace(
        self, grid, normal, normal_only, weights, *, phi=None, add=None, scale=0.0
    ):
        """trace_project(interpolate(grid or grid - G phi)) [+ scale * add] in one kernel."""
        return kernels.cbs_interpolate_trace(
            grid,
            self.cbs_weights,
            self.cbs_bases,
            self.cbs_order,
            self.shape,
            self.spacing_f32,
            normal,
            normal_only,
            weights,
            phi=phi,
            add=add,
            scale=scale,
        )

    @annotate("fluid.boundary.interpolate")
    def interpolate(self, value):
        if self.fused:
            return kernels.cbs_interpolate(
                value, self.cbs_weights, self.cbs_bases, self.count, self.shape, self.cbs_order
            )
        flat = value.reshape(3, -1)
        return (
            (torch.gather(flat, 1, self.index.reshape(3, -1)).reshape_as(self.weight) * self.weight)
            .sum(-1)
            .T
        )

    @annotate("fluid.boundary.spread")
    def spread(self, value):
        if self.fused and self.cbs_order is not None:
            return kernels.cbs_spread_sorted(
                value,
                self.cbs_weights,
                self.cbs_bases,
                self.cbs_order,
                self.cbs_keys,
                self.count,
                self.shape,
            )
        if self.fused:
            return kernels.cbs_spread(
                value, self.cbs_weights, self.cbs_bases, self.count, self.shape
            )
        flat = value.new_zeros((3, self.count))
        contribution = value.T[..., None] * self.weight
        flat.scatter_add_(1, self.index.reshape(3, -1), contribution.reshape(3, -1))
        return flat.reshape(3, *self.shape)


class TraceTransfer:
    """H=W R J, H^T=J^T R W for full-vector and normal-only rows.

    R is identity on full-vector rows and n n^T on normal-only rows. Three
    storage components per normal row retain the existing Krylov interface;
    the two tangent directions have zero RHS and transfer, with positive
    regularization making the complete linear system SPD. Targets supplied by
    callers remain raw physical velocities; weighting/projection happen here.

    ``defer``: keep the value checks as the device tensor ``pending_checks``; the caller reads
    them with its first host read and passes the values to ``raise_checks``.
    """

    def __init__(self, physical, *, normal=None, normal_only=None, weights=None, defer=False):
        self.physical = physical
        self.pending_checks = None
        self.fused = getattr(physical, "fused", False)
        self.trace_fusion = self.fused and getattr(physical, "trace_fusion", False)
        reference = physical.position
        count = len(reference)
        self.normal_only = (
            torch.zeros(count, device=reference.device, dtype=torch.bool)
            if normal_only is None
            else torch.as_tensor(normal_only, device=reference.device)
        )
        if self.normal_only.shape != (count,) or self.normal_only.dtype != torch.bool:
            raise ValueError("normal_only must be a Boolean vector with one entry per marker")
        self.normal = (
            torch.zeros_like(reference)
            if normal is None
            else torch.as_tensor(normal, device=reference.device, dtype=reference.dtype)
        )
        if self.normal.shape != reference.shape:
            raise ValueError("Boundary normals must be finite with shape (markers,3)")
        self.weights = (
            reference.new_ones(count)
            if weights is None
            else torch.as_tensor(weights, device=reference.device, dtype=reference.dtype)
        )
        if self.weights.shape != (count,):
            raise ValueError("Constraint weights must be finite and positive, one per marker")
        # One host synchronization for all value checks.
        unit_rows = self.normal_only & ~((self.normal.norm(dim=1) - 1).abs() < 1e-4)
        checks = torch.stack(
            [
                torch.isfinite(self.normal).all(),
                ~unit_rows.any(),
                (torch.isfinite(self.weights) & (self.weights > 0)).all(),
            ]
        )
        if defer:
            self.pending_checks = checks
        else:
            self.raise_checks(checks.tolist())
        diagonal = physical.diagonal
        projected_diagonal = (
            self.normal.square() * (diagonal * self.normal.square()).sum(-1)[:, None]
        )
        self.diagonal_proxy = self.weights[:, None].square() * torch.where(
            self.normal_only[:, None], projected_diagonal, diagonal
        )

    @staticmethod
    def raise_checks(values):
        """Raise for failed value checks (host values of ``pending_checks``)."""
        normals_finite, units_ok, weights_ok = values
        if not normals_finite:
            raise ValueError("Boundary normals must be finite with shape (markers,3)")
        if not units_ok:
            raise ValueError("Normal-only trace rows require unit normals")
        if not weights_ok:
            raise ValueError("Constraint weights must be finite and positive, one per marker")

    @property
    def tensors(self):
        """Tensors a fused operator reads; a captured graph refreshes them in place."""
        return (*self.physical.tensors, self.normal, self.normal_only, self.weights)

    def project(self, value):
        normal = self.normal * (value * self.normal).sum(-1)[:, None]
        return torch.where(self.normal_only[:, None], normal, value)

    def target(self, physical_target):
        if self.fused:
            return kernels.trace_project(
                physical_target, self.normal, self.normal_only, self.weights
            )
        return self.weights[:, None] * self.project(physical_target)

    def interpolate(self, value):
        if self.trace_fusion:
            return self.physical.interpolate_trace(
                value, self.normal, self.normal_only, self.weights
            )
        return self.target(self.physical.interpolate(value))

    def regularized_interpolate(self, velocity, value, regularization):
        """interpolate(velocity) + regularization * value in one marker pass."""
        if self.trace_fusion:
            return self.physical.interpolate_trace(
                velocity,
                self.normal,
                self.normal_only,
                self.weights,
                add=value,
                scale=regularization,
            )
        if not self.fused:
            return self.interpolate(velocity) + regularization * value
        return kernels.trace_project(
            self.physical.interpolate(velocity),
            self.normal,
            self.normal_only,
            self.weights,
            add=value,
            scale=regularization,
        )

    def regularized_interpolate_projected(self, value, phi, add, regularization):
        """regularized_interpolate of value - G phi, the scalar projection of ``value``.

        Trace-fused transfers only: the projected field is interpolated directly and never
        formed on the grid."""
        if not self.trace_fusion:
            raise ValueError("The scalar operator projection needs a trace-fused CBS transfer")
        return self.physical.interpolate_trace(
            value,
            self.normal,
            self.normal_only,
            self.weights,
            phi=phi,
            add=add,
            scale=regularization,
        )

    def spread(self, value):
        if self.trace_fusion:
            return self.physical.spread_trace(
                value.contiguous(), self.normal, self.normal_only, self.weights
            )
        if self.fused:
            return self.physical.spread(
                kernels.trace_project(value, self.normal, self.normal_only, self.weights)
            )
        return self.physical.spread(self.weights[:, None] * self.project(value))

    def precondition_normal_block(self, residual, diagonal, regularization):
        """SPD rank-one normal Jacobi inverse; full-vector rows stay diagonal.

        The normal eigenvalue is the trace of the existing projected diagonal
        proxy plus epsilon; the two tangent eigenvalues are epsilon. Unlike
        componentwise division, this preserves the rank-one normal subspace.
        It changes neither the physical trace operator nor its regularization.
        """
        length_squared = self.normal.square().sum(-1, keepdim=True)
        normal_component = (
            self.normal
            * (residual * self.normal).sum(-1, keepdim=True)
            / length_squared.clamp_min(torch.finfo(residual.dtype).tiny)
        )
        tangent_component = residual - normal_component
        eigenvalue = self.diagonal_proxy.sum(-1, keepdim=True) * (2 / 3) + regularization
        block = normal_component / eigenvalue + tangent_component / regularization
        return torch.where(self.normal_only[:, None], block, residual / diagonal)

    def prepare_normal_block(self, diagonal, regularization):
        """Cache invariant denominators; preserve the original apply arithmetic.

        This cache belongs to ONE fixed boundary trace/operator and epsilon.
        A moving-wall substep constructs a new trace and a new cache. No warm
        initial guess, tolerance relaxation or physical approximation is used.
        """
        length_squared = (
            self.normal.square()
            .sum(-1, keepdim=True)
            .clamp_min(torch.finfo(self.normal.dtype).tiny)
        )
        eigenvalue = self.diagonal_proxy.sum(-1, keepdim=True) * (2 / 3) + regularization

        if self.fused:
            return _NormalBlock(self, length_squared, eigenvalue, diagonal, regularization)

        def apply(residual):
            normal_component = (
                self.normal * (residual * self.normal).sum(-1, keepdim=True) / length_squared
            )
            tangent_component = residual - normal_component
            block = normal_component / eigenvalue + tangent_component / regularization
            return torch.where(self.normal_only[:, None], block, residual / diagonal)

        return apply
