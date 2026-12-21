"""CUDA MAC Navier--Stokes with moving, velocity-constrained immersed surfaces.

The state is an independent three-dimensional velocity, not a potential-flow
reconstruction. Conservative limited momentum transport, physical viscosity and
an orthogonal discrete pressure projection evolve its vorticity. The Cartesian
box is periodic; closed immersed surfaces partition its interior and exterior.
This is a finite-resolution immersed-boundary approximation, not a body-fitted
solver. In particular trilinear interpolation is not continuously divergence
free. Marker residuals do not establish between-marker impermeability; callers
must audit independent dense surface quadrature and tracer wall crossings.

Array axes are x,y,z. ``velocity[c,i,j,k]`` lives on the lower c-face of cell
(i,j,k), whose center is origin + (index + 1/2)*spacing. All fluid arithmetic,
FFTs, interpolation, spreading and Krylov operations run on the selected device.
CPU is supported only for small, independent numerical controls.
"""

import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.diagnostics.gpu_profile import annotate, region
from cardioforger.flow import vortical_kernels as kernels
from cardioforger.flow.vortical_pcg import BLOCK as PCG_BLOCK
from cardioforger.flow.vortical_pcg import FusedPcg
from cardioforger.flow.vortical_transfer import CompositeBSplineTransfer, TraceTransfer


@dataclass
class MarkerBoundary:
    """Prescribed complete velocity on moving wall and virtual-port markers.

    Normals point out of the fluid. Optional areas and group IDs enable measured
    relative fluxes, including each port separately. ``target_velocity_m_s`` must
    include both motion of the surface and prescribed relative port flow. The
    solver never silently balances incompatible supplied fluxes.
    """

    position_m: torch.Tensor
    target_velocity_m_s: torch.Tensor
    normal: torch.Tensor | None = None
    area_m2: torch.Tensor | None = None
    wall_velocity_m_s: torch.Tensor | None = None
    port_id: torch.Tensor | None = None
    normal_only: torch.Tensor | None = None
    constraint_weights: torch.Tensor | None = None


class _MarkerTransfer:
    """Trilinear restriction J and its *exact algebraic adjoint* J transpose."""

    def __init__(self, solver, position):
        self.shape = solver.shape
        self.count = math.prod(self.shape)
        self.position = torch.as_tensor(position, device=solver.device, dtype=solver.dtype)
        if self.position.ndim != 2 or self.position.shape[1] != 3:
            raise ValueError("Boundary positions must have shape (markers, 3)")
        if not bool(torch.isfinite(self.position).all()):
            raise ValueError("Marker positions must be finite")
        # Periodic stencils are intentional, but a moving heart may not wrap.
        coordinate = (self.position - solver.origin_m) / solver.spacing_m
        if bool(((coordinate < 1) | (coordinate > coordinate.new_tensor(self.shape) - 1)).any()):
            raise ValueError("Immersed markers need at least one grid-cell margin inside the box")
        corner = torch.tensor(
            [[i, j, k] for i in (0, 1) for j in (0, 1) for k in (0, 1)],
            device=solver.device,
            dtype=torch.long,
        )
        indices, weights = [], []
        for component in range(3):
            offset = coordinate.new_full((3,), 0.5)
            offset[component] = 0
            face_coordinate = coordinate - offset
            lower = torch.floor(face_coordinate).long()
            fraction = face_coordinate - lower
            index = (lower[:, None] + corner) % lower.new_tensor(self.shape)
            indices.append(
                (index[..., 0] * self.shape[1] + index[..., 1]) * self.shape[2] + index[..., 2]
            )
            weights.append(
                torch.where(corner.bool(), fraction[:, None], 1 - fraction[:, None]).prod(-1)
            )
        self.index = torch.stack(indices)
        self.weight = torch.stack(weights)
        self.diagonal = self.weight.square().sum(-1).T
        self.fused = getattr(solver, "fused_kernels", False)
        if self.fused:
            self.index32, self.kernel_weight, self.order = kernels.tables(self.index, self.weight)

    @property
    def tensors(self):
        return (self.index32, self.kernel_weight, self.order)

    def interpolate(self, value):
        if self.fused:
            return kernels.interpolate(
                value, self.index32, self.kernel_weight, self.order, self.count
            )
        flat = value.reshape(3, -1)
        return (
            (torch.gather(flat, 1, self.index.reshape(3, -1)).reshape_as(self.weight) * self.weight)
            .sum(-1)
            .T
        )

    def spread(self, value):
        if self.fused:
            return kernels.spread(
                value, self.index32, self.kernel_weight, self.order, self.count, self.shape
            )
        flat = value.new_zeros((3, self.count))
        contribution = value.T[..., None] * self.weight
        flat.scatter_add_(1, self.index.reshape(3, -1), contribution.reshape(3, -1))
        return flat.reshape(3, *self.shape)


class VorticalFlow:
    """Finite-volume viscous incompressible flow with a GPU boundary constraint.

    Pressure uses the symbols of the actual staggered divergence/gradient, so
    their composition has no checkerboard nullspace. The immersed correction
    solves (J P J^T + regularization I) lambda = target - J u by PCG. P is the
    orthogonal MAC projection: J P J^T is consequently symmetric positive
    semidefinite, and positive regularization makes this complete operator SPD.
    Regularization is an explicit numerical relaxation; both the true velocity
    error and the regularized linear residual are reported independently.
    """

    def __init__(
        self,
        grid_shape,
        origin_m,
        spacing_m,
        *,
        device="cuda",
        dtype=torch.float32,
        density_kg_m3=1060.0,
        kinematic_viscosity_m2_s=3.5e-6,
        cfl=0.35,
        max_timestep_s=0.002,
        boundary_regularization=1e-5,
        boundary_max_iterations=80,
        boundary_rtol=1e-4,
        boundary_atol_m_s=1e-6,
        boundary_tolerance_mode="absolute",
        boundary_relative_tolerance=1e-4,
        boundary_spectral_vectors=0,
        boundary_spectral_keep=96,
        boundary_guess_acceptance="residual",
        interpolation_kernel="trilinear",
        max_actual_cfl=None,
        max_cfl_retries=12,
        boundary_preconditioner="diagonal",
        boundary_initial_guess="zero",
        boundary_guess_vectors=8,
        profile_ranges=False,
        fused_kernels=True,
        pcg_cuda_graph=True,
        explicit_cuda_graph=False,
        deferred_marker_checks=False,
        pcg_block=PCG_BLOCK,
        numerical_policy=None,
    ):
        self.numerical_policy = numerical_policy
        self.max_substeps = numerical_value(self, "flow", "max_substeps", 10000)
        boundary_max_iterations = numerical_value(
            self, "flow", "iterations", boundary_max_iterations
        )
        boundary_rtol = numerical_value(self, "flow", "relative", boundary_rtol)
        boundary_atol_m_s = numerical_value(self, "flow", "absolute_m_s", boundary_atol_m_s)
        boundary_tolerance_mode = numerical_value(
            self, "flow", "tolerance_mode", boundary_tolerance_mode
        )
        boundary_relative_tolerance = numerical_value(
            self, "flow", "target_relative", boundary_relative_tolerance
        )
        boundary_regularization = numerical_value(
            self, "flow", "regularization", boundary_regularization
        )
        cfl = numerical_value(self, "flow", "cfl", cfl)
        max_actual_cfl = numerical_value(self, "flow", "max_actual_cfl", max_actual_cfl)
        max_cfl_retries = numerical_value(self, "flow", "max_cfl_retries", max_cfl_retries)
        max_timestep_s = (
            numerical_value(self, "flow", "max_timestep_ms", max_timestep_s * 1000) / 1000
        )
        self.shape = tuple(int(n) for n in grid_shape)
        self.fused_kernels = (
            bool(fused_kernels)
            and torch.device(device).type == "cuda"
            and (dtype == torch.float32)
            and kernels.available()
        )
        self.pcg_cuda_graph = self.fused_kernels and bool(pcg_cuda_graph)
        # Replay the explicit SSP-RK3 transport/projection/viscosity part of each candidate
        # step from one captured CUDA graph (same operations; the timestep is a device scalar).
        self.explicit_cuda_graph = self.fused_kernels and bool(explicit_cuda_graph)
        # Marker finiteness/margin flags from every CBS setup ORed on the device and read
        # once at the end of each advance() interval instead of once per transfer setup.
        self.deferred_marker_checks = self.fused_kernels and bool(deferred_marker_checks)
        self._pending_marker_flags = None
        # Fused non-periodic CBS transfers (CompositeBSplineTransfer) keep their tables in
        # cell-sorted marker order and spread through shared memory (same arithmetic per marker;
        # only the atomic summation order differs). On such a mixed trace transfer the boundary
        # operator J P J^T evaluates the same discrete MAC projection P u = u - G L^+ D u with
        # one scalar FFT pair (D: forward, G: backward differences, the operators of the spectral
        # symbols) and interpolates u - G phi without forming P u; rounding differs only. Its PCG
        # with the cached normal-block preconditioner (no spectral recycler) fuses the trace
        # projection into the CBS spread/interpolation and merges the iteration's scalar and
        # preconditioner kernels (same arithmetic and reduction order; fewer launches). Velocity
        # updates keep the spectral projection: reconstructing P u from phi in real space raises
        # the field divergence RMS about tenfold. Other transfers keep the separate kernels.
        # Fused solvers read the host less often per substep with the same arithmetic: the CFL
        # rate of an accepted state is reused (same tensor and version, same value); a mixed
        # boundary's trace checks, target check, stopping scales and projected warm-start Gram
        # products share one read; the warm start's coefficients go up through pinned memory;
        # without a spectral recycler the warm start is accepted speculatively and its
        # acceptance scalars are read with the guarded PCG result (a guess the acceptance rule
        # rejects repeats the solve from zero exactly as before); the marker diagnostics and the
        # stage/post rates share one read; the interval's running peak speed is one kernel.
        self.host_reads = self.fused_kernels
        self._rate_cache = None
        self._extra_values = None
        self._pinned_coefficients = None
        self.pcg_block = int(pcg_block)
        if self.pcg_block < 1:
            raise ValueError("PCG graph blocks need at least one iteration")
        self._explicit = None
        self._fused_pcg = None
        if len(self.shape) != 3 or min(self.shape) < 4:
            raise ValueError(
                "A three-dimensional grid with at least four cells per axis is required"
            )
        if dtype not in (torch.float32, torch.float64):
            raise ValueError("Fluid precision must be float32 or float64")
        if not (0 < cfl <= 0.5) or max_timestep_s <= 0:
            raise ValueError("Use 0 < CFL <= 0.5 and a positive maximum timestep")
        if density_kg_m3 <= 0 or kinematic_viscosity_m2_s < 0:
            raise ValueError("Density must be positive and viscosity nonnegative")
        if boundary_regularization <= 0 or boundary_max_iterations < 1:
            raise ValueError("The boundary SPD solve needs positive regularization and iterations")
        if interpolation_kernel not in ("trilinear", "cbs4-3"):
            raise ValueError("Interpolation kernel must be trilinear or cbs4-3")
        if max_actual_cfl is not None and (
            not math.isfinite(max_actual_cfl) or max_actual_cfl <= 0
        ):
            raise ValueError("The optional measured CFL bound must be finite and positive")
        if max_cfl_retries < 0:
            raise ValueError("The CFL retry bound must be nonnegative")
        if boundary_preconditioner not in (
            "diagonal",
            "normal-block",
            "normal-block-cached",
            "spatial-patch",
        ):
            raise ValueError("Unknown boundary preconditioner")
        self.boundary_preconditioner = boundary_preconditioner
        if boundary_initial_guess not in (
            "zero",
            "previous-guarded",
            "projected-guarded",
            "extrapolated-guarded",
        ):
            raise ValueError("Unknown boundary initial guess")
        if boundary_tolerance_mode not in ("absolute", "relative"):
            raise ValueError("Boundary tolerance mode must be absolute or relative")
        if not (math.isfinite(boundary_relative_tolerance) and boundary_relative_tolerance > 0):
            raise ValueError("The relative boundary tolerance must be finite and positive")
        # absolute: the original max(atol, rtol * ||target - J u||) reference stopping rule.
        # relative: additionally accept rel * ||target||, the RMS of the complete constraint
        # target in the same weighted trace space; it is never stricter than absolute.
        self.boundary_tolerance_mode = boundary_tolerance_mode
        self.boundary_relative_tolerance = float(boundary_relative_tolerance)
        if boundary_guess_acceptance not in ("residual", "energy"):
            raise ValueError("Boundary guess acceptance must be residual or energy")
        # residual: original rule, keep a warm guess only if its residual RMS is smaller.
        # energy: keep it if it lowers the CG energy 1/2 x'Ax - b'x below the zero guess,
        # i.e. reduces the A-norm error that CG minimizes. Convergence checks are unchanged.
        self.boundary_guess_acceptance = boundary_guess_acceptance
        self._recycler = None
        if boundary_spectral_vectors:
            if not self.fused_kernels:
                raise ValueError("Spectral recycling requires the fused float32 CUDA PCG")
            from cardioforger.flow.vortical_recycle import SpectralRecycler

            self._recycler = SpectralRecycler(
                int(boundary_spectral_vectors), keep=int(boundary_spectral_keep)
            )
        self.boundary_initial_guess = boundary_initial_guess
        self._guarded = boundary_initial_guess != "zero"
        self.boundary_guess_vectors = int(boundary_guess_vectors)
        if self.boundary_guess_vectors < 1:
            raise ValueError("At least one previous multiplier is needed for a projected guess")
        self._boundary_previous = None
        self.substep_callback = None
        self.interpolation_kernel = interpolation_kernel
        self.max_actual_cfl = max_actual_cfl
        self.max_cfl_retries = int(max_cfl_retries)
        self.device, self.dtype = torch.device(device), dtype
        self.profile_ranges = bool(profile_ranges) and self.device.type == "cuda"
        self.origin_m = torch.as_tensor(origin_m, device=self.device, dtype=dtype)
        self.spacing_m = (
            torch.as_tensor(spacing_m, device=self.device, dtype=dtype).expand(3).clone()
        )
        if self.origin_m.shape != (3,) or not bool((self.spacing_m > 0).all()):
            raise ValueError("Origin must have length three and spacings must be positive")
        self._spacing_f32 = self.spacing_f32 = tuple(np.float32(h) for h in self.spacing_m.tolist())
        self.origin_f32 = tuple(np.float32(x) for x in self.origin_m.tolist())
        self.density_kg_m3 = float(density_kg_m3)
        self.kinematic_viscosity_m2_s = float(kinematic_viscosity_m2_s)
        self.cfl, self.max_timestep_s = float(cfl), float(max_timestep_s)
        self.boundary_regularization = float(boundary_regularization)
        self.boundary_max_iterations = int(boundary_max_iterations)
        self.boundary_rtol, self.boundary_atol_m_s = boundary_rtol, boundary_atol_m_s
        self.velocity = torch.zeros((3, *self.shape), device=self.device, dtype=dtype)
        self.pressure_pa = torch.zeros(self.shape, device=self.device, dtype=dtype)
        self.time_s = 0.0
        self.step_count = 0
        self.last_boundary_solve = {}
        symbols = []
        for axis, size in enumerate(self.shape):
            frequency = (
                torch.fft.rfftfreq(size, device=self.device, dtype=dtype)
                if axis == 2
                else torch.fft.fftfreq(size, device=self.device, dtype=dtype)
            )
            reshape = [1, 1, 1]
            reshape[axis] = len(frequency)
            symbols.append(
                (1 - torch.exp(-2j * torch.pi * frequency)).reshape(reshape) / self.spacing_m[axis]
            )
        self.gradient_symbol = torch.stack(torch.broadcast_tensors(*symbols))
        self.laplacian_magnitude = self.gradient_symbol.abs().square().sum(0)
        self.inverse_laplacian = torch.where(
            self.laplacian_magnitude > 0, -1 / self.laplacian_magnitude, 0
        )
        if self.fused_kernels:
            # Scalar Poisson multiplier of the boundary operator, including the unnormalized
            # inverse FFT's 1/N.
            self._poisson_scale = (self.inverse_laplacian / math.prod(self.shape)).contiguous()

    def cell_centers_m(self):
        axes = [torch.arange(n, device=self.device, dtype=self.dtype) + 0.5 for n in self.shape]
        return (
            self.origin_m + torch.stack(torch.meshgrid(*axes, indexing="ij"), -1) * self.spacing_m
        )

    def face_positions_m(self, component):
        result = self.cell_centers_m()
        result[..., component] -= self.spacing_m[component] * 0.5
        return result

    def divergence(self, value=None):
        value = self.velocity if value is None else value
        return sum((torch.roll(value[c], -1, c) - value[c]) / self.spacing_m[c] for c in range(3))

    def _potential(self, value):
        """phi = L^+ D value (scalar FFT pair); P value = value - G phi (boundary operator)."""
        # A batch of one keeps torch's contiguous 3D cuFFT layout (a bare 3D transform returns
        # a permuted layout and runs slower).
        spectrum = torch.fft.rfftn(
            kernels.mac_divergence(value, self._spacing_f32, self.shape)[None], dim=(-3, -2, -1)
        )
        scale = self._poisson_scale
        if scale.stride() != spectrum.stride():
            # The elementwise kernel walks memory: give the multiplier the spectrum's strides.
            strided = torch.empty_like(spectrum, dtype=scale.dtype)
            strided.copy_(scale.reshape(spectrum.shape))
            scale = self._poisson_scale = strided
        kernels.poisson_scale(spectrum, scale)
        return torch.fft.irfftn(spectrum, s=self.shape, dim=(-3, -2, -1), norm="forward")[0]

    @annotate("fluid.projection")
    def project_velocity(self, value):
        """Return P value and its pressure impulse (m2/s), without changing state."""
        transformed = torch.fft.rfftn(value, dim=(-3, -2, -1))
        if self.fused_kernels:
            impulse = torch.empty_like(transformed[0])
            kernels.project_impulse(
                transformed,
                self.gradient_symbol,
                self.inverse_laplacian,
                impulse,
                1.0 / math.prod(self.shape),
            )
            return (
                torch.fft.irfftn(transformed, s=self.shape, dim=(-3, -2, -1), norm="forward"),
                torch.fft.irfftn(impulse, s=self.shape, dim=(-3, -2, -1), norm="forward"),
            )
        divergence = -(self.gradient_symbol.conj() * transformed).sum(0)
        impulse = divergence * self.inverse_laplacian
        projected = transformed - self.gradient_symbol * impulse
        return (
            torch.fft.irfftn(projected, s=self.shape, dim=(-3, -2, -1)),
            torch.fft.irfftn(impulse, s=self.shape, dim=(-3, -2, -1)),
        )

    @annotate("fluid.projection")
    def _project_only(self, value):
        transformed = torch.fft.rfftn(value, dim=(-3, -2, -1))
        if self.fused_kernels:
            kernels.project_only(
                transformed,
                self.gradient_symbol,
                self.inverse_laplacian,
                1.0 / math.prod(self.shape),
            )
            return torch.fft.irfftn(transformed, s=self.shape, dim=(-3, -2, -1), norm="forward")
        divergence = -(self.gradient_symbol.conj() * transformed).sum(0)
        transformed -= self.gradient_symbol * (divergence * self.inverse_laplacian)
        return torch.fft.irfftn(transformed, s=self.shape, dim=(-3, -2, -1))

    def set_velocity(self, value, *, project=True):
        value = torch.as_tensor(value, device=self.device, dtype=self.dtype)
        if value.shape != self.velocity.shape or not bool(torch.isfinite(value).all()):
            raise ValueError("Velocity must be finite with shape (3,nx,ny,nz)")
        self.velocity = self._project_only(value) if project else value.clone()
        self._boundary_previous = None

    def cell_center_velocity_m_s(self):
        return torch.stack(
            [(self.velocity[c] + torch.roll(self.velocity[c], -1, c)) * 0.5 for c in range(3)]
        )

    def sample_velocity(self, position_m):
        """Physical sample from each component's actual staggered location."""
        return self._physical_transfer(position_m).interpolate(self.velocity)

    @annotate("fluid.boundary.transfer_setup")
    def _physical_transfer(self, position_m):
        transfer = (
            _MarkerTransfer
            if self.interpolation_kernel == "trilinear"
            else CompositeBSplineTransfer
        )
        return transfer(self, position_m)

    def vorticity_s_inv(self):
        """Cell-centered curl; visualization diagnostic, not the evolved state."""
        velocity = self.cell_center_velocity_m_s()

        def derivative(component, axis):
            return (
                torch.roll(velocity[component], -1, axis) - torch.roll(velocity[component], 1, axis)
            ) / (2 * self.spacing_m[axis])

        return torch.stack(
            [
                derivative(2, 1) - derivative(1, 2),
                derivative(0, 2) - derivative(2, 0),
                derivative(1, 0) - derivative(0, 1),
            ]
        )

    @staticmethod
    def _slope(value, axis):
        backward = value - torch.roll(value, 1, axis)
        forward = torch.roll(value, -1, axis) - value
        # Monotonized-central limiter: second order on smooth momentum fields.
        centered = (forward + backward) * 0.5
        magnitude = torch.minimum(centered.abs(), 2 * torch.minimum(forward.abs(), backward.abs()))
        return torch.where(backward * forward > 0, centered.sign() * magnitude, 0)

    @annotate("fluid.transport")
    def momentum_rhs(self, value):
        """Conservative staggered MUSCL upwind flux divergence, without viscosity."""
        if self.fused_kernels:
            return kernels.momentum_rhs(value.contiguous(), self._spacing_f32, self.shape)
        rhs = torch.zeros_like(value)
        for component in range(3):
            transported = value[component]
            for axis in range(3):
                if axis == component:
                    advector = (value[axis] + torch.roll(value[axis], -1, axis)) * 0.5
                else:
                    shifted = torch.roll(value[axis], -1, axis)
                    advector = (shifted + torch.roll(shifted, 1, component)) * 0.5
                slope = self._slope(transported, axis)
                left = transported + 0.5 * slope
                right = torch.roll(transported - 0.5 * slope, -1, axis)
                flux = advector.clamp_min(0) * left + advector.clamp_max(0) * right
                rhs[component] -= (flux - torch.roll(flux, 1, axis)) / self.spacing_m[axis]
        return rhs

    def _speed_rate(self, value):
        """Advective rate (1/s) of the CFL rule, dt * rate <= cfl, as a device scalar:
        sum_c max_box |u_c| / h_c."""
        return (value.abs().flatten(1).amax(1) / self.spacing_m).sum()

    @annotate("fluid.viscosity")
    def _diffuse(self, value, dt_s):
        if self.kinematic_viscosity_m2_s == 0:
            return value
        transformed = torch.fft.rfftn(value, dim=(-3, -2, -1))
        transformed *= torch.exp(-self.kinematic_viscosity_m2_s * dt_s * self.laplacian_magnitude)
        return torch.fft.irfftn(transformed, s=self.shape, dim=(-3, -2, -1))

    def _projected_candidate(self, history, timestep_s, rhs, operator, fallback):
        """Galerkin combination of recent multipliers: minimize the A-norm error over their span.

        Each stored rate (multiplier / dt) is rescaled to the current step. The k x k Gram system
        is solved in float64 with an eigenvalue cutoff, since consecutive solutions are nearly
        collinear. The result is only an initial guess; the caller still checks its residual.
        """
        basis, packed = self._projected_products(history, timestep_s, rhs, operator)
        if basis is None:
            return fallback
        return self._projected_solve(basis, packed.cpu().numpy(), fallback)

    def _projected_products(self, history, timestep_s, rhs, operator):
        """(basis, device FP64 Gram products [gram | load]) or (None, None) without history."""
        basis = [rate * timestep_s for rate in history if rate.shape == rhs.shape]
        if not basis:
            return None, None
        basis = torch.stack(basis)
        images = torch.stack([operator(vector) for vector in basis])
        # Elementwise float64 products: an fp64 GEMM at these shapes is far slower on GPU.
        flat = basis.reshape(len(basis), -1).double()
        targets = torch.cat([images.reshape(len(basis), -1), rhs.reshape(1, -1)]).double()
        return basis, (flat[:, None] * targets[None]).sum(-1)

    def _projected_solve(self, basis, packed, fallback):
        """Host FP64 eigen-solve of the Gram products; the candidate as a device tensor."""
        gram, load = packed[:, :-1], packed[:, -1]
        values, vectors = np.linalg.eigh(0.5 * (gram + gram.T))
        keep = values > 1e-9 * values.max()
        if not keep.any():
            return fallback
        coefficient = vectors[:, keep] @ ((vectors[:, keep].T @ load) / values[keep])
        if self.host_reads and basis.is_cuda:
            # Same float32 rounding as new_tensor, but the copy does not block the host. The
            # buffer is rewritten only after this substep's later host reads.
            pinned = self._pinned_coefficients
            if pinned is None or pinned.numel() < len(coefficient) or pinned.dtype != basis.dtype:
                pinned = self._pinned_coefficients = torch.empty(
                    max(len(coefficient), 16), dtype=basis.dtype, pin_memory=True
                )
            pinned[: len(coefficient)].copy_(torch.from_numpy(coefficient))
            device_coefficient = pinned[: len(coefficient)].to(basis.device, non_blocking=True)
            return torch.einsum("i,imc->mc", device_coefficient, basis)
        return torch.einsum("i,imc->mc", basis.new_tensor(coefficient), basis)

    def _fused_pcg_for(self, operator, precondition, rhs, bindings, fused_block=None):
        """The persistent fused solver for this operator shape, refreshed with new tensors.

        ``fused_block``: the cached normal-block preconditioner whose apply the iteration fuses
        with its update (trace-fused transfers without recycler), else None."""
        graph = self.pcg_cuda_graph
        key = (
            fused_block is not None,
            self.boundary_regularization,
            self.boundary_preconditioner,
            self.boundary_rtol,
            self.boundary_atol_m_s,
            self.boundary_tolerance_mode,
            self.boundary_relative_tolerance,
            None if self._recycler is None else self._recycler.capacity,
        )
        signature = FusedPcg.signature_of(
            rhs, bindings, self.boundary_max_iterations, graph, self.pcg_block, key
        )
        if self._fused_pcg is None or self._fused_pcg.signature != signature:
            self._fused_pcg = FusedPcg(
                operator,
                precondition,
                rhs,
                bindings,
                self.boundary_max_iterations,
                graph=graph,
                key=key,
                recycler=self._recycler,
                block=self.pcg_block,
                fused_block=fused_block,
            )
        else:
            self._fused_pcg.bind(bindings)
        return self._fused_pcg

    @annotate("fluid.boundary_solve")
    def _zero_guess_pcg(
        self, operator, precondition, rhs, tolerance, residual_rms, bindings=None, fused_block=None
    ):
        """Zero-guess PCG with device-resident stopping, polled every few iterations.

        Identical arithmetic to the host-checked loop: once the residual meets the
        tolerance or the denominator breaks down, every update is a masked no-op.
        ``bindings`` are the tensors the fused operator and preconditioner read.
        """
        if residual_rms <= tolerance:
            return torch.zeros_like(rhs), residual_rms, 0, False
        if self.fused_kernels and bindings is not None:
            return self._fused_pcg_for(operator, precondition, rhs, bindings, fused_block).solve(
                rhs, tolerance, residual_rms
            )
        solution, residual = torch.zeros_like(rhs), rhs.clone()
        tiny = torch.finfo(self.dtype).tiny
        preconditioned = precondition(residual)
        direction = preconditioned.clone()
        inner = (residual * preconditioned).sum()
        active = torch.ones((), dtype=torch.bool, device=rhs.device)
        broken = torch.zeros_like(active)
        iterations = torch.zeros((), dtype=torch.int32, device=rhs.device)
        rms = torch.full((), residual_rms, dtype=rhs.dtype, device=rhs.device)
        for iteration in range(self.boundary_max_iterations):
            product = operator(direction)
            denominator = (direction * product).sum()
            healthy = torch.isfinite(denominator) & (denominator > 0)
            broken |= active & ~healthy
            active = active & healthy
            alpha = torch.where(active, inner / torch.where(active, denominator, 1.0), 0.0)
            solution += alpha * direction
            residual -= alpha * torch.where(active, product, 0.0)
            preconditioned = precondition(residual)
            next_inner = (residual * preconditioned).sum()
            next_direction = preconditioned + (next_inner / inner.clamp_min(tiny)) * direction
            direction = torch.where(active, next_direction, direction)
            inner = torch.where(active, next_inner, inner)
            iterations += active
            rms = torch.where(active, residual.square().mean().sqrt(), rms)
            active = active & (rms > tolerance)
            if (iteration + 1) % 8 == 0 and not bool(active):
                break
        return solution, float(rms), int(iterations), bool(broken)

    def _boundary_correction(self, boundary, *, timestep_s=None, extra=None):
        """Immersed-boundary velocity correction; returns its impulse.

        ``extra``: optional callable returning device scalars evaluated after the correction
        and read with the marker diagnostics; their host values land in ``_extra_values``."""
        physical = self._physical_transfer(boundary.position_m)
        # Preserve the original arithmetic path exactly for older boundaries.
        mixed = boundary.normal_only is not None or boundary.constraint_weights is not None
        merged = self.host_reads and mixed
        transfer = (
            TraceTransfer(
                physical,
                normal=boundary.normal,
                normal_only=boundary.normal_only,
                weights=boundary.constraint_weights,
                defer=merged,
            )
            if mixed
            else physical
        )
        target = torch.as_tensor(boundary.target_velocity_m_s, device=self.device, dtype=self.dtype)
        if target.shape != physical.position.shape:
            if merged:
                TraceTransfer.raise_checks(transfer.pending_checks.tolist())
            raise ValueError("Boundary target velocities must be finite with shape (markers,3)")
        target_trace = transfer.target(target) if mixed else target
        rhs = target_trace - transfer.interpolate(self.velocity)
        regularization = self.boundary_regularization

        # Trace-fused transfers (fused, non-periodic CBS tables in sorted order) evaluate the
        # operator's projection with the scalar FFT pair; every other transfer is spectral.
        scalar_operator = mixed and transfer.trace_fusion

        def operator(value):
            with region("fluid.boundary.operator", self.profile_ranges):
                if scalar_operator:
                    # J P J^T value with P u = u - G phi interpolated directly.
                    spread = transfer.spread(value)
                    return transfer.regularized_interpolate_projected(
                        spread, self._potential(spread), value, regularization
                    )
                projected = self._project_only(transfer.spread(value))
                if mixed:
                    return transfer.regularized_interpolate(projected, value, regularization)
                return transfer.interpolate(projected) + regularization * value

        products = None
        if (
            merged
            and rhs.numel()
            and self.boundary_initial_guess == "projected-guarded"
            and self._boundary_previous is not None
            and timestep_s is not None
            and len(self._boundary_previous) > 2
            and self._boundary_previous[0].shape == rhs.shape
            and self._boundary_previous[0].device == rhs.device
            and self._boundary_previous[0].dtype == rhs.dtype
        ):
            # The projected warm start's Gram products, issued before the first read; they
            # are used only where the guess below is formed, exactly as there.
            products = self._projected_products(
                self._boundary_previous[2], timestep_s, rhs, operator
            )
        if rhs.numel() and self.fused_kernels:
            # One host read for the target check and both stopping-rule scales (with merged
            # reads also the trace checks and the warm start's Gram products).
            scalars = torch.stack(
                [
                    torch.isfinite(target).all().to(rhs.dtype),
                    rhs.square().mean().sqrt(),
                    target_trace.square().mean().sqrt(),
                ]
            )
            if merged:
                parts = [transfer.pending_checks.double(), scalars.double()]
                if products is not None and products[0] is not None:
                    parts.append(products[1].reshape(-1))
                values = torch.cat(parts).tolist()
                TraceTransfer.raise_checks([bool(v) for v in values[:3]])
                target_finite, initial_rms, target_rms_read = values[3:6]
                if products is not None and products[0] is not None:
                    count = len(products[0])
                    products = (
                        products[0],
                        np.asarray(values[6:], dtype=np.float64).reshape(count, count + 1),
                    )
            else:
                target_finite, initial_rms, target_rms_read = scalars.tolist()
        else:
            if merged:
                TraceTransfer.raise_checks(transfer.pending_checks.tolist())
            target_finite = bool(torch.isfinite(target).all())
            initial_rms = target_rms_read = None
        if not target_finite:
            raise ValueError("Boundary target velocities must be finite with shape (markers,3)")
        if rhs.numel() == 0:
            self.last_boundary_solve = {
                "iterations": 0,
                "regularized_residual_rms_m_s": 0.0,
                "boundary_preconditioner": self.boundary_preconditioner,
            }
            return torch.zeros_like(self.pressure_pa)

        # J J^T diagonal with the isotropic projection's approximate 2/3 factor.
        # This positive diagonal is a preconditioner only, not the true operator.
        diagonal = (transfer.diagonal_proxy if mixed else transfer.diagonal) * (
            2 / 3
        ) + regularization
        cached_preconditioner = (
            transfer.prepare_normal_block(diagonal, regularization)
            if self.boundary_preconditioner == "normal-block-cached" and mixed
            else None
        )

        if self.boundary_preconditioner == "spatial-patch":
            from cardioforger.flow.vortical_patch import SpatialPatch

            if not mixed:
                raise ValueError("Spatial patches require explicit mixed trace metadata")
            cached_preconditioner = SpatialPatch(transfer, self, regularization)

        recycler = self._recycler if mixed and cached_preconditioner is not None else None
        if recycler is not None:
            recycler.ensure(rhs)

        def precondition(value):
            with region("fluid.boundary.preconditioner", self.profile_ranges):
                if recycler is not None:
                    return recycler.apply(cached_preconditioner(value), value)
                if cached_preconditioner is not None:
                    return cached_preconditioner(value)
                if self.boundary_preconditioner == "normal-block" and mixed:
                    return transfer.precondition_normal_block(value, diagonal, regularization)
                return value / diagonal

        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
        if initial_rms is None:
            initial_rms = float(rhs.square().mean().sqrt())
        # Multipliers are only an initial guess: moving positions, normals,
        # weights and targets always build a NEW operator above. Re-evaluate
        # the proposed residual with that operator and discard a worse guess.
        # Startup corrections are not time-integrated impulses, so they never
        # seed a physical step. Scale ordinary impulses with the actual dt.
        guess_used, guess_rms, speculative_energy = False, None, None
        # Speculative acceptance needs no host-side preconditioner state between the warm and a
        # repeated zero solve: a spectral recycler would harvest the discarded warm attempt.
        speculate = merged and self._recycler is None
        if (
            self._guarded
            and self._boundary_previous is not None
            and timestep_s is not None
            and initial_rms > 0
        ):
            previous, previous_dt, *rest = self._boundary_previous
            history = rest[0] if rest else ()
            if (
                previous.shape == rhs.shape
                and previous.device == rhs.device
                and previous.dtype == rhs.dtype
            ):
                candidate = previous * (timestep_s / previous_dt)
                if self.boundary_initial_guess == "extrapolated-guarded" and len(history) > 1:
                    # Linear extrapolation of the last two accepted multiplier rates; one
                    # operator application (the guarded residual below) and no host Gram solve.
                    newer, older = history[0], history[1]
                    if newer.shape == rhs.shape and older.shape == rhs.shape:
                        candidate = (2 * newer - older) * timestep_s
                if self.boundary_initial_guess == "projected-guarded":
                    if products is None:
                        candidate = self._projected_candidate(
                            history, timestep_s, rhs, operator, candidate
                        )
                    elif products[0] is not None:
                        candidate = self._projected_solve(products[0], products[1], candidate)
                candidate_residual = rhs - operator(candidate)
                if speculate:
                    # Accepted speculatively; the guarded solve reads these scalars with its
                    # result, and a guess the acceptance rule rejects repeats the solve from
                    # zero (below).
                    guess_rms = candidate_residual.square().mean().sqrt()
                    if self.boundary_guess_acceptance == "energy":
                        speculative_energy = -0.5 * (candidate * (rhs + candidate_residual)).sum()
                    solution, residual = candidate, candidate_residual
                    guess_used = True
                elif self.boundary_guess_acceptance == "energy":
                    # E(x) = -x'(b + r_x)/2 with r_x = b - A x; E(0) = 0.
                    guess_rms, guess_energy = torch.stack(
                        [
                            candidate_residual.square().mean().sqrt(),
                            -0.5 * (candidate * (rhs + candidate_residual)).sum(),
                        ]
                    ).tolist()
                    accept = math.isfinite(guess_energy) and guess_energy < 0
                else:
                    guess_rms = float(candidate_residual.square().mean().sqrt())
                    accept = guess_rms < initial_rms
                if not guess_used and math.isfinite(guess_rms) and accept:
                    solution, residual = candidate, candidate_residual
                    guess_used = True
        tolerance = max(self.boundary_atol_m_s, self.boundary_rtol * initial_rms)
        target_rms = None
        if self.boundary_tolerance_mode == "relative":
            target_rms = (
                target_rms_read
                if target_rms_read is not None
                else float(target_trace.square().mean().sqrt())
            )
            tolerance = max(tolerance, self.boundary_relative_tolerance * target_rms)
        residual_rms = guess_rms if guess_used else initial_rms
        previous_guess_restarted, spent_iterations, reliable_restarts = False, 0, 0
        bindings = (
            (
                *transfer.tensors,
                *cached_preconditioner.tensors,
                *(recycler.tensors if recycler is not None else ()),
            )
            if mixed and hasattr(cached_preconditioner, "tensors")
            else None
        )
        guarded_fused = self._guarded and self.fused_kernels and bindings is not None

        def accepted(values):
            # The acceptance rules above on the speculatively read [rms(, energy)].
            if speculative_energy is not None:
                return math.isfinite(values[0]) and math.isfinite(values[1]) and values[1] < 0
            return math.isfinite(values[0]) and values[0] < initial_rms

        speculative = guess_used and isinstance(guess_rms, torch.Tensor)
        if speculative and not guarded_fused:
            # Only the guarded fused solver reads the guess with its result: decide now.
            values = torch.stack(
                [guess_rms] + ([] if speculative_energy is None else [speculative_energy])
            ).tolist()
            guess_rms, speculative = values[0], False
            if not accepted(values):
                solution, residual, guess_used = torch.zeros_like(rhs), rhs.clone(), False
            residual_rms = guess_rms if guess_used else initial_rms
        # The fused PCG iteration applies the cached normal-block preconditioner itself; the
        # spectral recycler, spatial patches and the other preconditioners keep the separate
        # kernels.
        fused_block = (
            cached_preconditioner
            if scalar_operator
            and recycler is None
            and hasattr(cached_preconditioner, "length_squared")
            else None
        )
        if guarded_fused:
            fused_pcg = self._fused_pcg_for(operator, precondition, rhs, bindings, fused_block)
            fused_pcg.speculative = None if speculative_energy is None else [speculative_energy]
            outcome = fused_pcg.solve_guarded(
                rhs,
                operator,
                tolerance,
                initial_rms,
                (solution, residual, guess_rms) if guess_used else None,
            )
            fused_pcg.speculative = None
            if speculative:
                values = outcome["guess_values"]
                guess_rms = values[0]
                if not accepted(values):
                    # The acceptance rule rejects this guess: the zero-guess solve it runs.
                    guess_used = False
                    outcome = fused_pcg.solve_guarded(rhs, operator, tolerance, initial_rms, None)
            solution, residual_rms = outcome["solution"], outcome["residual_rms"]
            spent_iterations, breakdown = outcome["iterations"], outcome["breakdown"]
            regularized_rms = outcome["regularized_rms"]
            previous_guess_restarted = outcome["restarted_zero"]
            reliable_restarts = outcome["reliable_restarts"]
        for attempt in range(0 if guarded_fused else (2 if guess_used else 1)):
            if self.boundary_initial_guess == "zero":
                solution, residual_rms, iterations, breakdown = self._zero_guess_pcg(
                    operator,
                    precondition,
                    rhs,
                    tolerance,
                    residual_rms,
                    bindings,
                    fused_block=fused_block,
                )
                regularized_rms = float((rhs - operator(solution)).square().mean().sqrt())
                spent_iterations += iterations
                break
            preconditioned = precondition(residual)
            direction = preconditioned.clone()
            inner = (residual * preconditioned).sum()
            iterations, breakdown = 0, False
            checked_regularized_rms = None
            for iteration in range(self.boundary_max_iterations):
                if residual_rms <= tolerance:
                    if self._guarded and (not guess_used or attempt > 0):
                        # Recursive CG residuals can drift at finite precision.
                        # On a zero solve/restart, replace a falsely converged
                        # residual by rhs-Ax, then restart its search direction
                        # using only the REMAINING original iteration budget.
                        checked = rhs - operator(solution)
                        checked_rms = float(checked.square().mean().sqrt())
                        if math.isfinite(checked_rms) and checked_rms <= tolerance:
                            checked_regularized_rms = checked_rms
                            break
                        residual, residual_rms = checked, checked_rms
                        preconditioned = precondition(residual)
                        direction = preconditioned.clone()
                        inner = (residual * preconditioned).sum()
                        reliable_restarts += 1
                    else:
                        break
                product = operator(direction)
                denominator = (direction * product).sum()
                if not bool(torch.isfinite(denominator) & (denominator > 0)):
                    breakdown = True
                    break
                alpha = inner / denominator
                solution += alpha * direction
                residual -= alpha * product
                next_preconditioned = precondition(residual)
                next_inner = (residual * next_preconditioned).sum()
                direction = (
                    next_preconditioned
                    + (next_inner / inner.clamp_min(torch.finfo(self.dtype).tiny)) * direction
                )
                preconditioned, inner = next_preconditioned, next_inner
                iterations = iteration + 1
                # Krylov arithmetic remains device-resident; a scalar read only
                # controls stopping and avoids expensive redundant FFTs.
                residual_rms = float(residual.square().mean().sqrt())
            regularized_rms = (
                checked_regularized_rms
                if checked_regularized_rms is not None
                else float((rhs - operator(solution)).square().mean().sqrt())
            )
            spent_iterations += iterations
            if (
                guess_used
                and attempt == 0
                and (breakdown or not math.isfinite(regularized_rms) or regularized_rms > tolerance)
            ):
                # A warm solve must satisfy the true current-system residual.
                # Discard it before applying velocity/pressure and restart the
                # original zero-guess solve with its complete iteration budget.
                solution, residual = torch.zeros_like(rhs), rhs.clone()
                residual_rms = initial_rms
                previous_guess_restarted = True
            else:
                break
        if self._guarded and (
            breakdown or not math.isfinite(regularized_rms) or regularized_rms > tolerance
        ):
            raise RuntimeError(
                "Boundary true regularized residual did not converge within the original "
                f"iteration budget: RMS {regularized_rms:g} m/s, tolerance {tolerance:g} m/s, "
                f"{spent_iterations} total iterations; velocity correction was not applied"
            )
        correction, impulse = self.project_velocity(transfer.spread(solution))
        self.velocity += correction
        physical_error = target - physical.interpolate(self.velocity)
        true_residual = transfer.project(physical_error) if mixed else physical_error
        weighted_residual = transfer.target(physical_error) if mixed else true_residual
        # All marker diagnostics in one device reduction and a single host read.
        scalars = [
            true_residual.square().mean().sqrt(),
            true_residual.norm(dim=1).max(),
            weighted_residual.square().mean().sqrt(),
            torch.isfinite(solution).all().to(physical_error.dtype),
        ]
        if mixed:
            normal_rows = transfer.normal_only.to(physical_error.dtype)
            full_rows = 1 - normal_rows
            normal_error = (physical_error * transfer.normal).sum(-1)
            full_norm = physical_error.norm(dim=1)
            scalars += [
                normal_rows.sum(),
                full_rows.sum(),
                (normal_error.square() * normal_rows).sum(),
                (normal_error.abs() * normal_rows).max(),
                (full_norm.square() * full_rows).sum(),
                (full_norm * full_rows).max(),
            ]
        if extra is not None:
            values = torch.stack([*scalars, *extra()]).tolist()
            self._extra_values = values[len(scalars) :]
            values = values[: len(scalars)]
        else:
            values = torch.stack(scalars).tolist()
        self.last_boundary_solve = {
            "iterations": spent_iterations,
            "boundary_preconditioner": self.boundary_preconditioner,
            "boundary_initial_guess": self.boundary_initial_guess,
            "previous_guess_used": guess_used,
            "previous_guess_residual_rms_m_s": guess_rms,
            "previous_guess_restarted_zero": previous_guess_restarted,
            "reliable_residual_restarts": reliable_restarts,
            "regularization": regularization,
            "initial_residual_rms_m_s": initial_rms,
            "regularized_residual_rms_m_s": regularized_rms,
            "regularized_tolerance_m_s": tolerance,
            "boundary_tolerance_mode": self.boundary_tolerance_mode,
            "boundary_relative_tolerance": self.boundary_relative_tolerance
            if self.boundary_tolerance_mode == "relative"
            else None,
            "target_rms_m_s": target_rms,
            "regularized_residual_to_tolerance": regularized_rms / tolerance
            if tolerance > 0
            else None,
            "true_regularized_residual_passed": regularized_rms <= tolerance,
            "velocity_residual_rms_m_s": values[0],
            "velocity_residual_max_m_s": values[1],
            "weighted_constraint_residual_rms_m_s": values[2],
            "residual_space": "unweighted physical trace; weighted residual separately reported"
            if mixed
            else "physical full velocity",
            "converged_regularized_system": residual_rms <= tolerance,
            "spectral_recycling": None if recycler is None else dict(recycler.last),
            "breakdown": breakdown,
        }
        if self._guarded:
            # This is provisional until the timestep is accepted. Both retry
            # and public-interval rollback restore the original cache below.
            earlier = self._boundary_previous
            history = earlier[2] if earlier is not None and len(earlier) > 2 else ()
            rate = solution / float(timestep_s) if timestep_s is not None else None
            self._boundary_previous = (
                (solution, float(timestep_s), (rate, *history)[: self.boundary_guess_vectors])
                if timestep_s is not None
                and not breakdown
                and residual_rms <= tolerance
                and regularized_rms <= tolerance
                and values[3] == 1
                else None
            )
        if mixed:
            normal_count, full_count = values[4], values[5]
            self.last_boundary_solve.update(
                {
                    "normal_only_error_rms_m_s": math.sqrt(values[6] / normal_count)
                    if normal_count
                    else None,
                    "normal_only_error_max_m_s": values[7] if normal_count else None,
                    # Mean over the three components of every full-velocity row.
                    "full_velocity_error_rms_m_s": math.sqrt(values[8] / (3 * full_count))
                    if full_count
                    else None,
                    "full_velocity_error_max_m_s": values[9] if full_count else None,
                }
            )
        return impulse

    def boundary_diagnostics(self, boundary):
        """Actual post-projection marker errors and integrated relative fluxes."""
        sampled = self.sample_velocity(boundary.position_m)
        target = torch.as_tensor(boundary.target_velocity_m_s, device=self.device, dtype=self.dtype)
        error = sampled - target
        normal_only = (
            torch.zeros(len(error), device=self.device, dtype=torch.bool)
            if boundary.normal_only is None
            else torch.as_tensor(boundary.normal_only, device=self.device, dtype=torch.bool)
        )
        full_error = error[~normal_only]
        result = {
            "velocity_error_rms_m_s": float(full_error.square().mean().sqrt())
            if full_error.numel()
            else None,
            "velocity_error_max_m_s": float(full_error.norm(dim=1).max())
            if full_error.numel()
            else None,
        }
        if boundary.normal is None or boundary.area_m2 is None:
            return result
        normal = torch.as_tensor(boundary.normal, device=self.device, dtype=self.dtype)
        area = torch.as_tensor(boundary.area_m2, device=self.device, dtype=self.dtype)
        wall = (
            torch.zeros_like(sampled)
            if boundary.wall_velocity_m_s is None
            else torch.as_tensor(boundary.wall_velocity_m_s, device=self.device, dtype=self.dtype)
        )
        normal_error = (error * normal).sum(-1)
        if bool(normal_only.any()):
            result["normal_only_error_rms_m_s"] = float(
                normal_error[normal_only].square().mean().sqrt()
            )
            result["normal_only_error_max_m_s"] = float(normal_error[normal_only].abs().max())
            result["flux_quadrature"] = "normal-only rows; full-velocity centroid rows excluded"
            # Combined boundaries contain overlapping centroid and distributed
            # surface quadratures. Integrating both would double-count flux.
            sampled, target, wall, normal, area, normal_error = (
                value[normal_only] for value in (sampled, target, wall, normal, area, normal_error)
            )
        result["normal_error_rms_m_s"] = float(
            (normal_error.square() * area).sum().div(area.sum()).sqrt()
        )
        result["absolute_flux_error_m3_s"] = float((normal_error * area).sum())
        result["target_absolute_flux_m3_s"] = float(((target * normal).sum(-1) * area).sum())
        groups = (
            torch.zeros(len(area), device=self.device, dtype=torch.long)
            if boundary.port_id is None
            else torch.as_tensor(boundary.port_id, device=self.device, dtype=torch.long)
        )
        if boundary.port_id is not None and bool(normal_only.any()):
            groups = groups[normal_only]
        entries = []
        for group in torch.unique(groups).tolist():
            select = groups == group
            actual = (((sampled - wall) * normal).sum(-1) * area)[select].sum()
            wanted = (((target - wall) * normal).sum(-1) * area)[select].sum()
            entries.append(
                {
                    "group_id": group,
                    "relative_flux_m3_s": float(actual),
                    "target_relative_flux_m3_s": float(wanted),
                    "flux_error_m3_s": float(actual - wanted),
                }
            )
        result["groups"] = entries
        return result

    def initialize_boundary(self, boundary):
        """Constrain the explicitly supplied initial state without advancing time.

        A newly constructed solver starts from zero, so this is a minimum-norm
        projected immersed correction of zero, not an inferred developed-flow
        history. Replay callers should save this startup assumption explicitly.
        """
        self.velocity = self._project_only(self.velocity)
        self._boundary_correction(boundary)
        self.pressure_pa.zero_()
        result = self.diagnostics()
        result["boundary"] = self.boundary_diagnostics(boundary)
        result["initialization"] = "projected correction of the explicitly supplied velocity state"
        return result

    def numerical_policy_snapshot(self):
        """Report the actual per-instance controls, including direct runtime overrides."""
        policy = self.numerical_policy
        snapshot = deepcopy(policy.to_dict() if hasattr(policy, "to_dict") else policy) or {
            "schema_version": 1,
            "command": "VorticalFlow",
            "groups": {},
            "sources": {},
        }
        values = {
            "iterations": self.boundary_max_iterations,
            "relative": self.boundary_rtol,
            "absolute_m_s": self.boundary_atol_m_s,
            "target_relative": self.boundary_relative_tolerance,
            "tolerance_mode": self.boundary_tolerance_mode,
            "regularization": self.boundary_regularization,
            "cfl": self.cfl,
            "max_actual_cfl": self.max_actual_cfl,
            "max_cfl_retries": self.max_cfl_retries,
            "max_substeps": self.max_substeps,
            "max_timestep_ms": self.max_timestep_s * 1000,
        }
        group = snapshot.setdefault("groups", {}).setdefault("flow", {})
        sources = snapshot.setdefault("sources", {}).setdefault("flow", {})
        for key, value in values.items():
            if key not in group or group[key] != value:
                sources[key] = "runtime instance"
            group[key] = value
        return snapshot

    def diagnostics(self):
        divergence = self.divergence()
        curl = self.vorticity_s_inv()
        volume = self.spacing_m.prod()
        return {
            "time_s": self.time_s,
            "step_count": self.step_count,
            "divergence_rms_s_inv": float(divergence.square().mean().sqrt()),
            "divergence_max_s_inv": float(divergence.abs().max()),
            "max_speed_m_s": float(self.cell_center_velocity_m_s().norm(dim=0).max()),
            "kinetic_energy_box_j": float(
                0.5 * self.density_kg_m3 * self.velocity.square().sum() * volume
            ),
            "enstrophy_box_m3_s2": float(0.5 * curl.square().sum() * volume),
            "kinematic_viscosity_m2_s": self.kinematic_viscosity_m2_s,
            "boundary_solve": self.last_boundary_solve,
            "numerical_policy": self.numerical_policy_snapshot(),
        }

    @annotate("fluid.internal_step")
    def _candidate_step(self, timestep, boundary, speed_rate):
        """Provisional fluid update; the caller alone accepts its physical time."""
        if self.explicit_cuda_graph:
            self.velocity, impulse, stage_rates = self._explicit_graphed(timestep)
        else:
            self.velocity, impulse, stage_rates = self._explicit_stages(self.velocity, timestep)
        penalty = getattr(boundary, "penalty", None) if boundary is not None else None
        if penalty is not None:
            impulse += self._apply_penalty(penalty)
        self._extra_values = None
        # Merged reads: the stage and post-boundary rates come with the marker diagnostics.
        extra = (
            (lambda: [*stage_rates.unbind(), self._speed_rate(self.velocity)])
            if self.host_reads
            else None
        )
        if boundary is not None:
            impulse += (
                self._boundary_correction(boundary, extra=extra)
                if self.boundary_initial_guess == "zero"
                else self._boundary_correction(boundary, timestep_s=timestep, extra=extra)
            )
        self.pressure_pa = self.density_kg_m3 * impulse / timestep
        if self._extra_values is not None:
            rates, self._extra_values = self._extra_values, None
        else:
            rates = torch.cat((stage_rates, self._speed_rate(self.velocity)[None])).tolist()
        if self.host_reads:
            # The next substep's CFL rate if this state is accepted unchanged.
            self._rate_cache = (self.velocity, self.velocity._version, rates[3])
        stage_courant = timestep * max(speed_rate, *rates[:3])
        post_courant = timestep * rates[3]
        return stage_courant, post_courant

    def _explicit_stages(self, velocity, timestep):
        """SSP-RK3 transport with projections and half-step viscosity on both sides.

        ``timestep`` is a float or a device scalar (graph replay)."""
        start = self._diffuse(velocity, 0.5 * timestep)
        first, p1 = self.project_velocity(start + timestep * self.momentum_rhs(start))
        second, p2 = self.project_velocity(
            0.75 * start + 0.25 * (first + timestep * self.momentum_rhs(first))
        )
        third, p3 = self.project_velocity(
            start / 3 + 2 * (second + timestep * self.momentum_rhs(second)) / 3
        )
        # Measure before immersed forcing: zero viscosity can alias third and
        # self.velocity, and forcing then changes that tensor in place.
        # Device values now; read together with the post-boundary value (one host sync).
        stage_rates = torch.stack([self._speed_rate(stage) for stage in (first, second, third)])
        return (
            self._diffuse(third, 0.5 * timestep),
            self._diffuse(p1 / 6 + 2 * p2 / 3 + p3, 0.5 * timestep),
            stage_rates,
        )

    def _explicit_graphed(self, timestep):
        state = self._explicit
        if state is None or state["input"].shape != self.velocity.shape:
            import gc

            source = self.velocity.clone()
            step = torch.zeros((), device=self.device, dtype=self.dtype)
            step.fill_(timestep)
            # Warm up (cuFFT plans, kernel modules) eagerly before capture.
            self._explicit_stages(source, step)
            torch.cuda.synchronize(self.device)
            graph = torch.cuda.CUDAGraph()
            gc.collect()
            enabled = gc.isenabled()
            gc.disable()
            try:
                with torch.cuda.graph(graph, capture_error_mode=kernels.GRAPH_CAPTURE_MODE):
                    outputs = self._explicit_stages(source, step)
            finally:
                if enabled:
                    gc.enable()
            state = self._explicit = {
                "graph": graph,
                "input": source,
                "step": step,
                "outputs": outputs,
            }
        state["input"].copy_(self.velocity)
        state["step"].fill_(timestep)
        state["graph"].replay()
        velocity, impulse, rates = state["outputs"]
        # Fresh tensors: later forcing updates the state in place.
        return velocity.clone(), impulse.clone(), rates.clone()

    @annotate("fluid.penalty")
    def _apply_penalty(self, penalty):
        """Diffuse-interface relaxation toward a prescribed sheet velocity, then projection."""
        transfer = self._physical_transfer(penalty["position_m"])
        weight = (penalty["area_m2"] / self.spacing_m[0] ** 2)[:, None].expand(-1, 3)
        density = transfer.spread(weight.contiguous())
        momentum = transfer.spread((weight * penalty["velocity_m_s"]).contiguous())
        chi = (penalty["scale"] * density).clamp(0, 1)
        sheet = momentum / density.clamp_min(1e-12)
        open_fraction = penalty.get("open_fraction")
        if open_fraction is not None:
            # Porous band: after n sweeps the fraction phi of the velocity relative to the
            # leaflet survives, (1 - chi_eff)**n = phi where the band saturates (chi = 1).
            open_density = transfer.spread((weight * open_fraction[:, None]).contiguous())
            phi = (open_density / density.clamp_min(1e-12)).clamp(0, 1)
            chi = chi * (1 - phi.pow(1.0 / int(penalty.get("iterations", 1))))
        impulse = 0
        # Repeated relax-project sweeps approach the divergence-free field that matches
        # the sheet velocity inside the band (an implicit Brinkman limit as sweeps grow).
        if self.fused_kernels and chi.shape == self.velocity.shape:
            # The sweeps' impulses add linearly in k-space: one inverse FFT instead of one each.
            chi, sheet = chi.contiguous(), sheet.contiguous()
            scale = 1.0 / math.prod(self.shape)
            spectral = None
            for sweep in range(int(penalty.get("iterations", 1))):
                blended = kernels.blend(self.velocity.contiguous(), chi, sheet)
                transformed = torch.fft.rfftn(blended, dim=(-3, -2, -1))
                if spectral is None:
                    spectral = torch.empty_like(transformed[0])
                kernels.project_impulse(
                    transformed,
                    self.gradient_symbol,
                    self.inverse_laplacian,
                    spectral,
                    scale,
                    accumulate=sweep > 0,
                )
                self.velocity = torch.fft.irfftn(
                    transformed, s=self.shape, dim=(-3, -2, -1), norm="forward"
                )
            if spectral is not None:
                impulse = torch.fft.irfftn(spectral, s=self.shape, dim=(-3, -2, -1), norm="forward")
            self.last_penalty = {"chi": chi}
            return impulse
        for _ in range(int(penalty.get("iterations", 1))):
            blended = self.velocity + chi * (sheet - self.velocity)
            self.velocity, step = self.project_velocity(blended)
            impulse = impulse + step
        self.last_penalty = {"chi": chi}
        return impulse

    @annotate("fluid.advance")
    def advance(
        self,
        dt_s: float,
        boundary: MarkerBoundary | Callable[[float], MarkerBoundary] | None = None,
        *,
        max_substeps=10000,
    ):
        """Advance with optional transactional measured-CFL rejection.

        The older default has no measured-CFL rejection. When max_actual_cfl
        is enabled, rejected substeps restore velocity, pressure and diagnostics
        before halving the SAME substep and resampling its true endpoint. No
        rejected physical time is accepted. Exhausting the bounded retries (or
        another exception) restores the entire advance interval's input state.
        Boundary callbacks must be pure time samples; external callback side
        effects cannot be rolled back by the fluid solver.
        """
        max_substeps = numerical_value(self, "flow", "max_substeps", max_substeps)
        self.max_substeps = max_substeps
        original = (
            self.velocity,
            self.pressure_pa,
            self.time_s,
            self.step_count,
            self.last_boundary_solve,
            self._boundary_previous,
        )
        try:
            if self.deferred_marker_checks:
                self._pending_marker_flags = torch.zeros((), device=self.device, dtype=torch.int32)
            try:
                result = self._advance_interval(dt_s, boundary, max_substeps=max_substeps)
            finally:
                flags, self._pending_marker_flags = self._pending_marker_flags, None
            if flags is not None:
                flags = int(flags)
                if flags & 1:
                    raise ValueError("Marker positions must be finite")
                if flags & 2:
                    raise ValueError("CBS markers need a two-cell margin inside the periodic box")
            return result
        except (Exception, KeyboardInterrupt):
            self._boundary_previous = original[-1]
            if self.max_actual_cfl is not None or self._guarded:
                (
                    self.velocity,
                    self.pressure_pa,
                    self.time_s,
                    self.step_count,
                    self.last_boundary_solve,
                    self._boundary_previous,
                ) = original
            raise

    def _advance_interval(
        self,
        dt_s: float,
        boundary: MarkerBoundary | Callable[[float], MarkerBoundary] | None = None,
        *,
        max_substeps=10000,
    ):
        """Advance through the full interval with measured adaptive CFL limits.

        A callback receives absolute endpoint time for each accepted substep, so
        prescribed surface motion can be sampled at every fluid step. A fixed
        boundary is appropriate only when the caller already resolves its motion.
        Viscosity is integrated exactly for the discrete Laplacian with Strang
        splitting; momentum transport uses projected SSP RK3. Endpoint immersed
        forcing is a first-order boundary split and must be refined in time.
        """
        if not math.isfinite(dt_s) or dt_s <= 0:
            raise ValueError("A finite positive flow interval is required")
        end = self.time_s + dt_s
        substeps, maximum_courant = 0, 0.0
        maximum_transport_courant, maximum_post_boundary_courant = 0.0, 0.0
        timestep_min, timestep_max = dt_s, 0.0
        speed_peak = self.cell_center_velocity_m_s().norm(dim=0).max()
        peak_bits = None
        boundary_records = []
        cfl_rejections, rejected_courant_max = 0, 0.0
        rejected_timestep_min = None
        final_boundary = None
        # Reuse the final target for the speed estimate; evaluate the moving
        # geometry again only at each actual accepted fluid-step endpoint.
        candidate_boundary = boundary(end) if callable(boundary) else boundary
        target_speed_rate = 0.0
        if candidate_boundary is not None:
            targets = torch.as_tensor(
                candidate_boundary.target_velocity_m_s, device=self.device, dtype=self.dtype
            )
            if targets.numel():
                target_speed_rate = float((targets.abs().amax(0) / self.spacing_m).sum())
        while self.time_s < end - 1e-14 * max(1, abs(end)):
            if substeps >= max_substeps:
                raise RuntimeError("Flow CFL subdivision exceeded max_substeps")
            cache = self._rate_cache
            speed_rate = (
                cache[2]
                if cache is not None
                and cache[0] is self.velocity
                and cache[1] == self.velocity._version
                else float(self._speed_rate(self.velocity))
            )
            speed_rate = max(speed_rate, target_speed_rate)
            timestep = min(
                end - self.time_s, self.max_timestep_s, self.cfl / max(speed_rate, 1e-30)
            )
            saved_velocity, saved_pressure, saved_solve, saved_previous = (
                self.velocity,
                self.pressure_pa,
                self.last_boundary_solve,
                self._boundary_previous,
            )
            for retry in range(self.max_cfl_retries + 1):
                final_boundary = (
                    boundary(self.time_s + timestep) if callable(boundary) else boundary
                )
                stage_courant, post_boundary_courant = self._candidate_step(
                    timestep, final_boundary, speed_rate
                )
                actual = (
                    max(stage_courant, post_boundary_courant)
                    if math.isfinite(stage_courant) and math.isfinite(post_boundary_courant)
                    else math.inf
                )
                if self.max_actual_cfl is None or (
                    math.isfinite(actual) and actual <= self.max_actual_cfl
                ):
                    break
                (
                    self.velocity,
                    self.pressure_pa,
                    self.last_boundary_solve,
                    self._boundary_previous,
                ) = (
                    saved_velocity,
                    saved_pressure,
                    saved_solve,
                    saved_previous,
                )
                cfl_rejections += 1
                rejected_courant_max = max(rejected_courant_max, actual)
                rejected_timestep_min = (
                    timestep
                    if rejected_timestep_min is None
                    else min(rejected_timestep_min, timestep)
                )
                if retry == self.max_cfl_retries:
                    raise RuntimeError(
                        f"Measured CFL {actual:g} exceeds {self.max_actual_cfl:g}; "
                        "retry budget exhausted; interval rolled back"
                    )
                timestep *= 0.5
            if final_boundary is not None:
                boundary_records.append(self.last_boundary_solve.copy())
            maximum_transport_courant = max(maximum_transport_courant, stage_courant)
            maximum_post_boundary_courant = max(
                maximum_post_boundary_courant, post_boundary_courant
            )
            # Device running maximum; read once after the interval.
            if self.host_reads:
                # One fused pass (same cell-center speed; float rounding of the norm may differ).
                if peak_bits is None:
                    peak_bits = speed_peak.reshape(1).view(torch.int32).clone()
                kernels.cell_speed_max(self.velocity, peak_bits, self.shape)
            else:
                speed_peak = torch.maximum(
                    speed_peak, self.cell_center_velocity_m_s().norm(dim=0).max()
                )
            timestep_min, timestep_max = min(timestep_min, timestep), max(timestep_max, timestep)
            self.time_s += timestep
            self.step_count += 1
            substeps += 1
            if self.substep_callback is not None:
                # One-way consumers (nested valve patches) see only accepted substeps.
                self.substep_callback(self.time_s - timestep, self.time_s, final_boundary)
            maximum_courant = max(maximum_courant, stage_courant, post_boundary_courant)
        maximum_speed = float(speed_peak if peak_bits is None else peak_bits.view(torch.float32)[0])
        if not bool(torch.isfinite(self.velocity).all()):
            raise FloatingPointError("Non-finite fluid velocity after Navier--Stokes step")
        result = self.diagnostics()
        summary = {
            "boundary_substeps": len(boundary_records),
            "previous_guess_used_substeps": sum(
                r.get("previous_guess_used", False) for r in boundary_records
            ),
            "previous_guess_zero_restarts": sum(
                r.get("previous_guess_restarted_zero", False) for r in boundary_records
            ),
            "reliable_residual_restarts": sum(
                r.get("reliable_residual_restarts", 0) for r in boundary_records
            ),
            "regularized_residual_rms_max_m_s": max(
                (r.get("regularized_residual_rms_m_s", 0.0) for r in boundary_records),
                default=None,
            ),
            "regularized_residual_to_tolerance_max": max(
                (
                    r["regularized_residual_to_tolerance"]
                    for r in boundary_records
                    if r.get("regularized_residual_to_tolerance") is not None
                ),
                default=None,
            ),
            "regularized_nonconverged_substeps": sum(
                not r.get("converged_regularized_system", True) for r in boundary_records
            ),
            "true_regularized_nonconverged_substeps": sum(
                not r.get("true_regularized_residual_passed", True) for r in boundary_records
            ),
            "breakdown_substeps": sum(bool(r.get("breakdown", False)) for r in boundary_records),
            "iterations_max": max((r["iterations"] for r in boundary_records), default=0),
            "iterations_total": sum(r["iterations"] for r in boundary_records),
            "velocity_residual_rms_min_m_s": min(
                (r.get("velocity_residual_rms_m_s", 0.0) for r in boundary_records), default=None
            ),
            "velocity_residual_rms_max_m_s": max(
                (r.get("velocity_residual_rms_m_s", 0.0) for r in boundary_records), default=None
            ),
            "velocity_residual_max_min_m_s": min(
                (r.get("velocity_residual_max_m_s", 0.0) for r in boundary_records), default=None
            ),
            "velocity_residual_max_max_m_s": max(
                (r.get("velocity_residual_max_m_s", 0.0) for r in boundary_records), default=None
            ),
            "max_speed_m_s": maximum_speed,
            "maximum_transport_stage_courant": maximum_transport_courant,
            "maximum_post_boundary_courant": maximum_post_boundary_courant,
            "maximum_advective_courant": maximum_courant,
            "timestep_min_s": timestep_min,
            "timestep_mean_s": dt_s / substeps,
            "timestep_max_s": timestep_max,
            "regularized_nonconvergence_is_not_a_physical_boundary_error_test": True,
            "weighted_constraint_residual_rms_max_m_s": max(
                (r.get("weighted_constraint_residual_rms_m_s", 0.0) for r in boundary_records),
                default=None,
            ),
            "normal_only_error_rms_max_m_s": max(
                (
                    r["normal_only_error_rms_m_s"]
                    for r in boundary_records
                    if r.get("normal_only_error_rms_m_s") is not None
                ),
                default=None,
            ),
            "normal_only_error_max_max_m_s": max(
                (
                    r["normal_only_error_max_m_s"]
                    for r in boundary_records
                    if r.get("normal_only_error_max_m_s") is not None
                ),
                default=None,
            ),
            "max_actual_cfl_limit": self.max_actual_cfl,
            "cfl_rejected_substeps": cfl_rejections,
            "rejected_actual_cfl_max": rejected_courant_max,
            "rejected_timestep_min_s": rejected_timestep_min,
        }
        result.update(
            {
                "substeps": substeps,
                "maximum_advective_courant": maximum_courant,
                "substep_boundary_summary": summary,
            }
        )
        if final_boundary is not None:
            result["boundary"] = self.boundary_diagnostics(final_boundary)
        return result
