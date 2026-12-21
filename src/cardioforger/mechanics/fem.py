"""Device-resident Newmark/Newton solver with replaceable element/linear backends.

The Newton tangent element matrices come from a directional FP32 dual-number kernel;
forces, J, the damping-initialization tangent, assembly and the true residual are FP64.
With the AMG preconditioner and inexact Newton the inner BiCGSTAB iterates in FP32 under
the FP64 true-residual guard (``mechanical_krylov_fp32.py``); other solves use FP64
operators and Krylov vectors.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.mechanics.boundary_tangent import (
    SumBoundaryTangent,
    pressure_linearize,
)
from cardioforger.mechanics.kernels import Kernels
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_options import NewtonSolveOptions


@dataclass
class MechanicalState:
    position: torch.Tensor
    velocity: torch.Tensor
    acceleration: torch.Tensor
    relative_residual: float = float("nan")
    minimum_jacobian: float = float("nan")
    damping: torch.Tensor | None = None


@dataclass(frozen=True)
class PreparedDynamics:
    predicted_position: torch.Tensor
    predicted_velocity: torch.Tensor
    damping: torch.Tensor
    dynamic_tangent: torch.Tensor
    newmark_options: NewmarkOptions | None = None


class Mechanics:
    def __init__(
        self,
        case,
        *,
        newton_iterations=6,
        linear_iterations=240,
        upstream_damping_history=True,
        use_cuda_graph=False,
        linear_solve_options=None,
        newton_solve_options=None,
        newmark_options=None,
        pod_predictor=None,
    ):
        self.case = case
        self.kernels = Kernels()
        self.newton_iterations = newton_iterations
        self.linear_iterations = linear_iterations
        self.upstream_damping_history = upstream_damping_history
        self.use_cuda_graph = use_cuda_graph
        self._linear_graph = None
        self._spatial_preconditioner = None
        self.linear_solve_options = linear_solve_options or LinearSolveOptions()
        self.newton_solve_options = newton_solve_options or NewtonSolveOptions()
        self.newmark_options = NewmarkOptions() if newmark_options is None else newmark_options
        self.pod_predictor = pod_predictor
        self._conditional_linear_graph = None
        self.linear_iterations_total = torch.zeros((), dtype=torch.int64, device=case.nodes.device)
        self.linear_solves_total = torch.zeros((), dtype=torch.int64, device=case.nodes.device)
        self.linear_guard_fallbacks_total = torch.zeros(
            (), dtype=torch.int64, device=case.nodes.device
        )
        self.linear_skipped_solves_total = torch.zeros(
            (), dtype=torch.int64, device=case.nodes.device
        )
        # Solves whose FP32 Krylov candidate was refined in the graph before the guard.
        self.linear_refinements_total = torch.zeros((), dtype=torch.int64, device=case.nodes.device)
        # Newton iterations not run because of NewtonSolveOptions.exit_when_converged.
        self.newton_iterations_avoided_total = 0
        # Host-known result of the last advance: it left its Newton loop because the assembled
        # residual was below the skip tolerance (1e-8 relative, ten times stricter than the
        # acceptance tolerance), a decision the loop reads on the host anyway.
        self.last_solve_exited_converged = False
        self._preconditioner_cache = None
        self._preconditioner_override = None
        self._recycle_space = None
        self._assembled_element_operator = None
        self._assembled_boundary_operator = None
        self._active_assembled_operator = None
        self._amg = None
        self._amg_age = 0
        self.amg_setups_total = 0
        self.indices = case.cells.flatten()
        self.free = ~case.fixed
        self.tension = torch.zeros_like(case.volume)
        self.basis_inverse = torch.linalg.inv(case.basis).contiguous()
        mass_volume = case.volume if case.original_volume is None else case.original_volume
        self.mass = (
            (
                torch.ones((4, 4), device=case.nodes.device, dtype=case.nodes.dtype)
                + torch.eye(4, device=case.nodes.device, dtype=case.nodes.dtype)
            )[None, :, None, :, None]
            * torch.eye(3, device=case.nodes.device, dtype=case.nodes.dtype)[None, None, :, None, :]
            * (mass_volume * case.parameters[:, 9] / 20)[:, None, None, None, None]
        ).reshape(-1, 12, 12)
        if self.linear_solve_options.preconditioner == "spatial8":
            if self.pod_predictor is not None:
                raise ValueError("Test spatial8 and POD separately")
            self._configure_spatial_preconditioner()

    @property
    def newmark_options(self):
        return self._newmark_options

    @newmark_options.setter
    def newmark_options(self, options):
        if not isinstance(options, NewmarkOptions):
            raise TypeError("newmark_options must be NewmarkOptions")
        self._newmark_options = options

    @property
    def linear_solve_options(self):
        return self._linear_solve_options

    @linear_solve_options.setter
    def linear_solve_options(self, options):
        if not isinstance(options, LinearSolveOptions):
            raise TypeError("linear_solve_options must be LinearSolveOptions")
        if options.preconditioner == "spatial8" and hasattr(self, "free"):
            if getattr(self, "pod_predictor", None) is not None:
                raise ValueError("Test spatial8 and POD separately")
            self._configure_spatial_preconditioner()
        self._linear_solve_options = options

    def _configure_spatial_preconditioner(self):
        """One explicit configuration boundary; no topology copies in a solve."""
        from cardioforger.solvers.spatial_preconditioning import (
            SpatialPatchInverse,
            connected_patches,
        )

        if self.case.nodes.device.type != "cuda":
            raise ValueError("spatial8 requires CUDA")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Configure spatial8 outside CUDA capture/physical advances")
        if getattr(self, "_spatial_preconditioner", None) is None:
            groups = connected_patches(
                self.case.cells.detach().cpu().numpy(), self.case.nodes.detach().cpu().numpy()
            )
            self._spatial_preconditioner = SpatialPatchInverse(groups, self.free)

    def initial_state(self, pressure_pa=None, *, settle=True):
        state = MechanicalState(
            (
                self.case.nodes
                if self.case.initial_position is None
                else self.case.initial_position
            ).clone(),
            torch.zeros_like(self.case.nodes),
            torch.zeros_like(self.case.nodes),
        )
        if self.upstream_damping_history:
            if self.case.metadata.get("loaded_unloaded_state"):
                c = self.case
                force = torch.empty((len(c.cells), 12), device=c.nodes.device, dtype=c.nodes.dtype)
                stiffness = torch.empty(
                    (len(c.cells), 12, 12), device=c.nodes.device, dtype=c.nodes.dtype
                )
                jac = torch.empty_like(c.volume)
                self.kernels.call(
                    "element",
                    len(c.cells),
                    c.original_nodes,
                    c.cells,
                    c.original_gradient.contiguous(),
                    c.original_basis.contiguous(),
                    torch.linalg.inv(c.original_basis).contiguous(),
                    c.original_volume,
                    c.parameters,
                    self.tension,
                    self.tension,
                    force,
                    stiffness,
                    jac,
                )
            else:
                _, stiffness, _ = self.elements(state.position)
            # Upstream adds into its previous damping matrix before scaling.
            # Preserve both initialization and its zero-time solve explicitly.
            state.damping = 500 * self.mass + 0.005 * stiffness
            if not self.case.metadata.get("loaded_unloaded_state"):
                state.damping = state.damping * 1.005
        if self.case.metadata.get("loaded_unloaded_state") and settle:
            state, _ = self.advance(state, 0.001, pressure_pa or {})
            # CBSolver::PrepareSimulation resets these after its final zero-time
            # SolverStep, while retaining the settled position and damping matrix.
            state.velocity.zero_()
            state.acceleration.zero_()
            # Run's first pass solves t=0 once more before exporting it. Since
            # prevTime is still zero it retains the preparation damping matrix.
            state, _ = self.advance(state, 0.001, pressure_pa or {}, update_damping=False)
        return state

    def elements(self, position, tension=None, *, tangent=True, tangent_fp32=False):
        """Evaluate shared constitutive force/J, optionally returning the full tangent.

        The scalar kernel has neither dual derivatives nor a tangent allocation.
        Tangent evaluations and the default residual path remain explicit. The default
        tangent is the FP64 dual-number kernel (damping initialization, references).
        ``tangent_fp32`` selects the Newton tangent: the directional FP32 dual-number
        kernel (same constitutive formulas, one derivative direction per pass) for the
        element matrices, with force and J from the FP64 scalar kernel.
        """
        c = self.case
        tension_gradient = self.tension
        if isinstance(tension, tuple):
            tension, tension_gradient = tension
        force = torch.empty((len(c.cells), 12), device=position.device, dtype=position.dtype)
        stiffness = (
            torch.empty((len(c.cells), 12, 12), device=position.device, dtype=position.dtype)
            if tangent
            else None
        )
        jac = torch.empty_like(c.volume)
        arguments = (
            position,
            c.cells,
            c.gradient.contiguous(),
            c.basis.contiguous(),
            self.basis_inverse,
            c.volume,
            c.parameters,
            self.tension if tension is None else tension,
        )
        if tangent and tangent_fp32:
            self.kernels.call(
                "element_tangent_f32_dir", len(c.cells), *arguments, tension_gradient, stiffness
            )
            self.kernels.call("element_force", len(c.cells), *arguments, force, jac)
        elif tangent:
            self.kernels.call(
                "element", len(c.cells), *arguments, tension_gradient, force, stiffness, jac
            )
        else:
            self.kernels.call("element_force", len(c.cells), *arguments, force, jac)
        return self.scatter(force), stiffness, jac

    def _residual_elements(self, position, tension=None):
        if getattr(self, "newton_solve_options", NewtonSolveOptions()).force_only_residuals:
            return self.elements(position, tension, tangent=False)
        return self.elements(position, tension)

    def scatter(self, element_values):
        out = torch.zeros_like(self.case.nodes)
        return out.index_add_(0, self.indices, element_values.reshape(-1, 3)) * self.free

    def apply(self, matrix, vector):
        vector = (vector * self.free).contiguous()
        if self._active_assembled_operator is not None:
            return self._active_assembled_operator(vector) * self.free
        out = torch.zeros_like(vector)
        self.kernels.call(
            "apply_elements", len(self.case.cells), self.case.cells, matrix, vector, out
        )
        return out * self.free

    def pressure_force(self, position, pressures):
        out = torch.zeros_like(position)
        for label, pressure in pressures.items():
            faces = self.case.surfaces[label]
            corners = position[faces]
            area_normal = torch.linalg.cross(
                corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0]
            )
            force = -pressure * area_normal / 6
            out.index_add_(0, faces.reshape(-1), force[:, None].expand(-1, 3, -1).reshape(-1, 3))
        return out * self.free

    def _hand_newmark_state(self, boundary, predicted_x, predicted_v, dt):
        """Give a rate-dependent boundary (the sac film's dashpot) the Newmark predictor and
        ``gamma/(beta dt)`` of this advance, so that it evaluates the velocity of any trial
        position as ``v_pred + gamma/(beta dt) (x - x_pred)``. Boundaries without the hook
        are not touched."""
        hook = getattr(boundary, "set_newmark_state", None)
        if hook is not None:
            options = self.newmark_options
            hook(predicted_x, predicted_v, options.gamma / (options.beta * dt))

    def _external_force(self, position, pressure_pa, boundary):
        """Follower pressure plus optional boundary force of the Newmark residual.

        A boundary exposing ``graph_external_force`` evaluates the same sum from a
        captured CUDA graph; its result is valid until that boundary's next evaluation.
        """
        hook = getattr(boundary, "graph_external_force", None)
        if hook is not None:
            with region("mech.boundary"):
                return hook(self, position, pressure_pa)
        external = self.pressure_force(position, pressure_pa)
        if boundary is not None:
            with region("mech.boundary"):
                external = external + boundary.force(position)
        return external

    def _element_operator(self):
        if self._assembled_element_operator is None:
            from cardioforger.mechanics.assembled_operator import (
                AssembledElementOperator,
            )

            # Static topology preparation is a one-time setup boundary.
            # Subsequent reassembly, solves and graph replay stay on CUDA.
            self._assembled_element_operator = AssembledElementOperator(
                self.case.cells.detach().cpu().numpy(),
                len(self.case.nodes),
                device=self.case.nodes.device,
            )
        return self._assembled_element_operator

    def _assembled_dynamics(self):
        """Whether Newmark mass/damping/dynamic terms use assembled CSR values.

        Applies with the assembled operator, the AMG preconditioner and conditional
        termination without recycling or POD: no solve path then reads the element
        tangent matrix, so the dynamic term is assembled once per step and added to the
        assembled stiffness, and the residual's inertial terms use assembled mass and
        damping. Other configurations use the element-matrix products.
        """
        options = self.linear_solve_options
        return (
            options.operator_backend in ("assembled", "assembled_full")
            and options.preconditioner == "amg"
            and options.termination == "conditional"
            and not options.recycle_directions
            and getattr(self, "pod_predictor", None) is None
            and self.case.nodes.is_cuda
        )

    def _assembled_values(self, name, elements):
        """Assembled CSR values of per-element matrices, refreshed on identity/version change.

        The cache holds a reference to the source tensor, so its identity stays unique.
        """
        cache = self.__dict__.setdefault("_assembled_values_cache", {})
        entry = cache.get(name)
        if entry is not None and entry[0] is elements and entry[1] == elements._version:
            return entry[2]
        operator = self._element_operator()
        values = torch.empty_like(operator.values) if entry is None else entry[2]
        with region("mech.operator_assembly"):
            operator.assemble_into(elements, values)
        cache[name] = (elements, elements._version, values)
        return values

    def _inertial(self, accel, velocity, damping):
        """Mass and damping terms of the Newmark residual."""
        if not self._assembled_dynamics():
            return self.apply(self.mass, accel) + self.apply(damping, velocity)
        return self._element_operator().inertial(
            self._assembled_values("mass", self.mass),
            self._assembled_values("damping", damping),
            self.free,
            accel,
            velocity,
        )

    def _tangent_matrix(self, stiffness, dynamic):
        """(matrix, extra linear_solve keywords) of the Newton system.

        With assembled dynamics the dynamic term stays apart as assembled values.
        """
        if self._assembled_dynamics():
            return stiffness, {"dynamic_values": self._assembled_values("dynamic", dynamic)}
        return stiffness + dynamic, {}

    def linear_solve(
        self, matrix, rhs, extra_operator=None, *, relative_tolerance=None, dynamic_values=None
    ):
        """Prepare optional exact sparse values once, outside the Krylov graph.

        ``dynamic_values``: assembled values added to the assembled ``matrix``.
        """
        backend = self.linear_solve_options.operator_backend
        if dynamic_values is not None and backend not in ("assembled", "assembled_full"):
            raise ValueError("Separately assembled dynamic terms require an assembled operator")
        if backend in ("assembled", "assembled_full"):
            self._element_operator()
            with region("mech.operator_assembly"):
                self._assembled_element_operator.prepare(matrix)
                if dynamic_values is not None:
                    self._assembled_element_operator.values.add_(dynamic_values)
            self._active_assembled_operator = self._assembled_element_operator
            if self.linear_solve_options.preconditioner == "amg":
                with region("mech.amg_setup"):
                    self._prepare_amg()
        try:
            if backend == "assembled_full" and extra_operator is not None:
                from cardioforger.mechanics.assembled_boundary import (
                    AssembledBoundaryOperator,
                )

                if self._assembled_boundary_operator is None:
                    self._assembled_boundary_operator = AssembledBoundaryOperator(
                        len(self.case.nodes), device=self.case.nodes.device
                    )
                # Only nodal preconditioners read the boundary nodal blocks.
                self._assembled_boundary_operator.nodal_blocks = (
                    self.linear_solve_options.preconditioner != "amg"
                )
                with region("mech.operator_assembly"):
                    extra_operator = self._assembled_boundary_operator.prepare(extra_operator)
            return self._linear_solve_entry(
                matrix, rhs, extra_operator, relative_tolerance=relative_tolerance
            )
        finally:
            self._active_assembled_operator = None

    def _linear_solve_entry(self, matrix, rhs, extra_operator=None, *, relative_tolerance=None):
        """Optionally reuse an inverse and minimize the initial residual on CUDA."""
        options = self.linear_solve_options
        if relative_tolerance is not None:
            if (
                not isinstance(relative_tolerance, torch.Tensor)
                or relative_tolerance.ndim != 0
                or relative_tolerance.device != rhs.device
                or relative_tolerance.dtype != rhs.dtype
            ):
                raise ValueError(
                    "Linear relative_tolerance must be a scalar matching RHS dtype/device"
                )
            if options.termination == "conditional" and not options.inexact_newton:
                raise ValueError("A variable conditional tolerance requires inexact_newton=True")
        if options.preconditioner_reuse > 1 and options.preconditioner != "amg":
            from cardioforger.solvers.preconditioning import ReusableNodalBlocks

            if self._preconditioner_cache is None:
                self._preconditioner_cache = ReusableNodalBlocks()
            self._preconditioner_override = self._preconditioner_cache.prepare(
                self, matrix, extra_operator
            )
        else:
            self._preconditioner_override = None
        pod = getattr(self, "pod_predictor", None)
        if options.preconditioner == "spatial8" and pod is not None:
            raise ValueError("Test spatial8 and POD separately")
        if pod is not None:
            if options.recycle_directions:
                raise ValueError("Test POD and online recycling separately")

            def pod_operator(vector):
                value = self.apply(matrix, vector)
                return value if extra_operator is None else value + extra_operator(vector)

            solution = pod.solve(
                rhs,
                pod_operator,
                self.free,
                lambda remaining: self._linear_solve_impl(
                    matrix, remaining, extra_operator, relative_tolerance=relative_tolerance
                ),
            )
            self.last_linear_relative_residual = pod.last_relative_residual
            return solution
        if not options.recycle_directions:
            self._recycle_space = None
            return self._linear_solve_impl(
                matrix, rhs, extra_operator, relative_tolerance=relative_tolerance
            )
        from cardioforger.solvers.linear_recycling import RecycledInitialGuess

        if (
            self._recycle_space is None
            or self._recycle_space.capacity != options.recycle_directions
        ):
            self._recycle_space = RecycledInitialGuess(options.recycle_directions)

        def operator(vector):
            value = self.apply(matrix, vector)
            return value if extra_operator is None else value + extra_operator(vector)

        initial, remaining = self._recycle_space.initial_guess(rhs, operator, self.free)
        correction = self._linear_solve_impl(
            matrix, remaining, extra_operator, relative_tolerance=relative_tolerance
        )
        solution = initial + correction
        residual = rhs - operator(solution)
        self.last_linear_relative_residual = residual.norm() / rhs.norm().clamp_min(1e-30)
        self._recycle_space.remember(solution, rhs, residual)
        return solution

    def _prepare_amg(self):
        """Refresh the AMG hierarchy from the current assembled tangent (bounded reuse)."""
        from cardioforger.solvers.aggregation_amg import AggregationAMG

        operator = self._assembled_element_operator
        free_key = (self.free.data_ptr(), self.free._version)
        if self._amg is None or self._amg.free_key != free_key:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Prepare the AMG topology outside CUDA capture")
            self._amg = AggregationAMG(
                operator.offsets,
                operator.columns,
                self.case.nodes.detach().cpu().numpy(),
                self.free,
                pre_sweeps=self.linear_solve_options.amg_sweeps,
                post_sweeps=self.linear_solve_options.amg_sweeps,
            )
            self._amg_age = 0
        if (
            not self._amg.prepared
            or self._amg_age >= self.linear_solve_options.preconditioner_reuse
        ):
            self._amg.setup(operator.values)
            self._amg_age = 0
            self.amg_setups_total += 1
        self._amg_age += 1

    def reset_linear_accelerators(self):
        """Forget approximate histories after restore/retry; physical state is untouched."""
        if self._preconditioner_cache is not None:
            self._preconditioner_cache.clear()
        if self._recycle_space is not None:
            self._recycle_space.clear()
        if getattr(self, "_spatial_preconditioner", None) is not None:
            self._spatial_preconditioner.clear()
        if getattr(self, "_amg", None) is not None:
            self._amg_age = self.linear_solve_options.preconditioner_reuse

    def _linear_solve_impl(self, matrix, rhs, extra_operator=None, *, relative_tolerance=None):
        """Optionally replay the unchanged fixed-budget solver from a CUDA graph.

        Standard boundary tangents use copied device buffers so moving contact
        indices and matrices remain current. Other callable operators use eager
        execution. Returned solutions and residuals own their storage across calls.
        """
        if self.linear_solve_options.termination == "conditional":
            from cardioforger.solvers.linear_termination import ConditionalLinearSolve

            solve_class = ConditionalLinearSolve
            if self.linear_solve_options.vector_backend == "fused":
                from cardioforger.mechanics.mechanical_vectors import (
                    FusedMechanicalLinearSolve,
                )

                solve_class = FusedMechanicalLinearSolve
            elif self.linear_solve_options.vector_backend == "fused_reduce":
                from cardioforger.mechanics.mechanical_krylov_fp32 import (
                    Float32KrylovLinearSolve,
                )
                from cardioforger.mechanics.mechanical_reductions import (
                    BlockedReductionLinearSolve,
                    FusedReductionLinearSolve,
                )

                solve_class = FusedReductionLinearSolve
                if self.linear_solve_options.preconditioner == "amg":
                    # FP32 inner Krylov under the inexact-Newton FP64 guard; FP64 otherwise.
                    solve_class = (
                        Float32KrylovLinearSolve
                        if self.linear_solve_options.krylov_precision == "float32"
                        else BlockedReductionLinearSolve
                    )
            if self.linear_solve_options.preconditioner == "spatial8":
                from cardioforger.solvers.spatial_preconditioning import (
                    SpatialConditionalSolve,
                )

                if self._spatial_preconditioner is None:
                    raise RuntimeError("Configure spatial8 before entering a mechanical solve")
                nodal = self.prepare_preconditioner(matrix, extra_operator)
                self._spatial_preconditioner.prepare(
                    self._active_assembled_operator, extra_operator, nodal
                )
                solve_class = SpatialConditionalSolve
            signature = solve_class.signature(self, matrix, rhs, extra_operator)
            if (
                self._conditional_linear_graph is None
                or self._conditional_linear_graph.key != signature
            ):
                self._conditional_linear_graph = solve_class(self, matrix, rhs, extra_operator)
            with region("mech.bicgstab"):
                solution, residual, iterations = self._conditional_linear_graph.solve(
                    matrix, rhs, extra_operator, relative_tolerance=relative_tolerance
                )
            self.last_linear_relative_residual = residual
            self.last_linear_iterations_device = iterations
            self.linear_iterations_total.add_(iterations)
            self.linear_solves_total.add_(1)
            self.linear_guard_fallbacks_total.add_(self._conditional_linear_graph.fallback_used)
            self.linear_refinements_total.add_(self._conditional_linear_graph.refinement_used)
            return solution
        if relative_tolerance is not None and self.use_cuda_graph:
            raise ValueError(
                "A variable linear tolerance requires conditional graphs or eager execution"
            )
        if self.use_cuda_graph:
            from cardioforger.solvers.linear_graph import CUDALinearSolve

            signature = CUDALinearSolve.signature(self, matrix, rhs, extra_operator)
            if signature is not None:
                if self._linear_graph is None or self._linear_graph.key != signature:
                    self._linear_graph = CUDALinearSolve(self, matrix, rhs, extra_operator)
                with region("mech.bicgstab"):
                    solution, residual = self._linear_graph.solve(matrix, rhs, extra_operator)
                self.last_linear_relative_residual = residual
                self.linear_iterations_total.add_(self.linear_iterations)
                self.linear_solves_total.add_(1)
                return solution
        with region("mech.bicgstab"):
            solution = self._linear_solve_eager(
                matrix, rhs, extra_operator, relative_tolerance=relative_tolerance
            )
        self.linear_iterations_total.add_(self.linear_iterations)
        self.linear_solves_total.add_(1)
        return solution

    def prepare_preconditioner(self, matrix, extra_operator=None):
        """Shared point-block inverse hook; default is unchanged element Jacobi."""
        from cardioforger.solvers.preconditioning import prepare_nodal_blocks

        if self._preconditioner_override is not None:
            return self._preconditioner_override
        if self.linear_solve_options.preconditioner == "amg":
            # The AMG solve applies the V-cycle instead; its eager fixed-budget fallback
            # runs with identity nodal blocks.
            eye = torch.eye(3, device=matrix.device, dtype=matrix.dtype)
            return eye.expand(len(self.case.nodes), 3, 3)
        return prepare_nodal_blocks(
            self,
            matrix,
            extra_operator,
            mode=(
                "element"
                if self.linear_solve_options.preconditioner == "spatial8"
                else self.linear_solve_options.preconditioner
            ),
        )

    def _linear_relative_squared(self):
        relative = numerical_value(self, "mechanics", "linear_relative", 1e-10)
        # Retain the exact earlier squared literal in the reference policy.
        return 1e-20 if relative == 1e-10 else relative * relative

    def _linear_solve_eager(self, matrix, rhs, extra_operator=None, *, relative_tolerance=None):
        """Right-preconditioned BiCGSTAB; no symmetry/definiteness assumption.

        The upstream Neo-Hooke equation and follower/contact tangents can be
        nonsymmetric. Fixed iteration budgets and convergence masks stay on GPU.
        """
        inverse_blocks = self.prepare_preconditioner(matrix, extra_operator)

        def precondition(vector):
            return torch.bmm(inverse_blocks, vector[:, :, None])[:, :, 0]

        def operator(vector):
            value = self.apply(matrix, vector)
            return value if extra_operator is None else value + extra_operator(vector)

        def divide(numerator, denominator):
            valid = denominator.abs() > 1e-100
            return torch.where(valid, numerator / torch.where(valid, denominator, 1.0), 0.0)

        solution = torch.zeros_like(rhs)
        residual = rhs.clone()
        shadow = residual.clone()
        direction = torch.zeros_like(rhs)
        product = torch.zeros_like(rhs)
        rho_previous = rhs.new_ones(())
        alpha = rhs.new_ones(())
        omega = rhs.new_ones(())
        threshold = (
            rhs.square().sum() * self._linear_relative_squared() + 1e-40
            if relative_tolerance is None
            else rhs.square().sum() * relative_tolerance.square() + 1e-40
        )
        for _ in range(self.linear_iterations):
            active = residual.square().sum() > threshold
            rho = (shadow * residual).sum()
            beta = divide(rho, rho_previous) * divide(alpha, omega)
            direction = residual + beta * (direction - omega * product)
            preconditioned = precondition(direction)
            product = operator(preconditioned)
            alpha = torch.where(active, divide(rho, (shadow * product).sum()), 0.0)
            intermediate = residual - alpha * product
            second = precondition(intermediate)
            second_product = operator(second)
            omega = torch.where(
                active & (intermediate.square().sum() > threshold),
                divide((second_product * intermediate).sum(), second_product.square().sum()),
                0.0,
            )
            solution = solution + alpha * preconditioned + omega * second
            residual = intermediate - omega * second_product
            rho_previous = rho
        self.last_linear_relative_residual = (
            operator(solution) - rhs
        ).norm() / rhs.norm().clamp_min(1e-30)
        return solution

    def prepare_dynamics(self, state, dt, tension=None, *, update_damping=True):
        """Pressure-independent terms for trials from one unchanged accepted state.

        The caller owns the returned data. Rebuild it for every physical step,
        including retries, and whenever state, calcium/tension, dt or Newmark policy changes.
        Accepted state tensors, including earlier damping, are never mutated.
        """
        options = self.newmark_options
        beta, gamma = options.beta, options.gamma
        predicted_x = (
            state.position + dt * state.velocity + dt**2 * (0.5 - beta) * state.acceleration
        )
        predicted_v = state.velocity + dt * (1 - gamma) * state.acceleration
        if update_damping or state.damping is None:
            initial_position = state.position
            if (
                getattr(self, "newton_solve_options", NewtonSolveOptions()).globalization
                == "backtracking"
            ):
                from cardioforger.solvers.newton_globalization import feasible_geometry

                valid = feasible_geometry(initial_position, self.case.cells, self.case.gradient)
                initial_position = torch.where(valid, initial_position, self.case.nodes)
            initial_tension = tension(initial_position) if callable(tension) else tension
            _, initial_k, _ = self.elements(initial_position, initial_tension)
            history = (
                state.damping
                if self.upstream_damping_history and state.damping is not None
                else None
            )
            if initial_k.is_cuda and all(
                value is None or (value.shape == initial_k.shape and value.dtype == torch.float64)
                for value in (self.mass, initial_k, history)
            ):
                # One kernel with the operations and order of the tensor expressions below
                # (bitwise identical results); broadcast test doubles use the expressions.
                damping, dynamic = torch.empty_like(initial_k), torch.empty_like(initial_k)
                self.kernels.call(
                    "dynamics_terms",
                    initial_k.numel(),
                    self.mass.contiguous(),
                    initial_k,
                    np.uint64(0) if history is None else history.contiguous(),
                    np.float64(1.0 / (beta * dt**2)),
                    np.float64(gamma / (beta * dt)),
                    damping,
                    dynamic,
                )
                return PreparedDynamics(predicted_x, predicted_v, damping, dynamic, options)
            damping = 500 * self.mass + 0.005 * initial_k
            if history is not None:
                damping = damping + 0.005 * history
        else:
            damping = state.damping
        dynamic = self.mass / (beta * dt**2) + gamma / (beta * dt) * damping
        return PreparedDynamics(predicted_x, predicted_v, damping, dynamic, options)

    def advance(
        self,
        state,
        dt,
        pressure_pa,
        tension=None,
        boundary=None,
        *,
        update_damping=True,
        prepared_dynamics=None,
        initial_position=None,
        minimum_corrections=0,
    ):
        """GPU-only computation. Prepared terms must use the same integration policy.

        ``minimum_corrections`` disables the optional converged-solve skip for the first
        Newton iterations (used after a warm start so the final iterate is refined).

        Generated terms carry a checked policy tag. Untagged older/test terms
        remain supported under the upstream policy only.
        """
        with region("mech.advance"):
            integration = self.newmark_options
            beta, gamma = integration.beta, integration.gamma
            if prepared_dynamics is not None:
                prepared_policy = getattr(prepared_dynamics, "newmark_options", None)
                if (prepared_policy is None and integration != NewmarkOptions()) or (
                    prepared_policy is not None and prepared_policy != integration
                ):
                    raise ValueError(
                        "Prepared dynamics Newmark policy differs; rebuild before advance"
                    )
            if prepared_dynamics is None:
                prepared_dynamics = self.prepare_dynamics(
                    state, dt, tension, update_damping=update_damping
                )
            predicted_x = prepared_dynamics.predicted_position
            predicted_v = prepared_dynamics.predicted_velocity
            damping = prepared_dynamics.damping
            dynamic = prepared_dynamics.dynamic_tangent
            self._hand_newmark_state(boundary, predicted_x, predicted_v, dt)
            options = getattr(self, "newton_solve_options", NewtonSolveOptions())
            if initial_position is None and options.initial_guess == "accepted":
                initial_position = state.position
            if initial_position is None:
                x = predicted_x.clone()
            else:
                if (
                    initial_position.shape != predicted_x.shape
                    or initial_position.device != predicted_x.device
                    or initial_position.dtype != predicted_x.dtype
                ):
                    raise ValueError(
                        "Newton initial_position must match the mechanical coordinates"
                    )
                # The initial iterate changes; predictor, velocities, accepted
                # histories and constrained coordinates retain their original values.
                x = torch.where(self.free, initial_position, predicted_x)
            globalization = options.globalization == "backtracking"
            if globalization:
                from cardioforger.solvers.newton_globalization import (
                    backtrack,
                    feasible_geometry,
                    feasible_seed,
                )

                x, seed_valid, seed_fallback, accepted_geometry_valid = feasible_seed(
                    x,
                    state.position,
                    self.case.nodes,
                    self.case.cells,
                    self.case.gradient,
                    free=self.free,
                    constrained=predicted_x,
                )
            globalization_history = []
            self.last_newton_globalization = None
            self.last_solve_exited_converged = False
            residual_history = []
            linear_history = []
            forcing_history = []
            forcing = None
            if self.linear_solve_options.inexact_newton:
                from cardioforger.solvers.newton_forcing import NewtonForcing

                forcing = NewtonForcing(self.linear_solve_options)
            for iteration in range(self.newton_iterations):
                with region("mech.assembly"):
                    current_tension = tension(x) if callable(tension) else tension
                    force, stiffness, jac = self.elements(x, current_tension, tangent_fp32=True)
                    accel = (x - predicted_x) / (beta * dt**2)
                    velocity = predicted_v + gamma * dt * accel
                    external = self._external_force(x, pressure_pa, boundary)
                    residual = self._inertial(accel, velocity, damping) + force + external
                    residual_history.append(residual.norm())
                    terms = []
                    if pressure_pa:
                        terms.append(
                            pressure_linearize(x, self.case.surfaces, pressure_pa, self.case.fixed)
                        )
                    if boundary is not None:
                        with region("mech.boundary"):
                            terms.append(boundary.linearize(x))
                    operator = SumBoundaryTangent(tuple(terms)) if terms else None
                    rhs = -residual
                    converged = None
                    if (
                        self.linear_solve_options.skip_converged_linear_solves
                        and iteration >= minimum_corrections
                    ):
                        from cardioforger.solvers.linear_skip import converged_linear_rhs

                        rhs, converged = converged_linear_rhs(
                            residual,
                            force,
                            external,
                            relative_tolerance=numerical_value(
                                self, "mechanics", "skip_relative", 1e-8
                            ),
                        )
                        self.linear_skipped_solves_total.add_(converged)
                        if options.exit_when_converged and not globalization and bool(converged):
                            # Every later iteration would assemble the same state and
                            # skip again: pad the histories and stop (x is unchanged).
                            # No solve is launched, so nothing counts as a skipped solve.
                            self.linear_skipped_solves_total.sub_(1)
                            remaining = self.newton_iterations - iteration
                            self.newton_iterations_avoided_total += remaining
                            zero = residual.new_zeros(())
                            for _ in range(remaining):
                                if forcing is not None:
                                    forcing_history.append(forcing.tolerance(residual_history[-1]))
                                linear_history.append(zero)
                            residual_history.extend([residual_history[-1]] * (remaining - 1))
                            self.last_solve_exited_converged = True
                            break
                    matrix, assembled = self._tangent_matrix(stiffness, dynamic)
                with region("mech.linear_solve"):
                    if forcing is None:
                        step = self.linear_solve(matrix, rhs, operator, **assembled)
                    else:
                        tolerance = forcing.tolerance(residual_history[-1])
                        forcing_history.append(tolerance)
                        step = self.linear_solve(
                            matrix, rhs, operator, relative_tolerance=tolerance, **assembled
                        )
                if converged is not None:
                    # Other optional initial-guess strategies cannot move an iterate
                    # whose original assembled residual already passed this guard.
                    step = torch.where(converged, torch.zeros_like(step), step)
                linear_history.append(self.last_linear_relative_residual)
                if globalization:

                    def evaluate_trial(candidate):
                        trial_tension = tension(candidate) if callable(tension) else tension
                        trial_force, _, _ = self._residual_elements(candidate, trial_tension)
                        trial_accel = (candidate - predicted_x) / (beta * dt**2)
                        trial_velocity = predicted_v + gamma * dt * trial_accel
                        trial_external = self.pressure_force(candidate, pressure_pa)
                        if boundary is not None:
                            trial_external = trial_external + boundary.force(candidate)
                        return (
                            self._inertial(trial_accel, trial_velocity, damping)
                            + trial_force
                            + trial_external
                        )

                    choice = backtrack(
                        x,
                        step,
                        residual.norm(),
                        torch.maximum(external.norm(), force.norm()),
                        lambda candidate: feasible_geometry(
                            candidate, self.case.cells, self.case.gradient
                        ),
                        evaluate_trial,
                        options,
                    )
                    globalization_history.append(choice)
                    x = choice.position
                else:
                    x = x + step
            with region("mech.final_residual"):
                current_tension = tension(x) if callable(tension) else tension
                force, _, jac = self._residual_elements(x, current_tension)
                accel = (x - predicted_x) / (beta * dt**2)
                velocity = predicted_v + gamma * dt * accel
                external = self._external_force(x, pressure_pa, boundary)
                residual = self._inertial(accel, velocity, damping) + force + external
                scale = torch.maximum(external.norm(), force.norm()).clamp_min(1e-30)
                relative = residual.norm() / scale
            if globalization:
                # The reference-only safe evaluation cannot certify an invalid
                # accepted state. Preserve device-only failure until public validation.
                relative = torch.where(seed_valid, relative, float("inf"))
                jac = torch.where(seed_valid, jac, float("-inf"))
                self.last_newton_globalization = {
                    "seed_fallback": seed_fallback,
                    "accepted_state_feasible": accepted_geometry_valid,
                    "initial_search_feasible": seed_valid,
                    "factors": torch.stack([value.factor for value in globalization_history]),
                    "accepted": torch.stack([value.accepted for value in globalization_history]),
                    "feasible_trials": torch.stack(
                        [value.feasible for value in globalization_history]
                    ),
                    "trial_relative_residuals": torch.stack(
                        [value.relative_residuals for value in globalization_history]
                    ),
                    "trial_residual_evaluations": len(options.backtracking_factors)
                    * self.newton_iterations,
                    "residual_evaluations": (len(options.backtracking_factors) + 1)
                    * self.newton_iterations
                    + 1,
                    "evaluations_per_iteration": len(options.backtracking_factors),
                }
            self.last_newton_residuals = torch.stack([*residual_history, residual.norm()])
            self.last_linear_residuals = torch.stack(linear_history)
            self.last_linear_forcing_terms = (
                torch.stack(forcing_history) if forcing_history else None
            )
            return MechanicalState(x, velocity, accel, damping=damping), torch.stack(
                (relative, jac.min())
            )

    def newton_correction(
        self,
        dt,
        pressure_pa,
        position,
        tension=None,
        boundary=None,
        *,
        prepared_dynamics,
        relative_tolerance=None,
    ):
        """One undamped Newton correction of the unchanged Newmark residual at ``position``.

        Used by an optional joint pressure/volume predictor. It assembles exactly the
        residual and tangent of ``advance`` (no globalization) and returns the corrected
        state plus the device residual norm and force scale at the input position.
        Accepted histories are not modified; acceptance still requires a full
        ``advance`` with its unchanged final residual check.
        """
        integration = self.newmark_options
        beta, gamma = integration.beta, integration.gamma
        predicted_x = prepared_dynamics.predicted_position
        predicted_v = prepared_dynamics.predicted_velocity
        damping = prepared_dynamics.damping
        self._hand_newmark_state(boundary, predicted_x, predicted_v, dt)
        x = torch.where(self.free, position, predicted_x)
        with region("mech.assembly"):
            current_tension = tension(x) if callable(tension) else tension
            force, stiffness, _ = self.elements(x, current_tension, tangent_fp32=True)
            accel = (x - predicted_x) / (beta * dt**2)
            velocity = predicted_v + gamma * dt * accel
            external = self._external_force(x, pressure_pa, boundary)
            residual = self._inertial(accel, velocity, damping) + force + external
            terms = []
            if pressure_pa:
                terms.append(
                    pressure_linearize(x, self.case.surfaces, pressure_pa, self.case.fixed)
                )
            if boundary is not None:
                with region("mech.boundary"):
                    terms.append(boundary.linearize(x))
            operator = SumBoundaryTangent(tuple(terms)) if terms else None
            matrix, assembled = self._tangent_matrix(stiffness, prepared_dynamics.dynamic_tangent)
            scale = torch.maximum(external.norm(), force.norm()).clamp_min(1e-30)
        with region("mech.linear_solve"):
            step = self.linear_solve(
                matrix,
                -residual,
                operator,
                relative_tolerance=(
                    relative_tolerance if self.linear_solve_options.inexact_newton else None
                ),
                **assembled,
            )
        x = x + step
        accel = (x - predicted_x) / (beta * dt**2)
        velocity = predicted_v + gamma * dt * accel
        return MechanicalState(x, velocity, accel, damping=damping), residual.norm(), scale

    def step(self, state, dt, pressure_pa, tension=None, boundary=None):
        result, diagnostics = self.advance(state, dt, pressure_pa, tension, boundary)
        # Explicit public step boundary, after all Newton and Krylov iterations.
        values = diagnostics.detach().cpu().numpy()
        tolerance = numerical_value(self, "mechanics", "acceptance_relative", 1e-7)
        if not np.isfinite(values).all() or values[0] > tolerance or values[1] <= 0:
            raise RuntimeError(f"Mechanical step failed residual/Jacobian checks: {values}")
        result.relative_residual, result.minimum_jacobian = map(float, values)
        return result
