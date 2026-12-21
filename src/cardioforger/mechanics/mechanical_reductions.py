"""Optional fused BiCGSTAB iteration: multi-block reductions and one operator kernel.

The algorithm, scalars, guards, stopping rule and preconditioner are those of the
conditional reference solve. Execution differs: each iteration launches seven
kernels instead of about sixty. The element CSR, boundary CSR and low-rank
coarse-flow product run in one operator kernel; the low-rank projection skips
nodes whose factor rows are zero; dot products use per-block partials summed in a
fixed block order by the last block (deterministic, no floating-point atomics).
Floating-point summation order differs from the torch reductions, so results agree
to rounding, not bitwise. FMA contraction and fast math are disabled.

``FusedReductionLinearSolve`` serves the nodal (element/boundary-aware) preconditioners;
``BlockedReductionLinearSolve`` serves the AMG preconditioner.
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.solvers.linear_termination import ConditionalLinearSolve

THREADS = 256
ROW_LANES = 8  # lanes per CSR row in apply_operator (must divide 32)
NODE_LANES = 8  # lanes per node row in apply_operator_group (fixed in the .cu)


def _split_boundary(operator):
    """Return (assembled CSR term or None, low-rank term or None) or raise."""
    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryTangent
    from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    terms = (
        ()
        if operator is None
        else operator.terms
        if isinstance(operator, SumBoundaryTangent)
        else (operator,)
    )
    csr = [term for term in terms if isinstance(term, AssembledBoundaryTangent)]
    low_rank = [term for term in terms if isinstance(term, LowRankBoundaryTangent)]
    if len(csr) + len(low_rank) != len(terms) or len(csr) > 1 or len(low_rank) > 1:
        raise RuntimeError(
            "Fused reductions require at most one assembled boundary CSR and one low-rank term"
        )
    if low_rank and low_rank[0].factor.shape[2] > 64:
        raise RuntimeError("Fused reductions support low-rank boundaries up to rank 64")
    return (csr[0] if csr else None), (low_rank[0] if low_rank else None)


class FusedReductionLinearSolve(ConditionalLinearSolve):
    """Fused BiCGSTAB with a nodal (3x3 block) preconditioner."""

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        key = ConditionalLinearSolve.signature(solver, matrix, rhs, operator)
        if rhs.ndim != 2 or rhs.shape[1] != 3 or not len(rhs) or not rhs.is_contiguous():
            raise ValueError("Fused reductions require contiguous nonempty (nodes, 3) RHS")
        if solver._active_assembled_operator is None:
            raise RuntimeError("Fused reductions require an assembled element operator")
        _split_boundary(operator)
        return key

    def __init__(self, solver, matrix, rhs, operator):
        import cupy as cp

        self.signature(solver, matrix, rhs, operator)
        self.assembled = solver._active_assembled_operator
        self.preconditioned, self.intermediate, self.second, self.second_product = (
            torch.empty_like(rhs) for _ in range(4)
        )
        self.rho = rhs.new_empty(())
        self.ss = rhs.new_empty(())
        self.nodes = len(rhs)
        self.rows = rhs.numel()
        device = rhs.device
        multiprocessors = torch.cuda.get_device_properties(device).multi_processor_count
        self.row_lanes = ROW_LANES
        rows_per_block = (THREADS // 32) * (32 // self.row_lanes)
        self.row_blocks = max(1, (self.rows + rows_per_block - 1) // rows_per_block)
        self.node_blocks = max(1, min(4 * multiprocessors, (self.nodes + THREADS - 1) // THREADS))
        self.value_blocks = max(1, min(4 * multiprocessors, (self.rows + THREADS - 1) // THREADS))
        self.lowrank_blocks = max(1, min(2 * multiprocessors, (self.nodes + 7) // 8))
        blocks = max(self.row_blocks, self.node_blocks, self.value_blocks)
        self.partials = torch.zeros(
            max(2 * blocks, 64 * self.lowrank_blocks), dtype=rhs.dtype, device=device
        )
        self.counter = torch.zeros(1, dtype=torch.int32, device=device)
        with torch.cuda.device(device), cp.cuda.Device(device.index):
            self.reduction_module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false", f"-DROW_LANES={self.row_lanes}"),
            )
            self.reduction_kernels = {
                name: self.reduction_module.get_function(name)
                for name in (
                    "lowrank_project",
                    "apply_operator",
                    "direction_precondition",
                    "intermediate_precondition",
                    "update_solution_residual",
                )
            }
            for kernel in self.reduction_kernels.values():
                kernel.compile()
        super().__init__(solver, matrix, rhs, operator)

    def _prepare_workspace(self):
        # Called by the base constructor after cloning the operator, before capture.
        self.boundary_csr, self.low_rank = _split_boundary(self.operator)
        self.rank = 0 if self.low_rank is None else int(self.low_rank.factor.shape[2])
        self.coefficients = self.rhs.new_zeros(max(self.rank, 1))
        self.node_nonzero = torch.zeros(self.nodes, dtype=torch.uint8, device=self.device)
        offsets = self.assembled.offsets.long()
        rows = torch.repeat_interleave(
            torch.arange(self.rows, device=self.device), offsets[1:] - offsets[:-1]
        )
        self.element_rows = rows.to(torch.int32)
        self.masked_values = torch.empty_like(self.assembled.values)

    # ------------------------------------------------------------------ launches
    def _pointer(self, value):
        if value is None:
            return np.uint64(0)
        return self.cp.from_dlpack(value)

    def _launch(self, name, blocks, *args):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.reduction_kernels[name](
                (blocks,),
                (THREADS,),
                tuple(
                    self._pointer(a) if isinstance(a, torch.Tensor) or a is None else a
                    for a in args
                ),
            )

    def _project(self, vector):
        if self.low_rank is None:
            return
        self._launch(
            "lowrank_project",
            self.lowrank_blocks,
            np.int32(self.nodes),
            np.int32(self.rank),
            self.low_rank.factor,
            self.node_nonzero,
            vector,
            self.partials,
            self.coefficients,
            self.counter,
        )

    def _apply(self, vector, out, mode, other, scalar_out):
        csr = self.boundary_csr
        self._launch(
            "apply_operator",
            self.row_blocks,
            np.int32(self.rows),
            np.int32(self.rank),
            self.assembled.offsets,
            self.assembled.columns,
            self.masked_values,
            None if csr is None else csr.offsets,
            None if csr is None else csr.columns,
            None if csr is None else csr.values,
            None if self.low_rank is None else self.low_rank.factor,
            self.node_nonzero,
            self.coefficients,
            self.solver.free,
            vector,
            out,
            np.int32(mode),
            other,
            self.partials,
            self.counter,
            self.rho,
            self.residual_squared,
            self.threshold,
            self.ss,
            scalar_out,
        )

    # ------------------------------------------------------------------ algorithm
    def _initialize(self, *, set_condition=True):
        if self.low_rank is not None:
            self.node_nonzero.copy_(
                (self.low_rank.factor.reshape(self.nodes, -1) != 0).any(1).to(torch.uint8)
            )
        free = self.solver.free.reshape(-1)
        self.masked_values.copy_(
            self.assembled.values
            * (free[self.element_rows.long()] & free[self.assembled.columns.long()])
        )
        super()._initialize(set_condition=False)
        self.rho.copy_((self.shadow * self.residual).sum())
        if set_condition:
            self._condition(increment=False)

    def _iteration(self, *, set_condition=True):
        self._launch(
            "direction_precondition",
            self.node_blocks,
            np.int32(self.nodes),
            self.residual,
            self.product,
            self.inverse_blocks,
            self.rho,
            self.rho_previous,
            self.alpha,
            self.omega,
            self.direction,
            self.preconditioned,
        )
        self._project(self.preconditioned)
        # The previous product was consumed by direction_precondition above.
        self._apply(self.preconditioned, self.product, 0, self.shadow, self.alpha)
        self._launch(
            "intermediate_precondition",
            self.node_blocks,
            np.int32(self.nodes),
            self.residual,
            self.product,
            self.inverse_blocks,
            self.alpha,
            self.intermediate,
            self.second,
            self.partials,
            self.counter,
            self.ss,
        )
        self._project(self.second)
        self._apply(self.second, self.second_product, 1, self.intermediate, self.omega)
        self._update_solution_residual(set_condition)

    def _update_solution_residual(self, set_condition):
        self._launch(
            "update_solution_residual",
            self.value_blocks,
            np.int32(self.rows),
            self.preconditioned,
            self.second,
            self.intermediate,
            self.second_product,
            self.shadow,
            self.alpha,
            self.omega,
            self.solution,
            self.residual,
            self.partials,
            self.counter,
            self.rho,
            self.rho_previous,
            self.residual_squared,
            self.threshold,
            self.iterations,
            np.int32(self.maximum_iterations),
            np.int32(1 if set_condition else 0),
            np.uint64(int(self.handle) if set_condition else 0),
        )


class BlockedReductionLinearSolve(FusedReductionLinearSolve):
    """Fused BiCGSTAB preconditioned by the AMG V-cycle, with a node-block operator.

    The element and boundary operators read one neighbor index per dense 3x3 node
    block instead of one column per entry, several lanes share a node row and the
    three gathered vector values serve the three rows of each block; values, their
    order and FP64 storage are those of the assembled CSRs, products use FP64 fused
    multiply-adds. The V-cycle reads the FP64 direction and intermediate vectors
    directly (no nodal pass); the low-rank projection's final sums run over a warp per
    mode. The element matrices are not copied into the graph: with an assembled
    operator and the AMG preconditioner no captured kernel reads them. Dot products,
    scalars, guards, stopping rule, true residual and fallback are those of the
    fused-reduction solve.
    """

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        if solver.linear_solve_options.preconditioner != "amg":
            raise RuntimeError("The blocked solve requires the AMG preconditioner")
        key = FusedReductionLinearSolve.signature(solver, matrix, rhs, operator)
        amg = getattr(solver, "_amg", None)
        return (*key, None if amg is None else id(amg))

    def __init__(self, solver, matrix, rhs, operator):
        import cupy as cp

        self.amg = solver._amg
        if self.amg is None:
            raise RuntimeError("Prepare the AMG hierarchy before building the solve graph")
        assembled = solver._active_assembled_operator
        self.element_node_offsets, self.element_neighbours = assembled.node_columns()
        with torch.cuda.device(rhs.device), cp.cuda.Device(rhs.device.index):
            module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false", f"-DROW_LANES={ROW_LANES}"),
            )
            self.blocked_kernels = {
                name: module.get_function(name)
                for name in (
                    "apply_operator_group",
                    "lowrank_project_fast",
                    "direction_update",
                    "intermediate_update",
                )
            }
            for kernel in self.blocked_kernels.values():
                kernel.compile()
        self.skip_matrix_copy = True
        super().__init__(solver, matrix, rhs, operator)

    def _prepare_workspace(self):
        super()._prepare_workspace()
        self.reduction_kernels = {**self.reduction_kernels, **self.blocked_kernels}
        self.operator_blocks = (self.nodes * NODE_LANES + THREADS - 1) // THREADS
        if self.partials.numel() < 2 * self.operator_blocks:
            raise RuntimeError("Reduction partials are too small for the blocked operator")
        if self.boundary_csr is not None:
            self.boundary_node_offsets = torch.empty_like(self.boundary_csr.offsets[::3])

    def _initialize(self, *, set_condition=True):
        super()._initialize(set_condition=set_condition)
        if self.boundary_csr is not None:
            # Node-block offsets of the graph-copied boundary CSR: row 3i starts at 9 k0(i).
            torch.floor_divide(self.boundary_csr.offsets[::3], 9, out=self.boundary_node_offsets)

    def _initialize_preconditioner(self):
        """The AMG cycle replaces the nodal preconditioner; nothing to copy."""

    def _project(self, vector):
        if self.low_rank is None:
            return
        self._launch(
            "lowrank_project_fast",
            self.lowrank_blocks,
            np.int32(self.nodes),
            np.int32(self.rank),
            self.low_rank.factor,
            self.node_nonzero,
            vector,
            self.partials,
            self.coefficients,
            self.counter,
        )

    def _apply(self, vector, out, mode, other, scalar_out):
        csr = self.boundary_csr
        self._launch(
            "apply_operator_group",
            self.operator_blocks,
            np.int32(self.nodes),
            np.int32(self.rank),
            self.element_node_offsets,
            self.element_neighbours,
            self.masked_values,
            None if csr is None else self.boundary_node_offsets,
            None if csr is None else csr.node_columns,
            None if csr is None else csr.values,
            None if self.low_rank is None else self.low_rank.factor,
            self.node_nonzero,
            self.coefficients,
            vector,
            out,
            np.int32(mode),
            other,
            self.partials,
            self.counter,
            self.rho,
            self.residual_squared,
            self.threshold,
            self.ss,
            scalar_out,
        )

    def _iteration(self, *, set_condition=True):
        self._launch(
            "direction_update",
            self.value_blocks,
            np.int32(self.rows),
            self.residual,
            self.product,
            self.rho,
            self.rho_previous,
            self.alpha,
            self.omega,
            self.direction,
        )
        self.amg.apply(self.direction, self.preconditioned)
        self._project(self.preconditioned)
        # The previous product was consumed by direction_update above.
        self._apply(self.preconditioned, self.product, 0, self.shadow, self.alpha)
        self._launch(
            "intermediate_update",
            self.value_blocks,
            np.int32(self.rows),
            self.residual,
            self.product,
            self.alpha,
            self.intermediate,
            self.partials,
            self.counter,
            self.ss,
        )
        self.amg.apply(self.intermediate, self.second)
        self._project(self.second)
        self._apply(self.second, self.second_product, 1, self.intermediate, self.omega)
        self._update_solution_residual(set_condition)
