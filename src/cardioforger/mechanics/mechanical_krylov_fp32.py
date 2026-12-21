"""FP32 inner BiCGSTAB of the AMG-preconditioned mechanical solve, under FP64 guards.

Same right-preconditioned BiCGSTAB recurrence, FP32 AMG V-cycle, stopping rule and
iteration budget as ``BlockedReductionLinearSolve`` (the FP64 Krylov solve), but the
operator values (element CSR masked by the free DOFs, boundary CSR, low-rank factor), the
Krylov vectors and all vector arithmetic are FP32 throughout the loop: the per-iteration
kernels perform no FP64 conversions. The fine level's zero-guess Jacobi sweep of each
V-cycle is computed inside the direction and intermediate update kernels (arithmetic of
``jacobi_zero_from_double``). FP64 remains where it is cheap and decides acceptance:

The outer Newton residual, its acceptance and the forcing terms are untouched; the inner
solve is an inexact Newton step whose FP64 relative residual is still checked against the
forcing term. The guard exists only for inexact Newton, so exact-tolerance solves keep the
FP64 Krylov solve (``LinearSolveOptions.krylov_precision``).
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.mechanics.mechanical_reductions import (
    THREADS,
    BlockedReductionLinearSolve,
)
from cardioforger.solvers.linear_termination import _capture_into_body, _check

# The refinement solve aims at half the requested absolute residual (its right-hand side,
# the FP64 true residual, starts just above it), so one refinement suffices.
REFINE_MARGIN = 0.5


def _nodes(graph):
    from cuda.bindings import runtime

    _, _, count = runtime.cudaGraphGetNodes(graph, 0)
    _, nodes, count = runtime.cudaGraphGetNodes(graph, count)
    return list(nodes)[:count]


def _leaves(graph):
    from cuda.bindings import runtime

    leaves = []
    for node in _nodes(graph):
        _, _, count = runtime.cudaGraphNodeGetDependentNodes(node, 0)
        if count == 0:
            leaves.append(node)
    return leaves


class Float32KrylovLinearSolve(BlockedReductionLinearSolve):
    """AMG-preconditioned BiCGSTAB with FP32 operator values and vectors (module docstring)."""

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        if not solver.linear_solve_options.inexact_newton:
            raise RuntimeError(
                "The FP32 Krylov solve needs the inexact-Newton FP64 true-residual guard"
            )
        return BlockedReductionLinearSolve.signature(solver, matrix, rhs, operator)

    def __init__(self, solver, matrix, rhs, operator):
        import cupy as cp

        with torch.cuda.device(rhs.device), cp.cuda.Device(rhs.device.index):
            module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.float_kernels = {
                name: module.get_function(name)
                for name in (
                    "k32_convert_element",
                    "k32_convert",
                    "k32_convert_factor",
                    "k32_rhs_norm",
                    "k32_initialize",
                    "k32_direction_jacobi",
                    "k32_intermediate_jacobi",
                    "k32_lowrank_project",
                    "k32_apply",
                    "k32_update",
                    "k32_solution",
                    "k32_add_solution",
                )
            }
            for kernel in self.float_kernels.values():
                kernel.compile()
        super().__init__(solver, matrix, rhs, operator)

    def _prepare_workspace(self):
        super()._prepare_workspace()
        self.reduction_kernels = {**self.reduction_kernels, **self.float_kernels}
        rows, device = self.rows, self.device
        (
            self.r32,
            self.shadow32,
            self.x32,
            self.d32,
            self.v32,
            self.p32,
            self.s32,
            self.sh32,
            self.t32,
        ) = (torch.empty(rows, dtype=torch.float32, device=device) for _ in range(9))
        self.element32 = torch.empty_like(self.assembled.values, dtype=torch.float32)
        offsets = self.element_node_offsets.long()
        self.block_node = torch.repeat_interleave(
            torch.arange(self.nodes, device=device, dtype=torch.int32), offsets[1:] - offsets[:-1]
        )
        self.element_blocks = int(self.block_node.numel())
        self.boundary32 = (
            None
            if self.boundary_csr is None
            else torch.empty_like(self.boundary_csr.values, dtype=torch.float32)
        )
        self.factor32 = (
            None
            if self.low_rank is None
            else torch.empty_like(self.low_rank.factor, dtype=torch.float32)
        )
        self.coefficients32 = torch.zeros(max(self.rank, 1), dtype=torch.float32, device=device)
        self.scale = self.rhs.new_zeros(2)
        self.refine_scale = self.rhs.new_zeros(2)
        self.refine_residual = torch.empty_like(self.rhs)
        self.threshold32 = self.rhs.new_zeros(())
        self.loop_handle = None
        if self.partials.numel() < max(self.rank, 1) * self.lowrank_blocks:
            raise RuntimeError("Reduction partials are too small for the FP32 projection")

    # ------------------------------------------------------------------ launches
    def _grid(self, threads):
        return (threads + THREADS - 1) // THREADS

    def _condition(self, *, increment, handle=None):
        handle = self.handle if handle is None else handle
        stream = torch.cuda.current_stream(self.device)
        with self.cp.cuda.ExternalStream(stream.cuda_stream):
            self.condition_kernel(
                (1,),
                (1,),
                (
                    self.cp.from_dlpack(self.residual_squared),
                    self.cp.from_dlpack(self.threshold32),
                    self.cp.from_dlpack(self.iterations),
                    np.int32(increment),
                    np.int32(self.maximum_iterations),
                    np.uint64(int(handle)),
                ),
            )

    def _active_handle(self):
        return self.handle if self.loop_handle is None else self.loop_handle

    def _initialize(self, *, set_condition=True):
        rows = self.rows
        self._launch(
            "k32_convert_element",
            self._grid(self.element_blocks),
            np.int32(self.element_blocks),
            self.block_node,
            self.element_node_offsets,
            self.element_neighbours,
            self.assembled.values,
            self.solver.free,
            self.element32,
        )
        if self.boundary_csr is not None:
            # Node-block offsets of the graph-copied boundary CSR: row 3i starts at 9 k0(i).
            torch.floor_divide(self.boundary_csr.offsets[::3], 9, out=self.boundary_node_offsets)
            count = self.boundary_csr.values.numel()
            self._launch(
                "k32_convert",
                min(self._grid(count), 1024),
                np.int32(count),
                self.boundary_csr.values,
                self.boundary32,
            )
        if self.low_rank is not None:
            self._launch(
                "k32_convert_factor",
                self._grid(32 * self.nodes),
                np.int32(self.nodes),
                np.int32(3 * self.rank),
                self.low_rank.factor,
                self.factor32,
                self.node_nonzero,
            )
        self._launch(
            "k32_rhs_norm",
            self.value_blocks,
            np.int32(rows),
            self.rhs,
            self.partials,
            self.counter,
            self.scale,
        )
        self._launch(
            "k32_initialize",
            self.value_blocks,
            np.int32(rows),
            self.rhs,
            self.scale,
            self.r32,
            self.shadow32,
            self.x32,
            self.d32,
            self.v32,
            self.partials,
            self.counter,
            self.rho,
            self.residual_squared,
        )
        self.rho_previous.fill_(1)
        self.alpha.fill_(1)
        self.omega.fill_(1)
        # Absolute FP64 threshold of the guard (unchanged) and its normalized loop copy.
        self.threshold.copy_(self.rhs.square().sum() * self.requested_tolerance.square() + 1e-40)
        torch.div(self.threshold, self.scale[0].square(), out=self.threshold32)
        self.iterations.zero_()
        self.fallback_used.zero_()
        self.refinement_used.zero_()
        if set_condition:
            self._condition(increment=False)

    def _project32(self, vector):
        if self.low_rank is None:
            return
        self._launch(
            "k32_lowrank_project",
            self.lowrank_blocks,
            np.int32(self.nodes),
            np.int32(self.rank),
            self.factor32,
            self.node_nonzero,
            vector,
            self.partials,
            self.coefficients32,
            self.counter,
        )

    def _apply32(self, vector, out, mode, other, scalar_out):
        csr = self.boundary_csr
        self._launch(
            "k32_apply",
            self.operator_blocks,
            np.int32(self.nodes),
            np.int32(self.rank),
            self.element_node_offsets,
            self.element_neighbours,
            self.element32,
            None if csr is None else self.boundary_node_offsets,
            None if csr is None else csr.node_columns,
            self.boundary32,
            self.factor32,
            self.node_nonzero,
            self.coefficients32,
            vector,
            out,
            np.int32(mode),
            other,
            self.partials,
            self.counter,
            self.rho,
            self.residual_squared,
            self.threshold32,
            self.ss,
            scalar_out,
        )

    def _iteration(self, *, set_condition=True):
        first = self.amg.levels[0]
        # The update kernels write the fine zero-guess sweep (none for a single level).
        inverse = None if first.coarsest else first.cycle_inverse
        weight = None if first.coarsest else first.cycle_weight
        self._launch(
            "k32_direction_jacobi",
            self.node_blocks,
            np.int32(self.nodes),
            self.r32,
            self.v32,
            self.rho,
            self.rho_previous,
            self.alpha,
            self.omega,
            self.d32,
            inverse,
            weight,
            first.x,
        )
        self.amg.apply_float(self.d32, self.p32)
        self._project32(self.p32)
        # v32 (the previous product) was consumed by k32_direction_jacobi above.
        self._apply32(self.p32, self.v32, 0, self.shadow32, self.alpha)
        self._launch(
            "k32_intermediate_jacobi",
            self.node_blocks,
            np.int32(self.nodes),
            self.r32,
            self.v32,
            self.alpha,
            self.s32,
            inverse,
            weight,
            first.x,
            self.partials,
            self.counter,
            self.ss,
        )
        self.amg.apply_float(self.s32, self.sh32)
        self._project32(self.sh32)
        self._apply32(self.sh32, self.t32, 1, self.s32, self.omega)
        self._launch(
            "k32_update",
            self.value_blocks,
            np.int32(self.rows),
            self.p32,
            self.sh32,
            self.s32,
            self.t32,
            self.shadow32,
            self.alpha,
            self.omega,
            self.x32,
            self.r32,
            self.partials,
            self.counter,
            self.rho,
            self.rho_previous,
            self.residual_squared,
            self.threshold32,
            self.iterations,
            np.int32(self.maximum_iterations),
            np.int32(1 if set_condition else 0),
            np.uint64(int(self._active_handle()) if set_condition else 0),
        )

    def _finish(self, *, set_condition=True):
        self._launch(
            "k32_solution",
            self.value_blocks,
            np.int32(self.rows),
            self.x32,
            self.scale,
            self.solution,
        )
        super()._finish(set_condition=set_condition)

    # ------------------------------------------------------------------ refinement
    def _restart(self, *, handle=None):
        """Refinement prefix: the FP64 true residual becomes the normalized FP32 RHS."""
        rows = self.rows
        torch.sub(self.rhs, self._operator(self.solution), out=self.refine_residual)
        self._launch(
            "k32_rhs_norm",
            self.value_blocks,
            np.int32(rows),
            self.refine_residual,
            self.partials,
            self.counter,
            self.refine_scale,
        )
        self._launch(
            "k32_initialize",
            self.value_blocks,
            np.int32(rows),
            self.refine_residual,
            self.refine_scale,
            self.r32,
            self.shadow32,
            self.x32,
            self.d32,
            self.v32,
            self.partials,
            self.counter,
            self.rho,
            self.residual_squared,
        )
        self.rho_previous.fill_(1)
        self.alpha.fill_(1)
        self.omega.fill_(1)
        torch.div(
            self.threshold * REFINE_MARGIN**2, self.refine_scale[0].square(), out=self.threshold32
        )
        self.refinement_used.fill_(1)
        if handle is not None:
            self._condition(increment=False, handle=handle)

    def _refined_finish(self, *, handle=None):
        """Add the FP64-scaled correction; FP64 true residual; guard of the eager fallback."""
        self._launch(
            "k32_add_solution",
            self.value_blocks,
            np.int32(self.rows),
            self.x32,
            self.refine_scale,
            self.solution,
        )
        residual = self._operator(self.solution) - self.rhs
        self.relative_residual.copy_(residual.norm() / self.rhs.norm().clamp_min(1e-30))
        self.true_residual_squared.copy_(residual.square().sum())
        if handle is not None:
            with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
                self.guard_kernel(
                    (1,),
                    (1,),
                    (
                        self.cp.from_dlpack(self.true_residual_squared),
                        self.cp.from_dlpack(self.threshold),
                        np.uint64(int(handle)),
                    ),
                )

    def _build_fallback(self, body_graph, stream):
        """IF body: restart -> WHILE(FP32 iterations) -> refined finish -> IF(eager FP64)."""
        from cuda.bindings import runtime

        flags = runtime.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault
        loop_handle = _check(runtime.cudaGraphConditionalHandleCreate(body_graph, 0, flags))
        guard_handle = _check(runtime.cudaGraphConditionalHandleCreate(body_graph, 0, flags))
        # Initialize the refinement kernels and workspaces outside capture.
        with torch.cuda.stream(stream):
            self._restart()
            self._refined_finish()
            self.refinement_used.zero_()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        _capture_into_body(
            body_graph, stream, lambda: self._restart(handle=loop_handle), self.children
        )
        params = runtime.cudaGraphNodeParams()
        params.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
        params.conditional.handle = loop_handle
        params.conditional.type = runtime.cudaGraphConditionalNodeType.cudaGraphCondTypeWhile
        params.conditional.size = 1
        leaves = _leaves(body_graph)
        loop_node = _check(runtime.cudaGraphAddNode(body_graph, leaves, len(leaves), params))
        self.loop_handle = loop_handle
        try:
            _capture_into_body(
                params.conditional.phGraph_out[0], stream, self._iteration, self.children
            )
        finally:
            self.loop_handle = None
        pool = torch.cuda.MemPool()
        with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
            _check(
                runtime.cudaStreamBeginCaptureToGraph(
                    stream.cuda_stream,
                    body_graph,
                    [loop_node],
                    None,
                    1,
                    runtime.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal,
                )
            )
            try:
                self._refined_finish(handle=guard_handle)
            finally:
                _check(runtime.cudaStreamEndCapture(stream.cuda_stream))
        self.children.append(pool)
        guard = runtime.cudaGraphNodeParams()
        guard.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
        guard.conditional.handle = guard_handle
        guard.conditional.type = runtime.cudaGraphConditionalNodeType.cudaGraphCondTypeIf
        guard.conditional.size = 1
        leaves = [node for node in _leaves(body_graph) if node != loop_node]
        _check(runtime.cudaGraphAddNode(body_graph, leaves, len(leaves), guard))
        _capture_into_body(guard.conditional.phGraph_out[0], stream, self._fallback, self.children)
