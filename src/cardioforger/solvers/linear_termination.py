"""Actual device-terminated BiCGSTAB using a CUDA conditional WHILE graph.

The arithmetic, convergence threshold and maximum iteration budget match the
fixed-work reference. A device condition skips entire remaining iterations.
No convergence flag or iteration counter is read by the CPU during a solve.
"""

import weakref

import numpy as np
import torch

from cardioforger.core import capture_exclusion
from cardioforger.core.numerical_policy import numerical_value
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.solvers.linear_graph import (
    _boundary_clone,
    _boundary_key,
    _boundary_tensors,
    _mechanical_policy_key,
    _tensor_key,
)

_CONDITION = r"""
// CUDA's device builtin declaration avoids mixing toolkit headers with NVRTC.
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    unsigned long long handle, unsigned int value);
extern "C" __global__ void update_condition(
    const double* residual_squared, const double* threshold, int* iteration,
    int increment, int maximum_iterations, unsigned long long handle) {
    if (increment) ++iteration[0];
    cudaGraphSetConditional(handle,
        iteration[0] < maximum_iterations && residual_squared[0] > threshold[0]);
}
extern "C" __global__ void guard_condition(
    const double* true_squared, const double* threshold, unsigned long long handle) {
    cudaGraphSetConditional(handle, !(true_squared[0] <= threshold[0]));
}
"""


def _check(result):
    if int(result[0]):
        raise RuntimeError(f"CUDA conditional graph operation failed: {result[0]}")
    return result[1] if len(result) == 2 else result[1:]


def _capture_into_body(body_graph, stream, function, owners):
    """Capture ``function`` directly into a conditional body graph.

    Driver 615 segfaults in cudaGraphInstantiate when a memcpy node sits in a child
    graph inside a conditional body; the same nodes placed directly in the body
    work. Captured kernels, copies and their order are unchanged. Temporaries use a
    private pool, owned like a torch graph's pool until the parent graph dies.
    """
    from cuda.bindings import runtime

    pool = torch.cuda.MemPool()
    with torch.cuda.stream(stream), torch.cuda.use_mem_pool(pool):
        _check(
            runtime.cudaStreamBeginCaptureToGraph(
                stream.cuda_stream,
                body_graph,
                None,
                None,
                0,
                runtime.cudaStreamCaptureMode.cudaStreamCaptureModeGlobal,
            )
        )
        try:
            function()
        finally:
            _check(runtime.cudaStreamEndCapture(stream.cuda_stream))
    owners.append(pool)


class ConditionalLinearSolve:
    """One shape/operator signature, persistent workspace, independently owned results."""

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        boundary = _boundary_key(operator)
        if not matrix.is_cuda or not rhs.is_cuda or boundary is None:
            raise RuntimeError(
                "Conditional linear termination requires CUDA and an explicitly supported "
                "boundary tangent; select termination='fixed' for other operators"
            )
        if matrix.dtype != torch.float64 or rhs.dtype != torch.float64:
            raise RuntimeError("Conditional linear termination currently requires float64")
        return (
            _tensor_key(matrix),
            _tensor_key(rhs),
            boundary,
            solver.linear_iterations,
            solver.free.data_ptr(),
            solver.linear_solve_options,
            _mechanical_policy_key(solver),
        )

    def __init__(self, solver, matrix, rhs, operator):
        try:
            import cupy
            from cuda.bindings import runtime
        except ImportError as error:
            raise RuntimeError(
                "Conditional termination requires CuPy and CUDA runtime bindings"
            ) from error
        self.rt, self.cp = runtime, cupy
        # The speculative EP worker must not issue CUDA calls while these captures are open.
        capture_exclusion.quiesce("mechanics.conditional_linear_solve")
        self.key = self.signature(solver, matrix, rhs, operator)
        # Mechanics owns this graph. Avoid a reference cycle whose CUDA graph
        # destructor could otherwise run during a later graph's Python capture.
        self.solver = weakref.proxy(solver)
        self.device = rhs.device
        self.matrix, self.rhs = matrix.clone(), rhs.clone()
        self.operator = _boundary_clone(operator)
        self.boundary_inputs = _boundary_tensors(self.operator)
        self.maximum_iterations = solver.linear_iterations
        self.inexact_newton = solver.linear_solve_options.inexact_newton
        if self.maximum_iterations < 1:
            raise ValueError("The linear iteration budget must be positive")
        self.graph = self.graph_exec = None
        self.children = []
        self.replay_count = 0
        self.capture_count = 1
        self.solution, self.residual, self.shadow, self.direction, self.product = (
            torch.empty_like(rhs) for _ in range(5)
        )
        self.inverse_blocks = torch.empty((len(rhs), 3, 3), dtype=rhs.dtype, device=rhs.device)
        (
            self.rho_previous,
            self.alpha,
            self.omega,
            self.threshold,
            self.residual_squared,
            self.relative_residual,
        ) = (rhs.new_empty(()) for _ in range(6))
        self.iterations = torch.zeros((), dtype=torch.int32, device=rhs.device)
        self.fallback_used = torch.zeros((), dtype=torch.int32, device=rhs.device)
        # In-graph refinements before the guard's fallback (solves that refine set it).
        self.refinement_used = torch.zeros((), dtype=torch.int32, device=rhs.device)
        self.requested_tolerance = rhs.new_full(
            (), numerical_value(solver, "mechanics", "linear_relative", 1e-10)
        )
        self.true_residual_squared = rhs.new_empty(())
        self.total_iterations = torch.zeros((), dtype=torch.int64, device=rhs.device)
        self.total_solves = torch.zeros((), dtype=torch.int64, device=rhs.device)
        self._prepare_workspace()
        with torch.cuda.device(self.device), cupy.cuda.Device(self.device.index):
            self.graph = _check(runtime.cudaGraphCreate(0))
            self.handle = _check(
                runtime.cudaGraphConditionalHandleCreate(
                    self.graph,
                    0,
                    runtime.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault,
                )
            )
            self.condition_module = cupy.RawModule(code=_CONDITION, options=("--std=c++17",))
            self.condition_kernel = self.condition_module.get_function("update_condition")
            self.condition_kernel.compile()
            if self.inexact_newton:
                self.fallback_handle = _check(
                    runtime.cudaGraphConditionalHandleCreate(
                        self.graph,
                        0,
                        runtime.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault,
                    )
                )
                self.guard_kernel = self.condition_module.get_function("guard_condition")
                self.guard_kernel.compile()
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                # Initialize every CUDA library/kernel path outside graph capture.
                self._initialize(set_condition=False)
                self._iteration(set_condition=False)
                self._finish(set_condition=False)
            current.wait_stream(stream)
            prefix = self._capture(stream, self._initialize)
            prefix_node = _check(
                runtime.cudaGraphAddChildGraphNode(
                    self.graph, None, 0, runtime.cudaGraph_t(prefix.raw_cuda_graph())
                )
            )
            params = runtime.cudaGraphNodeParams()
            params.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
            params.conditional.handle = self.handle
            params.conditional.type = runtime.cudaGraphConditionalNodeType.cudaGraphCondTypeWhile
            params.conditional.size = 1
            loop_node = _check(runtime.cudaGraphAddNode(self.graph, [prefix_node], 1, params))
            body_graph = params.conditional.phGraph_out[0]
            _capture_into_body(body_graph, stream, self._iteration, self.children)
            finish = self._capture(stream, self._finish)
            finish_node = _check(
                runtime.cudaGraphAddChildGraphNode(
                    self.graph, [loop_node], 1, runtime.cudaGraph_t(finish.raw_cuda_graph())
                )
            )
            if self.inexact_newton:
                fallback_params = runtime.cudaGraphNodeParams()
                fallback_params.type = runtime.cudaGraphNodeType.cudaGraphNodeTypeConditional
                fallback_params.conditional.handle = self.fallback_handle
                fallback_params.conditional.type = (
                    runtime.cudaGraphConditionalNodeType.cudaGraphCondTypeIf
                )
                fallback_params.conditional.size = 1
                _check(runtime.cudaGraphAddNode(self.graph, [finish_node], 1, fallback_params))
                fallback_body = fallback_params.conditional.phGraph_out[0]
                self._build_fallback(fallback_body, stream)
            self.graph_exec = _check(runtime.cudaGraphInstantiate(self.graph, 0))
            current.wait_stream(stream)

    def _prepare_workspace(self):
        """Subclass hook: allocate persistent buffers after the operator clone."""

    def _build_fallback(self, body_graph, stream):
        """Fill the body of the guard's IF node (subclass hook; default: eager reference)."""
        _capture_into_body(body_graph, stream, self._fallback, self.children)

    def _capture(self, stream, function):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            function()
        self.children.append(graph)  # Own private-pool allocations until the parent graph dies.
        return graph

    def _condition(self, *, increment):
        stream = torch.cuda.current_stream(self.device)
        with self.cp.cuda.ExternalStream(stream.cuda_stream):
            self.condition_kernel(
                (1,),
                (1,),
                (
                    self.cp.from_dlpack(self.residual_squared),
                    self.cp.from_dlpack(self.threshold),
                    self.cp.from_dlpack(self.iterations),
                    np.int32(increment),
                    np.int32(self.maximum_iterations),
                    np.uint64(int(self.handle)),
                ),
            )

    def _initialize_preconditioner(self):
        self.inverse_blocks.copy_(self.solver.prepare_preconditioner(self.matrix, self.operator))

    def _initialize(self, *, set_condition=True):
        rhs = self.rhs
        self._initialize_preconditioner()
        self.solution.zero_()
        self.residual.copy_(rhs)
        self.shadow.copy_(rhs)
        self.direction.zero_()
        self.product.zero_()
        self.rho_previous.fill_(1)
        self.alpha.fill_(1)
        self.omega.fill_(1)
        if self.inexact_newton:
            self.threshold.copy_(rhs.square().sum() * self.requested_tolerance.square() + 1e-40)
        else:
            self.threshold.copy_(
                rhs.square().sum() * self.solver._linear_relative_squared() + 1e-40
            )
        self.residual_squared.copy_(self.residual.square().sum())
        self.iterations.zero_()
        self.fallback_used.zero_()
        if set_condition:
            self._condition(increment=False)

    def _precondition(self, vector):
        return torch.bmm(self.inverse_blocks, vector[:, :, None])[:, :, 0]

    def _operator(self, vector):
        value = self.solver.apply(self.matrix, vector)
        return value if self.operator is None else value + self.operator(vector)

    @staticmethod
    def _divide(numerator, denominator):
        valid = denominator.abs() > 1e-100
        return torch.where(valid, numerator / torch.where(valid, denominator, 1.0), 0.0)

    def _iteration(self, *, set_condition=True):
        active = self.residual_squared > self.threshold
        rho = (self.shadow * self.residual).sum()
        beta = self._divide(rho, self.rho_previous) * self._divide(self.alpha, self.omega)
        direction = self.residual + beta * (self.direction - self.omega * self.product)
        preconditioned = self._precondition(direction)
        product = self._operator(preconditioned)
        alpha = torch.where(active, self._divide(rho, (self.shadow * product).sum()), 0.0)
        intermediate = self.residual - alpha * product
        second = self._precondition(intermediate)
        second_product = self._operator(second)
        omega = torch.where(
            active & (intermediate.square().sum() > self.threshold),
            self._divide((second_product * intermediate).sum(), second_product.square().sum()),
            0.0,
        )
        solution = self.solution + alpha * preconditioned + omega * second
        residual = intermediate - omega * second_product
        self.solution.copy_(solution)
        self.residual.copy_(residual)
        self.direction.copy_(direction)
        self.product.copy_(product)
        self.rho_previous.copy_(rho)
        self.alpha.copy_(alpha)
        self.omega.copy_(omega)
        self.residual_squared.copy_(residual.square().sum())
        if set_condition:
            self._condition(increment=True)

    def _finish(self, *, set_condition=True):
        residual = self._operator(self.solution) - self.rhs
        self.relative_residual.copy_(residual.norm() / self.rhs.norm().clamp_min(1e-30))
        self.true_residual_squared.copy_(residual.square().sum())
        if self.inexact_newton and set_condition:
            with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
                self.guard_kernel(
                    (1,),
                    (1,),
                    (
                        self.cp.from_dlpack(self.true_residual_squared),
                        self.cp.from_dlpack(self.threshold),
                        np.uint64(int(self.fallback_handle)),
                    ),
                )

    def _fallback(self):
        # A rejected inexact candidate never escapes. Run the unchanged fixed
        # reference algorithm on the same operator/RHS, entirely within the graph.
        solution = self.solver._linear_solve_eager(self.matrix, self.rhs, self.operator)
        self.solution.copy_(solution)
        self.relative_residual.copy_(self.solver.last_linear_relative_residual)
        self.iterations.add_(self.maximum_iterations)
        self.fallback_used.fill_(1)

    def solve(self, matrix, rhs, operator, *, relative_tolerance=None):
        with torch.cuda.device(self.device), self.cp.cuda.Device(self.device.index):
            with region("mech.bicgstab.inputs"):
                if not getattr(self, "skip_matrix_copy", False):
                    self.matrix.copy_(matrix)
                self.rhs.copy_(rhs)
                if self.inexact_newton:
                    if relative_tolerance is None:
                        self.requested_tolerance.fill_(self.solver.linear_solve_options.forcing_max)
                    else:
                        self.requested_tolerance.copy_(relative_tolerance)
                for target, source in zip(
                    self.boundary_inputs, _boundary_tensors(operator), strict=True
                ):
                    target.copy_(source)
            with region("mech.bicgstab.graph"):
                _check(
                    self.rt.cudaGraphLaunch(
                        self.graph_exec,
                        self.rt.cudaStream_t(torch.cuda.current_stream(self.device).cuda_stream),
                    )
                )
            self.replay_count += 1
            self.total_iterations.add_(self.iterations)
            self.total_solves.add_(1)
            return self.solution.clone(), self.relative_residual.clone(), self.iterations.clone()

    def __del__(self):
        try:
            with torch.cuda.device(self.device):
                if self.graph_exec is not None:
                    self.rt.cudaGraphExecDestroy(self.graph_exec)
                if self.graph is not None:
                    self.rt.cudaGraphDestroy(self.graph)
        except Exception:
            # The CUDA runtime can already be unavailable during interpreter teardown.
            pass
