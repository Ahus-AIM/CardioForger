"""Optional device-terminated FP64 monodomain PCG; no host convergence checks.

The graph reads the current CSR values shared with mechanical feedback. A custom
CSR matvec permits safe graph capture; summation roundoff can differ from cuSPARSE.
"""

import weakref

import numpy as np
import torch

from cardioforger.core import capture_exclusion
from cardioforger.solvers.linear_termination import _capture_into_body, _check

_KERNELS = r"""
extern "C" __device__ __cudart_builtin__ void cudaGraphSetConditional(
    unsigned long long handle, unsigned int value);
extern "C" __global__ void condition(
    const double* squared, const double* threshold, int* iteration,
    int increment, int maximum, unsigned long long handle) {
  if(increment) ++iteration[0];
  cudaGraphSetConditional(handle,iteration[0]<maximum && squared[0]>threshold[0]);
}
extern "C" __global__ void csr_apply(
    const int rows, const int* offsets, const int* columns,
    const double* values, const double* vector, double* result) {
  const int lane=threadIdx.x%8;
  const int row=(blockDim.x*blockIdx.x+threadIdx.x)/8;
  if(row>=rows) return;
  double sum=0.;
  for(int i=offsets[row]+lane;i<offsets[row+1];i+=8)
    sum+=values[i]*vector[columns[i]];
  for(int d=4;d>0;d/=2) sum+=__shfl_down_sync(0xffffffff,sum,d,8);
  if(lane==0) result[row]=sum;
}
"""


class ConditionalDiffusionSolve:
    """Persistent graph buffers for one shape, tolerance, cap and CSR topology."""

    @staticmethod
    def signature(ep):
        if ep.device.type != "cuda":
            raise ValueError("Conditional diffusion requires CUDA")
        if ep.voltage.dtype != torch.float64:
            raise ValueError("Conditional diffusion currently requires float64")
        if any(
            matrix.shape != (ep.count, ep.count) or matrix.dtype != np.float64
            for matrix in (ep.left, ep.right)
        ):
            raise ValueError("Conditional diffusion requires square float64 CSR operators")
        return (
            ep.device,
            ep.count,
            ep.cg_iterations,
            ep.rtol,
            ep.inverse_diagonal.data_ptr(),
            *(
                (a.data.ptr, a.shape, a.dtype.str)
                for m in (ep.left, ep.right)
                for a in (m.indptr, m.indices, m.data)
            ),
        )

    def __init__(self, ep):
        import cupy as cp
        from cuda.bindings import runtime

        self.key = self.signature(ep)
        capture_exclusion.quiesce("electrical.conditional_diffusion")
        self.ep = weakref.proxy(ep)
        self.device, self.cp, self.rt = ep.device, cp, runtime
        self.graph = self.graph_exec = None
        self.children = []
        self.maximum_iterations, self.rtol = ep.cg_iterations, ep.rtol
        if self.maximum_iterations < 1 or not 0 < ep.rtol < 1:
            raise ValueError("PCG requires positive iterations and 0<rtol<1")
        self.replay_count = 0
        with ep._stream():
            self.left, self.right = (
                tuple(torch.from_dlpack(a) for a in (m.indptr, m.indices, m.data))
                for m in (ep.left, ep.right)
            )
            if any(x.dtype != torch.int32 for x in (*self.left[:2], *self.right[:2])):
                raise ValueError("Conditional diffusion requires int32 CSR topology")
            for name in ("reaction", "rhs", "solution", "residual", "direction"):
                setattr(self, name, torch.empty_like(ep.voltage))
            for name in ("rz", "threshold", "squared", "relative_residual"):
                setattr(self, name, ep.voltage.new_empty(()))
            self.iterations = torch.zeros((), dtype=torch.int32, device=self.device)
            self.graph = _check(runtime.cudaGraphCreate(0))
            self.handle = _check(
                runtime.cudaGraphConditionalHandleCreate(
                    self.graph,
                    0,
                    runtime.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault,
                )
            )
            module = cp.RawModule(code=_KERNELS, options=("--std=c++17", "--fmad=false"))
            self.condition_kernel = module.get_function("condition")
            self.matvec_kernel = module.get_function("csr_apply")
            self.condition_kernel.compile()
            self.matvec_kernel.compile()
            current = torch.cuda.current_stream(self.device)
            stream = torch.cuda.Stream(device=self.device)
            self.reaction.copy_(ep.voltage)
            stream.wait_stream(current)
            with torch.cuda.stream(stream):
                self._initialize(set_condition=False)
                self._iteration(set_condition=False)
                self._finish()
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
            _capture_into_body(
                params.conditional.phGraph_out[0], stream, self._iteration, self.children
            )
            finish = self._capture(stream, self._finish)
            _check(
                runtime.cudaGraphAddChildGraphNode(
                    self.graph, [loop_node], 1, runtime.cudaGraph_t(finish.raw_cuda_graph())
                )
            )
            self.graph_exec = _check(runtime.cudaGraphInstantiate(self.graph, 0))
            current.wait_stream(stream)

    def _capture(self, stream, function):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        with torch.cuda.graph(graph, stream=stream):
            function()
        self.children.append(graph)
        return graph

    def _matvec(self, matrix, vector):
        output = torch.empty_like(vector)
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.matvec_kernel(
                ((self.ep.count + 31) // 32,),
                (256,),
                (
                    np.int32(self.ep.count),
                    *(cp.from_dlpack(x) for x in matrix),
                    cp.from_dlpack(vector),
                    cp.from_dlpack(output),
                ),
            )
        return output

    def _condition(self, *, increment):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.condition_kernel(
                (1,),
                (1,),
                (
                    cp.from_dlpack(self.squared),
                    cp.from_dlpack(self.threshold),
                    cp.from_dlpack(self.iterations),
                    np.int32(increment),
                    np.int32(self.maximum_iterations),
                    np.uint64(int(self.handle)),
                ),
            )

    def _initialize(self, *, set_condition=True):
        self.rhs.copy_(self._matvec(self.right, self.reaction))
        self.solution.copy_(self.reaction)
        self.residual.copy_(self.rhs - self._matvec(self.left, self.solution))
        preconditioned = self.residual * self.ep.inverse_diagonal
        self.direction.copy_(preconditioned)
        self.rz.copy_(torch.dot(self.residual, preconditioned))
        self.threshold.copy_(torch.dot(self.rhs, self.rhs) * self.rtol**2)
        self.squared.copy_(torch.dot(self.residual, self.residual))
        self.iterations.zero_()
        if set_condition:
            self._condition(increment=False)

    def _iteration(self, *, set_condition=True):
        tiny = torch.finfo(torch.float64).tiny
        active = self.squared > self.threshold
        product = self._matvec(self.left, self.direction)
        alpha = torch.where(
            active, self.rz / torch.dot(self.direction, product).clamp_min(tiny), 0.0
        )
        self.solution.add_(alpha * self.direction)
        self.residual.sub_(alpha * product)
        preconditioned = self.residual * self.ep.inverse_diagonal
        next_rz = torch.dot(self.residual, preconditioned)
        beta = torch.where(active, next_rz / self.rz.clamp_min(tiny), 0.0)
        self.direction.copy_(preconditioned + beta * self.direction)
        self.rz.copy_(next_rz)
        self.squared.copy_(torch.dot(self.residual, self.residual))
        if set_condition:
            self._condition(increment=True)

    def _finish(self):
        residual = self.rhs - self._matvec(self.left, self.solution)
        self.relative_residual.copy_(
            residual.norm() / self.rhs.norm().clamp_min(torch.finfo(torch.float64).tiny)
        )

    def solve(self, reaction):
        if reaction.shape != self.reaction.shape or reaction.dtype != torch.float64:
            raise ValueError("Expected a float64 EP voltage vector")
        if reaction.device != self.device:
            raise ValueError("Expected the solver's CUDA device")
        if self.signature(self.ep) != self.key:
            raise ValueError("Conditional diffusion operator/configuration changed; rebuild solver")
        with self.ep._stream():
            self.reaction.copy_(reaction)
            _check(
                self.rt.cudaGraphLaunch(
                    self.graph_exec,
                    self.rt.cudaStream_t(torch.cuda.current_stream(self.device).cuda_stream),
                )
            )
            self.replay_count += 1
            return self.solution.clone(), self.relative_residual.clone(), self.iterations.clone()

    def __del__(self):
        try:
            with torch.cuda.device(self.device):
                if self.graph_exec is not None:
                    self.rt.cudaGraphExecDestroy(self.graph_exec)
                if self.graph is not None:
                    self.rt.cudaGraphDestroy(self.graph)
        except Exception:
            pass  # CUDA may be unavailable during interpreter shutdown.
