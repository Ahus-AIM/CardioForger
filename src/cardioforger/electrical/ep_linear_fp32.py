"""FP32 monodomain PCG with a live original-operator FP64 residual audit.

Diffusion solver ``conditional_fp32_audited`` of the tissue and the Purkinje cables,
numerical policy ``FP32_DIFFUSION_POLICY`` (checkpoint identity:
:mod:`electrical.diffusion_policy`):

* Jacobi PCG in FP32 on FP32 copies of the live operators (converted every solve,
  or after operator revisions), recursive target ``FP32_RECURSIVE_RTOL``
  (``electrical.fp32_recursive_relative``) in a device-terminated conditional graph.
* Initial guess: the reaction voltage plus the linear extrapolation of the two
  previous diffusion increments, ``x0 = r + 2 d_n - d_(n-1)`` with ``d = x - r``
  (``INITIAL_GUESS_ORDER``). Increments start at zero with each solver. Only the
  starting vector changes; operators, right-hand side and stopping rule do not, so a
  stale increment (after a rollback) only costs iterations; a nonfinite extrapolated
  entry starts from the reaction voltage.
* The FP64 true-residual audit with the original operators and right-hand side runs
  on every ``AUDIT_INTERVAL``-th solve of a solver, its first included; in between,
  the reported relative residual is the latest audited one. Failed audits are counted
  in ``audit_failures`` and judged against ``FP32_TRUE_RTOL``; they are never hidden.
* One prefix pass converts the FP64 reaction, forms the guess and (on audit solves)
  keeps the FP64 input; one dual-SpMV pass over the shared CSR topology of the left
  and right operators forms ``R r``, ``L x0``, the residual, ``z0 = p0`` and block
  partial sums; one epilogue writes the FP64 solution into one of two alternating
  output buffers (never the caller's ``previous`` voltage) and updates the increments.
"""

import weakref
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.electrical.ep_linear import _KERNELS, ConditionalDiffusionSolve
from cardioforger.electrical.ep_linear_fused import FusedScalarDiffusionSolve
from cardioforger.solvers.linear_termination import _check

FP32_DIFFUSION_POLICY = "fp32-pcg-fp64-audit-v2"
FP32_RECURSIVE_RTOL = 1e-7
FP32_TRUE_RTOL = 1e-6
AUDIT_INTERVAL = 10
INITIAL_GUESS_ORDER = 2


_AUDIT_RANGE = r"""
extern "C" __global__ void audit_range(int n,int blocks,const double* rhs,
 const double* parts,double* relative,bool* unsupported){
 if(threadIdx.x||blockIdx.x)return;
 unsupported[0]=false;
 // A nonzero sum-of-squares block proves that the original norm denominator
 // did not underflow. Normal cardiac RHS exits after its first block.
 for(int i=0;i<blocks;i++)if(parts[blocks+i]!=0.0)return;
 // Distinguish an exactly zero RHS from a nonzero RHS whose squares vanished.
 for(int i=0;i<n;i++)if(rhs[i]!=0.0){
  unsupported[0]=true;
  relative[0]=__longlong_as_double(0x7ff0000000000000ULL);return;
 }
}
"""

_PREFIX_EPILOGUE = r"""
// FP64 reaction -> FP32 copy and initial guess x0 (order 0, 1 or 2), optional FP64 copy.
// A nonfinite extrapolation (increments of a failed, rolled-back attempt) starts from r.
extern "C" __global__ void guess_prepare(int n,const double* reaction,const float* inc,
 const float* prev,int order,float* r32,float* x,double* copy){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 double v=reaction[i];float r=(float)v;r32[i]=r;float s=r;
 // Operation order: reaction+inc, +inc, -prev.
 if(order>0){float d=inc[i];s=r+d;if(order>1)s=(s+d)-prev[i];if(!isfinite(s))s=r;}
 x[i]=s;if(copy)copy[i]=v;
}
// rhs=R r and L x0 in one pass over the shared CSR topology (8 lanes per row, as
// csr_apply), then r0=rhs-L x0, z0=p0=r0/diag and block partials of rz, rr, bb.
extern "C" __global__ void dual_initialize(int rows,const int* offsets,const int* columns,
 const float* right,const float* left,const float* r32,const float* x,const float* inverse,
 float* r,float* p,float* parts){
 const int lane=threadIdx.x%8;const int row=(blockDim.x*blockIdx.x+threadIdx.x)/8;
 float b=0.f,a=0.f;
 if(row<rows)for(int k=offsets[row]+lane;k<offsets[row+1];k+=8){
  const int c=columns[k];b+=right[k]*r32[c];a+=left[k]*x[c];}
 for(int d=4;d>0;d/=2){b+=__shfl_down_sync(0xffffffff,b,d,8);a+=__shfl_down_sync(0xffffffff,a,d,8);}
 float rz=0.f,rr=0.f,bb=0.f;
 if(lane==0&&row<rows){float res=b-a;float z=res*inverse[row];r[row]=res;p[row]=z;
  rz=res*z;rr=res*res;bb=b*b;}
 rz=block_sum(rz);rr=block_sum(rr);bb=block_sum(bb);
 if(threadIdx.x==0){parts[blockIdx.x]=rz;parts[gridDim.x+blockIdx.x]=rr;
  parts[2*gridDim.x+blockIdx.x]=bb;}
}
// FP64 solution and the diffusion increments d=x-r of the last two solves.
extern "C" __global__ void solution_finish(int n,const float* x,const float* r32,float* inc,
 float* prev,int order,double* out){
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n)return;
 float xi=x[i];out[i]=(double)xi;if(order>0){prev[i]=inc[i];inc[i]=xi-r32[i];}
}
"""


def _sources():
    vectors = Path(__file__).with_name("ep_linear_fused.cu").read_text()
    return (
        _KERNELS.replace("double", "float"),
        vectors.replace("double", "float").replace("0x1p-1022", "0x1p-126f"),
    )


class _FloatOperators:
    def __init__(self, owner, recursive_rtol):
        import cupy as cp
        from cupyx.scipy import sparse

        self.owner = weakref.proxy(owner)
        self.device, self.count = owner.device, owner.count
        self.cg_iterations, self.rtol = owner.cg_iterations, recursive_rtol
        self.voltage = owner.voltage.to(torch.float32)
        self.inverse_diagonal = torch.empty_like(owner.inverse_diagonal, dtype=torch.float32)
        self.original_values, self.converted_values = [], []
        for name in ("left", "right"):
            original = getattr(owner, name)
            values = torch.from_dlpack(original.data)
            converted = torch.empty_like(values, dtype=torch.float32)
            self.original_values.append(values)
            self.converted_values.append(converted)
            setattr(
                self,
                name,
                sparse.csr_matrix(
                    (cp.from_dlpack(converted), original.indices, original.indptr),
                    shape=original.shape,
                ),
            )
        self.refresh()

    def refresh(self):
        for target, source in zip(self.converted_values, self.original_values, strict=True):
            target.copy_(source)
        self.inverse_diagonal.copy_(self.owner.inverse_diagonal)

    def _stream(self):
        return self.owner._stream()


class _Float32Graph(FusedScalarDiffusionSolve):
    """FP32 PCG graph: dual-SpMV start, conditional loop; prefix/epilogue run around it.

    ``prepare`` (input conversion and initial guess) and ``finish`` (FP64 solution and
    increments) are single eager passes; the captured graph holds the start and loop.
    """

    @staticmethod
    def signature(ep):
        if ep.voltage.dtype != torch.float32 or ep.device.type != "cuda":
            raise ValueError("FP32 inner PCG requires float32 CUDA vectors")
        if any(matrix.dtype != np.float32 for matrix in (ep.left, ep.right)):
            raise ValueError("FP32 inner PCG requires float32 CUDA operators")
        return (ep.device, ep.count, ep.cg_iterations, ep.rtol)

    def __init__(self, ep):
        import cupy as cp

        if not (
            np.array_equal(ep.left.indptr.get(), ep.right.indptr.get())
            and np.array_equal(ep.left.indices.get(), ep.right.indices.get())
        ):
            raise ValueError(
                "FP32 audited diffusion requires left and right operators with one shared "
                "CSR topology"
            )
        self.cp, self.device = cp, ep.device
        self.rows = ep.count
        self.blocks, self.product_blocks = (ep.count + 255) // 256, (ep.count + 31) // 32
        self.dual_blocks = (ep.count + 31) // 32
        for name in ("work", "preconditioned"):
            setattr(self, name, torch.empty_like(ep.voltage))
        self.parts3, self.parts2 = (
            ep.voltage.new_empty(3 * self.blocks),
            ep.voltage.new_empty(2 * self.blocks),
        )
        self.parts_dual = ep.voltage.new_empty(3 * self.dual_blocks)
        self.alpha, self.beta, self.product_dot = (ep.voltage.new_empty(()) for _ in range(3))
        self.guess_order = INITIAL_GUESS_ORDER
        self.increment = torch.zeros_like(ep.voltage)
        self.previous_increment = torch.zeros_like(ep.voltage)
        csr, vectors = _sources()
        with ep._stream():
            self.float_csr_module = cp.RawModule(code=csr, options=("--std=c++17", "--fmad=false"))
            self.float_matvec = self.float_csr_module.get_function("csr_apply")
            self.float_condition = self.float_csr_module.get_function("condition")
            self.fused_module = cp.RawModule(
                code=vectors + _PREFIX_EPILOGUE, options=("--std=c++17", "--fmad=false")
            )
            self.fused_kernels = {
                name: self.fused_module.get_function(name)
                for name in (
                    "reduce_initialize",
                    "update_vectors",
                    "reduce_update",
                    "update_direction",
                    "scalar_alpha",
                    "guess_prepare",
                    "dual_initialize",
                    "solution_finish",
                )
            }
            for kernel in (*self.fused_kernels.values(), self.float_matvec, self.float_condition):
                kernel.compile()
        # Reuse the existing conditional-graph construction and lifetime rules.
        # The overridden methods below exclusively consume float32 pointers.
        ConditionalDiffusionSolve.__init__(self, ep)

    def _apply(self, matrix, vector, output):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.float_matvec(
                (self.product_blocks,),
                (256,),
                (
                    np.int32(self.rows),
                    *(self.cp.from_dlpack(x) for x in matrix),
                    self.cp.from_dlpack(vector),
                    self.cp.from_dlpack(output),
                ),
            )

    def _condition(self, *, increment):
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.float_condition(
                (1,),
                (1,),
                (
                    self.cp.from_dlpack(self.squared),
                    self.cp.from_dlpack(self.threshold),
                    self.cp.from_dlpack(self.iterations),
                    np.int32(increment),
                    np.int32(self.maximum_iterations),
                    np.uint64(int(self.handle)),
                ),
            )

    def _raw(self, name, blocks, *args):
        """256-thread launch with raw pointers; ``None`` is a null pointer."""
        pointers = tuple(
            np.uint64(0 if x is None else x.data_ptr())
            if x is None or isinstance(x, torch.Tensor)
            else x
            for x in args
        )
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.fused_kernels[name]((blocks,), (256,), pointers)

    def _initialize(self, *, set_condition=True):
        self._raw(
            "dual_initialize",
            self.dual_blocks,
            np.int32(self.rows),
            self.left[0],
            self.left[1],
            self.right[2],
            self.left[2],
            self.reaction,
            self.solution,
            self.ep.inverse_diagonal,
            self.residual,
            self.direction,
            self.parts_dual,
        )
        self._launch(
            "reduce_initialize",
            1,
            np.int32(self.dual_blocks),
            self.parts_dual,
            self.rz,
            self.squared,
            self.threshold,
            self.iterations,
            np.float32(self.rtol),
        )
        if set_condition:
            self._condition(increment=False)

    def _finish(self):
        # The audited solver computes the actual FP64 true residual instead.
        self.relative_residual.zero_()

    def prepare(self, reaction, copy=None):
        """FP32 reaction and initial guess; ``copy`` receives the FP64 reaction."""
        self._raw(
            "guess_prepare",
            self.blocks,
            np.int32(self.rows),
            reaction,
            self.increment,
            self.previous_increment,
            np.int32(self.guess_order),
            self.reaction,
            self.solution,
            copy,
        )

    def finish(self, out):
        """FP64 solution into ``out``; shift the diffusion increments."""
        self._raw(
            "solution_finish",
            self.blocks,
            np.int32(self.rows),
            self.solution,
            self.reaction,
            self.increment,
            self.previous_increment,
            np.int32(self.guess_order),
            out,
        )


class AuditedFloat32DiffusionSolve:
    """FP32 PCG with a periodic FP64 audit; owner equations/reference tolerances unchanged.

    The default converts matrix values and preconditioner every solve. Explicit
    operator_revision mode reuses converted values only for owners exposing a
    monotonic integer revision, bumped after every supported CUDA/host write and
    rollback. Raw external writes must call the owner's mark_operators_changed
    hook. Untracked owners retain every-solve conversion. The FP64 audit always
    uses live original values, including on cache hits.
    """

    @staticmethod
    def signature(
        ep, recursive_rtol=FP32_RECURSIVE_RTOL, audit_rtol=FP32_TRUE_RTOL, refresh_policy=None
    ):
        recursive_rtol = numerical_value(
            ep, "electrical", "fp32_recursive_relative", recursive_rtol
        )
        audit_rtol = numerical_value(ep, "electrical", "fp32_true_relative", audit_rtol)
        return (
            *FusedScalarDiffusionSolve.signature(ep),
            FP32_DIFFUSION_POLICY,
            float(recursive_rtol),
            float(audit_rtol),
            refresh_policy or getattr(ep, "diffusion_refresh", "every_solve"),
        )

    def __init__(
        self,
        ep,
        *,
        recursive_rtol=FP32_RECURSIVE_RTOL,
        audit_rtol=FP32_TRUE_RTOL,
        refresh_policy=None,
    ):
        recursive_rtol = numerical_value(
            ep, "electrical", "fp32_recursive_relative", recursive_rtol
        )
        audit_rtol = numerical_value(ep, "electrical", "fp32_true_relative", audit_rtol)
        if not 0 < recursive_rtol < 1 or not 0 < audit_rtol < 1:
            raise ValueError("FP32 residual limits must lie strictly between zero and one")
        self.refresh_policy = refresh_policy or getattr(ep, "diffusion_refresh", "every_solve")
        if self.refresh_policy not in ("every_solve", "operator_revision"):
            raise ValueError("FP32 refresh policy must be every_solve or operator_revision")
        self.key = self.signature(ep, recursive_rtol, audit_rtol, self.refresh_policy)
        self.last_operator_revision = None
        self.refresh_count = 0
        self.ep = weakref.proxy(ep)
        self.device, self.rtol = ep.device, float(audit_rtol)
        self.recursive_rtol, self.original_rtol = float(recursive_rtol), float(ep.rtol)
        self.audit_every = AUDIT_INTERVAL
        self.replay_count = 0
        self.reference = FusedScalarDiffusionSolve(ep)
        with ep._stream():
            self.float_operators = _FloatOperators(ep, recursive_rtol)
            self.inner = _Float32Graph(self.float_operators)
            # Two alternating FP64 outputs: the previous voltage stays valid for one step.
            self.outputs = [torch.empty_like(ep.voltage) for _ in range(2)]
            import cupy as cp

            self.range_module = cp.RawModule(
                code=_AUDIT_RANGE, options=("--std=c++17", "--fmad=false")
            )
            self.range_kernel = self.range_module.get_function("audit_range")
            self.range_kernel.compile()
            self.unsupported_rhs_range = torch.zeros((), device=self.device, dtype=torch.bool)
            self.audit_failed = torch.zeros((), device=self.device, dtype=torch.bool)
            self.original_limit_failed = torch.zeros_like(self.audit_failed)
            self.audit_failures = torch.zeros((), device=self.device, dtype=torch.int64)
            self.refresh_graph = self._capture(self.float_operators.refresh)
            self.audit_graph = self._capture(self._audit)

    def _capture(self, function):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            function()
        return graph

    def _audit(self):
        ref = self.reference
        ref.solution.copy_(self.inner.solution)
        ref._apply(ref.right, ref.reaction, ref.rhs)
        ref._finish()
        cp = self.reference.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.range_kernel(
                (1,),
                (1,),
                (
                    np.int32(self.ep.count),
                    np.int32(ref.blocks),
                    cp.from_dlpack(ref.rhs),
                    cp.from_dlpack(ref.parts2),
                    cp.from_dlpack(ref.relative_residual),
                    cp.from_dlpack(self.unsupported_rhs_range),
                ),
            )
        self.audit_failed.copy_(
            ~torch.isfinite(ref.relative_residual) | (ref.relative_residual > self.rtol)
        )
        self.original_limit_failed.copy_(
            ~torch.isfinite(ref.relative_residual) | (ref.relative_residual > self.original_rtol)
        )
        self.audit_failures.add_(self.audit_failed.to(torch.int64))

    def _operator_revision(self):
        value = getattr(self.ep, "operator_revision", None)
        return value if type(value) is int and value >= 0 else None

    @property
    def effective_refresh_policy(self):
        return self.refresh_policy if self._operator_revision() is not None else "every_solve"

    def invalidate_operator_cache(self):
        """Explicitly invalidate this workspace; shared owners should mark their revision."""
        self.last_operator_revision = None

    def refresh_operators(self):
        """Convert the live operators unless a tracked, unchanged revision allows reuse."""
        revision = self._operator_revision()
        if (
            revision is not None
            and self.last_operator_revision is not None
            and revision < self.last_operator_revision
        ):
            raise ValueError("Operator revision must be monotonic")
        if (
            self.refresh_policy == "every_solve"
            or revision is None
            or revision != self.last_operator_revision
        ):
            self.refresh_graph.replay()
            self.refresh_count += 1
            self.last_operator_revision = revision

    def solve(self, reaction, previous=None):
        """Return ``(voltage, relative_residual, iterations)``.

        ``voltage`` is one of two alternating buffers, never ``previous``; it is
        overwritten by the next solve but one.
        """
        if (
            reaction.dtype != torch.float64
            or reaction.device != self.device
            or reaction.shape != self.reference.reaction.shape
            or not reaction.is_contiguous()
        ):
            raise ValueError("Expected the original contiguous float64 CUDA voltage ABI")
        if self.signature(self.ep, self.recursive_rtol, self.rtol, self.refresh_policy) != self.key:
            raise ValueError("Diffusion operator/configuration changed; rebuild solver")
        inner = self.inner
        audit = self.replay_count % self.audit_every == 0
        with self.ep._stream():
            self.refresh_operators()
            inner.prepare(reaction, self.reference.reaction if audit else None)
            _check(
                inner.rt.cudaGraphLaunch(
                    inner.graph_exec,
                    inner.rt.cudaStream_t(torch.cuda.current_stream(self.device).cuda_stream),
                )
            )
            parity = self.replay_count % 2
            out = self.outputs[parity]
            if previous is not None and out.data_ptr() == previous.data_ptr():
                out = self.outputs[1 - parity]
            inner.finish(out)
            if audit:
                self.audit_graph.replay()
            self.replay_count += 1
            return out, self.reference.relative_residual.clone(), inner.iterations.clone()
