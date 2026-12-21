"""Optional FP64 pass fusion for the existing conditional diffusion solve.

The live CSR operator, iteration limit, stopping tolerance and final true residual
are retained. Vector passes use fixed two-stage reductions; pAp retains Torch's
distributed dot product to avoid a serial reduction bottleneck. Summation order
can differ at roundoff. Persistent scratch has no history between solve calls.
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.electrical.ep_linear import ConditionalDiffusionSolve


class FusedDiffusionSolve(ConditionalDiffusionSolve):
    extra_kernel_names = ()

    def __init__(self, ep):
        import cupy as cp

        self.signature(ep)  # Reject unsupported ABI/device before allocating raw buffers.
        if ep.count < 1:
            raise ValueError("Fused diffusion requires a nonempty operator")
        self.rows = ep.count
        self.blocks = (ep.count + 255) // 256
        self.product_blocks = (ep.count + 31) // 32
        self.work = torch.empty_like(ep.voltage)
        self.preconditioned = torch.empty_like(ep.voltage)
        self.parts3 = ep.voltage.new_empty((3 * self.blocks,))
        self.parts2 = ep.voltage.new_empty((2 * self.blocks,))
        self.alpha, self.beta = (ep.voltage.new_empty(()) for _ in range(2))
        with ep._stream():
            self.fused_module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.fused_kernels = {
                name: self.fused_module.get_function(name)
                for name in (
                    "initialize_vector",
                    "reduce_initialize",
                    "update_vectors",
                    "reduce_update",
                    "update_direction",
                    "finish_partial",
                    "finish_reduce",
                    *self.extra_kernel_names,
                )
            }
            for kernel in self.fused_kernels.values():
                kernel.compile()
        super().__init__(ep)

    def _launch(self, name, blocks, *args):
        cp = self.cp
        threads = 1024 if name.startswith("reduce_") or name == "finish_reduce" else 256
        if name == "scalar_alpha":
            threads = 1
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.fused_kernels[name](
                (blocks,),
                (threads,),
                tuple(cp.from_dlpack(x) if isinstance(x, torch.Tensor) else x for x in args),
            )

    def _apply(self, matrix, vector, output):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.matvec_kernel(
                (self.product_blocks,),
                (256,),
                (
                    np.int32(self.rows),
                    *(cp.from_dlpack(x) for x in matrix),
                    cp.from_dlpack(vector),
                    cp.from_dlpack(output),
                ),
            )

    def _initialize(self, *, set_condition=True):
        self._apply(self.right, self.reaction, self.rhs)
        self._apply(self.left, self.reaction, self.work)
        self._launch(
            "initialize_vector",
            self.blocks,
            np.int32(self.rows),
            self.reaction,
            self.rhs,
            self.work,
            self.ep.inverse_diagonal,
            self.solution,
            self.residual,
            self.direction,
            self.parts3,
        )
        self._launch(
            "reduce_initialize",
            1,
            np.int32(self.blocks),
            self.parts3,
            self.rz,
            self.squared,
            self.threshold,
            self.iterations,
            np.float64(self.rtol),
        )
        if set_condition:
            self._condition(increment=False)

    def _iteration(self, *, set_condition=True):
        self._compute_alpha()
        self._launch(
            "update_vectors",
            self.blocks,
            np.int32(self.rows),
            self.direction,
            self.work,
            self.ep.inverse_diagonal,
            self.alpha,
            self.solution,
            self.residual,
            self.preconditioned,
            self.parts2,
        )
        self._launch(
            "reduce_update",
            1,
            np.int32(self.blocks),
            self.parts2,
            self.rz,
            self.squared,
            self.threshold,
            self.beta,
        )
        self._launch(
            "update_direction",
            self.blocks,
            np.int32(self.rows),
            self.preconditioned,
            self.beta,
            self.direction,
        )
        if set_condition:
            self._condition(increment=True)

    def _compute_alpha(self):
        self._apply(self.left, self.direction, self.work)
        self.alpha.copy_(
            torch.where(
                self.squared > self.threshold,
                self.rz
                / torch.dot(self.direction, self.work).clamp_min(torch.finfo(torch.float64).tiny),
                0.0,
            )
        )

    def _finish(self):
        self._apply(self.left, self.solution, self.work)
        self._launch(
            "finish_partial", self.blocks, np.int32(self.rows), self.rhs, self.work, self.parts2
        )
        self._launch("finish_reduce", 1, np.int32(self.blocks), self.parts2, self.relative_residual)


class FusedScalarDiffusionSolve(FusedDiffusionSolve):
    """Optional scalar alpha fusion, retaining the original CSR and Torch dot.

    Only the scalar compare, clamp, division, selection and assignment are fused.
    The FP64 matvec and distributed pAp reduction retain their original execution
    and summation order. The dot output buffer is overwritten every iteration.
    """

    extra_kernel_names = ("scalar_alpha",)

    def __init__(self, ep):
        self.signature(ep)
        self.product_dot = ep.voltage.new_empty(())
        super().__init__(ep)

    def _compute_alpha(self):
        self._apply(self.left, self.direction, self.work)
        torch.dot(self.direction, self.work, out=self.product_dot)
        self._launch(
            "scalar_alpha",
            1,
            self.product_dot,
            self.rz,
            self.squared,
            self.threshold,
            self.alpha,
        )


class ExtrapolatedFusedScalarDiffusionSolve(FusedScalarDiffusionSolve):
    """Scalar-fused PCG started from ``reaction + previous (solution - reaction)``.

    Opt-in initial-guess policy (``conditional_fused_scalar_extrapolated``): the
    operator, cap, relative tolerance (on the same right-hand side) and post-solve true
    residual are unchanged; only the starting vector differs, so solutions differ
    within the tolerance. The previous diffusion increment is the only carried state;
    it starts at zero and resets whenever the solver is rebuilt (new operator).
    """

    def __init__(self, ep):
        self.guess = ep.voltage.clone()
        self.increment = torch.zeros_like(ep.voltage)
        super().__init__(ep)

    def _initialize(self, *, set_condition=True):
        self._apply(self.right, self.reaction, self.rhs)
        self._apply(self.left, self.guess, self.work)
        self._launch(
            "initialize_vector",
            self.blocks,
            np.int32(self.rows),
            self.guess,
            self.rhs,
            self.work,
            self.ep.inverse_diagonal,
            self.solution,
            self.residual,
            self.direction,
            self.parts3,
        )
        self._launch(
            "reduce_initialize",
            1,
            np.int32(self.blocks),
            self.parts3,
            self.rz,
            self.squared,
            self.threshold,
            self.iterations,
            np.float64(self.rtol),
        )
        if set_condition:
            self._condition(increment=False)

    def solve(self, reaction):
        torch.add(reaction, self.increment, out=self.guess)
        solution, residual, iterations = super().solve(reaction)
        torch.sub(solution, reaction, out=self.increment)
        return solution, residual, iterations
