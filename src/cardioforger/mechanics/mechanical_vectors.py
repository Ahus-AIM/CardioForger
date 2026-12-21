"""Optional FP64 vector-pass fusion for the existing nonsymmetric BiCGSTAB.

Three CUDA kernels combine vector updates and nodal inverse applications.
All dot products, convergence reductions, scalar guards, boundary/volume
operators and final true-residual checks retain the reference implementation.
The inverse is current and row-major, including nonsymmetric nodal blocks.
This changes execution only; FMA contraction and fast math are disabled.
"""

from pathlib import Path

import numpy as np
import torch

from cardioforger.solvers.linear_termination import ConditionalLinearSolve


class FusedMechanicalLinearSolve(ConditionalLinearSolve):
    @staticmethod
    def signature(solver, matrix, rhs, operator):
        key = ConditionalLinearSolve.signature(solver, matrix, rhs, operator)
        if rhs.ndim != 2 or rhs.shape[1] != 3 or not len(rhs) or not rhs.is_contiguous():
            raise ValueError("Fused mechanical vectors require contiguous nonempty (nodes, 3) RHS")
        return key

    def __init__(self, solver, matrix, rhs, operator):
        import cupy as cp

        self.signature(solver, matrix, rhs, operator)
        self.preconditioned, self.intermediate, self.second = (
            torch.empty_like(rhs) for _ in range(3)
        )
        with torch.cuda.device(rhs.device), cp.cuda.Device(rhs.device.index):
            self.fused_module = cp.RawModule(
                code=Path(__file__).with_suffix(".cu").read_text(),
                options=("--std=c++17", "--fmad=false"),
            )
            self.fused_kernels = {
                name: self.fused_module.get_function(name)
                for name in (
                    "direction_precondition",
                    "intermediate_precondition",
                    "update_solution_residual",
                )
            }
            for kernel in self.fused_kernels.values():
                kernel.compile()
        super().__init__(solver, matrix, rhs, operator)

    def _launch(self, name, count, *args):
        cp = self.cp
        with cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.fused_kernels[name](
                ((count + 255) // 256,),
                (256,),
                (
                    np.int32(count),
                    *(cp.from_dlpack(x) for x in args),
                ),
            )

    def _iteration(self, *, set_condition=True):
        active = self.residual_squared > self.threshold
        rho = (self.shadow * self.residual).sum()
        self._launch(
            "direction_precondition",
            len(self.rhs),
            self.residual,
            self.product,
            self.inverse_blocks,
            rho,
            self.rho_previous,
            self.alpha,
            self.omega,
            self.direction,
            self.preconditioned,
        )
        product = self._operator(self.preconditioned)
        self.alpha.copy_(torch.where(active, self._divide(rho, (self.shadow * product).sum()), 0.0))
        self._launch(
            "intermediate_precondition",
            len(self.rhs),
            self.residual,
            product,
            self.inverse_blocks,
            self.alpha,
            self.intermediate,
            self.second,
        )
        second_product = self._operator(self.second)
        self.omega.copy_(
            torch.where(
                active & (self.intermediate.square().sum() > self.threshold),
                self._divide(
                    (second_product * self.intermediate).sum(), second_product.square().sum()
                ),
                0.0,
            )
        )
        self._launch(
            "update_solution_residual",
            self.rhs.numel(),
            self.preconditioned,
            self.second,
            self.intermediate,
            product,
            second_product,
            self.alpha,
            self.omega,
            self.solution,
            self.residual,
            self.product,
        )
        self.rho_previous.copy_(rho)
        self.residual_squared.copy_(self.residual.square().sum())
        if set_condition:
            self._condition(increment=True)
