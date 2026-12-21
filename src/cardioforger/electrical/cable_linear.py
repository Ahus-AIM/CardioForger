"""Adapt the cable's Torch CSR operators to the existing fused CUDA PCG graph."""

import weakref
from contextlib import contextmanager

import torch

from cardioforger.electrical.ep_linear_fused import FusedScalarDiffusionSolve


class CableDiffusionSolve:
    """Own zero-copy values, int32 topology and reusable same-equation PCG buffers.

    The reference converts only topology and retains the native FP64 solve.
    The audited FP32 policy also converts execution values, retaining native FP64
    operators for its true-residual audit and separate acceptance. This workspace
    contains no accepted physical history; the FP32 policy carries only its
    initial-guess increments between solves.
    """

    @staticmethod
    def signature(cable):
        device = cable.voltage.device
        if device.type != "cuda" or cable.voltage.dtype != torch.float64:
            raise ValueError("Fused cable diffusion requires CUDA float64 voltage")
        if (
            cable.voltage.shape != (cable.count,)
            or cable.inverse_diagonal.shape != (cable.count,)
            or cable.inverse_diagonal.dtype != torch.float64
            or cable.inverse_diagonal.device != device
        ):
            raise ValueError("Fused cable diffusion requires matching float64 CUDA preconditioning")
        if cable.count >= 2**31:
            raise ValueError("Fused cable diffusion requires int32-compatible topology")
        matrices = (cable.left, cable.right)
        for matrix in matrices:
            if (
                matrix.layout != torch.sparse_csr
                or matrix.shape != (cable.count, cable.count)
                or matrix.device != device
                or matrix.dtype != torch.float64
                or matrix._nnz() >= 2**31
            ):
                raise ValueError("Fused cable diffusion requires square float64 CUDA CSR operators")
        return (
            device,
            cable.count,
            cable.cg_iterations,
            cable.rtol,
            getattr(cable, "diffusion_solver", "conditional_fused_scalar"),
            getattr(cable, "diffusion_refresh", "every_solve"),
            cable.inverse_diagonal.data_ptr(),
            *(
                tensor.data_ptr()
                for matrix in matrices
                for tensor in (matrix.crow_indices(), matrix.col_indices(), matrix.values())
            ),
        )

    def __init__(self, cable):
        import cupy as cp
        from cupyx.scipy import sparse

        self.numerical_policy = getattr(cable, "numerical_policy", None)
        self.owner = weakref.proxy(cable)
        self.key = self.signature(cable)
        self.cp, self.device = cp, cable.voltage.device
        self.count, self.voltage = cable.count, cable.voltage
        self.cg_iterations, self.rtol = cable.cg_iterations, cable.rtol
        self.inverse_diagonal = cable.inverse_diagonal
        self.diffusion_refresh = getattr(cable, "diffusion_refresh", "every_solve")
        self.storage = []
        with self._stream():
            for name in ("left", "right"):
                matrix = getattr(cable, name)
                tensors = (
                    matrix.crow_indices().to(torch.int32),
                    matrix.col_indices().to(torch.int32),
                    matrix.values(),
                )
                self.storage.extend(tensors)
                crow, columns, values = (cp.from_dlpack(tensor) for tensor in tensors)
                setattr(self, name, sparse.csr_matrix((values, columns, crow), shape=matrix.shape))
            self.audited = getattr(cable, "diffusion_solver", "fixed") == "conditional_fp32_audited"
            if self.audited:
                from cardioforger.electrical.ep_linear_fp32 import (
                    AuditedFloat32DiffusionSolve,
                )

                self.graph = AuditedFloat32DiffusionSolve(self)
            else:
                self.graph = FusedScalarDiffusionSolve(self)

    @property
    def operator_revision(self):
        return getattr(self.owner, "operator_revision", None)

    @contextmanager
    def _stream(self):
        with (
            torch.cuda.device(self.device),
            self.cp.cuda.Device(self.device.index),
            self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            yield

    def solve(self, reaction, previous=None):
        """``previous`` (the cable voltage) is never the audited FP32 solver's output."""
        if self.audited:
            return self.graph.solve(reaction, previous=previous)
        return self.graph.solve(reaction)
