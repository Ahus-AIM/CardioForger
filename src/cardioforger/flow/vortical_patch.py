"""Opt-in SPD spatial block Jacobi for the unchanged boundary Schur operator."""

import math

import torch


class SpatialPatch:
    """64-marker Morton patches of (2/3) H H^T + epsilon I.

    H uses the actual CBS4/3 stencil, weights and mixed trace projectors.
    The periodic Leray projection remains in the exact Krylov operator; its
    isotropic 2/3 approximation is used only in this preconditioner. Disjoint
    blocks and positive epsilon make the approximation SPD, including tangent
    storage directions of normal-only rows. No boundary rows are removed.
    """

    def __init__(self, transfer, solver, regularization, *, patch_size=64):
        if solver.interpolation_kernel != "cbs4-3":
            raise ValueError("Spatial patches require the CBS4/3 interpolation stencil")
        if regularization <= 0 or patch_size < 1:
            raise ValueError("Spatial patches require positive regularization and patch size")
        position = transfer.physical.position
        count = len(position)
        self.count, self.patch_size = count, patch_size
        coordinate = (position - solver.origin_m) / solver.spacing_m
        cell = torch.floor(coordinate).long()
        key = torch.zeros(count, device=position.device, dtype=torch.long)
        # Grid dimensions bound the number of bits; no coordinate quantization
        # beyond ordering is used in constructing the interpolation Gram matrix.
        for bit in range(max(solver.shape).bit_length()):
            for axis in range(3):
                key |= ((cell[:, axis] >> bit) & 1) << (3 * bit + axis)
        order = torch.argsort(key, stable=True)
        padded = math.ceil(count / patch_size) * patch_size
        self.order = torch.cat((order, order.new_zeros(padded - count)))
        valid = torch.arange(padded, device=position.device) < count
        # FP64 construction avoids losing the epsilon eigenspace in the Gram
        # assembly. Inverse factors are stored in solver precision; Gram products
        # still define an SPD inverse without a hidden diagonal shift.
        point = coordinate[self.order].double().reshape(-1, patch_size, 3)
        normal = transfer.normal[self.order].double()
        identity = torch.eye(3, device=position.device, dtype=torch.float64)
        projector = torch.where(
            transfer.normal_only[self.order, None, None],
            normal[:, :, None] * normal[:, None, :],
            identity,
        )
        projector *= (transfer.weights[self.order].double() * valid)[:, None, None]
        projector = projector.reshape(-1, patch_size, 3, 3)
        factors = []
        # Bound transient pair-stencil storage independently of the case size.
        for begin in range(0, len(point), 32):
            p = point[begin : begin + 32]
            r = projector[begin : begin + 32]
            gram = p.new_zeros((len(p), patch_size, 3, patch_size, 3))
            for component in range(3):
                overlap = p.new_ones((len(p), patch_size, patch_size))
                for axis in range(3):
                    x = p[..., axis] - (0 if component == axis else 0.5)
                    lower = torch.floor(x if component == axis else x + 0.5).long()
                    offsets = torch.arange(-1, 3 if component == axis else 2, device=p.device)
                    index = lower[..., None] + offsets
                    d = (x[..., None] - index).abs()
                    if component == axis:
                        w = torch.where(
                            d < 1,
                            2 / 3 - d.square() + 0.5 * d.pow(3),
                            torch.where(d < 2, (2 - d).pow(3) / 6, 0),
                        )
                    else:
                        w = torch.where(
                            d < 0.5,
                            0.75 - d.square(),
                            torch.where(d < 1.5, 0.5 * (1.5 - d).square(), 0),
                        )
                    equal = (
                        index[:, :, None, :, None] % solver.shape[axis]
                        == index[:, None, :, None, :] % solver.shape[axis]
                    )
                    overlap *= (equal * w[:, :, None, :, None] * w[:, None, :, None, :]).sum(
                        (-1, -2)
                    )
                gram += torch.einsum(
                    "pij,pia,pjb->piajb", overlap, r[..., component], r[..., component]
                )
            gram = gram.reshape(len(p), 3 * patch_size, 3 * patch_size) * (2 / 3)
            gram.diagonal(dim1=-2, dim2=-1).add_(regularization)
            factor, info = torch.linalg.cholesky_ex(gram)
            if bool((info != 0).any()):
                raise RuntimeError(
                    "Spatial patch Gram is not positive definite; no fallback applied"
                )
            factors.append(
                torch.linalg.solve_triangular(
                    factor,
                    torch.eye(3 * patch_size, device=p.device, dtype=p.dtype).expand_as(factor),
                    upper=False,
                ).to(position.dtype)
            )
        self.factor = torch.cat(factors)

    @property
    def tensors(self):
        return (self.order, self.factor)

    def __call__(self, residual):
        ordered = residual[self.order].reshape(-1, 3 * self.patch_size, 1)
        solved = torch.bmm(self.factor, ordered)
        solved = torch.bmm(self.factor.transpose(-1, -2), solved).reshape(-1, 3)[: self.count]
        result = torch.empty_like(residual)
        result[self.order[: self.count]] = solved
        return result
