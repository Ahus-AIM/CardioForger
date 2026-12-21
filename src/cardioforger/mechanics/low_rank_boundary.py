"""Device-resident positive semidefinite boundary action without dense assembly."""

from dataclasses import dataclass

import torch


@dataclass
class LowRankBoundaryTangent:
    """Apply ``F Fᵀ`` with ``factor[node, component, mode]`` in float64.

    The owner supplies the physical scaling and zeros constrained rows before
    construction. Factor values may be refreshed outside graph replay; cloning
    and tensor enumeration let the existing linear graphs copy them to stable
    capture storage. No global dense matrix or host reduction is constructed.
    """

    factor: torch.Tensor

    def __post_init__(self):
        if (
            self.factor.ndim != 3
            or self.factor.shape[1] != 3
            or self.factor.dtype != torch.float64
            or self.factor.device.type not in ("cpu", "cuda")
            or not self.factor.is_contiguous()
        ):
            raise ValueError("Low-rank factor must be contiguous float64 [nodes, 3, rank]")

    def apply(self, vector):
        if (
            vector.shape != self.factor.shape[:2]
            or vector.dtype != self.factor.dtype
            or vector.device != self.factor.device
        ):
            raise ValueError("Low-rank boundary requires matching float64 nodal vectors")
        if self.factor.shape[2] == 0:
            return torch.zeros_like(vector)
        flat = self.factor.view(-1, self.factor.shape[2])
        coefficients = flat.transpose(0, 1) @ vector.reshape(-1)
        return (flat @ coefficients).reshape_as(vector)

    __call__ = apply

    def nodal_blocks(self):
        """Exact three-by-three nodal diagonal blocks of the global action."""
        return torch.bmm(self.factor, self.factor.transpose(1, 2))

    def tensors(self):
        return (self.factor,)

    def clone(self):
        return LowRankBoundaryTangent(self.factor.clone())
