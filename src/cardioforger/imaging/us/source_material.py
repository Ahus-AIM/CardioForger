"""Exact scalar source Jacobians without dense source-assembly backward graphs."""

import torch
from torch.autograd.function import once_differentiable


class _ScalarSources(torch.autograd.Function):
    @staticmethod
    def forward(ctx, values, bases, *controls):
        ctx.shapes = [c.shape for c in controls]
        ctx.control_dtypes = [c.dtype for c in controls]
        ctx.layout = [
            (i, j) for i, group in enumerate(bases) for j, b in enumerate(group) if b is not None
        ]
        ctx.save_for_backward(*(bases[i][j] for i, j in ctx.layout))
        return tuple(values)

    @staticmethod
    @once_differentiable
    def backward(ctx, *cotangents):
        result = [None] * len(ctx.shapes)
        for (i, j), basis in zip(ctx.layout, ctx.saved_tensors, strict=True):
            if cotangents[j] is None:
                continue
            value = (cotangents[j].double() * basis.double()).sum().to(ctx.control_dtypes[i])
            result[i] = value if result[i] is None else result[i] + value
        return (None, None, *result)


def scalar_source_graph(assemble, controls):
    """Evaluate the original laws and their scalar forward-mode Jacobians.

    Geometry is fixed. Forward AD differentiates the actual casts, interpolation,
    pressure branches and anisotropy law, including trainable zero coefficients.
    No backward graph of the large source-assembly intermediates is retained.
    """
    requested = [
        i for i, c in enumerate(controls) if isinstance(c, torch.Tensor) and c.requires_grad
    ]
    values = None
    bases = []
    selected = []
    for index in requested:
        plain = [
            c.detach().requires_grad_(c.requires_grad) if isinstance(c, torch.Tensor) else c
            for c in controls
        ]
        with torch.no_grad(), torch.autograd.forward_ad.dual_level():
            plain[index] = torch.autograd.forward_ad.make_dual(
                plain[index], torch.ones_like(plain[index])
            )
            output = assemble(*plain)
            unpacked = [torch.autograd.forward_ad.unpack_dual(value) for value in output]
            values = tuple(pair.primal for pair in unpacked)
            bases.append(
                tuple(
                    None if pair.tangent is None else pair.tangent.contiguous() for pair in unpacked
                )
            )
        selected.append(controls[index])
    if values is None:
        with torch.no_grad():
            values = assemble(*controls)
        return values, ()
    result = _ScalarSources.apply(values, bases, *selected)
    descriptors = tuple((control, basis) for control, basis in zip(selected, bases, strict=True))
    return result, descriptors
