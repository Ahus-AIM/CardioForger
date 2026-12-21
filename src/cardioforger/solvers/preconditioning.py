"""Optional nodal preconditioners; the physical operator is never modified."""

import torch

from cardioforger.mechanics.boundary_tangent import BoundaryTangent, SumBoundaryTangent


def _boundary_blocks(operator, nodes):
    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryTangent
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    blocks = nodes.new_zeros((len(nodes), 3, 3))
    if operator is None:
        return blocks
    if isinstance(operator, AssembledBoundaryTangent):
        return operator.blocks
    if isinstance(operator, LowRankBoundaryTangent):
        return operator.nodal_blocks()
    if isinstance(operator, SumBoundaryTangent):
        for term in operator.terms:
            blocks.add_(_boundary_blocks(term, nodes))
        return blocks
    if not isinstance(operator, BoundaryTangent):
        raise TypeError("Boundary-aware preconditioning requires explicit boundary tangents")
    indices = operator.indices
    count, width = indices.shape
    local = operator.matrix.reshape(count, width, 3, width, 3).permute(0, 1, 3, 2, 4)
    # Repeated local indices also contribute off-diagonal local entries to the
    # assembled nodal diagonal. Avoid assuming disjoint master/slave vertices.
    matching = indices[:, :, None] == indices[:, None, :]
    diagonal = (local * matching[:, :, :, None, None]).sum(dim=2)
    blocks.index_add_(0, indices.flatten(), diagonal.reshape(-1, 3, 3))
    if operator.fixed is not None:
        free = ~operator.fixed
        blocks.mul_(free[:, :, None] * free[:, None, :])
    return blocks


def nodal_blocks(solver, matrix, extra_operator=None, *, mode="element"):
    """Assemble element-only or complete local-boundary nodal diagonal blocks."""
    if mode not in ("element", "boundary_aware"):
        raise ValueError("Preconditioner mode must be 'element' or 'boundary_aware'")
    nodes = solver.case.nodes
    local = matrix.reshape(-1, 4, 3, 4, 3)
    blocks = torch.zeros((len(nodes), 3, 3), device=nodes.device, dtype=nodes.dtype).index_add_(
        0,
        solver.indices,
        local.diagonal(dim1=1, dim2=3).permute(0, 3, 1, 2).reshape(-1, 3, 3),
    )
    if mode == "boundary_aware":
        blocks = blocks + _boundary_blocks(extra_operator, nodes)
    blocks = blocks * solver.free[:, :, None] * solver.free[:, None, :]
    return blocks + torch.diag_embed((~solver.free).to(nodes.dtype))


def prepare_nodal_blocks(solver, matrix, extra_operator=None, *, mode="element"):
    """Return inverses usable by eager and captured BiCGSTAB implementations.

    Singular-block handling and true residual acceptance remain with the owning
    solver, matching the existing element-only preconditioner.
    """
    blocks = nodal_blocks(solver, matrix, extra_operator, mode=mode)
    return torch.linalg.inv_ex(blocks, check_errors=False).inverse


class ReusableNodalBlocks:
    """Bounded reuse with stable device storage for captured solver graphs.

    Reuse is only an approximate inverse, never a reused physical operator.
    The owner clears this cache on checkpoint load and rollback. A fixed age cap
    bounds stale coefficients; shape/option changes rebuild immediately.
    Nonlinear and final full-system residual checks remain unchanged.
    """

    def __init__(self):
        self.inverse = None
        self.signature = None
        self.age = 0
        self.rebuilds = 0

    def clear(self):
        self.signature = None
        self.age = 0

    def prepare(self, solver, matrix, operator=None):
        from cardioforger.solvers.linear_graph import _boundary_key, _tensor_key

        options = solver.linear_solve_options
        boundary = _boundary_key(operator)
        if boundary is None:
            raise TypeError("Preconditioner reuse requires explicit boundary tangents")
        signature = (
            _tensor_key(matrix),
            solver.free.data_ptr(),
            boundary,
            options.preconditioner,
            options.preconditioner_reuse,
        )
        if signature != self.signature or self.age >= options.preconditioner_reuse:
            fresh = prepare_nodal_blocks(solver, matrix, operator, mode=options.preconditioner)
            if (
                self.inverse is None
                or self.inverse.shape != fresh.shape
                or self.inverse.dtype != fresh.dtype
                or self.inverse.device != fresh.device
            ):
                self.inverse = fresh
            else:
                self.inverse.copy_(fresh)
            self.signature = signature
            self.age = 0
            self.rebuilds += 1
        self.age += 1
        return self.inverse
