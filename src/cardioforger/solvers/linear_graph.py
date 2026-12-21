"""Optional CUDA capture of the unchanged fixed-budget mechanical linear solve."""

import torch

from cardioforger.core import capture_exclusion
from cardioforger.core.numerical_policy import numerical_value
from cardioforger.mechanics.boundary_tangent import BoundaryTangent, SumBoundaryTangent


def _mechanical_policy_key(solver):
    """Semantic capture identity; explicit policy changes require fresh graphs."""
    return (
        numerical_value(solver, "mechanics", "linear_relative", 1e-10),
        numerical_value(solver, "mechanics", "skip_relative", 1e-8),
    )


def _tensor_key(value):
    return None if value is None else (value.shape, value.dtype, value.device)


def _boundary_key(operator):
    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryTangent
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    if operator is None:
        return ()
    if isinstance(operator, AssembledBoundaryTangent):
        return ("boundary_csr", *(_tensor_key(value) for value in operator.tensors()))
    if isinstance(operator, LowRankBoundaryTangent):
        return ("boundary_low_rank", _tensor_key(operator.factor))
    if isinstance(operator, BoundaryTangent):
        return (
            "boundary",
            _tensor_key(operator.indices),
            _tensor_key(operator.matrix),
            _tensor_key(operator.fixed),
            operator.kernels is not None,
        )
    if isinstance(operator, SumBoundaryTangent):
        terms = tuple(_boundary_key(term) for term in operator.terms)
        return None if None in terms else ("sum", terms)
    return None


def _boundary_clone(operator):
    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryTangent
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    if operator is None:
        return None
    if isinstance(operator, (AssembledBoundaryTangent, LowRankBoundaryTangent)):
        return operator.clone()
    if isinstance(operator, SumBoundaryTangent):
        return SumBoundaryTangent(tuple(_boundary_clone(term) for term in operator.terms))
    return BoundaryTangent(
        operator.indices.clone(),
        operator.matrix.clone(),
        None if operator.fixed is None else operator.fixed.clone(),
        operator.kernels,
    )


def _boundary_tensors(operator):
    from cardioforger.mechanics.assembled_boundary import AssembledBoundaryTangent
    from cardioforger.mechanics.low_rank_boundary import LowRankBoundaryTangent

    if operator is None:
        return ()
    if isinstance(operator, (AssembledBoundaryTangent, LowRankBoundaryTangent)):
        return operator.tensors()
    if isinstance(operator, SumBoundaryTangent):
        return tuple(value for term in operator.terms for value in _boundary_tensors(term))
    values = (operator.indices, operator.matrix)
    return values if operator.fixed is None else (*values, operator.fixed)


class CUDALinearSolve:
    """Single-shape graph with device-only input refresh and independent outputs.

    Capture includes preconditioner construction, every BiCGSTAB iteration and the
    final residual. Shape/budget changes recapture; topology values and fixed masks
    are refreshed on every call. The solver's immutable case topology is retained
    by its owning Mechanics instance. No reduction scalar is copied to the host.
    """

    @staticmethod
    def signature(solver, matrix, rhs, operator):
        boundary = _boundary_key(operator)
        if not matrix.is_cuda or not rhs.is_cuda or boundary is None:
            return None
        return (
            _tensor_key(matrix),
            _tensor_key(rhs),
            boundary,
            solver.linear_iterations,
            solver.linear_solve_options,
            _mechanical_policy_key(solver),
        )

    def __init__(self, solver, matrix, rhs, operator):
        self.key = self.signature(solver, matrix, rhs, operator)
        capture_exclusion.quiesce("mechanics.linear_graph")
        self.matrix = matrix.clone()
        self.rhs = rhs.clone()
        self.operator = _boundary_clone(operator)
        self.boundary_inputs = _boundary_tensors(self.operator)
        self.graph = torch.cuda.CUDAGraph()
        self.capture_count = 1
        self.replay_count = 0
        with torch.cuda.device(rhs.device):
            current = torch.cuda.current_stream(rhs.device)
            stream = torch.cuda.Stream(device=rhs.device)
            stream.wait_stream(current)
            # Compile CuPy kernels and initialize library workspaces before capture.
            with torch.cuda.stream(stream):
                solver._linear_solve_eager(self.matrix, self.rhs, self.operator)
            current.wait_stream(stream)
            with torch.cuda.graph(self.graph, stream=stream):
                self.output = solver._linear_solve_eager(self.matrix, self.rhs, self.operator)
                self.residual = solver.last_linear_relative_residual
            current.wait_stream(stream)

    def solve(self, matrix, rhs, operator):
        self.matrix.copy_(matrix)
        self.rhs.copy_(rhs)
        for target, source in zip(self.boundary_inputs, _boundary_tensors(operator), strict=True):
            target.copy_(source)
        self.graph.replay()
        self.replay_count += 1
        return self.output.clone(), self.residual.clone()
