"""Small device counters copied only at an explicit outer reporting boundary."""

import torch


def snapshot_work(solver):
    if not hasattr(solver, "linear_iterations_total"):
        return None
    return torch.stack(
        (
            solver.linear_iterations_total,
            solver.linear_solves_total,
            solver.linear_guard_fallbacks_total,
            solver.linear_skipped_solves_total,
            getattr(solver, "linear_refinements_total", solver.linear_skipped_solves_total * 0),
        )
    ).clone()


def report_work(solver, before):
    if before is None:
        return None
    after = snapshot_work(solver)
    iterations, solves, fallbacks, skipped, refinements = (after - before).detach().cpu().tolist()
    return {
        "iterations": iterations,
        "solves": solves,
        "true_residual_guard_fallbacks": fallbacks,
        "true_residual_refinements": refinements,
        "nonlinear_converged_skipped_solves": skipped,
        "scope": "Executed solver replay iterations, including rejected attempts; "
        "graph setup/warmup excluded. Counters are read at the outer reporting boundary.",
    }
