"""Aortic lumen wall-compliance calibration (CT-heart study driver, experimental).

    python -m cardioforger.components.aortic_lumen_calibration CASE_DIR OUT_DIR \
        --factors 1,2,4,8,12,16 [--target-wall-compliance 0.631]
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np

WALL, VALVE_DISK, OUTLET_DISK = 175, 173, 176
COMPETITOR_SURFACES = (178, 130, 131, 132, 133)
AORTIC_WALL_MATERIAL = 40
TARGET_RELATIVE_RESIDUAL = 1e-6
MAX_RESTARTS = 30
LINEAR_ITERATIONS = 400
VOLUME_STEP = 0.05


def restart_solve(apply, solve, rhs, *, target=TARGET_RELATIVE_RESIDUAL, max_restarts=MAX_RESTARTS):
    """Residual-correction restarts of an inexact linear solve.

    ``apply(x)`` is the full operator, ``solve(r)`` an approximate inverse. Returns the
    solution, the relative residual after every solve and whether ``target`` was reached.
    Stops early on a non-finite residual.
    """
    norm = float(np.sqrt(float((rhs * rhs).sum())))
    solution = rhs * 0
    residual = rhs
    history = []
    for _ in range(max_restarts + 1):
        solution = solution + solve(residual)
        residual = rhs - apply(solution)
        relative = float(np.sqrt(float((residual * residual).sum()))) / max(norm, 1e-300)
        history.append(relative)
        if relative < target or not math.isfinite(relative):
            break
    return solution, history, history[-1] < target


def select_wall_cells(case):
    """Boolean cell mask of the aortic wall by the study's material-40 graph rule."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from cardioforger.flow.coarse_flow_geometry import _keys

    n = len(case.nodes)
    material = case.parameters[:, 10].cpu().numpy()
    wall_material = material == AORTIC_WALL_MATERIAL
    cells = case.cells.cpu().numpy()[wall_material]
    sides = ([0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3])
    keys = np.concatenate([_keys(cells[:, side], n) for side in sides])
    order = np.argsort(keys)
    shared = np.flatnonzero(np.diff(keys[order]) == 0)
    i, j = order[shared] % len(cells), order[shared + 1] % len(cells)
    centre = case.initial_position.cpu().numpy()[cells].mean(1)
    graph = coo_matrix(
        (np.linalg.norm(centre[i] - centre[j], axis=1), (i, j)), shape=(len(cells),) * 2
    ).tocsr()
    seeds = np.isin(keys, _keys(case.surfaces[WALL].cpu().numpy(), n)).reshape(4, -1).any(0)
    others = np.concatenate([case.surfaces[label].cpu().numpy() for label in COMPETITOR_SURFACES])
    other = np.isin(keys, _keys(others, n)).reshape(4, -1).any(0) & ~seeds
    aortic = dijkstra(graph, directed=False, indices=np.flatnonzero(seeds), min_only=True)
    competing = dijkstra(graph, directed=False, indices=np.flatnonzero(other), min_only=True)
    mask = np.zeros(len(material), bool)
    mask[np.flatnonzero(wall_material)[aortic < competing]] = True
    return mask


def measure(case, mask, factors, log=print, segment_volumes=None):
    """Converged tangent wall compliance (mL/mmHg) of the closed lumen for each factor.

    ``segment_volumes(position)`` (optional, mL per segment, CPU array of a position tensor) adds
    the compliance of every lumen segment from the same displacement field (sum = total)."""
    import torch

    from cardioforger.coupling.circulation import MMHG_TO_PA
    from cardioforger.mechanics.boundary import cavity_volumes
    from cardioforger.mechanics.fem import Mechanics
    from cardioforger.solvers.linear_options import LinearSolveOptions

    selected = torch.as_tensor(mask, device=case.parameters.device)
    wall, disk, outlet = (case.surfaces[label] for label in (WALL, VALVE_DISK, OUTLET_DISK))
    surfaces = {WALL: torch.cat((wall, disk.flip(1), outlet))}
    position = case.initial_position
    reference_ml = float(cavity_volumes(position, surfaces, (WALL,))[0] * 1e6)
    original = case.parameters[:, 1:3].clone()
    options = LinearSolveOptions(
        termination="conditional",
        operator_backend="assembled",
        preconditioner="amg",
        vector_backend="fused_reduce",
    )
    rows = []
    try:
        for factor in factors:
            case.parameters[:, 1:3] = original
            case.parameters[selected, 1:3] = factor * original[selected]
            mech = Mechanics(
                case, linear_solve_options=options, linear_iterations=LINEAR_ITERATIONS
            )
            _, tangent, _ = mech.elements(position)
            rhs = -mech.pressure_force(position, {WALL: MMHG_TO_PA})
            solves = []

            def solve(residual, mech=mech, tangent=tangent, solves=solves):
                step = mech.linear_solve(tangent, residual)
                step = step[0] if isinstance(step, tuple) else step
                graph = getattr(mech, "_conditional_linear_graph", None)
                if graph is not None:
                    solves.append(
                        {
                            "iterations": int(graph.iterations),
                            "iteration_cap": int(graph.maximum_iterations),
                            "requested_tolerance": float(graph.requested_tolerance),
                        }
                    )
                return step

            displacement, history, measured = restart_solve(
                lambda x, mech=mech, tangent=tangent: mech.apply(tangent, x), solve, rhs
            )
            volumes = [
                float(
                    cavity_volumes(position + s * VOLUME_STEP * displacement, surfaces, (WALL,))[0]
                )
                for s in (1, -1)
            ]
            compliance = (volumes[0] - volumes[1]) * 1e6 / (2 * VOLUME_STEP)
            by_segment = None
            if segment_volumes is not None:
                moved = [position + s * VOLUME_STEP * displacement for s in (1, -1)]
                by_segment = (
                    (segment_volumes(moved[0]) - segment_volumes(moved[1])) / (2 * VOLUME_STEP)
                ).tolist()
            row = {
                "factor": factor,
                "measured": bool(measured),
                "compliance_ml_per_mmhg": compliance if measured else None,
                "compliance_at_last_iterate_ml_per_mmhg": compliance,
                "relative_residual_history": history,
                "restarts": len(history) - 1,
                "solves": solves,
                "maximum_motion_mm_per_mmhg": float(displacement.norm(dim=1).max() * 1e3),
                "selected_cells": int(selected.sum()),
                "reference_lumen_ml": reference_ml,
                **({} if by_segment is None else {"segment_compliance_ml_per_mmhg": by_segment}),
            }
            log({k: v for k, v in row.items() if k not in ("solves",)})
            rows.append(row)
    finally:
        case.parameters[:, 1:3] = original
    return rows


def choose_factor(rows, target):
    """Log-log interpolation between the nearest measured pair bracketing ``target``."""
    points = sorted((r["factor"], r["compliance_ml_per_mmhg"]) for r in rows if r["measured"])
    above = [p for p in points if p[1] > target]
    below = [p for p in points if p[1] < target]
    if not above or not below:
        raise ValueError("Target compliance is not bracketed by measured factors")
    (fa, ca), (fb, cb) = max(above), min(below)
    t = (math.log(target) - math.log(ca)) / (math.log(cb) - math.log(ca))
    return math.exp(math.log(fa) + t * math.log(fb / fa))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("case", type=Path, help="prepared mechanics case directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("--factors", default="1,2,4,8,12,16")
    parser.add_argument("--target-wall-compliance", type=float, default=None)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    from cardioforger.core.case import load_case

    case = load_case(args.case, device=args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    mask = select_wall_cells(case)
    np.save(args.output / "aortic-material-mask.npy", mask)
    rows = measure(case, mask, [float(f) for f in args.factors.split(",")])
    if args.target_wall_compliance is not None:
        factor = round(choose_factor(rows, args.target_wall_compliance), 2)
        rows += measure(case, mask, [factor])
    (args.output / "calibration.json").write_text(json.dumps(rows, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
