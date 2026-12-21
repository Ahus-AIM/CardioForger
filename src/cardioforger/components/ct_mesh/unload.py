"""Unloaded reference state of a CT-mesh candidate by backward displacement (experimental).

    X0[k+1] = X0[k] - (x(X0[k]) - X_CT)      (Anderson-accelerated, memory 5)

Robustness of the forward load: the solver's Newton iteration has no globalization and diverges
on some 0.02 s pseudo-time steps next to weak template nodes (e.g. the left-atrial vein cap 186).
Such a step is retried at the same ``dt`` with the solver's backtracking Newton (same equations
and acceptance) and only then integrated as smaller steps covering the same pseudo-time
(``Loader.advance``). A load that still cannot be applied in full (``partial``) never enters the
Anderson history (``BackwardIteration``).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from cardioforger.core.main_model import reference_data_directory

CHAMBERS = ("LV", "RA", "RV", "LA")
ACCEPT_RELATIVE = 1e-7  # solver acceptance of one mechanical step (Mechanics.step)
# pad contact of the launch (``first_beat.LAUNCH_OPTIONS``, ``coupled.py`` defaults)
CONTACT_FORCE_MODE = "balanced"
CONTACT_MINIMUM_COSINE = 0.1
CONTACT_ALPHA = 1e7


@dataclass
class UnloadResult:
    unloaded: np.ndarray  # (N, 3) m, stress-free state (of the best iteration if not converged)
    inflated: np.ndarray  # (N, 3) m, the CT geometry
    converged: bool
    history: list = field(default_factory=list)
    summary: dict = field(default_factory=dict)
    best: int = -1  # index in ``history`` of the state returned (the last one if it converged)


# --------------------------------------------------------------------------------------------
# reference of a cell set from an unloaded state (the local-F rule of core/case.py)
# --------------------------------------------------------------------------------------------


def relaxed_reference(x_ct, x0, cells, basis_ct):
    """Gradient, volume and fiber basis of the reference ``x0`` of cells that are given (with their
    bases) in the frame ``x_ct``: exactly the preload branch of ``prepare_case``."""
    old = (x_ct[cells[:, 1:]] - x_ct[cells[:, :1]]).transpose(0, 2, 1)
    new = (x0[cells[:, 1:]] - x0[cells[:, :1]]).transpose(0, 2, 1)
    deformation = new @ np.linalg.inv(old)
    local_f = basis_ct.transpose(0, 2, 1) @ deformation @ np.linalg.inv(basis_ct).transpose(0, 2, 1)
    moved = local_f @ basis_ct
    fiber = moved[:, :, 0]
    fiber /= np.linalg.norm(fiber, axis=1)[:, None]
    sheet = moved[:, :, 1]
    sheet /= np.linalg.norm(sheet, axis=1)[:, None]
    sheet -= (fiber * sheet).sum(1)[:, None] * fiber
    basis = np.stack((fiber, sheet, np.cross(fiber, sheet)), axis=-1)
    inverse = np.linalg.inv(new)
    gradient = np.concatenate((-inverse.sum(1)[:, None], inverse), axis=1)
    volume = np.abs(np.linalg.det(new)) / 6
    signed = np.linalg.det(new) / np.linalg.det(old)  # det F of CT -> unloaded
    return gradient, volume, basis, signed


# --------------------------------------------------------------------------------------------
# forward operator
# --------------------------------------------------------------------------------------------


def _mechanics(case):
    """``Mechanics`` with the production options of ``simulate`` (``EXECUTION_DEFAULTS``)."""
    from cardioforger.core.simulate_defaults import EXECUTION_DEFAULTS as D
    from cardioforger.mechanics.fem import Mechanics
    from cardioforger.mechanics.newmark_options import NewmarkOptions
    from cardioforger.solvers.linear_options import LinearSolveOptions
    from cardioforger.solvers.newton_options import NewtonSolveOptions

    mech = Mechanics(case, newton_iterations=12)
    mech.newmark_options = NewmarkOptions("damped")
    mech.linear_iterations = 240
    mech.use_cuda_graph = D["cuda-graphs"]
    mech.newton_solve_options = NewtonSolveOptions(
        initial_guess="predictor",
        globalization="none",
        force_only_residuals=D["force-only-residuals"],
        exit_when_converged=D["newton-exit-when-converged"],
    )
    mech.linear_solve_options = LinearSolveOptions(
        termination=D["linear-termination"],
        operator_backend=D["linear-operator"],
        vector_backend=D["mechanical-vector-backend"],
        preconditioner=D["preconditioner"],
        preconditioner_reuse=D["preconditioner-reuse"],
        inexact_newton=D["inexact-newton"],
        skip_converged_linear_solves=D["skip-converged-linear-solves"],
    )
    return mech


def _settings_contact_alpha(settings):
    from cardioforger.core.settings_tree import read_settings

    node = read_settings(settings).find("Plugins/ContactHandling")
    return float(node.findtext("Alpha", str(CONTACT_ALPHA))) if node is not None else CONTACT_ALPHA


class NormalSpring:
    """Bilateral normal Robin condition on the epicardial surface: the pericardium as two plates
    that slide on each other and do not part. A node of ``triangles`` carries the force
    ``k A (u . N) N`` of the residual (``u`` the displacement from ``reference``, ``N`` the unit
    vertex normal and ``A`` the vertex area, both of ``reference``), so it restrains the normal
    displacement in both directions and leaves the tangential motion free. The tangent is the
    constant ``k A N N^T``. ``k`` is a stiffness per area in Pa/m (0.2 kPa/mm = 2e5 Pa/m).
    Fixed nodes carry no force."""

    def __init__(self, triangles, reference, stiffness, fixed=None):
        import torch

        self.torch = torch
        tri = triangles if isinstance(triangles, torch.Tensor) else torch.as_tensor(triangles)
        ref = torch.as_tensor(reference, device=tri.device, dtype=torch.float64)
        corner = ref[tri]
        cross = torch.linalg.cross(corner[:, 1] - corner[:, 0], corner[:, 2] - corner[:, 0])
        flat = tri.reshape(-1)
        weighted = torch.zeros_like(ref).index_add_(
            0, flat, cross[:, None].expand(-1, 3, -1).reshape(-1, 3)
        )
        area = torch.zeros(len(ref), device=tri.device, dtype=torch.float64)
        area.index_add_(0, flat, (cross.norm(dim=1) / 6)[:, None].expand(-1, 3).reshape(-1))
        active = area > 0
        if fixed is not None:
            held = torch.as_tensor(fixed, device=tri.device).bool()
            active &= ~(held.any(1) if held.ndim == 2 else held)
        self.indices = torch.nonzero(active).flatten()
        normal = weighted[self.indices]
        self.normal = normal / normal.norm(dim=1, keepdim=True)
        self.area = area[self.indices]
        self.reference = ref[self.indices].clone()
        self.weight = float(stiffness) * self.area  # N/m per node along the normal
        self.fixed = fixed if fixed is None else torch.as_tensor(fixed, device=tri.device).bool()
        self.stiffness = float(stiffness)

    def force(self, nodes):
        torch = self.torch
        u = ((nodes[self.indices] - self.reference) * self.normal).sum(1)
        out = torch.zeros_like(nodes)
        out[self.indices] = (self.weight * u)[:, None] * self.normal
        return out

    def linearize(self, nodes):
        from cardioforger.mechanics.boundary_tangent import BoundaryTangent

        matrix = self.weight[:, None, None] * self.normal[:, :, None] * self.normal[:, None, :]
        return BoundaryTangent(
            self.indices[:, None].contiguous(), matrix.to(nodes.dtype).contiguous(), self.fixed
        )

    def jvp(self, nodes, direction):
        u = (direction[self.indices] * self.normal).sum(1)
        out = self.torch.zeros_like(direction)
        out[self.indices] = (self.weight * u)[:, None] * self.normal
        return out


class _Combined:
    """Sum of two boundary terms (pad contact and normal spring)."""

    def __init__(self, first, second):
        self.first, self.second = first, second

    def force(self, nodes):
        return self.first.force(nodes) + self.second.force(nodes)

    def linearize(self, nodes):
        from cardioforger.mechanics.boundary_tangent import SumBoundaryTangent

        return SumBoundaryTangent((self.first.linearize(nodes), self.second.linearize(nodes)))


class Loader:
    """Quasi-static loading of a case whose reference is ``x0``: cavity pressures and, when
    ``contact_nodes`` is given, the pad contact of the solver (``ContactBoundary`` with the pairs
    matched on ``contact_nodes``, the geometry the simulation starts from; its penalty is raised
    in proportion to the pressure). Without the pad the heart is only held by the vessel ends and
    the net pressure load moves it rigidly (millimetres), so there is no static equilibrium at
    the CT position."""

    # finite pseudo-time response: steps of DT = 0.02 s, 80 at the last level (the response the
    # study's accepted states are defined by). Without the pad the heart is not in static
    # equilibrium (the net pressure load drifts it, ~50 um per step at the end of the last level),
    # so the state after the last step is a snapshot of that drift and depends on the pseudo-time
    # elapsed. The solver's Newton iteration has no globalization: a 0.02 s step that diverges
    # (residual 1e70 in the second iteration, found next to the weak template nodes at the
    # left-atrial vein cap 186) is therefore not skipped or dropped but integrated as
    # 2, 4 or 8 steps of a smaller dt (larger mass/damping share keeps the tangent definite),
    # which covers the same pseudo-time. Acceptance of every step is unchanged; without a
    # rejected step the response is that of the plain 0.02 s steps.
    DT_LADDER = (0.02, 0.01, 0.005, 0.0025)  # DT_LADDER[0] is the step of the response
    MAX_SUBDIVISIONS = len(DT_LADDER) - 1
    FINAL_STEPS = 80

    def __init__(
        self,
        base_case,
        circulation,
        x0,
        gradient,
        volume,
        basis,
        start=None,
        contact_nodes=None,
        contact_alpha=CONTACT_ALPHA,
        final_steps=None,
        spring=None,
    ):
        import dataclasses

        import torch

        self.torch = torch
        self.final_steps = final_steps or self.FINAL_STEPS
        device = base_case.nodes.device
        t = lambda a: torch.as_tensor(np.ascontiguousarray(a), device=device)  # noqa: E731
        metadata = dict(base_case.metadata)
        metadata["loaded_unloaded_state"] = False
        self.case = dataclasses.replace(
            base_case,
            nodes=t(x0),
            gradient=t(gradient),
            volume=t(volume),
            basis=t(basis),
            initial_position=t(x0 if start is None else start),
            original_nodes=None,
            original_basis=None,
            original_gradient=None,
            original_volume=None,
            metadata=metadata,
        )
        self.mech = _mechanics(self.case)
        self.damping = self.mech.initial_state(settle=False).damping
        self.circulation = circulation
        self.base = circulation.initial_pressures_mmhg.clone()
        self.contact, self.contact_alpha = None, 0.0
        if contact_nodes is not None:
            from cardioforger.mechanics.boundary import (
                ContactBoundary,
                contact_master_surface,
            )

            self.contact = ContactBoundary(
                t(contact_nodes),
                contact_master_surface(self.case),
                self.case.surfaces[161],
                fixed=self.case.fixed,
                force_mode=CONTACT_FORCE_MODE,
                minimum_cosine=CONTACT_MINIMUM_COSINE,
            )
            self.contact_alpha = contact_alpha
        self.pericardial_space = None
        if base_case.metadata.get("pericardial_sac"):
            from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
            from cardioforger.coupling.pericardial_space import PericardialSpace

            if self.contact is not None or spring is not None:
                raise ValueError("Legacy pad or normal spring would duplicate the sealed sac load")
            self.pericardial_space = PericardialSpace(base_case)
            self.sliding_contact = self.pericardial_space.contact_boundary(base_case)
            self.sac_tolerances = AcceptanceTolerances(mechanical_relative=ACCEPT_RELATIVE)
        self.spring = spring
        self.boundary = (
            self.contact
            if spring is None
            else spring
            if self.contact is None
            else _Combined(self.contact, spring)
        )
        self.steps = 0
        self.rejected_steps = 0  # plain Newton steps that were not accepted
        self.globalized_steps = 0  # of those, retried with backtracking and then accepted
        self.deepest = 0  # deepest subdivision of a 0.02 s step that an accepted step needed

    def _step(self, position, fraction, dt, globalized=False):
        """One restarted pseudo-time step; ``globalized`` runs the same Newton iteration with the
        solver's feasibility/Armijo backtracking (``NewtonSolveOptions``: a change of the nonlinear
        search only, the Newmark residual and the acceptance are those of the plain step)."""
        import dataclasses

        from cardioforger.mechanics.fem import MechanicalState

        torch = self.torch
        zero = torch.zeros_like(position)
        state = MechanicalState(position, zero, zero, damping=self.damping)
        pressure = self.circulation.pressure_pa_by_surface(self.base * fraction)
        if self.contact is not None:
            self.contact.alpha = self.contact_alpha * fraction
            self.contact.update(position)
        plain = self.mech.newton_solve_options
        if globalized:
            self.mech.newton_solve_options = dataclasses.replace(
                plain, globalization="backtracking"
            )
        try:
            if self.pericardial_space is None:
                new, diagnostics = self.mech.advance(
                    state, dt, pressure, tension=None, boundary=self.boundary
                )
            else:
                from cardioforger.coupling.pericardial_space import (
                    PericardialStartupError,
                )

                try:
                    new, diagnostics, _ = self.pericardial_space.prepare_equilibrium(
                        self.mech,
                        state,
                        dt,
                        pressure,
                        None,
                        self.sliding_contact,
                        self.sac_tolerances,
                    )
                except PericardialStartupError:
                    self.steps += 1
                    return False, position, [float("inf"), float("nan")]

        finally:
            self.mech.newton_solve_options = plain
        values = diagnostics.cpu().tolist()
        self.steps += 1
        ok = bool(np.isfinite(values).all() and values[0] <= ACCEPT_RELATIVE and values[1] > 0)
        return ok, new.position, values

    def advance(self, position, fraction, level=0, floor=0):
        """Pseudo-time of ``DT_LADDER[level]`` at the pressure ``fraction``: ``(ok, position,
        deepest)``. It is one step, unless the level is below ``floor`` (a sibling already needed
        smaller steps) or the solver rejects the step: then it is covered by two halves, each
        subdivided in turn down to ``MAX_SUBDIVISIONS``, the second starting at the size the first
        needed. ``deepest`` is the deepest level used; ``ok`` is false when the smallest step is
        rejected (``position`` is then the input)."""
        if level >= floor:
            dt = self.DT_LADDER[level]
            ok, new, _ = self._step(position, fraction, dt)
            if ok:
                return True, new, level
            self.rejected_steps += 1
            ok, new, _ = self._step(position, fraction, dt, globalized=True)
            if ok:
                self.globalized_steps += 1
                return True, new, level
            if level == self.MAX_SUBDIVISIONS:
                return False, position, level
            floor = level + 1
        ok, middle, used = self.advance(position, fraction, level + 1, floor)
        if not ok:
            return False, position, used
        ok, new, used_after = self.advance(middle, fraction, level + 1, max(floor, used))
        return (True, new, max(used, used_after)) if ok else (False, position, used_after)

    def settle(self, position, fraction, max_steps=6, tolerance_m=2e-8):
        """Relax one load level with restarted pseudo-time steps of 0.02 s; ``(ok, converged,
        position)``: ``ok`` is false when a step cannot be accepted at any subdivision,
        ``converged`` that the last step moved the nodes by less than ``tolerance_m``."""
        torch = self.torch
        for _ in range(max_steps):
            ok, new, level = self.advance(position, fraction)
            if not ok:
                return False, False, position
            self.deepest = max(self.deepest, level)
            move = torch.linalg.vector_norm(new - position, dim=1).max().item()
            position = new
            if move < tolerance_m:
                return True, True, position
        return True, False, position

    def load(self, fraction_end=1.0, partial=False, require_settled=False):
        """Adaptive load continuation 0 -> ``fraction_end``; returns the static equilibrium.
        Intermediate levels get two steps (an elastic equilibrium does not depend on the path); the
        last level is relaxed until no node moves by more than 0.1 um in a step. With ``partial``
        a load that stalls (no accepted step) or does not settle returns the last state and sets
        ``complete`` false and ``reached`` to the load fraction, instead of raising: an early,
        strongly inflated reference still gives a usable inward update, and only complete,
        settled loads count as converged."""
        self.complete, self.reached, self.stages = True, 0.0, 0
        position = self.case.initial_position.clone()
        fraction, increment = 0.0, 0.05
        while fraction < fraction_end - 1e-12:
            target = min(fraction_end, fraction + increment)
            ok, _, new = self.settle(position, target, max_steps=2, tolerance_m=0.0)
            if ok:
                position, fraction = new, target
                increment = min(increment * 1.3, 0.1)
                self.stages += 1
            else:
                increment /= 2
                if increment < 5e-4:
                    if not partial:
                        raise RuntimeError(f"loading failed at pressure fraction {fraction:.4f}")
                    self.complete = False
                    return position
            self.reached = fraction
        ok, settled, position = self.settle(
            position, fraction_end, max_steps=self.final_steps, tolerance_m=1e-7
        )
        self.settled = settled
        if not (ok and (settled or not require_settled)):
            if not partial:
                raise RuntimeError("final settle did not converge")
            self.complete = False
        return position


def _cavity_volumes_ml(position, surfaces):
    from cardioforger.mechanics.boundary import cavity_volumes

    return dict(zip(CHAMBERS, (cavity_volumes(position, surfaces) * 1e6).tolist(), strict=True))


def _mean_ratio(position, cells):
    import torch

    x = position[cells]
    a, b, c = x[:, 1] - x[:, 0], x[:, 2] - x[:, 0], x[:, 3] - x[:, 0]
    volume = (torch.linalg.cross(a, b) * c).sum(1) / 6
    edges = torch.stack(
        [x[:, i] - x[:, j] for i, j in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 1
    )
    return 12 * (3 * volume.abs()) ** (2 / 3) / (edges**2).sum((1, 2))


def _error_statistics(x_loaded, x_ct, heart_nodes):
    d = np.linalg.norm(x_loaded - x_ct, axis=1)[heart_nodes] * 1e3
    return {
        "max_mm": float(d.max()),
        "p99_mm": float(np.percentile(d, 99)),
        "p90_mm": float(np.percentile(d, 90)),
        "mean_mm": float(d.mean()),
    }


class AndersonMixer:
    """Anderson acceleration (type II, memory ``depth``) of the fixed point ``x -> x - r(x)``.

    ``r`` is the loaded-minus-CT displacement. A plain or Aitken-relaxed iteration has one scalar
    factor; where the forward map is much softer than the identity on some nodes (a thin LV wall
    moves by more than the change of its reference) that factor cannot be right for every node
    and the iteration 2-cycles there (third-pass case 1: 0.16 mm on ~44 LV nodes with the Aitken
    factor at its floor). The least-squares combination of the last ``depth`` differences fits
    several such directions at once. A per-node secant gain was tried and is slower. The forward
    map is deterministic (repeats agree to 1e-8 mm), so the iteration is."""

    def __init__(self, depth=5, ridge=1e-12, relaxation=1.0):
        self.depth, self.ridge, self.relaxation = depth, ridge, relaxation
        self.x, self.r = [], []

    def step(self, x, r):
        """``x``, ``r``: flat reference and residual of the free nodes; returns the next ``x``."""
        self.x.append(x.copy())
        self.r.append(r.copy())
        del self.x[: -(self.depth + 1)], self.r[: -(self.depth + 1)]
        new = x - self.relaxation * r
        if len(self.x) > 1:
            dx = np.stack([b - a for a, b in zip(self.x[:-1], self.x[1:], strict=True)], axis=1)
            dr = np.stack([b - a for a, b in zip(self.r[:-1], self.r[1:], strict=True)], axis=1)
            gram = dr.T @ dr
            gram += self.ridge * np.trace(gram) * np.eye(len(gram))
            gamma = np.linalg.solve(gram, dr.T @ r)
            new = new - (dx - self.relaxation * dr) @ gamma
        return new


class BackwardIteration:
    """Reference update of the backward displacement iteration: the Anderson mixer with two
    safeguards, one for evaluations whose forward load could not be applied in full and one for a
    residual that grows.

    A complete evaluation ``(x, r)`` enters the mixer history. A partial one (the load stalled at
    some fraction, the nodes are those of a lower pressure) is not a residual of the fixed point
    and never enters the history: the next trial is instead the plain update ``x - r`` of the last
    complete evaluation, then ``x - r/2``, ``x - r/4`` ... of it while the loads keep stalling;
    before any complete evaluation the failed trial is halved towards the start. The history of
    the complete evaluations is kept, so the mixer resumes from it.

    The residual norm of the best complete evaluation is remembered (``best``). An evaluation whose
    norm is not below ``restart_ratio`` times the best (``restart_ratio`` 1 restarts on any
    evaluation that is no improvement) discards the Anderson history, which the extrapolation of a
    non-smooth map has poisoned, and restarts at the best point with a damped plain step
    ``x_best - c r_best``, ``c = 1/2, 1/4, ...`` for consecutive restarts without a new best (down
    to ``min_damping``). An improvement resets the damping; the mixer then starts again from the
    best point. ``restarts`` counts them."""

    def __init__(self, x_start, depth=5, restart_ratio=None, min_damping=1 / 32, relaxation=1.0):
        self.depth, self.restart_ratio, self.min_damping = depth, restart_ratio, min_damping
        self.relaxation = relaxation
        self.mixer = AndersonMixer(depth, relaxation=relaxation)
        self.start = np.array(x_start, dtype=float)
        self.last = None  # (x, r) of the last complete evaluation
        self.best = None  # (norm, x, r) of the complete evaluation of smallest residual norm
        self.failures = 0  # consecutive partial evaluations
        self.partial_total = 0
        self.restarts = 0
        self.stalled = 0  # consecutive restarts without a new best

    def step(self, x, r, complete):
        """Next reference after the evaluation ``(x, r)`` (flat free-node vectors)."""
        if complete:
            self.last, self.failures = (x.copy(), r.copy()), 0
            norm = float(np.linalg.norm(r))
            if self.best is None or norm < self.best[0]:
                self.best, self.stalled = (norm, x.copy(), r.copy()), 0
            elif self.restart_ratio is not None and norm >= self.restart_ratio * self.best[0]:
                self.restarts += 1
                self.stalled += 1
                _, x_best, r_best = self.best
                self.mixer = AndersonMixer(self.depth, relaxation=self.relaxation)
                self.mixer.step(x_best, r_best)  # the history restarts at the best point
                damping = max(0.5**self.stalled, self.min_damping)
                self.last = (x_best.copy(), r_best.copy())
                return x_best - damping * r_best
            return self.mixer.step(x, r)
        self.failures += 1
        self.partial_total += 1
        if self.last is None:
            return x + 0.5 * (self.start - x)
        x_last, r_last = self.last
        factor = 0.5 ** (self.failures - 1)
        if self.failures == 1 and np.allclose(x, x_last - r_last, rtol=0, atol=1e-12):
            factor = 0.5  # the failed trial was the plain update itself
        return x_last - factor * r_last


# --------------------------------------------------------------------------------------------
# the function
# --------------------------------------------------------------------------------------------


def unload(
    case_dir,
    settings,
    *,
    pressure_scale=1.0,
    max_iterations=60,
    tolerance_p99_mm=0.1,
    tolerance_max_mm=0.5,
    anderson_depth=5,
    contact=False,
    device="cuda:0",
    log=print,
    observer=None,
    restart_ratio=None,
    final_steps=None,
    pressure_ramp=(),
    ramp_tolerance_p99_mm=0.05,
    ramp_tolerance_max_mm=0.25,
    spring_stiffness=None,
    spring_reference="ct",
    spring_surface=160,
    relaxation=1.0,
):
    """Unloaded state of the prepared case ``case_dir`` (``LoadUnloadedState`` false: its ``nodes``
    are the CT geometry) under ``pressure_scale`` times the initial pressures of ``settings``.
    ``restart_ratio`` switches on the residual-increase restart of ``BackwardIteration``;
    ``final_steps`` is the number of pseudo-time steps of the last load level (default 80).
    ``pressure_ramp`` (fractions of ``pressure_scale``, increasing) is a continuation in the load:
    the fixed point is first found for each smaller pressure (the reference that the reduced load
    returns onto the CT geometry), to the looser ``ramp_tolerance_*``, and each stage starts from
    the previous reference; the last stage has the full load and the tolerances of the call.

    ``spring_stiffness`` (Pa/m; 0.2 kPa/mm = 2e5) adds a ``NormalSpring`` on the surface
    ``spring_surface`` (160, the epicardial faces of the myocardium) to the forward load, with
    zero force at ``spring_reference``: ``"ct"`` the imaged shape (the unloaded state is then the
    one whose loaded state is exactly the CT shape with no pericardial traction) or ``"unloaded"``
    the reference of the current iterate. ``relaxation`` scales the plain step of the iteration
    (``x - relaxation r``; a forward map of gain below one, as with the spring, needs more).

    Returns ``UnloadResult``: ``unloaded`` (the stress-free node positions, pad and fixed nodes
    unchanged), the per-iteration history and a summary. Needs CUDA (the solver's own kernels)."""
    import torch

    from cardioforger.core.case import load_case
    from cardioforger.coupling.circulation import WholeHeartCirculation

    # the solver's CUDA kernels work on the current device: select it before any tensor exists
    torch.cuda.set_device(torch.device(device))
    started = time.perf_counter()
    case_dir = Path(case_dir)
    base = load_case(case_dir, device)
    with np.load(case_dir / "case.npz") as data:
        x_ct = data["nodes"].astype(np.float64)
        cells = data["cells"].astype(np.int64)
        basis_ct = data["basis"].astype(np.float64)
        labels = data["parameters"][:, 10].round().astype(int)
        fixed = data["fixed"].any(axis=1)
    if base.metadata.get("loaded_unloaded_state"):
        raise ValueError("the case already carries an unloaded state (LoadUnloadedState true)")
    circulation = WholeHeartCirculation(settings, device=device)
    full_pressures = circulation.initial_pressures_mmhg * pressure_scale
    circulation.initial_pressures_mmhg = full_pressures
    stage_scales = [float(f) for f in pressure_ramp] + [1.0]
    stage = 0
    pad_nodes = np.zeros(len(x_ct), bool)
    pad_nodes[cells[np.isin(labels, (60, 61))].ravel()] = True
    heart_nodes = ~pad_nodes & ~fixed
    alpha = _settings_contact_alpha(settings)
    ct_volumes = _cavity_volumes_ml(torch.as_tensor(x_ct, device=device), base.surfaces)
    x0 = x_ct.copy()
    history, omega = [], 1.0
    iteration_rule = BackwardIteration(
        x_ct[heart_nodes].ravel(),
        anderson_depth,
        restart_ratio=restart_ratio,
        relaxation=relaxation,
    )
    best_x0, best_index, best_score = x0.copy(), -1, np.inf
    converged = False
    for iteration in range(max_iterations):
        gradient, volume, basis, signed = relaxed_reference(x_ct, x0, cells, basis_ct)
        if signed.min() <= 0:
            raise RuntimeError(f"iteration {iteration}: unloaded mesh has inverted cells")
        circulation.initial_pressures_mmhg = full_pressures * stage_scales[stage]
        spring = None
        if spring_stiffness:
            spring = NormalSpring(
                base.surfaces[spring_surface],
                x_ct if spring_reference == "ct" else x0,
                spring_stiffness,
                base.fixed,
            )
        loader = Loader(
            base,
            circulation,
            x0,
            gradient,
            volume,
            basis,
            contact_nodes=x_ct if contact else None,
            contact_alpha=alpha,
            final_steps=final_steps,
            spring=spring,
        )
        begun = time.perf_counter()
        loaded = loader.load(partial=True).cpu().numpy()
        error = loaded - x_ct
        stats = _error_statistics(loaded, x_ct, heart_nodes)
        row = {
            "iteration": iteration,
            **stats,
            "omega": omega,
            "pressure_fraction": stage_scales[stage],
            "unloaded_volumes_ml": _cavity_volumes_ml(
                torch.as_tensor(x0, device=device), base.surfaces
            ),
            "min_det_F_ct_to_unloaded": float(signed.min()),
            "load_complete": loader.complete,
            "load_settled": bool(getattr(loader, "settled", False)),
            "load_reached_fraction": loader.reached,
            "load_stages": loader.stages,
            "pseudo_time_steps": loader.steps,
            "rejected_steps": loader.rejected_steps,
            "globalized_steps": loader.globalized_steps,
            "smallest_dt": loader.DT_LADDER[loader.deepest],
            "seconds": time.perf_counter() - begun,
        }
        history.append(row)
        if observer is not None:
            observer(iteration, x0, loaded, error, row)
        log(
            f"unload {iteration}: max {stats['max_mm']:.3f} p99 {stats['p99_mm']:.3f} mean "
            f"{stats['mean_mm']:.3f} mm, omega {omega:.2f}, "
            f"LV0 {row['unloaded_volumes_ml']['LV']:.1f} ml, {row['seconds']:.0f} s"
            + ("" if row["load_complete"] else f" PARTIAL load {row['load_reached_fraction']:.3f}")
        )
        loader_complete = loader.complete
        del loader
        last_stage = stage == len(stage_scales) - 1
        score = max(stats["p99_mm"] / tolerance_p99_mm, stats["max_mm"] / tolerance_max_mm)
        if last_stage and loader_complete and score < best_score:
            best_x0, best_index, best_score = x0.copy(), iteration, score
        if loader_complete and last_stage:
            if stats["p99_mm"] <= tolerance_p99_mm and stats["max_mm"] <= tolerance_max_mm:
                converged = True
                break
        elif (
            loader_complete
            and stats["p99_mm"] <= ramp_tolerance_p99_mm
            and stats["max_mm"] <= ramp_tolerance_max_mm
        ):
            stage += 1  # the next pressure level starts from this reference
            iteration_rule = BackwardIteration(
                x_ct[heart_nodes].ravel(),
                anderson_depth,
                restart_ratio=restart_ratio,
                relaxation=relaxation,
            )
            continue
        # the next reference of the heart nodes (Anderson step, or the fallback after a partial
        # load); the step is shortened until the mesh stays valid
        mixed = iteration_rule.step(
            x0[heart_nodes].ravel(), error[heart_nodes].ravel(), loader_complete
        )
        step = (mixed - x0[heart_nodes].ravel()).reshape(-1, 3)
        omega = 1.0
        while True:
            candidate = x0.copy()
            candidate[heart_nodes] += omega * step
            if relaxed_reference(x_ct, candidate, cells, basis_ct)[3].min() > 0:
                break
            omega *= 0.5
        x0 = candidate
    circulation.initial_pressures_mmhg = full_pressures
    if converged:
        best_index = len(history) - 1
    elif best_index >= 0:
        x0 = best_x0  # the best complete evaluation, not the last (possibly worse) iterate
    gradient, volume, basis, signed = relaxed_reference(x_ct, x0, cells, basis_ct)
    quality = _mean_ratio(torch.as_tensor(x0, device=device), base.cells)
    quality_ct = _mean_ratio(torch.as_tensor(x_ct, device=device), base.cells)
    volume_ct = (
        np.abs(np.linalg.det((x_ct[cells[:, 1:]] - x_ct[cells[:, :1]]).transpose(0, 2, 1))) / 6
    )
    summary = {
        "converged": converged,
        "iterations": len(history),
        "best_iteration": best_index,
        "pressure_ramp": [float(f) for f in pressure_ramp],
        "spring_stiffness_pa_per_m": spring_stiffness,
        "spring_reference": spring_reference if spring_stiffness else None,
        "restarts": iteration_rule.restarts,
        "partial_loads": sum(not row["load_complete"] for row in history),
        "rejected_solver_steps": sum(row["rejected_steps"] for row in history),
        "pressure_scale": pressure_scale,
        "initial_pressures_mmhg": full_pressures.cpu().tolist(),
        "tolerance_p99_mm": tolerance_p99_mm,
        "tolerance_max_mm": tolerance_max_mm,
        "ct_volumes_ml": ct_volumes,
        "unloaded_volumes_ml": _cavity_volumes_ml(
            torch.as_tensor(x0, device=device), base.surfaces
        ),
        "min_det_F_ct_to_unloaded": float(signed.min()),
        "min_mean_ratio_unloaded": float(quality.min()),
        "min_mean_ratio_ct": float(quality_ct.min()),
        "cell_volume_ratio_unloaded_over_ct_by_label": {
            str(label): float(volume[labels == label].sum() / volume_ct[labels == label].sum())
            for label in np.unique(labels)
        },
        "node_displacement_ct_minus_unloaded_mm": {
            "mean": float(np.linalg.norm(x_ct - x0, axis=1)[heart_nodes].mean() * 1e3),
            "p99": float(np.percentile(np.linalg.norm(x_ct - x0, axis=1)[heart_nodes] * 1e3, 99)),
            "max": float((np.linalg.norm(x_ct - x0, axis=1)[heart_nodes] * 1e3).max()),
        },
        "pad_nodes_moved_mm_max": float(np.linalg.norm(x_ct - x0, axis=1)[pad_nodes].max() * 1e3),
        "seconds": time.perf_counter() - started,
    }
    summary["wall_thickness_proxy"] = _thickness_proxy(x_ct, x0, cells, labels, case_dir)
    return UnloadResult(
        unloaded=x0,
        inflated=x_ct,
        converged=converged,
        history=history,
        summary=summary,
        best=best_index,
    )


def _thickness_proxy(x_ct, x0, cells, labels, case_dir):
    """Wall volume over the cavity surface area (chamber wall thickness proxy) CT and unloaded."""
    out = {}
    with np.load(Path(case_dir) / "case.npz") as data:
        triangles, ids = data["triangles"], data["surface_ids"]

    def volume(x, which):
        e = (x[cells[which][:, 1:]] - x[cells[which][:, :1]]).transpose(0, 2, 1)
        return np.abs(np.linalg.det(e)).sum() / 6

    def area(x, surface):
        t = x[triangles[ids == surface]]
        return np.linalg.norm(np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]), axis=1).sum() / 2

    for name, label, surface in (("LV", (30, 31), 131), ("RA", (32,), 132), ("LA", (33,), 133)):
        which = np.isin(labels, label)
        t_ct = volume(x_ct, which) / area(x_ct, surface)
        t_0 = volume(x0, which) / area(x0, surface)
        out[name] = {"ct_mm": t_ct * 1e3, "unloaded_mm": t_0 * 1e3, "ratio": t_0 / t_ct}
    return out


# --------------------------------------------------------------------------------------------
# export and CLI
# --------------------------------------------------------------------------------------------


def write_unloaded_case(case_dir, result, output, settings_template):
    """Export the CT mesh with the two state files (``LoadUnloadedState`` true) and run
    ``prepare_case``; returns ``{"export": dir, "case": dir}``. ``output`` must not exist."""
    from cardioforger.components.ct_mesh.contract import CandidateMesh
    from cardioforger.components.ct_mesh.export import export_candidate, prepare_exported

    mesh = CandidateMesh.from_case(Path(case_dir) / "case.npz")
    mesh.unloaded, mesh.inflated = result.unloaded, result.inflated
    output = Path(output)
    export_candidate(mesh, output / "export", settings_template, check=False)
    prepare_exported(output / "export", output / "case")
    return {"export": output / "export", "case": output / "case"}


def _json(path, document):
    Path(path).write_text(json.dumps(document, indent=1, default=str) + "\n")


def _fresh(name):
    from cardioforger.core.artifacts import artifact_root

    directory = Path(artifact_root()) / "cardiac/ct-mesh-cohort/unload" / name
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def run(args):
    case_dir = Path(args.case_dir).resolve()
    out = _fresh(args.name)
    settings = case_dir / "export/settings/ultrasound_IV.xml"
    lines = open(out / "run.log", "w")  # noqa: SIM115

    def log(message):
        print(message, flush=True)
        lines.write(message + "\n")
        lines.flush()

    result = unload(
        case_dir / "case",
        settings,
        pressure_scale=args.pressure_scale,
        max_iterations=args.max_iterations,
        tolerance_p99_mm=args.tolerance_p99,
        tolerance_max_mm=args.tolerance_max,
        anderson_depth=args.anderson_depth,
        contact=args.contact,
        device=args.device,
        log=log,
    )
    document = {
        "case_dir": str(case_dir),
        "settings": str(settings),
        "summary": result.summary,
        "history": result.history,
    }
    if args.export:
        paths = write_unloaded_case(case_dir / "case", result, out / "states", settings)
        document["exported"] = {k: str(v) for k, v in paths.items()}
    np.save(out / "unloaded-nodes-m.npy", result.unloaded)
    _json(out / "unload.json", document)
    log(json.dumps(result.summary, indent=1, default=str))
    return 0 if result.converged else 1


def reference(args):
    """The forward operator on root12: load its unloaded state with the initial pressures and
    compare with its inflated state (root12's own consistency)."""
    import torch

    from cardioforger.core.case import load_case
    from cardioforger.coupling.circulation import WholeHeartCirculation

    data = reference_data_directory()
    out = _fresh(args.name)
    case_dir = data / "prepared/mechanics"
    settings = data / "source/JPhys/settings/ultrasound_IV.xml"
    base = load_case(case_dir, args.device)
    with np.load(case_dir / "case.npz") as z:
        x0 = z["nodes"].astype(np.float64)
        x_inflated = z["initial_position"].astype(np.float64)
        gradient, volume, basis = z["gradient"], z["volume"], z["basis"]
        cells = z["cells"]
        labels = z["parameters"][:, 10].round().astype(int)
        fixed = z["fixed"].any(axis=1)
    pad = np.zeros(len(x0), bool)
    pad[cells[np.isin(labels, (60, 61))].ravel()] = True
    heart = ~pad & ~fixed
    circulation = WholeHeartCirculation(settings, device=args.device)
    results = {
        "inflated_volumes_ml": _cavity_volumes_ml(
            torch.as_tensor(x_inflated, device=args.device), base.surfaces
        ),
        "unloaded_volumes_ml": _cavity_volumes_ml(
            torch.as_tensor(x0, device=args.device), base.surfaces
        ),
    }
    for scale in args.scales:
        circulation.initial_pressures_mmhg = (
            WholeHeartCirculation(settings, device=args.device).initial_pressures_mmhg * scale
        )
        loader = Loader(
            base,
            circulation,
            x0,
            gradient,
            volume,
            basis,
            start=x_inflated,
            contact_nodes=x_inflated if args.contact else None,
            contact_alpha=_settings_contact_alpha(settings),
        )
        ok, settled, loaded = loader.settle(
            loader.case.initial_position.clone(), 1.0, max_steps=80, tolerance_m=1e-7
        )
        loaded = loaded.cpu().numpy()
        results[f"pressure x{scale}"] = {
            "step_accepted": ok,
            "settled": settled,
            **_error_statistics(loaded, x_inflated, heart),
            "volumes_ml": _cavity_volumes_ml(
                torch.as_tensor(loaded, device=args.device), base.surfaces
            ),
            "pseudo_time_steps": loader.steps,
            "rejected_steps": loader.rejected_steps,
            "globalized_steps": loader.globalized_steps,
            "smallest_dt": loader.DT_LADDER[loader.deepest],
        }
        print(scale, results[f"pressure x{scale}"], flush=True)
        del loader
    _json(out / "root12-consistency.json", results)
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)
    r = commands.add_parser("run")
    r.add_argument("case_dir", type=Path, help="pipeline case directory (contains case/, export/)")
    r.add_argument("--name", required=True)
    r.add_argument("--pressure-scale", type=float, default=1.0)
    r.add_argument("--max-iterations", type=int, default=60)
    r.add_argument("--tolerance-p99", type=float, default=0.1, help="mm")
    r.add_argument("--tolerance-max", type=float, default=0.5, help="mm")
    r.add_argument("--anderson-depth", type=int, default=5)
    r.add_argument("--contact", action="store_true", help="forward operator with the pad (slow)")
    r.add_argument("--export", action="store_true")
    r.add_argument("--device", default="cuda:0")
    f = commands.add_parser("reference")
    f.add_argument("--name", required=True)
    f.add_argument("--scales", type=float, nargs="+", default=[1.0])
    f.add_argument("--contact", action="store_true", help="with the pad contact")
    f.add_argument("--device", default="cuda:0")
    args = parser.parse_args(argv)
    return run(args) if args.command == "run" else reference(args)


if __name__ == "__main__":
    raise SystemExit(main())
