"""GPU Godunov monodomain solver using the actual Karlsruhe FE operators."""

import hashlib
import json
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from cardioforger.core.numerical_policy import (
    numerical_value,
    with_actual_numerical_values,
)
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.electrical.electrical_timestep import (
    CLOCK_POLICY,
    electrical_clock_time,
)
from cardioforger.electrical.ep_prepare import CELL_MODELS, DUMMY_MATERIALS
from cardioforger.electrical.ghk import validate_ghk_mode, with_ghk_metadata
from cardioforger.electrical.ionic import (
    CellData,
    IonicPopulation,
    supported_ionic_timestep,
)
from cardioforger.electrical.ischaemia import PreparedIschaemia


def source_stimulus_active(time_seconds, period, duration, offset):
    """Match SetConditionStatus, including its inclusive right endpoint."""
    cycles = int((time_seconds - offset) / period)
    phase = time_seconds - cycles * period - offset
    return 0 <= phase <= duration and time_seconds >= offset


class Electrophysiology:
    """Reaction then Crank-Nicolson diffusion, matching the JPhys IV case.

    PCG uses GPU scalar reductions and a fixed iteration budget. Converged
    iterates are frozen on device; no convergence scalar crosses to the host
    inside an iteration. ``relative_residual`` permits explicit acceptance
    checks after a step. Optional ``diffusion_solver="conditional"`` skips
    converged iterations using a device conditional graph. Diffusion remains
    on the reference geometry.

    With ``ionic_execution="selective_fp32"`` the ionic kernels read their inputs and
    write the reaction voltage at the population node indices (one persistent reaction
    buffer, no gather/scatter). OHara FP64 gate rows and the calcium views are then
    current at ``advance`` interval ends (after every ``step`` called outside
    ``advance``). With the audited FP32 diffusion as well, unstimulated native updates
    replay one CUDA graph (:mod:`ep_substep_graph`) whenever its configuration is
    supported; stimulated updates run eagerly.
    """

    @classmethod
    def from_prepared(cls, path, device="cuda:0", cg_iterations=32, rtol=1e-10, **options):
        return cls(path, device, cg_iterations, rtol, **options)

    def __init__(
        self,
        path,
        device="cuda:0",
        cg_iterations=32,
        rtol=1e-10,
        *,
        dt_seconds=None,
        cell_fixtures=None,
        clock_mode="upstream",
        time_origin_seconds=0.0,
        sr_release_mode="conservative",
        diffusion_solver="fixed",
        diffusion_refresh="every_solve",
        purkinje_solver="fixed",
        ghk_mode="upstream",
        ionic_execution="generic",
        input_execution="reference",
        resting_skip=None,
        purkinje_iterations=None,
        numerical_policy=None,
    ):
        if input_execution not in ("reference", "interval_cached"):
            raise ValueError("Electrical input_execution must be reference or interval_cached")
        self.input_execution = input_execution
        self._interval_inputs = None
        if diffusion_refresh not in ("every_solve", "operator_revision"):
            raise ValueError("Diffusion refresh must be every_solve or operator_revision")
        self.diffusion_refresh = diffusion_refresh
        validate_ghk_mode(ghk_mode)
        if ghk_mode != "upstream" or sr_release_mode != "conservative":
            raise ValueError(
                "Only the current pinned GHK and SR release implementations are supported"
            )
        import cupy as cp
        from cupyx.scipy import sparse as cusparse

        self.root = Path(path)
        self.metadata = with_ghk_metadata(
            json.loads((self.root / "manifest.json").read_text()), ghk_mode
        )
        self.ghk_mode = ghk_mode
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The electrophysiology port requires a CUDA device")
        if self.device.index is None:
            self.device = torch.device("cuda", torch.cuda.current_device())
        self.cp = cp
        self.dt_seconds = supported_ionic_timestep(
            self.metadata["dt_seconds"] if dt_seconds is None else dt_seconds
        )
        if clock_mode not in ("upstream", "endpoint"):
            raise ValueError("Electrical clock_mode must be upstream or endpoint")
        self.clock_mode = clock_mode
        self.time_origin_seconds = float(time_origin_seconds)
        if not np.isfinite(self.time_origin_seconds) or self.time_origin_seconds < 0:
            raise ValueError("Electrical clock origin must be finite and nonnegative")
        fixtures = self.root if cell_fixtures is None else Path(cell_fixtures)
        experimental = (
            dt_seconds is not None
            or cell_fixtures is not None
            or clock_mode != "upstream"
            or time_origin_seconds != 0
        )
        if experimental:
            self.metadata = {
                **self.metadata,
                "prepared_dt_seconds": self.metadata["dt_seconds"],
                "dt_seconds": self.dt_seconds,
                "experimental_time_integration": {
                    "clock_mode": clock_mode,
                    "time_origin_seconds": self.time_origin_seconds,
                    "tables": "pinned C++ InitTable at the configured dt, without rescaling",
                    **({"clock_arithmetic": CLOCK_POLICY} if clock_mode == "endpoint" else {}),
                },
                "cell_fixtures": {
                    f"{name}.bin": hashlib.sha256(
                        (fixtures / f"{name}.bin").read_bytes()
                    ).hexdigest()
                    for name, _ in sorted(set(CELL_MODELS.values()))
                },
            }
        self.sr_release_mode = "conservative"
        from cardioforger.electrical.sr_release import SR_RELEASE_POLICY

        self.metadata = {
            **self.metadata,
            "sr_release_mode": "conservative",
            "sr_release_policy": SR_RELEASE_POLICY,
        }
        self.numerical_policy = numerical_policy
        self.cg_iterations = int(cg_iterations)
        self.rtol = float(numerical_value(self, "electrical", "relative", rtol))
        if self.cg_iterations < 1 or not 0 < self.rtol < 1:
            raise ValueError("PCG requires positive iterations and 0<rtol<1")
        self.numerical_policy_snapshot = with_actual_numerical_values(
            self, "electrical", {"iterations": self.cg_iterations, "relative": self.rtol}
        )
        if diffusion_solver not in (
            "fixed",
            "conditional",
            "conditional_fused",
            "conditional_fused_scalar",
            "conditional_fused_scalar_extrapolated",
            "conditional_fp32_audited",
        ):
            raise ValueError(
                "Diffusion solver must be fixed, conditional, conditional_fused, "
                "conditional_fused_scalar, conditional_fused_scalar_extrapolated "
                "or conditional_fp32_audited"
            )
        self.diffusion_solver = diffusion_solver
        self._conditional_diffusion = None
        mass = sparse.load_npz(self.root / "mass.npz")
        stiffness = sparse.load_npz(self.root / "stiffness.npz")
        scale = (
            self.metadata["surface_to_volume"]
            * self.metadata["membrane_capacitance"]
            / self.dt_seconds
        )
        theta = self.metadata["theta"]
        left = (scale * mass + theta * stiffness).tocsr()
        right = (scale * mass - (1 - theta) * stiffness).tocsr()
        diagonal = left.diagonal()
        if not np.isfinite(diagonal).all() or (diagonal <= 0).any():
            raise ValueError("Monodomain operator must have a positive diagonal")
        self.count = mass.shape[0]
        if not (
            np.array_equal(left.indptr, mass.indptr) and np.array_equal(left.indices, mass.indices)
        ):
            raise ValueError("Mass/stiffness CSR topology mismatch")
        self.mass_values = torch.as_tensor(mass.data, device=self.device)
        self.operator_scale = scale
        self.theta = theta
        row_ids = np.repeat(np.arange(self.count, dtype=np.int32), np.diff(left.indptr))
        diagonal_slots = np.flatnonzero(left.indices == row_ids)
        if len(diagonal_slots) != self.count:
            raise ValueError("Each operator row must contain one diagonal entry")
        self.diagonal_slots = torch.as_tensor(diagonal_slots, device=self.device)
        with self._stream():
            self.left = cusparse.csr_matrix(left)
            self.right = cusparse.csr_matrix(right)
        self.inverse_diagonal = torch.as_tensor(1 / diagonal, device=self.device)
        self.operator_revision = 0
        ids = np.load(self.root / "material.npy")
        self.material_ids = torch.as_tensor(ids, device=self.device)
        unknown = set(ids.tolist()) - set(CELL_MODELS) - DUMMY_MATERIALS
        if unknown:
            raise ValueError(f"Unsupported material IDs {unknown}")
        self.points = torch.as_tensor(
            np.load(self.root / "points.npy"), dtype=torch.float64, device=self.device
        )
        if ionic_execution == "selective_fp32" and resting_skip is not None:
            raise ValueError(
                "Resting skip cannot be combined with the selective_fp32 ionic kernels"
            )
        self.voltage = torch.full((self.count,), -0.085, dtype=torch.float64, device=self.device)
        self.stretch = torch.ones_like(self.voltage)
        self.stimulation = torch.zeros_like(self.voltage)
        self.populations = []
        self.ischaemia = PreparedIschaemia.load(self.root)
        for name, model in sorted(set(CELL_MODELS.values())):
            matching = [k for k, value in CELL_MODELS.items() if value == (name, model)]
            indices = np.flatnonzero(np.isin(ids, matching))
            if not len(indices):
                continue
            data = CellData.load(fixtures / f"{name}.bin", model)
            groups = (
                [(data, indices)]
                if self.ischaemia is None
                else self.ischaemia.split(data, name, indices)
            )
            for cell_data, cell_indices in groups:
                index = torch.as_tensor(cell_indices, device=self.device)
                population = IonicPopulation(
                    cell_data,
                    len(cell_indices),
                    self.device,
                    dt_seconds=self.dt_seconds,
                    sr_release_mode=sr_release_mode if model == "ohara" else "upstream",
                    ghk_mode=ghk_mode if model == "ohara" else "upstream",
                    execution_backend=ionic_execution,
                )
                self.voltage[index] = population.voltage
                self.populations.append((index, population))
        if self.ischaemia is not None:
            self.metadata = {
                **self.metadata,
                "ischaemia_populations": {
                    "policy": self.ischaemia.config["policy"],
                    "sha256": self.ischaemia.sha256,
                },
            }
        from .interval_inputs import population_signature

        self._input_population_signature = population_signature(self.populations)
        self._input_full_coverage = sum(p.count for _, p in self.populations) == self.count
        # Node-indexed ionic kernels write the reaction voltage of their own nodes only.
        self._node_indexed = ionic_execution == "selective_fp32"
        self._reaction = torch.empty_like(self.voltage) if self._node_indexed else None
        self._substep_graph = None
        self._interval_active = False
        stim = np.load(self.root / "stimulation.npy")
        # The original file specifies node, amplitude, period, duration, offset.
        self.stimulus_groups = []
        for period, duration, offset in np.unique(stim[:, 2:5], axis=0):
            selected = stim[np.all(stim[:, 2:5] == (period, duration, offset), axis=1)]
            if period <= 0 or duration < 0:
                raise ValueError("Invalid stimulation schedule")
            self.stimulus_groups.append(
                (
                    torch.as_tensor(selected[:, 0].astype(np.int64), device=self.device),
                    torch.as_tensor(selected[:, 1], device=self.device),
                    round(float(period) * 1e10) * 1e-10,
                    round(float(duration) * 1e10) * 1e-10,
                    round(float(offset) * 1e10) * 1e-10,
                )
            )
        self.conduction = None
        conduction = (self.metadata.get("activation_sequence") or {}).get("conduction_system")
        if conduction is not None:
            from cardioforger.electrical.purkinje import PurkinjeNetwork

            if conduction["membrane_capacitance"] != self.metadata["membrane_capacitance"]:
                raise ValueError("Purkinje network was prepared for another membrane capacitance")
            lumped_volume = np.asarray(mass.sum(axis=1)).ravel()
            self.conduction = PurkinjeNetwork(
                self.root,
                conduction,
                device=self.device,
                dt_seconds=self.dt_seconds,
                theta=theta,
                fixtures=fixtures,
                tissue_capacitance=self.metadata["surface_to_volume"]
                * self.metadata["membrane_capacitance"]
                * lumped_volume,
                sr_release_mode=sr_release_mode,
                ghk_mode=ghk_mode,
                ionic_execution=ionic_execution,
                numerical_policy=numerical_policy,
                diffusion_solver=purkinje_solver,
                diffusion_refresh=diffusion_refresh,
                # None keeps the cable module's own cap (20); an explicit cap is an
                # opt-in budget for other timesteps (same rtol and equations).
                **({} if purkinje_iterations is None else {"cg_iterations": purkinje_iterations}),
            )
            if purkinje_iterations is not None:
                self.metadata = {
                    **self.metadata,
                    "purkinje_iterations": int(purkinje_iterations),
                }
            from cardioforger.electrical.purkinje import HIS_STIMULUS_POLICY

            # The His stimulus rule is activation-sequence physics: a checkpoint written
            # under another rule resumes only as an explicit activation-sequence fork.
            self.metadata = {
                **self.metadata,
                "activation_sequence": {
                    **self.metadata["activation_sequence"],
                    "his_stimulus": dict(HIS_STIMULUS_POLICY),
                },
            }
        if self.conduction is not None:
            self.numerical_policy_snapshot = with_actual_numerical_values(
                self,
                "electrical",
                {
                    "purkinje_iterations": self.conduction.cg_iterations,
                    "purkinje_relative": self.conduction.rtol,
                },
            )
        self.time_seconds = self.time_origin_seconds
        self.steps = 0
        self.requested_steps = 0
        self.relative_residual = torch.zeros((), dtype=torch.float64, device=self.device)
        self.interval_relative_residual = torch.zeros_like(self.relative_residual)
        self._calcium = torch.zeros_like(self.voltage)
        self._troponin = torch.zeros_like(self.voltage)
        self._update_calcium()
        # Optional resting-node ionic skipping (electrical/resting_skip.py); None keeps
        # every ionic evaluation, the unchanged reference behavior.
        self.resting_skip = None
        if resting_skip is not None:
            from cardioforger.electrical.resting_skip import RestingPopulation

            stimulated = np.zeros(self.count, dtype=bool)
            for group in self.stimulus_groups:
                stimulated[group[0].cpu().numpy()] = True
            self.resting_skip = [
                RestingPopulation(
                    population,
                    resting_skip,
                    np.flatnonzero(stimulated[index.cpu().numpy()]),
                    self.time_seconds,
                )
                for index, population in self.populations
            ]
            self.metadata = {**self.metadata, "resting_skip": resting_skip.metadata()}

    @contextmanager
    def _stream(self):
        cp = self.cp
        with (
            torch.cuda.device(self.device),
            cp.cuda.Device(self.device.index or 0),
            cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
        ):
            yield

    def _matvec(self, matrix, vector):
        return torch.from_dlpack(matrix.dot(self.cp.from_dlpack(vector)))

    def enable_iteration_trace(self):
        """Count conditional tissue PCG solves, cap hits and iterations (reporting only).

        Device counters updated in stream order (graph-capture safe); a rejected and
        retried coupled step is counted with its attempts.
        """
        if getattr(self, "diffusion_solver", "fixed") == "fixed":
            raise ValueError("Iteration trace needs a conditional diffusion solver")
        self._iteration_trace = {
            name: torch.zeros((), dtype=torch.int64, device=self.voltage.device)
            for name in ("solves", "cap_hits", "max_iterations", "iterations")
        }
        if self.conduction is not None:
            self._iteration_trace["cable_solves"] = torch.zeros_like(
                self._iteration_trace["solves"]
            )
            self._iteration_trace["cable_unconverged"] = torch.zeros_like(
                self._iteration_trace["solves"]
            )
            self._iteration_trace["cable_max_residual"] = torch.zeros(
                (), dtype=torch.float64, device=self.voltage.device
            )

    def take_iteration_trace(self):
        """Return and reset the counters as host integers, with the iteration cap."""
        trace = self._iteration_trace
        values = {name: value.item() for name, value in trace.items()}
        for value in trace.values():
            value.zero_()
        values["cap"] = int(self.cg_iterations)
        if self.conduction is not None:
            values["cable_cap"] = int(self.conduction.cg_iterations)
            values["cable_rtol"] = float(self.conduction.rtol)
        return values

    def diffuse(self, reaction_voltage):
        """Solve A v = B reaction_voltage entirely on the GPU."""
        if getattr(self, "diffusion_solver", "fixed") in (
            "conditional",
            "conditional_fused",
            "conditional_fused_scalar",
            "conditional_fused_scalar_extrapolated",
            "conditional_fp32_audited",
        ):
            from cardioforger.electrical.ep_linear import ConditionalDiffusionSolve

            solver_type = ConditionalDiffusionSolve
            if self.diffusion_solver == "conditional_fused":
                from cardioforger.electrical.ep_linear_fused import FusedDiffusionSolve

                solver_type = FusedDiffusionSolve
            elif self.diffusion_solver == "conditional_fused_scalar":
                from cardioforger.electrical.ep_linear_fused import (
                    FusedScalarDiffusionSolve,
                )

                solver_type = FusedScalarDiffusionSolve
            elif self.diffusion_solver == "conditional_fused_scalar_extrapolated":
                from cardioforger.electrical.ep_linear_fused import (
                    ExtrapolatedFusedScalarDiffusionSolve,
                )

                solver_type = ExtrapolatedFusedScalarDiffusionSolve
            from cardioforger.electrical.ep_linear_fp32 import (
                AuditedFloat32DiffusionSolve,
            )

            if self.diffusion_solver == "conditional_fp32_audited":
                solver_type = AuditedFloat32DiffusionSolve
            key = solver_type.signature(self)
            graph = self._conditional_diffusion
            if graph is None or type(graph) is not solver_type or graph.key != key:
                # Destroy the old graph outside any new graph's capture scope.
                self._conditional_diffusion = None
                del graph
                self._conditional_diffusion = solver_type(self)
            if solver_type is AuditedFloat32DiffusionSolve:
                # Its output alternates between two buffers: never the current voltage.
                solution, residual, iterations = self._conditional_diffusion.solve(
                    reaction_voltage, previous=self.voltage
                )
            else:
                solution, residual, iterations = self._conditional_diffusion.solve(reaction_voltage)
            self.relative_residual = residual
            self.last_diffusion_iterations_device = iterations
            trace = getattr(self, "_iteration_trace", None)
            if trace is not None:
                count = iterations.to(torch.int64).reshape(())
                trace["solves"].add_(1)
                trace["cap_hits"].add_((count >= self.cg_iterations).to(torch.int64))
                trace["max_iterations"].copy_(torch.maximum(trace["max_iterations"], count))
                trace["iterations"].add_(count)
            return solution
        with self._stream():
            rhs = self._matvec(self.right, reaction_voltage)
            solution = reaction_voltage.clone()
            residual = rhs - self._matvec(self.left, solution)
            preconditioned = residual * self.inverse_diagonal
            direction = preconditioned.clone()
            rz = torch.dot(residual, preconditioned)
            threshold = torch.dot(rhs, rhs) * self.rtol**2
            tiny = torch.finfo(torch.float64).tiny
            for _ in range(self.cg_iterations):
                active = torch.dot(residual, residual) > threshold
                product = self._matvec(self.left, direction)
                alpha = torch.where(active, rz / torch.dot(direction, product).clamp_min(tiny), 0.0)
                solution.add_(alpha * direction)
                residual.sub_(alpha * product)
                preconditioned = residual * self.inverse_diagonal
                next_rz = torch.dot(residual, preconditioned)
                beta = torch.where(active, next_rz / rz.clamp_min(tiny), 0.0)
                direction = preconditioned + beta * direction
                rz = next_rz
            true_residual = rhs - self._matvec(self.left, solution)
            self.relative_residual = torch.linalg.vector_norm(
                true_residual
            ) / torch.linalg.vector_norm(rhs).clamp_min(tiny)
        return solution

    def mark_operators_changed(self):
        """Invalidate rounded execution caches after supported raw writes/rollback.

        Call after enqueueing writes to left/right values or inverse_diagonal,
        with the same producer/consumer stream ordering as an ordinary solve.
        This execution generation is monotonic and is never checkpoint history.
        """
        self.operator_revision = getattr(self, "operator_revision", 0) + 1

    def replace_operators(self, stiffness_values, mass_values):
        """Replace FE values on the existing CSR graph, entirely on device."""
        if (
            stiffness_values.shape != self.mass_values.shape
            or mass_values.shape != self.mass_values.shape
        ):
            raise ValueError("Updated operators must retain the original CSR topology")
        with self._stream():
            left = torch.from_dlpack(self.left.data)
            right = torch.from_dlpack(self.right.data)
            left.copy_(self.operator_scale * mass_values + self.theta * stiffness_values)
            right.copy_(self.operator_scale * mass_values - (1 - self.theta) * stiffness_values)
            self.inverse_diagonal.copy_(left[self.diagonal_slots].reciprocal())
            self.mass_values.copy_(mass_values)
        self.mark_operators_changed()

    def _update_calcium(self):
        for index, population in self.populations:
            self._calcium[index] = population.calcium
            self._troponin[index] = population.troponin_calcium

    def _reaction_buffer(self):
        """Persistent reaction vector; never the voltage that conduction still reads."""
        if self._reaction.untyped_storage().data_ptr() == self.voltage.untyped_storage().data_ptr():
            self._reaction = torch.empty_like(self.voltage)
        return self._reaction

    def _check_substep_graph(self):
        """Drop a captured update whose solvers, budgets or buffers are no longer current."""
        graph = getattr(self, "_substep_graph", None)
        if graph is not None and not graph.current(self):
            self._substep_graph = None

    def step(self, dt_seconds=None):
        dt_seconds = self.dt_seconds if dt_seconds is None else dt_seconds
        if dt_seconds != self.dt_seconds:
            raise ValueError("Use the configured electrical timestep with matching ionic tables")
        if not getattr(self, "_interval_active", False):
            self._check_substep_graph()
        graph = getattr(self, "_substep_graph", None)
        if graph is not None and not any(
            source_stimulus_active(self.time_seconds, period, duration, offset)
            for _, _, period, duration, offset in self.stimulus_groups
        ):
            # One captured unstimulated native update (ep_substep_graph).
            with region("ep.graph"):
                graph.step(self)
            return self._advance_clock()
        self.stimulation.zero_()
        stimulated = False
        for index, amplitude, period, duration, offset in self.stimulus_groups:
            if source_stimulus_active(self.time_seconds, period, duration, offset):
                self.stimulation.index_add_(0, index, amplitude)
                stimulated = True
        inputs = getattr(self, "_interval_inputs", None)
        skip = getattr(self, "resting_skip", None)
        indexed = getattr(self, "_node_indexed", False)
        if indexed:
            # Kernels read voltage, stimulus and stretch and write the reaction voltage
            # at their node indices; uncovered nodes keep their voltage.
            reaction = self._reaction_buffer()
            if not self._input_full_coverage:
                reaction.copy_(self.voltage)
            for _, population in self.populations:
                population.refresh_gates()
            with region("ep.ionic"):
                for index, population in self.populations:
                    with region("ep.ionic." + population.data.model):
                        population.launch(
                            self.voltage,
                            self.stimulation if stimulated else None,
                            self.stretch,
                            reaction,
                            index,
                        )
        else:
            reaction = (
                self.voltage.clone() if inputs is None else inputs.reaction_buffer(self.voltage)
            )
            with region("ep.ionic"):
                for number, (index, population) in enumerate(self.populations):
                    if skip is None:
                        reaction[index] = population.step(
                            self.voltage[index],
                            self.stimulation[index]
                            if inputs is None or stimulated
                            else inputs.zeros[number],
                            self.stretch[index]
                            if inputs is None
                            else inputs.stretch(self, number, index),
                        )
                    else:
                        reaction[index] = skip[number].step(
                            self.voltage[index],
                            self.stimulation[index],
                            self.stretch[index],
                            self.time_seconds,
                            self.steps,
                        )
        if self.conduction is not None:
            # Junction currents use both pre-step voltages; Purkinje cables advance alongside.
            with region("ep.conduction"):
                self.conduction.step(self.time_seconds, self.voltage, reaction)
            trace = getattr(self, "_iteration_trace", None)
            if trace is not None and "cable_solves" in trace:
                cable = self.conduction.relative_residual
                trace["cable_solves"].add_(1)
                trace["cable_unconverged"].add_((cable > self.conduction.rtol).to(torch.int64))
                trace["cable_max_residual"].copy_(torch.maximum(trace["cable_max_residual"], cable))
        with region("ep.diffusion_pcg"):
            self.voltage = self.diffuse(reaction)
        if self.conduction is not None:
            self.relative_residual = torch.maximum(
                self.relative_residual, self.conduction.relative_residual
            )
        if indexed and graph is None:
            from cardioforger.electrical.ep_substep_graph import SubstepGraph

            # Built after the first eager update, once both PCG solvers exist.
            if SubstepGraph.supported(self):
                self._substep_graph = SubstepGraph(self)
        return self._advance_clock()

    def _advance_clock(self):
        self.steps += 1
        # acltTime stores integer 1e-10-second ticks, then multiplies by 1e-10
        # on conversion to double. Preserve that rounding for stimulus edges.
        self.time_seconds = electrical_clock_time(
            self.steps,
            self.dt_seconds,
            getattr(self, "time_origin_seconds", 0.0),
            clock_mode=getattr(self, "clock_mode", "upstream"),
        )
        if not (getattr(self, "_node_indexed", False) and getattr(self, "_interval_active", False)):
            self.synchronize_state()
        return self.voltage

    def synchronize_state(self):
        """Make FP64 ionic state rows and the calcium views current.

        Node-indexed (``selective_fp32``) populations keep OHara gates in float32
        between interval ends; this writes them back, tissue and cable alike.
        """
        if getattr(self, "_node_indexed", False):
            for _, population in self.populations:
                population.publish_state()
            if self.conduction is not None:
                self.conduction.population.publish_state()
        self._update_calcium()

    def advance(self, duration_seconds=1e-3, *, update=None, after_update=None):
        """Advance the requested coupling endpoint with upstream inclusive timing.

        MonoDomain starts at t=0 and updates while currenttime <= endpoint.
        Consequently the first 1 ms call performs 101 native updates; later
        1 ms calls perform 100. ``time_seconds`` is the next update timestamp,
        one native step beyond the last inclusive coupling endpoint.

        Explicit ``clock_mode="endpoint"`` runs instead perform exactly duration/dt updates from the
        configured physical origin, so candidates with different ionic timesteps reach identical
        physical endpoints.

        ``update`` replaces ``self.step`` for each native update and ``after_update`` is
        called after each one (the speculative EP pipeline bypasses per-instance step
        observers and records its own samples).

        Node-indexed ionic state (FP64 OHara gate rows, calcium views) becomes current
        at the interval end, also when an update raises.
        """
        step = self.step if update is None else update
        count = round(duration_seconds / self.dt_seconds)
        if count < 0 or abs(count * self.dt_seconds - duration_seconds) > 1e-12:
            raise ValueError(
                "Duration must be a nonnegative integer multiple of the native EP step"
            )
        self.interval_relative_residual = torch.zeros_like(self.relative_residual)
        if count == 0:
            return self.voltage
        self.requested_steps += count
        inclusive = getattr(self, "clock_mode", "upstream") == "upstream"
        skip = getattr(self, "resting_skip", None) or ()
        for population in skip:
            population.begin_interval()
        previous_inputs = getattr(self, "_interval_inputs", None)
        # Node-indexed kernels read their inputs in place; no interval staging.
        indexed = getattr(self, "_node_indexed", False)
        if (
            getattr(self, "input_execution", "reference") == "interval_cached"
            and not skip
            and not indexed
        ):
            from .interval_inputs import IntervalInputs, population_signature

            if (
                self._input_full_coverage
                and population_signature(self.populations) == self._input_population_signature
            ):
                self._interval_inputs = IntervalInputs(self)
        if indexed:
            self._check_substep_graph()
        self._interval_active = True
        try:
            while self.steps < self.requested_steps + int(inclusive):
                step()
                self.interval_relative_residual = torch.maximum(
                    self.interval_relative_residual, self.relative_residual
                )
                if after_update is not None:
                    after_update()
        finally:
            self._interval_active = False
            self._interval_inputs = previous_inputs
            for population in skip:
                population.end_interval()
            if indexed:
                self.synchronize_state()
        return self.voltage

    @property
    def calcium(self):
        """Free intracellular calcium in mM (multiply by 1000 for Land17 uM)."""
        return self._calcium

    @property
    def troponin_calcium(self):
        """Fractional occupancy of the source ionic Ca_TRPN state."""
        return self._troponin
