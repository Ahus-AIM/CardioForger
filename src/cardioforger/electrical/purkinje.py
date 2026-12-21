"""Bidirectional 1D Purkinje cable network coupled to the myocardium (runtime, CUDA).

The network is a graph of insulated cable segments. Each edge carries the axial
conductance ``sigma * pi * a**2 / L`` (S) and each node the membrane capacitance
``Cm * pi * a * L`` of its half-edges (F), so the cable equation

    C dV/dt = -C I_ion/Cm - sum_edges g (V_i - V_j) - sum_junctions g_pmj (V_i - V_t)

is the 1D analogue of the tissue monodomain. It uses the same Godunov splitting as
the tissue: nodal ionic reaction (own ``IonicPopulation``), junction exchange, then
Crank-Nicolson cable diffusion solved by Jacobi-PCG. The junction step holds the
pre-step tissue voltages, relaxes each junction cable node by backward Euler
(``v' = (v + sum a_k v_k) / (1 + sum a_k)``, ``a_k = dt g_k / C_p``; stable for any
resistance) and gives each tissue node the same charge, ``dt g_k (v' - v_k)``, divided
by its capacitance ``beta * Cm * lumped mass`` (explicit; checked for stability). The
coupling is bidirectional (anterograde and retrograde conduction, electrotonic
loading, refractoriness) and never changes ionic concentrations.

``tissue_current_gain`` (metadata, default 1 = charge-conserving) multiplies the
tissue side of every junction current, like openCARP's ``PMJscale``. A 1D strand at
Purkinje velocity carries far too little axial current to excite a ~0.7 mm 3D
continuum node cluster; real junctions succeed through transitional cells and dense
terminal arborization that this resolution cannot represent. The gain stands for
that unresolved impedance-matching zone; it adds charge to the tissue and is a
calibrated, recorded sub-grid parameter, not a conserved physical quantity.

The network, its junction links and the His stimulus schedule come from a prepared
EP directory written by :mod:`cardioforger.electrical.conduction`. Tissue
operators, ECG weights, the mechanics mapping and stretch feedback are unchanged:
Purkinje nodes are not EP mesh nodes, carry no stretch and generate no tension.
"""

import math
import warnings
from pathlib import Path

import numpy as np
import torch
from scipy import sparse

from cardioforger.core.numerical_policy import (
    numerical_value,
    with_actual_numerical_values,
)
from cardioforger.electrical.ionic import CellData, IonicPopulation

NETWORK_FILE = "conduction-system.npz"
ACTIVATION_THRESHOLD_V = -0.02
COUPLING_STABILITY_LIMIT = 0.5
CLASS_NAMES = ("his", "bundle", "fascicle", "distal", "free_running", "intramural")
# Self-limiting His stimulus. Within the pulse window a stimulus node receives the
# pulse current only while its voltage is below the cut-off; at the cut-off the
# upstroke has certainly been triggered. Capture is unchanged (identical current
# until the node has fired); the fixed-current overshoot (+163 mV in the default
# baseline, against the O'Hara table domain [-200, +199.95) mV) and the charging of
# a refractory cable for the whole pulse are removed. Recorded in the electrical
# metadata ``activation_sequence`` so older checkpoints need an explicit fork.
HIS_STIMULUS_CUTOFF_V = 0.0
HIS_STIMULUS_POLICY = {"rule": "self-limiting-v1", "cutoff_v": HIS_STIMULUS_CUTOFF_V}
# Pinned O'Hara voltage-table domain (ionic_ohara.cu: Vi=(int)(10*(200+V_mV)+0.5),
# NaN output outside [0, 4000)): the cell update returns NaN outside it, in FP64 and FP32.
OHARA_TABLE_DOMAIN_MV = (-200.05, 199.95)


def _stimulus_active(time_seconds, period, duration, offset):
    from cardioforger.electrical.electrophysiology import source_stimulus_active

    return source_stimulus_active(time_seconds, period, duration, offset)


class PurkinjeNetwork:
    """Cable state, ionic population and junction links on one GPU."""

    def __init__(
        self,
        root,
        metadata,
        *,
        device,
        dt_seconds,
        theta,
        fixtures,
        tissue_capacitance=None,
        sr_release_mode="upstream",
        ghk_mode="upstream",
        ionic_execution="generic",
        cg_iterations=20,  # the cable system is well conditioned: 1e-12 within 16
        rtol=1e-12,
        diffusion_solver="fixed",
        diffusion_refresh="every_solve",
        numerical_policy=None,
    ):
        if diffusion_solver not in (
            "fixed",
            "conditional_fused_scalar",
            "conditional_fp32_audited",
        ):
            raise ValueError(
                "Purkinje solver must be fixed, conditional_fused_scalar "
                "or conditional_fp32_audited"
            )
        if diffusion_refresh not in ("every_solve", "operator_revision"):
            raise ValueError("Diffusion refresh must be every_solve or operator_revision")
        self.diffusion_refresh = diffusion_refresh
        self.diffusion_solver = diffusion_solver
        self._conditional_diffusion = None
        data = np.load(Path(root) / NETWORK_FILE)
        if metadata.get("cable_parameters") is not None:
            import hashlib

            from cardioforger.electrical.conduction_parameters import state_layout_sha256

            if (
                hashlib.sha256((Path(root) / NETWORK_FILE).read_bytes()).hexdigest()
                != metadata["network_sha256"]
                or state_layout_sha256(data, metadata["cell_model"])
                != metadata["state_layout_sha256"]
            ):
                raise ValueError("Cable-property network or state-layout hash mismatch")
        self.metadata = metadata
        self.device = torch.device(device)
        self.dt_seconds = float(dt_seconds)
        self.theta = float(theta)
        self.cg_iterations = int(cg_iterations)
        self.numerical_policy = numerical_policy
        self.rtol = float(numerical_value(self, "electrical", "purkinje_relative", rtol))
        if self.cg_iterations < 1 or not 0 < self.rtol < 1:
            raise ValueError("PCG requires positive iterations and 0<rtol<1")
        self.numerical_policy_snapshot = with_actual_numerical_values(
            self,
            "electrical",
            {"purkinje_iterations": self.cg_iterations, "purkinje_relative": self.rtol},
        )
        self.points_mm = data["points_mm"]
        self.node_class = data["node_class"]
        self.count = len(self.points_mm)
        edges = data["edges"].astype(np.int64)
        conductance = data["edge_conductance_s"].astype(np.float64)
        capacitance = data["capacitance_f"].astype(np.float64)
        if (
            self.count < 2
            or edges.ndim != 2
            or edges.shape[1] != 2
            or (edges < 0).any()
            or (edges >= self.count).any()
            or (edges[:, 0] == edges[:, 1]).any()
            or not np.isfinite(conductance).all()
            or (conductance <= 0).any()
            or (capacitance <= 0).any()
        ):
            raise ValueError("Invalid Purkinje network graph or cable properties")
        laplacian = sparse.coo_matrix(
            (
                np.r_[conductance, conductance, -conductance, -conductance],
                (
                    np.r_[edges[:, 0], edges[:, 1], edges[:, 0], edges[:, 1]],
                    np.r_[edges[:, 0], edges[:, 1], edges[:, 1], edges[:, 0]],
                ),
            ),
            shape=(self.count, self.count),
        ).tocsr()
        storage = sparse.diags(capacitance / self.dt_seconds)
        left = (storage + self.theta * laplacian).tocsr()
        right = (storage - (1 - self.theta) * laplacian).tocsr()
        self.left = self._csr(left)
        self.right = self._csr(right)
        self.inverse_diagonal = torch.as_tensor(1 / left.diagonal(), device=self.device)
        self.operator_revision = 0
        self.capacitance = torch.as_tensor(capacitance, device=self.device)

        self.link_purkinje = torch.as_tensor(data["link_purkinje"].astype(np.int64), device=device)
        self.link_tissue = torch.as_tensor(data["link_tissue"].astype(np.int64), device=device)
        link_conductance = data["link_conductance_s"].astype(np.float64)
        if len(link_conductance) and (
            not np.isfinite(link_conductance).all() or (link_conductance <= 0).any()
        ):
            raise ValueError("Junction conductances must be positive and finite")
        # Backward Euler on the cable side of each junction (tissue voltage held): the
        # small terminal capacitance makes the explicit update unstable for realistic
        # resistances. The tissue side stays explicit and is checked for stability.
        relax = self.dt_seconds * link_conductance / capacitance[data["link_purkinje"]]
        junction_load = np.bincount(data["link_purkinje"], relax, minlength=self.count)
        self.junction_relax = torch.as_tensor(relax, device=self.device)
        self.junction_denominator = torch.as_tensor(1 + junction_load, device=self.device)
        self.coupling_stability = {"purkinje_max_dt_g_over_c": float(junction_load.max())}
        if len(link_conductance):
            if tissue_capacitance is None:
                raise ValueError("Junction links need the tissue nodal capacitance")
            tissue_capacitance = np.asarray(tissue_capacitance, dtype=np.float64)
            self.tissue_current_gain = float(metadata.get("tissue_current_gain", 1.0))
            if not self.tissue_current_gain >= 1:
                raise ValueError("Junction tissue current gain must be at least 1")
            tissue_coefficient = (
                self.tissue_current_gain
                * self.dt_seconds
                * link_conductance
                / tissue_capacitance[data["link_tissue"]]
            )
            tissue_load = np.bincount(data["link_tissue"], tissue_coefficient)
            self.coupling_stability["tissue_max_dt_g_over_c"] = float(tissue_load.max())
            if tissue_load.max() >= COUPLING_STABILITY_LIMIT:
                raise ValueError(
                    f"Explicit tissue junction update is unstable: {self.coupling_stability}"
                )
        else:
            tissue_coefficient = np.zeros(0)
        self.tissue_coefficient = torch.as_tensor(tissue_coefficient, device=self.device)

        cell = metadata["cell_model"]
        self.population = IonicPopulation(
            CellData.load(Path(fixtures) / f"{cell['fixture']}.bin", cell["model"]),
            self.count,
            self.device,
            dt_seconds=self.dt_seconds,
            sr_release_mode=sr_release_mode if cell["model"] == "ohara" else "upstream",
            ghk_mode=ghk_mode if cell["model"] == "ohara" else "upstream",
            execution_backend=ionic_execution,
        )
        self.voltage = self.population.voltage.clone()
        self.stimulation = torch.zeros_like(self.voltage)
        self.stretch = torch.ones_like(self.voltage)
        self.stimulus_nodes = torch.as_tensor(
            data["stimulus_nodes"].astype(np.int64), device=self.device
        )
        schedule = metadata["stimulus"]
        self.stimulus = tuple(
            round(float(schedule[key]) * 1e10) * 1e-10
            for key in ("period_s", "duration_s", "offset_s")
        )
        self.stimulus_amplitude = float(schedule["amplitude"])
        if self.stimulus[0] <= 0 or self.stimulus[1] < 0 or not len(self.stimulus_nodes):
            raise ValueError("Invalid His stimulus schedule")
        self.last_activation_s = torch.full_like(self.voltage, math.nan)
        self.relative_residual = torch.zeros((), dtype=torch.float64, device=self.device)
        self.av_node = None
        if metadata.get("av_node") is not None:
            from cardioforger.electrical.av_node import AVNode

            if tissue_capacitance is None:
                raise ValueError("Atrial AV sensing requires tissue nodal capacitance")
            self.av_node = AVNode.from_prepared(
                root,
                metadata["av_node"],
                tissue_capacitance,
                data["stimulus_nodes"],
                device=self.device,
                amplitude=self.stimulus_amplitude,
                duration_s=self.stimulus[1],
                cutoff_v=HIS_STIMULUS_CUTOFF_V,
            )

    def _csr(self, matrix):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", "Sparse CSR tensor support is in beta")
            return self._sparse(matrix)

    def _sparse(self, matrix):
        return torch.sparse_csr_tensor(
            torch.as_tensor(matrix.indptr, dtype=torch.int64),
            torch.as_tensor(matrix.indices, dtype=torch.int64),
            torch.as_tensor(matrix.data, dtype=torch.float64),
            size=matrix.shape,
            device=self.device,
        )

    def step(self, time_seconds, tissue_voltage=None, tissue_reaction=None):
        """Advance one native step; add junction currents to ``tissue_reaction`` in place."""
        relaxed = None
        if len(self.link_purkinje):
            tissue = tissue_voltage[self.link_tissue]
            # v_p' = (v_p + sum_k a_k v_tk) / (1 + sum_k a_k), a_k = dt g_k / C_p
            pulled = torch.zeros_like(self.voltage).index_add_(
                0, self.link_purkinje, self.junction_relax * tissue
            )
            relaxed = (self.voltage + pulled) / self.junction_denominator
            tissue_reaction.index_add_(
                0,
                self.link_tissue,
                self.tissue_coefficient * (relaxed[self.link_purkinje] - tissue),
            )
        if self.av_node is None:
            self.stimulation.zero_()
            if _stimulus_active(time_seconds, *self.stimulus):
                self.stimulation[self.stimulus_nodes] = torch.where(
                    self.voltage[self.stimulus_nodes] < HIS_STIMULUS_CUTOFF_V,
                    self.stimulus_amplitude,
                    0.0,
                ).to(self.stimulation.dtype)
        else:
            self.av_node.step(time_seconds, tissue_voltage, self.stimulation, self.voltage)
        reaction = self.population.step(self.voltage, self.stimulation, self.stretch).clone()
        if relaxed is not None:
            reaction.add_(relaxed - self.voltage)
        previous = self.voltage
        self.voltage = self._diffuse(reaction)
        crossed = (previous <= ACTIVATION_THRESHOLD_V) & (self.voltage > ACTIVATION_THRESHOLD_V)
        self.last_activation_s = torch.where(
            crossed, torch.full_like(self.voltage, time_seconds), self.last_activation_s
        )
        return self.voltage

    def mark_operators_changed(self):
        """Mark supported external cable operator/preconditioner writes or rollback."""
        self.operator_revision = getattr(self, "operator_revision", 0) + 1

    def _diffuse(self, reaction):
        if getattr(self, "diffusion_solver", "fixed") in (
            "conditional_fused_scalar",
            "conditional_fp32_audited",
        ):
            from cardioforger.electrical.cable_linear import CableDiffusionSolve

            graph = getattr(self, "_conditional_diffusion", None)
            if graph is None or graph.key != CableDiffusionSolve.signature(self):
                self._conditional_diffusion = None
                del graph
                self._conditional_diffusion = CableDiffusionSolve(self)
            # The previous voltage still feeds activation detection after the solve.
            solution, residual, iterations = self._conditional_diffusion.solve(
                reaction, previous=self.voltage
            )
            self.relative_residual = residual
            self.diffusion_iterations = iterations
            return solution
        rhs = self.right @ reaction
        solution = reaction.clone()
        residual = rhs - self.left @ solution
        preconditioned = residual * self.inverse_diagonal
        direction = preconditioned.clone()
        rz = torch.dot(residual, preconditioned)
        threshold = torch.dot(rhs, rhs) * self.rtol**2
        tiny = torch.finfo(torch.float64).tiny
        for _ in range(self.cg_iterations):
            active = torch.dot(residual, residual) > threshold
            product = self.left @ direction
            alpha = torch.where(active, rz / torch.dot(direction, product).clamp_min(tiny), 0.0)
            solution.add_(alpha * direction)
            residual.sub_(alpha * product)
            preconditioned = residual * self.inverse_diagonal
            next_rz = torch.dot(residual, preconditioned)
            beta = torch.where(active, next_rz / rz.clamp_min(tiny), 0.0)
            direction = preconditioned + beta * direction
            rz = next_rz
        true_residual = rhs - self.left @ solution
        self.relative_residual = torch.linalg.vector_norm(true_residual) / torch.linalg.vector_norm(
            rhs
        ).clamp_min(tiny)
        return solution

    def state_dict(self):
        state = {
            "network_sha256": self.metadata["network_sha256"],
            "voltage": self.voltage,
            "ionic_state": self.population.state,
            "last_activation_s": self.last_activation_s,
        }
        if self.av_node is not None:
            state["av_node"] = self.av_node.state_dict()
        if self.metadata.get("state_layout_sha256") is not None:
            state["state_layout_sha256"] = self.metadata["state_layout_sha256"]
        return state

    def load_state_dict(self, state):
        from cardioforger.electrical.conduction_parameters import compatible_state

        if not compatible_state(self.metadata, state):
            raise ValueError("Checkpoint Purkinje network differs from the prepared network")
        for name, value in (
            ("voltage", state["voltage"]),
            ("ionic_state", state["ionic_state"]),
            ("last_activation_s", state["last_activation_s"]),
        ):
            target = self.population.state if name == "ionic_state" else getattr(self, name)
            if value.shape != target.shape:
                raise ValueError(f"Checkpoint Purkinje {name} has the wrong shape")
        self.voltage = state["voltage"].to(self.device).clone()
        self.population.state = state["ionic_state"].to(self.device).clone()
        self.last_activation_s = state["last_activation_s"].to(self.device).clone()
        if self.av_node is not None and state.get("av_node") is not None:
            self.av_node.load_state_dict(state["av_node"])


def restore_conduction(electrophysiology, saved_electrical):
    """Restore saved cable state when the checkpoint ran the same network.

    A checkpoint without this network (an upstream or other activation sequence,
    which only loads under an explicit activation fork) leaves the cables at rest.
    Returns whether state was restored.
    """
    network = getattr(electrophysiology, "conduction", None)
    saved = saved_electrical.get("conduction")
    if network is None or saved is None:
        return False
    from cardioforger.electrical.conduction_parameters import compatible_state

    if not compatible_state(network.metadata, saved):
        return False
    network.load_state_dict(saved)
    return True
