"""One CUDA graph per unstimulated native EP update.

Execution only. With node-indexed ``selective_fp32`` ionic kernels and the audited FP32
diffusion (``conditional_fp32_audited``) of tissue and cables, the graph replays the
electrical update: tissue ionic kernels, His-Purkinje junction exchange, AV node,
cable ionic kernel, cable and tissue PCG (their device-terminated while loops rebuilt
as conditional nodes of this graph, since CUDA does not allow conditional nodes inside
child graphs), solution epilogues, the periodic FP64 audits and the activation-time
update. The host keeps the clock, the stimulus decision (stimulated updates run
eagerly), operator refreshes and step observers (ECG), and launches one graph per
update instead of ~40 kernels.

Variants are keyed by output parity (the solvers alternate two output buffers) and by
whether this update runs the periodic FP64 audit; each is captured on first use.
Voltages and activation times live at fixed addresses: if a rollback or checkpoint load
rebinds them, their content is copied into the captured buffer before the replay. Any
other captured binding (ionic state, stimulus/stretch vectors, AV-node tensors) or a
rebuilt solver makes the graph stale (``current``); ``Electrophysiology`` then drops
it, runs eagerly and captures a new one. Arithmetic, operation order and stopping rules
are those of the eager path.
"""

import weakref

import numpy as np
import torch

from cardioforger.core import capture_exclusion
from cardioforger.solvers.linear_termination import _check


def _time_av_source():
    from pathlib import Path

    source = Path(__file__).with_name("av_node.cu").read_text()
    old = "int n, int nstim, double t, double duration, double amplitude,"
    if source.count(old) != 1 or source.count("{\n    double mean = 0.0;") != 1:
        raise ValueError("Pinned AV node kernel signature changed")
    source = source.replace(
        old, "int n, int nstim, const double* time_s, double duration, double amplitude,"
    )
    return source.replace(
        "{\n    double mean = 0.0;", "{\n    const double t = time_s[0];\n    double mean = 0.0;"
    )


def _populations(ep):
    populations = [population for _, population in ep.populations]
    if ep.conduction is not None:
        populations.append(ep.conduction.population)
    return populations


class SubstepGraph:
    """Captured native updates for one Electrophysiology instance (see module docstring)."""

    @staticmethod
    def supported(ep):
        from cardioforger.electrical.ep_linear_fp32 import (
            AuditedFloat32DiffusionSolve,
        )

        if not getattr(ep, "_node_indexed", False) or getattr(ep, "resting_skip", None):
            return False
        if getattr(ep, "_iteration_trace", None) is not None:
            return False
        if type(getattr(ep, "_conditional_diffusion", None)) is not AuditedFloat32DiffusionSolve:
            return False
        conduction = getattr(ep, "conduction", None)
        if conduction is not None:
            cable = getattr(conduction, "_conditional_diffusion", None)
            if cable is None or type(cable.graph) is not AuditedFloat32DiffusionSolve:
                return False
            if conduction.av_node is None or not len(conduction.link_purkinje):
                return False
            if not conduction.population.node_indexed:
                return False
        return True

    def __init__(self, ep):
        import cupy as cp
        from cuda.bindings import runtime

        self.rt, self.cp = runtime, cp
        self.ep = weakref.proxy(ep)
        self.device = ep.device
        self.tissue = ep._conditional_diffusion
        self.conduction = ep.conduction
        self.cable = None if ep.conduction is None else ep.conduction._conditional_diffusion.graph
        if self.cable is not None:
            # One audit cadence and output parity for both solvers (a rebuilt solver
            # restarts its count); the outputs are rebound before each replay.
            self.cable.replay_count = self.tissue.replay_count
        self.time = torch.zeros((), dtype=torch.float64, device=self.device)
        self.relative = torch.zeros((), dtype=torch.float64, device=self.device)
        self.iterations = torch.zeros((), dtype=torch.int32, device=self.device)
        # Tensors the captured kernels address directly (by owner and attribute).
        self.bindings = [(ep, "stimulation", ep.stimulation), (ep, "stretch", ep.stretch)]
        for population in _populations(ep):
            for name in ("state", "parameters", "tables", "gate_mirror"):
                self.bindings.append((population, name, getattr(population, name)))
        if self.conduction is not None:
            c = self.conduction
            self.cable_relative = torch.zeros((), dtype=torch.float64, device=self.device)
            self.cable_iterations = torch.zeros((), dtype=torch.int32, device=self.device)
            self.cable_reaction = torch.empty_like(c.voltage)
            self.last_activation = c.last_activation_s.clone()
            self.bindings += [(c, "stimulation", c.stimulation), (c, "stretch", c.stretch)]
            for name in ("sensor", "weights", "coefficients", "state", "stimulus"):
                self.bindings.append((c.av_node, name, getattr(c.av_node, name)))
            with torch.cuda.device(self.device), cp.cuda.Device(self.device.index):
                self.av_module = cp.RawModule(
                    code=_time_av_source(), options=("--std=c++17", "--fmad=false")
                )
                self.av_kernel = self.av_module.get_function("av_node_step")
        self.graphs = {}
        self.owners = []

    def current(self, ep):
        """Whether the captured solvers, budgets and bindings are still those of ``ep``."""
        from cardioforger.electrical.cable_linear import CableDiffusionSolve
        from cardioforger.electrical.ep_linear_fp32 import (
            AuditedFloat32DiffusionSolve,
        )

        if not self.supported(ep) or ep.conduction is not self.conduction:
            return False
        if ep._conditional_diffusion is not self.tissue:
            return False
        if self.tissue.key != AuditedFloat32DiffusionSolve.signature(ep):
            return False
        if any(getattr(owner, name) is not value for owner, name, value in self.bindings):
            return False
        if self.conduction is not None:
            adapter = self.conduction._conditional_diffusion
            if adapter.graph is not self.cable:
                return False
            if adapter.key != CableDiffusionSolve.signature(self.conduction):
                return False
        return True

    # ---- capture -------------------------------------------------------------------
    def _segment(self, function):
        graph = torch.cuda.CUDAGraph(keep_graph=True)
        # Thread-local mode is kept; workers are idle here (capture_exclusion.quiesce).
        with torch.cuda.graph(graph, stream=self.stream, capture_error_mode="thread_local"):
            function()
        self.owners.append(graph)
        return graph.raw_cuda_graph()

    def _av(self):
        c, av = self.conduction, self.conduction.av_node
        tensors = (
            av.sensor,
            av.weights,
            self.v_in,
            av.coefficients,
            av.state,
            av.stimulus,
            c.stimulation,
            self.vc_in,
        )
        with self.cp.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream):
            self.av_kernel(
                (1,),
                (32,),
                (
                    np.int32(len(av.sensor)),
                    np.int32(len(av.stimulus)),
                    np.uint64(self.time.data_ptr()),
                    np.float64(av.duration_s),
                    np.float64(av.amplitude),
                    *(np.uint64(t.data_ptr()) for t in tensors),
                    np.float64(av.cutoff_v),
                ),
            )

    def _before_cable(self):
        """Tissue ionic, junction exchange, AV node, cable ionic; cable PCG prepare."""
        ep = self.ep
        ep.stimulation.zero_()
        reaction = self.reaction
        if not ep._input_full_coverage:
            reaction.copy_(self.v_in)
        for index, population in ep.populations:
            population.launch(self.v_in, None, ep.stretch, reaction, index)
        if self.conduction is None:
            return
        c = self.conduction
        tissue = self.v_in[c.link_tissue]
        pulled = torch.zeros_like(self.vc_in).index_add_(
            0, c.link_purkinje, c.junction_relax * tissue
        )
        relaxed = (self.vc_in + pulled) / c.junction_denominator
        reaction.index_add_(
            0, c.link_tissue, c.tissue_coefficient * (relaxed[c.link_purkinje] - tissue)
        )
        self._av()
        c.population.launch(self.vc_in, c.stimulation, c.stretch, self.cable_reaction)
        self.cable_reaction.add_(relaxed - self.vc_in)
        cable = self.cable
        cable.inner.prepare(self.cable_reaction, cable.reference.reaction if self.audit else None)

    def _after_cable(self):
        """Cable epilogue/audit, activation times; tissue PCG prepare."""
        if self.conduction is not None:
            cable = self.cable
            cable.inner.finish(self.vc_out)
            if self.audit:
                cable._audit()
            self.cable_relative.copy_(cable.reference.relative_residual)
            self.cable_iterations.copy_(cable.inner.iterations)
            from cardioforger.electrical.purkinje import ACTIVATION_THRESHOLD_V

            crossed = (self.vc_in <= ACTIVATION_THRESHOLD_V) & (
                self.vc_out > ACTIVATION_THRESHOLD_V
            )
            self.last_activation.copy_(
                torch.where(crossed, self.time.expand_as(self.vc_out), self.last_activation)
            )
        tissue = self.tissue
        tissue.inner.prepare(self.reaction, tissue.reference.reaction if self.audit else None)

    def _after_tissue(self):
        tissue = self.tissue
        tissue.inner.finish(self.v_out)
        if self.audit:
            tissue._audit()
        self.iterations.copy_(tissue.inner.iterations)
        if self.conduction is None:
            self.relative.copy_(tissue.reference.relative_residual)
        else:
            torch.maximum(
                tissue.reference.relative_residual, self.cable_relative, out=self.relative
            )

    def _build(self, parity, audit):
        capture_exclusion.quiesce("electrical.substep_graph")
        rt = self.rt
        tissue = self.tissue
        self.audit = audit
        self.v_in, self.v_out = tissue.outputs[1 - parity], tissue.outputs[parity]
        # The captured reaction buffer; the graph keeps it alive.
        self.reaction = self.ep._reaction_buffer()
        if self.conduction is not None:
            self.vc_in = self.cable.outputs[1 - parity]
            self.vc_out = self.cable.outputs[parity]
        self.stream = torch.cuda.Stream(device=self.device)
        self.stream.wait_stream(torch.cuda.current_stream(self.device))
        parent = _check(rt.cudaGraphCreate(0))
        self.owners.append(parent)
        self._parent, self._last = parent, None
        self._child(self._segment(self._before_cable))
        if self.conduction is not None:
            self._pcg(self.cable.inner)
        self._child(self._segment(self._after_cable))
        self._pcg(tissue.inner)
        self._child(self._segment(self._after_tissue))
        torch.cuda.current_stream(self.device).wait_stream(self.stream)
        return _check(rt.cudaGraphInstantiate(parent, 0))

    def _child(self, graph):
        rt = self.rt
        dependencies = None if self._last is None else [self._last]
        self._last = _check(
            rt.cudaGraphAddChildGraphNode(
                self._parent, dependencies, 0 if dependencies is None else 1, rt.cudaGraph_t(graph)
            )
        )

    def _pcg(self, inner):
        """The solver's own start/loop/epilogue, re-captured against a handle of this graph.

        A conditional node cannot sit in a child graph (CUDA error 801), so the device
        loop is rebuilt in the parent exactly as ConditionalDiffusionSolve builds it.
        """
        rt = self.rt
        handle = _check(
            rt.cudaGraphConditionalHandleCreate(
                self._parent, 0, rt.cudaGraphConditionalHandleFlags.cudaGraphCondAssignDefault
            )
        )
        original = inner.handle
        inner.handle = handle
        try:
            self._child(self._segment(inner._initialize))
            params = rt.cudaGraphNodeParams()
            params.type = rt.cudaGraphNodeType.cudaGraphNodeTypeConditional
            params.conditional.handle = handle
            params.conditional.type = rt.cudaGraphConditionalNodeType.cudaGraphCondTypeWhile
            params.conditional.size = 1
            loop = _check(rt.cudaGraphAddNode(self._parent, [self._last], 1, params))
            self._capture_body(params.conditional.phGraph_out[0], inner._iteration)
            self._last = loop
            self._child(self._segment(inner._finish))
        finally:
            inner.handle = original

    def _capture_body(self, body, function):
        """_capture_into_body of linear_termination with a thread-local capture mode."""
        rt = self.rt
        pool = torch.cuda.MemPool()
        with torch.cuda.stream(self.stream), torch.cuda.use_mem_pool(pool):
            _check(
                rt.cudaStreamBeginCaptureToGraph(
                    self.stream.cuda_stream,
                    body,
                    None,
                    None,
                    0,
                    rt.cudaStreamCaptureMode.cudaStreamCaptureModeThreadLocal,
                )
            )
            try:
                function()
            finally:
                _check(rt.cudaStreamEndCapture(self.stream.cuda_stream))
        self.owners.append(pool)

    # ---- replay --------------------------------------------------------------------
    def _bind(self, owner, name, buffer):
        value = getattr(owner, name)
        if value is not buffer:
            buffer.copy_(value)
            setattr(owner, name, buffer)

    def step(self, ep):
        tissue, cable = self.tissue, self.cable
        count = tissue.replay_count
        if cable is not None and cable.replay_count != count:
            raise RuntimeError("Tissue and cable solves are out of step")
        parity, audit = count % 2, count % tissue.audit_every == 0
        if cable is not None and (count % cable.audit_every == 0) != audit:
            raise RuntimeError("Tissue and cable audit cadences differ")
        # Mirrors reload eagerly (rollback, checkpoint load), never inside a capture.
        for population in _populations(ep):
            population.refresh_gates()
        key = (parity, audit)
        if key not in self.graphs:
            with ep._stream():
                self.graphs[key] = self._build(parity, audit)
        self._bind(ep, "voltage", tissue.outputs[1 - parity])
        tissue.refresh_operators()
        c = self.conduction
        if c is not None:
            self._bind(c, "voltage", cable.outputs[1 - parity])
            self._bind(c, "last_activation_s", self.last_activation)
            cable.refresh_operators()
            self.time.fill_(ep.time_seconds)
        stream = self.rt.cudaStream_t(torch.cuda.current_stream(self.device).cuda_stream)
        _check(self.rt.cudaGraphLaunch(self.graphs[key], stream))
        tissue.replay_count += 1
        ep.voltage = tissue.outputs[parity]
        ep.last_diffusion_iterations_device = self.iterations
        if c is not None:
            cable.replay_count += 1
            c.voltage = cable.outputs[parity]
            c.relative_residual = self.cable_relative
            c.diffusion_iterations = self.cable_iterations
        ep.relative_residual = self.relative
        return ep.voltage
