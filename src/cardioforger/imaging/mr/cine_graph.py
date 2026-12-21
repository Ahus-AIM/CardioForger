"""Bounded, per-acquisition CUDA graphs for the continuous RF history.

Only four pulse graphs are needed: acquired/unacquired and alternating RF sign.
Inputs are refreshed on the caller's stream before every replay. Material banks,
geometry, flip controls and receive operators are held only within this call;
there is no cross-acquisition cache of a physical value or captured pointer.
"""

from itertools import pairwise

import torch

from .cine_graph_source import FIELDS, GraphSource, varying_transport_cells
from .cine_graph_source import eligible as source_eligible


class PulseGraph:
    """One RF pulse with all event boundaries, dynamic source and gradient inputs."""

    def __init__(
        self,
        state,
        *,
        schedule,
        varying,
        stationary,
        gradients,
        pulse,
        edges,
        te_s,
        geometry,
        flip_deg,
        readout,
        acquired,
    ):
        from .cine_spin_history import advance, echo_signal, rf_rotate
        from .cine_transport_cuda import capture_resources

        self.state = state.clone()
        self.resources = (stationary, *capture_resources(state, geometry))
        self.geometry = geometry
        self.flip_deg = flip_deg
        self.readout_operator = readout
        self.gradient = torch.empty_like(gradients[pulse])
        self.source = GraphSource(schedule, varying)
        self.row = torch.empty((), dtype=torch.int64, device=state.device)
        self.refresh(state, schedule, gradients, pulse, readout, acquired)
        parity = pulse % 2

        def step():
            source = self.source.at(0, first=7, count=1)
            m = rf_rotate(self.state, flip_deg, source.excitation_scale, pulse_index=parity)
            moment = self.gradient.new_zeros(3)
            result = None
            for event, (start, end) in enumerate(pairwise(edges)):
                duration = end - start
                source = self.source.at(1 + event, first=1, count=6)
                gradient = self.gradient[event]
                m = advance(
                    m,
                    source,
                    duration_s=duration,
                    gradient_t_m=gradient,
                    carrier_moment_t_s_m=moment,
                    _stationary=stationary,
                    **geometry,
                )
                moment = moment + duration * gradient
                if acquired and end == te_s:
                    source = self.source.at(len(edges), first=0, count=1)
                    signal = echo_signal(m, source, pulse_index=parity)
                    result = readout.graph_readout(signal, self.row)
            return m, result

        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.device(state.device):
            stream = torch.cuda.current_stream(state.device)
            # Warm CUDA modules and FFT plans before recording their launches.
            step()
            with torch.cuda.graph(self.graph, stream=stream):
                self.output, self.readout = step()

    def refresh(self, state, schedule, gradients, pulse, readout, acquired):
        self.state.copy_(state)
        self.gradient.copy_(gradients[pulse])
        self.source.refresh(schedule, pulse)
        if acquired:
            self.row.copy_(readout.graph_rows[pulse])

    def replay(self, state, schedule, gradients, pulse, readout, acquired):
        self.refresh(state, schedule, gradients, pulse, readout, acquired)
        self.graph.replay()
        # Readouts outlive a pulse and must not alias a graph's reused storage.
        return self.output, None if self.readout is None else self.readout.clone()


def run_if_supported(
    initial_state,
    *,
    source_schedule,
    gradient_t_m,
    edges,
    te_s,
    geometry,
    flip_deg,
    acquired,
    readout,
    gradient_transport,
):
    """Use bounded graph replay only for inference inputs.

    Metadata eligibility is checked before capture. A capture/runtime failure is
    propagated rather than hiding it behind a physics or execution substitution.
    Differentiation, unsupported dtypes and general callables retain the ordinary
    history implementation, including checkpointing and its full gradient graph.
    """
    if (
        torch.is_grad_enabled()
        or not initial_state.is_cuda
        or initial_state.dtype != torch.float32
        or gradient_transport != "envelope"
        or type(gradient_t_m) is not torch.Tensor
        or gradient_t_m.device != initial_state.device
        or gradient_t_m.dtype != torch.float32
        or gradient_t_m.layout != torch.strided
        or not gradient_t_m.is_contiguous()
        or gradient_t_m.requires_grad
        or gradient_t_m.is_conj()
        or gradient_t_m.is_neg()
        or gradient_t_m.shape[0] < 128
        or not source_eligible(source_schedule)
        or source_schedule.indices.shape != (len(gradient_t_m), len(edges) + 1)
        or (acquired and not hasattr(readout, "graph_readout"))
        or (acquired and not hasattr(readout, "graph_rows"))
    ):
        return None

    # The fused transport/RF implementation owns its numerical eligibility. A
    # general Torch fallback can construct host scalars and must not be captured.
    from .cine_source_adjoint import stationary_positions
    from .cine_spin_history import CineHistory, SpinSource
    from .cine_transport_cuda import capture_supported

    # Adapter controls are FP64 even when the physical state is FP32. The
    # ordinary RF operator casts this scalar to state precision at every pulse;
    # inference can perform the identical cast once before capture.
    if (
        isinstance(flip_deg, torch.Tensor)
        and flip_deg.device == initial_state.device
        and flip_deg.dtype == torch.float64
        and flip_deg.ndim == 0
    ):
        flip_deg = flip_deg.to(initial_state.dtype)
    sample = SpinSource(*(getattr(source_schedule.sources, name)[0] for name in FIELDS))
    if not capture_supported(initial_state, sample, geometry, flip_deg):
        return None
    if acquired and (
        readout.graph_rows.device != initial_state.device
        or readout.graph_rows.dtype != torch.int64
        or readout.graph_rows.shape != (len(gradient_t_m),)
    ):
        return None
    if torch.cuda.is_current_stream_capturing():
        return None

    acquired_set = set(acquired)
    state, outputs = initial_state, []
    caller = torch.cuda.current_stream(initial_state.device)
    stream = torch.cuda.Stream(device=initial_state.device)
    stream.wait_stream(caller)
    try:
        with torch.cuda.stream(stream):
            # A caller may release inputs allocated on another stream as soon as
            # this function returns. The wait on caller alone does not protect that
            # allocator's reuse; mark every external storage read by the work stream.
            inputs = (initial_state, gradient_t_m, *geometry.values(), flip_deg)
            if acquired:
                inputs += (readout.graph_rows, *getattr(readout, "graph_inputs", ()))
            for value in inputs:
                if isinstance(value, torch.Tensor) and value.is_cuda:
                    value.record_stream(stream)
            varying = varying_transport_cells(source_schedule.sources)
            stationary = stationary_positions(
                source_schedule.sources.velocity_m_s,
                positions_m=geometry["positions_m"],
                origin_m=geometry["origin_m"],
                spacing_m=geometry["spacing_m"],
                rotation=geometry.get("rotation"),
            )
            graphs = {}
            for pulse in range(len(gradient_t_m)):
                take = pulse in acquired_set
                key = pulse % 2, take
                if key not in graphs:
                    graphs[key] = PulseGraph(
                        state,
                        schedule=source_schedule,
                        varying=varying,
                        stationary=stationary,
                        gradients=gradient_t_m,
                        pulse=pulse,
                        edges=edges,
                        te_s=te_s,
                        geometry=geometry,
                        flip_deg=flip_deg,
                        readout=readout,
                        acquired=take,
                    )
                state, value = graphs[key].replay(
                    state, source_schedule, gradient_t_m, pulse, readout, take
                )
                if take:
                    outputs.append(value)
            # Clone before discarding graphs. Allocation and replay share the work
            # stream, so graph-pool reuse cannot race its pending kernels.
            result = CineHistory(state.clone(), tuple(outputs), tuple(sorted(acquired)))
            graphs.clear()
    finally:
        # Warmup or a previous replay may already be queued if capture fails.
        # Preserve its dependency before the caller can mutate/retry live inputs.
        caller.wait_stream(stream)
    result.final_state.record_stream(caller)
    for output in result.readouts:
        output.record_stream(caller)
    return result
