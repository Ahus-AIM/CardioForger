"""Per-acquisition RF pulse graphs with recomputed first-order adjoints.

Templates cover acquired/unacquired pulses and source-knot count. Both RF
phases reuse a template with a live sign alongside the state and controls.
Capture either a fresh reference forward or its bookkeeping with retained
event states before replaying the same first-order CUDA adjoints.
"""

from itertools import pairwise
from types import SimpleNamespace

import torch
from torch.autograd.function import once_differentiable

from .cine_transport_cuda import strict_reference


class _Kernel:
    def __init__(
        self,
        inputs,
        geometry,
        edges,
        te,
        acquired,
        row_readout,
        velocity_support,
        stationary,
        relaxation,
        source_workspace,
        tape_workspace,
    ):
        from .cine_spin_history import advance, rf_rotate
        from .cine_transport_cuda import capture_resources

        cached, relaxation_factors = relaxation
        self.tape_slots = tape_workspace
        # Captured adjoints read the previous event directly from the live tape.
        # Warmup uses the template's own storage before the first live replay.
        self.tape_addresses = (
            torch.tensor(
                [value.data_ptr() for value in self.tape_slots],
                dtype=torch.int64,
                device=inputs[0].device,
            )
            if len(self.tape_slots) == 6
            else None
        )
        self.value_tape_base = (
            torch.zeros(3, dtype=torch.int64, device=inputs[0].device)
            if self.tape_addresses is not None
            else None
        )
        self._value_has_tape = False
        self.readout_event = next(
            (event for event, end in enumerate(edges[1:]) if acquired and end == te), None
        )
        self.resources = (
            *(source_workspace or ()),
            *self.tape_slots,
            stationary,
            cached,
            relaxation_factors,
            *capture_resources(inputs[0], geometry),
            *(value for value in geometry.values() if isinstance(value, torch.Tensor)),
            *((velocity_support,) if velocity_support is not None else ()),
        )
        needs = (
            True,
            True,
            True,
            inputs[3].requires_grad,
            True,
            True,
            False,
            False,
            False,
            False,
            False,
        )
        self.inputs = tuple(
            value.detach().clone().requires_grad_(need)
            for value, need in zip(inputs, needs, strict=True)
        )
        self.live = [i for i, value in enumerate(self.inputs) if value.requires_grad]

        def function(*, fused_forward=False):
            from .cine_source_adjoint import advance_from_knots, pulse_receive_fields, pulse_sources

            (
                state,
                bank,
                flip,
                gradients,
                coords,
                coils,
                row,
                indices,
                weights,
                accumulator,
                sign,
            ) = self.inputs
            if fused_forward:
                state = state.detach()
                receive_fields = pulse_receive_fields(bank, indices, weights, acquired=acquired)
                excitation, density = receive_fields[0], receive_fields[-1]
            else:
                field_values = pulse_sources(bank, indices, weights, accumulator, source_workspace)
                excitation, density = field_values[0].squeeze(0), field_values[-1].squeeze(0)
            state = rf_rotate(state, flip * sign, excitation, pulse_index=0)
            moment = gradients.new_zeros(3)
            received = None
            for event, (start, end) in enumerate(pairwise(edges)):
                options = dict(
                    duration_s=end - start,
                    gradient_t_m=gradients[event],
                    carrier_moment_t_s_m=moment,
                    **geometry,
                )
                if fused_forward:
                    state = advance_from_knots(
                        state,
                        bank,
                        indices,
                        weights,
                        slot=event + 1,
                        stationary=stationary,
                        cached=cached,
                        relaxation=relaxation_factors[event],
                        output=tape_workspace[event] if tape_workspace else None,
                        tape_base=self.value_tape_base,
                        tape_output=event < len(edges) - 2,
                        mirror_output=acquired and end == te,
                        **options,
                    )
                else:
                    offset = 1 + event * 4
                    source = SimpleNamespace(
                        t1_ms=field_values[offset].squeeze(0),
                        t2_ms=field_values[offset + 1].squeeze(0),
                        frequency_hz=field_values[offset + 2].squeeze(0),
                        velocity_m_s=field_values[offset + 3],
                        velocity_gradient_support=velocity_support,
                    )
                    state = advance(
                        state,
                        source,
                        _replayed_state=tape_workspace[event] if tape_workspace else None,
                        _taped_input=(
                            self.tape_addresses[event - 1 : event]
                            if event and self.tape_addresses is not None
                            else None
                        ),
                        **options,
                    )
                moment = moment + (end - start) * gradients[event]
                if acquired and end == te:
                    signal = torch.complex(-sign * state[..., 1], sign * state[..., 0]) * density
                    received = row_readout(signal, coords, coils, row)
            return (state, received) if acquired else (state,)

        caller = torch.cuda.current_stream(inputs[0].device)
        stream = torch.cuda.Stream(device=inputs[0].device)
        stream.wait_stream(caller)
        for value in (*self.inputs, *self.resources):
            value.record_stream(stream)
        with torch.cuda.stream(stream), torch.enable_grad(), strict_reference():
            # Compile modules and initialize FFT plans before graph capture.
            if tape_workspace:
                with torch.no_grad():
                    function(fused_forward=True)
            warm = function()
            torch.autograd.grad(
                warm,
                [self.inputs[i] for i in self.live],
                [torch.ones_like(v) for v in warm],
                allow_unused=True,
            )
            del warm
            self.forward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.forward_graph, stream=stream):
                self.outputs = function()
            self.output_gradients = tuple(torch.ones_like(value) for value in self.outputs)
            self.backward_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(
                self.backward_graph, stream=stream, pool=self.forward_graph.pool()
            ):
                self.gradients = torch.autograd.grad(
                    self.outputs,
                    [self.inputs[i] for i in self.live],
                    self.output_gradients,
                    retain_graph=True,
                    allow_unused=True,
                )
            # Fused strict values are also the event tape when it fits.
            # The differentiated template still owns the VJP and readout graph.
            with torch.no_grad():
                function(fused_forward=True)
                self.value_graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(self.value_graph, stream=stream):
                    self.value_outputs = function(fused_forward=True)
        caller.wait_stream(stream)
        for value in (
            *self.inputs,
            *self.resources,
            *self.outputs,
            *self.value_outputs,
            *self.output_gradients,
            *self.gradients,
        ):
            if value is not None:
                value.record_stream(caller)
        self._unchanged = {}
        self._bank_owner = None

    def _load(self, inputs):
        for index, (target, value) in enumerate(zip(self.inputs, inputs, strict=True)):
            # Readout geometry is constant within this acquisition, including
            # its detached local leaves. Retain storage/version identity only.
            identity = (value.data_ptr(), value._version)
            if index in (1, 4, 5) and self._unchanged.get(index) == identity:
                continue
            target.copy_(value)
            if index in (1, 4, 5):
                self._unchanged[index] = identity
            if index == 1:
                self._bank_owner = value

    def forward(self, inputs, *, retain_tape):
        self._load(inputs)
        direct_tape = None
        if self.value_tape_base is not None:
            if retain_tape:
                from .cine_transport_cuda import _launch

                state = inputs[0]
                direct_tape = state.new_empty((len(self.tape_slots) - 1, *state.shape))
                _launch("set_value_tape_base", (direct_tape,), (), self.value_tape_base)
            elif self._value_has_tape:
                self.value_tape_base.zero_()
            self._value_has_tape = retain_tape
        self.value_graph.replay()
        values = tuple(value.clone() for value in self.value_outputs)
        tape = ()
        if direct_tape is not None:
            tape = (*direct_tape.unbind(), values[0].detach())
        elif retain_tape and self.tape_slots:
            tape = (*[value.clone() for value in self.tape_slots[:-1]], values[0].detach())
        return values, tape

    def backward(self, inputs, output_gradients, tape):
        self._load(inputs)
        if self.tape_addresses is None:
            for target, value in zip(self.tape_slots, tape, strict=True):
                target.copy_(value)
        else:
            from .cine_transport_cuda import _launch

            # The receive expression also reads its echo state. All other
            # earlier values are read only by the CUDA transport adjoints.
            if self.readout_event is not None:
                self.tape_slots[self.readout_event].copy_(tape[self.readout_event])
            _launch(
                "set_tape_addresses",
                tuple(tape),
                (),
                self.tape_addresses,
            )
        self.forward_graph.replay()
        for target, value in zip(self.output_gradients, output_gradients, strict=True):
            if value is None:
                target.zero_()
            else:
                target.copy_(value)
        self.backward_graph.replay()
        found = dict(zip(self.live, self.gradients, strict=True))
        return tuple(
            None if found.get(i) is None else found[i].clone() for i in range(len(self.inputs))
        )


# Pulse states live for one block-local VJP. Keep that workspace bounded
# independently of the requested grid size and checkpoint block length.
_RESIDENT_PULSE_STATES_BYTES = 768 * 2**20
_RESIDENT_EVENT_TAPE_BYTES = 4 * 2**30


def pulse_workspaces(state, block_pulses, events, sources):
    # The last event already serves as the next pulse's input. Budget the
    # retained intermediate states plus the shared event and source scratch.
    tape_bytes = state.nbytes * block_pulses * (events - 1)
    if min(state.shape[:-1]) < 2 or tape_bytes > _RESIDENT_EVENT_TAPE_BYTES:
        return None, ()
    device = state.device
    allocated = torch.cuda.memory_allocated(device)
    free, total = torch.cuda.mem_get_info(device)
    available = free + max(torch.cuda.memory_reserved(device) - allocated, 0)
    allocator_fraction = torch.cuda.memory.get_per_process_memory_fraction(device)
    remaining = min(0.75, allocator_fraction) * total - allocated
    scratch_bytes = state.nbytes * events + (2 + 6 * events) * (state.nbytes // 3)
    if tape_bytes + scratch_bytes > min(remaining, available / 2):
        return None, ()

    # Sparse source materialization makes this tape fit beside the adjoint.
    # Dense schedules keep the existing replay with no retained event states.
    from .cine_source_adjoint import pulse_source_workspace

    source = pulse_source_workspace(sources)
    if source is None:
        return None, ()
    return source, tuple(torch.empty_like(state) for _ in range(events))


class _Pulse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, kernel, token, accumulator, keep_state, retain_tape, state, *controls):
        ctx.kernel = kernel
        ctx.token = token
        ctx.accumulator = accumulator
        # These acquisition/block-owned tensors are immutable for the local
        # VJP. Reuse their device storage, including the small per-pulse views.
        ctx.controls = tuple(value.detach() for value in controls)
        ctx.control_versions = tuple(value._version for value in controls)
        ctx.state = state.detach() if keep_state else None
        ctx.state_version = state._version
        if not keep_state:
            ctx.save_for_backward(state)
        ctx.set_materialize_grads(False)
        values, ctx.tape = kernel.forward((state, *controls), retain_tape=retain_tape)
        return values

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        stream = torch.cuda.current_stream(ctx.accumulator.device)
        ctx.accumulator.record_stream(stream)
        for value, version in zip(ctx.controls, ctx.control_versions, strict=True):
            if value._version != version:
                raise RuntimeError("MR pulse control changed during backward")
            value.record_stream(stream)
        if ctx.state is None:
            (state,) = ctx.saved_tensors
        else:
            state = ctx.state
            if state._version != ctx.state_version:
                raise RuntimeError("MR pulse state changed during backward")
            state.record_stream(stream)
        for value in ctx.tape:
            value.record_stream(stream)
        values = ctx.kernel.backward((state, *ctx.controls), gradients, ctx.tape)
        return (
            None,
            torch.zeros_like(ctx.token),
            None,
            None,
            None,
            *(
                value if need else None
                for value, need in zip(values, ctx.needs_input_grad[5:], strict=True)
            ),
        )


def pulse(
    cache,
    state,
    schedule,
    flip,
    gradients,
    geometry,
    stationary,
    relaxation,
    source_workspace,
    tape_workspace,
    edges,
    te,
    readout,
    pulse_index,
    acquired,
):
    if "phase_signs" not in cache:
        cache["phase_signs"] = state.new_tensor((1.0, -1.0))
    inputs = (
        state,
        schedule.graph_banks[pulse_index - schedule.graph_first],
        torch.as_tensor(flip, device=state.device).float(),
        gradients,
        *readout.graph_inputs[:2],
        readout.graph_rows[pulse_index : pulse_index + 1],
        schedule.graph_indices[pulse_index - schedule.graph_first],
        schedule.weights[torch.float32][pulse_index],
        schedule.graph_pointers[pulse_index - schedule.graph_first],
        cache["phase_signs"][pulse_index % 2],
    )
    key = (acquired, inputs[1].shape[1], gradients.requires_grad)
    if key not in cache:
        cache[key] = _Kernel(
            inputs,
            geometry,
            edges,
            te,
            acquired,
            readout.row_readout,
            schedule.velocity_gradient_support,
            stationary,
            relaxation,
            source_workspace,
            tape_workspace,
        )
    return _Pulse.apply(
        cache[key],
        schedule.graph_tokens[pulse_index - schedule.graph_first],
        schedule.graph_buffers[pulse_index - schedule.graph_first],
        state.nbytes * len(schedule.graph_banks) <= _RESIDENT_PULSE_STATES_BYTES,
        torch.is_grad_enabled(),
        *inputs,
    )
