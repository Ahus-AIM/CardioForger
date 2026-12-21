"""Explicit block-local leaves avoid per-operation checkpoint packing hooks.

The complete pulse block is recomputed with the same strict primitive math.
Only boundary states, original source knot views and live readout controls are
retained. Fixed temporal identities/geometry are eligible; all other requests
keep the general non-reentrant Torch checkpoint operator.
"""

from copy import copy

import torch
from torch.autograd.function import once_differentiable

from .cine_transport_cuda import strict_reference


class _BankAccumulator(torch.autograd.Function):
    @staticmethod
    def forward(ctx, bank):
        # The scalar edge orders this VJP after every pulse using this bank.
        # Pulse adjoints write the complete source gradient into the buffer.
        ctx.buffer = torch.zeros_like(bank)
        values = bank.detach()
        ctx.mark_non_differentiable(values, ctx.buffer)
        return values, ctx.buffer, bank.new_zeros(())

    @staticmethod
    @once_differentiable
    def backward(ctx, _values, _buffer, _token):
        return ctx.buffer


class _Block(torch.autograd.Function):
    @staticmethod
    def forward(ctx, function, state, flip, gradients, *sources_and_readout):
        ctx.function = function
        # The schedule and readout already own these CUDA allocations.
        # Other history blocks reuse the same storage throughout this acquisition.
        ctx.sources_and_readout = tuple(value.detach() for value in sources_and_readout)
        ctx.source_versions = tuple(value._version for value in sources_and_readout)
        ctx.save_for_backward(state, flip, gradients)
        with strict_reference():
            return function(state, flip, gradients, *sources_and_readout)

    @staticmethod
    @once_differentiable
    def backward(ctx, *gradients):
        resident = ctx.sources_and_readout
        stream = torch.cuda.current_stream(resident[0].device) if resident[0].is_cuda else None
        for value, version in zip(resident, ctx.source_versions, strict=True):
            if value._version != version:
                raise RuntimeError("MR block source or readout changed during backward")
            if stream is not None:
                value.record_stream(stream)
        inputs = [
            value.detach().requires_grad_(need)
            for value, need in zip(
                (*ctx.saved_tensors, *resident), ctx.needs_input_grad[1:], strict=True
            )
        ]
        with torch.enable_grad(), strict_reference():
            outputs = ctx.function(*inputs)
            live = [value for value in inputs if value.requires_grad]
            pairs = [
                (output, gradient)
                for output, gradient in zip(outputs, gradients, strict=True)
                if output.requires_grad and gradient is not None
            ]
            values = torch.autograd.grad(
                [v for v, _ in pairs], live, [g for _, g in pairs], allow_unused=True
            )
        result = iter(values)
        return (None, *(next(result) if value.requires_grad else None for value in inputs))


def eligible(state, schedule, gradients, geometry, readout, flip=None):
    from .cine_transport_cuda import _tensors_eligible

    return (
        torch.is_grad_enabled()
        and state.is_cuda
        and state.dtype == torch.float32
        and _tensors_eligible((state,), allow_grad=True)
        and not torch.are_deterministic_algorithms_enabled()
        and schedule is not None
        and hasattr(schedule, "_knots")
        and not any(weight.requires_grad for weight in schedule.weights.values())
        and not any(isinstance(v, torch.Tensor) and v.requires_grad for v in geometry.values())
        and hasattr(readout, "bind_inputs")
        and (
            state.requires_grad
            or gradients.requires_grad
            or any(v.requires_grad for v in vars(schedule.sources).values())
            or any(v.requires_grad for v in readout.graph_inputs[:2])
            or (isinstance(flip, torch.Tensor) and flip.requires_grad)
        )
    )


def checkpoint(function, state, schedule, flip, readout, first, last, gradients):
    # Every field query uses adjacent knots. Views share bank storage and one
    # outer unbind graph; each local VJP returns gradients to those views once.
    ids = sorted(
        {i + offset for row in schedule._host_indices[first:last] for i in row for offset in (0, 1)}
    )
    entries = [(field, index) for field in range(len(schedule._knots)) for index in ids]
    knots = [schedule._knots[field][index] for field, index in entries]
    flip = torch.as_tensor(flip, device=state.device)
    readout_inputs = readout.graph_inputs[:2]

    graph_indices = None
    recipes = []
    if hasattr(schedule, "_graph_knot_count"):
        mapped = []
        for row in schedule._host_indices[first:last]:
            selected = tuple(sorted({index + offset for index in row for offset in (0, 1)}))
            recipes.append(selected)
            lookup = {index: local for local, index in enumerate(selected)}
            mapped.append([[lookup[index] for index in row], [lookup[index + 1] for index in row]])
        graph_indices = torch.tensor(mapped, device=state.device)

    def local(m, local_flip, local_gradients, *controls):
        local_schedule = copy(schedule)
        replaced = [list(field) for field in schedule._knots]
        for (field, index), value in zip(entries, controls[: len(entries)], strict=True):
            replaced[field][index] = value
        object.__setattr__(local_schedule, "_knots", tuple(tuple(field) for field in replaced))
        if graph_indices is not None:
            packed_banks = {}
            entry_index = {entry: i for i, entry in enumerate(entries)}
            for selected in dict.fromkeys(recipes):
                channels = [
                    controls[entry_index[(field, index)]]
                    for field in range(4)
                    for index in selected
                ]
                channels.extend(
                    controls[entry_index[(4, index)]][component]
                    for component in range(3)
                    for index in selected
                )
                channels.extend(controls[entry_index[(5, index)]] for index in selected)
                # All channels share the source grid; stack flattened channel/knot
                # views directly into the pulse bank without intermediate copies.
                packed_banks[selected] = torch.stack(channels).unflatten(0, (8, len(selected)))
            accumulators = {}
            for key, value in packed_banks.items():
                if torch.is_grad_enabled():
                    detached, buffer, token = _BankAccumulator.apply(value)
                    pointer = torch.tensor(
                        [buffer.data_ptr()], device=buffer.device, dtype=torch.int64
                    )
                else:
                    # Forward replay does not pull back through this block.
                    # Template warmup still needs a valid destination for its
                    # discarded VJP, so reuse one buffer for each bank shape.
                    scratch = schedule._forward_gradient_scratch
                    if value.shape not in scratch:
                        buffer = torch.zeros_like(value)
                        pointer = torch.tensor(
                            [buffer.data_ptr()], device=buffer.device, dtype=torch.int64
                        )
                        scratch[value.shape] = (buffer, value.new_zeros(()), pointer)
                    buffer, token, pointer = scratch[value.shape]
                    detached = value
                accumulators[key] = (detached, buffer, token, pointer)
            object.__setattr__(
                local_schedule, "graph_banks", tuple(accumulators[key][0] for key in recipes)
            )
            object.__setattr__(
                local_schedule, "graph_buffers", tuple(accumulators[key][1] for key in recipes)
            )
            object.__setattr__(
                local_schedule, "graph_tokens", tuple(accumulators[key][2] for key in recipes)
            )
            object.__setattr__(
                local_schedule, "graph_pointers", tuple(accumulators[key][3] for key in recipes)
            )
            object.__setattr__(local_schedule, "graph_indices", graph_indices)
            object.__setattr__(local_schedule, "graph_first", first)
        local_readout = readout.bind_inputs(*controls[len(entries) :])
        for name in ("row_readout", "graph_rows", "graph_inputs"):
            if hasattr(readout, name):
                setattr(local_readout, name, getattr(readout, name))
        local_readout.graph_inputs = (*controls[len(entries) :], *readout.graph_inputs[2:])
        return function(
            m,
            local_schedule,
            local_flip,
            local_readout,
            gradient_t_m=local_gradients,
            gradient_first=first,
        )

    return _Block.apply(local, state, flip, gradients[first:last], *knots, *readout_inputs)
