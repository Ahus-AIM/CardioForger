"""Replay small-tensor stages of the coarse coupling from CUDA graphs.

Execution only. Each joint-predictor iteration and pressure trial of
``CoarseBloodFlow.advance`` issues hundreds of small Torch/CuPy launches whose cost is
Python dispatch and launch latency, not GPU work. The selected stages are captured
once into CUDA graphs on static copies of their per-step inputs. Every step copies the
new per-step tensors into those buffers (one copy each, ``StepGraphs.bind``) and every
call copies its own inputs and replays. A replay executes the identical kernels on
identical inputs, so results equal the eager evaluation (up to the atomic-add order of
``index_add_``, which is already nondeterministic in the eager path).

Joint predictor: the interface evaluation (fluid coefficients, right-shell hydraulics,
two projected apertures, two throat solves, cavity volumes) and its four decision
values, read with one pinned non-blocking copy plus an event instead of a pageable
read; the joint linear tolerance is a cached device scalar instead of a synchronous
host copy per step.

Boundary force: the follower pressure force plus the fluid added-mass and contact
boundary force (``Mechanics._external_force``) of every Newmark residual in the
predictor and the pressure trials.

Decision reads: the interface-search and acceptance decision reads use one pinned
non-blocking copy plus an event (a pageable read holds the launch path of the
concurrently launching shell-valve thread), and the constant reduced-valve check mask
and right-shell reference/ceiling areas are cached device tensors instead of a
synchronous host-to-device copy per trial or step. Same values.

Only static model data (valve models, case surfaces and fixed masks, circulation
parameters, chamber topology, contact pair shapes) is read outside the copied inputs;
none of it is reassigned during a run. Other configurations (linearized area coupling,
structural tricuspid hydraulics, a contact penalty profile, CPU tensors) keep the eager
path.
"""

import copy
import dataclasses
from types import SimpleNamespace

import torch

from cardioforger.core import capture_exclusion


def _supported(context, contact):
    fluid = context.fluid
    return (
        context.sensitivity is None
        and context.old_tv_area is None
        and fluid.operators is context.ops
        and fluid.previous_coefficients is context.old.coefficients
        and fluid.predicted_position.is_cuda
        and (contact is None or getattr(contact, "penalty_profile", None) is None)
    )


def _context_tensors(context, contact):
    """Per-step tensors read by the captured stages, in a fixed order."""
    fluid = context.fluid
    tensors = [fluid.predicted_position, fluid.predicted_velocity]
    for op, inverse in zip(context.ops, fluid.inverse, strict=True):
        tensors += [op.stiffness, op.wall, op.ports, inverse]
    tensors += [*context.old.coefficients, context.old.flow_m3_s]
    tensors += [context.state.circulation, context.diagonal]
    for leaflet in context.state.passive_valves:
        tensors += [leaflet.q, leaflet.velocity]
    if context.right_areas is not None:
        tensors += [
            context.right_areas["borda_effective_area_m2_tv_pv"],
            context.right_areas["hydraulic_area_valid_tv_pv"],
            context.right_old_area,
        ]
    if context.override_areas is not None:
        tensors.append(context.override_areas)
    if contact is not None:
        # Refreshed by the contact update of every step (new tensors).
        tensors += [contact.pair_indices, contact.pair_active]
    return tensors


def _static_context(context, contact, statics):
    """Context and contact of the same structure whose tensors are the static buffers."""
    values = iter(statics)
    fluid = copy.copy(context.fluid)
    fluid.predicted_position, fluid.predicted_velocity = next(values), next(values)
    ops, inverse = [], []
    for op in context.ops:
        stiffness, wall, ports = next(values), next(values), next(values)
        inverse.append(next(values))
        # Fields the captured stages never read are dropped, so a read fails at capture.
        ops.append(
            dataclasses.replace(
                op,
                stiffness=stiffness,
                wall=wall,
                ports=ports,
                mean_basis=None,
                volume_m3=None,
                minimum_eigenvalue=None,
                gram_asymmetry=None,
            )
        )
    coefficients = tuple(next(values) for _ in context.old.coefficients)
    old = dataclasses.replace(
        context.old, coefficients=coefficients, flow_m3_s=next(values), kinetic_energy_j=None
    )
    circulation, diagonal = next(values), next(values)
    leaflets = tuple(
        dataclasses.replace(
            leaflet, q=next(values), velocity=next(values), accepted_local_pressure_pa=None
        )
        for leaflet in context.state.passive_valves
    )
    fluid.operators, fluid.inverse = tuple(ops), inverse
    fluid.previous_coefficients, fluid.factor, fluid.flow = coefficients, None, None
    right_areas = right_old_area = override_areas = None
    if context.right_areas is not None:
        borda, valid = next(values), next(values)
        right_areas = {
            "borda_effective_area_m2_tv_pv": borda,
            "hydraulic_area_valid_tv_pv": valid,
        }
        right_old_area = next(values)
    if context.override_areas is not None:
        override_areas = next(values)
    static_contact = None
    if contact is not None:
        static_contact = copy.copy(contact)
        static_contact.pair_indices, static_contact.pair_active = next(values), next(values)
        static_contact.matches = static_contact.pair_slave = None
    if next(values, None) is not None:
        raise RuntimeError("Coupling graph context layout differs")
    static = SimpleNamespace(
        fluid=fluid,
        ops=fluid.operators,
        old=old,
        state=SimpleNamespace(circulation=circulation, passive_valves=leaflets, mechanics=None),
        dt=context.dt,
        right_areas=right_areas,
        right_old_area=right_old_area,
        override_areas=override_areas,
        sensitivity=None,
        override_reference_pressure=None,
        diagnostic_only=context.diagnostic_only,
        old_tv_area=None,
        diagonal=diagonal,
    )
    return static, static_contact


def _capture(run, device, warmups=1):
    """(graph, outputs) of ``run`` captured on a side stream after eager warm-up."""
    capture_exclusion.quiesce("coupling.interface_graph")
    current = torch.cuda.current_stream(device)
    stream = torch.cuda.Stream(device=device)
    stream.wait_stream(current)
    with torch.cuda.stream(stream):
        for _ in range(warmups):
            run()
    current.wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    # Thread-local mode is kept; workers are idle here (capture_exclusion.quiesce above).
    with torch.cuda.graph(graph, stream=stream, capture_error_mode="thread_local"):
        outputs = run()
    current.wait_stream(stream)
    return graph, outputs


class _Entry:
    """Static buffers and graphs of one step structure."""

    def __init__(self, context, contact, tensors):
        self.statics = [torch.empty_like(t) for t in tensors]
        self.context, self.contact = _static_context(context, contact, self.statics)
        position = context.fluid.predicted_position
        self.device = position.device
        self.predictor = None
        # Predictor inputs.
        self.unknown = context.diagonal.new_empty(7)
        self.position = torch.empty_like(position)
        self.residual_norm = context.diagonal.new_empty(())
        self.scale = context.diagonal.new_empty(())
        self.host_values = torch.empty(4, dtype=torch.float64, pin_memory=True)
        self.event = torch.cuda.Event()
        # External-force inputs; one graph per mechanics object and pressure layout.
        self.boundary_position = torch.empty_like(position)
        self.boundary_flow = context.diagonal.new_empty(3)
        self.boundary_pressures = {}
        self.external = {}

    def capture_predictor(self, evaluate):
        context = copy.copy(self.context)
        context.fluid = copy.copy(self.context.fluid)
        mechanical = SimpleNamespace(position=self.position)

        def run():
            context.fluid.set_flow(self.unknown[4:] * 1e-6)
            interface, _ = evaluate(
                self.unknown,
                mechanical,
                None,
                predictor_leaflets=context.state.passive_valves,
                context=context,
            )
            values = torch.stack(
                (
                    interface.abs().max(),
                    self.residual_norm / self.scale,
                    torch.isfinite(interface).all().to(interface.dtype),
                    torch.isfinite(self.position).all().to(interface.dtype),
                )
            )
            return interface, values

        self.predictor = _capture(run, self.device)

    def capture_external(self, key, combined_type, mechanics, labels):
        fluid = copy.copy(self.context.fluid)
        fluid.flow = self.boundary_flow
        boundary = combined_type(self.contact, fluid)
        values = self.boundary_pressures[key]
        position = self.boundary_position

        def run():
            # Same operations as Mechanics._external_force on the eager inputs.
            pressures = {label: values[index] for index, label in enumerate(labels)}
            external = mechanics.pressure_force(position, pressures)
            return external + boundary.force(position)

        self.external[key] = _capture(run, self.device)


class _GraphedBoundary:
    """``CombinedFlowContact`` whose residual force sum replays a captured graph.

    ``Mechanics._external_force`` calls ``graph_external_force`` for the follower
    pressure plus boundary force. The result is the graph's static output, valid until
    the next evaluation: the Newmark residual consumes it before that. ``force`` and
    ``linearize`` stay eager.
    """

    def __init__(self, eager, graphs):
        self.eager, self.graphs = eager, graphs
        self.contact, self.fluid = eager.contact, eager.fluid

    def set_newmark_state(self, predicted_position, predicted_velocity, rate):
        hook = getattr(self.eager, "set_newmark_state", None)
        if hook is not None:
            hook(predicted_position, predicted_velocity, rate)

    def force(self, position):
        return self.eager.force(position)

    def linearize(self, position):
        return self.eager.linearize(position)

    def graph_external_force(self, mechanics, position, pressure_pa):
        return self.graphs.external_force(self.eager, mechanics, position, pressure_pa)


class StepGraphs:
    """Captured coarse-coupling stages, keyed by step structure."""

    def __init__(self):
        self._entries = {}
        self._active = None
        self.captures = 0
        self.replays = 0

    def bind(self, context, contact):
        """Copy this step's per-step tensors; False keeps every stage eager."""
        self._active = None
        if not _supported(context, contact):
            return False
        tensors = _context_tensors(context, contact)
        key = (
            float(context.dt),
            tuple(context.diagnostic_only),
            context.right_areas is None,
            context.override_areas is None,
            contact is None,
            tuple((tuple(t.shape), t.dtype, t.device) for t in tensors),
        )
        entry = self._entries.get(key)
        if entry is None:
            entry = self._entries[key] = _Entry(context, contact, tensors)
        for static, value in zip(entry.statics, tensors, strict=True):
            static.copy_(value)
        self._active = entry
        return True

    def boundary(self, eager):
        """Wrap this step's ``CombinedFlowContact`` (after ``bind``)."""
        return _GraphedBoundary(eager, self)

    def external_force(self, eager, mechanics, position, pressure_pa):
        """``pressure_force + boundary.force`` at ``position`` (static graph output)."""
        entry = self._active
        labels = tuple(pressure_pa)
        key = (id(mechanics), labels)
        entry.boundary_position.copy_(position)
        entry.boundary_flow.copy_(eager.fluid.flow)
        values = entry.boundary_pressures.get(key)
        if labels:
            stacked = torch.stack([pressure_pa[label] for label in labels])
            if values is None:
                values = entry.boundary_pressures[key] = torch.empty_like(stacked)
            values.copy_(stacked)
        elif values is None:
            values = entry.boundary_pressures[key] = position.new_empty(0)
        if key not in entry.external:
            entry.capture_external(key, type(eager), mechanics, labels)
            self.captures += 1
        graph, external = entry.external[key]
        graph.replay()
        self.replays += 1
        return external

    def predictor(self, evaluate, unknown, position, residual_norm, scale):
        """(interface residual clone, host decision values) at ``unknown``/``position``.

        ``evaluate`` is the eager evaluation function; it is called only to capture.
        """
        entry = self._active
        entry.unknown.copy_(unknown)
        entry.position.copy_(position)
        entry.residual_norm.copy_(residual_norm)
        entry.scale.copy_(scale)
        if entry.predictor is None:
            entry.capture_predictor(evaluate)
            self.captures += 1
        graph, (interface, values) = entry.predictor
        graph.replay()
        self.replays += 1
        entry.host_values.copy_(values, non_blocking=True)
        entry.event.record(torch.cuda.current_stream(entry.device))
        interface = interface.clone()
        entry.event.synchronize()
        return interface, entry.host_values.tolist()


_PINNED = {}
_CONSTANTS = {}


def host_list(values):
    """``values.detach().cpu().tolist()`` through a pinned copy plus event on CUDA."""
    if not values.is_cuda:
        return values.detach().cpu().tolist()
    key = (values.device, values.dtype, values.numel())
    cached = _PINNED.get(key)
    if cached is None:
        cached = _PINNED[key] = (
            torch.empty(values.numel(), dtype=values.dtype, pin_memory=True),
            torch.cuda.Event(),
        )
    buffer, event = cached
    buffer.copy_(values.detach().reshape(-1), non_blocking=True)
    event.record(torch.cuda.current_stream(values.device))
    event.synchronize()
    return buffer.view(values.shape).tolist()


def device_constant(reference, values):
    """``reference.new_tensor(values)``, cached per device and value on CUDA."""
    if not reference.is_cuda:
        return reference.new_tensor(values)
    key = (reference.device, reference.dtype, tuple(values))
    constant = _CONSTANTS.get(key)
    if constant is None:
        constant = _CONSTANTS[key] = reference.new_tensor(values)
    return constant
