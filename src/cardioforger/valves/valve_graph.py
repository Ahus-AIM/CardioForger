"""Optional CUDA graph replay of unchanged passive valve mechanics.

Only the runner's fixed input/output buffers and graph are cached. Accepted q/v
histories are supplied on every call and returned as independent clones. This
cache is deliberately absent from checkpoints; reconstruct it after restoring
the physical states. Host acceptance of returned device diagnostics is the
caller's responsibility, exactly as for the eager mechanical model.
"""

import hashlib
import json
import math
import time

import torch

from cardioforger.core import capture_exclusion
from cardioforger.valves.passive_valves import PassiveValveState


class PassiveValveGraphRunner:
    """Capture fixed models/layout/timestep; replay variable supports and loads.

    Optional per-model source poses prepare the same fixed context buffers on
    CUDA. This allows AV/MV midpoint forcing while retaining TV endpoint forcing.
    No source pose is selected by a rendering or circulation opening scalar.
    """

    def __init__(
        self,
        models,
        dt_s,
        *,
        source_position=None,
        pressures_pa=None,
        model_positions=None,
        warmups=2,
    ):
        if type(warmups) is not int or warmups not in (1, 2):
            raise ValueError("Valve graph warmups must be 1 or 2")
        self.warmups = warmups
        capture_exclusion.quiesce("valves.valve_graph")
        if model_positions is not None and source_position is None:
            raise ValueError("Explicit per-model poses require the common source layout input")
        self.models = tuple(models)
        if not self.models or not math.isfinite(dt_s) or not 0 < dt_s <= 0.001:
            raise ValueError("CUDA valve graph requires models and timestep <=1 ms")
        self.device = self.models[0].device
        if self.device.type != "cuda" or any(
            model.device != self.device or model.dtype != torch.float64 for model in self.models
        ):
            raise ValueError("Valve graph requires float64 models on one CUDA device")
        self.dt_s = dt_s
        self.identity = self._identity()
        self.source = self.models[0].reference_source.detach().clone()
        self.pressures = self.source.new_zeros(len(self.models))
        self.input_states = tuple(model.initial_state() for model in self.models)
        # cuSOLVER's 3x3 SVD cannot be captured on the supported Torch/CUDA
        # stack. Preserve the exact eager Kabsch frame on CUDA, outside capture;
        # only copy its small result into fixed graph buffers. Replay timings
        # must include this preparation rather than omit it as a warm cache.
        self.contexts = tuple(
            tuple(value.detach().clone() for value in model._context(self.source))
            for model in self.models
        )
        if source_position is not None:
            self._copy_inputs(
                self.input_states, source_position, self.pressures, model_positions=model_positions
            )
        if pressures_pa is not None:
            self.pressures.copy_(
                torch.as_tensor(pressures_pa, device=self.device, dtype=torch.float64)
            )
        self.output_states, self.output_diagnostics = (), ()

        def evaluate():
            outputs = tuple(
                model.advance(
                    state,
                    self.dt_s,
                    self.source,
                    self.pressures[index],
                    _prepared_context=self.contexts[index],
                )
                for index, (model, state) in enumerate(
                    zip(self.models, self.input_states, strict=True)
                )
            )
            self.output_states = tuple(output[0] for output in outputs)
            self.output_diagnostics = tuple(output[1] for output in outputs)

        start = time.perf_counter()
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(self.warmups):
                    evaluate()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self.graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(self.graph, stream=stream):
                evaluate()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        self.capture_seconds = time.perf_counter() - start

    def _identity(self):
        encoded = json.dumps(
            [model.configuration_metadata for model in self.models],
            sort_keys=True,
            allow_nan=False,
        ).encode()
        return hashlib.sha256(encoded).hexdigest()

    def _copy_inputs(self, states, source_position, pressures_pa, *, model_positions=None):
        if not isinstance(states, (tuple, list)) or len(states) != len(self.models):
            raise ValueError("Valve graph histories differ from captured layout")
        if not isinstance(pressures_pa, torch.Tensor):
            raise ValueError("Valve graph pressures must be a device tensor")
        if (
            pressures_pa.shape != self.pressures.shape
            or pressures_pa.dtype != torch.float64
            or pressures_pa.device != self.device
        ):
            raise ValueError("Valve graph pressure layout/device differs from capture")
        if model_positions is None:
            model_positions = (source_position,) * len(self.models)
        else:
            self.models[0]._validate_inputs(states[0], source_position)
        if not isinstance(model_positions, (tuple, list)) or len(model_positions) != len(
            self.models
        ):
            raise ValueError("One explicit source pose per captured valve required")
        for model, state, buffer, context, model_position in zip(
            self.models, states, self.input_states, self.contexts, model_positions, strict=True
        ):
            model._validate_inputs(state, model_position)
            buffer.q.copy_(state.q)
            buffer.velocity.copy_(state.velocity)
            prepared = model._context(model_position)
            for target, value in zip(context, prepared, strict=True):
                target.copy_(value)
        self.source.copy_(source_position)
        self.pressures.copy_(pressures_pa)

    def advance(self, states, dt_s, source_position, pressures_pa, *, model_positions=None):
        if dt_s != self.dt_s:
            raise ValueError("Valve graph timestep differs; rebuild the graph")
        if self._identity() != self.identity:
            raise ValueError("Valve graph mechanical/geometry identity changed; rebuild")
        self._copy_inputs(states, source_position, pressures_pa, model_positions=model_positions)
        self._replay()
        # Replay will overwrite graph outputs next time. Accepted state and
        # observer reports therefore always own separate storage.
        updated = tuple(
            PassiveValveState(state.q.clone(), state.velocity.clone())
            for state in self.output_states
        )
        diagnostics = tuple(
            {name: value.clone() for name, value in report.items()}
            for report in self.output_diagnostics
        )
        return updated, diagnostics

    def _replay(self):
        self.graph.replay()

    @property
    def configuration_metadata(self):
        return {
            "runner": "passive-valve-cuda-graph-v1",
            "model_identity": self.identity,
            "timestep_s": self.dt_s,
            "warmup_evaluations": self.warmups,
            "layout": [
                {"dofs": model.dofs, "source_nodes": len(model.reference_source)}
                for model in self.models
            ],
            "checkpoint_policy": "Physical q/velocity only; graph and buffers are rebuilt",
            "support_context": (
                "Eager CUDA Kabsch (device Jacobi rotation) before replay; included in timing"
            ),
        }


class PassiveValveIterationGraphRunner(PassiveValveGraphRunner):
    """``advance`` as small graphs replayed in its loop structure (production runner).

    Graphs: begin, internal-step predictor, ONE Newton iteration, internal-step end,
    end. A replay runs begin, then per internal step the predictor, the iteration
    graph ``newton_iterations`` times and the step end, then end. Capture runs every
    captured operation eagerly ``warmups + 1`` times, so capturing one Newton
    iteration instead of all of them makes a first use cheap (finer-step retries:
    4 or 8 internal steps of 12 iterations), and the short guarded and the full
    Newton budgets share one runner. Same operations and data flow as
    ``PassiveValveModel.advance``; iterates and accumulators stay in fixed device
    buffers between replays. With ``parallel`` the valves are graph branches.
    """

    def __init__(
        self,
        models,
        dt_s,
        *,
        source_position=None,
        pressures_pa=None,
        model_positions=None,
        warmups=2,
        parallel=False,
    ):
        if type(warmups) is not int or warmups not in (1, 2):
            raise ValueError("Valve graph warmups must be 1 or 2")
        self.warmups = warmups
        capture_exclusion.quiesce("valves.valve_graph")
        if model_positions is not None and source_position is None:
            raise ValueError("Explicit per-model poses require the common source layout input")
        self.models = tuple(models)
        if not self.models or not math.isfinite(dt_s) or not 0 < dt_s <= 0.001:
            raise ValueError("CUDA valve graph requires models and timestep <=1 ms")
        self.device = self.models[0].device
        if self.device.type != "cuda" or any(
            model.device != self.device or model.dtype != torch.float64 for model in self.models
        ):
            raise ValueError("Valve graph requires float64 models on one CUDA device")
        counts = {math.ceil(dt_s / model.options.max_internal_dt_s) for model in self.models}
        if len(counts) != 1:
            raise ValueError("Iteration graphs require one internal step count for all valves")
        self.dt_s = dt_s
        self.count = counts.pop()
        self.h = dt_s / self.count
        self.identity = self._identity()
        self.source = self.models[0].reference_source.detach().clone()
        self.pressures = self.source.new_zeros(len(self.models))
        self.input_states = tuple(model.initial_state() for model in self.models)
        self.contexts = tuple(
            tuple(value.detach().clone() for value in model._context(self.source))
            for model in self.models
        )
        if source_position is not None:
            self._copy_inputs(
                self.input_states, source_position, self.pressures, model_positions=model_positions
            )
        if pressures_pa is not None:
            self.pressures.copy_(
                torch.as_tensor(pressures_pa, device=self.device, dtype=torch.float64)
            )
        n = len(self.models)
        self.carry, self.work = [None] * n, [None] * n
        self.output_states, self.output_diagnostics = [None] * n, [None] * n

        def begin(i):
            self.carry[i] = self.models[i]._advance_begin(
                self.input_states[i],
                self.dt_s,
                self.source,
                self.pressures[i],
                _prepared_context=self.contexts[i],
            )[2]

        def predictor(i):
            self.work[i] = self.models[i]._internal_step_begin(
                self.carry[i], self.contexts[i], self.pressures[i], self.h
            )

        def iteration(i):
            updated = self.models[i]._newton_iteration(
                self.work[i], self.contexts[i], self.pressures[i], self.h
            )
            for name in ("q", "linear_solve_ok"):
                self.work[i][name].copy_(updated[name])

        def step_end(i):
            updated = self.models[i]._internal_step_end(
                self.work[i], self.contexts[i], self.pressures[i], self.h
            )
            for name in self.models[i]._CARRY:
                if updated[name] is not self.carry[i][name]:
                    self.carry[i][name].copy_(updated[name])

        def end(i):
            state, report = self.models[i]._advance_end(
                self.carry[i], self.contexts[i], self.pressures[i], self.count
            )
            self.output_states[i], self.output_diagnostics[i] = state, report

        branches = (
            [torch.cuda.Stream(device=self.device) for _ in self.models[1:]] if parallel else []
        )

        def run(phase):
            if not branches:
                for i in range(n):
                    phase(i)
                return
            current = torch.cuda.current_stream(self.device)
            for branch in branches:
                branch.wait_stream(current)
            for i in range(n):
                with torch.cuda.stream(current if i == 0 else branches[i - 1]):
                    phase(i)
            for branch in branches:
                current.wait_stream(branch)

        self.phases = (begin, predictor, iteration, step_end, end)
        start = time.perf_counter()
        with torch.cuda.device(self.device):
            stream = torch.cuda.Stream(device=self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):
                for _ in range(self.warmups):
                    for phase in self.phases:
                        run(phase)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
            self.graphs = []
            for phase in self.phases:
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=stream):
                    run(phase)
                self.graphs.append(graph)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            torch.cuda.synchronize(self.device)
        self.output_states = tuple(self.output_states)
        self.output_diagnostics = tuple(self.output_diagnostics)
        self.newton_iterations = self.models[0].options.newton_iterations
        self.capture_seconds = time.perf_counter() - start

    def advance(
        self,
        states,
        dt_s,
        source_position,
        pressures_pa,
        *,
        model_positions=None,
        newton_iterations=None,
    ):
        """Replay with ``newton_iterations`` per internal step (default: the models')."""
        self.newton_iterations = (
            self.models[0].options.newton_iterations
            if newton_iterations is None
            else newton_iterations
        )
        return super().advance(
            states, dt_s, source_position, pressures_pa, model_positions=model_positions
        )

    def _replay(self):
        begin, predictor, iteration, step_end, end = self.graphs
        begin.replay()
        for _ in range(self.count):
            predictor.replay()
            for _ in range(self.newton_iterations):
                iteration.replay()
            step_end.replay()
        end.replay()

    @property
    def configuration_metadata(self):
        return {
            **super().configuration_metadata,
            "runner": "passive-valve-cuda-graph-iteration-v1",
            "internal_steps_per_replay": self.count,
        }
