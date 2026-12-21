"""EP(n+1) beside the mechanics of step n: validated speculative electrical pipeline.

Semantics kept: outside ``CoupledHeart.advance`` the live EP object always holds the
accepted EP state, exactly as without the pipeline. Before the mechanics of step n reach
acceptance, the worker is joined, the speculative EP(n+1) state is copied into a stash and
the EP(n) state captured before the launch is copied back, so acceptance health checks,
feedback flags, reports, ECG/voltage output and checkpoints see EP(n). The next step
copies the stash back instead of recomputing; ECG samples taken during the speculative
interval are replayed to the recorder in their native order at that point. Graph and
solver buffers keep their identities (in-place copies), so captured graphs stay valid.
"""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import torch

from cardioforger.core import capture_exclusion
from cardioforger.diagnostics.gpu_profile import region

# Largest accepted max-element |F(predicted) - F(accepted)|_F (and fibre-stretch difference):
# the size of the one-step feedback lag the sequential scheme itself has in its worst element.
TOLERANCE = 3e-2


def applies(heart):
    """The pipeline runs for every coupled CUDA heart with mechano-electric feedback."""
    electrical = getattr(heart, "electrical", None)
    device = getattr(electrical, "device", None)
    return (
        getattr(heart, "feedback", None) is not None
        and device is not None
        and torch.device(device).type == "cuda"
    )


@dataclass
class _Speculation:
    time_s: float
    dt: float
    position: torch.Tensor
    before: object
    future: object = None
    done: object = None
    samples: list = field(default_factory=list)
    after: object = None
    result_time_s: float | None = None
    result_position: torch.Tensor | None = None
    versions: list = field(default_factory=list)
    metric: torch.Tensor | None = None
    metric_ready: object = None
    error: str | None = None
    sampled: bool = False


class ElectricalPipeline:
    """Single-heart controller; install once, close from the runner's ``finally``."""

    def __init__(self, heart, *, tolerance=TOLERANCE):
        if getattr(heart, "feedback", None) is None:
            raise ValueError("The electrical pipeline needs mechano-electric feedback")
        if getattr(heart, "ep_pipeline", None) is not None:
            raise ValueError("Electrical pipeline is already installed")
        device = heart.electrical.device
        if device.type != "cuda":
            raise ValueError("The electrical pipeline requires CUDA")
        self.tolerance = float(tolerance)
        if not self.tolerance > 0:
            raise ValueError("Pipeline tolerance must be positive")
        self._heart = heart
        self._device = device
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cardiac-ep")
        self._restore = []
        self._stream = torch.cuda.Stream(device=device)
        self._raise_main_priority(heart)
        # Created once: event creation can block behind another thread's copy.
        self._events = [torch.cuda.Event() for _ in range(4)]
        self._event_index = 0
        self._metric_host = torch.zeros(4, dtype=torch.float64, pin_memory=True)
        self._sample_buffers = []
        self._active = None
        self._pending = None
        self._closed = False
        self.observer = None
        self.sample_filter = None
        self.counts = {
            "launched": 0,
            "committed": 0,
            "recomputed_tolerance": 0,
            "discarded_other": 0,
            "worker_failures": 0,
            "not_launched": 0,
        }
        self.last_report = None
        self._step_report = None
        heart.ep_pipeline = self
        capture_exclusion.register(self, self._running)

    def _running(self):
        """The worker's future while its interval is active (capture_exclusion)."""
        spec = self._active
        return None if spec is None else spec.future

    def _raise_main_priority(self, heart):
        """Main thread and shell worker on high-priority streams; EP stays lowest.

        The main stream is created *blocking*, so stray legacy-default-stream work keeps
        its implicit ordering with it exactly as with the legacy default stream.
        """
        from cuda.bindings import runtime

        from cardioforger.solvers.linear_termination import _check

        _, greatest = _check(runtime.cudaDeviceGetStreamPriorityRange())
        handle = _check(runtime.cudaStreamCreateWithPriority(runtime.cudaStreamDefault, greatest))
        main = torch.cuda.ExternalStream(int(handle), device=self._device)
        previous = torch.cuda.current_stream(self._device)
        torch.cuda.synchronize(self._device)
        torch.cuda.set_stream(main)
        self._main_stream_handle = handle

        def restore():
            # The stream is not destroyed: tensors freed at interpreter exit may still
            # record events on it.
            torch.cuda.synchronize(self._device)
            torch.cuda.set_stream(previous)

        self._restore.append(restore)
        overlap = getattr(heart, "shell_overlap", None)
        if overlap is not None and overlap._future is None:
            overlap._stream = torch.cuda.Stream(device=self._device, priority=greatest)
        self.priority = int(greatest)

    # ---- helpers -------------------------------------------------------------------
    def _event(self):
        event = self._events[self._event_index % len(self._events)]
        self._event_index += 1
        return event

    @staticmethod
    def _solvers(ep):
        tissue = getattr(ep, "_conditional_diffusion", None)
        conduction = getattr(ep, "conduction", None)
        cable = getattr(getattr(conduction, "_conditional_diffusion", None), "graph", None)
        return [solver for solver in (tissue, cable) if solver is not None]

    def _snapshot(self, heart):
        """Interval-boundary EP state (no operators: they are rebuilt from positions)."""
        from cardioforger.coupling.coupled import _StepSnapshot

        ep = heart.electrical
        snapshot = _StepSnapshot()
        heart._capture_electrical(snapshot, operators=False)
        conduction = getattr(ep, "conduction", None)
        if conduction is not None and hasattr(conduction, "diffusion_iterations"):
            snapshot.capture(conduction, ("diffusion_iterations",))
        snapshot.capture(heart.feedback.assembler, ("invalid_elements", "_mass_initialized"))
        for solver in self._solvers(ep):
            snapshot.capture(solver, ("replay_count", "audit_failures"))
            inner = getattr(solver, "inner", None)
            if inner is not None and hasattr(inner, "increment"):
                snapshot.capture(inner, ("increment", "previous_increment"))
        return snapshot

    @staticmethod
    def _versions(snapshot):
        return [
            (owner, name, original, original._version)
            for owner, name, present, original, _ in snapshot.attributes
            if present and isinstance(original, torch.Tensor)
        ]

    @staticmethod
    def _unchanged(versions):
        return all(
            getattr(owner, name, None) is original and original._version == version
            for owner, name, original, version in versions
        )

    @staticmethod
    def _predict(state, dt):
        """Constant-velocity predictor x + dt v of the accepted end-of-step position.

        Smaller worst-element errors than the Newmark predictor, because the accepted
        accelerations alternate from step to step (results-overlap.md).
        """
        mechanics = state.mechanics
        return mechanics.position + dt * mechanics.velocity

    def _metric(self, heart, predicted, actual):
        """[max |dF|_F, max |d fiber stretch|, max |dx| m] between the two positions."""
        case = heart.case
        difference = predicted - actual
        gradient = torch.einsum("eai,eaj->eij", difference[case.cells], case.gradient)
        stretch = (heart.stretch(predicted) - heart.stretch(actual)).abs().max()
        return torch.stack(
            (
                torch.linalg.matrix_norm(gradient).max(),
                stretch,
                torch.linalg.vector_norm(difference, dim=1).max(),
            )
        )

    # ---- step hooks ----------------------------------------------------------------
    def take(self, heart, state, dt):
        """At the start of an advance: commit a validated EP interval, else return False."""
        spec, self._pending = self._pending, None
        report = {"speculated": spec is not None}
        self._step_report = report
        if spec is None:
            return False
        reason = None
        if spec.after is None:
            reason = spec.error or "worker_failed"
        elif (
            float(state.time_s) != spec.result_time_s
            or state.mechanics.position is not spec.result_position
            or float(dt) != spec.dt
        ):
            reason = "different_accepted_state"
        elif not self._unchanged(spec.versions):
            reason = "foreign_ep_write"
        elif self.observer is None and any(buffer is not None for _, buffer in spec.samples):
            reason = "no_ecg_observer"
        elif self.observer is not None and not spec.sampled:
            reason = "no_ecg_samples"
        values = None
        if spec.metric is not None:
            spec.metric_ready.synchronize()
            values = self._metric_host[:3].tolist()
            report["feedback_metric"] = {
                "max_deformation_gradient_difference": values[0],
                "max_fiber_stretch_difference": values[1],
                "max_position_difference_m": values[2],
            }
        if reason is None:
            if not all(math.isfinite(value) for value in values):
                reason = "nonfinite_metric"
            elif max(values[0], values[1]) > self.tolerance:
                reason = "tolerance"
        if reason is not None:
            report["committed"] = False
            report["reason"] = reason
            key = "recomputed_tolerance" if reason == "tolerance" else "discarded_other"
            self.counts[key] += 1
            return False
        with region("ep.pipeline.commit"):
            spec.after.restore()
        self.counts["committed"] += 1
        report["committed"] = True
        observer = self.observer
        if observer is not None:
            # Native-order replay of the speculative interval's updates (ECG samples).
            for time_s, buffer in spec.samples:
                observer(buffer, time_s)
        return True

    def eligible(self, heart, dt):
        overlap = getattr(heart, "shell_overlap", None)
        if overlap is not None and getattr(overlap, "serial_interval", False):
            return "shell_capture_interval"
        if getattr(heart, "last_step_retry_count", 0):
            # A retried attempt runs with raised solver budgets whose graphs are captured
            # on first use; it stays sequential rather than wait for the worker each time.
            return "retry_attempt"
        if self._closed:
            return "closed"
        return None

    def launch(self, heart, state, dt):
        """After this step's calcium mapping: EP(n+1) on the side stream from a worker."""
        if self._active is not None:
            raise RuntimeError("A speculative EP interval is still active")
        report = self._step_report if self._step_report is not None else {}
        self._step_report = report
        reason = self.eligible(heart, dt)
        if reason is not None:
            report["launched"] = False
            report["not_launched_reason"] = reason
            self.counts["not_launched"] += 1
            return
        ep = heart.electrical
        producer = torch.cuda.current_stream(self._device)
        with region("ep.pipeline.launch"):
            position = self._predict(state, float(dt))
            before = self._snapshot(heart)
            spec = _Speculation(
                time_s=float(state.time_s),
                dt=float(dt),
                position=position,
                before=before,
            )
            spec.done = self._event()
            self._stream.wait_stream(producer)
            spec.future = self._executor.submit(self._worker, heart, ep, spec)
        self._active = spec
        self.counts["launched"] += 1
        report["launched"] = True

    def _worker(self, heart, ep, spec):
        filter_ = self.sample_filter
        spec.sampled = filter_ is not None
        samples = spec.samples
        buffers = self._sample_buffers

        def after_update():
            time_s = ep.time_seconds
            if filter_ is not None and filter_(time_s):
                index = sum(buffer is not None for _, buffer in samples)
                if index == len(buffers):
                    buffers.append(torch.empty_like(ep.voltage))
                buffer = buffers[index]
                buffer.copy_(ep.voltage)
                samples.append((time_s, buffer))
            else:
                samples.append((time_s, None))

        with (
            capture_exclusion.worker(),
            torch.cuda.device(self._device),
            torch.cuda.stream(self._stream),
            region("ep.pipeline.speculative"),
        ):
            with region("feedback.update"):
                heart.feedback.update(ep, spec.position)
            with region("ep.advance"):
                ep.advance(spec.dt, update=type(ep).step.__get__(ep), after_update=after_update)
            spec.done.record(self._stream)

    def _join(self, spec):
        """Wait for the worker (host) and order its device work before the main stream."""
        try:
            spec.future.result()
            error = None
        except BaseException as caught:
            error = caught
        consumer = torch.cuda.current_stream(self._device)
        if error is None:
            consumer.wait_event(spec.done)
        else:
            consumer.wait_stream(self._stream)
        return error

    def _worker_failure(self, error):
        """Count and log a worker error with its last frames; returns the short reason."""
        import traceback

        reason = f"worker_failed: {type(error).__name__}: {error}"
        self.counts["worker_failures"] += 1
        trace = "".join(traceback.format_exception(error, limit=-6))
        print(json.dumps({"ep_pipeline_worker_failure": reason, "traceback": trace}), flush=True)
        return reason

    def resolve(self, heart, result_state):
        """Before acceptance: stash EP(n+1), restore EP(n), queue the validation metric."""
        spec, self._active = self._active, None
        if spec is None:
            return
        with region("ep.pipeline.resolve"):
            error = self._join(spec)
            if error is not None:
                spec.before.restore()
                spec.error = self._worker_failure(error)
                self._pending = spec
                return
            spec.after = self._snapshot(heart)
            spec.before.restore()
            spec.versions = self._versions(spec.before)
            spec.result_time_s = float(result_state.time_s)
            spec.result_position = result_state.mechanics.position
            # Read at the next take(), long after it is complete: no stall here.
            metric = self._metric(heart, spec.position, result_state.mechanics.position)
            self._metric_host[:3].copy_(metric, non_blocking=True)
            spec.metric = metric
            spec.metric_ready = self._event()
            spec.metric_ready.record()
        self._pending = spec

    def abort(self, heart):
        """Exception inside the mechanics: drain the worker and drop its interval."""
        spec, self._active = self._active, None
        if spec is None:
            return
        error = self._join(spec)
        spec.before.restore()
        self.counts["discarded_other"] += 1
        if error is not None:
            # The worker's own error is often the cause of the main thread's exception.
            self._worker_failure(error)

    def discard(self):
        """Forget a stashed interval (live EP already holds the accepted state)."""
        if self._pending is not None:
            self._pending = None
            self.counts["discarded_other"] += 1

    def report(self):
        report, self._step_report = self._step_report, None
        if report is None:
            report = {"speculated": False}
        report = {**report, "counts": dict(self.counts)}
        self.last_report = report
        return report

    def metadata(self):
        return {
            "policy": "speculative EP(n+1) beside the mechanics of step n, validated",
            "tolerance": self.tolerance,
            "tolerance_quantity": (
                "max over mechanical elements of |F(predicted)-F(accepted)|_F and of the "
                "fibre-stretch difference"
            ),
            "predictor": "constant velocity x + dt v",
            "main_stream_priority": getattr(self, "priority", 0),
        }

    def close(self):
        if self._closed:
            return
        self._closed = True
        capture_exclusion.unregister(self)
        try:
            if self._active is not None:
                self.abort(self._heart)
            self._pending = None
        finally:
            self._executor.shutdown(wait=True)
            for restore in reversed(self._restore):
                restore()
            if getattr(self._heart, "ep_pipeline", None) is self:
                del self._heart.ep_pipeline

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as close_error:
            if error is None:
                raise
            error.add_note(f"Electrical pipeline cleanup also failed: {close_error!r}")
        return False
