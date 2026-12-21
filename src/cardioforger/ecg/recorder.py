"""Passive tentative ECG samples, explicit native clocks, atomic boundary exports."""

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.diagnostics.gpu_profile import region
from cardioforger.ecg.leads import LEADS, twelve_leads

TICKS_PER_SECOND = 10_000_000_000


def ticks(seconds):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("ECG times must be finite and nonnegative")
    value = round(seconds * TICKS_PER_SECOND)
    if abs(value / TICKS_PER_SECOND - seconds) > 2e-12:
        raise ValueError("ECG time must align with native1e-10-second clock ticks")
    return value


class ECGRecorder:
    def __init__(
        self,
        projector,
        *,
        source_identity,
        start_time_s,
        native_dt_s,
        sample_period_s=0.001,
        sampling_origin_s=0.0,
        capacity=4096,
        clock_mode="upstream",
        time_origin_s=0.0,
        acceptance_policy="production",
    ):
        self.projector = projector
        self.source_identity = dict(source_identity)
        if not self.source_identity or not acceptance_policy:
            raise ValueError(
                "Explicit source run/checkpoint identity and acceptance policy required"
            )
        if clock_mode not in ("upstream", "endpoint"):
            raise ValueError("Unsupported ECG electrical clock mode")
        self.native_tick = ticks(native_dt_s)
        self.period_tick = ticks(sample_period_s)
        self.origin_tick = ticks(sampling_origin_s)
        self.electrical_origin_tick = ticks(time_origin_s)
        self.accepted_tick = ticks(start_time_s)
        if (
            self.native_tick <= 0
            or self.period_tick < self.native_tick
            or self.period_tick % self.native_tick
        ):
            raise ValueError("ECG output period must be an integer multiple of native EP dt")
        if (self.origin_tick - self.electrical_origin_tick) % self.native_tick:
            raise ValueError("ECG sampling origin must align with native electrical ticks")
        if (self.accepted_tick - self.electrical_origin_tick) % self.native_tick:
            raise ValueError("ECG segment start must align with actual electrical clock")
        if not isinstance(capacity, int) or isinstance(capacity, bool) or capacity < 1:
            raise ValueError("Positive bounded ECG buffer capacity required")
        self.next_tick = (
            self.origin_tick
            + max(0, (self.accepted_tick - self.origin_tick) // self.period_tick + 1)
            * self.period_tick
        )
        self.clock = {
            "mode": clock_mode,
            "native_tick": self.native_tick,
            "period_tick": self.period_tick,
            "sampling_origin_tick": self.origin_tick,
            "electrical_origin_tick": self.electrical_origin_tick,
        }
        self.acceptance_policy = acceptance_policy
        self.segment_start_tick = self.accepted_tick
        self.buffer = torch.empty(
            (capacity, 8), device=projector.weights.device, dtype=projector.weights.dtype
        )
        self.times = []
        self.committed = 0
        self.active = False
        self.chunks = []
        self._manifest = None

    def begin_attempt(self, accepted_electrical_time_s):
        if self.active or ticks(accepted_electrical_time_s) != self.accepted_tick:
            raise ValueError("ECG attempt must begin at its exact committed electrical endpoint")
        self.active = True
        self.begin_next_tick = self.next_tick
        self.last_observed_tick = self.accepted_tick

    def preflight_attempt(self, accepted_electrical_time_s, maximum_duration_s):
        """Reserve bounded space BEFORE any source voltage/time can be changed."""
        start = ticks(accepted_electrical_time_s)
        if self.active or start != self.accepted_tick:
            raise ValueError("ECG preflight requires the committed source endpoint")
        duration = ticks(maximum_duration_s)
        # Upstream's first interval may include one additional native update.
        end = start + duration + self.native_tick
        required = max(0, (end - self.next_tick) // self.period_tick + 1)
        if len(self.times) + required > len(self.buffer):
            raise BufferError("ECG capacity preflight failed before physical advance; flush first")

    def is_sample_time(self, electrical_time_s):
        """Whether an update ending at this native time lies on the sampling grid."""
        return (ticks(electrical_time_s) - self.origin_tick) % self.period_tick == 0

    def observe(self, voltage_v, actual_electrical_time_s):
        if not self.active:
            raise ValueError("ECG samples must belong to an explicit tentative attempt")
        tick = ticks(actual_electrical_time_s)
        if tick - self.last_observed_tick != self.native_tick:
            raise ValueError(
                "ECG observer must see every completed native EP update; no duplicate/gap"
            )
        self.last_observed_tick = tick
        if tick > self.next_tick:
            raise ValueError(
                "A scheduled ECG sample was missed; voltage interpolation is unsupported"
            )
        if tick != self.next_tick:
            return
        if len(self.times) >= len(self.buffer):
            raise BufferError("ECG device buffer full; flush at an accepted output boundary")
        self.buffer[len(self.times)].copy_(self.projector.project(voltage_v))
        self.times.append(tick)
        self.next_tick += self.period_tick

    def commit_attempt(self, accepted_electrical_time_s):
        if not self.active or ticks(accepted_electrical_time_s) != self.last_observed_tick:
            raise ValueError("ECG commit must match the actual completed electrical endpoint")
        self.committed = len(self.times)
        self.accepted_tick = self.last_observed_tick
        self.active = False

    def rollback_attempt(self):
        if not self.active:
            raise ValueError("No tentative ECG attempt to roll back")
        del self.times[self.committed :]
        self.next_tick = self.begin_next_tick
        self.active = False

    def flush(self, output, *, checkpoint_sha256=None):
        """Only this explicit reporting boundary copies waveforms to the host."""
        if self.active:
            raise ValueError("Tentative ECG samples cannot be published")
        output = Path(output)
        output.mkdir(parents=True, exist_ok=True)
        manifest_path = output / "manifest.json"
        if manifest_path.exists() and self._manifest is None:
            raise ValueError("Existing ECG output requires explicit resume validation")
        if self.committed:
            name = f"chunk-{len(self.chunks):06d}.npz"
            values = self.buffer[: self.committed].detach().cpu().numpy().copy()
            times = np.asarray(self.times, dtype=np.int64) / TICKS_PER_SECOND
            path = output / name
            with path.with_suffix(".partial").open("wb") as stream:
                np.savez(stream, time_s=times, independent_v=values, leads_v=twelve_leads(values))
            path.with_suffix(".partial").replace(path)
            csv_path = path.with_suffix(".csv")
            csv_temporary = csv_path.with_suffix(".partial")
            np.savetxt(
                csv_temporary,
                np.column_stack((times, twelve_leads(values) * 1000)),
                delimiter=",",
                header="time_s," + ",".join(name + "_mV" for name in LEADS),
                comments="",
            )
            csv_temporary.replace(csv_path)
            chunk = {
                "path": name,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "samples": len(times),
                "first_tick": self.times[0],
                "last_tick": self.times[-1],
            }
            chunks = [*self.chunks, chunk]
        else:
            chunks = list(self.chunks)
        manifest = {
            "schema": 1,
            "physical_checkpoint_sha256": checkpoint_sha256,
            "prepared_hash": self.projector.prepared_hash,
            "projection_precision": str(self.projector.weights.dtype).removeprefix("torch."),
            "source_identity": self.source_identity,
            "clock": self.clock,
            "acceptance_policy": self.acceptance_policy,
            "segment_start_tick": self.segment_start_tick,
            "accepted_tick": self.accepted_tick,
            "next_tick": self.next_tick,
            "chunks": chunks,
            "units": "lossless arrays volts; CSV millivolts; no filtering/lead normalization",
            "fixed_geometry": True,
            "synthetic_uncalibrated": True,
        }
        temporary = manifest_path.with_suffix(".partial")
        temporary.write_text(json.dumps(manifest, indent=2, allow_nan=False))
        temporary.replace(manifest_path)
        self.chunks = chunks
        self._manifest = manifest
        self.times.clear()
        self.committed = 0
        return manifest

    @classmethod
    def resume(cls, projector, output, *, checkpoint_sha256=None, **options):
        output = Path(output)
        manifest = json.loads((output / "manifest.json").read_text())
        recorder = cls(projector, **options)
        if (
            checkpoint_sha256 is not None
            and manifest.get("physical_checkpoint_sha256") != checkpoint_sha256
        ):
            raise ValueError("ECG resume mismatch: physical checkpoint hash")
        for key, value in (
            ("prepared_hash", projector.prepared_hash),
            ("projection_precision", str(projector.weights.dtype).removeprefix("torch.")),
            ("source_identity", recorder.source_identity),
            ("clock", recorder.clock),
            ("acceptance_policy", recorder.acceptance_policy),
            ("accepted_tick", recorder.accepted_tick),
        ):
            if manifest.get(key) != value:
                raise ValueError(f"ECG resume mismatch: {key}")
        if {p.name for p in output.glob("chunk-*.npz")} != {c["path"] for c in manifest["chunks"]}:
            raise ValueError("ECG output contains orphan/stale chunks")
        previous = None
        for chunk in manifest["chunks"]:
            path = output / chunk["path"]
            if hashlib.sha256(path.read_bytes()).hexdigest() != chunk["sha256"]:
                raise ValueError("ECG output chunk checksum differs")
            with np.load(path, allow_pickle=False) as values:
                actual = np.rint(values["time_s"] * TICKS_PER_SECOND).astype(np.int64)
                if (
                    len(actual) != chunk["samples"]
                    or actual[0] != chunk["first_tick"]
                    or actual[-1] != chunk["last_tick"]
                ):
                    raise ValueError("ECG output timestamps differ from its cursor")
                if (np.diff(actual) != recorder.period_tick).any() or (
                    previous is not None and actual[0] - previous != recorder.period_tick
                ):
                    raise ValueError("ECG output contains duplicate/gapped samples")
                previous = actual[-1]
        if previous is not None and previous >= manifest["next_tick"]:
            raise ValueError("ECG resume cursor overlaps published samples")
        if manifest["next_tick"] != recorder.next_tick:
            raise ValueError("ECG resume next-sample cursor differs")
        recorder.segment_start_tick = manifest["segment_start_tick"]
        recorder.chunks = manifest["chunks"]
        recorder._manifest = manifest
        return recorder


def record_accepted_step(heart, state, recorder, **step_options):
    """Scoped opt-in adapter around the existing public acceptance/retry path.

    Each internal advance starts a fresh tentative recording. Only the public
    step's successful return commits. Call outside warmup/graph capture. This
    adapter does not change any physical tensor, budget or acceptance decision.
    It is for a single runner, not concurrent calls on the same heart instance.
    """
    recorder.projector.validate_source(heart.electrical)
    duration = step_options.get("dt") or getattr(heart, "mechanical_dt_seconds", 0.001)
    recorder.preflight_attempt(heart.electrical.time_seconds, duration)
    original_step, original_advance = heart.electrical.step, heart.advance
    had_step, had_advance = "step" in vars(heart.electrical), "advance" in vars(heart)

    def observed_step(*args, **kwargs):
        result = original_step(*args, **kwargs)
        with region("ecg.observe"):
            recorder.observe(heart.electrical.voltage, heart.electrical.time_seconds)
        return result

    def attempted_advance(*args, **kwargs):
        if recorder.active:
            recorder.rollback_attempt()
        recorder.begin_attempt(heart.electrical.time_seconds)
        return original_advance(*args, **kwargs)

    heart.electrical.step, heart.advance = observed_step, attempted_advance
    # One tentative recording spans one full-size attempt: the half-step retry of a rejected step
    # (two accepted half steps) cannot be recorded, so a rejected step stays rejected here.
    heart.half_step_retry_excluded = True
    # Electrical pipeline: a speculative EP interval computed during the previous step
    # stores voltages at sample ticks and replays every native update here.
    pipeline = getattr(heart, "ep_pipeline", None)
    if pipeline is not None:

        def replayed(voltage, time_s):
            with region("ecg.observe"):
                recorder.observe(voltage, time_s)

        pipeline.observer = replayed
        pipeline.sample_filter = recorder.is_sample_time
    try:
        result = heart.step(state, **step_options)
        recorder.commit_attempt(heart.electrical.time_seconds)
        return result
    except Exception:
        if recorder.active:
            recorder.rollback_attempt()
        raise
    finally:
        heart.half_step_retry_excluded = False
        if pipeline is not None:
            pipeline.observer = pipeline.sample_filter = None
        if had_step:
            heart.electrical.step = original_step
        else:
            del heart.electrical.step
        if had_advance:
            heart.advance = original_advance
        else:
            del heart.advance
