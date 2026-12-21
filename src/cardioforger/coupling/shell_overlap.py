"""Overlap of lagged static shell work with the independent EP interval."""

from concurrent.futures import ThreadPoolExecutor

import torch

from cardioforger.components.shell_heart_valves import ShellHeartValves
from cardioforger.core import capture_exclusion
from cardioforger.diagnostics.gpu_profile import region

_MISSING = object()


class _ShellSnapshot:
    """Small device-only physical snapshots plus shallow immutable history lists."""

    def __init__(self, shell):
        self.shell = shell
        names = (
            "last_time_s",
            "elapsed_s",
            "snapshot_elapsed_s",
            "snapshot_rows",
            "snapshot_frames",
        )
        self.attributes = {name: getattr(shell, name, _MISSING) for name in names}
        self.rows = list(shell.rows)
        self.buffers = [(shell.areas, shell.areas.clone())]
        self.entries = []
        self.walls = []
        for entry in shell.valves.values():
            for name in ("x", "v", "pressure"):
                self.buffers.append((entry[name], entry[name].clone()))
            self.entries.append(
                (
                    entry,
                    entry.get("snapshot", _MISSING),
                    entry.get("wall_snapshot", _MISSING),
                    list(entry["frames"]),
                )
            )
            model = entry["shell"]
            if model.native_wall is not None:
                self.walls.append((model.native_wall, model.native_wall.state_dict()))
            fusion = model.commissural_fusion
            if fusion is not None:
                for name in ("last_impulse", "last_kinetic_work"):
                    value = getattr(fusion, name)
                    self.buffers.append((value, value.clone()))

    def restore(self):
        for target, value in self.buffers:
            target.copy_(value)
        for name, value in self.attributes.items():
            if value is _MISSING:
                if hasattr(self.shell, name):
                    delattr(self.shell, name)
            else:
                setattr(self.shell, name, value)
        self.shell.rows = self.rows
        for entry, snapshot, wall_snapshot, frames in self.entries:
            for name, value in (("snapshot", snapshot), ("wall_snapshot", wall_snapshot)):
                if value is _MISSING:
                    entry.pop(name, None)
                else:
                    entry[name] = value
            entry["frames"] = frames
        for wall, values in self.walls:
            wall.load_state_dict(values)


class LaggedShellOverlap:
    """Single-heart, single-producer controller and transparent area-override proxy."""

    @staticmethod
    def unsupported(heart):
        """Why ``heart`` cannot overlap its shells, or None when it can."""
        flow = getattr(heart, "coarse_flow", None)
        shell = getattr(flow, "area_override", None)
        if type(shell) is not ShellHeartValves:
            return "Shell overlap requires the exact fixed-frame ShellHeartValves model"
        if shell.device.type != "cuda":
            return "Shell overlap requires CUDA"
        if shell.papillary_follow is not None or shell.follows_heart_positions:
            return "Shell overlap excludes papillary-following shells"
        if getattr(flow, "override_area_coupling", "lagged") != "lagged":
            return "Shell overlap requires lagged area coupling"
        for entry in shell.valves.values():
            model = entry["shell"]
            if model.moving_supports:
                return "Shell overlap excludes moving supports"
            if model.native_wall is not None and bool((model.native_wall.velocities != 0).any()):
                return "Shell overlap requires a stationary prescribed wall"
        if getattr(heart, "shell_overlap", None) is not None:
            return "Shell overlap is already installed"
        return None

    @classmethod
    def applies(cls, heart):
        """The default: overlap whenever the attached shells support it."""
        return cls.unsupported(heart) is None

    def __init__(self, heart):
        reason = self.unsupported(heart)
        if reason is not None:
            raise ValueError(reason)
        flow = heart.coarse_flow
        shell = flow.area_override
        self._heart = heart
        self._flow = flow
        self._shell = shell
        self._device = shell.device
        self._stream = torch.cuda.Stream(device=self._device)
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="cardiac-shell")
        self._future = None
        self._key = None
        self._producer = None
        self._used = False
        self._closed = False
        self._serial = False
        self._previous = getattr(heart, "shell_overlap", _MISSING)
        flow.area_override = self
        heart.shell_overlap = self
        capture_exclusion.register(self, lambda: self._future)

    def __getattr__(self, name):
        return getattr(self._shell, name)

    @property
    def serial_interval(self):
        """True while this interval runs its shells serially (first-use graph capture)."""
        return self._serial

    def __setattr__(self, name, value):
        if name.startswith("_"):
            object.__setattr__(self, name, value)
        else:
            self.drain()
            setattr(self._shell, name, value)

    def _worker(self, pressure, dt, time_s):
        with (
            capture_exclusion.worker(),
            torch.cuda.device(self._device),
            torch.cuda.stream(self._stream),
            region("valves.shell.overlapped"),
        ):
            return self._shell.advance(pressure, dt, time_s)

    def _launch(self, state, dt):
        if self._closed or self._future is not None:
            raise RuntimeError("Shell overlap is closed or its previous result was not consumed")
        if self._flow.area_override is not self:
            raise RuntimeError("Shell overlap area override was replaced")
        snapshot = _ShellSnapshot(self._shell)
        # Right shells take the (mv, tv, av, pv) vector of the coupling.
        right = getattr(self._shell, "right_static", None) is not None
        previous = (self._flow.last_report or {}).get(
            "leaflet_pressure_pa_mv_tv_av_pv" if right else "leaflet_pressure_pa_mv_tv_av"
        )
        pressure = (
            torch.zeros(4 if right else 3, device=self._device, dtype=torch.float64)
            if previous is None
            else previous.detach().clone()
        )
        self._producer = torch.cuda.current_stream(self._device)
        self._stream.wait_stream(self._producer)
        if pressure.is_cuda:
            pressure.record_stream(self._stream)
        self._key = float(state.time_s), float(dt)
        self._used = False
        self._future = self._executor.submit(self._worker, pressure, dt, float(state.time_s))
        return snapshot

    def drain(self):
        """Wait for CPU and CUDA work; retain its cached result for the original consumer."""
        if self._future is None:
            return None
        try:
            return self._future.result()
        finally:
            # Synchronization is outside every numerical loop. It also prevents
            # an exceptional EP path from racing a subsequent outer rollback.
            self._stream.synchronize()
            self._producer.wait_stream(self._stream)

    def advance(self, pressure, dt_s, time_s):
        """Called at the original coarse-flow point, including sequential pressure retries."""
        if self._future is None:
            return self._shell.advance(pressure, dt_s, time_s)
        if self._key != (float(time_s), float(dt_s)):
            raise ValueError("Overlapped shell result has a different time or interval")
        result = self.drain()
        if result.is_cuda:
            result.record_stream(self._producer)
        self._future = None
        self._key = None
        self._used = True
        return result

    def _requires_serial(self, dt):
        """Capture only runners needed for this interval before allowing stream overlap."""
        for entry in self._shell.valves.values():
            owner = getattr(entry.get("run"), "__self__", None)
            if entry.get("rounded") and getattr(owner, "interval", False):
                # Device-resident interval executor: one graph per whole interval.
                blocks, remainder = divmod(
                    round(dt / entry["shell"].options.dt_s), entry["block_steps"]
                )
                if blocks and not remainder:
                    if not owner.interval_captured(blocks):
                        return True
                    continue
            if entry.get("rounded"):
                count = round(dt / entry["shell"].options.dt_s)
                blocks, remainder = divmod(count, entry["block_steps"])
                runners = [entry["run"]] if blocks else []
                if remainder:
                    runners.append(entry["tail"][0])
            else:
                runners = [entry.get("run")]
            for run in runners:
                owner = getattr(run, "__self__", None)
                if owner is not None and hasattr(owner, "graph") and owner.graph is None:
                    return True
        return False

    def advance_heart(self, heart, state, dt, *, electrical=True):
        """Enter only after the original coupled snapshot and feedback update.

        ``electrical=False``: this interval's EP is already complete (committed by the
        electrical pipeline); the shells then overlap the mechanics instead.
        """
        # Global CUDA capture cannot race EP on another stream. Warm exactly
        # the main/tail runners used by this interval on the original path.
        self._serial = self._requires_serial(dt)
        if self._serial:
            if electrical:
                with region("ep.advance"):
                    heart.electrical.advance(dt)
            return heart._advance_with_current_electrical(state, dt)
        snapshot = self._launch(state, dt)
        try:
            if electrical:
                with region("ep.advance"):
                    heart.electrical.advance(dt)
            result = heart._advance_with_current_electrical(state, dt)
            if not self._used:
                raise RuntimeError("Coarse flow did not consume the overlapped shell result")
            return result
        except BaseException as error:
            try:
                self.drain()
            except BaseException as worker_error:
                if worker_error is not error:
                    error.add_note(f"Overlapped shell advance also failed: {worker_error!r}")
            self._future = None
            self._key = None
            try:
                snapshot.restore()
            except BaseException as restore_error:
                error.add_note(f"Failed to restore speculative shell history: {restore_error!r}")
            raise

    def state_dict(self, *args, **kwargs):
        self.drain()
        return self._shell.state_dict(*args, **kwargs)

    def load_state_dict(self, *args, **kwargs):
        self.drain()
        if self._future is not None:
            raise RuntimeError("Cannot restore shell state before the active interval is consumed")
        return self._shell.load_state_dict(*args, **kwargs)

    def finalize(self, *args, **kwargs):
        self.drain()
        if self._future is not None:
            raise RuntimeError("Cannot finalize shell state before the active interval is consumed")
        return self._shell.finalize(*args, **kwargs)

    def close(self):
        """Join owned work and restore the original bindings; call from the runner's finally."""
        if self._closed:
            return
        try:
            self.drain()
        finally:
            self._closed = True
            capture_exclusion.unregister(self)
            self._executor.shutdown(wait=True)
            if self._flow.area_override is self:
                self._flow.area_override = self._shell
            if getattr(self._heart, "shell_overlap", None) is self:
                if self._previous is _MISSING:
                    del self._heart.shell_overlap
                else:
                    self._heart.shell_overlap = self._previous

    def __enter__(self):
        return self

    def __exit__(self, kind, error, traceback):
        try:
            self.close()
        except BaseException as close_error:
            if error is None:
                raise
            error.add_note(f"Shell overlap cleanup also failed: {close_error!r}")
        return False
