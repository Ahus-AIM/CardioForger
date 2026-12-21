"""Opt-in skipping of ionic evaluation for nodes resting beyond a refractory window.

A node is *resting* when its transmembrane voltage has stayed within ``band_mv`` of
its population's prepared resting voltage for longer than ``window_ms``. Resting
nodes keep diffusion (and His-Purkinje junction currents); only their ionic update
is skipped, i.e. their ionic state is frozen and their ionic current is taken as zero
for that native step. The active set is re-planned every ``replan_steps`` native
steps on the device (one host read of the active count per re-plan). Stimulated
nodes are never skipped.

Within one coupling interval (``Electrophysiology.advance``) the active nodes'
ionic states live in a compact copy; it is scattered back at the end of every
interval, so snapshots, rollback, checkpoints, health checks and the mechanics see
the ordinary full population state. Free/troponin calcium rows are scattered every
native step. Equations and lookup tables are unchanged; this is an approximation
(frozen slow recovery of resting cells) that requires its own accuracy evidence.
"""

import math

import numpy as np
import torch

POLICY = "resting-ionic-skip-v1"


class RestingSkipOptions:
    def __init__(self, band_mv=2.0, window_ms=300.0, replan_steps=10):
        for name, value in (("band_mv", band_mv), ("window_ms", window_ms)):
            if isinstance(value, bool) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Resting skip {name} must be finite and positive")
        if type(replan_steps) is not int or replan_steps < 1:
            raise ValueError("Resting skip replan_steps must be a positive integer")
        self.band_mv, self.window_ms, self.replan_steps = band_mv, window_ms, replan_steps

    def metadata(self):
        return {
            "policy": POLICY,
            "band_mv": self.band_mv,
            "window_ms": self.window_ms,
            "replan_steps": self.replan_steps,
        }


class RestingPopulation:
    """Skip wrapper around one :class:`IonicPopulation` (same kernel and tables)."""

    def __init__(self, population, options, forced_local, time_s):
        self.population = population
        self.options = options
        device = population.device
        self.rest_v = float(population.data.initial_voltage)
        self.band_v = options.band_mv * 1e-3
        self.window_s = options.window_ms * 1e-3
        count = population.count
        # Conservative start: nothing is skippable before one full window has elapsed.
        self.last_excursion_s = torch.full(
            (count,), float(time_s), dtype=torch.float64, device=device
        )
        self.forced = torch.zeros(count, dtype=torch.bool, device=device)
        if len(forced_local):
            self.forced[torch.as_tensor(np.asarray(forced_local), device=device)] = True
        states = population.data.metadata["states"]
        self.calcium_rows = torch.tensor(
            [states.index("Ca_i"), states.index("Ca_TRPN")], device=device
        )
        self.active = None  # None: every node active (plain population step)
        self.compact_state = None
        self.output = None
        self.skipped_node_steps = 0
        self.total_node_steps = 0
        self._pending_skipped = torch.zeros((), dtype=torch.int64, device=device)

    # -- interval boundaries -------------------------------------------------
    def begin_interval(self):
        self.active = None
        self.compact_state = None
        self._replan_now = True

    def end_interval(self):
        if self.active is not None:
            self.population.state[:, self.active] = self.compact_state
        self.active = None
        self.compact_state = None
        self.skipped_node_steps += int(self._pending_skipped.item())
        self._pending_skipped.zero_()

    # -- stepping -------------------------------------------------------------
    def _replan(self, time_s):
        resting = ((time_s - self.last_excursion_s) > self.window_s) & ~self.forced
        active = torch.nonzero(~resting).flatten()
        if self.active is not None:
            self.population.state[:, self.active] = self.compact_state
        if len(active) == self.population.count:
            self.active, self.compact_state = None, None
            return
        self.active = active
        self.compact_state = self.population.state[:, active].contiguous()
        self.output = torch.empty(len(active), dtype=torch.float64, device=active.device)

    def step(self, voltage, stimulation, stretch, time_s, step_index):
        population = self.population
        outside = (voltage - self.rest_v).abs() > self.band_v
        self.last_excursion_s = torch.where(
            outside, torch.full_like(self.last_excursion_s, time_s), self.last_excursion_s
        )
        if getattr(self, "_replan_now", True) or step_index % self.options.replan_steps == 0:
            self._replan(time_s)
            self._replan_now = False
        self.total_node_steps += population.count
        if self.active is None:
            return population.step(voltage, stimulation, stretch)
        active = self.active
        self._pending_skipped += population.count - len(active)
        result = voltage.clone()
        result[active] = self._launch(
            voltage[active].contiguous(),
            stimulation[active].contiguous(),
            stretch[active].contiguous(),
        )
        population.state[self.calcium_rows[:, None], active[None, :]] = self.compact_state[
            self.calcium_rows
        ]
        return result

    def _launch(self, voltage, stimulation, stretch):
        population = self.population
        cp = population.cp
        count = len(voltage)
        with (
            torch.cuda.device(population.device),
            cp.cuda.Device(population.device.index or 0),
            cp.cuda.ExternalStream(torch.cuda.current_stream(population.device).cuda_stream),
        ):
            tensors = (self.compact_state, population.parameters, population.tables)
            args = [np.int32(count), *(cp.from_dlpack(t) for t in tensors), np.int32(4000)]
            args.extend(cp.from_dlpack(t) for t in (voltage, stimulation, stretch))
            args.append(np.float64(population.dt_seconds))
            if population.data.model == "ohara":
                args.append(np.int32(population.sr_release_mode == "conservative"))
            args.append(cp.from_dlpack(self.output))
            population.kernel(((count + 127) // 128,), (128,), tuple(args))
        return self.output

    def report(self):
        return {
            "skipped_node_steps": self.skipped_node_steps,
            "total_node_steps": self.total_node_steps,
        }
