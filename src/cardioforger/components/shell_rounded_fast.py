"""Opt-in sparse active-pair execution of the original FP64 contact damping."""

import math
from pathlib import Path

import numpy as np
import torch

from cardioforger.components.shell_rounded_execution import RoundedGraphRunner


class RoundedFastGraphRunner(RoundedGraphRunner):
    """Experimental contact-damping kernel; original hybrid remains the reference."""

    def __init__(self, shell, steps_per_replay):
        super().__init__(shell, steps_per_replay)
        import cupy

        module = cupy.RawModule(
            code=Path(__file__).with_suffix(".cu").read_text(),
            options=("--std=c++17", "--fmad=false"),
        )
        self._impulse_kernel = module.get_function("contact_impulses_fp64")
        self._impulses = {
            count: torch.empty(
                (shell.batch, len(shell.X), count, 3), dtype=torch.float64, device=shell.device
            )
            for count in {self.k1, self.k2}
            if count
        }
        self._corner_delta = torch.zeros_like(self.v)

    def _contact_velocity(self, x, velocity):
        import cupy

        shell, options = self.shell, self.shell.options
        theta_t = 1 - math.exp(-options.contact_friction_per_s * options.dt_s)
        theta_n = 1 - math.exp(-options.contact_normal_damping_per_s * options.dt_s)
        override = -1.0 if options.contact_distance_m is None else options.contact_distance_m
        # _refresh copied precisely the current candidates/validity, without
        # pruning; -1 denotes only an originally invalid pair.
        for count, candidates in ((self.k1, self.cand1), (self.k2, self.cand2)):
            if not count:
                continue
            impulse = self._impulses[count]
            self._corner_delta.zero_()
            total = shell.batch * len(shell.X) * count
            args = (
                np.int32(shell.batch),
                np.int32(len(shell.X)),
                np.int32(len(shell.tri)),
                np.int32(count),
                np.float32(override),
                np.float64(theta_t),
                np.float64(theta_n),
                x,
                velocity,
                self.tri,
                self.mass,
                self.vthick,
                self.tthick,
                candidates,
                impulse,
                self._corner_delta,
            )
            converted = tuple(
                cupy.from_dlpack(a) if isinstance(a, torch.Tensor) else a for a in args
            )
            self._impulse_kernel((min(4096, (total + 127) // 128),), (128,), converted)
            # These are the original two distinct FP64 additions. In particular,
            # never combine both impulses before dividing or change set order.
            velocity = velocity + impulse.sum(2) / shell.mass64[None, :, None]
            velocity = velocity + self._corner_delta / shell.mass64[None, :, None]
        return velocity


def rounded_fast_graph_runner(shell, steps_per_replay):
    return RoundedFastGraphRunner(shell, steps_per_replay).runner()
