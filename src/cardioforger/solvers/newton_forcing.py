"""Bounded Eisenstat-Walker choice-2 forcing, local to one Newton solve.

Reference: Eisenstat & Walker, SIAM J. Sci. Comput. 17(1), 1996,
doi:10.1137/0917003. Bounds below are explicit implementation choices.
All residual-dependent calculations stay on the tensor device.
"""

import torch


class NewtonForcing:
    def __init__(self, options):
        self.options = options
        self.previous_norm = None
        self.previous_eta = None

    def tolerance(self, norm):
        options = self.options
        if self.previous_norm is None:
            eta = norm.new_full((), options.forcing_max)
        else:
            valid = self.previous_norm > 0
            ratio = torch.where(valid, norm / torch.where(valid, self.previous_norm, 1), 0)
            eta = options.forcing_gamma * ratio.pow(options.forcing_power)
            safeguard = options.forcing_gamma * self.previous_eta.pow(options.forcing_power)
            eta = torch.where(safeguard > 0.1, torch.maximum(eta, safeguard), eta)
            eta = eta.clamp(options.forcing_min, options.forcing_max)
        self.previous_norm = norm.detach().clone()
        self.previous_eta = eta.detach().clone()
        return eta
