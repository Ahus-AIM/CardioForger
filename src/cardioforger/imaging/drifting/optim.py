"""AdamMuon: Muon on matrices, AdamW on vectors.

Adapted from ``src/optimizer/adammuon.py`` of Open-ECG-Digitizer,
https://github.com/Ahus-AIM/Open-ECG-Digitizer (commit 97a15087d4abcda843da8c58ee74b1d8f47e6f9a),
licensed CC BY-SA 4.0, https://creativecommons.org/licenses/by-sa/4.0/ (one-way compatible with
GPL-3.0, the license of this repository). Changes: a checkpoint wrapper
(``state_dict`` keeps both child states and rebinds ``param_groups``), type hints removed.
"""

import torch
from torch.optim import AdamW
from torch.optim.optimizer import Optimizer


def newton_schulz5(grad, steps=5, eps=1e-7):
    """Approximate orthogonalization of a matrix by five quintic Newton-Schulz steps."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    x = grad.bfloat16()
    x /= x.norm() + eps
    tall = grad.size(0) > grad.size(1)
    if tall:
        x = x.T
    for _ in range(steps):
        gram = x @ x.T
        x = a * x + (b * gram + c * gram @ gram) @ x
    return x.T if tall else x


class Muon(Optimizer):
    def __init__(self, params, lr, momentum, weight_decay):
        super().__init__(params, dict(lr=lr, momentum=momentum))
        self.weight_decay = weight_decay

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(p.grad)
                g = p.grad.add(buf, alpha=momentum)
                update = newton_schulz5(g.reshape(len(g), -1)).view(g.shape)
                if self.weight_decay != 0:
                    p.data.mul_(1 - lr * self.weight_decay)
                p.data.add_(update, alpha=-lr)
        return loss


class AdamMuon(Optimizer):
    """Matrices (ndim > 1) go to Muon, all other parameters to AdamW."""

    def __init__(
        self, params, lr=1e-3, muon_momentum=0.95, betas=(0.9, 0.999), eps=1e-8, weight_decay=1e-5
    ):
        params = list(params)
        matrices = [p for p in params if p.ndim > 1]
        vectors = [p for p in params if p.ndim <= 1]
        self.muon = Muon(matrices, lr, muon_momentum, weight_decay) if matrices else None
        self.adam = (
            AdamW(vectors, lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
            if vectors
            else None
        )
        groups = [
            *(self.muon.param_groups if self.muon else []),
            *(self.adam.param_groups if self.adam else []),
        ]
        super().__init__(
            groups,
            dict(lr=lr, momentum=muon_momentum, betas=betas, eps=eps, weight_decay=weight_decay),
        )
        self._bind()

    def _bind(self):
        self.param_groups = [
            *(self.muon.param_groups if self.muon else []),
            *(self.adam.param_groups if self.adam else []),
        ]

    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for part in (self.muon, self.adam):
            if part:
                part.step()
        return loss

    def zero_grad(self, set_to_none=False):
        for part in (self.muon, self.adam):
            if part:
                part.zero_grad(set_to_none=set_to_none)

    def set_lr(self, adam_lr, matrix_factor=4.0):
        """Set the AdamW rate and the Muon rate (``matrix_factor`` times larger)."""
        for g in self.muon.param_groups if self.muon else []:
            g["lr"] = matrix_factor * adam_lr
        for g in self.adam.param_groups if self.adam else []:
            g["lr"] = adam_lr

    def state_dict(self):
        return dict(
            format="open_ecg_adammuon_children_v1",
            muon=self.muon.state_dict() if self.muon else None,
            adam=self.adam.state_dict() if self.adam else None,
        )

    def load_state_dict(self, state):
        if state.get("format") != "open_ecg_adammuon_children_v1":
            raise ValueError("AdamMuon state format mismatch")
        if self.muon:
            self.muon.load_state_dict(state["muon"])
        if self.adam:
            self.adam.load_state_dict(state["adam"])
        self._bind()
