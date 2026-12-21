"""Drifting loss, an unconditional FP32 port of ``drift_loss.py`` of lambertae/drifting.

Source: https://github.com/lambertae/drifting (commit 8861066430db11d2fb0858d042c7845b99df49f1).
MIT License, Copyright (c) 2026 Mingyang Deng, He Li, Tianhong Li, Yilun Du, Kaiming He.
The full license text is in ``LICENSE-drifting.txt`` next to this file (copied from the upstream
commit; it ships with the package, as hatch includes every file under ``src/cardioforger``).
One global loss over all
generated clips against the whole real bank; the normalization is shared over all samples, as in
the official code.
"""

import math

import torch

TEMPERATURES = (0.02, 0.05, 0.2)


def _drift_stack(gen, positive, temperatures=TEMPERATURES):
    # [groups, generated/positive samples, channels]
    gen = gen.float()
    positive = positive.detach().float()
    g = gen.shape[-2]
    with torch.no_grad():
        old = gen.detach()
        targets = torch.cat((old, positive), dim=-2)
        dot = old @ targets.transpose(-1, -2)
        sq = old.square().sum(-1, keepdim=True) + targets.square().sum(-1)[..., None, :]
        dist = (sq - 2 * dot).clamp_min(1e-8).sqrt()
        scale = dist.mean(dim=(-3, -2, -1), keepdim=True)
        scale_inputs = (scale / math.sqrt(gen.shape[-1])).clamp_min(1e-3)
        old_scaled = old / scale_inputs
        targets_scaled = targets / scale_inputs
        distances = dist / scale.clamp_min(1e-3)
        diagonal = torch.eye(g, device=gen.device)
        distances = (
            distances
            + torch.nn.functional.pad(diagonal, (0, positive.shape[-2]))[None, None] * 100.0
        )
        force = torch.zeros_like(old_scaled)
        for temperature in temperatures:
            logits = -distances / temperature
            affinity = (logits.softmax(-1) * logits.softmax(-2)).clamp_min(1e-6).sqrt()
            neg, pos = affinity[..., :g], affinity[..., g:]
            coefficients = torch.cat(
                (-neg * pos.sum(-1, keepdim=True), pos * neg.sum(-1, keepdim=True)), dim=-1
            )
            field = coefficients @ targets_scaled - coefficients.sum(-1, keepdim=True) * old_scaled
            norm = field.square().mean(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8).sqrt()
            force = force + field / norm
        goal = old_scaled + force
    return (gen / scale_inputs - goal).square().mean(dim=(-3, -2, -1))


def drifting_loss(gen, positive, temperatures=TEMPERATURES):
    """Loss of ``gen`` (N, D) generated features against ``positive`` (M, D) real features."""
    with torch.autocast(device_type=gen.device.type, enabled=False):
        return _drift_stack(gen[None], positive[None], temperatures).sum()
