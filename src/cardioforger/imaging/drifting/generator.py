"""Wide drifting generator: three SiLU layers of 1024, last layer zero (step 0 = scanner preset)."""

import torch
from torch import nn


def build_generator(inputs, outputs, width=1024, depth=3):
    """MLP ``inputs -> width x depth -> outputs`` with SiLU; the output layer starts at zero."""
    layers = []
    n = inputs
    for _ in range(depth):
        layers += [nn.Linear(n, width), nn.SiLU()]
        n = width
    last = nn.Linear(n, outputs)
    nn.init.zeros_(last.weight)
    nn.init.zeros_(last.bias)
    return nn.Sequential(*layers, last)


def make_inputs(z, condition=None):
    """Concatenate latent codes (N, 16) with normalized conditioning (N, k)."""
    return z if condition is None else torch.cat([z, condition], 1)
