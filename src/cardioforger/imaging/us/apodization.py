"""Aperture weighting windows shared by transmit and receive (declared, not tuned).

A window maps the normalized aperture coordinate ``xi = |x| / half_aperture`` to a weight
that is 1 at the center and 0 outside ``xi = 1``: ``rectangular`` (1 inside), ``hanning``
(``0.5 + 0.5 cos(pi xi)``, the window the original engine used) and ``tukey`` (flat for
``xi <= 1 - alpha``, a raised-cosine taper to 0 at ``xi = 1``; ``alpha = 0`` is
rectangular, ``alpha = 1`` is Hann).
"""

import math

import torch

WINDOWS = ("rectangular", "hanning", "tukey")


def window(name, normalized, tukey_alpha=0.5):
    """Weights for normalized aperture coordinates (any shape, nonnegative)."""
    if name == "hanning":
        return 0.5 + 0.5 * torch.cos(math.pi * normalized.clamp_max(1))
    if name == "rectangular":
        return (normalized <= 1).to(normalized.dtype)
    if name == "tukey":
        if not 0 < tukey_alpha <= 1:
            raise ValueError("tukey_alpha must lie in (0, 1]")
        ramp = ((normalized - (1 - tukey_alpha)) / tukey_alpha).clamp(0, 1)
        return 0.5 + 0.5 * torch.cos(math.pi * ramp)
    raise ValueError(f"Unknown apodization {name!r}; implemented: {WINDOWS}")
