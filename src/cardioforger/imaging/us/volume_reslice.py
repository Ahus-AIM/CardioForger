"""Sample linear scanner envelopes into fixed physical MPR planes, without extrapolation."""

import numpy as np
import torch
from torch.nn import functional as F

from .volume_geometry import normalized_coordinates


def _check_envelope(envelope, shape):
    if envelope.shape != shape or not envelope.is_floating_point():
        raise ValueError("A real floating point envelope matching the volume grid is required")
    if not torch.isfinite(envelope).all() or bool((envelope < 0).any()):
        raise ValueError("Envelope must be finite and nonnegative")


class ResliceGeometry:
    """Reuse the physical sampling coordinates of a fixed plane set across volumes."""

    def __init__(self, spec, probe, world):
        coords, self._valid = normalized_coordinates(world, spec, probe)
        self._shape = spec.shape
        # grid_sample uses W,H,D = elevation,azimuth,range, unlike our data API.
        self._coordinates = coords[..., ::-1].copy()

    def sample(self, envelope):
        _check_envelope(envelope, self._shape)
        return self._sample(envelope)

    def _sample(self, envelope):
        # Keep the plan on the host so it adds no resident CUDA storage between volumes.
        grid = torch.as_tensor(self._coordinates, device=envelope.device, dtype=envelope.dtype)
        mask = torch.tensor(self._valid, device=envelope.device)
        values = F.grid_sample(
            envelope[None, None],
            grid[None],
            mode="bilinear",
            padding_mode="zeros",
            align_corners=True,
        )[0, 0]
        return values.masked_fill(~mask, 0), mask


def reslice(envelope, spec, probe, planes):
    """Return [plane,row,col] linear envelopes and valid masks on the input device.

    A single volume has shape [range,azimuth,elevation]. Display mapping is applied
    by the caller once, after this interpolation. Class identifiers are not inputs.
    """
    _check_envelope(envelope, spec.shape)
    if not planes or any(p.pixels != planes[0].pixels for p in planes):
        raise ValueError("Nonempty equally sized MPR planes required")
    geometry = ResliceGeometry(spec, probe, np.stack([p.points() for p in planes]))
    return geometry._sample(envelope)
