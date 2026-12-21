"""Declared B0 off-resonance field (Hz) for banding: polynomial in plane coordinates and/or a map.

``FieldModel`` evaluates ``f(p)`` at world points p (metres, scanner coordinates). It serves the
Eulerian voxel pipeline (voxel centers) and the Lagrangian particles (positions at the pulse
time, held over the TR). Frequency-offset image shifts along readout (chemical-shift-like
displacement), intravoxel dephasing and T2* are not modeled: only the bSSFP phase response.
"""

import hashlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


class FieldModel:
    def __init__(self, spec, plane, device):
        self.spec, self.plane, self.device = spec, plane, torch.device(device)
        unit = {"dtype": torch.float64, "device": self.device}
        self.centre = torch.tensor(plane.center_m, **unit)
        self.axes = torch.tensor([plane.readout_axis, plane.phase_axis, plane.normal], **unit)
        self.linear = torch.tensor(spec.linear_hz_per_m, **unit)
        self.quadratic = torch.tensor(spec.quadratic_hz_per_m2, **unit)
        self.map = None
        self.map_sha256 = None
        if spec.map_path is not None:
            data = Path(spec.map_path).read_bytes()
            self.map_sha256 = hashlib.sha256(data).hexdigest()
            with np.load(spec.map_path) as arrays:
                values = np.asarray(arrays["field_hz"], dtype=np.float32)
                origin = np.asarray(arrays["origin_m"], dtype=np.float64)
                spacing = float(arrays["spacing_m"])
            if values.ndim != 3 or origin.shape != (3,) or not spacing > 0:
                raise ValueError(
                    "off-resonance map: field_hz (nx, ny, nz), origin_m (3), spacing_m"
                )
            self.map = torch.as_tensor(values, device=self.device)[None, None]
            self.map_origin = torch.as_tensor(origin, **unit)
            self.map_size = torch.tensor(values.shape, **unit) * spacing
            self.map_spacing = spacing

    def __call__(self, points):
        """Field in Hz at ``points`` (..., 3) -> (...), dtype of ``points``."""
        dtype = points.dtype
        rel = (points.to(self.device, torch.float64) - self.centre) @ self.axes.T
        field = (
            self.spec.offset_hz + (rel * self.linear).sum(-1) + ((rel**2) * self.quadratic).sum(-1)
        )
        if self.map is not None:
            low = self.map_origin - 0.5 * self.map_spacing  # lower corner of cell 0
            flat = points.reshape(-1, 3).to(self.device, torch.float64)
            grid = ((flat - low) * (2.0 / self.map_size) - 1.0).flip(-1)
            sampled = F.grid_sample(
                self.map,
                grid.to(torch.float32)[None, None, None],
                mode="bilinear",
                padding_mode="zeros",
                align_corners=False,
            )
            field = field + sampled.reshape(points.shape[:-1]).to(torch.float64)
        return field.to(dtype)

    def metadata(self):
        return {
            **self.spec.to_dict(),
            "map_sha256": self.map_sha256,
            "model": "f = offset + linear . (u, v, w) + quadratic . (u^2, v^2, w^2) [+ map], "
            "(u, v, w) "
            "metres from the plane centre along readout, phase and slice normal; map trilinear, "
            "zero outside",
        }
