"""Gap field of a fixed pericardial sac: a cubic B-spline of the signed distance on a regular grid."""

import numpy as np
import torch
from scipy import ndimage


class SacFieldRangeError(ValueError):
    """A point lies outside the part of the sac field with a complete spline stencil."""


def _weights(t):
    """Cubic B-spline weights of the four cells around ``t`` in [0, 1): value, d/dt, d2/dt2."""
    t2, t3, u = t * t, t * t * t, 1 - t
    value = torch.stack(
        (u**3 / 6, (3 * t3 - 6 * t2 + 4) / 6, (-3 * t3 + 3 * t2 + 3 * t + 1) / 6, t3 / 6), -1
    )
    first = torch.stack((-u * u / 2, (3 * t2 - 4 * t) / 2, (-3 * t2 + 2 * t + 1) / 2, t2 / 2), -1)
    second = torch.stack((u, 3 * t - 2, 1 - 3 * t, t), -1)
    return value, first, second


class SacField:
    def __init__(self, phi, origin_m, spacing_m, device="cuda:0"):
        phi = np.asarray(phi)
        if phi.ndim != 3 or min(phi.shape) < 8 or not np.isfinite(phi).all():
            raise ValueError("The sac field must be a finite 3D grid of at least 8 cells per axis")
        if not float(spacing_m) > 0:
            raise ValueError("The sac field spacing must be positive")
        self.shape = phi.shape
        self.spacing = float(spacing_m)
        self.origin = torch.as_tensor(np.asarray(origin_m, np.float64), device=device)
        gap = -phi.astype(np.float64)
        self.coefficients = torch.as_tensor(
            ndimage.spline_filter(gap, order=3, mode="nearest"), device=device
        ).reshape(-1)
        self._offsets = torch.arange(-1, 3, device=device)
        self._strides = torch.as_tensor(
            [self.shape[1] * self.shape[2], self.shape[2], 1], device=device
        )
        self._upper = torch.as_tensor(self.shape, device=device) - 3
        self.device = torch.device(device)
        self.identity = {
            "format": "sac-gap-field-bspline3-v1",
            "shape": list(self.shape),
            "spacing_m": self.spacing,
            "origin_m": [float(x) for x in np.asarray(origin_m)],
        }

    def evaluate(self, points, second=True):
        """Gap, gradient (and Hessian) at ``points`` [N, 3] plus the ``outside`` mask [N].

        Outside points are clamped to the nearest complete stencil (finite, wrong values): the caller
        must check ``outside``.
        """
        u = (points - self.origin) / self.spacing
        finite = torch.isfinite(u).all(-1)
        u = torch.nan_to_num(
            u, nan=0.0, posinf=1e9, neginf=-1e9
        )  # a failed Newton trial stays indexable
        cell = torch.floor(u)
        outside = ((cell < 1) | (cell > self._upper)).any(-1) | ~finite
        cell = torch.minimum(torch.clamp(cell, min=1), self._upper)
        t = (u - cell).clamp(0, 1)
        cell = cell.to(torch.int64)
        index = cell[:, :, None] + self._offsets  # [N, 3, 4]
        flat = (
            (index[:, 0, :, None, None] * self._strides[0])
            + (index[:, 1, None, :, None] * self._strides[1])
            + index[:, 2, None, None, :]
        )
        c = self.coefficients[flat.reshape(len(points), -1)].reshape(-1, 4, 4, 4)
        wx, dx, ddx = _weights(t[:, 0])
        wy, dy, ddy = _weights(t[:, 1])
        wz, dz, ddz = _weights(t[:, 2])
        h = self.spacing

        def contract(a, b, d):
            return torch.einsum("nabc,na,nb,nc->n", c, a, b, d)

        value = contract(wx, wy, wz)
        gradient = (
            torch.stack((contract(dx, wy, wz), contract(wx, dy, wz), contract(wx, wy, dz)), -1) / h
        )
        if not second:
            return value, gradient, None, outside
        hxx, hyy, hzz = contract(ddx, wy, wz), contract(wx, ddy, wz), contract(wx, wy, ddz)
        hxy, hxz, hyz = contract(dx, dy, wz), contract(dx, wy, dz), contract(wx, dy, dz)
        hessian = (
            torch.stack((hxx, hxy, hxz, hxy, hyy, hyz, hxz, hyz, hzz), -1).reshape(-1, 3, 3) / h**2
        )
        return value, gradient, hessian, outside

    def check_inside(self, points, name="points"):
        _, _, _, outside = self.evaluate(points, second=False)
        if bool(outside.any()):
            raise SacFieldRangeError(
                f"{int(outside.sum())} of {len(points)} {name} lie outside the sac field grid"
            )
