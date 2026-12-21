"""Optional conservative OHara SR closure; upstream equations remain available.

Free calcium is not conserved when instantaneous buffers change occupancy.
These maps include that bound calcium. The same donor-limited transfer enters
JSR and subspace with their actual compartment-volume ratio.
"""

import numpy as np
from scipy.optimize import brentq

SR_RELEASE_POLICY = "buffered-shared-donor-v1"


def jsr_storage(c):
    return c + 10 * c / (0.8 + c)


def subspace_storage(c):
    return c + 0.047 * c / (0.00087 + c) + 1.124 * c / (0.0087 + c)


def buffered_transfer(jsr, subspace, dt_ms, refill, external_ss, release, volume_ratio):
    """Independent scalar oracle, using bracketed inversions rather than CUDA Newton."""
    j = jsr_storage(jsr) + dt_ms * refill
    s = subspace_storage(subspace) + dt_ms * external_ss
    if min(jsr, subspace, j, s) < 0 or not np.isfinite([j, s]).all():
        raise ValueError("SR closure requires nonnegative finite initial and external storage")
    lower = -s / volume_ratio
    q = min(j, max(lower, dt_ms * release))

    def invert(fn, total):
        if total == 0:
            return 0.0
        return brentq(lambda c: fn(c) - total, 0, total, xtol=1e-300, rtol=1e-14)

    return (
        invert(jsr_storage, j - q),
        invert(subspace_storage, 0.0 if q == lower else s + volume_ratio * q),
        q,
    )
