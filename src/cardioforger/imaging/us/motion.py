"""Optional interpolation of saved echo states, not intermediate geometry physics."""

import numpy as np


def saved_state_plan(transmit_times_s, frame_times_s, listen_s):
    """Bracketing indices/weights; every pulse and its listen interval must be covered.

    Exact source knots use a single endpoint. Only picosecond clock roundoff is
    tolerated at a knot or coverage endpoint; trajectories are never extrapolated.
    """
    source = np.asarray(frame_times_s, dtype=float)
    query = np.asarray(transmit_times_s, dtype=float)
    if (
        source.ndim != 1
        or not len(source)
        or not np.isfinite(source).all()
        or np.any(np.diff(source) <= 0)
    ):
        raise ValueError("Saved echo-state times must be finite and strictly increasing")
    if not np.isfinite(query).all() or not np.isfinite(listen_s) or listen_s < 0:
        raise ValueError("Echo-state acquisition times and listen interval must be finite")
    tolerance = 1e-12 * max(1.0, abs(source[0]), abs(source[-1]))
    if np.any(query < source[0] - tolerance) or np.any(query + listen_s > source[-1] + tolerance):
        raise ValueError("Saved echo states do not bracket every transmit/listen interval")
    query = query.clip(source[0], source[-1])
    upper = np.searchsorted(source, query).clip(0, len(source) - 1)
    lower = (upper - 1).clip(0)
    nearest = np.where(abs(query - source[lower]) <= abs(source[upper] - query), lower, upper)
    knot = abs(query - source[nearest]) <= tolerance
    lower = np.where(knot, nearest, lower)
    upper = np.where(knot, nearest, upper)
    denominator = source[upper] - source[lower]
    weight = np.divide(
        query - source[lower], denominator, out=np.zeros_like(query), where=denominator != 0
    )
    return lower, upper, weight


class SavedEchoStates:
    """Keep two endpoint states; interpolate final positions and echo amplitudes.

    The provider evaluates geometry, normals, fiber factors, occupancy and shadowing
    only at source endpoints. Lerp of its final amplitude is a surrogate for those
    nonlinear operations, including fractional suppression across occupancy changes.
    Statistics are interpolated endpoint summaries, not intermediate measurements.
    """

    def __init__(self, provider):
        self.provider = provider
        self.cache = {}
        self.evaluations = 0

    def sample(self, lower, upper, weight):
        needed = {int(lower), int(upper)}
        self.cache = {i: state for i, state in self.cache.items() if i in needed}
        for i in sorted(needed):
            if i not in self.cache:
                self.cache[i] = self.provider(i)
                self.evaluations += 1
        left = self.cache[int(lower)]
        if lower == upper:
            return left
        right = self.cache[int(upper)]
        return {
            key: None if value is None else value.lerp(right[key].to(value.dtype), float(weight))
            for key, value in left.items()
        }


def source_end_time(times, needed_end):
    """Keep the next actual saved frame for interpolation; never invent coverage."""
    if not len(times) or needed_end > times[-1] + 1e-9 * max(1, abs(needed_end)):
        raise ValueError("Saved tissue history does not cover the requested acquisition")
    return float(times[min(int(np.searchsorted(times, needed_end)), len(times) - 1)])
