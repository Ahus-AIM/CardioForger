"""Tsit5 coefficients and the NumPy reference of the adaptive circulation policy.

CUDA production kernels use the same policy in adaptive_rk.cuh.
Diffrax-adapted formulas are covered by licenses/diffrax-Apache-2.0.txt.
"""

from pathlib import Path

import numpy as np

TSIT5_A = (
    (0.161,),
    (-0.008480655492356989, 0.335480655492357),
    (2.8971530571054935, -6.359448489975075, 4.3622954328695815),
    (5.325864828439257, -11.748883564062828, 7.4955393428898365, -0.09249506636175525),
    (
        5.86145544294642,
        -12.92096931784711,
        8.159367898576159,
        -0.07158497328140099,
        -0.028269050394068383,
    ),
    (
        0.09646076681806523,
        0.01,
        0.4798896504144996,
        1.379008574103742,
        -3.290069515436081,
        2.324710524099774,
    ),
)
TSIT5_E = (
    0.0017800110522257773,
    0.0008164344596567463,
    -0.007880878010261994,
    0.1447110071732629,
    -0.5823571654525552,
    0.45808210592918686,
    -0.015151515151515152,
)


def cuda_header():
    return Path(__file__).with_suffix(".cuh").read_text()


def tsit5_numpy(initial, rhs, duration, *, scales, max_step, rtol=1e-7, atol=1e-9, accepted=None):
    """Independent NumPy evaluation of the continuous circulation equations."""
    y = np.array(initial, dtype=np.float64, copy=True)
    if duration == 0:
        return y, np.zeros(6, dtype=np.int64)
    t, h, prev = 0.0, min(2e-6, max_step, duration), 1.0
    accepted_count = rejected = 0
    k0 = rhs(y)
    for attempt in range(16384):
        h = min(h, max_step)
        if not np.isfinite(h) or h <= 0 or t + h <= t:
            raise RuntimeError("Tsit5 step underflow")
        ks = [k0]
        for row in TSIT5_A:
            candidate = y + h * sum(w * k for w, k in zip(row, ks, strict=True))
            ks.append(rhs(candidate))
        error = h * sum(w * k for w, k in zip(TSIT5_E, ks, strict=True))
        norm = np.sqrt(
            np.mean(
                (error / (atol * scales + rtol * np.maximum(np.abs(y), np.abs(candidate)))) ** 2
            )
        )
        finite = np.isfinite(candidate).all() and np.isfinite(norm)
        keep = finite and norm < 1
        inv = 1 / norm if finite and norm else (np.inf if finite else 0)
        factor = (
            np.clip(
                0.9 * inv ** (0.7 / 5) * prev ** (-0.4 / 5), 1 if keep else 0.2, 10 if keep else 0.9
            )
            if finite
            else 0.2
        )
        if keep:
            accepted_count += 1
            if t + h >= duration:
                theta = (duration - t) / h
                b = (
                    -1.0530884977290216
                    * theta
                    * (theta - 1.3299890189751412)
                    * (theta * theta - 1.4364028541716351 * theta + 0.7139816917074209),
                    0.1017
                    * theta
                    * theta
                    * (theta * theta - 2.1966568338249754 * theta + 1.2949852507374631),
                    2.490627285651252793
                    * theta
                    * theta
                    * (theta * theta - 2.38535645472061657 * theta + 1.57803468208092486),
                    -16.54810288924490272
                    * (theta - 1.21712927295533244)
                    * (theta - 0.61620406037800089)
                    * theta
                    * theta,
                    47.37952196281928122
                    * (theta - 1.203071208372362603)
                    * (theta - 0.658047292653547382)
                    * theta
                    * theta,
                    -34.87065786149660974
                    * (theta - 1.2)
                    * (theta - 0.666666666666666667)
                    * theta
                    * theta,
                    2.5 * (theta - 1) * (theta - 0.6) * theta * theta,
                )
                result = y + sum(weight * h * k for weight, k in zip(b, ks, strict=True))
                if accepted is not None:
                    accepted(result)
                return result, np.array(
                    [attempt + 1, accepted_count, rejected, 0, 1 + 6 * (attempt + 1), 0]
                )
            t += h
            if accepted is not None:
                accepted(candidate)
            y, k0 = candidate, ks[-1]
            prev = inv if np.isfinite(inv) and inv else 1
        else:
            rejected += 1
        h *= factor
    raise RuntimeError("Tsit5 exhausted its attempt budget")
