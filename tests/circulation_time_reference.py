"""Independent pre-adoption BE/RK4 time operators; never runtime choices."""

import numpy as np

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.coupling.coarse_circulation import _cpu_rates
from cardioforger.coupling.right_shell_hydraulics import _coefficients
from cardioforger.coupling.structural_tricuspid import tricuspid_coefficients


def legacy_right_shells(circulation, state, steps, dt, pressure, flow, areas):
    p = circulation.parameters
    value = state.copy()
    value[8], value[11] = flow[:2] * 1e6
    inertia, borda = _coefficients(
        np.asarray(areas, float), p["BloodDensity"], circulation.right_valve_inertia_coefficient
    )
    resistance = np.array([0.0, p["PulArtResist"] * MMHG_TO_PA * 1e6])
    totals = np.zeros(10, dtype=np.float64)
    for _ in range(steps):
        pa = (value[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
        dp = np.array([pressure[1] - pressure[2], pressure[2] - pa]) * MMHG_TO_PA
        for k in range(2):
            old = value[9 + k] * 1e-6
            mass = inertia[k] / dt
            coefficient = mass + resistance[k]
            rhs = mass * old + dp[k]
            current = 2 * rhs / (coefficient + np.sqrt(coefficient**2 + 4 * borda[k] * abs(rhs)))
            inertial = inertia[k] * (current - old) / dt
            linear = resistance[k] * current
            quadratic = borda[k] * current * abs(current)
            error = inertial + linear + quadratic - dp[k]
            t = totals[5 * k : 5 * k + 5]
            t[0] += dt * dp[k] * current
            t[1] += dt * (borda[k] * abs(current) ** 3 + linear * current)
            t[2] += 0.5 * inertia[k] * (current - old) ** 2
            t[3] = max(t[3], abs(error))
            t[4] = max(
                t[4], abs(error) / (abs(inertial) + abs(linear) + abs(quadratic) + abs(dp[k]) + 1)
            )
            value[9 + k] = current * 1e6

        def rates(candidate):
            rate = _cpu_rates(candidate, pressure, flow, p)
            rate[9] = rate[10] = 0.0
            return rate

        k1 = rates(value)
        k2 = rates(value + dt * k1 / 2)
        k3 = rates(value + dt * k2 / 2)
        k4 = rates(value + dt * k3)
        value += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        value[8], value[11] = flow[:2] * 1e6
    return value, totals


def legacy_tricuspid(circulation, state, steps, dt, pressure, flow, area_m2):
    value = state.copy()
    value[8], value[11] = flow[:2] * 1e6
    inertia, borda = tricuspid_coefficients(area_m2, circulation.parameters["BloodDensity"])
    dp = (pressure[1] - pressure[2]) * MMHG_TO_PA
    # Work, Borda dissipation, BE dissipation, max absolute/scaled momentum error.
    totals = np.zeros(5, dtype=np.float64)
    for _ in range(steps):
        old = value[9] * 1e-6
        coefficient = inertia / dt
        rhs = coefficient * old + dp
        root = np.sqrt(coefficient**2 + 4 * borda * abs(rhs))
        current = 2 * rhs / (coefficient + root)
        inertial = inertia * (current - old) / dt
        quadratic = borda * current * abs(current)
        error = inertial + quadratic - dp
        totals += np.array(
            [
                dt * dp * current,
                dt * borda * abs(current) ** 3,
                0.5 * inertia * (current - old) ** 2,
                0,
                0,
            ]
        )
        totals[3] = max(totals[3], abs(error))
        totals[4] = max(totals[4], abs(error) / (abs(inertial) + abs(quadratic) + abs(dp) + 1))
        value[9] = current * 1e6

        def rates(candidate):
            # The reference native PV/peripheral/z13 laws are reused unchanged.
            # Their rates depend on prescribed chamber p4, never RA/RV volume.
            rate = _cpu_rates(candidate, pressure, flow, circulation.parameters)
            rate[9] = 0.0
            return rate

        k1 = rates(value)
        k2 = rates(value + dt * k1 / 2)
        k3 = rates(value + dt * k2 / 2)
        k4 = rates(value + dt * k3)
        value += dt * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        value[8], value[11] = flow[:2] * 1e6
    return value, totals
