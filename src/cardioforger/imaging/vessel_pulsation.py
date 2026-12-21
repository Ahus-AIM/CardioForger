"""Fixed source preparation for the selected pulmonary imaging appearance.

This does not change recorded circulation or mechanics. Calibration preserves
history-mean flow and area; the existing CUDA pressure-area/transport operators
remain live and differentiable. Systemic area is preserved at recorded nodes.
"""

import copy
import json
from functools import lru_cache

import numpy as np
from scipy.optimize import brentq


def circulation_compliance(raw, artery_ml, vein_ml):
    """Pulmonary compliance of a forest from the simulation's own circulation.

    The recorded pulmonary pressure is ``(V - V0) / C`` of the 0D circulation (``PulArtCompli``,
    ``PulArtVolumeUnstr`` and the venous pair, in the waveform record's provenance), so its
    volume is ``V0 + C p`` and its storage rate ``C dp/dt``. A forest of volume ``Vf`` that
    stores a share of that volume change has the relative area compliance ``C / max(Vf, Vc)`` per
    mmHg, with ``Vc = V0 + C mean(p)`` the circulation's vessel volume: the circulation's own
    relative law where the forest is smaller than the vessel, and no more storage than the
    circulation's where it is larger (a label that spans more than the simulated vessel is not
    more compliant). ``artery_ml`` and ``vein_ml`` are the forest volumes in mL."""
    document = json.loads(raw)
    parameters = (document.get("provenance") or {}).get("parameters")
    keys = {
        "artery": ("PulArtCompli", "PulArtVolumeUnstr", "pressure_mmhg", 0, artery_ml),
        "vein": ("PulVenCompli", "PulVenVolumeUnstr", "pressure_mmhg", 1, vein_ml),
    }
    if not parameters or any(k not in parameters for names in keys.values() for k in names[:2]):
        raise ValueError(
            "compliance_closure 'circulation' needs the pulmonary compliance and unstressed "
            "volume of the circulation in the waveform record's provenance (parameters)"
        )
    pressure = np.asarray(document["pressure_mmhg"], float)
    t = np.asarray(document["time_s"], float)
    out = {}
    for name, (compliance, unstressed, _, column, forest) in keys.items():
        c, v0 = float(parameters[compliance]), float(parameters[unstressed])
        circulation = v0 + c * float(np.trapezoid(pressure[:, column], t) / (t[-1] - t[0]))
        out[name] = {
            "compliance_ml_per_mmhg": c,
            "circulation_volume_ml": circulation,
            "forest_volume_ml": float(forest),
            "distensibility_per_mmhg": c / max(float(forest), circulation),
            "rule": "C / max(forest volume, circulation volume)",
        }
    return out


@lru_cache(maxsize=8)
def prepare(raw, flow_factor, distal, central, limit, resolve=False):
    """Share immutable preparation between distal and connected vessel rasters.

    ``resolve`` prepares at flow factor 1 as well (the reference pressures of the compliance
    closure); otherwise factor 1 is the unprepared source of earlier requests."""
    document = json.loads(raw)
    if flow_factor == 1 and not resolve:
        return document
    if not np.isfinite(flow_factor) or flow_factor <= 0:
        raise ValueError("Positive finite pulmonary pulsatility scale required")
    if "pulmonary_pulsation" in document.get("provenance", {}):
        raise ValueError("Pulmonary pulsation preparation must not be applied twice")
    result = copy.deepcopy(document)
    t = np.asarray(document["time_s"])
    duration = t[-1] - t[0]
    if duration <= 0 or np.any(np.diff(t) <= 0):
        raise ValueError("Increasing waveform times required")
    for connected in (False, True):
        block = result["connected_vessels"] if connected else result
        columns = (2, 3) if connected else (0, 1)
        reference_d = np.asarray((0.003, 0.02, 0.012, 0.018) if connected else (0.048, 0.072))
        new_d = np.asarray(central if connected else distal)
        pressure = np.asarray(block["pressure_mmhg"])
        flow = np.asarray(block["root_flow_m3_s"])
        reference = np.asarray(block["reference_pressure_mmhg"])
        for c in columns:
            mean_flow = np.trapezoid(flow[:, c], t) / duration
            flow[:, c] = mean_flow + flow_factor * (flow[:, c] - mean_flow)
            baseline = 1 + 0.25 * np.tanh(reference_d[c] * (pressure[:, c] - reference[c]) / 0.25)
            mean_area = np.trapezoid(baseline, t) / duration

            def residual(ref, d=new_d[c], p=pressure[:, c], target=mean_area):
                area = 1 + limit * np.tanh(d * (p - ref) / limit)
                return np.trapezoid(area, t) / duration - target

            if new_d[c] <= 0:
                raise ValueError("Pulsatile pulmonary distensibility must be positive")
            span = max(100.0, 100 * limit / new_d[c])
            reference[c] = brentq(
                residual, pressure[:, c].min() - span, pressure[:, c].max() + span
            )
        if connected:
            # The shared area bound changed from .25 to .49. Preserve aorta/cava
            # geometry at waveform nodes without changing their root flows.
            area = 0.25 * np.tanh(reference_d[:2] * (pressure[:, :2] - reference[:2]) / 0.25)
            pressure[:, :2] = reference[:2] + limit / new_d[:2] * np.arctanh(area / limit)
        block["pressure_mmhg"] = pressure.tolist()
        block["root_flow_m3_s"] = flow.tolist()
        block["reference_pressure_mmhg"] = reference.tolist()
    result["provenance"]["pulmonary_pulsation"] = {
        "policy": "user-selected",
        "flow_pulsatility_scale": flow_factor,
        "distal_distensibility_per_mmhg": distal,
        "connected_distensibility_per_mmhg": central,
        "excursion_limit": limit,
        "mean_preservation": "Trapezoidal integral over full saved history",
        "limitations": (
            "Appearance prior, not calibrated circulation; "
            "systemic interpolation between nodes can differ"
        ),
    }
    return result


def load(raw, spec):
    return prepare(
        raw,
        spec.pulsatility_scale,
        tuple(spec.distensibility_per_mmhg),
        tuple(spec.connected_distensibility_per_mmhg),
        spec.excursion_limit,
    )
