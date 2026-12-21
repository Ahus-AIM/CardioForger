"""Export the recorded circulation to the shared imaging vessel-motion surrogate.

python -m cardioforger.components.mr_pulmonary_waveforms \
    RUN --settings EFFECTIVE_SETTINGS_XML --output waveforms.json

Requires a unified beat, saved pulmonary venous interface flow, and matching
runtime XML fingerprint. No missing pressure/flow is replaced by a template.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from cardioforger.core.beat_record import BeatRecord
from cardioforger.core.hashing import file_sha256
from cardioforger.core.settings_tree import read_settings


def export(run, settings, output):
    run, settings, output = Path(run).resolve(), Path(settings).resolve(), Path(output)
    metrics = json.loads((run / "metrics.json").read_text())
    digest = file_sha256(settings)
    if metrics.get("configuration", {}).get("runtime_settings_sha256") != digest:
        raise ValueError("Supply the exact effective XML matching the recorded runtime settings")
    record = BeatRecord.open(run)
    state = record.series("circulation")
    interface = record.series("fluid_flow_m3_s_av_mv_pv")
    if state is None or interface is None:
        raise ValueError("Recorded circulation and pulmonary venous interface flow required")
    root = read_settings(settings)
    circ = root.find("Plugins/Circulation/Circs/Circ_1")
    if circ.findtext("Type", "").strip() != "CircWholeHeartValvesDynamic":
        raise ValueError("Only the recorded 17-state dynamic-valve circulation is supported")
    p = {x.tag: float(x.text) for x in circ.find("CircParameters")}
    tuning = metrics["configuration"].get("hemodynamic_tuning") or {}
    p["SysVenResist"] = tuning.get("systemic_venous_resistance", p["SysVenResist"])
    pressure = np.column_stack(
        [
            (state[:, 5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"],
            (state[:, 6] - p["PulVenVolumeUnstr"]) / p["PulVenCompli"],
        ]
    )
    flow = np.column_stack((state[:, 10] * 1e-6, interface[:, 2]))
    chamber = record.series("pressure_mmhg_lv_ra_rv_la")
    if chamber is None or not np.isfinite(chamber).all():
        raise ValueError("Recorded chamber pressures required for systemic venous return")
    systemic_pressure = np.column_stack(
        [
            (state[:, 1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"],
            (state[:, 2] - p["SysVenVolumeUnstr"]) / p["SysVenCompli"],
        ]
    )
    connected_pressure = np.column_stack((systemic_pressure, pressure))
    connected_flow = np.column_stack(
        (
            interface[:, 0],
            (systemic_pressure[:, 1] - chamber[:, 1]) / p["SysVenResist"] * 1e-6,
            flow,
        )
    )
    result = {
        "schema": 1,
        "connected_vessels": {
            "columns": ["aorta", "cava", "pulmonary_artery", "pulmonary_vein"],
            "pressure_mmhg": connected_pressure.tolist(),
            "root_flow_m3_s": connected_flow.tolist(),
            "reference_pressure_mmhg": connected_pressure.mean(0).tolist(),
            "provenance": {
                "aortic_flow": "actual fluid_flow_m3_s_av_mv_pv[:,0], never stale circulation q8",
                "caval_flow": "(systemic venous pressure - RA pressure)/SysVenResist, ml/s to m3/s",
                "pressure": "(recorded systemic/pulmonary volume - unstressed)/XML compliance",
                "allocation": "IVC/SVC fraction explicitly configured at raster preparation",
            },
        },
        "time_s": record.times.tolist(),
        "pressure_mmhg": pressure.tolist(),
        "root_flow_m3_s": flow.tolist(),
        "reference_pressure_mmhg": pressure.mean(0).tolist(),
        "provenance": {
            "run": str(run),
            "manifest_sha256": file_sha256(run / "beat-manifest.json"),
            "settings": str(settings),
            "settings_sha256": digest,
            "pressure": "(PA/PV volume - unstressed volume)/effective XML compliance",
            "arterial_flow": "circulation[:,10], pulmonary valve RV outflow, ml/s to m3/s",
            "venous_flow": "fluid_flow_m3_s_av_mv_pv[:,2], PV return, NOT pulmonary valve",
            "parameters": {k: v for k, v in p.items() if k.startswith("Pul")},
        },
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--settings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    export(args.run, args.settings, args.output)


if __name__ == "__main__":
    main()
