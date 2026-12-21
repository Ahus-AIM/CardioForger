# Beat record

The whole-model command saves the state of its three beats in `<output>/full-beat/`; the launcher of the reference heart saves a run in `<output>/run/`.

```python
from cardioforger.core.beat_record import BeatRecord

rec = BeatRecord.open("runs/first/full-beat")
rec.times  # saved times in seconds
frame = rec.at_time(rec.times[3])  # a saved step; other times raise an error
frame.position  # (nodes, 3) node positions in metres
rec.series("pressure_mmhg_lv_ra_rv_la")  # one field over all saved steps
rec.activation_time_s  # first activation time per cell
```

Nodes are in the order of the `case/case.npz` of the run (`<output>/sac/250/case/case.npz` for the default heart, `data/main-root12/prepared/mechanics/case.npz` for the reference heart). Valve shells use the same frame.

## Files

| File | Content |
| --- | --- |
| `beat-manifest.json` | Layout version, cadence, array names and provenance |
| `beat-static.npz` | Arrays that do not change in time (mesh connectivity, shell topology) |
| `record.zarr/` | Time-dependent arrays in Zarr v3, one group per 50 steps |
| `ecg/` | Lead voltages as CSV and NPZ with a manifest |
| `metrics.json` | Solver metrics per step |
| `checkpoint*.pt` | Restart state for `--resume` |

## Frame fields

| Field | Meaning |
| --- | --- |
| `time_s`, `index` | Time and step index |
| `position`, `velocity` | Node position (m) and velocity (m/s) |
| `stretch`, `tension_pa` | Fiber stretch and active tension per cell |
| `voltage_mv`, `voltage_purkinje_mv` | Membrane voltage of the myocardium and of the Purkinje network |
| `pressure_mmhg_lv_ra_rv_la` | Chamber pressures |
| `circulation` | State of the closed-loop circulation |
| `ecg_leads_v` | 12-lead ECG sample |
| `shell_<valve>_position_m`, `_velocity_m_s`, `_area_m2`, `_pressure_pa` | Leaflet shells of the `aortic`, `mitral`, `pulmonary` and `tricuspid` valves |
| `fluid_flow_m3_s_av_mv_pv`, `fluid_kinetic_energy_j` | Coarse chamber flow |

## Record detail

| | `economic` (default) | `--record-detail detailed` |
| --- | --- | --- |
| Cadence | 2 ms (`--record-interval-ms N`) | 1 ms |
| Position, velocity, stretch | 16-bit integers per chunk | float64 |
| Tension, voltage | 8-bit integers per chunk | float64, float16 |
| Acceleration | not stored | float64 |
| Shells, circulation, pressures | float64 | float64 |

The loader returns physical values. The error of an integer-coded value is at most half a step: about
3 um in position and 1.65 kPa in tension.
