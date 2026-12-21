# ECG

Every run records a 12-lead ECG in `<output>/run/ecg/`: `chunk-*.csv` in millivolts, `chunk-*.npz` in
volts and a `manifest.json`. The same samples are in the beat record as `ecg_leads_v`.

The leads are computed from the electrical state of the heart with fixed weights. The weights assume an
unbounded homogeneous conductor, not a torso. Leads I, II and V1 to V6 are projected; III, aVR, aVL and
aVF follow from them. The default weights are in `data/main-root12/prepared/ecg-main`.

## Other electrode positions

```bash
uv run cardioforger ecg-prepare \
  --electrical-prepared data/main-root12/prepared/electrical-main \
  --feedback-prepared data/main-root12/prepared/feedback \
  --config ecg-config.json --output data/my-ecg-weights
```

`ecg-config.json` follows `ECGConfig` in `config.py`: `electrodes_m` holds nine positions in the order
RA, LA, LL, V1 to V6; `intracellular_s_per_m` holds the three conductivities along fiber, sheet and
normal; `bath_s_per_m` is the conductivity of the surrounding medium. `--illustrative-uncalibrated`
uses the built-in example positions instead of a file. In the heart frame x points to the patient's
left, y to the back and z to the head, so chest electrodes have negative y.

## Limits

- The electrode positions and conductivities of the default weights are illustrative, not calibrated.
- The weights use the resting geometry: the ECG does not include the effect of heart motion.

References: openCARP [extracellular potentials](https://opencarp.org/documentation/examples/02_ep_tissue/07_extracellular)
and [lead fields](https://opencarp.org/documentation/examples/02_ep_tissue/09_leadfield).
