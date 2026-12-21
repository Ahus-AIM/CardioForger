"""Unfiltered signed-linear ECG display, without per-lead/beat normalization."""

import html
import json
from pathlib import Path

import numpy as np

from cardioforger.ecg.leads import LEADS


def write_report(output, *, metadata=None):
    output = Path(output)
    manifest = json.loads((output / "manifest.json").read_text())
    times, values = [], []
    for chunk in manifest["chunks"]:
        with np.load(output / chunk["path"], allow_pickle=False) as data:
            times.extend(data["time_s"])
            values.extend(data["leads_v"] * 1000)
    if not times:
        raise ValueError("No committed ECG samples to display")
    times, values = np.asarray(times), np.asarray(values)
    low, high = float(values.min()), float(values.max())
    span = max(high - low, 1e-9)
    low -= span * 0.05
    high += span * 0.05
    width, height = 900, 12 * 82
    duration = max(float(times[-1] - times[0]), 1e-9)
    rows = []
    for lead, name in enumerate(LEADS):
        top = lead * 82
        x = 80 + (times - times[0]) / duration * 800
        y = top + 65 - (values[:, lead] - low) / (high - low) * 55
        coords = " ".join(f"{a:.3f},{b:.3f}" for a, b in zip(x, y, strict=True))
        rows.append(
            f'<text x="8" y="{top + 35}">{name}</text>'
            f'<text x="8" y="{top + 55}" font-size="10">mV</text>'
            f'<polyline points="{coords}" fill="none" stroke="#176b8b" stroke-width="1.2"/>'
        )
    document = f"""<!doctype html><meta charset="utf-8"><title>Synthetic ECG</title>
<style>body{{font-family:system-ui;max-width:1000px;margin:2em auto}}svg{{width:100%}}</style>
<h1>Uncalibrated synthetic ECG</h1><p>Homogeneous infinite conductor, reference geometry.
No clinical electrode registration or torso model. Unfiltered signals, all leads share
linear signed range {low:.6g} to {high:.6g}mV. No per-lead normalization.</p>
<p>Actual electrical timestamps {times[0]:.9g} to {times[-1]:.9g}s; {len(times)} samples.</p>
<svg viewBox="0 0 {width} {height}" role="img" aria-label="Twelve synthetic ECG leads">
{"".join(rows)}</svg>
<details><summary>Provenance</summary>
<pre>{html.escape(json.dumps(metadata or manifest, indent=2))}</pre></details>"""
    temporary = output / "ecg.partial.html"
    temporary.write_text(document)
    temporary.replace(output / "ecg.html")
    return output / "ecg.html"


def write_diagnostic_panel(output, waveform_directory, *, coupled_proof=None):
    """Self-contained canonical-report fragment; actual samples, signed linear axes."""
    waveform_directory = Path(waveform_directory)
    manifest = json.loads((waveform_directory / "manifest.json").read_text())
    times, values = [], []
    for chunk in manifest["chunks"]:
        with np.load(waveform_directory / chunk["path"], allow_pickle=False) as data:
            times.extend(data["time_s"])
            values.extend(data["leads_v"] * 1000)
    times, values = np.asarray(times), np.asarray(values)
    if len(times) == 0:
        raise ValueError("No committed ECG data for diagnostic")
    limit = max(float(np.abs(values).max()) * 1.05, 1e-9)
    duration = max(float(times[-1] - times[0]), 1e-9)
    rows = []
    for i, name in enumerate(LEADS):
        left, top = (i % 3) * 330, (i // 3) * 110
        x = left + 40 + (times - times[0]) / duration * 275
        y = top + 67 - values[:, i] / limit * 32
        coords = " ".join(f"{a:.3f},{b:.3f}" for a, b in zip(x, y, strict=True))
        rows.append(
            f'<text fill="#17212b" x="{left + 8}" y="{top + 20}" font-size="14">{name} (mV)</text>'
            f'<line x1="{left + 40}" x2="{left + 315}" y1="{top + 67}" '
            f'y2="{top + 67}" stroke="#ddd"/>'
            f'<polyline points="{coords}" fill="none" stroke="#126b85" stroke-width="1.3"/>'
            f'<text fill="#17212b" x="{left + 40}" y="{top + 104}" font-size="10">'
            f"{times[0] * 1000:.3f}ms</text>"
            f'<text fill="#17212b" x="{left + 250}" y="{top + 104}" font-size="10">'
            f"{times[-1] * 1000:.3f}ms</text>"
        )
    proof = ""
    trace_path = waveform_directory / "trace.json"
    source = "The source geometry and conductor weights are fixed."
    if trace_path.exists():
        trace = json.loads(trace_path.read_text())
        source_time_ms = trace["source_mechanical_time_s"] * 1000
        source = (
            f"The voltage evolves with the solved {source_time_ms:.6g} ms mechanics/stretch "
            "frozen; the conductor also uses fixed reference weights."
        )
    if coupled_proof is not None and Path(coupled_proof).exists():
        comparison = json.loads(Path(coupled_proof).read_text())
        errors = comparison["physical_state_maximum_errors"]
        proof = (
            f"<p>Full coupled observer isolation: position {errors['position']:.3g}m, "
            f"voltage {errors['voltage']:.3g}V, "
            f"calcium {errors['calcium']:.3g}mM maximum differences. "
            f"{comparison['native_steps']} native EP updates; identical solver work/acceptance. "
            "This is one local step.</p>"
        )
    text = f"""<section id="karlsruhe-synthetic-ecg" class="ecg-evidence">
<h2>Passive synthetic ECG</h2>
<p>Homogeneous infinite conductor and fixed reference geometry. Explicit illustrative electrodes
and intracellular conductivities; no calibrated torso model or clinical ECG claim.</p>
<p>{len(times)} actual samples from {times[0] * 1000:.3f} to {times[-1] * 1000:.3f}ms.
{source} This partial electrical window does not establish QRS/T-wave duration or a cycle.
All leads use one signed linear scale ±{limit:.5g}mV, without lead normalization or filtering.</p>
<svg viewBox="0 0 990 440" style="width:100%;height:auto;background:white" role="img"
aria-label="Partial synthetic twelve-lead ECG">
{"".join(rows)}</svg>{proof}
<details><summary>ECG sampling and source provenance</summary><pre style="white-space:pre-wrap">
{html.escape(json.dumps(manifest, indent=2))}</pre></details></section>"""
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".partial")
    temporary.write_text(text)
    temporary.replace(output)
    return output


def write_png(waveform_directory, output=None):
    """Publication/export artifact: twelve leads, common signed linear mV axes."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    directory = Path(waveform_directory)
    manifest = json.loads((directory / "manifest.json").read_text())
    times, values = [], []
    for chunk in manifest["chunks"]:
        with np.load(directory / chunk["path"], allow_pickle=False) as data:
            times.extend(data["time_s"])
            values.extend(data["leads_v"] * 1000)
    times, values = np.asarray(times), np.asarray(values)
    if len(times) < 1:
        raise ValueError("No committed ECG samples")
    limit = max(float(np.abs(values).max()) * 1.05, 1e-9)
    figure, axes = plt.subplots(
        4, 3, figsize=(14, 9), sharex=True, sharey=True, layout="constrained"
    )
    for index, axis in enumerate(axes.flat):
        axis.plot(times * 1000, values[:, index], linewidth=1.1, color="#176b8b")
        axis.axhline(0, color=".7", linewidth=0.5)
        axis.set_title(LEADS[index], loc="left", fontsize=10)
        axis.set_ylim(-limit, limit)
        axis.grid(alpha=0.2)
        if index % 3 == 0:
            axis.set_ylabel("Potential (mV)")
        if index >= 9:
            axis.set_xlabel("Actual electrical time (ms)")
    figure.suptitle(
        "Uncalibrated synthetic ECG: partial frozen-mechanics EP interval\n"
        "Homogeneous conductor, fixed reference weights; unfiltered, no lead normalization"
    )
    output = directory / "ecg-12-lead.png" if output is None else Path(output)
    temporary = output.with_suffix(".partial")
    figure.savefig(temporary, format="png", dpi=180)
    plt.close(figure)
    temporary.replace(output)
    return output
