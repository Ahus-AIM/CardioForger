"""Multi-peak adipose spectrum as a steady-state multiplier of the single-peak fat history.

The cine history carries one spin per cell at the material's single chemical shift (fat -3.4 ppm).
A declared spectrum (components of relative amplitude at several shifts, optionally a water
compartment) replaces that single peak in the steady state: per cell the ratio of the net
spectrum's bSSFP echo magnitude to the single-peak echo magnitude, both evaluated for the cell's
own flip (B1 and slice-profile position) and its own field (B0 map or protocol), scales the cell's
proton density. The ratio comes from a table over (field, flip scale) built once per scan with the
simulator's own RF and relaxation primitives (``phase_fold.steady_state_echo``), so the extra cost
is one bilinear lookup per frame.

Declared approximation: exact for static fat in steady state; fat is not re-solved through
transients, motion or flow (epicardial fat moves slowly against T1 260 ms), the phase of the net
echo against the single-peak echo is not applied (only its magnitude; the receipt records the
largest neglected phase), the spectrum's components share one T1 and one T2 unless declared
per component, and the ratio is clamped to ``MAX_RATIO`` where the single-peak echo is near a null.
"""

import hashlib
import json
from dataclasses import dataclass
from importlib.resources import files
from pathlib import Path

import numpy as np
import torch

from .phase_fold import steady_state_echo
from .tensor_acquisition_effects import chemical_shift_hz

MAX_RATIO = 4.0
FREQUENCY_STEP_HZ = 4.0
SCALE_STEPS = 33


@dataclass(frozen=True)
class FatSpectrum:
    components: tuple  # ((shift_ppm, amplitude, t2_ms or None), ...), amplitudes sum to 1
    water_fraction: float
    water: tuple  # (t1_ms, t2_ms)
    t2_override_ms: float | None
    identity: str
    name: str
    record: dict


def _need(entry, keys, where):
    for key in keys:
        if key not in entry:
            raise ValueError(f"fat spectrum {where}: '{key}' missing")
    for key in keys:
        if key.endswith("source") and not str(entry[key]).strip():
            raise ValueError(
                f"fat spectrum {where}: '{key}' must state where the number comes from"
            )


def resolve_config(path):
    path = Path(path)
    if path.is_absolute() or path.exists():
        return path
    return Path(str(files("cardioforger.imaging") / "configs" / path))


def load_fat_spectrum(config, *, water_fraction=None, t2_ms=None):
    """Load a declared spectrum; every number must carry its ``source``."""
    path = resolve_config(config)
    raw = path.read_bytes()
    document = json.loads(raw)
    _need(
        document, ("schema", "name", "components", "water_fraction", "water_compartment"), "config"
    )
    components = []
    for index, entry in enumerate(document["components"]):
        _need(
            entry,
            ("shift_ppm", "shift_source", "amplitude", "amplitude_source", "t2_source"),
            f"component {index}",
        )
        t2 = entry.get("t2_ms")
        if t2 is not None and not t2 > 0:
            raise ValueError(f"fat spectrum component {index}: t2_ms must be positive")
        if not entry["amplitude"] >= 0 or not np.isfinite(entry["shift_ppm"]):
            raise ValueError(
                f"fat spectrum component {index}: finite shift and nonnegative amplitude required"
            )
        components.append(
            (
                float(entry["shift_ppm"]),
                float(entry["amplitude"]),
                None if t2 is None else float(t2),
            )
        )
    total = sum(a for _, a, _ in components)
    if not components or abs(total - 1.0) > 0.01:
        raise ValueError(f"fat spectrum amplitudes must sum to 1 within 0.01 (got {total:.4f})")
    components = tuple((p, a / total, t2) for p, a, t2 in components)
    _need(document["water_fraction"], ("value", "source"), "water_fraction")
    _need(
        document["water_compartment"],
        ("pd_relative", "t1_ms", "t2_ms", "source"),
        "water_compartment",
    )
    wf = document["water_fraction"]["value"] if water_fraction is None else water_fraction
    if not 0 <= wf < 1:
        raise ValueError("fat spectrum water_fraction must be in [0, 1)")
    if t2_ms is not None and not t2_ms > 0:
        raise ValueError("fat spectrum t2_ms must be positive")
    water = document["water_compartment"]
    identity = hashlib.sha256(
        raw + json.dumps({"water_fraction": wf, "t2_ms": t2_ms}, sort_keys=True).encode()
    ).hexdigest()
    record = {
        "name": document["name"],
        "config": str(path),
        "identity_sha256": identity,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "components": [
            {"shift_ppm": p, "amplitude": round(a, 6), "t2_ms": t2} for p, a, t2 in components
        ],
        "water_fraction": wf,
        "water_fraction_source": document["water_fraction"]["source"]
        if water_fraction is None
        else "block override",
        "t2_override_ms": t2_ms,
        "sources": sorted(
            {
                entry[k]
                for entry in document["components"]
                for k in ("shift_source", "amplitude_source")
            }
        ),
    }
    return FatSpectrum(
        components, float(wf), (float(water["t1_ms"]), float(water["t2_ms"])), t2_ms,
        identity, document["name"], record,
    )  # fmt: skip


def _echo(pd, t1, t2, frequency, scale, flip_deg, tr_s, te_s):
    shape = frequency.shape
    full = lambda v: torch.full(shape, float(v), dtype=torch.float64, device=frequency.device)  # noqa: E731
    return steady_state_echo(full(pd), full(t1), full(t2), frequency, flip_deg, scale, tr_s, te_s)


def spectrum_echoes(spectrum, fat, *, field_t, frequency_b0, scale, flip_deg, tr_s, te_s):
    """Complex echoes (net spectrum, single main peak) for FP64 tensors of field and flip scale.

    ``fat`` = (pd, t1_ms, t2_ms, shift_ppm) of the fat role; the single peak sits at ``shift_ppm``.
    """
    pd, t1, t2, main_ppm = fat
    ppm_hz = float(chemical_shift_hz(1.0, field_t))
    f = frequency_b0.to(torch.float64)
    scale = scale.to(torch.float64)
    single = _echo(pd, t1, t2, f + main_ppm * ppm_hz, scale, flip_deg, tr_s, te_s)
    net = torch.zeros_like(single)
    for shift, amplitude, component_t2 in spectrum.components:
        value = component_t2 or spectrum.t2_override_ms or t2
        net = net + amplitude * _echo(
            pd, t1, value, f + shift * ppm_hz, scale, flip_deg, tr_s, te_s
        )
    net = (1 - spectrum.water_fraction) * net
    if spectrum.water_fraction > 0:
        net = net + spectrum.water_fraction * _echo(
            pd, *spectrum.water, f, scale, flip_deg, tr_s, te_s
        )
    return net, single


class FatMultiplier:
    """Per-cell |net spectrum echo| / |single-peak echo| from a (field, flip scale) table."""

    def __init__(
        self, spectrum, fat, *, field_t, flip_deg, tr_s, te_s, frequency_range_hz, scale_max, device
    ):
        self.spectrum, self.fat = spectrum, fat
        low, high = frequency_range_hz
        n = int(np.ceil((high - low) / FREQUENCY_STEP_HZ)) + 1
        self.f_axis = torch.linspace(low, high, n, dtype=torch.float64, device=device)
        self.s_axis = torch.linspace(
            0.0, scale_max, SCALE_STEPS, dtype=torch.float64, device=device
        )
        grid_f, grid_s = torch.meshgrid(self.f_axis, self.s_axis, indexing="ij")
        net, single = spectrum_echoes(
            spectrum, fat, field_t=field_t, frequency_b0=grid_f, scale=grid_s,
            flip_deg=flip_deg, tr_s=tr_s, te_s=te_s,
        )  # fmt: skip
        self.table = torch.stack(
            (net.real, net.imag, single.real, single.imag)
        ).float()  # (4, nf, ns)
        ratio = net.abs() / single.abs().clamp_min(1e-9)
        valid = single.abs() > 1e-6
        phase = torch.rad2deg(torch.angle(net * torch.conj(single))).abs()
        usable = valid & (grid_s > 0.2 * scale_max)
        self.neglected_phase_deg = float(phase[usable].max()) if bool(usable.any()) else 0.0
        self.table_ratio = {
            "frequency_range_hz": [float(low), float(high)],
            "scale_max": float(scale_max),
            "ratio_min_max": [float(ratio[valid].min()), float(ratio[valid].max())]
            if bool(valid.any())
            else None,
        }

    def __call__(self, frequency_b0, scale):
        """Multiplier (same shape as the inputs); 1 where the single-peak echo is negligible."""
        f_low, f_high = float(self.f_axis[0]), float(self.f_axis[-1])
        s_high = float(self.s_axis[-1])
        fx = ((frequency_b0.float() - f_low) / (f_high - f_low) * 2 - 1).clamp(-1, 1)
        sx = (scale.float() / s_high * 2 - 1).clamp(-1, 1)
        grid = torch.stack((sx, fx), -1).reshape(
            1, 1, -1, 2
        )  # x: scale axis (W), y: field axis (H)
        sampled = torch.nn.functional.grid_sample(
            self.table.to(frequency_b0.device)[None], grid,
            mode="bilinear", padding_mode="border", align_corners=True,
        )  # (1, 4, 1, N)  # fmt: skip
        values = sampled.reshape(4, -1)
        net = torch.complex(values[0], values[1])
        single = torch.complex(values[2], values[3])
        ratio = net.abs() / single.abs().clamp_min(1e-9)
        ratio = torch.where(single.abs() > 1e-6, ratio.clamp(max=MAX_RATIO), torch.ones_like(ratio))
        return ratio.reshape(frequency_b0.shape)


def fat_role(materials):
    """(pd, t1, t2, shift_ppm) of the role carrying a nonzero chemical shift, and its ppm."""
    column = materials[:, 3]
    rows = torch.nonzero(column != 0).flatten()
    if len(rows) == 0:
        raise ValueError("fat_spectrum needs a role with a nonzero chemical shift (fat)")
    row = materials[int(rows[0])]
    return (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
