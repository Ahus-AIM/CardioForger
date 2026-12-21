"""Polychromatic X-ray attenuation: tube spectrum, explicit bases, beam hardening.

Declared models and assumptions (none of this is a calibrated scanner model):

Because line integrals are linear in the volume, the per-bin integrals are
``rw[e] * P_water + rb[e] * P_bone``; ``polychromatic_line_integrals`` therefore projects the two
basis volumes once (batched through the projector) and expands them over the bins. The
generic batched path over arbitrary per-bin volumes is ``projector.project`` with a stacked
volume and agrees to rounding (tested).
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.imaging.ct import projector
from cardioforger.imaging.ct.acquisition import mu_water_per_m

E_MIN_KEV = 20.0
K_LINE_FRACTION = 0.08
K_LINES = ((58.7, 0.8), (67.7, 0.2))
SOFT_THRESHOLD_HU = 100.0
AL_DENSITY_G_CM3 = 2.699
IODINE_K_EDGE_KEV = 33.1694
_IODINE_ENERGY = np.array([20.0, 30.0, 33.1694, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0])
_IODINE_MU_BELOW = np.array([25.43, 8.561, 6.553])
_IODINE_MU_ABOVE = np.array([35.82, 22.10, 12.32, 7.579, 3.510, 1.942, 0.6978, 0.3663])
IODINE_SOURCE = "https://pml.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z53.html"

_ENERGY_KEV = np.array([20.0, 30.0, 40.0, 50.0, 60.0, 80.0, 100.0, 150.0, 200.0])
# NIST XCOM mass attenuation coefficients, cm^2/g (with coherent scattering).
_MU_RHO = {
    "water": np.array([0.8096, 0.3756, 0.2683, 0.2269, 0.2059, 0.1837, 0.1707, 0.1505, 0.1370]),
    "aluminium": np.array([3.441, 1.128, 0.5685, 0.3681, 0.2778, 0.2018, 0.1704, 0.1378, 0.1223]),
    "bone": np.array([4.001, 1.331, 0.6655, 0.4242, 0.3148, 0.2229, 0.1855, 0.1480, 0.1309]),
}
SOURCE = "NIST XCOM (water, aluminium, ICRU-44 cortical bone), log-log interpolation"


def mass_attenuation_cm2_g(material, energy_kev):
    """Log-log interpolated NIST mass attenuation (cm^2/g); energies must lie in 20-200 keV."""
    energy = np.asarray(energy_kev, dtype=float)
    if energy.min() < _ENERGY_KEV[0] or energy.max() > _ENERGY_KEV[-1]:
        raise ValueError("Energy outside the tabulated 20-200 keV range")
    if material == "iodine":
        below = np.exp(
            np.interp(np.log(energy), np.log(_IODINE_ENERGY[:3]), np.log(_IODINE_MU_BELOW))
        )
        above = np.exp(
            np.interp(np.log(energy), np.log(_IODINE_ENERGY[2:]), np.log(_IODINE_MU_ABOVE))
        )
        return np.where(energy < IODINE_K_EDGE_KEV, below, above)
    return np.exp(np.interp(np.log(energy), np.log(_ENERGY_KEV), np.log(_MU_RHO[material])))


@dataclass(frozen=True)
class SpectrumModel:
    kvp: int
    energies_kev: np.ndarray  # (bins,)
    weights: np.ndarray  # (bins,) detector signal weights, sum to one
    water_ratio: np.ndarray  # mu_w(E) / spectrum-effective mu_w
    bone_ratio: np.ndarray  # mu_bone(E) / spectrum-effective mu_bone
    effective_energy_kev: float
    filtration_mm_al: float

    def describe(self):
        return {
            "kvp": self.kvp,
            "bins": len(self.energies_kev),
            "energies_kev": self.energies_kev.tolist(),
            "weights": self.weights.tolist(),
            "mean_energy_kev": float((self.weights * self.energies_kev).sum()),
            "effective_energy_kev": self.effective_energy_kev,
            "filtration_mm_al": self.filtration_mm_al,
            "soft_threshold_hu": SOFT_THRESHOLD_HU,
            "model": "Kramers bremsstrahlung + W K lines, Al filtration, energy-integrating "
            "detector, water + cortical-bone decomposition; " + SOURCE,
        }


def build_spectrum(kvp, bins=10, filtration_mm_al=6.0, *, iodine=False, extra_edges_kev=()):
    """Detector-weighted spectrum on ``bins`` energy bins for tube voltage ``kvp``."""
    if not 2 <= bins <= 64:
        raise ValueError("bins must lie in [2, 64]")
    top = float(kvp)
    edges = np.linspace(E_MIN_KEV, top, bins + 1)
    if iodine:
        edges = np.unique(np.append(edges, IODINE_K_EDGE_KEV))
    extra = np.asarray(extra_edges_kev, dtype=float)
    if not np.isfinite(extra).all() or np.any((extra < E_MIN_KEV) | (extra > top)):
        raise ValueError("Additional energy edges must lie within the source spectrum")
    if extra.size:
        edges = np.unique(np.concatenate((edges, extra)))
    energy = 0.5 * (edges[:-1] + edges[1:])
    width = np.diff(edges)
    fluence = (top - energy) / energy * width  # Kramers, photons per bin (arbitrary scale)
    line_total = K_LINE_FRACTION * fluence.sum() / (1 - K_LINE_FRACTION)
    for line_energy, share in K_LINES:
        if line_energy < top:
            fluence[np.searchsorted(edges, line_energy, side="right") - 1] += line_total * share
    mu_al = mass_attenuation_cm2_g("aluminium", energy) * AL_DENSITY_G_CM3  # 1/cm
    fluence = fluence * np.exp(-mu_al * filtration_mm_al / 10.0)
    weights = fluence * energy
    weights = weights / weights.sum()
    mu_w = mass_attenuation_cm2_g("water", energy)
    mu_b = mass_attenuation_cm2_g("bone", energy)
    mean_w, mean_b = float((weights * mu_w).sum()), float((weights * mu_b).sum())
    effective = float(
        np.exp(np.interp(np.log(mean_w), np.log(_MU_RHO["water"])[::-1], np.log(_ENERGY_KEV)[::-1]))
    )
    return SpectrumModel(
        kvp, energy, weights, mu_w / mean_w, mu_b / mean_b, effective, float(filtration_mm_al)
    )


def split_hu(hu, kvp, soft_threshold_hu=SOFT_THRESHOLD_HU):
    """Water-like and bone-like attenuation (1/m at the effective energy) of a prior HU."""
    water = mu_water_per_m(kvp)
    total = water * (1.0 + hu / 1000.0)
    soft = water * (1.0 + min(hu, soft_threshold_hu) / 1000.0)
    return soft, total - soft


def line_integrals_per_bin(basis_integrals, model):
    """Expand ``(2, rows, cols)`` water/bone basis line integrals to ``(bins, rows, cols)``."""
    device = basis_integrals.device
    rw = torch.as_tensor(model.water_ratio, dtype=torch.float64, device=device)
    rb = torch.as_tensor(model.bone_ratio, dtype=torch.float64, device=device)
    result = rw[:, None, None] * basis_integrals[0] + rb[:, None, None] * basis_integrals[1]
    if len(basis_integrals) == 3:
        # mg I/ml = 0.001 g/cm3; cm^-1 to m^-1 multiplies by 100.
        ri = torch.as_tensor(
            0.1 * mass_attenuation_cm2_g("iodine", model.energies_kev),
            dtype=torch.float64,
            device=device,
        )
        result = result + ri[:, None, None] * basis_integrals[2]
    return result


def detector_line_integral(per_bin, model):
    """``-log(sum_e w_e exp(-P_e))`` (stable log-sum-exp), shape (rows, cols)."""
    weights = torch.as_tensor(model.weights, dtype=torch.float64, device=per_bin.device)
    return -torch.logsumexp(torch.log(weights)[:, None, None] - per_bin, dim=0)


def polychromatic_line_integrals(
    volume_water, volume_bone, grid, acquisition, angle, model, *, backend="torch"
):
    """Polychromatic ``-log`` signal of one projection from the two basis volumes (1/m)."""
    basis = projector.project(
        torch.stack((volume_water, volume_bone)), grid, acquisition, angle, backend=backend
    )
    return detector_line_integral(line_integrals_per_bin(basis, model), model)


class WaterLinearisation:
    """Monotone map from polychromatic water line integral to the monochromatic one."""

    def __init__(self, model, kvp, max_path_m=1.0, samples=4096):
        mu_ref = mu_water_per_m(kvp)
        path = np.linspace(0.0, max_path_m, samples)
        per_bin = mu_ref * model.water_ratio[:, None] * path[None, :]
        signal = -np.log((model.weights[:, None] * np.exp(-per_bin)).sum(0))
        if (np.diff(signal) <= 0).any():
            raise ValueError("Water response is not monotone; cannot linearise")
        self.signal, self.reference = signal, mu_ref * path

    def __call__(self, line_integrals, chunk_elements=1 << 26):
        """Elementwise, so applied in chunks of leading-axis slices (identical values) to
        bound the float64 workspace of large detectors."""
        if line_integrals.dim() > 1 and line_integrals.numel() > chunk_elements:
            step = max(1, chunk_elements // line_integrals[0].numel())
            return torch.cat(
                [
                    self._apply(line_integrals[i : i + step])
                    for i in range(0, len(line_integrals), step)
                ]
            )
        return self._apply(line_integrals)

    def _apply(self, line_integrals):
        signal = torch.as_tensor(self.signal, dtype=torch.float64, device=line_integrals.device)
        reference = torch.as_tensor(
            self.reference, dtype=torch.float64, device=line_integrals.device
        )
        value = line_integrals.double().clamp(min=0.0)
        top = len(signal) - 1
        index = torch.searchsorted(signal, value.contiguous()).clamp(1, top)
        low, high = signal[index - 1], signal[index]
        fraction = ((value - low) / (high - low)).clamp(0.0, 1.0)
        corrected = reference[index - 1] + fraction * (reference[index] - reference[index - 1])
        # Beyond the table (photon starvation): continue with the last slope.
        slope = (reference[top] - reference[top - 1]) / (signal[top] - signal[top - 1])
        corrected = torch.where(
            value > signal[top], reference[top] + (value - signal[top]) * slope, corrected
        )
        return corrected.to(line_integrals.dtype)


class SpatialWaterLinearisation:
    """Invert each detector ray's own filtered water curve with bounded workspace.

    28 bisections bound the attenuation error by (p/min(rw)+1)/2**28.
    The workspace is bounded to roughly two million spectral samples per chunk.
    """

    def __init__(self, model, profile_weights):
        self.model, self.weights = model, profile_weights

    def __call__(self, line_integrals):
        rw = torch.as_tensor(
            self.model.water_ratio, dtype=torch.float64, device=line_integrals.device
        )[:, None, None]
        logw = torch.log(self.weights)[None]
        chunk = max(1, (1 << 21) // self.weights.numel())
        result = torch.empty_like(line_integrals)
        for start in range(0, len(line_integrals), chunk):
            target = line_integrals[start : start + chunk].clamp(min=0)
            low = torch.zeros_like(target)
            high = target / float(self.model.water_ratio.min()) + 1
            for _ in range(28):
                middle = (low + high) / 2
                response = -torch.logsumexp(logw - middle[:, None] * rw[None], dim=1)
                low = torch.where(response < target, middle, low)
                high = torch.where(response < target, high, middle)
            result[start : start + chunk] = torch.where(target == 0, 0, (low + high) / 2)
        return result
