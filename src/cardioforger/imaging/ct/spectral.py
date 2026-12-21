"""Ideal spectral acquisition on fixed CT paths; no material-decomposition inverse.

Photon windows count photons, unlike the existing energy-integrating response.
HA is additive Ca10(PO4)6(OH)2 in mg hydroxyapatite/ml of carrier, not mg Ca/ml.
No charge sharing, pileup, detector blur, scatter or electronics are simulated.
"""

from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.imaging.ct import spectrum, tensor_effects, tensor_materials
from cardioforger.imaging.ct.acquisition import mu_water_per_m
from cardioforger.imaging.ct.tensor_controls import control_scope, scalar, scanner_value

_ENERGIES = np.array([20, 30, 40, 50, 60, 80, 100, 150, 200], dtype=float)
# NIST elemental mass attenuation, cm²/g, same log-log convention as spectrum.py.
_ELEMENT_MU = np.array(
    [
        [13.06, 4.080, 1.830, 1.019, 0.6578, 0.3656, 0.2571, 0.1674, 0.1376],
        [5.352, 1.700, 0.8096, 0.4916, 0.3494, 0.2324, 0.1865, 0.1432, 0.1250],
        [0.8651, 0.3779, 0.2585, 0.2132, 0.1907, 0.1678, 0.1551, 0.1361, 0.1237],
        [0.3695, 0.3570, 0.3458, 0.3355, 0.3260, 0.3091, 0.2944, 0.2651, 0.2429],
    ]
)
_MASSES = np.array([10 * 40.078, 6 * 30.973761998, 26 * 15.999, 2 * 1.008])
CALCIUM_MASS_FRACTION = float(_MASSES[0] / _MASSES.sum())
NIST_SOURCES = tuple(
    f"https://pml.nist.gov/PhysRefData/XrayMassCoef/ElemTab/z{z:02d}.html" for z in (20, 15, 8, 1)
)


def hydroxyapatite_mass_attenuation(energies_kev):
    """Stoichiometric mass-weighted elemental mixture, cm²/g (20-200 keV)."""
    energy = np.asarray(energies_kev, dtype=float)
    if not np.isfinite(energy).all() or np.any((energy < 20) | (energy > 200)):
        raise ValueError("HA energies must be finite within 20-200 keV")
    return sum(
        mass / _MASSES.sum() * np.exp(np.interp(np.log(energy), np.log(_ENERGIES), np.log(mu)))
        for mass, mu in zip(_MASSES, _ELEMENT_MU, strict=True)
    )


def energy_response(model, edges_kev, efficiency=1.0):
    """Absolute photon-window weights and normalized energy weights.

    Source fluence is normalized after global filtration, before spatial filters.
    Efficiency is a live scalar or one value per quadrature energy, within [0,1].
    Thresholds/quadrature are fixed; finite energy resolution is not approximated.
    """
    edges = np.asarray(edges_kev, dtype=float)
    if (
        edges.ndim != 1
        or len(edges) < 2
        or not np.isfinite(edges).all()
        or np.any(np.diff(edges) <= 0)
        or edges[0] != spectrum.E_MIN_KEV
        or edges[-1] != model.reference.kvp
    ):
        raise ValueError("Energy windows must increase strictly from 20 keV to kVp")
    energy = model.energies_kev
    if (torch.is_tensor(efficiency) and efficiency.is_complex()) or (
        not torch.is_tensor(efficiency) and np.iscomplexobj(efficiency)
    ):
        raise ValueError("Efficiency must be real")
    eta = torch.as_tensor(efficiency, device=energy.device, dtype=energy.dtype)
    if eta.ndim > 1 or eta.numel() not in (1, len(energy)):
        raise ValueError("Efficiency must be scalar or one value per energy")
    if not bool((torch.isfinite(eta) & (eta >= 0) & (eta <= 1)).all().detach()):
        raise ValueError("Efficiency must lie in [0,1]")
    z = (model.weights / energy).sum()
    integrating = model.profile_weights * model.air_transmission[None]
    photons = integrating / energy[:, None, None] / z * eta.reshape(-1, 1, 1)
    assignment = np.searchsorted(edges, model.reference.energies_kev, side="right") - 1
    windows = torch.as_tensor(
        assignment[None] == np.arange(len(edges) - 1)[:, None], device=energy.device
    ).to(energy.dtype)
    response = windows[:, :, None, None] * photons[None]
    if not bool((response.sum(1) > 0).all().detach()):
        raise ValueError("Every energy window needs nonzero detected air fluence")
    return response, integrating


def ideal_window_counts(attenuation, response, fluence):
    """Beer-Lambert means: attenuation(E,...,R,C), response(K,E,R,C)."""
    shape = (response.shape[0], response.shape[1]) + (1,) * (attenuation.ndim - 3)
    weights = response.reshape(*shape, *response.shape[-2:])
    return fluence * (weights * torch.exp(-attenuation)[None]).sum(1)


@dataclass
class SpectralCTResult:
    expected_counts: torch.Tensor  # windows, all views, rows, columns
    air_counts: torch.Tensor
    counts: torch.Tensor
    line_integrals: torch.Tensor
    integrating_line_integrals: torch.Tensor
    monoenergetic_line_integrals: torch.Tensor
    energies_kev: tuple
    edges_kev: tuple
    water_mu_per_m: torch.Tensor  # normalization for uncorrected window images
    mono_water_mu_per_m: torch.Tensor
    metadata: dict


def _mono_coefficients(model, energies):
    e = np.asarray(energies, dtype=float)
    water = spectrum.mass_attenuation_cm2_g("water", e)
    bone = spectrum.mass_attenuation_cm2_g("bone", e)
    base_water = spectrum.mass_attenuation_cm2_g("water", model.reference.energies_kev)
    base_bone = spectrum.mass_attenuation_cm2_g("bone", model.reference.energies_kev)
    # Preserve the older carrier-HU calibration at this spectrum's effective energy.
    rw = (
        torch.as_tensor(water, device=model.weights.device)
        / (model.weights * torch.as_tensor(base_water, device=model.weights.device)).sum()
    )
    rb = (
        torch.as_tensor(bone, device=model.weights.device)
        / (model.weights * torch.as_tensor(base_bone, device=model.weights.device)).sum()
    )
    ri = torch.as_tensor(
        0.1 * spectrum.mass_attenuation_cm2_g("iodine", e), device=model.weights.device
    )
    ha = torch.as_tensor(0.1 * hydroxyapatite_mass_attenuation(e), device=model.weights.device)
    return rw, rb, ri, ha


@control_scope()
def render_spectral(
    geometry,
    *,
    edges_kev=None,
    monoenergies_kev=(40.0, 70.0, 100.0),
    material_controls=None,
    scanner_controls=None,
    hydroxyapatite_mg_ml_by_role=None,
    efficiency=1.0,
    observation=False,
    seed=0,
):
    """Opt-in ideal detector forward; cached anatomy and every older path stay fixed.

    HA adds mineral to the existing carrier (use soft carrier HU to avoid counting
    pre-existing bone-like attenuation twice). Mono projections are computed from
    KNOWN basis integrals, never estimated from the measured energy bins.
    Sampled Poisson counts have no ordinary pathwise upstream derivative.
    """
    if type(observation) is not bool:
        raise ValueError("Spectral observation must be a boolean")
    if scanner_controls is not None and any(
        getattr(scanner_controls, name) is not None
        for name in (
            "scatter_strength",
            "scatter_sigma_m",
            "scatter_thickness_scale_m",
            "blur_sigma_px",
            "electronic_noise_counts",
        )
    ):
        raise ValueError("Ideal spectral mode does not support scatter/blur/electronic overrides")
    geometry._validate()
    geometry.prepare_basis()
    if geometry._basis is None:
        raise ValueError("Spectral role overlays require a geometry basis within its byte quota")
    acq, p = geometry.prepared.acquisition, geometry.prepared
    if acq.spectrum != "poly":
        raise ValueError("Energy-window CT requires a polychromatic acquisition")
    edges = tuple(np.linspace(20, acq.kvp, 5)) if edges_kev is None else tuple(edges_kev)
    mono = tuple(monoenergies_kev)
    if not mono or not np.isfinite(mono).all() or min(mono) < 20 or max(mono) > 200:
        raise ValueError("Mono energies must be finite within 20-200 keV")
    model = tensor_effects.build_spectrum(
        acq,
        scanner_controls,
        iodine=tensor_materials.has_iodine(p.materials, material_controls),
        device=geometry.device,
        energy_edges_kev=edges,
    )
    response, integrating = energy_response(model, edges, efficiency)
    fluence = scanner_value(acq, scanner_controls, "photons_per_ray", device=geometry.device)
    mineral = {} if hydroxyapatite_mg_ml_by_role is None else hydroxyapatite_mg_ml_by_role
    roles = p.materials.properties.roles
    if set(mineral) - set(roles):
        raise ValueError("Unknown hydroxyapatite material role")
    component_roles = [geometry.renderer.background_role] + [
        p.materials.assignment.parts[name].role for name in geometry._representatives[1:]
    ]
    concentrations = torch.stack(
        [
            scalar(mineral.get(role), 0.0, device=geometry.device, minimum=0)
            for role in component_roles
        ]
    )
    hmu = torch.as_tensor(
        0.1 * hydroxyapatite_mass_attenuation(model.reference.energies_kev), device=geometry.device
    )
    rw, rb, ri, hm = _mono_coefficients(model, mono)
    sampled, eid, vm, offsets = [], [], [], []
    for slots, integrals in geometry._sample_integrals(material_controls):
        indices = torch.tensor([geometry._slot_offset[s] for s in slots], device=geometry.device)
        lengths = geometry._basis.index_select(0, indices)[:, : len(concentrations)].double()
        thickness = torch.einsum("c,ncrs->nrs", concentrations, lengths)
        attenuation = (
            model.water_ratio[:, None, None, None] * integrals[0][None]
            + model.bone_ratio[:, None, None, None] * integrals[1][None]
        )
        mono_attenuation = (
            rw[:, None, None, None] * integrals[0][None]
            + rb[:, None, None, None] * integrals[1][None]
        )
        if len(integrals) == 3:
            attenuation = attenuation + model.iodine_ratio[:, None, None, None] * integrals[2][None]
            mono_attenuation = mono_attenuation + ri[:, None, None, None] * integrals[2][None]
        attenuation = attenuation + hmu[:, None, None, None] * thickness[None]
        mono_attenuation = mono_attenuation + hm[:, None, None, None] * thickness[None]
        sampled.append(ideal_window_counts(attenuation, response, fluence))
        eid.append(fluence * (integrating[:, None] * torch.exp(-attenuation)).sum(0))
        vm.append(torch.exp(-mono_attenuation))
        offsets.extend(slots)
    order = torch.as_tensor(np.argsort(offsets), device=geometry.device)

    def average(values):
        return (
            values.index_select(1, order)
            .reshape(
                values.shape[0], -1, acq.exposure.samples, acq.detector_rows, acq.detector_cols
            )
            .mean(2)
        )

    air = fluence * response.sum(1)
    means = average(torch.cat(sampled, dim=1))
    selected = torch.tensor(np.flatnonzero(geometry.selected), device=geometry.device)
    expected = (
        air[:, None].expand(-1, acq.projections, -1, -1).clone().index_copy(1, selected, means)
    )
    counts = expected
    sampled_observation = observation and acq.noise
    if sampled_observation:
        if expected.requires_grad:
            raise ValueError(
                "Sampled Poisson observations reject trainable rates; fit expected counts"
            )
        counts = torch.poisson(
            expected, generator=torch.Generator(device=geometry.device).manual_seed(seed)
        )
    floor = 1.0 if sampled_observation else torch.finfo(expected.dtype).tiny
    lines = torch.log(air[:, None]) - torch.log(counts.clamp(min=floor))
    integrating_air = fluence * integrating.sum(0)
    icounts = average(torch.cat(eid)[None])[0]
    ilines = torch.zeros_like(expected[0]).index_copy(
        0,
        selected,
        torch.log(integrating_air) - torch.log(icounts.clamp(min=torch.finfo(icounts.dtype).tiny)),
    )
    mtrans = average(torch.cat(vm, dim=1))
    mlines = torch.zeros(
        (len(mono), *expected.shape[1:]), device=geometry.device, dtype=expected.dtype
    )
    mlines = mlines.index_copy(
        1, selected, -torch.log(mtrans.clamp(min=torch.finfo(expected.dtype).tiny))
    )
    water_mu = (
        mu_water_per_m(acq.kvp)
        * (response * model.water_ratio[None, :, None, None]).sum(1)
        / response.sum(1)
    )
    geometry._validate()
    return SpectralCTResult(
        expected,
        air,
        counts,
        lines,
        ilines,
        mlines,
        mono,
        edges,
        water_mu,
        mu_water_per_m(acq.kvp) * rw,
        dict(
            detector="ideal photon windows",
            sampled_observation=sampled_observation,
            quadrature_energies_kev=model.reference.energies_kev.tolist(),
            hydroxyapatite_units="mg HA/ml carrier",
            calcium_mass_fraction=CALCIUM_MASS_FRACTION,
            mono_source="known material forward model, not decomposition",
            excluded=["scatter", "PSF", "electronics", "charge sharing", "pileup"],
            thresholds_differentiable=False,
            source_tables=NIST_SOURCES,
        ),
    )


def reconstruct_channels(geometry, result, *, kind="windows"):
    """Uncorrected apparent-HU window images or known-material mono images.

    Window normalization uses the central air spectrum's water coefficient.
    Spatial spectral variation/beam hardening are not corrected. This is FDK,
    not material decomposition or a clinical virtual-mono reconstruction.
    """
    from cardioforger.imaging.ct import reconstruction

    geometry._validate()
    p, r = geometry.prepared, geometry.renderer
    if kind == "windows":
        lines = result.line_integrals
        water = result.water_mu_per_m[
            :, p.acquisition.detector_rows // 2, p.acquisition.detector_cols // 2
        ]
    elif kind == "mono":
        lines, water = result.monoenergetic_line_integrals, result.mono_water_mu_per_m
    elif kind == "integrating":
        lines = result.integrating_line_integrals[None]
        water = torch.tensor([mu_water_per_m(p.acquisition.kvp)], device=lines.device)
    else:
        raise ValueError("Reconstruction kind must be windows, mono or integrating")
    return torch.stack(
        [
            1000
            * (
                reconstruction.fdk(
                    projection,
                    p.acquisition,
                    p.grid,
                    r.window,
                    selected=geometry.selected.copy(),
                    weights=r.weights,
                    precision="float64" if lines.device.type == "cpu" else "mixed",
                    backend=geometry.fdk_backend,
                )
                / coefficient
                - 1
            )
            for projection, coefficient in zip(lines, water, strict=True)
        ]
    )
