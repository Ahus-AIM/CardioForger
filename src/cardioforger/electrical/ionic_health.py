"""Named ionic-state admissibility audit at explicit reporting boundaries."""

import json
import math
from functools import lru_cache
from pathlib import Path

import torch

CONCENTRATION_STATES = frozenset(
    ("Na_i", "Na_ss", "K_i", "K_ss", "Ca_i", "Ca_ss", "Ca_nsr", "Ca_jsr", "Ca_up", "Ca_rel")
)
SIGNED_FLUX_STATES = frozenset(("J_rel_NP", "J_rel_CaMK"))


@lru_cache(maxsize=2)
def _source_names(model):
    if model not in ("ohara", "courtemanche"):
        raise ValueError("Ionic state audit requires a known pinned source model")
    return tuple(json.loads(Path(__file__).with_name(f"ionic_{model}.json").read_text())["states"])


def _named_state(population):
    if not hasattr(population, "data") or not hasattr(population.data, "model"):
        raise ValueError("Ionic state audit requires named source-model metadata")
    names = population.data.metadata.get("states", ())
    state = population.state
    if tuple(names) != _source_names(population.data.model):
        raise ValueError("Ionic state audit requires the complete ordered pinned state layout")
    if state.ndim != 2 or len(names) != len(state) or not state.shape[1]:
        raise ValueError("Ionic source-state metadata and storage differ")
    return names, state


def _populations(electrical):
    for _, population in electrical.populations:
        yield "tissue", population
    conduction = getattr(electrical, "conduction", None)
    if conduction is not None:
        if not hasattr(conduction, "population") or not hasattr(conduction, "voltage"):
            raise ValueError("Conduction ionic audit requires population metadata and voltage")
        yield "conduction", conduction.population


def _voltages(electrical):
    # State-only diagnostic fixtures omit tissue voltage.
    if hasattr(electrical, "voltage"):
        yield electrical.voltage
    conduction = getattr(electrical, "conduction", None)
    if conduction is not None:
        yield conduction.voltage


def validate_ionic_layout(electrical):
    """Reject unknown/incomplete layouts before a public step can mutate them."""
    for _, population in _populations(electrical):
        _named_state(population)


def ionic_state_health(electrical, *, gate_tolerance=1e-9):
    """Audit all named compartments without copying full populations to the CPU.

    Model metadata defines state indices. Na/K/Ca concentrations are nonnegative;
    the source's release-flux states may be signed. Other recorded source states
    are unit-interval gates/occupancies with an explicit roundoff tolerance.
    Missing metadata is an error, never an implicit successful audit.
    """
    descriptors, reductions = [], []
    for scope, population in _populations(electrical):
        names, state = _named_state(population)
        descriptors.append((scope, population.data.model, names, state.shape[1]))
        reductions.append(
            torch.stack(
                (
                    state.amin(1),
                    state.amax(1),
                    (~torch.isfinite(state)).sum(1),
                    (state < 0).sum(1),
                    ((state < -gate_tolerance) | (state > 1 + gate_tolerance)).sum(1),
                ),
                dim=1,
            )
        )
    reduced = torch.cat(reductions).detach().cpu().tolist() if reductions else []
    populations, cursor = [], 0
    negative_count = gate_count = nonfinite_count = 0
    for scope, model, names, count in descriptors:
        states, local_nonfinite = {}, 0
        for name, values in zip(names, reduced[cursor : cursor + len(names)], strict=True):
            minimum, maximum, nonfinite, negative, outside = values
            detail = {
                "min": minimum if math.isfinite(minimum) else None,
                "max": maximum if math.isfinite(maximum) else None,
                "nonfinite_count": int(nonfinite),
            }
            if name in CONCENTRATION_STATES:
                detail["negative_count"] = int(negative)
                negative_count += int(negative)
            elif name not in SIGNED_FLUX_STATES:
                detail["outside_unit_interval_count"] = int(outside)
                gate_count += int(outside)
            local_nonfinite += int(nonfinite)
            states[name] = detail
        cursor += len(names)
        nonfinite_count += local_nonfinite
        populations.append(
            {
                "scope": scope,
                "model": model,
                "nodes": count,
                "all_finite": local_nonfinite == 0,
                "states": states,
            }
        )
    voltage_counts = [(~torch.isfinite(v)).sum() for v in _voltages(electrical)]
    voltage_nonfinite = (
        int(torch.stack(voltage_counts).sum().detach().cpu()) if voltage_counts else 0
    )
    return {
        "ionic_concentration_negative_count": negative_count,
        "ionic_gate_outside_unit_interval_count": gate_count,
        "ionic_state_nonfinite_count": nonfinite_count,
        "ionic_voltage_nonfinite_count": voltage_nonfinite,
        "ionic_gate_roundoff_tolerance": gate_tolerance,
        "ionic_compartment_bounds_pass": (
            negative_count == gate_count == nonfinite_count == voltage_nonfinite == 0
        ),
        "ionic_state_bounds": populations,
    }


ADMISSIBILITY_LABELS = (
    "ionic_nonfinite_count",
    "ionic_negative_concentration_count",
    "ionic_gate_violation_count",
    "voltage_nonfinite_count",
    "land_nonfinite_count",
    "land_probability_violation_count",
)


def admissibility_counts(electrical, activation, *, gate_tolerance=1e-9, land_tolerance=1e-10):
    """Device-only aggregate for public acceptance; no host copies or clipping.

    Zero calcium is admissible for an exactly exhausted buffered donor. Signed
    release-flux variables are excluded from gate bounds, but must remain finite.
    """
    land = activation.values
    zero = torch.zeros((), dtype=torch.int64, device=land.device)
    nonfinite, negative, gates = zero, zero.clone(), zero.clone()
    for _, population in _populations(electrical):
        names, values = _named_state(population)
        concentrations = [i for i, name in enumerate(names) if name in CONCENTRATION_STATES]
        bounded = [
            i
            for i, name in enumerate(names)
            if name not in CONCENTRATION_STATES and name not in SIGNED_FLUX_STATES
        ]
        nonfinite = nonfinite + (~torch.isfinite(values)).sum()
        if concentrations:
            negative = negative + (values[concentrations] < 0).sum()
        if bounded:
            selected = values[bounded]
            gates = gates + ((selected < -gate_tolerance) | (selected > 1 + gate_tolerance)).sum()
    probabilities = land[:, :4]
    xu = 1 - land[:, 3] - land[:, 0] - land[:, 1]
    land_bad = ((probabilities < -land_tolerance) | (probabilities > 1 + land_tolerance)).sum()
    land_bad = land_bad + ((xu < -land_tolerance) | (xu > 1 + land_tolerance)).sum()
    voltage_nonfinite = (~torch.isfinite(electrical.voltage)).sum()
    conduction = getattr(electrical, "conduction", None)
    if conduction is not None:
        voltage_nonfinite = voltage_nonfinite + (~torch.isfinite(conduction.voltage)).sum()
    return torch.stack(
        (
            nonfinite,
            negative,
            gates,
            voltage_nonfinite,
            (~torch.isfinite(land)).sum(),
            land_bad,
        )
    )
