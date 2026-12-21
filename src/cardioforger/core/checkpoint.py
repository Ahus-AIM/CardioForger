"""Explicit, atomic export boundaries for restartable GPU simulations."""

import hashlib
import json
import math
from pathlib import Path
from uuid import uuid4

import torch

from cardioforger.core.numerical_policy import (
    numerical_policy_identity,
    pop_numerical_policy,
)
from cardioforger.coupling.circulation import NATIVE_VALVE_INERTIA_COEFFICIENT
from cardioforger.coupling.coupled import CoupledState
from cardioforger.coupling.coupled_acceptance import AcceptanceTolerances
from cardioforger.coupling.invalid_deformation import (
    IDENTITY_KEY as INVALID_POLICY_KEY,
)
from cardioforger.coupling.pressure_stopping import PressureStoppingOptions
from cardioforger.electrical.diffusion_policy import (
    KEY as DIFFUSION_POLICY_KEY,
)
from cardioforger.electrical.diffusion_policy import (
    diffusion_policy_identity,
    pop_diffusion_policy,
)
from cardioforger.electrical.electrical_timestep import (
    checkpoint_electrical_time,
    metadata_at_origin,
    without_electrical_integration,
)
from cardioforger.electrical.ghk import UPSTREAM_SHA256, ghk_policy_identity
from cardioforger.electrical.ionic_history import (
    checkpoint_fields,
    read_provenance,
    restore_provenance,
)
from cardioforger.mechanics.activation import Land17State
from cardioforger.mechanics.fem import MechanicalState
from cardioforger.mechanics.newmark_options import NewmarkOptions
from cardioforger.valves.valve_contract import compatible_material_parameter_fork


def _without_sr_policy(metadata):
    if metadata is None:
        return None
    return {k: v for k, v in metadata.items() if k not in ("sr_release_mode", "sr_release_policy")}


def _sr_policy(metadata):
    metadata = metadata or {}
    return metadata.get("sr_release_mode", "upstream"), metadata.get("sr_release_policy")


def _without_ghk_policy(metadata):
    if metadata is None:
        return None
    return {k: v for k, v in metadata.items() if k not in ("ghk_mode", "ghk_policy")}


def _without_activation_sequence(metadata):
    if metadata is None:
        return None
    return {k: v for k, v in metadata.items() if k != "activation_sequence"}


def _pop_newmark_policy(configuration):
    if "newmark_integration" not in configuration:
        return NewmarkOptions()
    value = configuration.pop("newmark_integration")
    if value is None:
        raise ValueError("Explicit null Newmark integration metadata is malformed")
    return NewmarkOptions.from_metadata(value)


TUNING_KEY = "hemodynamic_tuning"


def hemodynamic_tuning(heart):
    """Values replacing the settings file; empty keeps the identity of older checkpoints."""
    tuning = {}
    circulation = getattr(heart, "circulation", None)
    resistance = getattr(circulation, "systemic_venous_resistance_override", None)
    if resistance is not None:
        tuning["systemic_venous_resistance"] = resistance
    coefficient = getattr(circulation, "right_valve_inertia_coefficient", None)
    if coefficient is not None and coefficient != NATIVE_VALVE_INERTIA_COEFFICIENT:
        tuning["right_valve_inertia_coefficient"] = coefficient
    cosine = getattr(getattr(heart, "contact", None), "minimum_cosine", 0.0)
    if cosine:
        tuning["contact_minimum_cosine"] = cosine
    return tuning


def configuration_identity(heart):
    """Identify runtime inputs, including settings supplied apart from the case."""
    identity = {
        "case": heart.case.metadata,
        "runtime_settings_sha256": heart.runtime_settings_sha256,
        "contact_force_mode": heart.contact_force_mode if heart.contact is not None else None,
        "has_contact": heart.contact is not None,
        "mapping_metadata": getattr(getattr(heart, "mapping", None), "metadata", None),
        "feedback_metadata": getattr(heart.feedback, "metadata", None),
        "has_feedback": heart.feedback is not None,
        "electrical_metadata": getattr(heart.electrical, "metadata", None),
        "electrical_dt_seconds": heart.electrical.dt_seconds,
        "acceptance_tolerances": getattr(
            heart, "acceptance_tolerances", AcceptanceTolerances()
        ).metadata(),
    }
    if getattr(heart, "circulation", None) is not None:
        from cardioforger.coupling.adaptive_circulation import POLICY

        identity["circulation_integrator"] = dict(POLICY)
    # A strict heart adds nothing: older checkpoints and metrics keep their identity.
    invalid_policy = getattr(heart, "invalid_deformation_policy", None)
    if invalid_policy is not None and invalid_policy.identity() is not None:
        identity[INVALID_POLICY_KEY] = invalid_policy.identity()
    mechanical_dt = getattr(heart, "mechanical_dt_seconds", 0.001)
    diffusion = diffusion_policy_identity(heart.electrical)
    numerical = numerical_policy_identity(heart)
    if numerical is not None:
        identity["numerical_stopping"] = numerical
    if diffusion is not None:
        identity[DIFFUSION_POLICY_KEY] = diffusion
    if mechanical_dt != 0.001:
        identity["mechanical_dt_seconds"] = mechanical_dt
    activation_dt = getattr(getattr(heart, "activation", None), "max_activation_dt_s", None)
    if activation_dt is not None:
        identity["activation_max_dt_seconds"] = activation_dt
    pressure_stopping = getattr(heart, "pressure_stopping", PressureStoppingOptions())
    if pressure_stopping.enabled:
        identity["pressure_stopping"] = pressure_stopping.metadata()
    newmark = getattr(getattr(heart, "mechanics", None), "newmark_options", NewmarkOptions())
    if not isinstance(newmark, NewmarkOptions):
        raise TypeError("Mechanics Newmark policy must be NewmarkOptions")
    if newmark != NewmarkOptions():
        identity["newmark_integration"] = newmark.metadata()
    valves = getattr(heart, "passive_valves", None)
    if valves is not None:
        identity["passive_valves"] = valves.identity
    profile = getattr(getattr(heart, "contact", None), "penalty_profile", None)
    if profile is not None:
        identity["contact_penalty_profile"] = profile.metadata
    tuning = hemodynamic_tuning(heart)
    if tuning:
        identity[TUNING_KEY] = tuning
    if getattr(heart, "coarse_flow", None) is not None:
        identity["coarse_flow"] = heart.coarse_flow.identity
    if getattr(heart, "pericardial_space", None) is not None:
        identity["pericardial_space"] = heart.pericardial_space.identity
    if getattr(heart, "fixed_sac", None) is not None:
        identity["fixed_sac"] = heart.fixed_sac.identity
    return identity


def initialize_reporting(heart, state):
    """Establish an explicit displacement origin once, before the first export."""
    if not hasattr(heart, "run_id"):
        heart.run_id = uuid4().hex
    if not hasattr(heart, "displacement_reference_position"):
        heart.displacement_reference_position = state.mechanics.position.clone()
        heart.displacement_reference_time_s = state.time_s


REST_VOLTAGE_LIMIT_V = -0.06


def check_electrical_rest(data, *, voltage_limit_v=REST_VOLTAGE_LIMIT_V):
    """Refuse an EP rest fork unless the source EP is at rest (end of diastole).

    Every tissue and His-Purkinje cable voltage must lie below ``voltage_limit_v``
    and the AV node must hold no pending or running His pulse. Returns the checked
    values for the fork provenance.
    """
    electrical = data["electrical"]
    tissue = float(electrical["voltage"].max())
    report = {"voltage_limit_v": voltage_limit_v, "tissue_max_voltage_v": tissue}
    conduction = electrical.get("conduction")
    if conduction is not None:
        report["cable_max_voltage_v"] = float(conduction["voltage"].max())
        av = (conduction.get("av_node") or {}).get("state")
        if av is not None:
            from cardioforger.electrical.av_node import STATE_FIELDS

            values = dict(zip(STATE_FIELDS, av.detach().cpu().tolist(), strict=True))
            time_s = float(data["time_s"])
            pending = values["pending_s"]
            running = values["pulse_end_s"]
            report["av_node_pending_s"] = pending if math.isfinite(pending) else None
            report["av_node_pulse_end_s"] = running if math.isfinite(running) else None
            if math.isfinite(pending) or (math.isfinite(running) and running > time_s):
                raise ValueError("EP rest fork refused: the AV node holds a pending His pulse")
    if max(tissue, report.get("cable_max_voltage_v", -1.0)) >= voltage_limit_v:
        raise ValueError(
            f"EP rest fork refused: source voltage {report} is not at rest; fork at the end "
            "of diastole before the next sinus stimulus"
        )
    return report


def save_checkpoint(path, heart, state):
    """Save all accepted dynamic histories, with intentional device-to-host I/O."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    initialize_reporting(heart, state)
    numerical = getattr(heart, "numerical_policy", None)
    numerical_snapshot = numerical.to_dict() if hasattr(numerical, "to_dict") else numerical
    data = {
        "format": 2,
        "configuration": configuration_identity(heart),
        "numerical_policy": numerical_snapshot,
        "numerical_policy_status": (
            "resolved" if numerical is not None else "unavailable_without_attached_policy"
        ),
        "run_id": heart.run_id,
        "displacement_reference_position": heart.displacement_reference_position,
        "displacement_reference_time_s": heart.displacement_reference_time_s,
        "case": heart.case.metadata,
        "time_s": state.time_s,
        "preloading_finished": state.preloading_finished,
        "damping_factor": state.damping_factor,
        "has_feedback": heart.feedback is not None,
        "mapping_metadata": getattr(getattr(heart, "mapping", None), "metadata", None),
        "feedback_metadata": getattr(heart.feedback, "metadata", None),
        "mechanics": {
            key: getattr(state.mechanics, key)
            for key in ("position", "velocity", "acceleration", "damping")
        },
        "activation": state.activation.values,
        "activation_time_s": state.activation.time_s,
        "circulation": state.circulation,
        "pressure_mmhg": state.pressure_mmhg,
        "coupling_jacobian": heart.jacobian,
        "electrical": {
            "metadata": getattr(heart.electrical, "metadata", None),
            "dt_seconds": heart.electrical.dt_seconds,
            "population_indices": [index for index, _ in heart.electrical.populations],
            "voltage": heart.electrical.voltage,
            "stretch": heart.electrical.stretch,
            "steps": heart.electrical.steps,
            "requested_steps": heart.electrical.requested_steps,
            "clock_mode": getattr(heart.electrical, "clock_mode", "upstream"),
            "time_origin_seconds": getattr(heart.electrical, "time_origin_seconds", 0.0),
            "time_seconds": heart.electrical.time_seconds,
            "populations": [population.state for _, population in heart.electrical.populations],
        },
    }
    conduction = getattr(heart.electrical, "conduction", None)
    if conduction is not None:
        data["electrical"]["conduction"] = conduction.state_dict()
    data.update(checkpoint_fields(heart))
    if hasattr(heart, "timestep_fork_provenance"):
        data["timestep_fork_provenance"] = heart.timestep_fork_provenance
    if hasattr(heart, "electrical_rest_fork_provenance"):
        data["electrical_rest_fork_provenance"] = heart.electrical_rest_fork_provenance
    valves = getattr(heart, "passive_valves", None)
    if valves is not None:
        data["passive_valves"] = valves.save_state(state.passive_valves)
    if getattr(heart, "coarse_flow", None) is not None:
        data["coarse_flow"] = state.coarse_flow.state_dict()
    if hasattr(heart, "passive_valve_fork_provenance"):
        data["passive_valve_fork_provenance"] = heart.passive_valve_fork_provenance
    if heart.contact is not None:
        data["contact"] = {
            key: getattr(heart.contact, key)
            for key in (
                "matches",
                "pair_master",
                "pair_slave",
                "pair_shape",
                "pair_active",
                "pair_indices",
                "alpha",
                "scaling",
            )
            if hasattr(heart.contact, key)
        }
    temporary = path.with_name(path.name + ".partial")
    torch.save(data, temporary)
    temporary.replace(path)


def _only_holds_reduced_tricuspid(source_valves, target_valves):
    """The target passive valves equal the source plus the held reduced tricuspid entry."""
    return (
        source_valves is not None
        and target_valves is not None
        and "held_valves" not in source_valves
        and (target_valves.get("held_valves") or {}).get("valves") == ["tricuspid"]
        and source_valves == {k: v for k, v in target_valves.items() if k != "held_valves"}
    )


def load_checkpoint(
    path,
    heart,
    *,
    allow_mechanical_timestep_change=False,
    allow_activation_timestep_change=False,
    allow_electrical_timestep_change=False,
    allow_electrical_diffusion_policy_change=False,
    allow_sr_release_mode_change=False,
    allow_acceptance_tolerance_change=False,
    allow_invalid_deformation_policy_change=False,
    allow_numerical_policy_change=False,
    allow_ghk_policy_change=False,
    allow_activation_sequence_change=False,
    allow_pressure_stopping_policy_change=False,
    allow_newmark_policy_change=False,
    allow_passive_valve_initialization=False,
    allow_passive_valve_parameter_change=False,
    passive_valve_initialization="rest",
    allow_contact_penalty_change=False,
    allow_hemodynamic_tuning_change=False,
    allow_coarse_flow_initialization=False,
    allow_coarse_tricuspid_hydraulics_change=False,
    checkpoint_digest=None,
    electrical_rest_fork=False,
    allow_right_valve_shell_fork=False,
    allow_right_shell_integrator_change=False,
    expected_sha256=None,
):
    """Restore an accepted checkpoint onto ``heart`` after identity checks.

    ``electrical_rest_fork`` is an explicit EP-mesh fork (fidelity spin-up): the
    source may come from another EP discretization of the same mechanical model
    (e.g. the coarse EP companion). Its electrical, mapping and feedback identities
    are not compared and its EP state is discarded: the target EP keeps its
    freshly constructed resting state (cells, cables and AV node at rest) and only
    the EP clock is carried over. Mechanics, activation, circulation, valve and
    flow histories are restored unchanged. The source must be at an electrical
    rest instant (see ``check_electrical_rest``); EP time step and clock mode must
    match.
    """
    if passive_valve_initialization not in ("rest", "equilibrium"):
        raise ValueError("Passive valve initialization must be rest or equilibrium")
    if checkpoint_digest is not None:
        from cardioforger.core.checkpoint_hash import CheckpointDigest

        if not isinstance(checkpoint_digest, CheckpointDigest):
            raise TypeError("Checkpoint digest must be an owned background read")
        digest = checkpoint_digest.validate(path)
    elif expected_sha256 is not None:
        with Path(path).open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if expected_sha256 is not None and digest != expected_sha256:
        raise ValueError(f"Checkpoint {path} differs from its recorded sha256 {expected_sha256}")
    data = torch.load(path, map_location=heart.case.nodes.device, weights_only=True)
    if checkpoint_digest is not None:
        checkpoint_digest.validate(path)
    if data.get("format") != 2:
        raise ValueError(
            "Checkpoint format 2 is required; older checkpoints lack runtime physics/settings "
            "identity and must be kept as legacy artifacts"
        )
    if "native_world_valves" in data or "native_world_valves" in data.get("configuration", {}):
        raise ValueError(
            "Checkpoint carries the removed native WORLD four-valve cohort history; "
            "it cannot be resumed (the native-world runtime was removed)"
        )
    source_ionic_precision = read_provenance(data)
    saved_configuration = dict(data["configuration"])
    target_configuration = dict(configuration_identity(heart))
    source_configuration_hash = hashlib.sha256(
        json.dumps(saved_configuration, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    target_configuration_hash = hashlib.sha256(
        json.dumps(target_configuration, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    source_numerical = pop_numerical_policy(saved_configuration)
    target_numerical = pop_numerical_policy(target_configuration)
    numerical_changed = source_numerical != target_numerical
    if numerical_changed and not allow_numerical_policy_change:
        raise ValueError(
            "Checkpoint numerical stopping policy differs; an explicit numerical fork is required"
        )
    source_diffusion = pop_diffusion_policy(saved_configuration)
    target_diffusion = pop_diffusion_policy(target_configuration)
    diffusion_changed = source_diffusion != target_diffusion
    if diffusion_changed and not allow_electrical_diffusion_policy_change:
        raise ValueError(
            "Checkpoint electrical diffusion policy differs; an explicit numerical fork is required"
        )
    electrical = data["electrical"]
    if electrical_rest_fork:
        rest_report = check_electrical_rest(data)
    source_ep_dt = saved_configuration["electrical_dt_seconds"]
    target_ep_dt = target_configuration["electrical_dt_seconds"]
    source_clock = electrical.get("clock_mode", "upstream")
    target_clock = getattr(heart.electrical, "clock_mode", "upstream")
    electrical_changed = source_ep_dt != target_ep_dt or source_clock != target_clock
    if electrical_changed and electrical_rest_fork:
        raise ValueError("An electrical rest fork keeps the EP time step and clock mode")
    if electrical_changed and not allow_electrical_timestep_change:
        raise ValueError(
            "Checkpoint electrical integration runtime settings differ; "
            "an explicit experimental fork is required"
        )
    if electrical_changed:
        if target_clock != "endpoint":
            raise ValueError("Electrical timestep forks require an endpoint target clock")
        if electrical.get("dt_seconds") != source_ep_dt or electrical.get(
            "metadata"
        ) != saved_configuration.get("electrical_metadata"):
            raise ValueError("Checkpoint electrical integration metadata is inconsistent")
        fork_electrical_time = checkpoint_electrical_time(electrical)
    else:
        # An endpoint origin is saved clock history, not a new requested physical policy.
        origin = electrical.get("time_origin_seconds", 0.0)
        target_configuration["electrical_metadata"] = metadata_at_origin(
            target_configuration.get("electrical_metadata"), origin
        )
    source_integrator = saved_configuration.pop("circulation_integrator", None)
    target_integrator = target_configuration.pop("circulation_integrator", None)
    integrator_migrated = source_integrator is None and target_integrator is not None
    if source_integrator != target_integrator and not integrator_migrated:
        raise ValueError("Checkpoint circulation integration policy differs")
    source_flow = saved_configuration.pop("coarse_flow", None)
    target_flow = target_configuration.pop("coarse_flow", None)
    initialize_flow = source_flow is None and target_flow is not None
    tricuspid_hydraulics_changed = False
    if source_flow != target_flow and allow_coarse_tricuspid_hydraulics_change:
        from cardioforger.coupling.structural_tricuspid import (
            compatible_tricuspid_hydraulics_fork,
        )

        tricuspid_hydraulics_changed = compatible_tricuspid_hydraulics_fork(
            source_flow, target_flow
        )
    right_valve_fork = False
    if source_flow != target_flow and allow_right_valve_shell_fork:
        from cardioforger.coupling.right_shell_hydraulics import (
            compatible_right_shell_fork,
        )

        right_valve_fork = compatible_right_shell_fork(source_flow, target_flow)
    from cardioforger.coupling.adaptive_circulation import legacy_flow_identity
    from cardioforger.coupling.right_shell_hydraulics import compatible_integrator_fork

    integrator_flow_migrated = integrator_migrated and source_flow == legacy_flow_identity(
        target_flow
    )
    right_shell_integrator_changed = compatible_integrator_fork(source_flow, target_flow)
    if source_flow != target_flow and not (
        (initialize_flow and allow_coarse_flow_initialization)
        or tricuspid_hydraulics_changed
        or right_valve_fork
        or integrator_flow_migrated
        or (right_shell_integrator_changed and allow_right_shell_integrator_change)
    ):
        message = "Checkpoint coarse flow differs; explicit initialization fork required"
        if right_shell_integrator_changed:
            message += "; select the requested method explicitly with --right-shell-integrator"
        if (target_flow or {}).get("right_valve_hydraulics") and not (source_flow or {}).get(
            "right_valve_hydraulics"
        ):
            message += "; adding the right shells requires --shell-right-valves-fork"
        if any((flow or {}).get("tricuspid_hydraulics") for flow in (source_flow, target_flow)):
            message += "; a TV-only change requires --allow-coarse-tricuspid-hydraulics-change"
        raise ValueError(message)
    if ("coarse_flow" in data) != (source_flow is not None):
        raise ValueError("Coarse fluid configuration/history is inconsistent")
    flow_state = None
    if target_flow is not None and not initialize_flow:
        flow_state = heart.coarse_flow.restore_state(data["coarse_flow"])
    source_valves = saved_configuration.pop("passive_valves", None)
    target_valves = target_configuration.pop("passive_valves", None)
    source_tuning = saved_configuration.pop(TUNING_KEY, None)
    target_tuning = target_configuration.pop(TUNING_KEY, None)
    if source_tuning != target_tuning and not allow_hemodynamic_tuning_change:
        raise ValueError(
            "Checkpoint hemodynamic tuning differs; "
            "--allow-hemodynamic-tuning-change forks it explicitly"
        )
    source_penalty = saved_configuration.pop("contact_penalty_profile", None)
    target_penalty = target_configuration.pop("contact_penalty_profile", None)
    penalty_changed = source_penalty != target_penalty
    if penalty_changed and not allow_contact_penalty_change:
        raise ValueError(
            "Checkpoint contact penalty differs; an explicit experimental fork is required"
        )
    initialize_valves = source_valves is None and target_valves is not None
    valve_parameters_changed = (
        source_valves != target_valves
        and not initialize_valves
        and allow_passive_valve_parameter_change
        and compatible_material_parameter_fork(
            source_valves,
            target_valves,
            allow_tricuspid=bool((target_flow or {}).get("tricuspid_hydraulics")),
        )
    )
    # The right-shell fork also holds the reduced TV: only that identity entry may appear.
    right_valves_held = right_valve_fork and _only_holds_reduced_tricuspid(
        source_valves, target_valves
    )
    # A fresh coupled launch from a seed (no coarse flow yet) that starts with the right
    # shells holds the reduced tricuspid from its first step. Only that entry may differ;
    # every other valve and non-valve difference is refused as before (default stack).
    right_valves_initialized = (
        initialize_flow
        and allow_coarse_flow_initialization
        and bool((target_flow or {}).get("right_valve_hydraulics"))
        and _only_holds_reduced_tricuspid(source_valves, target_valves)
    )
    if right_valve_fork and not right_valves_held:
        raise ValueError(
            "A right-shell fork must hold the reduced tricuspid and change nothing else"
        )
    if source_valves != target_valves and not (
        (initialize_valves and allow_passive_valve_initialization)
        or valve_parameters_changed
        or right_valves_held
        or right_valves_initialized
    ):
        raise ValueError(
            "Checkpoint passive valve model differs; initializing new valve histories "
            "requires an explicit experimental fork"
        )
    if ("passive_valves" in data) != (source_valves is not None):
        raise ValueError("Checkpoint passive valve configuration/history is inconsistent")
    valve_states = None
    if target_valves is not None and not initialize_valves:
        valve_states = heart.passive_valves.restore_state(data["passive_valves"])
    source_newmark = _pop_newmark_policy(saved_configuration)
    target_newmark = _pop_newmark_policy(target_configuration)
    newmark_changed = source_newmark != target_newmark
    if newmark_changed and not allow_newmark_policy_change:
        raise ValueError(
            "Checkpoint Newmark integration policy differs; an explicit experimental fork "
            "is required"
        )
    source_stopping = PressureStoppingOptions.from_metadata(
        saved_configuration.pop("pressure_stopping", None)
    ).metadata()
    target_stopping = PressureStoppingOptions.from_metadata(
        target_configuration.pop("pressure_stopping", None)
    ).metadata()
    stopping_changed = source_stopping != target_stopping
    if stopping_changed and not allow_pressure_stopping_policy_change:
        raise ValueError(
            "Checkpoint pressure stopping policy differs; an explicit experimental fork is required"
        )
    if "acceptance_tolerances" not in saved_configuration:
        raise ValueError("Checkpoint is missing explicit acceptance_tolerances metadata")
    source_acceptance = saved_configuration.pop("acceptance_tolerances")
    target_acceptance = target_configuration.pop("acceptance_tolerances")
    acceptance_changed = source_acceptance != target_acceptance
    if acceptance_changed and not allow_acceptance_tolerance_change:
        raise ValueError(
            "Checkpoint acceptance tolerances differ; an explicit experimental fork is required"
        )
    source_invalid_policy = saved_configuration.pop(INVALID_POLICY_KEY, None)
    target_invalid_policy = target_configuration.pop(INVALID_POLICY_KEY, None)
    if source_invalid_policy != target_invalid_policy:
        if not allow_invalid_deformation_policy_change:
            raise ValueError(
                "Checkpoint invalid-deformation policy differs; an explicit fork is required"
            )
        heart.invalid_deformation_fork_provenance = {
            "source_checkpoint": str(Path(path).resolve()),
            "start_time_s": data["time_s"],
            "source_policy": source_invalid_policy or {"mode": "strict"},
            "policy": target_invalid_policy or {"mode": "strict"},
        }
    source_dt = saved_configuration.pop("mechanical_dt_seconds", 0.001)
    target_dt = target_configuration.pop("mechanical_dt_seconds", 0.001)
    timestep_changed = source_dt != target_dt
    source_activation_dt = saved_configuration.pop("activation_max_dt_seconds", None)
    target_activation_dt = target_configuration.pop("activation_max_dt_seconds", None)
    activation_changed = source_activation_dt != target_activation_dt
    source_electrical = saved_configuration.get("electrical_metadata")
    target_electrical = target_configuration.get("electrical_metadata")
    source_ghk = ghk_policy_identity(source_electrical)
    target_ghk = ghk_policy_identity(target_electrical)
    ghk_changed = source_ghk != target_ghk
    if ghk_changed and not allow_ghk_policy_change:
        raise ValueError("Checkpoint GHK policy differs; an explicit experimental fork is required")
    sr_changed = _sr_policy(source_electrical) != _sr_policy(target_electrical)
    if sr_changed and not allow_sr_release_mode_change:
        raise ValueError(
            "Checkpoint SR release policy differs; an explicit experimental fork is required"
        )
    if allow_sr_release_mode_change:
        saved_configuration["electrical_metadata"] = _without_sr_policy(source_electrical)
        target_configuration["electrical_metadata"] = _without_sr_policy(target_electrical)
    if allow_ghk_policy_change:
        for configuration in (saved_configuration, target_configuration):
            configuration["electrical_metadata"] = _without_ghk_policy(
                configuration.get("electrical_metadata")
            )
    activation_changed_sequence = (source_electrical or {}).get("activation_sequence") != (
        target_electrical or {}
    ).get("activation_sequence")
    if activation_changed_sequence and not allow_activation_sequence_change:
        raise ValueError(
            "Checkpoint ventricular activation sequence differs; an explicit experimental fork "
            "is required"
        )
    if allow_activation_sequence_change:
        for configuration in (saved_configuration, target_configuration):
            configuration["electrical_metadata"] = _without_activation_sequence(
                configuration.get("electrical_metadata")
            )
    if electrical_changed:
        for configuration in (saved_configuration, target_configuration):
            configuration.pop("electrical_dt_seconds")
            configuration["electrical_metadata"] = without_electrical_integration(
                configuration.get("electrical_metadata")
            )
    if electrical_rest_fork:
        for configuration in (saved_configuration, target_configuration):
            for key in ("electrical_metadata", "mapping_metadata", "feedback_metadata"):
                configuration.pop(key, None)
    if saved_configuration != target_configuration:
        raise ValueError(
            "Checkpoint runtime settings, physics configuration or source inputs differ"
        )
    if timestep_changed and not allow_mechanical_timestep_change:
        raise ValueError(
            "Checkpoint mechanical timestep differs; an explicit experimental fork is required"
        )
    if activation_changed and not allow_activation_timestep_change:
        raise ValueError(
            "Checkpoint activation integration policy differs; an explicit experimental fork "
            "is required"
        )
    if data["case"] != heart.case.metadata:
        raise ValueError("Checkpoint source case does not match")
    if data["has_feedback"] != (heart.feedback is not None):
        raise ValueError("Checkpoint electrical feedback mode does not match")
    if ("contact" in data) != (heart.contact is not None):
        raise ValueError("Checkpoint pericardial contact mode does not match")
    if not electrical_rest_fork and data.get("mapping_metadata") != getattr(
        getattr(heart, "mapping", None), "metadata", None
    ):
        raise ValueError("Checkpoint mesh mapping does not match")
    source_feedback = data.get("feedback_metadata")
    target_feedback = getattr(heart.feedback, "metadata", None)
    if (source_feedback or {}).get("activation_sequence") != (target_feedback or {}).get(
        "activation_sequence"
    ):
        if not allow_activation_sequence_change:
            raise ValueError(
                "Checkpoint fast endocardial conduction differs; an explicit experimental "
                "fork is required"
            )
        source_feedback = _without_activation_sequence(source_feedback)
        target_feedback = _without_activation_sequence(target_feedback)
    if source_feedback != target_feedback and not electrical_rest_fork:
        raise ValueError("Checkpoint mechanical feedback configuration does not match")
    source_metadata = electrical.get("metadata")
    target_metadata = getattr(heart.electrical, "metadata", None)
    if ghk_policy_identity(source_metadata) != source_ghk:
        raise ValueError("Checkpoint GHK policy metadata is inconsistent")
    if allow_sr_release_mode_change:
        source_metadata = _without_sr_policy(source_metadata)
        target_metadata = _without_sr_policy(target_metadata)
    if allow_ghk_policy_change:
        source_metadata = _without_ghk_policy(source_metadata)
        target_metadata = _without_ghk_policy(target_metadata)
    if allow_activation_sequence_change:
        source_metadata = _without_activation_sequence(source_metadata)
        target_metadata = _without_activation_sequence(target_metadata)
    if electrical_changed:
        source_metadata = without_electrical_integration(source_metadata)
        target_metadata = without_electrical_integration(target_metadata)
    else:
        target_metadata = metadata_at_origin(
            target_metadata, electrical.get("time_origin_seconds", 0.0)
        )
    if source_metadata != target_metadata and not electrical_rest_fork:
        raise ValueError("Checkpoint electrical metadata does not match")
    if not electrical_changed and electrical.get("dt_seconds") != heart.electrical.dt_seconds:
        raise ValueError("Checkpoint electrical timestep does not match")
    if not electrical_changed and electrical.get("clock_mode", "upstream") != getattr(
        heart.electrical, "clock_mode", "upstream"
    ):
        raise ValueError("Checkpoint electrical clock mode does not match")
    if not electrical_changed and getattr(heart.electrical, "time_origin_seconds", 0.0) not in (
        0.0,
        electrical.get("time_origin_seconds", 0.0),
    ):
        raise ValueError("Checkpoint electrical time origin does not match")
    if (
        not electrical_changed
        and source_clock != "endpoint"
        and electrical.get("time_origin_seconds", 0.0)
        != getattr(heart.electrical, "time_origin_seconds", 0.0)
    ):
        raise ValueError("Checkpoint electrical time origin does not match")
    if not electrical_rest_fork:
        if len(electrical["populations"]) != len(heart.electrical.populations):
            raise ValueError("Checkpoint ionic population configuration does not match")
        # Complete preflight before replacing any accepted state on the target.
        for (indices, population), saved_indices, values in zip(
            heart.electrical.populations,
            electrical["population_indices"],
            electrical["populations"],
            strict=True,
        ):
            if population.state.shape != values.shape:
                raise ValueError("Checkpoint ionic population shape does not match")
            if not torch.equal(indices, saved_indices):
                raise ValueError("Checkpoint ionic population indices do not match")
        for key in ("voltage", "stretch"):
            if getattr(heart.electrical, key).shape != electrical[key].shape:
                raise ValueError(f"Checkpoint electrical {key} shape does not match")
    reference = data["displacement_reference_position"]
    if reference.shape != heart.case.nodes.shape:
        raise ValueError("Checkpoint displacement reference shape does not match")
    if not isinstance(data["run_id"], str) or not data["run_id"]:
        raise ValueError("Checkpoint reporting run identity is missing")
    if data["displacement_reference_time_s"] > data["time_s"]:
        raise ValueError("Checkpoint displacement reference is later than the accepted state")
    if initialize_valves:
        if passive_valve_initialization == "equilibrium":
            initial_heart = CoupledState(
                MechanicalState(**data["mechanics"]),
                Land17State(data["activation"], data["activation_time_s"]),
                data["circulation"],
                data["pressure_mmhg"],
                data["time_s"],
                data["preloading_finished"],
                data["damping_factor"],
            )
            valve_states = heart.passive_valves.initialize_from_heart(
                initial_heart, heart.circulation
            )
        else:
            valve_states = heart.passive_valves.initial_state()
    if initialize_flow:
        initial_heart = CoupledState(
            MechanicalState(**data["mechanics"]),
            Land17State(data["activation"], data["activation_time_s"]),
            data["circulation"],
            data["pressure_mmhg"],
            data["time_s"],
            data["preloading_finished"],
            data["damping_factor"],
            valve_states,
        )
        flow_state = heart.coarse_flow.initial_state(heart, initial_heart)
    profile = getattr(getattr(heart, "contact", None), "penalty_profile", None)
    if profile is not None:
        profile.set_time(data["time_s"])
    if not electrical_rest_fork:
        heart.electrical.voltage = electrical["voltage"]
        heart.electrical.stretch = electrical["stretch"]
    heart.electrical.steps = electrical["steps"]
    heart.electrical.requested_steps = electrical["requested_steps"]
    heart.electrical.time_seconds = electrical.get(
        "time_seconds",
        electrical.get("time_origin_seconds", 0.0)
        + (electrical["steps"] * round(heart.electrical.dt_seconds * 1e10)) * 1e-10,
    )
    if electrical_changed:
        heart.electrical.steps = heart.electrical.requested_steps = 0
        heart.electrical.time_origin_seconds = fork_electrical_time
        heart.electrical.time_seconds = fork_electrical_time
    elif source_clock == "endpoint":
        heart.electrical.time_origin_seconds = electrical.get("time_origin_seconds", 0.0)
    heart.electrical.metadata = metadata_at_origin(
        getattr(heart.electrical, "metadata", None),
        getattr(heart.electrical, "time_origin_seconds", 0.0),
    )
    if not electrical_rest_fork:
        for (_, population), values in zip(
            heart.electrical.populations, electrical["populations"], strict=True
        ):
            population.state = values
        if getattr(heart.electrical, "conduction", None) is not None:
            from cardioforger.electrical.purkinje import restore_conduction

            restore_conduction(heart.electrical, electrical)
    heart.electrical._update_calcium()
    heart.jacobian = data["coupling_jacobian"]
    heart.run_id = data["run_id"]
    heart.displacement_reference_position = reference
    heart.displacement_reference_time_s = data["displacement_reference_time_s"]
    if "timestep_fork_provenance" in data:
        heart.timestep_fork_provenance = data["timestep_fork_provenance"]
    elif hasattr(heart, "timestep_fork_provenance"):
        del heart.timestep_fork_provenance
    if "passive_valve_fork_provenance" in data:
        heart.passive_valve_fork_provenance = data["passive_valve_fork_provenance"]
    elif hasattr(heart, "passive_valve_fork_provenance"):
        del heart.passive_valve_fork_provenance
    if "electrical_rest_fork_provenance" in data:
        heart.electrical_rest_fork_provenance = data["electrical_rest_fork_provenance"]
    elif hasattr(heart, "electrical_rest_fork_provenance"):
        del heart.electrical_rest_fork_provenance
    if electrical_rest_fork:
        if checkpoint_digest is None:
            with Path(path).open("rb") as stream:
                source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            source_hash = checkpoint_digest.validate(path)
        heart.electrical_rest_fork_provenance = {
            "source_checkpoint": str(Path(path).resolve()),
            "source_checkpoint_sha256": source_hash,
            "source_run_id": data["run_id"],
            "start_time_s": data["time_s"],
            "electrical_time_seconds": heart.electrical.time_seconds,
            "source_electrical_metadata": electrical.get("metadata"),
            "source_mapping_metadata": data.get("mapping_metadata"),
            "source_feedback_metadata": data.get("feedback_metadata"),
            "source_electrical_nodes": int(electrical["voltage"].shape[0]),
            "target_electrical_nodes": int(heart.electrical.voltage.shape[0]),
            "source_rest_check": rest_report,
            "policy": "target EP restarted from its constructed resting state (tissue cells, "
            "His-Purkinje cables and AV node); EP clock carried over; mechanics, Land17 "
            "activation, circulation, valve and flow histories restored unchanged",
            "assumption": "the source is at an electrical rest instant (end of diastole, "
            "before the next sinus stimulus), so a resting EP state is close to the source "
            "EP state; slow ionic memory (concentrations, SR load, AV-node recovery) of "
            "previous beats is not carried over",
        }
        heart.run_id = uuid4().hex
        heart.jacobian = None
    if initialize_valves:
        if checkpoint_digest is None:
            with Path(path).open("rb") as stream:
                source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            source_hash = checkpoint_digest.validate(path)
        heart.passive_valve_fork_provenance = {
            "source_checkpoint_sha256": source_hash,
            "source_run_id": data["run_id"],
            "start_time_s": data["time_s"],
            "initialization": passive_valve_initialization,
            "initialization_assumption": (
                "Static pressure equilibrium at accepted supports; new leaflet velocity zero"
                if passive_valve_initialization == "equilibrium"
                else "Unloaded rest coordinates; cold insertion transient not equilibrated"
            ),
            "coupling": heart.passive_valves.metadata["coupling"],
            "heart_histories_and_clocks_preserved": True,
        }
        heart.run_id = uuid4().hex
    if valve_parameters_changed:
        if checkpoint_digest is None:
            with Path(path).open("rb") as stream:
                source_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            source_hash = checkpoint_digest.validate(path)
        heart.passive_valve_fork_provenance = {
            "source_checkpoint_sha256": source_hash,
            "source_run_id": data["run_id"],
            "start_time_s": data["time_s"],
            "intervention": (
                "instantaneous same-geometry AV/MV/TV material parameter change"
                if (target_flow or {}).get("tricuspid_hydraulics")
                else "instantaneous same-geometry AV/MV material parameter change"
            ),
            "source_configuration_sha256": source_configuration_hash,
            "target_configuration_sha256": target_configuration_hash,
            "source_valves": source_valves,
            "target_valves": target_valves,
            "heart_histories_and_clocks_preserved": True,
            "leaflet_coordinates_and_velocities_preserved": True,
            "energy_assumption": "Material intervention changes stored elastic energy at fork; "
            "not a continuous disease progression or energy-conserving intervention",
        }
        heart.run_id = uuid4().hex
        heart.jacobian = None
        if getattr(heart, "coarse_flow", None) is not None:
            heart.coarse_flow.jacobian = None
    physics_changed = (
        timestep_changed
        or diffusion_changed
        or electrical_changed
        or activation_changed
        or sr_changed
        or newmark_changed
        or penalty_changed
        or initialize_flow
        or tricuspid_hydraulics_changed
        or right_valve_fork
        or right_shell_integrator_changed
    )
    if (
        physics_changed
        or acceptance_changed
        or numerical_changed
        or ghk_changed
        or stopping_changed
        or activation_changed_sequence
        or integrator_migrated
    ):
        if checkpoint_digest is None:
            with Path(path).open("rb") as stream:
                checkpoint_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        else:
            checkpoint_hash = checkpoint_digest.validate(path)
        heart.timestep_fork_provenance = {
            "source_circulation_integrator": source_integrator,
            "circulation_integrator": target_integrator,
            "circulation_integrator_migrated": integrator_migrated,
            "circulation_and_coarse_flow_histories_preserved": not initialize_flow,
            "source_checkpoint": str(Path(path).resolve()),
            "source_checkpoint_sha256": checkpoint_hash,
            "source_run_id": data["run_id"],
            "source_mechanical_dt_seconds": source_dt,
            "mechanical_dt_seconds": target_dt,
            "source_activation_max_dt_seconds": source_activation_dt,
            "activation_max_dt_seconds": target_activation_dt,
            "source_sr_release_mode": _sr_policy(source_electrical)[0],
            "sr_release_mode": _sr_policy(target_electrical)[0],
            "source_sr_release_policy": _sr_policy(source_electrical)[1],
            "sr_release_policy": _sr_policy(target_electrical)[1],
            "activation_stretch_path": "linear accepted-to-trial stretch when substepping",
            "activation_calcium_policy": "macro-end calcium held throughout substeps",
            "source_acceptance_tolerances": source_acceptance,
            "acceptance_tolerances": target_acceptance,
            "source_numerical_stopping": source_numerical,
            "numerical_stopping": target_numerical,
            "start_time_s": data["time_s"],
            "electrical_time_seconds": heart.electrical.time_seconds,
            "pressure_jacobian_reset": physics_changed or integrator_migrated,
            "source_hemodynamic_tuning": source_tuning,
            "hemodynamic_tuning": target_tuning,
            "source_contact_penalty_profile": source_penalty,
            "contact_penalty_profile": target_penalty,
            "coarse_flow_initialization": target_flow if initialize_flow else None,
            "historical_damping_preserved": True,
        }
        if diffusion_changed:
            heart.timestep_fork_provenance.update(
                change_kind="numerical_policy",
                source_electrical_diffusion_policy=source_diffusion,
                electrical_diffusion_policy=target_diffusion,
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=target_configuration_hash,
                complete_ionic_histories_preserved=not electrical_rest_fork,
                scientific_histories_and_native_clocks_preserved=(
                    not electrical_rest_fork and not electrical_changed
                ),
                diffusion_execution_caches_reset=True,
            )
            for owner in (heart.electrical, getattr(heart.electrical, "conduction", None)):
                if owner is not None and hasattr(owner, "_conditional_diffusion"):
                    owner._conditional_diffusion = None
            if getattr(heart, "coarse_flow", None) is not None:
                heart.coarse_flow.jacobian = None
        if ghk_changed:
            heart.timestep_fork_provenance.update(
                source_ghk_mode=source_ghk[0],
                ghk_mode=target_ghk[0],
                source_ghk_policy=dict(source_ghk[1]) if source_ghk[1] is not None else None,
                ghk_policy=dict(target_ghk[1]) if target_ghk[1] is not None else None,
                source_ghk_source_sha256=(source_ghk[1] or {}).get(
                    "upstream_source_sha256", UPSTREAM_SHA256
                ),
                ghk_source_sha256=(target_ghk[1] or {}).get(
                    "upstream_source_sha256", UPSTREAM_SHA256
                ),
            )
        if activation_changed_sequence:
            heart.timestep_fork_provenance.update(
                source_activation_sequence=(source_electrical or {}).get("activation_sequence"),
                activation_sequence=(target_electrical or {}).get("activation_sequence"),
            )
        if tricuspid_hydraulics_changed:
            heart.timestep_fork_provenance.update(
                source_tricuspid_hydraulics=source_flow.get("tricuspid_hydraulics"),
                tricuspid_hydraulics=target_flow.get("tricuspid_hydraulics"),
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=target_configuration_hash,
                circulation_and_coarse_flow_histories_preserved=True,
                tricuspid_geometry_energy_scope="New TV momentum/area interpretation; "
                "separate model intervention, not globally conservative reaction work",
            )
            heart.coarse_flow.jacobian = None
        if right_valve_fork:
            heart.timestep_fork_provenance.update(
                change_kind="right_valve_shells",
                right_valve_hydraulics=target_flow.get("right_valve_hydraulics"),
                held_reduced_valves=target_valves.get("held_valves"),
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=target_configuration_hash,
                circulation_and_coarse_flow_histories_preserved=True,
                reduced_tricuspid_history="held at the accepted checkpoint state",
                right_shell_start="prepared start poses at rest with a load ramp from the fork",
            )
            heart.coarse_flow.jacobian = None
        if right_shell_integrator_changed:
            heart.timestep_fork_provenance.update(
                source_right_shell_integrator=source_flow["right_valve_hydraulics"].get(
                    "integrator", {"method": "adaptive-cuda-tsit5-v1"}
                ),
                right_shell_integrator=target_flow["right_valve_hydraulics"].get(
                    "integrator", {"method": "adaptive-cuda-tsit5-v1"}
                ),
                circulation_and_coarse_flow_histories_preserved=True,
            )
            heart.coarse_flow.jacobian = None
        if stopping_changed:
            heart.timestep_fork_provenance.update(
                source_pressure_stopping=source_stopping,
                pressure_stopping=target_stopping,
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=target_configuration_hash,
            )
        if newmark_changed:
            heart.timestep_fork_provenance.update(
                source_newmark_integration=source_newmark.metadata(),
                newmark_integration=target_newmark.metadata(),
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=target_configuration_hash,
            )
        if electrical_changed:
            heart.timestep_fork_provenance.update(
                source_electrical_dt_seconds=source_ep_dt,
                electrical_dt_seconds=target_ep_dt,
                source_electrical_clock_mode=source_clock,
                electrical_clock_mode=target_clock,
                source_electrical_steps=electrical["steps"],
                source_electrical_requested_steps=electrical["requested_steps"],
                source_electrical_time_origin_seconds=electrical.get("time_origin_seconds", 0.0),
                electrical_time_origin_seconds=fork_electrical_time,
                source_electrical_metadata=electrical.get("metadata"),
                electrical_metadata=getattr(heart.electrical, "metadata", None),
                source_configuration_sha256=source_configuration_hash,
                target_configuration_sha256=hashlib.sha256(
                    json.dumps(
                        configuration_identity(heart), sort_keys=True, separators=(",", ":")
                    ).encode()
                ).hexdigest(),
                complete_ionic_histories_preserved=True,
                electrical_clock_policy=(
                    "Exact source next-update timestamp retained; endpoint counters rebased to zero"
                ),
            )
        heart.run_id = uuid4().hex
        if physics_changed or integrator_migrated:
            heart.jacobian = None
        if integrator_migrated and getattr(heart, "coarse_flow", None) is not None:
            heart.coarse_flow.jacobian = None
    if "contact" in data:
        for key, value in data["contact"].items():
            setattr(heart.contact, key, value)
    restore_provenance(
        heart,
        data,
        source_ionic_precision,
        source_configuration_hash,
        hashlib.sha256(
            json.dumps(
                configuration_identity(heart), sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest(),
    )
    reset = getattr(getattr(heart, "mechanics", None), "reset_linear_accelerators", None)
    if reset is not None:
        reset()
    return CoupledState(
        MechanicalState(**data["mechanics"]),
        Land17State(data["activation"], data["activation_time_s"]),
        data["circulation"],
        data["pressure_mmhg"],
        data["time_s"],
        data["preloading_finished"],
        data["damping_factor"],
        valve_states,
        flow_state,
    )
