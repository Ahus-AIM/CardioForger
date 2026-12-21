"""Optional passive valve submodel, with explicit one-way structural coupling.

Leaflets have independent accepted mechanical histories. They receive pressures
and moving supports from the heart, never activation or prescribed opening.
The original cap loading and 0D flow law are retained: there is deliberately no
additional wall reaction, which would double-count the existing cap loads.
"""

import copy
import hashlib
import json
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.numerical_policy import (
    numerical_value,
    with_actual_numerical_values,
)
from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.valves.passive_valves import (
    PassiveValveModel,
    PassiveValveOptions,
    PassiveValveState,
)
from cardioforger.valves.valve_contract import ValveParameterSet, leaflet_surface_state
from cardioforger.valves.valve_forcing import (
    complete_prescribed_forcing_report,
    hermite_midpoint,
)
from cardioforger.valves.valve_geometry import (
    load_valve_geometry,
    prepare_template_valve,
    save_valve_geometry,
    select_wall_root_nodes,
    source_annulus_proxy,
)

VALVE_NAMES = ("mitral", "tricuspid", "aortic")
COUPLING = (
    "One-way passive structural dynamics within the model. Original solid valve blocks, "
    "cavity pressure caps and 0D opening/flow laws remain. No added wall reaction or "
    "hydraulic feedback; not a replacement for the source solid-valve mechanics."
)


def _fingerprint(array):
    array = np.ascontiguousarray(array, dtype=np.float64)
    return hashlib.sha256(str(array.shape).encode() + array.tobytes()).hexdigest()


def _normal(name, source, cells, tags, ring):
    """Sign an attachment-plane normal using explicit chamber material centers."""
    center = source[ring].mean(0)
    if name in ("mitral", "tricuspid"):
        upstream, downstream = (33, 31) if name == "mitral" else (32, 30)
        a = source[np.unique(cells[tags == upstream])].mean(0)
        b = source[np.unique(cells[tags == downstream])].mean(0)
        direction = b - a
    else:
        lv = source[np.unique(cells[tags == 31])].mean(0)
        direction = center - lv
    _, _, axes = np.linalg.svd(source[ring] - center, full_matrices=False)
    normal = axes[2]
    if abs(normal @ direction) < 1e-6:
        raise ValueError(f"Ambiguous anatomical pressure direction for {name}; supply geometry")
    return normal if normal @ direction > 0 else -normal


def prepare_valve_system(case, output, *, supplied=None, options=None, valve_parameters=None):
    """Prepare generated or supplied structural geometry without changing the case."""
    output = Path(output)
    if output.exists():
        raise ValueError("A new passive-valve output directory is required")
    supplied = supplied or {}
    if set(supplied) - set(VALVE_NAMES):
        raise ValueError("Unknown supplied valve name")
    options = options or PassiveValveOptions()
    if valve_parameters is not None:
        if set(valve_parameters) - set(VALVE_NAMES):
            raise ValueError("Unknown valve in physical parameter specification")
        for entry in valve_parameters.values():
            if set(entry) != {"properties", "provenance"}:
                raise ValueError("Per-valve inputs require properties and provenance")
    source = (case.nodes if case.initial_position is None else case.initial_position).cpu().numpy()
    cells, tags = case.cells.cpu().numpy(), case.parameters[:, 10].cpu().numpy().astype(int)
    geometries = []
    for name in VALVE_NAMES:
        if name in supplied:
            geometry = load_valve_geometry(supplied[name])
            if geometry.name != name:
                raise ValueError("Supplied valve anatomy/name mismatch")
            if not np.array_equal(geometry.reference_source_nodes_m, source):
                raise ValueError("Supplied valve was prepared against a different source reference")
        else:
            ring, provenance = source_annulus_proxy(name, source, cells, tags)
            normal = _normal(name, source, cells, tags, ring)
            roots = None
            if name != "aortic":
                wall = np.unique(cells[tags == (31 if name == "mitral" else 30)])
                roots = select_wall_root_nodes(name, source, ring, normal, wall)
            geometry = prepare_template_valve(
                name,
                source,
                ring,
                normal,
                chord_root_source_ids=roots,
                attachment_provenance=provenance["description"],
            )
        geometries.append(geometry)
    parameter_sets = None
    if valve_parameters is not None:
        parameter_sets = {}
        for geometry in geometries:
            entry = valve_parameters.get(
                geometry.name,
                {
                    "properties": {},
                    "provenance": "Inherited explicitly prepared structural options",
                },
            )
            parameter_sets[geometry.name] = ValveParameterSet.prepare(
                geometry, options, entry["properties"], entry["provenance"]
            ).metadata
    output.mkdir(parents=True)
    entries = []
    for geometry in geometries:
        filename = f"{geometry.name}.npz"
        save_valve_geometry(output / filename, geometry)
        entries.append(
            {"name": geometry.name, "file": filename, "fingerprint": geometry.fingerprint()}
        )
    metadata = {
        "format": "passive-valve-system-v1",
        "source_case": case.metadata,
        "source_reference_sha256": _fingerprint(source),
        "source_node_count": len(source),
        "valves": entries,
        "mechanical_options": asdict(options),
        "coupling": COUPLING,
        "units": "metres, seconds, pascals, kilograms; no active muscle tension",
        "pressure_convention": {
            "mitral": "LA minus LV",
            "tricuspid": "RA minus RV",
            "aortic": "LV minus local systemic-root pressure (arterial compliance + R*Q)",
        },
        "anatomy_limitations": (
            "Generated templates and ventricular-wall chord anchors are not measured "
            "Karlsruhe leaflet or papillary anatomy. No papillary muscle body is inferred."
        ),
    }
    if parameter_sets is not None:
        metadata["format"] = "passive-valve-system-v2"
        metadata["physical_parameters"] = parameter_sets
    (output / "valves.json").write_text(json.dumps(metadata, indent=2) + "\n")
    return metadata


class PassiveValveSystem:
    """Three independent passive structural models sharing accepted heart supports."""

    def __init__(
        self,
        path,
        case,
        *,
        backend="auto",
        graph_warmups=2,
        retry_policy="substep",
        trial_recovery="reference",
        gradient_backend="reference",
        forcing_sampling="held_endpoint",
        wall_search_backend="reference",
        wall_pair_capacity=16,
        numerical_policy=None,
    ):
        self.numerical_policy = numerical_policy
        if backend not in ("auto", "eager", "cuda_graph", "cuda_graph_guarded"):
            raise ValueError("Unknown passive valve backend")
        if type(graph_warmups) is not int or graph_warmups not in (1, 2):
            raise ValueError("Passive valve graph warmups must be 1 or 2")
        if retry_policy not in ("none", "substep"):
            raise ValueError("Passive valve retry policy must be none or substep")
        if trial_recovery not in ("reference", "substep"):
            raise ValueError("Passive valve trial recovery must be reference or substep")
        if gradient_backend not in ("reference", "reuse"):
            raise ValueError("Unknown passive valve gradient backend")
        if forcing_sampling not in ("held_endpoint", "midpoint"):
            raise ValueError("Unknown passive valve forcing sampling policy")
        if wall_search_backend not in ("reference", "cuda"):
            raise ValueError("Unknown native-wall search execution backend")
        if not isinstance(wall_pair_capacity, int) or not 1 <= wall_pair_capacity <= 128:
            raise ValueError("Bounded native-wall pair capacity required")
        path = Path(path)
        metadata = json.loads((path / "valves.json").read_text())
        if metadata.get("format") not in ("passive-valve-system-v1", "passive-valve-system-v2"):
            raise ValueError("Unsupported passive-valve format")
        versioned = metadata["format"] == "passive-valve-system-v2"
        if versioned and set(metadata.get("physical_parameters", {})) != set(VALVE_NAMES):
            raise ValueError("Versioned physical parameters require every prepared valve")
        if not versioned and "physical_parameters" in metadata:
            raise ValueError("Per-valve parameters require a versioned preparation")
        if metadata["source_case"] != case.metadata:
            raise ValueError("Passive valve source case does not match")
        reference = case.nodes if case.initial_position is None else case.initial_position
        if metadata["source_reference_sha256"] != _fingerprint(reference.cpu().numpy()):
            raise ValueError("Passive valve source reference does not match")
        if tuple(entry["name"] for entry in metadata["valves"]) != VALVE_NAMES:
            raise ValueError("Expected named mitral, tricuspid and aortic models")
        self.models = []
        for entry in metadata["valves"]:
            filename = Path(entry["file"])
            if filename.name != entry["file"]:
                raise ValueError("Geometry file must be local to the prepared directory")
            geometry = load_valve_geometry(path / filename)
            if geometry.name != entry["name"] or geometry.fingerprint() != entry["fingerprint"]:
                raise ValueError("Passive valve geometry identity does not match")
            if not np.array_equal(geometry.reference_source_nodes_m, reference.cpu().numpy()):
                raise ValueError("Passive valve geometry uses a different source reference")
            numerical_options = PassiveValveOptions(**metadata["mechanical_options"])
            numerical_options = replace(
                numerical_options,
                **{
                    name: numerical_value(
                        self, "passive_valves", name, getattr(numerical_options, name)
                    )
                    for name in ("newton_iterations", "relative_tolerance", "absolute_tolerance_nm")
                },
            )
            parameters = (
                ValveParameterSet.restore(metadata["physical_parameters"][geometry.name], geometry)
                if versioned
                else None
            )
            model = PassiveValveModel(
                geometry,
                device=case.nodes.device,
                options=(
                    parameters.structural_options(numerical_options)
                    if parameters is not None
                    else numerical_options
                ),
                gradient_backend=gradient_backend,
                wall_search_backend=wall_search_backend,
                wall_pair_capacity=wall_pair_capacity,
            )
            model.physical_parameters = parameters
            self.models.append(model)
        self.actual_numerical_options = {
            model.definition.name: {
                name: getattr(model.options, name)
                for name in ("newton_iterations", "relative_tolerance", "absolute_tolerance_nm")
            }
            for model in self.models
        }
        actual = next(iter(self.actual_numerical_options.values()))
        self.numerical_policy_snapshot = with_actual_numerical_values(
            self, "passive_valves", actual
        )
        self.metadata = metadata
        self.identity = {
            "preparation": metadata,
            "models": [model.configuration_metadata for model in self.models],
            "numerical_retry": {
                "policy": retry_policy,
                "maximum_internal_dt_s": [0.00025, 0.000125],
                "restart": (
                    "original accepted leaflet history; held accepted endpoint supports/load"
                ),
                "acceptance": "unchanged force, geometry, contact and chord gates",
            },
        }
        self.last_diagnostics = None
        self.forcing_sampling = forcing_sampling
        self.wall_search_backend = wall_search_backend
        self.wall_pair_capacity = wall_pair_capacity
        if forcing_sampling == "midpoint":
            self.identity["forcing_sampling"] = {
                "schema": "accepted-local-pressure-midpoint-v1",
                "valves": ["mitral", "aortic"],
                "other_valves": "Original held-endpoint forcing and integration",
                "supports": "Cubic-Hermite midpoint of accepted/trial positions and velocities",
                "pressure": "Mean previous ACCEPTED local and trial endpoint pressure, Pa",
                "history": "passive-valve-history-pressure-v1 required; no missing-load inference",
                "endpoint": "Actual endpoint geometry and prescribed elastic-support work checked",
                "work_limit_j": 1e-10,
                "limitations": "No attachment reaction, moving-frame inertia or full FSI work",
            }
        self.backend = backend
        # Graph construction policy is execution provenance, not physical identity.
        self.graph_warmups = graph_warmups
        self.gradient_backend = gradient_backend
        self._iteration_graph_runner = None
        self.guard_statistics = {"attempts": 0, "fallbacks": 0}
        self.retry_policy = retry_policy
        # Select where the existing, checkpoint-identified retry policy runs.
        # This does not change its schedule, physical model or accepted histories.
        self.trial_recovery = trial_recovery
        self.trial_recovery_statistics = {
            "pressure_trials": 0,
            "recovery_trials": 0,
            "eligible_valves": 0,
            "substep_attempts": 0,
            "recovered_valves": 0,
            "unresolved_valves": 0,
        }
        self._retry_models = {}
        self._retry_graphs = {}
        self.last_retry_attempts = []

    def initial_state(self):
        return tuple(model.initial_state() for model in self.models)

    # ---------------------------------------------------- held (replaced) reduced valves
    def hold_valves(self, names):
        """Stop solving reduced valves replaced by a shell side model (TV).

        A held valve keeps its accepted leaflet history unchanged; trials report it as
        finite, converged and admissible with ``held`` set. It is recorded in the
        identity, so a checkpoint fork to or from a held model is explicit.
        """
        names = tuple(names)
        if not names or set(names) - {"tricuspid"}:
            raise ValueError("Only the reduced tricuspid can be held (right shells)")
        self.held_valves = names
        self.identity["held_valves"] = {
            "valves": list(names),
            "policy": "accepted reduced leaflet history held, not solved; the shell side "
            "model replaces it; trial reports carry held=True and pass",
        }
        self._iteration_graph_runner = None

    def _active_indices(self):
        held = getattr(self, "held_valves", ())
        return [i for i, name in enumerate(VALVE_NAMES) if name not in held]

    def _subset(self, old, pressures, model_positions):
        active = self._active_indices()
        if len(active) == len(self.models):
            return active, old, pressures, model_positions
        index = torch.as_tensor(active, device=pressures.device)
        return (
            active,
            [old[i] for i in active],
            pressures.index_select(0, index),
            None if model_positions is None else tuple(model_positions[i] for i in active),
        )

    @staticmethod
    def _held_report(template):
        report = {}
        for key, value in template.items():
            if isinstance(value, torch.Tensor):
                report[key] = (
                    torch.ones_like(value) if value.dtype == torch.bool else torch.zeros_like(value)
                )
            else:
                report[key] = value
        report["minimum_triangle_area_m2"] = torch.full_like(
            template["minimum_triangle_area_m2"], float("inf")
        )
        report["held"] = torch.ones_like(template["finite"])
        return report

    def _splice(self, old, active, states, reports):
        full_states, full_reports = list(old), [None] * len(self.models)
        for j, i in enumerate(active):
            full_states[i], full_reports[i] = states[j], reports[j]
        for i in range(len(self.models)):
            if full_reports[i] is None:
                full_reports[i] = self._held_report(reports[0])
        return tuple(full_states), full_reports

    def initialize_from_heart(self, accepted, circulation, *, local_pressures_pa=None):
        """Equilibrate NEW leaflet histories at the accepted supports and pressures."""
        midpoint = getattr(self, "forcing_sampling", "held_endpoint") == "midpoint"
        if midpoint and local_pressures_pa is None:
            raise ValueError("Midpoint initialization requires explicit accepted LOCAL pressures")
        pressures = (
            self.pressure_differences(circulation, accepted)
            if local_pressures_pa is None
            else local_pressures_pa
        )
        outputs = [
            model.initialize_equilibrium(
                accepted.mechanics.position,
                pressures[index],
                iterations_per_stage=32,
                stop_when_converged=True,
                record_continuation=True,  # keeps the per-stage residuals; no change of the solve
            )
            for index, model in enumerate(self.models)
        ]
        states, reports = zip(*outputs, strict=True)
        checks = self._report_checks(reports)
        self.initialization_diagnostics = reports
        self.initialization_record = self._initialization_record(reports, checks)
        try:
            self._accept_reports(states, reports, operation="initialization", checks=checks)
        except RuntimeError as error:
            raise RuntimeError(f"{error}; {self._initialization_summary()}") from error
        return self.seed_local_pressure_history(states, pressures) if midpoint else tuple(states)

    def _initialization_record(self, reports, checks):
        """Per valve: the acceptance flags, the stage residuals and iteration counts of the load
        continuation and the margins to the limit (fractions of ``absolute_tolerance_nm``; a stage
        or the final state passes at or below 1). Written on success and on refusal."""
        valves = {}
        for name, model, report, ok in zip(VALVE_NAMES, self.models, reports, checks, strict=True):
            tolerance = float(model.options.absolute_tolerance_nm)
            stages = [float(x) for x in report["continuation_force_residuals_nm"].tolist()]
            counts = [int(x) for x in report["continuation_iteration_counts"].tolist()]
            cap = int(report["iterations_per_stage"])
            final = float(report["absolute_force_residual_nm"])
            valves[name] = {
                "accepted": bool(ok),
                "converged": bool(report["converged"]),
                "finite": bool(report["finite"]),
                "admissible": bool(report["admissible"]),
                "all_continuation_stages_converged": bool(
                    report["all_continuation_stages_converged"]
                ),
                "tolerance_nm": tolerance,
                "final_force_residual_nm": final,
                "final_margin": final / tolerance,
                "stage_force_residuals_nm": stages,
                "maximum_stage_force_residual_nm": max(stages),
                "maximum_stage_margin": max(stages) / tolerance,
                "stage_iteration_counts": counts,
                "iterations_per_stage_cap": cap,
                "stages_at_cap": [i for i, n in enumerate(counts) if n >= cap],
                "stages_over_limit": [i for i, r in enumerate(stages) if r > tolerance],
                "pressure_pa": float(report["pressure_pa"]),
            }
        return {"schema": "passive-valve-initialization-v1", "valves": valves}

    def _initialization_summary(self):
        parts = []
        for name, v in self.initialization_record["valves"].items():
            parts.append(
                f"{name}: {'ok' if v['accepted'] else 'REJECTED'}, "
                f"final {v['final_force_residual_nm']:.2e} N m, worst stage "
                f"{v['maximum_stage_force_residual_nm']:.2e} N m (limit {v['tolerance_nm']:.0e}), "
                f"stages over limit {v['stages_over_limit']}, "
                f"stages at the {v['iterations_per_stage_cap']}-iteration cap {v['stages_at_cap']}"
            )
        return "; ".join(parts)

    def seed_local_pressure_history(self, states, pressures_pa):
        """Explicit new-history initialization; never infer missing accepted loads."""
        self.validate_state(states, require_pressure=False)
        if (
            not isinstance(pressures_pa, torch.Tensor)
            or pressures_pa.shape != (len(self.models),)
            or pressures_pa.dtype != torch.float64
            or any(pressures_pa.device != model.device for model in self.models)
            or not bool(torch.isfinite(pressures_pa).all())
        ):
            raise ValueError("Explicit finite FP64 LOCAL pressure vector in Pa required")
        return tuple(
            PassiveValveState(
                state.q.detach().clone(), state.velocity.detach().clone(), pressure.detach().clone()
            )
            for state, pressure in zip(states, pressures_pa, strict=True)
        )

    def validate_state(self, states, *, require_pressure=None):
        if not isinstance(states, (tuple, list)) or len(states) != len(self.models):
            raise ValueError("Passive valve histories are missing or incomplete")
        for model, state in zip(self.models, states, strict=True):
            expected = model.initial_state()
            for name in ("q", "velocity"):
                value, layout = getattr(state, name), getattr(expected, name)
                if value.shape != layout.shape or value.device != layout.device:
                    raise ValueError("Passive valve history shape/device mismatch")
                if value.dtype != torch.float64 or not torch.isfinite(value).all().item():
                    raise ValueError("Passive valve history must be finite float64")
            pressure = state.accepted_local_pressure_pa
            required = (
                getattr(self, "forcing_sampling", "held_endpoint") == "midpoint"
                if require_pressure is None
                else require_pressure
            )
            if pressure is None:
                if required:
                    raise ValueError("Midpoint histories require accepted LOCAL endpoint pressures")
            elif (
                not isinstance(pressure, torch.Tensor)
                or pressure.shape != ()
                or pressure.dtype != torch.float64
                or pressure.device != model.device
                or not bool(torch.isfinite(pressure))
            ):
                raise ValueError("Accepted LOCAL pressure history must be finite scalar FP64 Pa")

    def restore_state(self, values):
        if not isinstance(values, dict) or tuple(values) != VALVE_NAMES:
            raise ValueError("Passive valve checkpoint must identify all three valves")
        states = tuple(
            PassiveValveState.from_state_dict(values[name], device=model.device)
            for name, model in zip(VALVE_NAMES, self.models, strict=True)
        )
        self.validate_state(states)
        return states

    def save_state(self, states):
        self.validate_state(states)
        return {name: state.state_dict() for name, state in zip(VALVE_NAMES, states, strict=True)}

    @staticmethod
    def pressure_differences(circulation, state):
        algebraics = circulation.algebraics(state.circulation, state.pressure_mmhg)
        lv, ra, rv, la = state.pressure_mmhg.unbind()
        return torch.stack((la - lv, ra - rv, lv - algebraics[1])) * MMHG_TO_PA

    def advance(self, old, accepted, circulation, dt_s, *, previous_mechanics=None):
        """Original pressure-driven entry point with its acceptance/retry policy."""
        forcing = {}
        if getattr(self, "forcing_sampling", "held_endpoint") == "midpoint":
            forcing = {
                "previous_position": None
                if previous_mechanics is None
                else previous_mechanics.position,
                "previous_velocity": None
                if previous_mechanics is None
                else previous_mechanics.velocity,
                "endpoint_velocity": accepted.mechanics.velocity,
            }
        return self.advance_with_pressures(
            old,
            accepted.mechanics.position,
            self.pressure_differences(circulation, accepted),
            dt_s,
            **forcing,
        )

    def advance_with_pressures(
        self,
        old,
        position,
        pressures_pa,
        dt_s,
        *,
        check=True,
        previous_position=None,
        previous_velocity=None,
        endpoint_velocity=None,
    ):
        """Use the selected explicit forcing policy from immutable accepted histories."""
        if getattr(self, "forcing_sampling", "held_endpoint") == "held_endpoint":
            return self._advance_held_endpoint(old, position, pressures_pa, dt_s, check=check)
        if old is None or len(old) != len(self.models):
            raise ValueError("Initialize complete midpoint valve histories before advancing")
        if previous_position is None or previous_velocity is None or endpoint_velocity is None:
            raise ValueError("Midpoint forcing requires accepted/trial mechanical endpoints")
        if (
            not isinstance(pressures_pa, torch.Tensor)
            or pressures_pa.shape != (len(self.models),)
            or pressures_pa.dtype != torch.float64
            or pressures_pa.device != position.device
        ):
            raise ValueError("Trial endpoint LOCAL pressures must be a device FP64 Pa vector")
        for state in old:
            pressure = state.accepted_local_pressure_pa
            if (
                not isinstance(pressure, torch.Tensor)
                or pressure.shape != ()
                or pressure.dtype != torch.float64
                or pressure.device != position.device
            ):
                raise ValueError("Midpoint forcing requires previous accepted LOCAL pressures")
        force_position = hermite_midpoint(
            previous_position, previous_velocity, position, endpoint_velocity, dt_s
        )
        previous_pressure = torch.stack([state.accepted_local_pressure_pa for state in old])
        selected = [model.definition.name in ("mitral", "aortic") for model in self.models]
        force_pressure = torch.where(
            pressures_pa.new_tensor(selected, dtype=torch.bool),
            0.5 * (previous_pressure + pressures_pa),
            pressures_pa,
        )
        model_positions = tuple(force_position if active else position for active in selected)
        states = self._advance_held_endpoint(
            old, force_position, force_pressure, dt_s, check=check, model_positions=model_positions
        )
        reports, updated = [], []
        for index, (model, before, after, report) in enumerate(
            zip(self.models, old, states, self.last_diagnostics, strict=True)
        ):
            endpoint_report = (
                complete_prescribed_forcing_report(
                    model, before, after, previous_position, force_position, position, report
                )
                if selected[index]
                else dict(report)
            )
            work_ok = endpoint_report["energy_balance_error_j"].abs() <= 1e-10
            if selected[index]:
                endpoint_report["converged"] = endpoint_report["converged"] & work_ok
            endpoint_report["support_work_acceptable"] = work_ok
            endpoint_report["force_quadrature_pressure_pa"] = force_pressure[index].detach().clone()
            endpoint_report["endpoint_local_pressure_pa"] = pressures_pa[index].detach().clone()
            reports.append(endpoint_report)
            updated.append(
                PassiveValveState(after.q, after.velocity, pressures_pa[index].detach().clone())
            )
        self.last_diagnostics = reports
        if check:
            self._accept_reports(updated, reports, operation="midpoint endpoint/work step")
        return tuple(updated)

    def _advance_held_endpoint(
        self, old, position, pressures_pa, dt_s, *, check=True, model_positions=None
    ):
        """Trial from the same history with MV/TV/AV pressure differences in Pa.

        ``check=False`` performs one graph/eager trial, stores device reports,
        and leaves acceptance to the outer coupled solver. Reference recovery
        does not read dynamic device scalars on the host with the original
        backends. The optional guarded backend reads one complete short-trial
        acceptance result before choosing its full-budget fallback.
        Optional substep trial recovery inspects completed reports and retries
        finite, admissible nonconvergence from the original accepted history.
        Exhaustion still returns failed reports for the outer solver to reject.
        ``check=True`` retains the original acceptance and substep retries.
        """
        if old is None or len(old) != len(self.models):
            raise ValueError("Initialize passive valve histories before advancing")
        pressures = pressures_pa
        if (
            not isinstance(pressures, torch.Tensor)
            or pressures.shape != (len(self.models),)
            or pressures.dtype != torch.float64
            or pressures.device != position.device
        ):
            raise ValueError("Valve pressure differences must be float64 MV/TV/AV Pa on device")
        graph = self.backend in ("cuda_graph", "cuda_graph_guarded") or (
            self.backend == "auto" and position.is_cuda and dt_s <= 0.001
        )
        source_options = {} if model_positions is None else {"model_positions": model_positions}
        if graph:
            if self.backend == "cuda_graph_guarded":
                states, reports = self._guarded_graph_advance(
                    old, position, pressures, dt_s, **source_options
                )
            else:
                states, reports = self._full_graph_advance(
                    old, position, pressures, dt_s, **source_options
                )
        else:
            states, reports = [], []
            active = self._active_indices()
            for index, (model, state) in enumerate(zip(self.models, old, strict=True)):
                if index not in active:
                    states.append(state)
                    reports.append(None)
                    continue
                local_position = position if model_positions is None else model_positions[index]
                updated, report = model.advance(state, dt_s, local_position, pressures[index])
                states.append(updated)
                reports.append(report)
            template = next(report for report in reports if report is not None)
            reports = [self._held_report(template) if r is None else r for r in reports]
        states, reports = list(states), list(reports)
        known, self._trial_checks_known = getattr(self, "_trial_checks_known", False), False
        self.last_retry_attempts = []
        recover_trials = not check and getattr(self, "trial_recovery", "reference") == "substep"
        if not check and not recover_trials:
            self.last_diagnostics = reports
            return tuple(states)
        # Held (replaced) valves always pass; a passed guarded short trial is known.
        checks = [True] * len(reports) if known else self._report_checks(reports)
        if recover_trials:
            statistics = self.trial_recovery_statistics
            statistics["pressure_trials"] += 1
            if all(checks):
                self.last_diagnostics = reports
                return tuple(states)
            eligible = self._trial_recovery_eligibility(reports)
            attempted_trial = False
        for index, ok in enumerate(checks):
            attempts = 0
            coarse = reports[index]
            internal_dt = self.models[index].options.max_internal_dt_s
            retry = (
                not ok
                and getattr(self, "retry_policy", "none") == "substep"
                and (not recover_trials or eligible[index])
            )
            if recover_trials and retry:
                statistics["eligible_valves"] += 1
            if retry:
                for finer_dt in (0.00025, 0.000125):
                    if finer_dt >= internal_dt:
                        continue
                    self.last_retry_attempts.append(
                        {
                            "valve": VALVE_NAMES[index],
                            "maximum_internal_dt_s": internal_dt,
                            "diagnostics": reports[index],
                        }
                    )
                    attempts += 1
                    if recover_trials:
                        statistics["substep_attempts"] += 1
                        if not attempted_trial:
                            statistics["recovery_trials"] += 1
                        attempted_trial = True
                    states[index], reports[index] = self._retry_one(
                        index,
                        old[index],
                        position if model_positions is None else model_positions[index],
                        pressures[index],
                        dt_s,
                        finer_dt,
                        graph=graph,
                    )
                    internal_dt = finer_dt
                    checks[index] = self._report_checks([reports[index]])[0]
                    if checks[index]:
                        break
                    if recover_trials and not self._trial_recovery_eligibility([reports[index]])[0]:
                        break
            if recover_trials and not retry:
                continue
            reports[index] = dict(reports[index])
            if recover_trials:
                if attempts:
                    statistics["recovered_valves" if checks[index] else "unresolved_valves"] += 1
                reports[index]["trial_recovery_attempts"] = old[index].q.new_tensor(
                    attempts, dtype=torch.long
                )
                reports[index]["trial_recovery_internal_dt_s"] = old[index].q.new_tensor(
                    internal_dt
                )
                reports[index]["trial_recovery_initial_residual"] = (
                    coarse["residual"].detach().clone()
                )
            else:
                reports[index]["retry_attempts"] = old[index].q.new_tensor(
                    attempts, dtype=torch.long
                )
                reports[index]["accepted_internal_dt_s"] = old[index].q.new_tensor(internal_dt)
                reports[index]["coarse_step_residual"] = coarse["residual"].detach().clone()
        if check:
            self._accept_reports(states, reports, operation="mechanical step", checks=checks)
        self.last_diagnostics = reports
        return tuple(states)

    @staticmethod
    def _trial_recovery_eligibility(reports):
        """Read only completed, physically admissible nonlinear failures."""
        return (
            torch.stack(
                [
                    report["finite"]
                    & report["admissible"]
                    & ~report["converged"]
                    & torch.isfinite(report["residual"])
                    & torch.isfinite(report["minimum_triangle_area_m2"])
                    & (report["minimum_triangle_area_m2"] > 0)
                    for report in reports
                ]
            )
            .detach()
            .cpu()
            .tolist()
        )

    def trial_recovery_report(self):
        """Invocation-local work counters include rejected pressure probes."""
        return {
            "policy": self.trial_recovery,
            "retry_policy": self.retry_policy,
            "maximum_internal_dt_s": list(
                self.identity["numerical_retry"]["maximum_internal_dt_s"]
            ),
            "cumulative_pressure_trials": dict(self.trial_recovery_statistics),
            "scope": "All pressure trials in this process, including rejected probes; "
            "counters restart on a new process and are not accepted physical history",
            "restart": "Original accepted leaflet q/velocity with identical supports/load; "
            "outer timestep and final acceptance gates unchanged",
        }

    def _iteration_runner(self, active, dt_s, position, pressures, source_options):
        """One per-Newton-iteration graph set shared by the short and full budgets.

        The active valves run as parallel branches of each graph (fork/join on side
        streams; same kernels per valve in the same order, no shared buffers).
        """
        from cardioforger.valves.valve_graph import PassiveValveIterationGraphRunner

        runner = getattr(self, "_iteration_graph_runner", None)
        if runner is None or runner.dt_s != dt_s:
            runner = self._iteration_graph_runner = PassiveValveIterationGraphRunner(
                [self.models[i] for i in active],
                dt_s,
                warmups=getattr(self, "graph_warmups", 2),
                source_position=position,
                pressures_pa=pressures,
                parallel=True,
                **source_options,
            )
        return runner

    def _full_graph_advance(self, old, position, pressures, dt_s, *, model_positions=None):
        full_old = old
        active, old, pressures, model_positions = self._subset(old, pressures, model_positions)
        source_options = {} if model_positions is None else {"model_positions": model_positions}
        states, reports = self._iteration_runner(
            active, dt_s, position, pressures, source_options
        ).advance(old, dt_s, position, pressures, **source_options)
        if len(active) == len(self.models):
            return states, reports
        return self._splice(full_old, active, states, reports)

    def _guarded_graph_advance(self, old, position, pressures, dt_s, *, model_positions=None):
        """Try two Newton iterations; a failed check restarts the ORIGINAL history.

        The short trial replays the full-budget iteration graphs with two Newton
        iterations per internal step. Its one host Boolean is read after a complete
        short trial, never inside a Newton/linear loop. Failed short outputs are
        discarded. Original full-budget and finer-substep retries remain intact.
        """
        full_options = {} if model_positions is None else {"model_positions": model_positions}
        full_old, full_pressures = old, pressures
        active, old, pressures, model_positions = self._subset(old, pressures, model_positions)
        source_options = {} if model_positions is None else {"model_positions": model_positions}
        runner = self._iteration_runner(active, dt_s, position, pressures, source_options)
        self.guard_statistics["attempts"] += 1
        states, reports = runner.advance(
            old,
            dt_s,
            position,
            pressures,
            newton_iterations=min(2, runner.models[0].options.newton_iterations),
            **source_options,
        )
        if not all(self._report_checks(reports)):
            self.guard_statistics["fallbacks"] += 1
            return self._full_graph_advance(
                full_old, position, full_pressures, dt_s, **full_options
            )
        # The accepted short trial's checks were just read; the caller's recovery or
        # acceptance pass reuses them instead of a second host read.
        self._trial_checks_known = True
        if len(active) == len(self.models):
            return states, reports
        return self._splice(full_old, active, states, reports)

    def _retry_one(self, index, old, position, pressure, dt_s, internal_dt, *, graph):
        """Retry only the failed subsystem from its original accepted history."""
        key = (index, internal_dt)
        if key not in self._retry_models:
            # Only the integration interval changes. Reference operators and
            # all geometry/material tensors remain immutable and are shared.
            model = copy.copy(self.models[index])
            model.options = replace(model.options, max_internal_dt_s=internal_dt)
            self._retry_models[key] = model
        model = self._retry_models[key]
        if not graph:
            return model.advance(old, dt_s, position, pressure)
        from cardioforger.valves.valve_graph import PassiveValveIterationGraphRunner

        # Per-Newton-iteration graphs: a first finer-step retry captures one iteration,
        # not the whole loop.
        graph_key = (*key, dt_s)
        if graph_key not in self._retry_graphs:
            self._retry_graphs[graph_key] = PassiveValveIterationGraphRunner(
                [model],
                dt_s,
                source_position=position,
                pressures_pa=pressure[None],
                warmups=getattr(self, "graph_warmups", 2),
            )
        states, reports = self._retry_graphs[graph_key].advance(
            [old], dt_s, position, pressure[None]
        )
        return states[0], reports[0]

    @staticmethod
    def _report_checks(reports):
        return (
            torch.stack(
                [
                    report["finite"]
                    & report["converged"]
                    & report.get("admissible", report["finite"])
                    & (report["minimum_triangle_area_m2"] > 0)
                    for report in reports
                ]
            )
            .detach()
            .cpu()
            .tolist()
        )

    def _accept_reports(self, states, reports, *, operation, checks=None):
        """Explicit observer/acceptance boundary, never an inner solve read."""
        if checks is None:
            checks = self._report_checks(reports)
        if not all(checks):
            self.last_rejected_diagnostics = reports
            self.last_rejected_states = tuple(states)
            failed = [name for name, ok in zip(VALVE_NAMES, checks, strict=True) if not ok]
            raise RuntimeError(f"Passive valve {operation} rejected: {failed}")

    def export_arrays(self, states, position):
        self.validate_state(states)
        arrays = {}
        for name, model, state in zip(VALVE_NAMES, self.models, states, strict=True):
            parameters = getattr(model, "physical_parameters", None)
            if parameters is None:
                vertices = model.vertices(state, position)
            else:
                vertices, aperture = leaflet_surface_state(model, state, position)
                for key, value in aperture.items():
                    arrays[f"valve_{name}_{key}"] = value
                arrays[f"valve_{name}_surface_schema"] = torch.tensor(1, device=model.device)
                arrays[f"valve_{name}_parameter_sha256"] = torch.tensor(
                    list(bytes.fromhex(parameters.fingerprint)),
                    dtype=torch.uint8,
                    device=model.device,
                )
            arrays[f"valve_{name}_position_m"] = vertices
            arrays[f"valve_{name}_triangles"] = model.triangles
            arrays[f"valve_{name}_leaflet_ids"] = torch.tensor(
                model.definition.triangle_leaflet_ids.copy(), device=model.device
            )
            arrays[f"valve_{name}_chord_edges"] = model.chords
            arrays[f"valve_{name}_q"] = state.q
            arrays[f"valve_{name}_velocity"] = state.velocity
            if state.accepted_local_pressure_pa is not None:
                arrays[f"valve_{name}_accepted_local_pressure_pa"] = (
                    state.accepted_local_pressure_pa
                )
        return arrays
