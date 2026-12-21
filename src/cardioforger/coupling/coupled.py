"""GPU electrical/calcium/contraction/mechanics/closed-circulation coupling.

The pressure-volume solve is transactional: every trial starts from the same
accepted mechanical, crossbridge and circulation histories. Broyden updates
and acceptance metrics remain on device. Optional pressure stopping reads one
Boolean after a complete trial solely for outer scheduling.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.core.settings_tree import read_settings, settings_fingerprint
from cardioforger.coupling.circulation import (
    NATIVE_VALVE_INERTIA_COEFFICIENT,
    WholeHeartCirculation,
)
from cardioforger.coupling.coupled_acceptance import (
    AcceptanceTolerances,
    InterfaceConvergenceError,
)
from cardioforger.coupling.invalid_deformation import (
    INVALID_DEFORMATION_LABEL,
    STRICT_INVALID_DEFORMATION,
)
from cardioforger.coupling.pressure_globalization import (
    PRESSURE_GLOBALIZATION_LABELS,
    PressureGlobalizationOptions,
)
from cardioforger.coupling.pressure_stopping import (
    PressureStoppingOptions,
    validate_pressure_stopping,
)
from cardioforger.coupling.retry_policy import RetryController, validate_retry_policy
from cardioforger.coupling.right_shell_methods import DEFAULT_RIGHT_SHELL_INTEGRATOR
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.mechanics.activation import Land17, Land17State
from cardioforger.mechanics.boundary import (
    ContactBoundary,
    cavity_volumes,
    contact_master_surface,
)
from cardioforger.mechanics.fem import MechanicalState, Mechanics
from cardioforger.solvers.linear_options import LinearSolveOptions
from cardioforger.solvers.newton_options import NewtonSolveOptions


class _StepRejected(RuntimeError):
    """The acceptance check rejected the step after every attempt (state restored). ``step`` takes
    it again as two half steps and raises a plain ``RuntimeError`` with the same message when that
    is impossible or fails. Hard stops (invalid-deformation limit, non-finite voltage) never use
    this class."""


# Per-step records of every solver attempt; a half-step retry concatenates the failed full-size
# attempts and those of its two half steps, in the order made.
_ATTEMPT_RECORDS = (
    "last_step_attempt_diagnostics",
    "last_step_attempt_feedback_counts",
    "last_step_attempt_pressure_globalization",
    "last_step_attempt_solver_budgets",
    "last_step_attempt_strategies",
    "last_step_attempt_pressure_stopping",
    "last_step_interface_failures",
)


class _MechanicalTrialTraces:
    """Small selected-trial traces; cumulative work counters are intentionally excluded."""

    names = (
        "last_newton_residuals",
        "last_linear_residuals",
        "last_linear_forcing_terms",
        "last_linear_relative_residual",
        "last_newton_globalization",
    )

    @staticmethod
    def _clone(value):
        if isinstance(value, torch.Tensor):
            return value.clone()
        if isinstance(value, dict):
            return {key: _MechanicalTrialTraces._clone(item) for key, item in value.items()}
        return value

    @staticmethod
    def _select(accept, candidate, previous):
        if isinstance(candidate, torch.Tensor) and isinstance(previous, torch.Tensor):
            if candidate.shape != previous.shape:
                raise ValueError("Mechanical trace shape changed during pressure solve")
            return torch.where(accept, candidate, previous)
        if isinstance(candidate, dict) and isinstance(previous, dict):
            if candidate.keys() != previous.keys():
                raise ValueError("Mechanical trace fields changed during pressure solve")
            return {
                key: _MechanicalTrialTraces._select(accept, candidate[key], previous[key])
                for key in previous
            }
        # Non-tensor entries are fixed algorithm metadata (or optional None).
        if type(candidate) is not type(previous) or candidate != previous:
            raise ValueError("Mechanical trace metadata changed during pressure solve")
        return previous

    def __init__(self, mechanics):
        self.values = {
            name: self._clone(getattr(mechanics, name))
            for name in self.names
            if hasattr(mechanics, name)
        }

    def select(self, accept, candidate):
        if self.values.keys() != candidate.values.keys():
            raise ValueError("Mechanical trace presence changed during pressure solve")
        self.values = {
            name: self._select(accept, candidate.values[name], value)
            for name, value in self.values.items()
        }

    def restore(self, mechanics):
        for name, value in self.values.items():
            setattr(mechanics, name, value)


class _StepSnapshot:
    """Device copies of known mutable histories; original tensor bindings survive restore."""

    def __init__(self, after_restore=None):
        self.attributes = []
        self.buffers = []
        self.callbacks = []
        self.after_restore = after_restore

    def capture(self, owner, names):
        for name in names:
            present = hasattr(owner, name)
            value = getattr(owner, name, None)
            saved = value.clone() if isinstance(value, torch.Tensor) else value
            self.attributes.append((owner, name, present, value, saved))

    def buffer(self, value):
        self.buffers.append((value, value.clone()))

    def restore(self):
        for owner, name, present, original, saved in self.attributes:
            if not present:
                if hasattr(owner, name):
                    delattr(owner, name)
            else:
                if isinstance(original, torch.Tensor):
                    original.copy_(saved)
                setattr(owner, name, original)
        for original, saved in self.buffers:
            original.copy_(saved)
        for callback in self.callbacks:
            callback()
        if self.after_restore is not None:
            self.after_restore()


def _voltage_range_failure(electrical, time_s):
    """Name the non-finite tissue/cable voltages of a rejected attempt (failure path only).

    The pinned O'Hara cell update returns NaN for a voltage outside its table domain;
    this is the diagnosable form of that failure, not a check on accepted steps.
    """
    from cardioforger.electrical.purkinje import OHARA_TABLE_DOMAIN_MV

    tissue = int((~torch.isfinite(electrical.voltage)).sum())
    conduction = getattr(electrical, "conduction", None)
    cable = (
        []
        if conduction is None
        else torch.nonzero(~torch.isfinite(conduction.voltage)).flatten().tolist()
    )
    lo, hi = OHARA_TABLE_DOMAIN_MV
    return (
        f"Voltage range error in the step from t={time_s:.6f} s: {tissue} tissue and "
        f"{len(cable)} Purkinje cable nodes became non-finite (cable nodes {cable[:16]}"
        f"{' ...' if len(cable) > 16 else ''}); the pinned O'Hara cell update returns NaN "
        f"outside its voltage table domain [{lo}, {hi}) mV.",
        cable[:16],
    )


def _with_prestep_cable_voltage(electrical, failure):
    """Append the restored (last accepted, finite) voltage of the named cable nodes."""
    message, nodes = failure
    conduction = getattr(electrical, "conduction", None)
    if conduction is None or not nodes:
        return message
    values = (conduction.voltage[nodes] * 1e3).tolist()
    return message + f" Their last accepted voltages: {[round(v, 2) for v in values]} mV."


@dataclass(frozen=True)
class CoupledState:
    mechanics: MechanicalState
    activation: Land17State
    circulation: torch.Tensor
    pressure_mmhg: torch.Tensor
    time_s: float = 0.0
    preloading_finished: bool = False
    damping_factor: float = 0.5
    passive_valves: tuple | None = None
    coarse_flow: object | None = None


class CoupledHeart:
    """Replaceable component interfaces with actual native integration steps."""

    def __init__(
        self,
        case,
        electrical,
        mapping,
        settings,
        *,
        contact=True,
        coupling_iterations=8,
        contact_force_mode="upstream",
        contact_minimum_cosine=0.0,
        systemic_venous_resistance=None,
        right_valve_inertia_coefficient=NATIVE_VALVE_INERTIA_COEFFICIENT,
        mechanical_dt_seconds=0.001,
        experimental_timestep=False,
        max_activation_dt_s=None,
        pressure_trial_warm_start=False,
        acceptance_tolerances=None,
        pressure_globalization=None,
        fiber_stretch_backend="torch",
        retry_policy="conservative",
        pressure_stopping=None,
        numerical_policy=None,
        invalid_deformation_policy=None,
        right_shell_integrator=DEFAULT_RIGHT_SHELL_INTEGRATOR,
        added_pericardial_fluid_ml=None,
        sac_compliance_ramp=None,
    ):
        self.numerical_policy = numerical_policy
        self.invalid_deformation_policy = (
            STRICT_INVALID_DEFORMATION
            if invalid_deformation_policy is None
            else invalid_deformation_policy
        )
        self.retry_policy = validate_retry_policy(retry_policy)
        if fiber_stretch_backend not in ("torch", "fused"):
            raise ValueError("fiber_stretch_backend must be torch or fused")
        self.fiber_stretch_backend = fiber_stretch_backend
        self.case, self.electrical, self.mapping = case, electrical, mapping
        self.mechanical_dt_seconds = mechanical_dt_seconds
        self.experimental_timestep = experimental_timestep
        self.pressure_trial_warm_start = pressure_trial_warm_start
        self.pressure_globalization = (
            PressureGlobalizationOptions()
            if pressure_globalization is None
            else pressure_globalization
        )
        if not isinstance(self.pressure_globalization, PressureGlobalizationOptions):
            raise TypeError("pressure_globalization must be PressureGlobalizationOptions")
        self.pressure_stopping = (
            PressureStoppingOptions() if pressure_stopping is None else pressure_stopping
        )
        validate_pressure_stopping(
            self.pressure_stopping,
            globalization=self.pressure_globalization.enabled,
            corrections=coupling_iterations,
        )
        self.acceptance_tolerances = (
            AcceptanceTolerances() if acceptance_tolerances is None else acceptance_tolerances
        )
        if not isinstance(self.acceptance_tolerances, AcceptanceTolerances):
            raise TypeError("acceptance_tolerances must be AcceptanceTolerances")
        self.validate_timestep(mechanical_dt_seconds)
        self.runtime_settings_sha256 = settings_fingerprint(settings)
        self.contact_force_mode = contact_force_mode
        self.mechanics = Mechanics(case, newton_iterations=4)
        self.mechanics.numerical_policy = numerical_policy
        self.activation = Land17(
            case.parameters[:, 10],
            settings,
            device=case.nodes.device,
            max_activation_dt_s=max_activation_dt_s,
        )
        self.circulation = WholeHeartCirculation(
            settings,
            device=case.nodes.device,
            systemic_venous_resistance=systemic_venous_resistance,
            right_valve_inertia_coefficient=right_valve_inertia_coefficient,
            right_shell_integrator=right_shell_integrator,
        )
        self.coupling_iterations = coupling_iterations
        initial = case.nodes if case.initial_position is None else case.initial_position
        sac_configuration = case.metadata.get("pericardial_sac")
        if added_pericardial_fluid_ml is None and sac_configuration is not None:
            added_pericardial_fluid_ml = sac_configuration.get("added_pericardial_fluid_ml", 0.0)
        if added_pericardial_fluid_ml is not None and not contact:
            raise ValueError("A sealed pericardial space requires its signed sliding contact")
        self.contact = (
            ContactBoundary(
                initial,
                contact_master_surface(case),
                case.surfaces[161],
                fixed=case.fixed,
                force_mode=contact_force_mode,
                minimum_cosine=contact_minimum_cosine,
            )
            if contact and added_pericardial_fluid_ml is None and "fixed_sac" not in case.metadata
            else None
        )
        self.pericardial_space = None
        self.fixed_sac = None
        if "fixed_sac" in case.metadata:
            from cardioforger.coupling.fixed_sac import FixedSac

            if not contact or added_pericardial_fluid_ml is not None or sac_configuration:
                raise ValueError("A fixed sac needs the contact plugin and no deformable sac")
            self.fixed_sac = FixedSac(case)
            self.contact = self.fixed_sac.contact_boundary(case)
            self.contact_force_mode = "signed-frictionless"
        if added_pericardial_fluid_ml is not None:
            from cardioforger.coupling.pericardial_space import (
                PericardialSpace,
            )

            self.pericardial_space = PericardialSpace(
                case, added_pericardial_fluid_ml, compliance_ramp=sac_compliance_ramp
            )
            self.contact = self.pericardial_space.contact_boundary(case)
            self.contact_force_mode = "signed-frictionless"
        self.jacobian = None
        self.passive_valves = None
        self.coarse_flow = None
        self.last_diagnostics = None
        self.feedback = None
        root = read_settings(settings)
        circ = root.find("Plugins/Circulation")
        self.initial_damping_factor = min(
            0.9, max(0.0, float(circ.findtext("CouplingDamping/InitialFactor", "0")))
        )
        if self.initial_damping_factor < 1e-5:
            self.initial_damping_factor = 0.0
        self.damping_decline = float(circ.findtext("CouplingDamping/DeclineFactor", "0"))
        self.postdamping_volume_mismatch = None
        self.last_coupling_residuals = None
        self.last_undamped_pressure_mmhg = None
        self.last_pressure_globalization = None
        self.last_pressure_stopping = None
        if any(
            float(circ.findtext(name, "0")) != 0 for name in ("PreloadingTime1", "PreloadingTime2")
        ):
            raise ValueError(
                "coupled startup currently supports the scenario's zero preloading times"
            )
        contact_config = root.find("Plugins/ContactHandling")
        self.contact_alpha = (
            float(contact_config.findtext("Alpha", "1e7")) if contact_config is not None else 1e7
        )
        if self.pericardial_space is not None or self.fixed_sac is not None:
            self.contact_alpha = self.contact.alpha
        self.contact_init_steps = (
            int(contact_config.findtext("Steps", "5")) if contact_config is not None else 5
        )
        self.initialize_contact = (
            contact
            and self.pericardial_space is None
            and self.fixed_sac is None
            and contact_config is not None
            and contact_config.findtext("Initialize", "true").strip().lower() == "true"
            and contact_config.find("StartTime") is None
        )
        if (
            self.initialize_contact
            and contact_config.findtext("InitType", "Exponential").strip() != "Linear"
        ):
            raise ValueError(
                "coupled startup currently implements the scenario's Linear contact ramp"
            )
        if self.contact_init_steps < 1:
            raise ValueError("contact Steps must be positive")
        self.startup_diagnostics = None
        self.startup_retries = []
        self.startup_retry_on_failure = False

    def enable_feedback(self, prepared):
        """Enable native FULL deformation/conductivity and ionic stretch feedback."""
        from cardioforger.coupling.feedback import MechanicalFeedback

        tension = Path(prepared) / "ischaemia_tension.npz"
        if tension.exists():
            # Opt-in acute-ischaemia candidate: per-element Land17 factors of this copy.
            import hashlib

            with np.load(tension) as fields:
                self.activation.apply_element_scales(
                    fields["tref_scale"],
                    fields["ca50_scale"],
                    identity=hashlib.sha256(tension.read_bytes()).hexdigest(),
                )
        self.feedback = MechanicalFeedback(self, prepared)
        return self.feedback

    def enable_passive_valves(
        self,
        prepared,
        *,
        backend="auto",
        graph_warmups=2,
        retry_policy="substep",
        trial_recovery="reference",
        gradient_backend="reference",
        forcing_sampling="held_endpoint",
        wall_search_backend="reference",
        wall_pair_capacity=16,
    ):
        """Attach optional passive structural dynamics; never add active muscle."""
        from cardioforger.valves.valve_system import PassiveValveSystem

        self.passive_valves = PassiveValveSystem(
            prepared,
            self.case,
            backend=backend,
            graph_warmups=graph_warmups,
            retry_policy=retry_policy,
            **(
                {"numerical_policy": self.numerical_policy}
                if getattr(self, "numerical_policy", None) is not None
                else {}
            ),
            **({"trial_recovery": trial_recovery} if trial_recovery != "reference" else {}),
            **({"gradient_backend": gradient_backend} if gradient_backend != "reference" else {}),
            **(
                {"forcing_sampling": forcing_sampling}
                if forcing_sampling != "held_endpoint"
                else {}
            ),
            **(
                {"wall_search_backend": wall_search_backend}
                if wall_search_backend != "reference"
                else {}
            ),
            **({"wall_pair_capacity": wall_pair_capacity} if wall_pair_capacity != 16 else {}),
        )
        return self.passive_valves

    def enable_contact_penalty(self, prepared):
        """Attach an explicit fixed material profile; preserve the baseline by default."""
        from cardioforger.mechanics.contact_penalty import ContactPenaltyProfile

        if self.contact is None:
            raise ValueError("A contact penalty profile requires the contact boundary")
        if getattr(self, "pericardial_space", None) is not None:
            raise ValueError("The sealed sac uses its prepared signed contact penalty")
        self.contact.penalty_profile = ContactPenaltyProfile(prepared, self.contact, self.case)
        self.contact.penalty_ramp_gain = self.contact.penalty_profile.gain
        return self.contact.penalty_profile

    def enable_coarse_flow(self, prepared, *, options=None, interface_recovery="reference"):
        from cardioforger.coupling.coarse_coupling import CoarseBloodFlow

        self.coarse_flow = CoarseBloodFlow(
            prepared, self, options=options, interface_recovery=interface_recovery
        )
        return self.coarse_flow

    def stretch(self, position):
        if getattr(self, "fiber_stretch_backend", "torch") == "fused":
            from cardioforger.mechanics.fiber_stretch import fused_fiber_stretch

            return fused_fiber_stretch(
                position,
                self.case.cells,
                self.case.gradient,
                self.case.basis,
                self.mechanics.basis_inverse,
            )
        deformation = torch.einsum("eai,eaj->eij", position[self.case.cells], self.case.gradient)
        local = (
            self.case.basis.transpose(1, 2)
            @ deformation
            @ self.mechanics.basis_inverse.transpose(1, 2)
        )
        return torch.linalg.vector_norm(local[:, :, 0], dim=1)

    def initial_state(self, *, prepare=True):
        mechanical = self.mechanics.initial_state(settle=False)
        activation = self.activation.initial_state()
        volumes = cavity_volumes(mechanical.position, self.case.surfaces) * 1e6
        state = CoupledState(
            mechanical,
            activation,
            self.circulation.initial_state(volumes),
            torch.zeros_like(self.circulation.initial_pressures_mmhg),
            damping_factor=self.initial_damping_factor,
        )
        pericardial_pressure = None
        if prepare:
            if getattr(self, "pericardial_space", None) is None:
                self._apply_sac_compliance(0.0)
                state = self.prepare_initial_state(state)
            else:
                state, pericardial_pressure = self._prepare_sac_start(state)
        valves = getattr(self, "passive_valves", None)
        if valves is not None:
            initial_valves = (
                valves.initialize_from_heart(state, self.circulation)
                if getattr(self, "passive_valve_initialization", "rest") == "equilibrium"
                else valves.initial_state()
            )
            state = replace(state, passive_valves=initial_valves)
        if pericardial_pressure is not None:
            flow = self.coarse_flow.initial_state(
                self, state, pericardial_pressure=pericardial_pressure
            )
            state = replace(state, coarse_flow=flow)
        return state

    def _apply_sac_compliance(self, time_s):
        law = getattr(getattr(self, "fixed_sac", None), "law", None)
        if law is not None:
            if law.set_time(time_s):
                # reusable preconditioners and recycled directions belong to the previous operator
                self.mechanics.reset_linear_accelerators()
            return
        space = getattr(self, "pericardial_space", None)
        ramp = None if space is None else space.compliance_ramp
        if ramp is not None:
            self.sac_compliance_factors = ramp.apply(
                self.case, self.contact, self.mechanics, time_s
            )

    def _prepare_sac_start(self, state):
        if self.coarse_flow is None:
            raise ValueError("A prepared sealed pericardial space requires coupled coarse flow")
        self._apply_sac_compliance(0.0)
        pressure = self.circulation.initial_pressures_mmhg.clone()
        calcium = torch.zeros_like(self.case.volume)

        def tension(position):
            return self.activation.evaluate_with_derivative(
                state.activation, 0.0, self.stretch(position), calcium
            )[1:]

        mechanical, diagnostics, pericardial_pressure = self.pericardial_space.prepare_equilibrium(
            self.mechanics,
            state.mechanics,
            getattr(self, "mechanical_dt_seconds", 0.001),
            self.circulation.pressure_pa_by_surface(pressure),
            tension,
            self.contact,
            self.acceptance_tolerances,
        )
        activation, _ = self.activation.evaluate(
            state.activation, 0.0, self.stretch(mechanical.position), calcium
        )
        self.startup_diagnostics = diagnostics[None]
        volumes = cavity_volumes(mechanical.position, self.case.surfaces) * 1e6
        return replace(
            state,
            mechanics=mechanical,
            activation=activation,
            circulation=self.circulation.initial_state(volumes),
            pressure_mmhg=pressure,
            preloading_finished=True,
        ), pericardial_pressure

    def _startup_solve(self, mechanical, tension, update_damping, history):
        """One zero-time preparation solve.

        With ``startup_retry_on_failure`` set (by the driver from the retry control of the
        steps, ``--retry-on-failure``; off otherwise), a solve that misses the
        mechanical acceptance (relative residual above the limit or J <= 0) is repeated once from
        the same input with the conservative work budget that the step retry uses (at least six
        Newton iterations); the budgets are restored and the acceptance is unchanged and applies
        to the repeat. The inexact Newton iteration ends one forcing-term reduction after its last
        step, so a solve that passes is untouched (and without the option a miss stands). Each
        repeat is recorded in ``startup_retries`` with both attempts' diagnostics and budgets."""

        def solve():
            return self.mechanics.advance(
                mechanical,
                0.001,
                {},
                tension=tension,
                boundary=self.contact,
                update_damping=update_damping,
            )

        result, diagnostics = solve()
        relative, jacobian = diagnostics.detach().cpu().tolist()  # startup only
        tolerance = getattr(self, "acceptance_tolerances", AcceptanceTolerances())
        accepted = (
            math.isfinite(relative) and relative <= tolerance.mechanical_relative and jacobian > 0
        )
        if accepted or not getattr(self, "startup_retry_on_failure", False):
            return result, diagnostics
        configured = self.solver_budgets()
        budgets = RetryController(configured, "conservative")._conservative_budgets()
        if all(budgets[key] == configured[key] for key in ("newton", "bicgstab")):
            return result, diagnostics
        self._set_solver_budgets(budgets)
        try:
            result, diagnostics = solve()
        finally:
            self._set_solver_budgets(configured)
        repeat = [float(value) for value in diagnostics.detach().cpu()]
        record = {
            "solve": len(history) + 1,
            "first_attempt": {
                "relative_residual": relative,
                "minimum_jacobian": jacobian,
                "newton": configured["newton"],
                "bicgstab": configured["bicgstab"],
            },
            "repeat": {
                "relative_residual": repeat[0],
                "minimum_jacobian": repeat[1],
                "newton": budgets["newton"],
                "bicgstab": budgets["bicgstab"],
            },
        }
        self.startup_retries.append(record)
        print(json.dumps({"startup_solve_repeated": record}, allow_nan=True), flush=True)
        return result, diagnostics

    def prepare_initial_state(self, state=None):
        """Run the upstream zero-time preparation and first simulation pass.

        For scenario IV the five-step Linear contact initialization performs
        six preparation solves with alpha fractions .4, .6, .8, 1, 1, 1.
        PrepareSimulation then resets velocity/acceleration; Run solves t=0
        once more, retaining the previous damping matrix. All chamber pressures
        are zero and neither EP nor Land kinetics nor circulation time advances.
        This reproduces the startup sequence; full coupled trajectory parity
        remains a separate validation requirement.
        """
        if state is None:
            state = self.initial_state(prepare=False)
        if getattr(self, "pericardial_space", None) is not None:
            raise ValueError("Initialize a sealed pericardial space via initial_state()")
        if state.time_s != 0 or state.preloading_finished:
            raise ValueError("startup requires an unadvanced state at time zero")
        mechanical = state.mechanics
        accepted_activation = state.activation
        calcium = torch.zeros_like(self.case.volume)
        history = []
        # The counter starts at one upstream. After reaching DACCORD there is
        # an additional unconditional final preparation solve.
        fractions = (
            [
                min((counter + 1) / self.contact_init_steps, 1.0)
                for counter in range(1, self.contact_init_steps + 1)
            ]
            + [1.0]
            if self.initialize_contact
            else [1.0]
        )
        for fraction, update_damping in [*((f, True) for f in fractions), (1.0, False)]:
            if self.contact is not None:
                self.contact.alpha = self.contact_alpha * fraction
                self.contact.update(mechanical.position)
            # Circulation marks every t=0 call as preloading phase 1's last
            # step, so the next Apply resets velocity and acceleration again.
            mechanical = replace(
                mechanical,
                velocity=torch.zeros_like(mechanical.velocity),
                acceleration=torch.zeros_like(mechanical.acceleration),
            )

            def tension(position):
                return self.activation.evaluate_with_derivative(
                    accepted_activation,
                    0.0,
                    self.stretch(position),
                    calcium,
                )[1:]

            mechanical, diagnostics = self._startup_solve(
                mechanical, tension, update_damping, history
            )
            history.append(diagnostics)
        activation, _ = self.activation.evaluate(
            accepted_activation,
            0.0,
            self.stretch(mechanical.position),
            calcium,
        )
        self.startup_diagnostics = torch.stack(history)
        # Circ's initial chamber volumes are still the loaded inflated values;
        # the published plugin resets them only after the first positive step.
        return CoupledState(
            mechanical,
            activation,
            state.circulation,
            state.pressure_mmhg,
            damping_factor=state.damping_factor,
        )

    def validate_timestep(self, dt):
        """Experimental coupling intervals retain the unchanged native EP updates."""
        native = self.electrical.dt_seconds
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Mechanical timestep must be finite and positive")
        count = round(dt / native)
        if count < 1 or abs(count * native - dt) > 1e-12:
            raise ValueError("Mechanical timestep must be an integer multiple of the EP timestep")
        if dt != 0.001 and not getattr(self, "experimental_timestep", False):
            raise ValueError("Non-1ms coupling requires explicit experimental_timestep=True")
        return dt

    def advance(self, state, dt=None):
        """GPU timestep with optional Boolean outer-pressure scheduling reads."""
        self._pressure_stopping_options()
        configured = getattr(self, "mechanical_dt_seconds", 0.001)
        dt = configured if dt is None else dt
        self.validate_timestep(dt)
        if dt != configured:
            raise ValueError("Explicit dt must match the configured mechanical_dt_seconds")
        flow = getattr(self, "coarse_flow", None)
        if flow is not None and state.coarse_flow is not None and state.preloading_finished:
            # The step's coarse-flow potential operators depend only on the accepted
            # position: build them before the EP work is queued (used once, only for
            # the same unmodified position tensor).
            with region("coarse_flow.operators_first"):
                flow.prepare_operators(state.mechanics.position)
        pipeline = getattr(self, "ep_pipeline", None)
        # This interval's EP may already have been computed beside the previous step's
        # mechanics and validated (coupling/ep_pipeline.py).
        committed = pipeline is not None and pipeline.take(self, state, dt)
        if self.feedback is not None and not committed:
            with region("feedback.update"):
                self.feedback.update(self.electrical, state.mechanics.position)
        overlap = getattr(self, "shell_overlap", None)
        if overlap is not None:
            if committed:
                return overlap.advance_heart(self, state, dt, electrical=False)
            return overlap.advance_heart(self, state, dt)
        if not committed:
            with region("ep.advance"):
                self.electrical.advance(dt)
        return self._advance_with_current_electrical(state, dt)

    def _pressure_stopping_options(self):
        options = getattr(self, "pressure_stopping", PressureStoppingOptions())
        globalization = getattr(self, "pressure_globalization", None)
        validate_pressure_stopping(
            options,
            globalization=globalization is not None and globalization.enabled,
            corrections=getattr(self, "coupling_iterations", None),
        )
        return options

    def _advance_with_current_electrical(self, state, dt):
        """Mechanical/circulatory suffix with this step's completed electrical state.

        Only a pressure-only retry may reuse this suffix. Its electrical inputs,
        timestep, tables and solve budget are unchanged, and the saved electrical
        result has already passed every public acceptance/physical check.
        """
        pipeline = getattr(self, "ep_pipeline", None)
        deferred = getattr(self, "deferred_host_work", None)
        if deferred is not None and pipeline is None:
            # Host-only output of the previous accepted step runs while the GPU still
            # works on this step's EP.
            with region("io.deferred"):
                deferred()
        stopping_options = self._pressure_stopping_options()
        self.last_pressure_stopping = None
        self.validate_timestep(dt)
        if dt != getattr(self, "mechanical_dt_seconds", 0.001):
            raise ValueError("Explicit dt must match the configured mechanical_dt_seconds")
        electrical_residual = getattr(
            self.electrical, "interval_relative_residual", self.electrical.relative_residual
        )
        with region("mapping.calcium"):
            calcium = self.mapping.interpolate(self.electrical.calcium)
        if pipeline is None:
            return self._mechanical_suffix(
                state, dt, stopping_options, electrical_residual, calcium
            )
        # Every EP(n) input of this suffix is captured; EP(n+1) now runs beside it and
        # EP(n) is restored before acceptance.
        pipeline.launch(self, state, dt)
        try:
            if deferred is not None:
                with region("io.deferred"):
                    deferred()
            result = self._mechanical_suffix(
                state, dt, stopping_options, electrical_residual, calcium
            )
        except BaseException:
            pipeline.abort(self)
            raise
        pipeline.resolve(self, result[0])
        return result

    def _mechanical_suffix(self, state, dt, stopping_options, electrical_residual, calcium):
        """Mechanics, valves and circulation of one step with fixed EP(n) inputs."""
        self._apply_sac_compliance(state.time_s + dt)
        if self.contact is not None:
            profile = getattr(self.contact, "penalty_profile", None)
            if profile is not None:
                profile.set_time(state.time_s + dt)
            with region("contact.update"):
                self.contact.update(state.mechanics.position)

        def tension(position):
            return self.activation.evaluate_with_derivative(
                state.activation,
                dt,
                self.stretch(position),
                calcium,
            )[1:]

        if getattr(self, "coarse_flow", None) is not None:
            with region("coarse_flow.advance"):
                return self.coarse_flow.advance(
                    self, state, dt, tension, electrical_residual, calcium
                )
        if getattr(self, "pericardial_space", None) is not None:
            raise ValueError("A prepared sealed pericardial space requires coupled coarse flow")

        if not state.preloading_finished:
            # Both configured preloading durations are zero, but at t=0 the
            # original branch still applies phase 1. The first positive step
            # loads initial pressures without integrating the blood-flow ODEs.
            mechanical_start = replace(
                state.mechanics,
                velocity=torch.zeros_like(state.mechanics.velocity),
                acceleration=torch.zeros_like(state.mechanics.acceleration),
            )
            pressure = self.circulation.initial_pressures_mmhg.clone()
            mechanical, diagnostics = self.mechanics.advance(
                mechanical_start,
                dt,
                self.circulation.pressure_pa_by_surface(pressure),
                tension=tension,
                boundary=self.contact,
            )
            volumes = cavity_volumes(mechanical.position, self.case.surfaces) * 1e6
            circulation = self.circulation.initial_state(volumes)
            activation, active_tension = self.activation.evaluate(
                state.activation,
                dt,
                self.stretch(mechanical.position),
                calcium,
            )
            self.last_diagnostics = torch.cat(
                (
                    diagnostics,
                    volumes.new_zeros(1),
                    electrical_residual[None],
                    active_tension.max()[None],
                )
            )
            self.postdamping_volume_mismatch = volumes.new_zeros(())
            self.last_coupling_residuals = volumes.new_zeros((0, 4))
            self.last_undamped_pressure_mmhg = pressure.clone()
            return CoupledState(
                mechanical,
                activation,
                circulation,
                pressure,
                state.time_s + dt,
                True,
                state.damping_factor,
            ), self.last_diagnostics

        # Every pressure trial restarts from the same accepted mechanics and
        # activation/calcium. Refresh only once here, never across physical steps
        # or retries; Newton still evaluates tension/tangents at every iterate.
        with region("mech.prepare_dynamics"):
            prepared_dynamics = self.mechanics.prepare_dynamics(state.mechanics, dt, tension)
        from cardioforger.coupling.pressure_trials import PressureTrialGuess

        initial_guess = PressureTrialGuess(getattr(self, "pressure_trial_warm_start", False))
        pressure_options = getattr(self, "pressure_globalization", None)
        safeguarded = pressure_options is not None and pressure_options.enabled
        fresh_compliance = self.jacobian is None
        stopping_report = (
            {
                "policy": stopping_options.metadata(),
                "trial_count": 0,
                "scheduled_corrections": 0,
                "skipped_corrections": 0,
                "decision_reads": 0,
                "fresh_compliance": fresh_compliance,
            }
            if stopping_options.enabled
            else None
        )
        self.last_pressure_stopping = stopping_report

        def trial(pressure):
            with region("pressure_trial"):
                if stopping_report is not None:
                    stopping_report["trial_count"] += 1
                mechanical, mechanical_diagnostics = self.mechanics.advance(
                    state.mechanics,
                    dt,
                    self.circulation.pressure_pa_by_surface(pressure),
                    tension=tension,
                    boundary=self.contact,
                    prepared_dynamics=prepared_dynamics,
                    **initial_guess.arguments(),
                )
                if not safeguarded:
                    initial_guess.record(mechanical)
                circulation = self.circulation.advance(state.circulation, dt, pressure)
                volumes = cavity_volumes(mechanical.position, self.case.surfaces) * 1e6
                residual = volumes - self.circulation.cavity_volumes(circulation)
                return mechanical, circulation, residual, mechanical_diagnostics

        pressure = state.pressure_mmhg.clone()
        mechanical, circulation, residual, diagnostics = trial(pressure)
        if safeguarded:
            initial_guess.record(mechanical)
            selected_traces = _MechanicalTrialTraces(self.mechanics)
        residual_history = [residual]
        jacobian = self.jacobian
        if jacobian is None:
            # Four real mechanical perturbations establish chamber compliance.
            columns = []
            for i in range(4):
                perturbation = torch.zeros_like(pressure)
                perturbation[i] = 1.0
                columns.append(trial(pressure + perturbation)[2] - residual)
            jacobian = torch.stack(columns, dim=1)
        if safeguarded:
            from cardioforger.coupling.pressure_globalization import (
                safeguarded_pressure_solve,
            )

            candidate_traces = []

            def guarded_trial(proposal):
                result = trial(proposal)
                candidate_traces.append(_MechanicalTrialTraces(self.mechanics))
                return result

            tolerance = getattr(self, "acceptance_tolerances", AcceptanceTolerances())
            solution = safeguarded_pressure_solve(
                guarded_trial,
                pressure,
                (mechanical, circulation, residual, diagnostics),
                jacobian,
                self.coupling_iterations,
                options=pressure_options,
                mechanical_tolerance=tolerance.mechanical_relative,
                volume_tolerance_ml=(
                    numerical_value(self, "coupling", "interface_volume_acceptance_fraction", 0.1)
                    * tolerance.cavity_volume_ml
                ),
                remember=initial_guess.record,
            )
            # The controller commits only a strict residual-norm decrease and
            # copies the previous residual on rejection/freeze. Its retained
            # history therefore selects traces without host flags or coordinate
            # comparisons, even when distinct trials end at identical positions.
            for index, traces in enumerate(candidate_traces):
                accepted = (
                    solution.residual_history[index + 1].abs().max()
                    < solution.residual_history[index].abs().max()
                )
                selected_traces.select(accepted, traces)
            selected_traces.restore(self.mechanics)
            pressure = solution.pressure
            mechanical, circulation = solution.mechanical, solution.circulation
            residual, diagnostics = solution.residual, solution.mechanical_diagnostics
            jacobian = solution.jacobian
            self.last_pressure_globalization = solution.diagnostics
            self.last_coupling_residuals = solution.residual_history
        else:
            for iteration in range(self.coupling_iterations):
                if stopping_options.enabled and (not fresh_compliance or iteration > 0):
                    from cardioforger.coupling.pressure_stopping import (
                        read_decision,
                        trial_converged,
                    )

                    # Finite-element fields and the whole predicate stay on CUDA.
                    # One Boolean schedules this outer trial; inner solvers do not poll.
                    tolerance = getattr(self, "acceptance_tolerances", AcceptanceTolerances())
                    volumes = residual + self.circulation.cavity_volumes(circulation)
                    flag = trial_converged(
                        pressure,
                        mechanical,
                        circulation,
                        volumes,
                        residual,
                        diagnostics,
                        tolerance,
                        pressure_jacobian=jacobian,
                    )
                    stopping_report["decision_reads"] += 1
                    if read_decision(flag):
                        stopping_report["skipped_corrections"] = (
                            self.coupling_iterations - iteration
                        )
                        break
                # A fresh compliance build leaves traces from its perturbation
                # trials. Always perform one nominal retrial before early exit.
                step = torch.linalg.solve_ex(jacobian, -residual, check_errors=False).result
                # At convergence, freeze rather than divide by a vanishing secant.
                active = residual.abs().max() > 1e-8
                step = torch.where(active, step, 0.0)
                next_pressure = pressure + step
                mechanical, circulation, next_residual, diagnostics = trial(next_pressure)
                difference = next_residual - residual - jacobian @ step
                denominator = step.square().sum()
                correction = difference[:, None] * step[None] / denominator.clamp_min(1e-30)
                jacobian = jacobian + torch.where(denominator > 1e-24, correction, 0.0)
                pressure, residual = next_pressure, next_residual
                residual_history.append(residual)
                if stopping_report is not None:
                    stopping_report["scheduled_corrections"] += 1
            self.last_pressure_globalization = None
            self.last_coupling_residuals = torch.stack(residual_history)
        self.last_undamped_pressure_mmhg = pressure.clone()
        converged_residual = residual
        damping_factor = state.damping_factor
        if damping_factor >= 1e-5:
            # Preserve the published CBCirculation numerical coupling protocol:
            # after convergence, solve once at an under-relaxed pressure and
            # accept that state without another volume convergence test. This
            # deliberately introduces a separately reported volume mismatch.
            pressure = damping_factor * state.pressure_mmhg + (1 - damping_factor) * pressure
            mechanical, circulation, residual, diagnostics = trial(pressure)
            damping_factor *= self.damping_decline
            if damping_factor < 1e-5:
                damping_factor = 0.0
        else:
            damping_factor = 0.0
        self.postdamping_volume_mismatch = residual.abs().max()
        activation, active_tension = self.activation.evaluate(
            state.activation, dt, self.stretch(mechanical.position), calcium
        )
        self.jacobian = jacobian
        self.last_pressure_trial_warm_start_count = initial_guess.used
        self.last_diagnostics = torch.cat(
            (
                diagnostics,
                converged_residual.abs().max()[None],
                electrical_residual[None],
                active_tension.max()[None],
            )
        )
        return CoupledState(
            mechanical, activation, circulation, pressure, state.time_s + dt, True, damping_factor
        ), self.last_diagnostics

    def solver_budgets(self):
        budgets = {
            "newton": getattr(self.mechanics, "newton_iterations", 4),
            "bicgstab": getattr(self.mechanics, "linear_iterations", 240),
            "electrical_pcg": getattr(self.electrical, "cg_iterations", 32),
            "pressure_coupling": self.coupling_iterations,
            "cuda_graphs": getattr(self.mechanics, "use_cuda_graph", False),
            "linear_solve_options": asdict(
                getattr(self.mechanics, "linear_solve_options", LinearSolveOptions())
            ),
        }
        if getattr(self, "retry_policy", "conservative") != "conservative":
            budgets["retry_policy"] = self.retry_policy
        if getattr(self, "pressure_trial_warm_start", False):
            budgets["pressure_trial_warm_start"] = True
        if getattr(self, "fiber_stretch_backend", "torch") != "torch":
            budgets["fiber_stretch_backend"] = self.fiber_stretch_backend
        pressure_options = getattr(self, "pressure_globalization", None)
        if pressure_options is not None and pressure_options.enabled:
            budgets["pressure_globalization"] = asdict(pressure_options)
        stopping_options = getattr(self, "pressure_stopping", PressureStoppingOptions())
        if stopping_options.enabled:
            budgets["pressure_stopping"] = stopping_options.metadata()
        newton_options = getattr(self.mechanics, "newton_solve_options", None)
        if newton_options is not None and newton_options != NewtonSolveOptions():
            budgets["newton_solve_options"] = asdict(newton_options)
        electrical_solver = getattr(self.electrical, "diffusion_solver", "fixed")
        if electrical_solver != "fixed":
            budgets["electrical_solver"] = electrical_solver
        conduction = getattr(self.electrical, "conduction", None)
        purkinje_solver = getattr(conduction, "diffusion_solver", "fixed")
        if purkinje_solver != "fixed":
            budgets["purkinje_solver"] = purkinje_solver
        pod = getattr(self.mechanics, "pod_predictor", None)
        if pod is not None:
            budgets["pod_predictor"] = pod.metadata
        return budgets

    def _set_solver_budgets(self, budgets):
        self.mechanics.newton_iterations = budgets["newton"]
        self.mechanics.linear_iterations = budgets["bicgstab"]
        self.electrical.cg_iterations = budgets["electrical_pcg"]
        self.coupling_iterations = budgets["pressure_coupling"]

    def _step_snapshot(self):
        snapshot = _StepSnapshot(getattr(self.mechanics, "reset_linear_accelerators", None))
        pressure_options = getattr(self, "pressure_globalization", None)
        if pressure_options is not None and pressure_options.enabled:
            snapshot.capture(self.mechanics, _MechanicalTrialTraces.names)
        snapshot.capture(
            self,
            (
                "jacobian",
                "last_diagnostics",
                "postdamping_volume_mismatch",
                "last_coupling_residuals",
                "last_undamped_pressure_mmhg",
                "last_pressure_globalization",
                "last_pressure_stopping",
                "last_pressure_trial_warm_start_count",
            ),
        )
        self._capture_electrical(snapshot)
        if getattr(self, "coarse_flow", None) is not None:
            snapshot.capture(
                self.coarse_flow,
                ("jacobian", "last_report", "_right_accepted_area", "_relaxed_area"),
            )
            override = getattr(self.coarse_flow, "area_override", None)
            if getattr(override, "accepted_support_motion", False):
                saved = override.capture_trial_state()
                snapshot.callbacks.append(lambda: override.restore_trial_state(saved))
        if self.contact is not None:
            snapshot.capture(
                self.contact,
                (
                    "matches",
                    "pair_master",
                    "pair_slave",
                    "pair_shape",
                    "pair_active",
                    "pair_indices",
                    "alpha",
                    "scaling",
                    "penalty_ramp_gain",
                ),
            )
        return snapshot

    def _electrical_snapshot(self):
        snapshot = _StepSnapshot()
        self._capture_electrical(snapshot)
        return snapshot

    def _capture_electrical(self, snapshot, *, operators=True):
        """Full rollback, or EP-only state when fixed operators cannot change."""
        ep = self.electrical
        snapshot.capture(
            ep,
            (
                "voltage",
                "stretch",
                "stimulation",
                "steps",
                "requested_steps",
                "time_seconds",
                "relative_residual",
                "interval_relative_residual",
                "last_diffusion_iterations_device",
                "_calcium",
                "_troponin",
            )
            + (("mass_values", "inverse_diagonal") if operators else ()),
        )
        for _, population in getattr(ep, "populations", ()):
            snapshot.capture(population, ("state", "voltage", "output", "stimulation", "stretch"))
        conduction = getattr(ep, "conduction", None)
        if conduction is not None:
            snapshot.capture(
                conduction, ("voltage", "stimulation", "last_activation_s", "relative_residual")
            )
            snapshot.capture(
                conduction.population, ("state", "voltage", "output", "stimulation", "stretch")
            )
            av_node = getattr(conduction, "av_node", None)
            if av_node is not None:
                snapshot.capture(av_node, ("state",))
        # FULL feedback updates these in place before the native electrical steps.
        if not operators:
            return
        invalidate = getattr(ep, "mark_operators_changed", None)
        if invalidate is not None:
            # Rollback writes raw CSR buffers after the attribute copies. Never
            # rewind a generation: invalidate converted execution values last.
            snapshot.callbacks.append(invalidate)
        for name in ("left", "right"):
            operator = getattr(ep, name, None)
            if operator is not None:
                snapshot.buffer(torch.from_dlpack(operator.data))
        if self.feedback is not None:
            snapshot.capture(
                self.feedback.assembler,
                (
                    "mass",
                    "stiffness",
                    "reference_invalid_elements",
                    "invalid_elements",
                    "_mass_initialized",
                ),
            )

    def step(self, state, dt=None, *, retry_on_failure=False):
        """Accept one step with optional bounded, transactional retries.

        With ``retry_on_failure`` a step that is rejected after its normal attempts (an interface
        convergence failure that exhausted or cannot use the work-budget ladder, or an acceptance
        check that rejected the last attempt) is taken once more from the unchanged accepted state
        as two half steps (``_step_in_halves``). The next step has the configured size again.
        Hard stops are not retried; a failed half step ends the run with the rejection. An ECG
        recording step (``half_step_retry_excluded``) is never split: it records one attempt.
        """
        dt = getattr(self, "mechanical_dt_seconds", 0.001) if dt is None else dt
        if (
            not retry_on_failure
            or getattr(self, "_half_step_active", False)
            or getattr(self, "half_step_retry_excluded", False)
        ):
            return self._step_attempts(state, dt, retry_on_failure=retry_on_failure)
        self.last_step_half_step = None
        try:
            return self._step_attempts(state, dt, retry_on_failure=True)
        except InterfaceConvergenceError as error:
            if not error.retryable:  # invalid trial, non-finite or inverted: never retried
                raise
            return self._step_in_halves(state, dt, error)
        except _StepRejected as error:
            return self._step_in_halves(state, dt, error)

    def half_step_report(self):
        """Every use of the half-step retry in this process: counts and the events themselves."""
        events = list(getattr(self, "half_step_events", ()))
        return {
            "rule": "rejected step retried once as two half steps",
            "retried_steps": sum(event["outcome"] == "accepted" for event in events),
            "failed": sum(event["outcome"] != "accepted" for event in events),
            "events": events,
        }

    def _step_in_halves(self, state, dt, error):
        """Two steps of dt/2 from the accepted state, each with the ordinary attempts and the
        unchanged acceptance. ``_step_attempts`` has restored the accepted state; a snapshot taken
        here restores it again if the second half step fails after the first was accepted."""
        interface = isinstance(error, InterfaceConvergenceError)
        if round(dt / self.electrical.dt_seconds) % 2:  # not an even number of native EP steps
            raise error if interface else RuntimeError(str(error)) from error
        half = dt / 2
        failed = {name: list(getattr(self, name)) for name in _ATTEMPT_RECORDS}
        failed_retries = self.last_step_retry_count
        event = {
            "time_s": float(state.time_s),
            "dt_s": float(dt),
            "reason": "interface_failure" if interface else "acceptance_rejected",
            "trigger": str(error)[:600],
            "full_size_attempts": len(failed["last_step_attempt_diagnostics"]),
            "full_size_attempt_diagnostics": [
                [float(v) for v in values] for values in failed["last_step_attempt_diagnostics"]
            ],
            "substeps": [],
        }
        snapshot = self._step_snapshot()
        started = time.perf_counter()
        configured = (
            getattr(self, "mechanical_dt_seconds", 0.001),
            getattr(self, "experimental_timestep", False),
        )
        collected = {name: list(failed[name]) for name in _ATTEMPT_RECORDS}
        retries = failed_retries
        self._half_step_active = True
        self._reset_dt_dependent_caches()
        try:
            self.mechanical_dt_seconds, self.experimental_timestep = half, True
            current = state
            for index in (1, 2):
                begun = time.perf_counter()
                try:
                    current = self._step_attempts(current, half, retry_on_failure=True)
                except (InterfaceConvergenceError, _StepRejected) as failure:
                    snapshot.restore()
                    event["outcome"] = f"failed_at_half_step_{index}"
                    event["half_step_error"] = str(failure)[:600]
                    event["wall_seconds"] = time.perf_counter() - started
                    self.half_step_events = [*getattr(self, "half_step_events", ()), event]
                    detail = (
                        f" Half-step retry (two steps of {half} s) failed at half step {index}: "
                        f"{failure}"
                    )
                    if interface:
                        raise InterfaceConvergenceError(
                            str(error) + detail,
                            diagnostics=error.diagnostics,
                            trial_valid=error.trial_valid,
                        ) from failure
                    raise RuntimeError(str(error) + detail) from failure
                except BaseException:
                    snapshot.restore()
                    raise
                for name in _ATTEMPT_RECORDS:
                    collected[name].extend(getattr(self, name))
                retries += self.last_step_retry_count
                event["substeps"].append(
                    {
                        "attempts": len(self.last_step_attempt_diagnostics),
                        "retries": self.last_step_retry_count,
                        "wall_seconds": time.perf_counter() - begun,
                    }
                )
        finally:
            self.mechanical_dt_seconds, self.experimental_timestep = configured
            self._half_step_active = False
        self._reset_dt_dependent_caches()  # a failed retry leaves the restored accepted caches
        event["outcome"] = "accepted"
        event["wall_seconds"] = time.perf_counter() - started
        self.half_step_events = [*getattr(self, "half_step_events", ()), event]
        self.last_step_half_step = event
        for name in _ATTEMPT_RECORDS:
            setattr(self, name, collected[name])
        self.last_step_retry_count = retries
        return replace(current, time_s=state.time_s + dt)

    def _reset_dt_dependent_caches(self):
        """The persistent interface Jacobian and linear accelerators belong to one step size."""
        self.jacobian = None
        flow = getattr(self, "coarse_flow", None)
        if flow is not None:
            flow.jacobian = None
        reset = getattr(self.mechanics, "reset_linear_accelerators", None)
        if reset is not None:
            reset()

    def _step_attempts(self, state, dt, *, retry_on_failure=False):
        """One step with up to three attempts (work-budget ladder); the rejection is final here."""
        self._pressure_stopping_options()
        from cardioforger.coupling.feedback_health import (
            FEEDBACK_LABELS,
            current_invalid_deformation_cells,
            feedback_admissibility_counts,
            validate_feedback_layout,
        )
        from cardioforger.electrical.ionic_health import (
            ADMISSIBILITY_LABELS,
            admissibility_counts,
            validate_ionic_layout,
        )

        validate_ionic_layout(self.electrical)
        feedback = getattr(self, "feedback", None)
        validate_feedback_layout(feedback, state.activation.values)
        invalid_policy = getattr(self, "invalid_deformation_policy", STRICT_INVALID_DEFORMATION)
        configured = self.solver_budgets()
        tolerances = getattr(self, "acceptance_tolerances", AcceptanceTolerances())
        retries = RetryController(configured, getattr(self, "retry_policy", "conservative"))
        valves = getattr(self, "passive_valves", None)
        native_shells = getattr(getattr(self, "coarse_flow", None), "area_override", None)
        contact_profile = getattr(getattr(self, "contact", None), "penalty_profile", None)
        with region("heart.snapshot"):
            snapshot = (
                self._step_snapshot()
                if retry_on_failure
                or feedback is not None
                or valves is not None
                or contact_profile
                or getattr(native_shells, "accepted_support_motion", False)
                else None
            )
        self.last_step_retry_count = 0
        self.last_step_attempt_diagnostics = []
        self.last_step_attempt_feedback_counts = []
        self.last_step_attempt_pressure_globalization = []
        self.last_step_attempt_solver_budgets = []
        self.last_step_attempt_strategies = []
        self.last_step_attempt_pressure_stopping = []
        self.last_step_interface_failures = []
        self.last_step_retry_rebuilt_compliance = False
        feedback_failed = False
        strategy = "configured"
        reuse_electrical = False
        try:
            for attempt in range(3 if retry_on_failure else 1):
                self.last_step_retry_count = attempt
                self.last_step_invalid_deformation_cells = None
                self.last_step_invalid_deformation_stop = None
                self.last_step_voltage_range_failure = None
                self.last_step_solver_budgets = self.solver_budgets()
                self.last_step_attempt_solver_budgets.append(self.last_step_solver_budgets)
                self.last_step_attempt_strategies.append(strategy)
                try:
                    with region("heart.attempt"):
                        if reuse_electrical:
                            result, diagnostics = self._advance_with_current_electrical(state, dt)
                        else:
                            result, diagnostics = self.advance(state, dt)
                except InterfaceConvergenceError as error:
                    self.last_step_attempt_diagnostics.append(list(error.diagnostics))
                    self.last_step_attempt_pressure_stopping.append(None)
                    self.last_step_attempt_pressure_globalization.append(None)
                    self.last_step_attempt_feedback_counts.append(None)
                    self.last_step_interface_failures.append(
                        {
                            "attempt": attempt,
                            "error": str(error),
                            "diagnostics": list(error.diagnostics),
                            "trial_valid": error.trial_valid,
                            "retryable": error.retryable,
                        }
                    )
                    if snapshot is not None:
                        snapshot.restore()
                    if not retry_on_failure or not error.retryable:
                        raise
                    next_retry = retries.next_interface_budgets()
                    if next_retry is None:
                        raise
                    strategy, budgets = next_retry
                    self._set_solver_budgets(budgets)
                    reuse_electrical = False
                    continue
                except Exception:
                    if snapshot is not None:
                        snapshot.restore()
                    raise
                self.last_step_attempt_pressure_stopping.append(
                    getattr(self, "last_pressure_stopping", None)
                )
                # Deliberate synchronization at acceptance, never inside solver iterations.
                with region("heart.acceptance"):
                    physical = admissibility_counts(self.electrical, result.activation)
                    feedback_counts = feedback_admissibility_counts(
                        feedback, result.activation.values, require_current=True
                    )
                    combined = torch.cat(
                        (
                            diagnostics,
                            physical.to(diagnostics.dtype),
                            feedback_counts.to(diagnostics.dtype),
                        )
                    )
                    pressure_diagnostics = getattr(self, "last_pressure_globalization", None)
                    if pressure_diagnostics is not None:
                        combined = torch.cat((combined, pressure_diagnostics.to(diagnostics.dtype)))
                    reported = combined.detach().cpu().tolist()
                physical_end = 5 + len(ADMISSIBILITY_LABELS)
                values, physical_values = reported[:5], reported[5:physical_end]
                feedback_end = physical_end + len(FEEDBACK_LABELS)
                feedback_values = reported[physical_end:feedback_end]
                self.last_step_attempt_pressure_globalization.append(
                    dict(
                        zip(
                            PRESSURE_GLOBALIZATION_LABELS,
                            (
                                value if math.isfinite(value) else None
                                for value in reported[feedback_end:]
                            ),
                            strict=True,
                        )
                    )
                    if pressure_diagnostics is not None
                    else None
                )
                pressure_report = self.last_step_attempt_pressure_globalization[-1]
                if pressure_report is not None:
                    pressure_report["fresh_compliance"] = self.last_step_retry_rebuilt_compliance
                self.last_step_feedback_counts = dict(
                    zip(FEEDBACK_LABELS, map(int, feedback_values), strict=True)
                )
                self.last_step_attempt_feedback_counts.append(self.last_step_feedback_counts)
                feedback_failed = invalid_policy.rejects(self.last_step_feedback_counts)
                invalid_count = self.last_step_feedback_counts[INVALID_DEFORMATION_LABEL]
                if invalid_policy.logging and invalid_count:
                    # The only device copy of this policy, on steps that need one. The flags
                    # go back to the accepted values on restore, so read them before that.
                    self.last_step_invalid_deformation_cells = current_invalid_deformation_cells(
                        feedback
                    )
                    if invalid_policy.over_limit(invalid_count):
                        self.last_step_invalid_deformation_stop = {
                            "time_s": float(state.time_s),
                            "count": invalid_count,
                            "limit": invalid_policy.limit,
                            "cells": self.last_step_invalid_deformation_cells,
                        }
                self.last_step_physical_counts = dict(
                    zip(ADMISSIBILITY_LABELS, map(int, physical_values), strict=True)
                )
                if self.last_step_physical_counts["voltage_nonfinite_count"]:
                    # Failure path only; read before the restore below.
                    self.last_step_voltage_range_failure = _voltage_range_failure(
                        self.electrical, float(state.time_s)
                    )
                self.last_step_attempt_diagnostics.append(values)
                mechanical, jacobian, volume, electrical, _ = values
                if (
                    all(math.isfinite(value) for value in values)
                    and mechanical <= tolerances.mechanical_relative
                    and jacobian > 0
                    and volume <= tolerances.cavity_volume_ml
                    and electrical <= tolerances.electrical_relative
                    and all(value == 0 for value in physical_values)
                    and not feedback_failed
                ):
                    if valves is not None and getattr(self, "coarse_flow", None) is None:
                        with region("valves.reduced"):
                            result = replace(
                                result,
                                passive_valves=valves.advance(
                                    state.passive_valves,
                                    result,
                                    self.circulation,
                                    dt,
                                    **(
                                        {"previous_mechanics": state.mechanics}
                                        if getattr(valves, "forcing_sampling", "held_endpoint")
                                        == "midpoint"
                                        else {}
                                    ),
                                ),
                            )
                    flow = getattr(self, "coarse_flow", None)
                    override = getattr(flow, "area_override", None)
                    if getattr(override, "accepted_support_motion", False):
                        # Native shells use the actual accepted wall endpoints.
                        # A_n drove this heart interval; A_n+1 drives the next.
                        world_orders = getattr(override, "pressure_order", None)
                        if world_orders is not None:
                            if world_orders != ("mitral", "tricuspid", "aortic", "pulmonary") or (
                                getattr(override, "area_order", None)
                                != ("aortic", "mitral", "tricuspid", "pulmonary")
                            ):
                                raise ValueError("Explicit WORLD four-valve orders differ")
                            pressure = (
                                flow.last_report["leaflet_pressure_pa_mv_tv_av_pv"].detach().clone()
                            )
                            if pressure.shape != (4,) or not bool(torch.isfinite(pressure).all()):
                                raise ValueError("WORLD current pressure needs four finite values")
                            with region("valves.shell"):
                                accepted_areas = override.finish_step(
                                    result.mechanics.position, current_pressure_pa=pressure
                                )
                            if accepted_areas.shape != (4,) or not bool(
                                torch.isfinite(accepted_areas).all() & (accepted_areas >= 0).all()
                            ):
                                raise ValueError(
                                    "WORLD aperture needs four finite nonnegative values"
                                )
                            area_key = "accepted_shell_area_m2_av_mv_tv_pv"
                            if "world_shell_hydraulic_areas" in flow.last_report:
                                flow.last_report["world_shell_hydraulic_areas"] = {
                                    **flow.last_report["world_shell_hydraulic_areas"],
                                    "raw_endpoint_m2_av_mv_tv_pv": accepted_areas.detach().clone(),
                                    "raw_endpoint_time_s": float(result.time_s),
                                }
                        else:
                            with region("valves.shell"):
                                accepted_areas = override.finish_step(result.mechanics.position)
                            override.accepted_pressure = (
                                flow.last_report["leaflet_pressure_pa_mv_tv_av"].detach().clone()
                            )
                            area_key = "accepted_shell_area_m2_av_mv"
                        flow.last_report = {
                            **flow.last_report,
                            area_key: accepted_areas.detach().clone(),
                            "shell_hydraulic_area_time_s": float(state.time_s),
                            "shell_geometry_time_s": float(result.time_s),
                            "shell_support_motion": (
                                "accepted-heart-endpoints; one-interval area lag"
                            ),
                        }
                    return result
                next_retry, electrical_cache = None, None
                rebuild_requested = False
                if retry_on_failure:
                    pressure_options = getattr(self, "pressure_globalization", None)
                    rebuild_requested = bool(
                        pressure_options is not None
                        and pressure_options.enabled
                        and pressure_report is not None
                        and pressure_report["rebuild_requested"]
                    )
                    next_retry = retries.next_budgets(
                        values,
                        tolerances,
                        physical_ok=all(value == 0 for value in physical_values),
                        feedback_ok=not feedback_failed,
                        rebuild_requested=rebuild_requested,
                    )
                    if (
                        retries.policy == "pressure_first_reuse"
                        and next_retry is not None
                        and next_retry[0] == "pressure_only"
                        and next_retry[1]["electrical_pcg"]
                        == self.last_step_solver_budgets["electrical_pcg"]
                    ):
                        # The suffix never mutates electrical/feedback state.
                        # Clone BEFORE restoring the failed mechanical attempt;
                        # keep the cache local so no later step can reuse it.
                        electrical_cache = self._electrical_snapshot()
                if snapshot is not None:
                    snapshot.restore()
                if retry_on_failure:
                    if next_retry is None:
                        break
                    if rebuild_requested:
                        # Restore first, then replace only the tentative compliance.
                        # A failed final attempt still restores the original snapshot.
                        self.jacobian = None
                        self.last_step_retry_rebuilt_compliance = True
                    strategy, budgets = next_retry
                    self._set_solver_budgets(budgets)
                    reuse_electrical = electrical_cache is not None
                    if reuse_electrical:
                        electrical_cache.restore()
                        strategy = "pressure_only_reuse"
            restored = (
                "Internal histories restored."
                if snapshot is not None
                else ("Restore the last accepted checkpoint before retry.")
            )
            stop = self.last_step_invalid_deformation_stop
            range_failure = getattr(self, "last_step_voltage_range_failure", None)
            if range_failure is not None and snapshot is not None:
                range_failure = _with_prestep_cable_voltage(self.electrical, range_failure)
            hard_stop = stop is not None or range_failure is not None
            raise (RuntimeError if hard_stop else _StepRejected)(
                f"Coupled step rejected: [mechanical, minJ, volume_ml, electrical, "
                f"max_tension_pa]={values}; physical_counts="
                f"{self.last_step_physical_counts}; feedback_counts="
                f"{self.last_step_feedback_counts}. {restored}"
                + (
                    ""
                    if stop is None
                    else f" Hard stop: {stop['count']} invalid electrical cells at once at "
                    f"t={stop['time_s']:.6f} s, over the limit of {stop['limit']}."
                )
                + (
                    ""
                    if range_failure is None
                    else " "
                    + (range_failure if isinstance(range_failure, str) else range_failure[0])
                )
            )
        except Exception:
            # Cache allocation and acceptance/reporting can fail outside advance.
            # Keep the same authoritative rollback for those failures too.
            if snapshot is not None:
                snapshot.restore()
            raise
        finally:
            if retry_on_failure:
                self._set_solver_budgets(configured)
