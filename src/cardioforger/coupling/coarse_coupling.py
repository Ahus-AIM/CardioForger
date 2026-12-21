"""Coupled bulk potential flow, actual leaflet dynamics and chamber mechanics."""

import math
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch

from cardioforger.core.numerical_policy import numerical_value
from cardioforger.coupling import circ_fused
from cardioforger.coupling.aortic_lumen import WALL, AorticLumen
from cardioforger.coupling.aortic_wave import AorticWave
from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.coupling.coupled_acceptance import InterfaceConvergenceError
from cardioforger.coupling.interface_graph import (
    StepGraphs,
    device_constant,
    host_list,
)
from cardioforger.diagnostics.gpu_profile import region
from cardioforger.flow.coarse_flow import (
    CombinedFlowContact,
    FluidAddedMassBoundary,
    PotentialChamber,
)
from cardioforger.flow.coarse_flow_geometry import (
    PULMONARY_VENOUS_CAPS,
    load_coarse_flow_geometry,
)
from cardioforger.mechanics.boundary import cavity_volumes
from cardioforger.valves.coarse_valve_hydraulics import (
    CoarseValveHydraulicOptions,
    CoarseValveHydraulics,
    projected_valve_aperture,
)
from cardioforger.valves.valve_system import VALVE_NAMES

WORLD_AREA_POLICY = {
    "policy": "world-raw-to-inherited-shell-hydraulics-v1",
    "raw_order": ["aortic", "mitral", "tricuspid", "pulmonary"],
    "floor_m2": 0.3e-6,
    "left": "existing shell ceiling; reduced gain/leak bypassed",
    "right": "existing prepared disk cap then Borda once",
}


def _world_area_boundary(override, raw, *, coupling, right):
    """Map explicit WORLD raw geometry at the existing hydraulic boundary only."""
    policy = getattr(override, "identity", {}).get("hydraulic_area_boundary")
    if policy is None:
        return None, raw
    if policy != WORLD_AREA_POLICY or coupling != "lagged" or not right:
        raise ValueError("WORLD hydraulic boundary requires its declared lagged four-area policy")
    if (
        not isinstance(raw, torch.Tensor)
        or raw.shape != (4,)
        or not bool(torch.isfinite(raw).all() & (raw >= 0).all())
    ):
        raise ValueError("WORLD raw areas must be four finite nonnegative values")
    return raw.detach().clone(), raw.clamp_min(WORLD_AREA_POLICY["floor_m2"])


def _world_area_report(raw, floored, report, *, time_s, dt):
    """Keep geometric inputs distinct from the actual hydraulic maps."""
    return {
        "policy": WORLD_AREA_POLICY.copy(),
        "interval_start_s": float(time_s),
        "interval_end_s": float(time_s + dt),
        "raw_input_m2_av_mv_tv_pv": raw.detach().clone(),
        "floored_input_m2_av_mv_tv_pv": floored.detach().clone(),
        "used_left_throat_m2_av_mv": report["effective_area_m2_av_mv"].detach().clone(),
        "used_right_orifice_m2_tv_pv": report["right_valve_shells"]["orifice_area_m2_tv_pv"]
        .detach()
        .clone(),
        "used_right_borda_m2_tv_pv": report["right_valve_shells"]["borda_effective_area_m2_tv_pv"]
        .detach()
        .clone(),
    }


@dataclass(frozen=True)
class CoarseFlowOptions:
    degree: int = 3
    density_kg_m3: float = 1059.9099
    aortic_area_gain: float = 32.0
    mitral_area_gain: float = 128.0
    throat_length_m: float = 0.02
    iterations: int = 10
    relative_pressure_similarity_target: float = 0.15
    tricuspid_hydraulics: str = "native"
    tricuspid_area_gain: float = 1.0
    # "shell" drives TV and PV momentum from the lagged right shell orifices
    # (coupling.right_shell_hydraulics), capped by the prepared orifice-disk areas.
    right_valve_hydraulics: str = "native"
    right_valve_area_ceilings_m2: tuple | None = None
    aortic_lumen_calibration: tuple[float, float] | None = None
    # Prepared segment geometry (ct_mesh.aortic_wave): the wave lumen instead of the uniform one.
    aortic_wave_geometry: str | None = None

    def __post_init__(self):
        if self.right_valve_hydraulics not in ("native", "shell"):
            raise ValueError("Right valve hydraulics must be native or shell")
        if (self.right_valve_hydraulics == "shell") != (
            self.right_valve_area_ceilings_m2 is not None
        ):
            raise ValueError("Shell right-valve hydraulics require (and only they take) ceilings")
        if self.right_valve_hydraulics == "shell" and self.tricuspid_hydraulics != "native":
            raise ValueError("Shell right valves replace the structural tricuspid hydraulics")
        if self.degree not in (1, 2, 3) or self.iterations < 1:
            raise ValueError("Positive interface iterations and degree 1, 2 or 3 are required")
        if self.tricuspid_hydraulics not in ("native", "structural_area"):
            raise ValueError("Tricuspid hydraulics must be native or structural_area")
        if self.tricuspid_hydraulics == "native" and self.tricuspid_area_gain != 1.0:
            raise ValueError("Tricuspid area gain requires structural_area hydraulics")
        values = (
            self.tricuspid_area_gain,
            self.density_kg_m3,
            self.aortic_area_gain,
            self.mitral_area_gain,
            self.throat_length_m,
            self.relative_pressure_similarity_target,
        )
        if any(not np.isfinite(value) or value <= 0 for value in values):
            raise ValueError("Coarse fluid options must be finite and positive")


@dataclass(frozen=True)
class CoarseCouplingAcceleration:
    """Execution policy for the coarse interface solve; physics and checks unchanged.

    ``trial_warm_start`` starts each pressure trial's Newton iteration from the previous trial's
    converged position instead of the Newmark predictor. ``joint_newton`` runs a bordered (joint)
    displacement/pressure-flow predictor before the first trial: every iteration is one mechanical
    Newton correction at the current unknowns followed by an interface update through the cached
    interface Jacobian, which approximates the Schur complement of the bordered system. Its unknowns
    and displacement only seed the unchanged Broyden search; every accepted candidate is still a
    complete trial with the original tolerances, valve solve and checks. ``allow_converged_seed``
    permits the original tenfold-stricter nonlinear convergence guard at the first assembled seeded
    iterate; an unconverged seed still follows the original Newton solve.
    """

    joint_newton: bool = False
    joint_iterations: int = 16
    joint_linear_tolerance: float = 1e-4
    joint_mechanical_relative: float = 1e-5
    joint_interface_fraction: float = 0.5
    joint_secant_relative: float = 1e-4
    trial_warm_start: bool = False
    allow_converged_seed: bool = False

    def __post_init__(self):
        if not isinstance(self.allow_converged_seed, bool):
            raise ValueError("allow_converged_seed must be Boolean")
        if not 1 <= self.joint_iterations <= 50:
            raise ValueError("Joint predictor iterations must be between 1 and 50")
        for value in (
            self.joint_linear_tolerance,
            self.joint_mechanical_relative,
            self.joint_interface_fraction,
            self.joint_secant_relative,
        ):
            if not np.isfinite(value) or not 0 < value <= 1:
                raise ValueError("Joint predictor tolerances must be in (0, 1]")


# Further Newton passes (each with the mechanics' own iteration budget) that an interface trial may
# spend when its inner mechanics solve ends above the acceptance tolerance. Measured on the
# unconverged root-wall patch of heart 748 (4 iterations: 1e-3; 12: 1.2e-7; 16: 3e-11) so four
# further passes, 20 iterations in all, reach it with margin. A trial that still ends above the
# tolerance is never adopted by the interface search.
INNER_REFINEMENT_PASSES = 4


def _refine_inner_solve(advance_from, mechanical, diagnostic, tolerance, *, exited_converged=False):
    """Continue an inner mechanics solve that ended above ``tolerance``.

    ``advance_from(position)`` runs one further bounded Newton pass of the unchanged mechanics
    from ``position``. A solve at or below the tolerance (or not finite) is returned as it is,
    with no pass; otherwise at most ``INNER_REFINEMENT_PASSES`` passes follow. Returns the
    state, its diagnostic, the passes used and the final relative residual (a pass that returns a
    non-finite residual is discarded and ends the refinement). A solve that left
    its Newton loop on the converged-residual test (``exited_converged``, known on the host from
    that test) is returned without reading the device diagnostic: no extra synchronization on
    the converged path (the final relative residual is then reported as ``None``).
    """
    if exited_converged:
        return mechanical, diagnostic, 0, None
    relative = float(diagnostic[0])
    passes = 0
    while relative > tolerance and passes < INNER_REFINEMENT_PASSES:
        candidate, candidate_diagnostic = advance_from(mechanical.position)
        passes += 1
        candidate_relative = float(candidate_diagnostic[0])
        if not math.isfinite(candidate_relative):
            # A pass that leaves the finite states is discarded: the trial keeps its last
            # finite iterate and stays above the tolerance (a failed trial).
            break
        mechanical, diagnostic, relative = candidate, candidate_diagnostic, candidate_relative
    return mechanical, diagnostic, passes, relative


def reference_device(flow):
    return flow.resistance.device


@dataclass(frozen=True)
class CoarseFlowState:
    coefficients: tuple
    flow_m3_s: torch.Tensor
    kinetic_energy_j: torch.Tensor
    pericardial_pressure_mmhg: torch.Tensor | None = None
    # Wave lumen history: segment pressures (N, mmHg) and interface flows (N - 1, mL/s).
    aortic_wave_pressure_mmhg: torch.Tensor | None = None
    aortic_wave_flow_ml_s: torch.Tensor | None = None

    def state_dict(self):
        result = {
            "coefficients": list(self.coefficients),
            "flow_m3_s": self.flow_m3_s,
            "kinetic_energy_j": self.kinetic_energy_j,
        }
        if self.pericardial_pressure_mmhg is not None:
            result["pericardial_pressure_mmhg"] = self.pericardial_pressure_mmhg
        if self.aortic_wave_pressure_mmhg is not None:
            result["aortic_wave_pressure_mmhg"] = self.aortic_wave_pressure_mmhg
            result["aortic_wave_flow_ml_s"] = self.aortic_wave_flow_ml_s
        return result


def _reduced_valve_gates(reports, diagnostic_only=()):
    """Per-valve reduced checks (MV, TV, AV) and the trial validity they imply.

    Valves named in ``diagnostic_only`` (replaced by an area override) keep only their finiteness
    check: exports and checkpoints still carry their positions.
    """
    valve_gates = torch.stack(
        [
            r["finite"] & r["converged"] & r["admissible"] & r["chord_route_admissible"]
            for r in reports
        ]
    )
    gated = device_constant(valve_gates, [name not in diagnostic_only for name in VALVE_NAMES])
    finite = torch.stack([r["finite"] for r in reports])
    return valve_gates, torch.where(gated, valve_gates, finite).all()


def _hydraulic_area_gate(area, replaced):
    """Reduced-aperture validity, or the validity of the replacing area actually used."""
    if replaced:
        return torch.isfinite(area["effective_area_m2"]) & (area["effective_area_m2"] > 0)
    return area["hydraulic_area_valid"]


def _apply_hydraulic_area_override(area, override, override_areas, valve_name, index):
    """Use selected shell areas within the existing anatomical area ceiling.

    Shell side models leave unselected entries NaN. These are absent overrides,
    while a selected nonfinite area remains invalid and must reach rejection.
    Generic two-area override owners without a valve selection retain both.
    The raw diagnostic precedes this cap, including any side-model leak floor.
    """
    if override_areas is None or valve_name not in getattr(
        override, "valves", ("aortic", "mitral")
    ):
        return area
    raw = override_areas[index]
    valid = torch.isfinite(raw) & (raw > 0)
    ceiling = area["hydraulic_area_ceiling_m2"]
    return {
        **area,
        "gain_effective_area_m2": area["effective_area_m2"],
        "raw_shell_area_m2": raw,
        # Do not let minimum(Inf, ceiling) disguise an invalid side-model area.
        "effective_area_m2": torch.where(valid, torch.minimum(raw, ceiling), raw),
        "effective_area_saturated": valid & (raw >= ceiling),
        "hydraulic_area_valid": area["hydraulic_area_valid"] & valid,
    }


@dataclass(frozen=True)
class _InterfaceResult:
    unknown: torch.Tensor
    residual: torch.Tensor
    candidate: dict
    jacobian: torch.Tensor
    history: tuple
    discarded_histories: tuple
    recovery_blocks: int
    cache_restarts: int
    cache_restart_reason: str | None


def _solve_interface(
    trial,
    refresh_jacobian,
    unknown,
    residual,
    candidate,
    jacobian,
    *,
    iterations,
    tolerance,
    mechanical_tolerance=1e-7,
    momentum_tolerance_mmhg=0.1,
    restart_cached=False,
):
    """Bounded Broyden search with optional recovery from a stale cached branch.

    All trials refer to the same original physical state. A failed search with
    a supplied cached Jacobian may restart once at the original predictor with
    a fresh Jacobian. Rebuilding only at the last trial point cannot recover
    the predictor's branch after a stale direction has already left it.
    Each attempt retains the original iteration cap, damping and acceptance.
    """
    initial = unknown, residual, candidate
    history = [residual]
    discarded_histories = []
    recovery_blocks = cache_restarts = 0
    restart_reason = None
    for attempt in range(2 if restart_cached else 1):
        if attempt:
            discarded_histories.append(tuple(history))
            unknown, residual, candidate = initial
            jacobian = refresh_jacobian(unknown, residual)
            history = [residual]
            cache_restarts += 1
        for iteration in range(3 * iterations):
            flags = torch.stack(
                (
                    residual.abs().max(),
                    candidate["valid"].to(residual),
                    candidate["diagnostic"][0],
                    candidate["momentum_residual_pa"].abs().max(),
                )
            )
            maximum, valid, mechanical_error, momentum_error = host_list(flags)
            if (
                maximum <= tolerance
                and valid
                and mechanical_error <= mechanical_tolerance
                and momentum_error <= momentum_tolerance_mmhg * MMHG_TO_PA
            ):
                return _InterfaceResult(
                    unknown,
                    residual,
                    candidate,
                    jacobian,
                    tuple(history),
                    tuple(discarded_histories),
                    recovery_blocks,
                    cache_restarts,
                    restart_reason,
                )
            if not np.isfinite(maximum):
                # A non-finite residual is never accepted by the line search (it needs a
                # finite smaller maximum) and every Jacobian-refresh trial from it is
                # non-finite too: stop here, unchanged, so the step is rejected at once
                # with the named interface error instead of after minutes of trials.
                return _InterfaceResult(
                    unknown,
                    residual,
                    candidate,
                    jacobian,
                    tuple(history),
                    tuple(discarded_histories),
                    recovery_blocks,
                    cache_restarts,
                    "nonfinite_residual",
                )
            if iteration and iteration % iterations == 0:
                recovery_blocks += 1
                jacobian = refresh_jacobian(unknown, residual)
            step = torch.linalg.solve_ex(jacobian, -residual, check_errors=False).result
            accepted = None
            for fraction in (1.0, 0.5, 0.25, 0.125):
                next_unknown = unknown + fraction * step
                next_residual, next_candidate = trial(next_unknown)
                decision = torch.stack(
                    (
                        next_residual.abs().max(),
                        next_candidate["valid"].to(residual),
                        next_candidate["diagnostic"][0],
                    )
                )
                next_maximum, next_valid, next_mechanical = host_list(decision)
                # A trial whose inner mechanics solve ended above its tolerance (after the
                # refinement of the trial itself) is a failed trial, not a search iterate.
                if (
                    next_valid
                    and np.isfinite(next_maximum)
                    and next_maximum < maximum
                    and next_mechanical <= mechanical_tolerance
                ):
                    accepted = next_unknown, next_residual, next_candidate
                    break
            if accepted is None:
                if restart_cached and not attempt:
                    # Discard the numerical branch, not the physical state.
                    # A checkpoint restart similarly has no cached Jacobian.
                    restart_reason = "failed_line_search"
                    break
                jacobian = refresh_jacobian(unknown, residual)
                continue
            next_unknown, next_residual, next_candidate = accepted
            displacement = next_unknown - unknown
            difference = next_residual - residual - jacobian @ displacement
            jacobian = jacobian + difference[:, None] * displacement[
                None
            ] / displacement.square().sum().clamp_min(1e-30)
            unknown, residual, candidate = next_unknown, next_residual, next_candidate
            history.append(residual)
        if restart_cached and not attempt and restart_reason is None:
            # The final permitted trial may itself have converged. The loop applies its checks
            # before each trial, so check that final candidate before treating budget exhaustion as
            # a reason to discard it.
            flags = torch.stack(
                (
                    residual.abs().max(),
                    candidate["valid"].to(residual),
                    candidate["diagnostic"][0],
                    candidate["momentum_residual_pa"].abs().max(),
                )
            )
            maximum, valid, mechanical_error, momentum_error = host_list(flags)
            if (
                maximum <= tolerance
                and valid
                and mechanical_error <= mechanical_tolerance
                and momentum_error <= momentum_tolerance_mmhg * MMHG_TO_PA
            ):
                return _InterfaceResult(
                    unknown,
                    residual,
                    candidate,
                    jacobian,
                    tuple(history),
                    tuple(discarded_histories),
                    recovery_blocks,
                    cache_restarts,
                    restart_reason,
                )
            restart_reason = "iteration_budget"
    return _InterfaceResult(
        unknown,
        residual,
        candidate,
        jacobian,
        tuple(history),
        tuple(discarded_histories),
        recovery_blocks,
        cache_restarts,
        restart_reason,
    )


class CoarseBloodFlow:
    def __init__(self, prepared, heart, *, options=None, interface_recovery="reference"):
        if interface_recovery not in ("reference", "cached_restart"):
            raise ValueError("Coarse interface recovery must be reference or cached_restart")
        # Execution policy does not alter the physical/checkpoint identity.
        self.interface_recovery = interface_recovery
        self.options = options or CoarseFlowOptions()
        # Optional external leaflet model (experimental): advanced once per step with
        # the previous accepted leaflet pressures (lagged), its effective areas replace
        # the gain-based ones in the throat law and momentum residual.
        self.area_override = None
        # Opt-in: reduced leaflets whose area the override replaces only feed diagnostics
        # (attachment reactions are omitted). Their convergence, admissibility, chord-route and
        # reduced-aperture checks are then recorded, not enforced; finiteness stays enforced because
        # exports and checkpoints carry their positions. Every other valve keeps every check.
        self.override_replaced_diagnostic = False
        # Opt-in treatment of the override area inside the interface trials:
        # "lagged" (original) uses the area of shells advanced with the previous
        # accepted pressures; "linearized" adds dA/d(dp) * (trial dp - applied dp)
        # with the shell's secant sensitivity, so the area follows each pressure
        # trial; "relaxed" under-relaxes the lagged area toward its previous value.
        self.override_area_coupling = "lagged"
        self.override_area_relaxation = 0.5
        self._relaxed_area = None
        self.geometry = load_coarse_flow_geometry(prepared)
        case_caps = getattr(heart.case, "metadata", {}).get(PULMONARY_VENOUS_CAPS)
        if self.geometry.provenance.get(PULMONARY_VENOUS_CAPS) != case_caps:
            raise ValueError("Prepared flow and mechanics declare different pulmonary venous caps")
        reference = heart.case.nodes
        if self.geometry.reference_source_nodes_m.shape != tuple(reference.shape):
            raise ValueError("Fluid boundary source node identity differs")
        if heart.passive_valves is None:
            raise ValueError("Coarse blood flow requires passive valve histories")
        self.chambers = []
        global_triangles = self.geometry.source_node_ids[self.geometry.triangles]
        for chamber_id, source_id in enumerate((131, 133)):
            source = heart.case.surfaces[source_id].detach().cpu().numpy()
            prepared_faces = global_triangles[self.geometry.chamber_ids == chamber_id]

            # Cyclic vertex permutations preserve orientation; reversals do not.
            def oriented_rows(faces):
                start = faces.argmin(axis=1)
                canonical = np.take_along_axis(
                    faces, (start[:, None] + np.arange(3)[None]) % 3, axis=1
                )
                return canonical[np.lexsort(canonical.T[::-1])]

            if not np.array_equal(oriented_rows(source), oriented_rows(prepared_faces)):
                raise ValueError("Fluid source cavity topology/orientation differs")
        groups = self.geometry.boundary_group_ids
        for chamber_id in (0, 1):
            selected = self.geometry.chamber_ids == chamber_id
            tri = torch.tensor(
                global_triangles[selected].copy(), dtype=torch.long, device=reference.device
            )
            group = groups[selected]
            weights = np.zeros((len(tri), 3))
            if chamber_id == 0:
                weights[group == 2, 0] = 1  # Aortic outflow
                weights[group == 1, 1] = -1  # Mitral inflow
            else:
                weights[group == 3, 1] = 1  # Mitral outflow
                weights[
                    group >= 4, 2
                ] = -1  # Total pulmonary venous return across the native inlets
            self.chambers.append(
                PotentialChamber(
                    torch.tensor(
                        self.geometry.reference_source_nodes_m.copy(),
                        dtype=torch.float64,
                        device=reference.device,
                    ),
                    tri,
                    torch.tensor(weights, dtype=torch.float64, device=reference.device),
                    degree=self.options.degree,
                )
            )
        self.chambers = tuple(self.chambers)
        p = heart.circulation.parameters
        self.resistance = reference.new_tensor([p["SysArtResist"], 0, p["PulVenResist"]]) * (
            MMHG_TO_PA * 1e6
        )
        areas = {port.name: port.reference_area_m2 for port in self.geometry.ports}
        self.area_caps = [areas["LV_AV"], min(areas["LV_MV"], areas["LA_MV"])]
        self.hydraulics = tuple(
            CoarseValveHydraulics(
                CoarseValveHydraulicOptions(
                    density_kg_m3=self.options.density_kg_m3,
                    proximal_resistance_pa_s_m3=float(self.resistance[index].detach().cpu()),
                    base_inertance_pa_s2_m3=(
                        self.options.density_kg_m3 * self.options.throat_length_m / cap
                    ),
                    subgrid_area_gain=gain,
                    maximum_area_m2=cap,
                )
            )
            for index, cap, gain in zip(
                (0, 1),
                self.area_caps,
                (self.options.aortic_area_gain, self.options.mitral_area_gain),
                strict=True,
            )
        )
        identity_options = asdict(self.options)
        # Omitted default fields retain exact older configuration identities.
        identity_options.pop("tricuspid_hydraulics")
        identity_options.pop("tricuspid_area_gain")
        identity_options.pop("right_valve_hydraulics")
        identity_options.pop("right_valve_area_ceilings_m2")
        calibration = identity_options.pop("aortic_lumen_calibration")
        wave_geometry = identity_options.pop("aortic_wave_geometry")
        if wave_geometry is not None and calibration is None:
            raise ValueError("The aortic wave geometry needs the aortic lumen calibration")
        self.aortic_lumen = (
            None
            if calibration is None
            else AorticLumen(heart.case, p, *calibration)
            if wave_geometry is None
            else AorticWave(
                heart.case,
                {**p, "SysPerResist": heart.circulation.nominal_systemic_peripheral_resistance},
                *calibration,
                wave_geometry,
                self.options.density_kg_m3,
            )
        )
        if isinstance(self.aortic_lumen, AorticWave):
            # Total systemic resistance preserved: the peripheral part behind Z_c is reduced by it.
            heart.circulation.set_systemic_peripheral_resistance(
                self.aortic_lumen.peripheral_resistance_mmhg_s_ml
            )
        self.pericardial_space = getattr(heart, "pericardial_space", None)
        self.tricuspid_hydraulic_parameters = None
        if self.options.tricuspid_hydraulics == "structural_area":
            if (
                not np.isfinite(p["RavValveAreaRef"])
                or p["RavValveAreaRef"] <= 0
                or not np.isfinite(p["RavValveMin"])
                or not 0 < p["RavValveMin"] < 1
            ):
                raise ValueError(
                    "Structural TV needs positive native reference area and minimum in (0,1)"
                )
            self.tricuspid_hydraulic_parameters = {
                "reference_area_m2": p["RavValveAreaRef"] * 1e-4,
                "minimum_index": p["RavValveMin"],
                "gain": self.options.tricuspid_area_gain,
            }
        self.identity = {
            "model": "boundary-harmonic-potential-two-way-valves-v1",
            "geometry_fingerprint": self.geometry.fingerprint(),
            "options": identity_options,
            "hydraulic": [h.configuration_metadata for h in self.hydraulics],
            "coupling": "Implicit spatial fluid added inertia and seven-unknown "
            "chamber-volume/valve-flow closure; passive q drives flow, local "
            "fluid pressure drives q; native EP/right-heart/external circulation.",
            "limits": "Irrotational bulk flow, unresolved dissipative valve "
            "throats with explicit area gains; no vortices/shear layers. Thin "
            "leaflet-displaced fluid volume and attachment-reaction work omitted.",
        }
        if self.aortic_lumen is not None:
            self.identity["aortic_lumen"] = self.aortic_lumen.identity
            self.identity["coupling"] += (
                " An eighth unknown constrains geometric aortic storage."
                if wave_geometry is None
                else f" Unknowns 8 to {7 + self.aortic_lumen.n} are the pressures of the aortic "
                "wave segments, each constraining its geometric segment storage; unknown "
                f"{8 + self.aortic_lumen.n} is the downstream node behind Z_c."
            )
        if getattr(self, "pericardial_space", None) is not None:
            self.identity["pericardial_space"] = self.pericardial_space.identity
            self.identity["coupling"] += " One pressure constrains the sealed pericardial volume."
        if self.tricuspid_hydraulic_parameters is not None:
            self.identity["tricuspid_hydraulics"] = {
                "model": "structural-tricuspid-native-borda-tsit5-v2",
                **self.tricuspid_hydraulic_parameters,
                "area_map": "Aorifice=min(annulus,Aref*minimum_index+gain*projected); "
                "Aeff=Aorifice*Aref/(Aref-Aorifice), require 0<Aorifice<Aref",
                "momentum": "Native I(Aeff), B(Aeff); adaptive Tsit5 with joint volume/work stages",
                "pressure_load": "Same trial RA-RV chamber jump as reduced TV; "
                "no resolved traction",
                "limits": "Geometric aperture proxy/gain and inherited leakage are uncalibrated; "
                "frozen-inertance ledger reports geometry energy separately; reactions omitted",
            }
        self.right_valve_parameters = None
        self._right_accepted_area = None
        if self.options.right_valve_hydraulics == "shell":
            from cardioforger.coupling import right_shell_hydraulics, right_shell_methods

            self.right_valve_parameters = right_shell_hydraulics.hydraulic_parameters(
                heart.circulation, self.options.right_valve_area_ceilings_m2
            )
            self.identity["right_valve_hydraulics"] = {
                "model": right_shell_hydraulics.MODEL,
                **self.right_valve_parameters,
                "area_source": "lagged TV/PV shell orifices of the area override "
                "(ShellHeartValves), floored at the shell leak area",
                "area_map": "A=min(shell orifice, prepared disk area); "
                "Aeff=A*Aref/(Aref-A), require 0<A<Aref",
                "momentum": right_shell_methods.DEFAULT_MOMENTUM,
                "pressure_load": "TV: trial RA-RV; PV: RV minus (pa + PulArtResist Q_pv) of the "
                "accepted trial circulation; both lagged one step into the shells",
                "reduced_tricuspid": "held (not solved); its arrays are not recorded",
                "limits": "Leaflet reactions, swept volume and RVOT/PA geometry feedback "
                "omitted; native Aref/inertance are inherited, not calibrated",
                **right_shell_methods.optional_identity(heart.circulation.right_shell_integrator),
            }
        self.jacobian = None
        self.last_report = None

    def set_area_coupling(self, mode="lagged", relaxation=0.5):
        """Choose the shell-area treatment of the interface trials and record it in the identity.

        The default (lagged) adds nothing, so every earlier checkpoint keeps its identity; a
        non-default mode adds ``shell_area_coupling`` (with the relaxation only for "relaxed"),
        so a checkpoint made with one mode is refused by another.
        """
        if mode not in ("lagged", "linearized", "relaxed"):
            raise ValueError("Shell area coupling must be lagged, linearized or relaxed")
        if not 0 < relaxation <= 1:
            raise ValueError("Shell area relaxation must lie in (0, 1]")
        self.override_area_coupling = mode
        self.override_area_relaxation = relaxation
        self.identity.pop("shell_area_coupling", None)
        if mode != "lagged":
            record = {"mode": mode}
            if mode == "relaxed":
                record["relaxation"] = relaxation
            self.identity["shell_area_coupling"] = record

    def operators(self, position):
        return tuple(chamber.operators(position) for chamber in self.chambers)

    def prepare_operators(self, position):
        """Build the step's potential operators at the start of the step.

        They depend only on the position. ``advance`` uses them once, only for the same unmodified
        position tensor. On CUDA both chambers' operator terms replay from one captured graph
        without a host read (``circ_fused.OperatorGraph``); their spectrum check, which reads the
        host, is completed when ``advance`` takes them. Elsewhere the complete operators are built
        here, before EP/shell work is queued.
        """
        if position.is_cuda:
            graph = getattr(self, "_operator_graph", None)
            if graph is None:
                graph = self._operator_graph = circ_fused.OperatorGraph(self.chambers)
            self._prepared_operators = (position, position._version, None, graph(position))
            return
        self._prepared_operators = (position, position._version, self.operators(position), None)

    def _step_operators(self, position):
        prepared = getattr(self, "_prepared_operators", None)
        self._prepared_operators = None
        if prepared is not None and prepared[0] is position and prepared[1] == position._version:
            if prepared[3] is not None:
                return circ_fused.complete_operators(prepared[3])
            return prepared[2]
        return self.operators(position)

    def initial_state(self, heart, state, *, pericardial_pressure=None):
        if (getattr(self, "pericardial_space", None) is None) != (pericardial_pressure is None):
            raise ValueError("Initialize the coarse fluid from its solved pericardial pressure")
        algebraics = heart.circulation.algebraics(state.circulation, state.pressure_mmhg)
        flow = torch.stack((state.circulation[8], state.circulation[11], algebraics[11])) * 1e-6
        coefficients, energy = [], []
        for chamber, op in zip(
            self.chambers, self.operators(state.mechanics.position), strict=True
        ):
            coefficient = torch.linalg.solve(
                op.stiffness,
                op.wall @ state.mechanics.velocity[chamber.node_ids].reshape(-1) + op.ports @ flow,
            )
            coefficients.append(coefficient)
            energy.append(
                0.5 * self.options.density_kg_m3 * (coefficient @ op.stiffness @ coefficient)
            )
        wave = {}
        if isinstance(self.aortic_lumen, AorticWave):
            pressures, flows = self.aortic_lumen.initial_state(
                state.circulation, state.mechanics.position
            )
            wave = {"aortic_wave_pressure_mmhg": pressures, "aortic_wave_flow_ml_s": flows}
        return CoarseFlowState(
            tuple(coefficients), flow, torch.stack(energy), pericardial_pressure, **wave
        )

    def restore_state(self, data):
        reference = self.chambers[0].basis.origin
        if not isinstance(data, dict):
            raise ValueError("Missing coarse fluid state")
        coefficients = tuple(data["coefficients"])
        expected = (self.chambers[0].basis.modes,)
        arrays = (*coefficients, data["flow_m3_s"], data["kinetic_energy_j"])
        if len(coefficients) != 2 or any(c.shape != expected for c in coefficients):
            raise ValueError("Coarse fluid coefficient layout differs")
        if data["flow_m3_s"].shape != (3,) or data["kinetic_energy_j"].shape != (2,):
            raise ValueError("Coarse fluid flow/energy layout differs")
        if any(
            t.device != reference.device
            or t.dtype != torch.float64
            or not torch.isfinite(t).all().item()
            for t in arrays
        ):
            raise ValueError("Coarse fluid state must preserve finite float64 device arrays")
        pericardial_pressure = data.get("pericardial_pressure_mmhg")
        if getattr(self, "pericardial_space", None) is not None:
            if (
                not isinstance(pericardial_pressure, torch.Tensor)
                or pericardial_pressure.shape != ()
                or pericardial_pressure.dtype != reference.dtype
                or pericardial_pressure.device != reference.device
                or not bool(torch.isfinite(pericardial_pressure))
            ):
                raise ValueError("Prepared pericardial space requires its finite pressure history")
        elif pericardial_pressure is not None:
            raise ValueError("Pericardial pressure history requires a prepared pericardial space")
        wave = {}
        aorta = getattr(self, "aortic_lumen", None)
        if isinstance(aorta, AorticWave):
            pressures = data.get("aortic_wave_pressure_mmhg")
            flows = data.get("aortic_wave_flow_ml_s")
            if (
                not isinstance(pressures, torch.Tensor)
                or not isinstance(flows, torch.Tensor)
                or pressures.shape != (aorta.n,)
                or flows.shape != (aorta.n - 1,)
                or any(
                    t.dtype != torch.float64 or t.device != reference.device
                    for t in (pressures, flows)
                )
                or not bool(torch.isfinite(pressures).all() & torch.isfinite(flows).all())
            ):
                raise ValueError(
                    "The aortic wave lumen requires its finite segment pressure history"
                )
            wave = {"aortic_wave_pressure_mmhg": pressures, "aortic_wave_flow_ml_s": flows}
        elif "aortic_wave_pressure_mmhg" in data:
            raise ValueError("Aortic wave history requires the aortic wave lumen")
        return CoarseFlowState(
            coefficients, data["flow_m3_s"], data["kinetic_energy_j"], pericardial_pressure, **wave
        )

    def advance(self, heart, state, dt, tension, electrical_residual, calcium):
        from cardioforger.coupling.coarse_circulation import advance_prescribed_left
        from cardioforger.coupling.coupled import CoupledState

        old = state.coarse_flow
        aorta = self.aortic_lumen
        pericardium = getattr(self, "pericardial_space", None)
        wave = aorta if isinstance(aorta, AorticWave) else None
        aortic_count = 0 if aorta is None else (1 if wave is None else wave.unknown_count)
        pericardial_index = 7 + aortic_count
        fixed_sac = getattr(heart, "fixed_sac", None)
        if old is None or not state.preloading_finished:
            raise ValueError("Initialize coarse flow from an accepted prepared heart state")
        if aorta is not None:
            old_lumen_volume = aorta.volume_ml(state.mechanics.position)
            # The uniform pressure, or the downstream node behind the wave's impedance.
            old_aortic_pressure = aorta.pressure_mmhg(state.circulation[1], old_lumen_volume)
            if wave is None:
                old_aortic_pressures = old_aortic_pressure[None]
            else:
                old_aortic_pressures = torch.cat(
                    (old.aortic_wave_pressure_mmhg, old_aortic_pressure[None])
                )
                old_segment_volumes = wave.segment_volumes_ml(state.mechanics.position)

        def pressure_load(unknown):
            loads = heart.circulation.pressure_pa_by_surface(unknown[:4])
            if wave is not None:
                loads.update(wave.pressure_loads_pa(unknown[7 : 7 + wave.n]))
            elif aorta is not None:
                loads[WALL] = aorta.pressure_load_pa(unknown[7])
            if pericardium is not None:
                loads.update(pericardium.pressure_loads(unknown[pericardial_index]))
            return loads

        with region("coarse_flow.operators"):
            ops = self._step_operators(state.mechanics.position)
        with region("mech.prepare_dynamics"):
            prepared = heart.mechanics.prepare_dynamics(state.mechanics, dt, tension)
        fluid = FluidAddedMassBoundary(
            self.chambers,
            ops,
            state,
            prepared,
            dt,
            self.options.density_kg_m3,
            old.coefficients,
            newmark_options=heart.mechanics.newmark_options,
            fixed=heart.case.fixed,
        )
        boundary = CombinedFlowContact(heart.contact, fluid)
        port_mass = sum(
            self.options.density_kg_m3 * (op.ports.T @ inv @ op.ports)
            for op, inv in zip(ops, fluid.inverse, strict=True)
        )
        diagonal = port_mass.diag()
        tolerance = min(
            numerical_value(heart, "coupling", "interface_volume_ceiling_ml", 1e-5),
            numerical_value(heart, "coupling", "interface_volume_acceptance_fraction", 0.1)
            * heart.acceptance_tolerances.cavity_volume_ml,
        )
        momentum_tolerance_mmhg = numerical_value(heart, "coupling", "momentum_tolerance_mmhg", 0.1)
        trial_count = 0
        jacobian_rebuilds = 0
        old_tv_area = None
        if self.tricuspid_hydraulic_parameters is not None:
            from cardioforger.coupling.structural_tricuspid import (
                structural_tricuspid_aperture,
            )

            old_tv_area = structural_tricuspid_aperture(
                heart.passive_valves.models[1],
                state.passive_valves[1],
                state.mechanics.position,
                **self.tricuspid_hydraulic_parameters,
            )
        override_areas = None
        diagnostic_only = ()
        if self.area_override is not None and self.override_replaced_diagnostic:
            diagnostic_only = tuple(getattr(self.area_override, "valves", ()))
        right = self.right_valve_parameters is not None
        if right and (
            self.area_override is None
            or not {"tricuspid", "pulmonary"} <= set(getattr(self.area_override, "valves", ()))
        ):
            raise ValueError("Shell right-valve hydraulics require tricuspid and pulmonary shells")
        if right and getattr(self, "override_area_coupling", "lagged") != "lagged":
            raise ValueError("Shell right-valve hydraulics use the lagged area coupling")
        pressure_key = (
            "leaflet_pressure_pa_mv_tv_av_pv" if right else "leaflet_pressure_pa_mv_tv_av"
        )
        if self.area_override is not None:
            previous = (self.last_report or {}).get(pressure_key)
            if previous is None and getattr(self.area_override, "accepted_support_motion", False):
                previous = self.area_override.accepted_pressure
            if previous is None:
                previous = torch.zeros(
                    4 if right else 3, dtype=torch.float64, device=reference_device(self)
                )
            with region("valves.shell"):
                if getattr(self.area_override, "accepted_support_motion", False):
                    override_areas = self.area_override.begin_step(
                        previous, dt, float(state.time_s), state.mechanics.position
                    )
                else:
                    if getattr(self.area_override, "follows_heart_positions", False):
                        # Opt-in: chord anchors follow the papillary pose.
                        self.area_override.set_heart_positions(state.mechanics.position)
                    override_areas = self.area_override.advance(previous, dt, float(state.time_s))
        area_coupling = getattr(self, "override_area_coupling", "lagged")
        world_raw_areas, override_areas = _world_area_boundary(
            self.area_override, override_areas, coupling=area_coupling, right=right
        )
        sensitivity = None
        if override_areas is not None and area_coupling == "linearized":
            sensitivity = self.area_override.area_sensitivity()
        elif (
            override_areas is not None
            and area_coupling == "relaxed"
            and self._relaxed_area is not None
        ):
            # Under-relaxation of the lagged area (fallback); the relaxed value is
            # committed only when the step is accepted (see below).
            omega = self.override_area_relaxation
            override_areas = torch.where(
                torch.isfinite(self._relaxed_area),
                (1 - omega) * self._relaxed_area + omega * override_areas,
                override_areas,
            )
        override_reference_pressure = previous if override_areas is not None else None
        right_areas = right_old_area = None
        if right:
            from cardioforger.coupling.right_shell_hydraulics import (
                advance_right_shells,
                pulmonary_leaflet_pressure_pa,
                right_shell_areas,
            )

            # Lagged like the AV/MV areas: the shells advanced with the previous accepted
            # pressures; one effective area pair per heart step for every trial.
            right_areas = right_shell_areas(override_areas[2:4], self.right_valve_parameters)
            right_old_area = (
                right_areas["borda_effective_area_m2_tv_pv"]
                if self._right_accepted_area is None
                else self._right_accepted_area
            )

        def trial(unknown):
            nonlocal trial_count
            trial_count += 1
            with region("pressure_trial"):
                return _trial(unknown)

        acceleration = getattr(self, "acceleration", None) or CoarseCouplingAcceleration()
        warm = {"position": None}
        mechanical_tolerance = heart.acceptance_tolerances.mechanical_relative
        inner = {"refined_trials": 0, "passes": 0, "unconverged_trials": 0}

        def _trial(unknown):
            flow = unknown[4:7] * 1e-6
            fluid.set_flow(flow)
            mechanical, diagnostic = heart.mechanics.advance(
                state.mechanics,
                dt,
                pressure_load(unknown),
                tension=tension,
                boundary=boundary,
                prepared_dynamics=prepared,
                initial_position=warm["position"],
                # Reference refines seeded iterates at least once. The opt-in
                # permits the unchanged stricter guard after full first assembly.
                minimum_corrections=int(
                    warm["position"] is not None and not acceleration.allow_converged_seed
                ),
            )
            # An inner solve that ends above the acceptance tolerance continues with further
            # Newton passes of the same mechanics (same linear-solve policy and iteration
            # budget); a converged solve takes none of it.
            mechanical, diagnostic, passes, relative = _refine_inner_solve(
                lambda position: heart.mechanics.advance(
                    state.mechanics,
                    dt,
                    pressure_load(unknown),
                    tension=tension,
                    boundary=boundary,
                    prepared_dynamics=prepared,
                    initial_position=position,
                    minimum_corrections=1,
                ),
                mechanical,
                diagnostic,
                mechanical_tolerance,
                exited_converged=getattr(heart.mechanics, "last_solve_exited_converged", False),
            )
            if passes:
                inner["refined_trials"] += 1
                inner["passes"] += passes
                inner["unconverged_trials"] += int(relative > mechanical_tolerance)
            if acceleration.trial_warm_start:
                # Next trial starts from this converged iterate unless it is not finite.
                warm["position"] = torch.where(
                    torch.isfinite(mechanical.position).all(),
                    mechanical.position,
                    prepared.predicted_position,
                )
            return _evaluate(unknown, mechanical, diagnostic)

        # Per-step inputs of the interface evaluation. The joint-predictor graph
        # (coupling/interface_graph.py) evaluates the same function on static copies.
        evaluation_context = SimpleNamespace(
            fluid=fluid,
            ops=ops,
            old=old,
            state=state,
            dt=dt,
            right_areas=right_areas,
            right_old_area=right_old_area,
            override_areas=override_areas,
            sensitivity=sensitivity,
            override_reference_pressure=override_reference_pressure,
            diagnostic_only=diagnostic_only,
            old_tv_area=old_tv_area,
            diagonal=diagonal,
        )

        # Captured stages read static copies of this step's tensors; configurations the
        # graphs do not cover keep the eager evaluation.
        step_graphs = getattr(self, "_step_graphs", None)
        if step_graphs is None:
            step_graphs = self._step_graphs = StepGraphs()
        if (
            pericardium is not None
            or getattr(heart, "fixed_sac", None) is not None
            or not step_graphs.bind(evaluation_context, heart.contact)
        ):
            step_graphs = None
        if step_graphs is not None:
            boundary = step_graphs.boundary(boundary)

        def _evaluate(
            unknown, mechanical, diagnostic, predictor_leaflets=None, context=evaluation_context
        ):
            """Interface residual and candidate for a mechanical endpoint.

            ``predictor_leaflets`` (joint predictor only) replaces the reduced-valve
            solve by the accepted leaflet history; such candidates are never accepted.
            ``context`` holds every per-step tensor the evaluation reads (the static
            copies when replayed from the joint-predictor graph).
            """
            front = _evaluate_front(unknown, mechanical, context)
            if predictor_leaflets is not None:
                leaflets, reports = predictor_leaflets, None
                # Predictor only: no leaflet solve, so no leaflet checks to report.
                valve_gates = torch.ones(3, dtype=torch.bool, device=unknown.device)
                valve_valid = torch.ones((), dtype=torch.bool, device=unknown.device)
            else:
                leaflets, reports, valve_gates, valve_valid = _evaluate_valves(
                    front.leaflet_pressure, mechanical, context
                )
            return _evaluate_back(
                unknown,
                mechanical,
                diagnostic,
                front,
                leaflets,
                reports,
                valve_gates,
                valve_valid,
                context,
            )

        def _evaluate_front(unknown, mechanical, context):
            """Fluid coefficients, trial circulation and the reduced-valve pressure load.

            Both paths use the selected adaptive right-shell integrator. On
            supported CUDA structures, one kernel forms the pressure jumps and
            loads from the endpoint using the eager block's arithmetic.
            """
            fluid, ops, old, state, dt = (
                context.fluid,
                context.ops,
                context.old,
                context.state,
                context.dt,
            )
            right_areas, right_old_area = context.right_areas, context.right_old_area
            pressure = unknown[:4]
            coefficients = fluid.coefficients(mechanical.position)
            coefficient_rate = tuple(
                (c - o) / dt for c, o in zip(coefficients, old.coefficients, strict=True)
            )
            fluid_drop = sum(
                self.options.density_kg_m3 * (op.ports.T @ rate)
                for op, rate in zip(ops, coefficient_rate, strict=True)
            )
            if aorta is None and pericardium is None and circ_fused.supported(context):
                with region("valves.right_hydraulics"):
                    (
                        circulation,
                        right_report,
                        flow,
                        dp,
                        leaflet_pressure,
                        pulmonary_pressure,
                        values,
                        flags,
                    ) = circ_fused.front(
                        heart.circulation,
                        state.circulation,
                        dt,
                        unknown,
                        fluid_drop,
                        self.resistance,
                        right_areas["borda_effective_area_m2_tv_pv"],
                        right_old_area,
                    )
                return SimpleNamespace(
                    pressure=pressure,
                    flow=flow,
                    coefficients=coefficients,
                    fluid_drop=fluid_drop,
                    circulation=circulation,
                    right_report=right_report,
                    dp=dp,
                    leaflet_pressure=leaflet_pressure,
                    fused=(values, flags, pulmonary_pressure),
                )
            flow = unknown[4:7] * 1e-6
            aortic_pressure = (
                None if aorta is None else unknown[7] if wave is None else unknown[7 + wave.n]
            )  # peripheral runoff side: the uniform pressure or the wave's downstream node
            arterial_pressure = (
                None if aorta is None else (old_aortic_pressure + aortic_pressure) / 2
            )
            right_report = None
            if right_areas is None:
                circulation = advance_prescribed_left(
                    heart.circulation,
                    state.circulation,
                    dt,
                    pressure,
                    flow,
                    arterial_pressure=arterial_pressure,
                )
            else:
                with region("valves.right_hydraulics"):
                    circulation, right_report = advance_right_shells(
                        heart.circulation,
                        state.circulation,
                        dt,
                        pressure,
                        flow,
                        right_areas["borda_effective_area_m2_tv_pv"],
                        right_old_area,
                        arterial_pressure=arterial_pressure,
                    )
            p = heart.circulation.parameters
            arterial = (
                (circulation[1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"]
                if aorta is None
                else unknown[7]
            )
            pulmonary_venous = (circulation[6] - p["PulVenVolumeUnstr"]) / p["PulVenCompli"]
            lv, ra, rv, la = pressure.unbind()
            dp = torch.stack((lv - arterial, la - lv, pulmonary_venous - la)) * MMHG_TO_PA
            local = dp - fluid_drop - self.resistance * flow
            leaflet_pressure = torch.stack((local[1], (ra - rv) * MMHG_TO_PA, local[0]))
            return SimpleNamespace(
                pressure=pressure,
                flow=flow,
                coefficients=coefficients,
                fluid_drop=fluid_drop,
                circulation=circulation,
                right_report=right_report,
                dp=dp,
                leaflet_pressure=leaflet_pressure,
                fused=None,
                arterial_pressure=arterial_pressure,
            )

        def _evaluate_valves(leaflet_pressure, mechanical, context):
            """Reduced-valve solve under the trial load and its acceptance checks."""
            state, dt = context.state, context.dt
            with region("valves.reduced"):
                leaflets = heart.passive_valves.advance_with_pressures(
                    state.passive_valves,
                    mechanical.position,
                    leaflet_pressure,
                    dt,
                    check=False,
                    **(
                        {
                            "previous_position": state.mechanics.position,
                            "previous_velocity": state.mechanics.velocity,
                            "endpoint_velocity": mechanical.velocity,
                        }
                        if getattr(heart.passive_valves, "forcing_sampling", "held_endpoint")
                        == "midpoint"
                        else {}
                    ),
                )
            reports = heart.passive_valves.last_diagnostics
            valve_gates, valve_valid = _reduced_valve_gates(reports, context.diagnostic_only)
            return leaflets, reports, valve_gates, valve_valid

        def _evaluate_back(
            unknown,
            mechanical,
            diagnostic,
            front,
            leaflets,
            reports,
            valve_gates,
            valve_valid,
            context,
        ):
            """Apertures, throat momentum, volumes, interface residual and candidate."""
            if front.fused is not None:
                return _evaluate_back_fused(
                    unknown,
                    mechanical,
                    diagnostic,
                    front,
                    leaflets,
                    reports,
                    valve_gates,
                    valve_valid,
                    context,
                )
            ops, old, state, dt = context.ops, context.old, context.state, context.dt
            right_areas = context.right_areas
            override_areas, sensitivity = context.override_areas, context.sensitivity
            override_reference_pressure = context.override_reference_pressure
            diagnostic_only, old_tv_area = context.diagnostic_only, context.old_tv_area
            diagonal = context.diagonal
            pressure, flow, coefficients = front.pressure, front.flow, front.coefficients
            fluid_drop, circulation, right_report = (
                front.fluid_drop,
                front.circulation,
                front.right_report,
            )
            dp, leaflet_pressure = front.dp, front.leaflet_pressure
            pulmonary_pressure = None
            if right_report is not None:
                pulmonary_pressure = pulmonary_leaflet_pressure_pa(
                    heart.circulation, circulation, pressure[2]
                )
                valve_valid = (
                    valve_valid
                    & right_areas["hydraulic_area_valid_tv_pv"].all()
                    & right_report["converged"]
                )
            tv_area, tv_report = None, None
            if old_tv_area is not None:
                from cardioforger.coupling.structural_tricuspid import (
                    advance_structural_tricuspid,
                    structural_tricuspid_aperture,
                )

                tv_area = structural_tricuspid_aperture(
                    heart.passive_valves.models[1],
                    leaflets[1],
                    mechanical.position,
                    **self.tricuspid_hydraulic_parameters,
                )
                # Restart from the immutable accepted circulation, never the
                # preliminary trial. Only RA/RV volumes and TV flow change for
                # fixed p4/q3, so SA/PV pressures above remain exactly consistent.
                circulation, tv_report = advance_structural_tricuspid(
                    heart.circulation,
                    state.circulation,
                    dt,
                    pressure,
                    flow,
                    tv_area["borda_effective_area_m2"],
                    old_tv_area["borda_effective_area_m2"],
                    arterial_pressure=front.arterial_pressure,
                )
                valve_valid = (
                    valve_valid
                    & tv_area["hydraulic_area_valid"]
                    & old_tv_area["hydraulic_area_valid"]
                    & tv_report["converged"]
                )
            predictions, hydro_reports, area_reports = [], [], []
            trial_override = override_areas
            if sensitivity is not None:
                # Area implicit in the trial pressure: A_lag + S (dp_trial - dp_applied).
                index = leaflet_pressure.new_tensor([2, 0]).long()
                jump = leaflet_pressure[index] - override_reference_pressure[index]
                trial_override = torch.where(
                    torch.isfinite(override_areas),
                    (override_areas + sensitivity * jump).clamp_min(
                        getattr(self.area_override, "leak", 0.0)
                    ),
                    override_areas,
                )
            correction = fluid_drop - diagonal * (flow - old.flow_m3_s) / dt
            for index, valve_index in ((0, 2), (1, 0)):
                hydraulic = self.hydraulics[index]
                area = hydraulic.aperture(
                    heart.passive_valves.models[valve_index],
                    leaflets[valve_index],
                    mechanical.position,
                )
                area = _apply_hydraulic_area_override(
                    area, self.area_override, trial_override, VALVE_NAMES[valve_index], index
                )
                predicted, report = hydraulic.step(
                    old.flow_m3_s[index],
                    dt,
                    dp[index],
                    area["effective_area_m2"],
                    extra_inertance_pa_s2_m3=diagonal[index],
                    fluid_pressure_correction_pa=correction[index],
                )
                predictions.append(predicted)
                hydro_reports.append(report)
                area_reports.append(area)
                area_valid = _hydraulic_area_gate(area, VALVE_NAMES[valve_index] in diagnostic_only)
                valve_valid = valve_valid & area_valid & report["converged"]
            predictions.append(
                (dp[2] - correction[2] + diagonal[2] * old.flow_m3_s[2] / dt)
                / (self.resistance[2] + diagonal[2] / dt)
            )
            hydraulic_residual = dt * 1e6 * (flow - torch.stack(predictions))
            momentum = []
            actual_energy_error = []
            for index, hydraulic in enumerate(self.hydraulics):
                options = hydraulic.options
                current, previous = flow[index], old.flow_m3_s[index]
                quadratic = self.options.density_kg_m3 / (
                    2 * area_reports[index]["effective_area_m2"].square()
                )
                pressure_residual = (
                    options.base_inertance_pa_s2_m3 * (current - previous) / dt
                    + self.resistance[index] * current
                    + quadratic * current * current.abs()
                    + fluid_drop[index]
                    - dp[index]
                )
                momentum.append(pressure_residual)
                actual_energy_error.append(-pressure_residual * current * dt)
            momentum.append(self.resistance[2] * flow[2] + fluid_drop[2] - dp[2])
            momentum = torch.stack(momentum)
            volumes = cavity_volumes(mechanical.position, heart.case.surfaces) * 1e6
            volume_residual = volumes - heart.circulation.cavity_volumes(circulation)
            residual = torch.cat((volume_residual, hydraulic_residual))
            aortic_volume = None
            wave_report = None
            if wave is not None:
                aortic_volume = wave.volume_ml(mechanical.position)
                segment_volumes = wave.segment_volumes_ml(mechanical.position)
                pressures = unknown[7 : 7 + wave.n]
                segment_flows = wave.interface_flows_ml_s(pressures, old.aortic_wave_flow_ml_s, dt)
                node_pressure = unknown[7 + wave.n]
                outflow = wave.outflow_ml_s(pressures[-1], node_pressure)
                downstream_volume = wave.downstream_volume_ml(node_pressure)
                node_residual = aortic_volume + downstream_volume - circulation[1]
                residual = torch.cat(
                    (
                        residual,
                        wave.residual_ml(
                            segment_volumes,
                            old_segment_volumes,
                            unknown[4],
                            segment_flows,
                            outflow,
                            dt,
                        ),
                        node_residual[None],
                    )
                )
                valve_valid = (
                    valve_valid
                    & (segment_volumes > 0).all()
                    & (downstream_volume > 0)
                    & torch.isfinite(segment_flows).all()
                )
                wave_report = {
                    "pressures_mmhg": pressures,
                    "flows_ml_s": segment_flows,
                    "volumes_ml": segment_volumes,
                    "outflow_ml_s": outflow,
                }
            elif aorta is not None:
                aortic_volume = aorta.volume_ml(mechanical.position)
                downstream_volume = aorta.downstream_volume_ml(unknown[7])
                aortic_residual = aortic_volume + downstream_volume - circulation[1]
                residual = torch.cat((residual, aortic_residual[None]))
                valve_valid = valve_valid & (aortic_volume > 0) & (downstream_volume > 0)
            if fixed_sac is not None:
                valve_valid = valve_valid & fixed_sac.contact_valid(
                    heart.contact, mechanical.position
                )
            if pericardium is not None:
                gap_residual = pericardium.residual_ml(mechanical.position)
                residual = torch.cat((residual, gap_residual[None]))
                valve_valid = valve_valid & pericardium.contact_valid(
                    heart.contact, mechanical.position
                )
            valid = (
                valve_valid
                & torch.isfinite(residual).all()
                & torch.isfinite(unknown).all()
                & torch.isfinite(momentum).all()
            )
            energy = torch.stack(
                [
                    0.5 * self.options.density_kg_m3 * (c @ op.stiffness @ c)
                    for op, c in zip(ops, coefficients, strict=True)
                ]
            )
            candidate = {
                "mechanical": mechanical,
                "circulation": circulation,
                "coefficients": coefficients,
                "leaflets": leaflets,
                "reports": reports,
                "flow": flow,
                "energy": energy,
                "valid": valid,
                "diagnostic": diagnostic,
                "fluid_drop": fluid_drop,
                "leaflet_pressure": leaflet_pressure,
                "hydraulic_residual": hydraulic_residual,
                "volume_residual": volume_residual,
                "valve_gates": valve_gates,
                "volumes_m3": volumes * 1e-6,
                "momentum_residual_pa": momentum,
                "actual_throat_energy_error_j": torch.stack(actual_energy_error),
                "hydro_reports": hydro_reports,
                "area_reports": area_reports,
                "tricuspid_area": tv_area,
                "tricuspid_report": tv_report,
                "pulmonary_leaflet_pressure": pulmonary_pressure,
                "right_report": right_report,
                "aortic_volume_ml": aortic_volume,
                "aortic_wave": wave_report,
            }
            return residual, candidate

        def _evaluate_back_fused(
            unknown,
            mechanical,
            diagnostic,
            front,
            leaflets,
            reports,
            valve_gates,
            valve_valid,
            context,
        ):
            """``_evaluate_back`` after ``circ_fused.front``: the scalar block in one kernel.

            Apertures, cavity volumes and kinetic energy stay Torch reductions; the
            candidate has the same keys, order, values and dtypes as the eager stage.
            """
            ops, old, dt = context.ops, context.old, context.dt
            override_areas = context.override_areas
            values, flags, pulmonary_pressure = front.fused
            pairs = ((0, 2), (1, 0))
            apertures = [
                projected_valve_aperture(
                    heart.passive_valves.models[valve_index],
                    leaflets[valve_index],
                    mechanical.position,
                )
                for _, valve_index in pairs
            ]
            volumes = cavity_volumes(mechanical.position, heart.case.surfaces) * 1e6
            overridden = getattr(self.area_override, "valves", ("aortic", "mitral"))
            result = circ_fused.back(
                unknown=unknown,
                old_flow=old.flow_m3_s,
                diagonal=context.diagonal,
                fluid_drop=front.fluid_drop,
                front_values=values,
                front_flags=flags,
                circulation=front.circulation,
                resistance=self.resistance,
                volumes=volumes,
                apertures=apertures,
                hydraulics=self.hydraulics,
                override_areas=override_areas,
                override_valves=[
                    override_areas is not None and VALVE_NAMES[valve_index] in overridden
                    for _, valve_index in pairs
                ],
                replaced=[
                    VALVE_NAMES[valve_index] in context.diagnostic_only for _, valve_index in pairs
                ],
                valve_valid=valve_valid,
                right_valid=context.right_areas["hydraulic_area_valid_tv_pv"],
                dt=dt,
                density=self.options.density_kg_m3,
            )
            energy = torch.stack(
                [
                    0.5 * self.options.density_kg_m3 * (c @ op.stiffness @ c)
                    for op, c in zip(ops, front.coefficients, strict=True)
                ]
            )
            candidate = {
                "mechanical": mechanical,
                "circulation": front.circulation,
                "coefficients": front.coefficients,
                "leaflets": leaflets,
                "reports": reports,
                "flow": front.flow,
                "energy": energy,
                "valid": result.valid,
                "diagnostic": diagnostic,
                "fluid_drop": front.fluid_drop,
                "leaflet_pressure": front.leaflet_pressure,
                "hydraulic_residual": result.hydraulic_residual,
                "volume_residual": result.volume_residual,
                "valve_gates": valve_gates,
                "volumes_m3": volumes * 1e-6,
                "momentum_residual_pa": result.momentum,
                "actual_throat_energy_error_j": result.energy_error,
                "hydro_reports": result.hydro_reports,
                "area_reports": result.area_reports,
                "tricuspid_area": None,
                "tricuspid_report": None,
                "pulmonary_leaflet_pressure": pulmonary_pressure,
                "right_report": front.right_report,
            }
            return result.residual, candidate

        def refresh_jacobian(point, base_residual):
            with region("coarse_flow.jacobian_refresh"):
                return _refresh_jacobian(point, base_residual)

        def _refresh_jacobian(point, base_residual):
            nonlocal jacobian_rebuilds
            jacobian_rebuilds += 1
            columns = []
            # One ml/s perturbs a closed-valve flow by tens of percent. Local
            # differences resolve that steep branch and unilateral transitions.
            increments = torch.cat(
                (torch.full_like(point[:4], 0.05), (0.01 * point[4:7].abs()).clamp(0.01, 0.5))
            )
            if aorta is not None:
                increments = torch.cat((increments, point.new_full((aortic_count,), 0.05)))
            if pericardium is not None:
                increments = torch.cat((increments, point.new_full((1,), 0.05)))
            for i in range(point.numel()):
                delta = torch.zeros_like(point)
                delta[i] = increments[i]
                columns.append((trial(point + delta)[0] - base_residual) / increments[i])
            return torch.stack(columns, 1)

        def _joint_predict(start, jacobian):
            """Bordered displacement/interface Newton predictor (no acceptance).

            Returns (unknown, position, jacobian, report); unknown is None when the
            predictor fails, in which case the original search runs from the
            original start with the original cached Jacobian.
            """
            u = start.clone()
            x = (
                state.mechanics.position
                if heart.mechanics.newton_solve_options.initial_guess == "accepted"
                else prepared.predicted_position
            )
            matrix = jacobian.clone()
            history, updates = [], 0
            previous = None
            # Replay the evaluation below from a captured graph (same kernels).
            graph = step_graphs.predictor if step_graphs is not None and aorta is None else None
            if graph is not None:
                # Same float64 value without a synchronous host-to-device copy per step.
                key = (u.device, acceleration.joint_linear_tolerance)
                cached = getattr(self, "_joint_tolerance", None)
                if cached is None or cached[0] != key:
                    cached = self._joint_tolerance = (
                        key,
                        u.new_tensor(acceleration.joint_linear_tolerance),
                    )
                linear_tolerance = cached[1]
            else:
                linear_tolerance = u.new_tensor(acceleration.joint_linear_tolerance)
            secant = acceleration.joint_secant_relative

            def report(reason=None):
                value = {
                    "joint_iterations": len(history),
                    "joint_interface_max_ml": [item[0] for item in history],
                    "joint_mechanical_relative": [item[1] for item in history],
                    "joint_secant_updates": updates,
                }
                if reason is not None:
                    value["joint_failed"] = reason
                return value

            for _ in range(acceleration.joint_iterations):
                fluid.set_flow(u[4:7] * 1e-6)
                mechanical, residual_norm, scale = heart.mechanics.newton_correction(
                    dt,
                    pressure_load(u),
                    x,
                    tension,
                    boundary,
                    prepared_dynamics=prepared,
                    relative_tolerance=linear_tolerance,
                )
                x = mechanical.position
                if graph is not None:
                    interface, values = graph(_evaluate, u, x, residual_norm, scale)
                else:
                    interface, _ = _evaluate(
                        u, mechanical, None, predictor_leaflets=state.passive_valves
                    )
                    values = (
                        torch.stack(
                            (
                                interface.abs().max(),
                                residual_norm / scale,
                                torch.isfinite(interface).all().to(interface.dtype),
                                torch.isfinite(x).all().to(interface.dtype),
                            )
                        )
                        .detach()
                        .cpu()
                        .tolist()
                    )
                maximum, relative, finite_interface, finite_position = values
                history.append((maximum, relative))
                if not (finite_interface and finite_position):
                    return None, None, jacobian, report("not_finite")
                if previous is not None and previous[2] <= secant and relative <= secant:
                    # Secant update from two mechanically consistent samples.
                    step = u - previous[0]
                    change = interface - previous[1] - matrix @ step
                    matrix = matrix + change[:, None] * step[None] / step.square().sum().clamp_min(
                        1e-30
                    )
                    updates += 1
                if (
                    maximum <= acceleration.joint_interface_fraction * tolerance
                    and relative <= acceleration.joint_mechanical_relative
                ):
                    return u, x, matrix, report()
                if len(history) > 2 and maximum > 10 * history[0][0]:
                    return None, None, jacobian, report("diverged")
                previous = (u, interface, relative)
                u = u + torch.linalg.solve_ex(matrix, -interface, check_errors=False).result
            # Not converged within the budget: the latest iterate still seeds the
            # unchanged search, which decides acceptance.
            return u, x, matrix, report("iteration_budget")

        unknown = torch.cat((state.pressure_mmhg, old.flow_m3_s * 1e6))
        if aorta is not None:
            unknown = torch.cat((unknown, old_aortic_pressures))
        if pericardium is not None:
            unknown = torch.cat((unknown, old.pericardial_pressure_mmhg[None]))
        jacobian = self.jacobian
        joint_report = None
        if acceleration.joint_newton and jacobian is not None:
            with region("coarse_flow.joint_predictor"):
                seed, position, seed_jacobian, joint_report = _joint_predict(unknown, jacobian)
            if seed is not None:
                unknown, warm["position"], jacobian = seed, position, seed_jacobian
        residual, candidate = trial(unknown)
        cached_jacobian = jacobian is not None
        if jacobian is None:
            jacobian = refresh_jacobian(unknown, residual)
        # Outer interface decisions intentionally read one small acceptance vector;
        # all spatial, mechanical, cellular and Krylov work stays on CUDA.
        # Recovery restarts numerical interface trials from the same original
        # mechanics, leaflet and circulation histories; EP is not advanced again.
        interface = _solve_interface(
            trial,
            refresh_jacobian,
            unknown,
            residual,
            candidate,
            jacobian,
            iterations=self.options.iterations,
            tolerance=tolerance,
            mechanical_tolerance=heart.acceptance_tolerances.mechanical_relative,
            momentum_tolerance_mmhg=momentum_tolerance_mmhg,
            restart_cached=(
                cached_jacobian
                and getattr(self, "interface_recovery", "reference") == "cached_restart"
            ),
        )
        unknown, residual, candidate, jacobian, history = (
            interface.unknown,
            interface.residual,
            interface.candidate,
            interface.jacobian,
            interface.history,
        )
        recovery_blocks = interface.recovery_blocks
        # The selected candidate owns its returned arrays; later rejected probes
        # cannot replace accepted fluid/leaflet histories or diagnostics.
        if pericardium is not None:
            accepted_position = candidate["mechanical"].position
            heart.contact.update(accepted_position)
            candidate["valid"] = candidate["valid"] & pericardium.contact_valid(
                heart.contact, accepted_position
            )
        elif fixed_sac is not None:
            accepted_position = candidate["mechanical"].position
            heart.contact.update(accepted_position)
            candidate["valid"] = candidate["valid"] & fixed_sac.contact_valid(
                heart.contact, accepted_position
            )
        flags = torch.stack(
            (
                residual.abs().max(),
                candidate["valid"].to(residual),
                candidate["momentum_residual_pa"].abs().max(),
            )
        )
        if candidate["tricuspid_report"] is not None:
            flags[2] = torch.maximum(
                flags[2], candidate["tricuspid_report"]["maximum_substep_momentum_residual_pa"]
            )
        with region("coarse_flow.acceptance_read"):
            maximum, valid, momentum_error = host_list(flags)
        mechanical = candidate["mechanical"]
        activation, active_tension = heart.activation.evaluate(
            state.activation, dt, heart.stretch(mechanical.position), calcium
        )
        diagnostics = torch.cat(
            (
                candidate["diagnostic"],
                residual.abs().max()[None],
                electrical_residual[None],
                active_tension.max()[None],
            )
        )
        if (
            not valid
            or maximum > heart.acceptance_tolerances.cavity_volume_ml
            or momentum_error > momentum_tolerance_mmhg * MMHG_TO_PA
        ):
            self.last_rejected_report = {
                "residual": residual.detach().clone(),
                "unknown_pressure_mmhg_flow_ml_s": unknown.detach().clone(),
                "momentum_residual_pa_vector": candidate["momentum_residual_pa"].detach().clone(),
                "trials": trial_count,
                "valid": bool(valid),
                "maximum": maximum,
                "momentum_residual_pa": momentum_error,
                "passive_valve_gates": [
                    {
                        key: bool(report[key])
                        for key in ("finite", "converged", "admissible", "chord_route_admissible")
                    }
                    for report in candidate["reports"]
                ],
                "passive_valve_reports": [
                    {
                        key: (value.item() if value.numel() == 1 else None)
                        for key, value in report.items()
                        if isinstance(value, torch.Tensor)
                    }
                    for report in candidate["reports"]
                ],
                "hydraulic_gates": [
                    {
                        "area_valid": bool(area["hydraulic_area_valid"]),
                        "throat_converged": bool(report["converged"]),
                    }
                    for area, report in zip(
                        candidate["area_reports"], candidate["hydro_reports"], strict=True
                    )
                ],
                "jacobian_rebuilds": jacobian_rebuilds,
                "inner_refined_trials": inner["refined_trials"],
                "inner_refinement_passes": inner["passes"],
                "inner_unconverged_trials": inner["unconverged_trials"],
                "recovery_blocks": recovery_blocks,
                "interface_recovery_policy": getattr(self, "interface_recovery", "reference"),
                "cache_restarts": interface.cache_restarts,
                "cache_restart_reason": interface.cache_restart_reason,
                "discarded_attempt_residuals_ml": (
                    torch.cat([torch.stack(attempt) for attempt in interface.discarded_histories])
                    if interface.discarded_histories
                    else residual.new_empty((0, residual.numel()))
                )
                .detach()
                .clone(),
            }
            if pericardium is not None:
                sac_report = pericardium.report(
                    mechanical.position, unknown[pericardial_index], heart.contact
                )
                contact_diagnostics = {}
                for key, scalar in sac_report.items():
                    value = float(scalar)
                    contact_diagnostics[key] = value if np.isfinite(value) else None
                self.last_rejected_report["pericardial_space"] = contact_diagnostics
            sac_refusal = ""
            if fixed_sac is not None:
                sac_numbers = fixed_sac.report(mechanical.position, heart.contact)
                if float(sac_numbers.get("sac_crossed_area_exceeded", 0.0)):
                    sac_refusal = (
                        f"; SacCrossedAreaExceeded: crossed area fraction "
                        f"{float(sac_numbers['sac_crossed_area_fraction']):.4f} above the limit"
                    )
                self.last_rejected_report["fixed_sac"] = {
                    key: float(value) for key, value in sac_numbers.items()
                } | {
                    "contact_valid": bool(
                        fixed_sac.contact_valid(heart.contact, mechanical.position)
                    )
                }
            if candidate["tricuspid_report"] is not None:
                self.last_rejected_report["structural_tricuspid"] = {
                    key: value.detach().cpu().tolist() if isinstance(value, torch.Tensor) else value
                    for key, value in {
                        **candidate["tricuspid_area"],
                        **candidate["tricuspid_report"],
                    }.items()
                }
            raise InterfaceConvergenceError(
                f"Coarse fluid/valve interface failed: residual_ml={maximum:.6g}, "
                f"momentum_pa={momentum_error:.6g}, valid={bool(valid)}{sac_refusal}",
                diagnostics=diagnostics.detach().cpu().tolist(),
                trial_valid=valid,
            )
        self.jacobian = jacobian
        if area_coupling == "relaxed" and override_areas is not None:
            self._relaxed_area = override_areas.detach().clone()
        heart.last_coupling_residuals = torch.stack(history)[:, :4]
        heart.last_undamped_pressure_mmhg = unknown[:4].clone()
        heart.postdamping_volume_mismatch = candidate["volume_residual"].abs().max()
        heart.last_diagnostics = diagnostics
        heart.passive_valves.last_diagnostics = candidate["reports"]
        fluid_state = CoarseFlowState(
            candidate["coefficients"],
            candidate["flow"],
            candidate["energy"],
            None if pericardium is None else unknown[pericardial_index].detach().clone(),
            **(
                {}
                if wave is None
                else {
                    "aortic_wave_pressure_mmhg": candidate["aortic_wave"]["pressures_mmhg"]
                    .detach()
                    .clone(),
                    "aortic_wave_flow_ml_s": candidate["aortic_wave"]["flows_ml_s"]
                    .detach()
                    .clone(),
                }
            ),
        )
        old_energy_current = torch.stack(
            [
                0.5 * self.options.density_kg_m3 * (c @ op.stiffness @ c)
                for op, c in zip(ops, old.coefficients, strict=True)
            ]
        )
        wall_flux = torch.stack(
            [
                chamber.wall_volume_flux(mechanical.position, mechanical.velocity)
                for chamber in self.chambers
            ]
        )
        av, mv, pv = candidate["flow"].unbind()
        port_flux = torch.stack((av - mv, mv - pv))
        finite_volume_rate = (
            candidate["volumes_m3"][[0, 3]] - torch.stack([op.volume_m3 for op in ops])
        ) / dt
        self.last_report = {
            "interface_residual_ml": residual.detach().clone(),
            "trials": trial_count,
            "interface_jacobian_rebuilds": jacobian_rebuilds,
            "inner_refined_trials": inner["refined_trials"],
            "inner_refinement_passes": inner["passes"],
            "inner_unconverged_trials": inner["unconverged_trials"],
            "interface_recovery_blocks": recovery_blocks,
            "interface_recovery_policy": getattr(self, "interface_recovery", "reference"),
            "interface_cache_restarts": interface.cache_restarts,
            "interface_cache_restart_reason": interface.cache_restart_reason,
            "interface_discarded_attempt_residuals_ml": (
                torch.cat([torch.stack(attempt) for attempt in interface.discarded_histories])
                if interface.discarded_histories
                else residual.new_empty((0, residual.numel()))
            )
            .detach()
            .clone(),
            "flow_m3_s": candidate["flow"],
            "fluid_pressure_drop_pa": candidate["fluid_drop"],
            "leaflet_pressure_pa_mv_tv_av": candidate["leaflet_pressure"],
            **(
                {
                    "diagnostic_only_valves": list(diagnostic_only),
                    "reduced_valve_gates_mv_tv_av": candidate["valve_gates"],
                }
                if diagnostic_only
                else {}
            ),
            "kinetic_energy_j": candidate["energy"],
            "geometry_energy_change_j": old_energy_current - old.kinetic_energy_j,
            "endpoint_wall_flux_m3_s_lv_la": wall_flux,
            "endpoint_neumann_compatibility_m3_s_lv_la": wall_flux + port_flux,
            "discrete_volume_compatibility_m3_s_lv_la": finite_volume_rate + port_flux,
            "minimum_gram_eigenvalue": torch.stack([op.minimum_eigenvalue for op in ops]),
            "gram_asymmetry": torch.stack([op.gram_asymmetry for op in ops]),
            "effective_area_m2_av_mv": torch.stack(
                [a["effective_area_m2"] for a in candidate["area_reports"]]
            ),
            **(
                {
                    "raw_shell_area_m2_av_mv": torch.stack(
                        [
                            a.get(
                                "raw_shell_area_m2",
                                torch.full_like(a["effective_area_m2"], float("nan")),
                            )
                            for a in candidate["area_reports"]
                        ]
                    )
                }
                if override_areas is not None
                else {}
            ),
            "geometric_aperture_m2_av_mv": torch.stack(
                [a["geometric_aperture_m2"] for a in candidate["area_reports"]]
            ),
            "hydraulic_area_ceiling_m2_av_mv": torch.stack(
                [a["hydraulic_area_ceiling_m2"] for a in candidate["area_reports"]]
            ),
            "effective_area_saturated_av_mv": torch.stack(
                [a["effective_area_saturated"] for a in candidate["area_reports"]]
            ),
            "hydraulic_energy_error_j_av_mv": torch.stack(
                [r["frozen_inertance_energy_balance_error_j"] for r in candidate["hydro_reports"]]
            ),
            "accepted_flow_momentum_residual_pa_av_mv_pv": candidate["momentum_residual_pa"],
            "accepted_throat_energy_error_j_av_mv": candidate["actual_throat_energy_error_j"],
            "total_blood_volume_ml": candidate["circulation"][:8].sum(),
        }
        if aorta is not None:
            self.last_report["aortic_lumen"] = aorta.step_report(
                old_aortic_pressure,
                unknown[7] if wave is None else unknown[7 + wave.n],
                old_lumen_volume,
                candidate["aortic_volume_ml"],
                state.circulation,
                unknown[1],
                candidate["flow"][0] * 1e6,
                dt,
                heart.circulation.parameters,
            )
            if wave is not None:
                self.last_report["aortic_lumen"].update(
                    {
                        "wave_pressure_mmhg": candidate["aortic_wave"]["pressures_mmhg"],
                        "wave_flow_ml_s": candidate["aortic_wave"]["flows_ml_s"],
                        "wave_volume_ml": candidate["aortic_wave"]["volumes_ml"],
                        "wave_outflow_ml_s": candidate["aortic_wave"]["outflow_ml_s"],
                        "wave_segment_mass_residual_ml": residual[7 : 7 + wave.n],
                        "wave_node_pressure_mmhg": unknown[7 + wave.n],
                        "wave_node_residual_ml": residual[7 + wave.n],
                    }
                )
        if pericardium is not None:
            self.last_report["pericardial_space"] = pericardium.report(
                mechanical.position, unknown[pericardial_index], heart.contact
            )
        if fixed_sac is not None:
            self.last_report["fixed_sac"] = fixed_sac.report(mechanical.position, heart.contact)
        if candidate["right_report"] is not None:
            self._right_accepted_area = (
                right_areas["borda_effective_area_m2_tv_pv"].detach().clone()
            )
            self.last_report["leaflet_pressure_pa_mv_tv_av_pv"] = torch.cat(
                (candidate["leaflet_pressure"], candidate["pulmonary_leaflet_pressure"][None])
            )
            self.last_report["right_valve_shells"] = {
                **right_areas,
                **candidate["right_report"],
                "flow_m3_s_tv_pv": candidate["circulation"][9:11] * 1e-6,
            }
        if candidate["tricuspid_report"] is not None:
            self.last_report["structural_tricuspid"] = {
                **candidate["tricuspid_area"],
                **candidate["tricuspid_report"],
                "policy": self.identity["tricuspid_hydraulics"],
            }
        if world_raw_areas is not None:
            self.last_report["world_shell_hydraulic_areas"] = _world_area_report(
                world_raw_areas, override_areas, self.last_report, time_s=state.time_s, dt=dt
            )
        if area_coupling != "lagged" and override_areas is not None:
            self.last_report["override_area_coupling"] = area_coupling
            self.last_report["override_lagged_area_m2_av_mv"] = override_areas.detach().clone()
            if sensitivity is not None:
                self.last_report["override_area_sensitivity_m2_per_pa_av_mv"] = (
                    sensitivity.detach().clone()
                )
        self.last_operators = ops
        self.last_wp3_report = (
            None
            if joint_report is None
            else {
                **joint_report,
                "trial_interface_max_ml": torch.stack([value.abs().max() for value in history]),
            }
        )
        return CoupledState(
            mechanical,
            activation,
            candidate["circulation"],
            unknown[:4],
            state.time_s + dt,
            True,
            0.0,
            candidate["leaflets"],
            fluid_state,
        ), heart.last_diagnostics

    def export_arrays(self, state):
        result = {
            "fluid_flow_m3_s_av_mv_pv": state.coarse_flow.flow_m3_s,
            "fluid_kinetic_energy_j": state.coarse_flow.kinetic_energy_j,
        }
        if getattr(self, "pericardial_space", None) is not None:
            result["pericardial_pressure_mmhg"] = state.coarse_flow.pericardial_pressure_mmhg
            net = self.pericardial_space.volume_ml(state.mechanics.position)
            result["pericardial_fluid_volume_ml"] = net
            result["pericardial_gap_volume_ml"] = (
                net + self.pericardial_space.coronary_displacement_ml
            )
        if self.aortic_lumen is not None:
            volume = self.aortic_lumen.volume_ml(state.mechanics.position)
            result["aortic_lumen_volume_ml"] = volume
            result["aortic_lumen_pressure_mmhg"] = (
                self.aortic_lumen.pressure_mmhg(state.circulation[1], volume)
                if not isinstance(self.aortic_lumen, AorticWave)
                else self.aortic_lumen.volume_weighted_pressure_mmhg(
                    state.coarse_flow.aortic_wave_pressure_mmhg, state.mechanics.position
                )
            )
            if isinstance(self.aortic_lumen, AorticWave):
                result["aortic_wave_pressure_mmhg"] = state.coarse_flow.aortic_wave_pressure_mmhg
                result["aortic_wave_volume_ml"] = self.aortic_lumen.segment_volumes_ml(
                    state.mechanics.position
                )
                result["aortic_wave_flow_ml_s"] = state.coarse_flow.aortic_wave_flow_ml_s
        for name, coefficient in zip(("LV", "LA"), state.coarse_flow.coefficients, strict=True):
            result[f"fluid_{name}_potential_coefficients"] = coefficient
        return result

    def report(self):
        from cardioforger.core import host_reads

        # Host values of the report with one transfer per dtype group.
        names = (
            "structural_tricuspid",
            "right_valve_shells",
            "aortic_lumen",
            "pericardial_space",
            "fixed_sac",
        )
        flat = {("", key): value for key, value in (self.last_report or {}).items()}
        for name in names:
            if isinstance(flat.get(("", name)), dict):
                flat.update({(name, k): v for k, v in flat[("", name)].items()})
        values = host_reads.batched_tree(flat)
        report = {key: values[("", key)] for key in (self.last_report or {})}
        for name in names:
            if name in report:
                report[name] = {key: values[(name, key)] for key in report[name]}
        return report
