"""One communicating fluid volume between closed heart and deforming sac surfaces."""

import math

import torch

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.flow.coarse_flow_geometry import _closed_oriented, surface_geometry
from cardioforger.mechanics.boundary import cavity_volumes

SAC_VOLUME = 190
HEART_VOLUME = 191
SAC_WALL = 192
HEART_WALL = 193
SAC_MATERIAL = 43


class PericardialStartupError(RuntimeError):
    """The sealed-volume mechanical startup did not qualify."""


class InitialComplianceRamp:
    """Opt-in soft start of the sac: stiffness (and optionally contact penalty) rise to target.

    The sac shear and bulk moduli are multiplied by ``f(t) = f0 + (1 - f0) w(t / T)`` with the
    smoothstep ``w``; the contact penalty uses the same profile from its own start fraction.
    ``f`` is exactly one for ``t >= T``, when the prepared values are restored bit for bit.
    The factor depends only on time, so retries and resumes reproduce it.
    """

    KEYS = ("start_fraction", "duration_s", "contact_start_fraction")

    def __init__(self, configuration):
        unknown = set(configuration) - set(self.KEYS)
        if unknown:
            raise ValueError(f"Unknown initial compliance ramp keys {sorted(unknown)}")
        self.start_fraction = float(configuration["start_fraction"])
        self.duration_s = float(configuration["duration_s"])
        contact = configuration.get("contact_start_fraction")
        self.contact_start_fraction = None if contact is None else float(contact)
        fractions = [self.start_fraction] + (
            [] if self.contact_start_fraction is None else [self.contact_start_fraction]
        )
        if not all(math.isfinite(v) and 0 < v <= 1 for v in fractions):
            raise ValueError("Initial compliance start fractions must lie in (0, 1]")
        if not math.isfinite(self.duration_s) or self.duration_s <= 0:
            raise ValueError("Initial compliance ramp duration must be positive")
        self._applied = None
        self._base = None

    @property
    def identity(self):
        return {
            "start_fraction": self.start_fraction,
            "duration_s": self.duration_s,
            **(
                {}
                if self.contact_start_fraction is None
                else {"contact_start_fraction": self.contact_start_fraction}
            ),
            "profile": "smoothstep from the start fraction to one at the end of the window",
        }

    def factor(self, time_s, start_fraction=None):
        start = self.start_fraction if start_fraction is None else start_fraction
        s = min(max(float(time_s) / self.duration_s, 0.0), 1.0)
        return 1.0 if s >= 1.0 else start + (1.0 - start) * s * s * (3.0 - 2.0 * s)

    def apply(self, case, contact, mechanics, time_s):
        """Scale the sac moduli and contact penalty to time ``time_s``; return the factors."""
        sac = case.parameters[:, 10] == SAC_MATERIAL
        if self._base is None:
            self._base = (case.parameters[sac, 1:3].clone(), float(contact.alpha))
        stiffness = self.factor(time_s)
        penalty = (
            1.0
            if self.contact_start_fraction is None
            else self.factor(time_s, self.contact_start_fraction)
        )
        base, alpha = self._base
        case.parameters[sac, 1:3] = base if stiffness == 1.0 else base * stiffness
        contact.alpha = alpha if penalty == 1.0 else alpha * penalty
        if mechanics is not None and self._applied != (stiffness, penalty):
            # The Krylov solve is exact in the new operator; only reusable preconditioners
            # and recycled directions were built for the previous stiffness.
            mechanics.reset_linear_accelerators()
        self._applied = (stiffness, penalty)
        return stiffness, penalty


class PericardialSpace:
    """Pressure is a multiplier for total gap volume in the coupled interface.

    The two volume surfaces point outward from their own enclosed solids.
    Reflection caps close both volumes consistently. Physical pressure loads
    use only the actual inner sac and heart surfaces, including epicardial fat.
    Geometry preparation owns the vessel reflections and the reference film.
    """

    def __init__(self, case, added_fluid_ml=0.0, compliance_ramp=None):
        if not math.isfinite(added_fluid_ml) or added_fluid_ml < 0:
            raise ValueError("Added pericardial fluid must be finite and nonnegative")
        record = case.metadata.get("pericardial_sac")
        if not record or not record.get("deformable"):
            raise ValueError("Pericardial fluid requires a prepared deformable sac")
        required = (SAC_VOLUME, HEART_VOLUME, SAC_WALL, HEART_WALL)
        if any(not len(case.surfaces.get(label, ())) for label in required):
            raise ValueError("Pericardial fluid requires closed volumes and physical wall tags")
        reference = case.initial_position if case.initial_position is not None else case.nodes
        coordinates = reference.detach().cpu().numpy()
        self.surfaces = {label: case.surfaces[label] for label in (SAC_VOLUME, HEART_VOLUME)}
        remaining = {}
        for label, sign in ((SAC_VOLUME, 1), (HEART_VOLUME, -1), (SAC_WALL, -1), (HEART_WALL, 1)):
            for face in case.surfaces[label].detach().cpu().tolist():
                inversions = sum(face[i] > face[j] for i in range(3) for j in range(i + 1, 3))
                key = tuple(sorted(face))
                remaining[key] = remaining.get(key, 0) + sign * (-1) ** inversions
        if any(remaining.values()):
            raise ValueError(
                "Vessel reflection caps must cancel in the physical gap-volume gradient"
            )
        volumes = []
        for label in (SAC_VOLUME, HEART_VOLUME):
            triangles = self.surfaces[label].detach().cpu().numpy()
            _closed_oriented(triangles)
            volumes.append(surface_geometry(coordinates, triangles)["volume_m3"] * 1e6)
        self.prepared_gap_volume_ml = volumes[0] - volumes[1]
        # Triangle-only coronaries follow the heart and have no independent storage DOF.
        # Only their measured union outside the heart and inside the sac displaces film.
        self.coronary_displacement_ml = float(record.get("fixed_coronary_displacement_ml", 0.0))
        if not 0 <= self.coronary_displacement_ml < self.prepared_gap_volume_ml:
            raise ValueError("Fixed coronary displacement must leave a positive fluid volume")
        prepared_fluid_ml = self.prepared_gap_volume_ml - self.coronary_displacement_ml
        self.baseline_fluid_ml = float(record.get("baseline_fluid_ml", prepared_fluid_ml))
        if (
            not math.isfinite(self.baseline_fluid_ml)
            or self.baseline_fluid_ml <= 0
            or self.prepared_gap_volume_ml <= 0
        ):
            raise ValueError("Prepared sac must enclose a positive reference fluid film")
        self.added_fluid_ml = float(added_fluid_ml)
        self.target_volume_ml = self.baseline_fluid_ml + self.added_fluid_ml
        self.origin = reference[self.surfaces[HEART_VOLUME][0, 0]].detach().clone()
        self.sac_wall_nodes = torch.unique(case.surfaces[SAC_WALL])
        self.reference_wall_points = reference[self.sac_wall_nodes].detach()
        self.reference_pressure_mmhg = float(record.get("reference_pressure_mmhg", 0.0))
        self.initial_pressure_mmhg = float(
            record.get("initial_pressure_mmhg", self.reference_pressure_mmhg)
        )
        if not all(map(math.isfinite, (self.reference_pressure_mmhg, self.initial_pressure_mmhg))):
            raise ValueError("Pericardial reference and starting pressures must be finite")
        self.maximum_penetration_m = float(record.get("maximum_contact_penetration_m", 5e-5))
        if not math.isfinite(self.maximum_penetration_m) or self.maximum_penetration_m <= 0:
            raise ValueError("Pericardial contact penetration tolerance must be positive")
        ramp = (
            compliance_ramp
            if compliance_ramp is not None
            else record.get("initial_compliance_ramp")
        )
        self.compliance_ramp = None if ramp is None else InitialComplianceRamp(ramp)
        self.minimum_coverage = float(record.get("minimum_contact_coverage_fraction", 0.0))
        if not 0 <= self.minimum_coverage <= 1:
            raise ValueError("Pericardial contact coverage threshold must lie in [0, 1]")

    def validate_solid(self, case):
        """The mechanical sac is a moving passive solid, with the old pad removed."""
        material = case.parameters[:, 10]
        if 161 in case.surfaces or bool(((material == 60) | (material == 61)).any()):
            raise ValueError("Remove the old pericardial pad before preparing a deformable sac")
        sac = material == SAC_MATERIAL
        if not bool(sac.any()) or bool(case.parameters[sac, 0].any()):
            raise ValueError("A deformable sac requires native passive solid elements (43)")
        used = torch.zeros(len(case.nodes), dtype=torch.bool, device=case.nodes.device)
        used[case.cells[sac].reshape(-1)] = True
        wall = case.surfaces[SAC_WALL]
        if not bool(used[wall].all()) or bool(case.fixed[wall].all()):
            raise ValueError("The pressure-loaded sac wall must belong to the moving sac solid")

    def contact_boundary(self, case):
        """Build the same signed two-sided boundary for unloading and beat stepping."""
        from cardioforger.mechanics.sliding_contact import SlidingContactBoundary

        self.validate_solid(case)
        configuration = case.metadata["pericardial_sac"]
        reference = case.initial_position if case.initial_position is not None else case.nodes
        return SlidingContactBoundary(
            reference,
            case.surfaces[HEART_WALL],
            case.surfaces[SAC_WALL],
            fixed=case.fixed,
            alpha=float(configuration["contact_penalty_pa_per_m"]),
            max_distance=float(configuration["contact_search_m"]),
            force_mode="balanced",
        )

    @property
    def identity(self):
        return {
            "model": "deformable-sac-one-pressure-sealed-fluid-v1",
            "baseline_fluid_ml": self.baseline_fluid_ml,
            "added_pericardial_fluid_ml": self.added_fluid_ml,
            "target_fluid_ml": self.target_volume_ml,
            **(
                {"fixed_coronary_displacement_ml": self.coronary_displacement_ml}
                if self.coronary_displacement_ml
                else {}
            ),
            **(
                {}
                if self.compliance_ramp is None
                else {"initial_compliance_ramp": self.compliance_ramp.identity}
            ),
            "reference_pressure_mmhg": self.reference_pressure_mmhg,
            "initial_pressure_mmhg": self.initial_pressure_mmhg,
            "volume_surfaces_sac_heart": [SAC_VOLUME, HEART_VOLUME],
            "traction_surfaces_sac_heart": [SAC_WALL, HEART_WALL],
            "contact": "signed frictionless penalty at the closest moving triangle feature",
            "maximum_contact_penetration_m": self.maximum_penetration_m,
            "minimum_contact_coverage_fraction": self.minimum_coverage,
            "fluid": "one sealed communicating incompressible volume, no fluid elements",
        }

    def volume_ml(self, position):
        volumes = cavity_volumes(
            position,
            self.surfaces,
            (SAC_VOLUME, HEART_VOLUME),
            reference=self.origin,
        )
        return (volumes[0] - volumes[1]) * 1e6 - self.coronary_displacement_ml

    def residual_ml(self, position):
        return self.volume_ml(position) - self.target_volume_ml

    def pressure_loads(self, pressure_mmhg):
        pressure_pa = (pressure_mmhg - self.reference_pressure_mmhg) * MMHG_TO_PA
        return {SAC_WALL: pressure_pa, HEART_WALL: -pressure_pa}

    def contact_valid(self, contact, position):
        gap, active = contact.signed_gaps(position)
        coverage = active.to(gap.dtype).mean()
        return (
            active.any()
            & (coverage >= self.minimum_coverage)
            & (gap.masked_fill(~active, 0) >= -self.maximum_penetration_m).all()
        )

    def prepare_equilibrium(
        self, mechanics, state, dt, loads, tension, contact, tolerances, *, pressure_seed=None
    ):
        """Enforce the same volume constraint before constructing accepted time history."""
        prepared = mechanics.prepare_dynamics(state, dt, tension)
        pressure = torch.as_tensor(
            self.initial_pressure_mmhg if pressure_seed is None else pressure_seed,
            dtype=state.position.dtype,
            device=state.position.device,
        )
        if pressure.shape != () or not bool(torch.isfinite(pressure)):
            raise ValueError("Pericardial startup pressure seed must be a finite scalar")
        position = None

        def trial(trial_pressure, initial_position):
            mechanical, diagnostics = mechanics.advance(
                state,
                dt,
                {**loads, **self.pressure_loads(trial_pressure)},
                tension=tension,
                boundary=contact,
                prepared_dynamics=prepared,
                initial_position=initial_position,
            )
            residual = self.residual_ml(mechanical.position)
            valid = (
                torch.isfinite(diagnostics).all()
                & torch.isfinite(residual)
                & (diagnostics[0] <= tolerances.mechanical_relative)
                & (diagnostics[1] > 0)
            )
            if not bool(valid):
                raise PericardialStartupError("Pericardial startup mechanical equilibrium failed")
            return mechanical, diagnostics, residual

        perturbation = 0.05  # mmHg, as in the subsequent interface Jacobian
        for _ in range(8):
            mechanical, diagnostics, residual = trial(pressure, position)
            position = mechanical.position
            if bool(residual.abs() <= tolerances.cavity_volume_ml):
                if not bool(self.contact_valid(contact, position)):
                    raise PericardialStartupError("Pericardial startup contact failed its gate")
                return mechanical, diagnostics, pressure

            _, _, probe = trial(pressure + perturbation, position)
            compliance = (probe - residual) / perturbation
            if not bool(torch.isfinite(compliance) & (compliance > 0)):
                raise PericardialStartupError(
                    "Pericardial startup gap lacks positive tangent compliance"
                )
            pressure = pressure - residual / compliance
        raise PericardialStartupError("Pericardial startup could not close its sealed fluid volume")

    def report(self, position, pressure_mmhg, contact=None):
        volume = self.volume_ml(position)
        result = {
            "pressure_mmhg": pressure_mmhg,
            "gap_volume_ml": volume + self.coronary_displacement_ml,
            "fluid_volume_ml": volume,
            "target_volume_ml": self.target_volume_ml,
            "volume_residual_ml": volume - self.target_volume_ml,
            "maximum_inner_sac_displacement_mm": torch.linalg.vector_norm(
                position[self.sac_wall_nodes] - self.reference_wall_points, dim=1
            ).max()
            * 1e3,
        }
        if contact is not None:
            gap, active = contact.signed_gaps(position)
            result["minimum_matched_gap_mm"] = gap.masked_fill(~active, float("inf")).min() * 1000
            result["matched_contact_fraction"] = active.to(gap.dtype).mean()
            result["penetrating_contact_fraction"] = (active & (gap < 0)).to(gap.dtype).mean()
        return result
