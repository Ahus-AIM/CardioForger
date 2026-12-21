"""Uniform-pressure aortic lumen on an explicit fitted wall and port disks."""

import math

import torch

from cardioforger.coupling.circulation import MMHG_TO_PA
from cardioforger.flow.coarse_flow_geometry import _closed_oriented, surface_geometry
from cardioforger.mechanics.boundary import cavity_volumes

WALL = 175
VALVE_DISK = 173
OUTLET_DISK = 176
OSTIUM_DISKS = 188  # coronary ostia: cell-less port disks closing the lumen like the outlet


class AorticLumen:
    """Place measured wall storage and residual systemic compliance at one pressure.

    The CT phase is taken as loaded at the declared reference pressure. Use
    incremental follower traction there, on the real wall only. The port disks
    move with their rings and close the control volume for mass accounting.
    """

    def __init__(self, case, parameters, reference_pressure_mmhg, wall_compliance_ml_per_mmhg):
        original = parameters["SysArtCompli"]
        if not all(
            math.isfinite(v) for v in (reference_pressure_mmhg, wall_compliance_ml_per_mmhg)
        ):
            raise ValueError("Aortic lumen calibration values must be finite")
        if reference_pressure_mmhg <= 0 or not 0 < wall_compliance_ml_per_mmhg < original:
            raise ValueError(
                "Require positive reference pressure and wall compliance below SysArtCompli"
            )
        required = (WALL, VALVE_DISK, OUTLET_DISK)
        if case.initial_position is None or any(
            not len(case.surfaces.get(label, ())) for label in required
        ):
            raise ValueError(
                "Aortic coupling requires a loaded geometry and explicit aortic wall and port disks"
            )
        # Surface 173 faces out of the LV. Reverse its winding for the aortic cavity.
        wall, inlet, outlet = (case.surfaces[label] for label in required)
        ostia = case.surfaces.get(OSTIUM_DISKS)
        self.ostium_disks = 0 if ostia is None else len(ostia)
        parts = (wall, inlet.flip(1), outlet) + (
            () if ostia is None or not len(ostia) else (ostia,)
        )
        faces = torch.cat(parts)
        triangles = faces.detach().cpu().numpy()
        _closed_oriented(triangles)
        reference = case.initial_position.detach().cpu().numpy()
        self.reference_volume_ml = surface_geometry(reference, triangles)["volume_m3"] * 1e6
        self.reference_pressure_mmhg = reference_pressure_mmhg
        self.wall_compliance_ml_per_mmhg = wall_compliance_ml_per_mmhg
        self.downstream_compliance_ml_per_mmhg = original - wall_compliance_ml_per_mmhg
        self.downstream_reference_volume_ml = (
            parameters["SysArtVolumeUnstr"]
            + original * reference_pressure_mmhg
            - self.reference_volume_ml
        )
        if self.downstream_reference_volume_ml <= 0:
            raise ValueError(
                "Reference aortic lumen exceeds the systemic arterial volume allocation"
            )
        self.surfaces = {WALL: faces}

    @property
    def identity(self):
        return {
            "model": "uniform-pressure-fitted-aortic-lumen-v1",
            "surfaces_wall_lv_disk_distal_disk": [WALL, VALVE_DISK, OUTLET_DISK],
            **(
                {"ostium_port_disks": [OSTIUM_DISKS], "ostium_disk_triangles": self.ostium_disks}
                if self.ostium_disks
                else {}
            ),
            "reference_pressure_mmhg": self.reference_pressure_mmhg,
            "reference_lumen_volume_ml": self.reference_volume_ml,
            "reference_wall_compliance_ml_per_mmhg": self.wall_compliance_ml_per_mmhg,
            "downstream_compliance_ml_per_mmhg": self.downstream_compliance_ml_per_mmhg,
            "downstream_reference_volume_ml": self.downstream_reference_volume_ml,
            "pressure_traction": "incremental transmural follower pressure on the inner wall",
            "arterial_pressure_integration": "endpoint valve balance, midpoint peripheral runoff",
        }

    def volume_ml(self, position):
        return (
            cavity_volumes(
                position, self.surfaces, (WALL,), reference=position[self.surfaces[WALL][0, 0]]
            )[0]
            * 1e6
        )

    def pressure_load_pa(self, pressure_mmhg):
        return (pressure_mmhg - self.reference_pressure_mmhg) * MMHG_TO_PA

    def pressure_mmhg(self, arterial_volume_ml, lumen_volume_ml):
        return (
            self.reference_pressure_mmhg
            + (arterial_volume_ml - lumen_volume_ml - self.downstream_reference_volume_ml)
            / self.downstream_compliance_ml_per_mmhg
        )

    def downstream_volume_ml(self, pressure_mmhg):
        return self.downstream_reference_volume_ml + self.downstream_compliance_ml_per_mmhg * (
            pressure_mmhg - self.reference_pressure_mmhg
        )

    def step_report(
        self,
        old_pressure,
        pressure,
        old_volume,
        volume,
        old_state,
        atrial_pressure,
        valve_flow,
        dt,
        parameters,
    ):
        """Independent closed-form runoff ledger for the held midpoint pressure."""
        p = parameters
        arterial_pressure = (old_pressure + pressure) / 2
        venous_pressure = (old_state[2] - p["SysVenVolumeUnstr"]) / p["SysVenCompli"]
        arterial_conductance = 1 / p["SysPerResist"]
        venous_conductance = 1 / p["SysVenResist"]
        conductance = arterial_conductance + venous_conductance
        rate = conductance / p["SysVenCompli"]
        equilibrium = (
            arterial_pressure * arterial_conductance + atrial_pressure * venous_conductance
        ) / conductance
        mean_venous_pressure = equilibrium + (venous_pressure - equilibrium) * (
            -math.expm1(-rate * dt) / (rate * dt)
        )
        runoff = (arterial_pressure - mean_venous_pressure) * arterial_conductance
        downstream_storage = self.downstream_compliance_ml_per_mmhg * (pressure - old_pressure) / dt
        outflow = runoff + downstream_storage
        volume_rate = (volume - old_volume) / dt
        return {
            "pressure_mmhg": pressure,
            "incremental_wall_pressure_pa": self.pressure_load_pa(pressure),
            "volume_ml": volume,
            "volume_rate_ml_s": volume_rate,
            "inflow_ml_s": valve_flow,
            "outflow_ml_s": outflow,
            "peripheral_runoff_ml_s": runoff,
            "downstream_storage_ml_s": downstream_storage,
            "mass_residual_ml": (volume_rate - valve_flow + outflow) * dt,
        }
