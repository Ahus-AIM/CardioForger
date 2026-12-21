"""Segmented wave aortic lumen: N segment pressures on the fitted wall (experimental).

The uniform lumen (``aortic_lumen.py``) loads the whole wall 175 with one pressure, so every
segment distends at the same instant (infinite pulse-wave speed). Here the lumen between the valve
disk 173 and the distal disk 176 is cut into N segments along its centerline (prepared once from the
mesh by ``ct_mesh.aortic_wave``). Segment i has a pressure ``p_i`` on its wall faces and a closed
geometric volume ``V_i(x)``; the segment volumes sum exactly to the closed lumen volume. Between
segments flows ``q_i`` obey a lumped momentum balance (inertance rho*ds/A, Poiseuille resistance),
integrated by backward Euler and eliminated in closed form, so the interface unknowns are the N
pressures and the downstream node pressure. Segment i obeys
``V_i^{n+1} - V_i^n = dt (q_{i-1} - q_i)``: ``q_0`` is the aortic valve flow and
``q_N = (p_N - p_c) / Z_c`` the flow through the characteriztic impedance
``Z_c = rho c_N / A_N`` of the last segment (``c_N`` from its prepared wall compliance) into the
downstream node ``p_c``. That node carries the lumped downstream compliance and the peripheral
runoff through ``R_peripheral - Z_c`` (the total systemic resistance is preserved). Its equation is
the uniform model's ``S = V_aorta + V_downstream(p_c)``; the sum of all equations is the uniform
one. The wave speed follows from the 3D wall's own distensibility and the blood inertance
(Bramwell-Hill, c = sqrt(A / (rho dA/dp))). Arch branches are lumped onto the segment of their
junction; no convective term.
"""

import hashlib
import math

import numpy as np
import torch

from cardioforger.core.hashing import file_sha256
from cardioforger.coupling.aortic_lumen import WALL, AorticLumen
from cardioforger.coupling.circulation import MMHG_TO_PA

SEGMENT_LABEL_BASE = 175000  # virtual surface labels of the segment walls (faces of 175)
BLOOD_VISCOSITY_PA_S = 3.5e-3  # Poiseuille floor of the segment resistance, a declared constant
MAXIMUM_IMPEDANCE_FRACTION = 0.5  # Z_c / R_peripheral above this is refused (physiological: <~0.25)
GEOMETRY_KEYS = (
    "group",
    "n_wall",
    "faces_sha256",
    "segment_length_m",
    "area_m2",
    "segment_compliance_ml_per_mmhg",
    "cap_a",
    "cap_b",
    "cap_group",
    "cap_component",
    "component_vertex_component",
    "component_vertex",
)


def faces_sha256(faces):
    return hashlib.sha256(np.ascontiguousarray(faces, dtype=np.int64).tobytes()).hexdigest()


class AorticWave(AorticLumen):
    """N segment pressures on the aortic wall with exact per-segment mass conservation."""

    def __init__(
        self,
        case,
        parameters,
        reference_pressure_mmhg,
        wall_compliance_ml_per_mmhg,
        geometry_path,
        density_kg_m3,
        viscosity_pa_s=BLOOD_VISCOSITY_PA_S,
    ):
        super().__init__(case, parameters, reference_pressure_mmhg, wall_compliance_ml_per_mmhg)
        faces = self.surfaces[WALL]
        device = faces.device
        data = np.load(geometry_path, allow_pickle=False)
        missing = [key for key in GEOMETRY_KEYS if key not in data.files]
        if missing:
            raise ValueError(f"Aortic wave geometry lacks {missing}")
        if str(data["faces_sha256"]) != faces_sha256(faces.cpu().numpy()):
            raise ValueError("Aortic wave geometry was prepared for other lumen faces")
        self.geometry_path = str(geometry_path)
        self.geometry_sha256 = file_sha256(geometry_path)
        self.n = n = len(data["segment_length_m"])
        group = np.asarray(data["group"], np.int64)
        n_wall = int(data["n_wall"])
        if len(group) != len(faces) or n_wall != len(case.surfaces[WALL]) or n < 2:
            raise ValueError("Aortic wave geometry does not match the lumen faces")
        if sorted(set(group.tolist())) != list(range(n)):
            raise ValueError("Every aortic wave segment needs faces")
        wall_group = torch.as_tensor(group[:n_wall], device=device)
        self.labels = tuple(SEGMENT_LABEL_BASE + i for i in range(n))
        for i, label in enumerate(self.labels):
            segment = case.surfaces[WALL][wall_group == i]
            if not len(segment):
                raise ValueError(f"Aortic wave segment {i} has no wall faces")
            case.surfaces[label] = segment
        self.faces = faces
        index = {"dtype": torch.int64, "device": device}
        self.group = torch.as_tensor(group, **index)
        self.cap_a = torch.as_tensor(data["cap_a"], **index)
        self.cap_b = torch.as_tensor(data["cap_b"], **index)
        self.cap_group = torch.as_tensor(data["cap_group"], **index)
        self.cap_component = torch.as_tensor(data["cap_component"], **index)
        self.cv_component = torch.as_tensor(data["component_vertex_component"], **index)
        self.cv_vertex = torch.as_tensor(data["component_vertex"], **index)
        self.components = int(self.cv_component.max()) + 1
        self.cv_count = torch.bincount(self.cv_component, minlength=self.components).to(
            torch.float64
        )
        ds = np.asarray(data["segment_length_m"], np.float64)
        area = np.asarray(data["area_m2"], np.float64)
        if not (
            np.isfinite(ds).all()
            and np.isfinite(area).all()
            and (ds > 0).all()
            and (area > 0).all()
        ):
            raise ValueError("Aortic wave segment lengths and areas must be positive")
        compliance = np.asarray(data["segment_compliance_ml_per_mmhg"], np.float64)
        if len(compliance) != n or not (np.isfinite(compliance).all() and (compliance > 0).all()):
            raise ValueError("Aortic wave segment compliances must be positive, one per segment")
        self.segment_compliance_ml_per_mmhg = compliance
        self.density_kg_m3 = float(density_kg_m3)
        self.viscosity_pa_s = float(viscosity_pa_s)
        self.segment_length_m, self.area_m2 = ds, area
        # Characteriztic impedance of the last segment: Z_c = rho c / A with c^2 = A ds / (rho C)
        # (Bramwell-Hill), so Z_c = sqrt(rho ds / (A C)); here in mmHg s / mL.
        self.wave_speed_m_s = np.sqrt(
            area * ds / (self.density_kg_m3 * compliance * 1e-6 / MMHG_TO_PA)
        )
        impedance = self.density_kg_m3 * self.wave_speed_m_s[-1] / area[-1]  # Pa s / m^3
        self.characteristic_impedance_mmhg_s_ml = impedance * 1e-6 / MMHG_TO_PA
        peripheral = parameters["SysPerResist"]
        if self.characteristic_impedance_mmhg_s_ml > MAXIMUM_IMPEDANCE_FRACTION * peripheral:
            raise ValueError(
                f"Characteristic impedance {self.characteristic_impedance_mmhg_s_ml:.3g} is not "
                f"well below the peripheral resistance {peripheral:.3g} mmHg s/mL"
            )
        self.peripheral_resistance_mmhg_s_ml = peripheral - self.characteristic_impedance_mmhg_s_ml
        self.transit_time_s = float((ds / self.wave_speed_m_s).sum())
        half = ds / (2 * area)
        inertance = self.density_kg_m3 * (half[:-1] + half[1:])  # Pa s^2 / m^3
        resistance = (
            8
            * math.pi
            * self.viscosity_pa_s
            * (ds[:-1] / (2 * area[:-1] ** 2) + ds[1:] / (2 * area[1:] ** 2))
        )
        self.inertance_np, self.resistance_np = inertance, resistance
        real = {"dtype": torch.float64, "device": device}
        self.inertance = torch.as_tensor(inertance, **real)
        self.resistance = torch.as_tensor(resistance, **real)

    @property
    def unknown_count(self):
        return self.n + 1  # segment pressures and the downstream node pressure

    @property
    def identity(self):
        base = super().identity
        return {
            **base,
            "model": "segmented-wave-fitted-aortic-lumen-v2",
            "segments": self.n,
            "geometry_sha256": self.geometry_sha256,
            "density_kg_m3": self.density_kg_m3,
            "viscosity_pa_s": self.viscosity_pa_s,
            "segment_length_m": [float(v) for v in self.segment_length_m],
            "segment_area_m2": [float(v) for v in self.area_m2],
            "segment_compliance_ml_per_mmhg": [
                float(v) for v in self.segment_compliance_ml_per_mmhg
            ],
            "outlet": "characteristic impedance Z_c = rho c_N / A_N, downstream node behind it; "
            "peripheral resistance reduced by Z_c, total systemic resistance preserved",
            "characteristic_impedance_mmhg_s_ml": float(self.characteristic_impedance_mmhg_s_ml),
            "peripheral_resistance_mmhg_s_ml": float(self.peripheral_resistance_mmhg_s_ml),
            "pressure_traction": "incremental follower pressure of each segment on its wall faces",
            "segment_flows": "backward-Euler inertance and Poiseuille momentum, closed form",
            "branches": "lumped onto the segment of their junction",
        }

    # ------------------------------------------------------------------ geometry
    def segment_volumes_ml(self, position):
        """Closed per-segment volumes (mL): face groups plus cap fans on the interfaces."""
        x = position
        origin = x[self.faces[0, 0]]
        a, b, c = (x[self.faces[:, k]] - origin for k in range(3))
        determinant = (a * torch.linalg.cross(b, c)).sum(1) / 6
        out = torch.zeros(self.n, dtype=x.dtype, device=x.device).index_add_(
            0, self.group, determinant
        )
        centre = torch.zeros(self.components, 3, dtype=x.dtype, device=x.device).index_add_(
            0, self.cv_component, x[self.cv_vertex]
        )
        centre = centre / self.cv_count[:, None].to(x.dtype) - origin
        pb, pa, pc = x[self.cap_b] - origin, x[self.cap_a] - origin, centre[self.cap_component]
        cap = (pb * torch.linalg.cross(pa, pc)).sum(1) / 6
        return out.index_add_(0, self.cap_group, cap) * 1e6

    # ------------------------------------------------------------------ loads and state
    def pressure_loads_pa(self, pressures_mmhg):
        return {
            label: (pressures_mmhg[i] - self.reference_pressure_mmhg) * MMHG_TO_PA
            for i, label in enumerate(self.labels)
        }

    def initial_state(self, circulation_state, position):
        """Uniform pressure of the uniform model (from S and the geometry) and rest flows."""
        pressure = self.pressure_mmhg(circulation_state[1], self.volume_ml(position))
        return pressure.expand(self.n).clone(), pressure.new_zeros(self.n - 1)

    def volume_weighted_pressure_mmhg(self, pressures_mmhg, position):
        volumes = self.segment_volumes_ml(position)
        return (pressures_mmhg * volumes).sum() / volumes.sum()

    # ------------------------------------------------------------------ interface equations
    def interface_flows_ml_s(self, pressures_mmhg, old_flows_ml_s, dt):
        """Segment-to-segment flows by backward-Euler momentum, closed form."""
        drop = (pressures_mmhg[:-1] - pressures_mmhg[1:]) * MMHG_TO_PA
        q_old = old_flows_ml_s * 1e-6
        inertia = self.inertance / dt
        return (inertia * q_old + drop) / (inertia + self.resistance) * 1e6

    def outflow_ml_s(self, last_pressure, node_pressure):
        """Flow through the characteriztic impedance into the downstream node (mL/s)."""
        return (last_pressure - node_pressure) / self.characteristic_impedance_mmhg_s_ml

    def residual_ml(self, volumes_ml, old_volumes_ml, inflow_ml_s, flows_ml_s, outflow_ml_s, dt):
        q = torch.cat((inflow_ml_s.reshape(1), flows_ml_s, outflow_ml_s.reshape(1)))
        return volumes_ml - old_volumes_ml - dt * (q[:-1] - q[1:])
