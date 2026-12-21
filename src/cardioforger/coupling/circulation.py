"""Device-resident 17-state whole-heart dynamic-valve circulation.

GPL-3.0 port of KIT-IBT/CardioMechanics CBCircWholeHeartValvesDynamic.cpp
and CBCircModel.hpp at e8858d781ce12af1fca093a81a0a06522ad738bd.
Volumes are ml, pressures mmHg, time seconds, and flows ml/s. Chamber
pressures are external mechanical trial inputs: this module alone does not
solve the pressure/volume coupling problem.
"""

import torch

from cardioforger.core.settings_tree import read_settings
from cardioforger.coupling.right_shell_methods import (
    DEFAULT_RIGHT_SHELL_INTEGRATOR,
    RIGHT_SHELL_INTEGRATORS,
)
from cardioforger.mechanics.boundary import CAVITY_ORDER

MMHG_TO_PA = 133.322  # Exact conversion constant used by the upstream plugin.
NATIVE_VALVE_INERTIA_COEFFICIENT = 6.28  # Upstream inertia = coefficient * density / sqrt(area).
STATE_NAMES = (
    "LvVolume",
    "SysArtVolume",
    "SysVenVolume",
    "RaVolume",
    "RvVolume",
    "PulArtVolume",
    "PulVenVolume",
    "LaVolume",
    "SysArtFlow",
    "RavFlow",
    "PulArtFlow",
    "LavFlow",
    "SysArtValveState",
    "RavValveState",
    "PulArtValveState",
    "LavValveState",
    "StrokeVolumeDiff",
)
CAVITY_NAMES = ("Lv", "Ra", "Rv", "La")
CAVITY_VOLUME_INDICES = (0, 3, 4, 7)


# A circulation state has just 17 scalars. One CUDA thread integrates all adaptive Tsit5
# stages in registers instead of dispatching thousands of tiny tensor kernels.
# Independent mechanical trial states can be evaluated without a host roundtrip.
_RATES_CUDA = r"""
__device__ void rates(const double *s, const double *ch, const double *p, double *r) {
    const double sa=(s[1]-p[3])/p[2], sv=(s[2]-p[7])/p[6];
    const double pa=(s[5]-p[10])/p[9], pv=(s[6]-p[14])/p[13];
    const double sp=(sa-sv)/p[4], vs=(sv-ch[1])/p[5];
    const double pp=(pa-pv)/p[11], vp=(pv-ch[3])/p[12];
    r[0]=s[11]-s[8]; r[1]=s[8]-sp; r[2]=sp-vs; r[3]=vs-s[9];
    r[4]=s[9]-s[10]; r[5]=s[10]-pp; r[6]=pp-vp; r[7]=vp-s[11];
    const double dp[4]={ch[0]-sa,ch[1]-ch[2],ch[2]-pa,ch[3]-ch[0]};
    const double resistance[4]={p[1],0.,p[8],0.};
    for(int i=0;i<4;++i){
        const double *v=p+15+5*i;
        const double z=s[12+i], q=s[8+i];
        const double index=(v[0]-v[1])*z+v[1];
        const double area=v[2]*index/(1.-index);
        r[8+i]=0.;
        if(area>5e-3){
            const double inertia=6.28*p[0]/sqrt(area);
            const double borda=p[0]/(2.*area*area);
            r[8+i]=(dp[i]-resistance[i]*q-borda*q*fabs(q))/inertia;
        }
        r[12+i]=dp[i]>0. ? (1.-z)*v[3]*dp[i] : z*v[4]*dp[i];
    }
    r[16]=s[8]-s[10];
}
"""


class WholeHeartCirculation:
    def __init__(
        self,
        settings,
        device="cuda:0",
        systemic_venous_resistance=None,
        right_valve_inertia_coefficient=NATIVE_VALVE_INERTIA_COEFFICIENT,
        *,
        right_shell_integrator=DEFAULT_RIGHT_SHELL_INTEGRATOR,
    ):
        root = read_settings(settings)
        circ = root.find("Plugins/Circulation/Circs/Circ_1")
        if circ is None or circ.findtext("Type", "").strip() != "CircWholeHeartValvesDynamic":
            raise ValueError("settings must select CircWholeHeartValvesDynamic")
        unit = root.find("Plugins/Circulation")
        if (
            unit.findtext("PressureUnit", "").strip() != "mmHg"
            or unit.findtext("VolumeUnit", "").strip() != "ml"
        ):
            raise ValueError("this circulation interface requires configured mmHg and ml units")
        self.device = torch.device(device)
        if right_shell_integrator not in RIGHT_SHELL_INTEGRATORS:
            raise ValueError(f"Unknown right-shell integrator: {right_shell_integrator}")
        if right_shell_integrator != DEFAULT_RIGHT_SHELL_INTEGRATOR and self.device.type != "cuda":
            raise ValueError("Alternative right-shell integrators require CUDA")
        self._right_shell_integrator = right_shell_integrator
        self.parameters = {node.tag: float(node.text) for node in circ.find("CircParameters")}
        if systemic_venous_resistance is not None:
            self.parameters["SysVenResist"] = float(systemic_venous_resistance)
        self.systemic_venous_resistance_override = systemic_venous_resistance
        self.nominal_systemic_peripheral_resistance = self.parameters["SysPerResist"]
        self.right_valve_inertia_coefficient = float(right_valve_inertia_coefficient)
        initial = circ.find("InitialConditions")
        self.initial_conditions = {node.tag: float(node.text) for node in initial}
        self.total_volume_ml = self.initial_conditions["TotalVolume"]
        self.max_step_s = float(circ.findtext("MaxIntegrationTimeStep", "0.0001"))
        if self.max_step_s <= 0:
            raise ValueError("MaxIntegrationTimeStep must be positive")
        self.surface_ids = tuple(
            int(circ.findtext(f"Cavities/{name}Surface")) for name in CAVITY_NAMES
        )
        if self.surface_ids != CAVITY_ORDER:
            # The chamber volumes are read from CAVITY_ORDER (LV, RA, RV, LA): other surface ids
            # here would load every chamber with another chamber's pressure.
            raise ValueError(
                f"The settings' cavity surfaces (LV, RA, RV, LA) {self.surface_ids} must be "
                f"{CAVITY_ORDER}, the order of the chamber volumes"
            )
        self.initial_pressures_mmhg = torch.tensor(
            [self.initial_conditions.get(name + "Pressure", 0.0) for name in CAVITY_NAMES],
            dtype=torch.float64,
            device=self.device,
        )
        self.device = self.initial_pressures_mmhg.device
        self._volume_indices = torch.tensor(CAVITY_VOLUME_INDICES, device=self.device)
        self._cuda_kernel = None

        if self.device.type == "cuda":
            keys = [
                "BloodDensity",
                "SysArtResist",
                "SysArtCompli",
                "SysArtVolumeUnstr",
                "SysPerResist",
                "SysVenResist",
                "SysVenCompli",
                "SysVenVolumeUnstr",
                "PulArtResist",
                "PulArtCompli",
                "PulArtVolumeUnstr",
                "PulPerResist",
                "PulVenResist",
                "PulVenCompli",
                "PulVenVolumeUnstr",
            ]
            keys += [
                name + "Valve" + suffix
                for name in ("SysArt", "Rav", "PulArt", "Lav")
                for suffix in ("Max", "Min", "AreaRef", "RateOpening", "RateClosing")
            ]
            self._cuda_keys = keys
            self._cuda_parameters = torch.tensor(
                [self.parameters[key] for key in keys], device=self.device, dtype=torch.float64
            )

    def set_systemic_peripheral_resistance(self, value):
        """Peripheral runoff resistance (mmHg s/mL) behind the aortic wave lumen's series impedance.

        The nominal (settings) value stays in ``nominal_systemic_peripheral_resistance``."""
        if not 0 < value <= self.nominal_systemic_peripheral_resistance:
            raise ValueError("The peripheral resistance must be positive and not above nominal")
        self.parameters["SysPerResist"] = float(value)
        if self.device.type == "cuda":
            self._cuda_parameters[self._cuda_keys.index("SysPerResist")] = float(value)

    @property
    def right_shell_integrator(self):
        return self._right_shell_integrator

    def _check(self, tensor, size, name):
        if tensor.shape != (size,) or tensor.device != self.device or tensor.dtype != torch.float64:
            raise ValueError(f"{name} must be float64, shape ({size},), on {self.device}")

    def initial_state(self, cavity_volumes_ml):
        """Initialize using measured chamber volumes in LV, RA, RV, LA order."""
        volumes = torch.as_tensor(cavity_volumes_ml, dtype=torch.float64, device=self.device)
        self._check(volumes, 4, "cavity_volumes_ml")
        state = torch.tensor(
            [self.initial_conditions.get(key, 0.0) for key in STATE_NAMES],
            device=self.device,
            dtype=torch.float64,
        )
        state[self._volume_indices] = volumes
        # The systemic venous compartment balances the configured total blood volume.
        state[2] = self.total_volume_ml - (state[:2].sum() + state[3:8].sum())
        return state

    def cavity_volumes(self, state):
        self._check(state, 17, "state")
        return state[self._volume_indices]

    def pressure_pa_by_surface(self, pressures_mmhg):
        self._check(pressures_mmhg, 4, "pressures_mmhg")
        return {
            surface: pressures_mmhg[i] * MMHG_TO_PA for i, surface in enumerate(self.surface_ids)
        }

    def algebraics(self, state, pressures_mmhg):
        """Return upstream result order: eight pressures then four peripheral flows."""
        self._check(state, 17, "state")
        self._check(pressures_mmhg, 4, "pressures_mmhg")
        p = self.parameters
        lv, ra, rv, la = pressures_mmhg.unbind()
        sa = (state[1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"]
        sv = (state[2] - p["SysVenVolumeUnstr"]) / p["SysVenCompli"]
        pa = (state[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
        pv = (state[6] - p["PulVenVolumeUnstr"]) / p["PulVenCompli"]
        return torch.stack(
            (
                lv,
                sa + state[8] * p["SysArtResist"],
                sv,
                ra,
                rv,
                pa + state[10] * p["PulArtResist"],
                pv,
                la,
                (sa - sv) / p["SysPerResist"],
                (sv - ra) / p["SysVenResist"],
                (pa - pv) / p["PulPerResist"],
                (pv - la) / p["PulVenResist"],
            )
        )

    def rates(self, state, pressures_mmhg):
        results = self.algebraics(state, pressures_mmhg)
        p = self.parameters
        lv, ra, rv, la = pressures_mmhg.unbind()
        sa = (state[1] - p["SysArtVolumeUnstr"]) / p["SysArtCompli"]
        pa = (state[5] - p["PulArtVolumeUnstr"]) / p["PulArtCompli"]
        pressure_diffs = (lv - sa, ra - rv, rv - pa, la - lv)
        resistances = (p["SysArtResist"], 0.0, p["PulArtResist"], 0.0)
        prefixes = ("SysArt", "Rav", "PulArt", "Lav")
        flow_rates, valve_rates = [], []
        for i, (name, pressure, resistance) in enumerate(
            zip(prefixes, pressure_diffs, resistances, strict=True)
        ):
            flow, valve = state[8 + i], state[12 + i]
            index = (p[name + "ValveMax"] - p[name + "ValveMin"]) * valve + p[name + "ValveMin"]
            area = p[name + "ValveAreaRef"] * index / (1 - index)
            open_area = area > 5e-3
            # The inactive branch must also be finite; torch.where evaluates both.
            safe_area = torch.where(open_area, area, 1.0)
            inertia = 6.28 * p["BloodDensity"] / safe_area.sqrt()
            borda = p["BloodDensity"] / (2 * safe_area * safe_area)
            flow_rate = (pressure - resistance * flow - borda * flow * flow.abs()) / inertia
            flow_rates.append(torch.where(open_area, flow_rate, 0.0))
            valve_rates.append(
                torch.where(
                    pressure > 0,
                    (1 - valve) * p[name + "ValveRateOpening"] * pressure,
                    valve * p[name + "ValveRateClosing"] * pressure,
                )
            )
        sys_per, sys_ven, pul_per, pul_ven = results[8:].unbind()
        sys_art, rav, pul_art, lav = state[8:12].unbind()
        return torch.stack(
            (
                lav - sys_art,
                sys_art - sys_per,
                sys_per - sys_ven,
                sys_ven - rav,
                rav - pul_art,
                pul_art - pul_per,
                pul_per - pul_ven,
                pul_ven - lav,
                *flow_rates,
                *valve_rates,
                sys_art - pul_art,
            )
        )

    def advance(self, state, dt_s, pressures_mmhg, max_step_s=None):
        """Adaptive Tsit5 trial from immutable history and held chamber pressures."""
        self._check(state, 17, "state")
        self._check(pressures_mmhg, 4, "pressures_mmhg")
        from .adaptive_circulation import advance

        return advance(self, state, pressures_mmhg, dt_s, max_step=max_step_s)[0]
