"""Transactional Land17 crossbridge model on Torch device storage.

Ported from KIT-IBT/CardioMechanics CBTensionModelLand17.cpp at
e8858d781ce12af1fca093a81a0a06522ad738bd, GPL-3.0. Integration deliberately
retains the upstream explicit Euler update and its ordering (including the new
TRPN value in the TmBlocked rate). Times at this API are seconds; intracellular
calcium is mM, converted to the upstream micromolar convention exactly once.
"""

import math
from dataclasses import dataclass

import numpy as np
import torch

from cardioforger.core.settings_tree import read_settings

STATE_NAMES = ("XS", "XW", "TRPN", "TmBlocked", "ZetaS", "ZetaW", "Cd", "lambda", "Ta", "Tension")
DEFAULT_PARAMETERS = {
    "TRPNn": 2.0,
    "TRPNk": 0.1,
    "Ca50": 0.805,
    "ku": 1.0,
    "nTM": 5.0,
    "TRPN50": 0.35,
    "kuw": 0.182,
    "kws": 0.012,
    "rs": 0.25,
    "rw": 0.5,
    "gammas": 0.0085,
    "gammaw": 0.615,
    "phi": 2.23,
    "Aeff": 25.0,
    "beta0": 2.3,
    "beta1": -2.4,
    "Tref": 120.0,
    "a": 2.1,
    "k": 7.0,
    "eta_l": 200.0,
    "eta_s": 20.0,
    "xi": 1.0,
}


_LAND17_CUDA = r"""
extern "C" __global__ void land17(const int n, const double *previous,
    const double dt, const double *stretch, const double *calcium,
    const double *parameters, double *values, double *tension) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
    const double *old=previous+10*i;
    double *out=values+10*i;
    const double *p=parameters+PARAMETER_COUNT*i;
    PARAMETER_DECLARATIONS
    const double xs=old[0],xw=old[1],trpn=old[2],blocked=old[3];
    const double zs=old[4],zw=old[5],cd=old[6],lambda=stretch[i];
    const double lm=fmin(1.2,lambda);
    const double h=fmax(0.,1.+beta0*(lm+fmin(.87,lm)-1.87));
    const double xu=(1.-blocked)-xw-xs;
    const double xb_ws=kws*xw, xb_uw=kuw*xu, xb_wu=kwu*xw, xb_su=ksu*xs;
    const double strong_strain=fmax((zs>0.)*zs,(zs < -1.)*(-zs-1.));
    const double xb_su_gamma=gammas*strong_strain*xs;
    const double xb_wu_gamma=gammaw*fabs(zw)*xw;
    const double new_xs=xs+dt*(xb_ws-xb_su-xb_su_gamma);
    const double new_xw=xw+dt*(xb_uw-xb_wu-xb_ws-xb_wu_gamma);
    const double ca50=Ca50+beta1*(lm-1.);
    const double new_trpn=trpn+dt*(TRPNk*(pow(calcium[i]*1000./ca50,TRPNn)*(1.-trpn)-trpn));
    const double trpn_np=fmin(100.,pow(new_trpn,-nTM/2.));
    const double new_blocked=blocked+dt*(ktm_block*trpn_np*xu-ku*pow(new_trpn,nTM/2.)*blocked);
    const double rate=(dt==0. || rate_enabled==0.) ? 0. : (lambda-old[7])/dt;
    const double new_zs=zs+dt*(A*rate-cs*zs);
    const double new_zw=zw+dt*(A*rate-cw*zw);
    const double ta=fmax(0.,h*(Tref/rs)*((new_zs+1.)*new_xs+new_zw*new_xw));
    const double elastic=(lambda-1.)-cd;
    const double eta=elastic>0. ? eta_l : eta_s;
    const double new_cd=cd+dt*(k*elastic/eta);
    const double force=fmax(0.,ta+a*k*elastic);
    out[0]=new_xs;out[1]=new_xw;out[2]=new_trpn;out[3]=new_blocked;
    out[4]=new_zs;out[5]=new_zw;out[6]=new_cd;out[7]=lambda;out[8]=ta;out[9]=force;
    tension[i]=active!=0. ? tmax*force : 0.;
}
"""


@dataclass(frozen=True)
class Land17State:
    """Accepted or trial history; evaluate never modifies the input tensor."""

    values: torch.Tensor
    time_s: float = 0.0


class Land17:
    def __init__(self, material_ids, settings=None, device="cuda:0", *, max_activation_dt_s=None):
        from cardioforger.mechanics.activation_integrator import (
            validate_activation_interval,
        )

        validate_activation_interval(max_activation_dt_s)
        self.max_activation_dt_s = max_activation_dt_s
        self.material_ids = torch.as_tensor(material_ids, device=device).long()
        if self.material_ids.ndim != 1:
            raise ValueError("material_ids must have one entry per mechanical element")
        self.device = self.material_ids.device
        self.active = (self.material_ids >= 30) & (self.material_ids <= 33)
        self.parameters = {
            key: torch.full(self.material_ids.shape, value, device=self.device, dtype=torch.float64)
            for key, value in DEFAULT_PARAMETERS.items()
        }
        self.tmax = torch.full_like(self.parameters["Tref"], 1000.0)
        self.rate_enabled = torch.zeros_like(self.active)
        self.initial_values = torch.zeros(
            (len(self.material_ids), len(STATE_NAMES)), device=self.device, dtype=torch.float64
        )
        self.initial_values[:, 3] = 1.0
        self.initial_values[:, 7] = 1.0
        if settings is not None:
            root = read_settings(settings)
            materials = root.find("Materials")
            if materials is None:
                raise ValueError("settings has no Materials")
            default = materials.find("Mat_Default")
            for label in range(30, 34):
                mat = materials.find(f"Mat_{label}")
                if mat is None:
                    continue
                mask = self.material_ids == label
                land = mat.find("Land17")
                fallback = default.find("Land17") if default is not None else None

                def text(key, value=None, land=land, fallback=fallback):
                    result = land.findtext(key) if land is not None else None
                    if result is None and fallback is not None:
                        result = fallback.findtext(key)
                    return value if result is None else result

                for key, value in DEFAULT_PARAMETERS.items():
                    self.parameters[key][mask] = float(text(key, value))
                # These two options use no Mat_Default fallback in upstream.
                self.rate_enabled[mask] = (
                    land is not None and land.findtext("rateDependancy", "OFF").strip() == "ON"
                )
                self.tmax[mask] = float(mat.findtext("TensionMax", "1000"))
                for col, key in enumerate(STATE_NAMES):
                    if key != "lambda":
                        self.initial_values[mask, col] = float(
                            text(key, 1.0 if key == "TmBlocked" else 0.0)
                        )
        p = self.parameters
        p["kws"] = p["xi"] * p["kws"]
        p["cw"] = p["phi"] * p["kuw"] * (1 - p["rw"]) / p["rw"]
        p["cs"] = p["phi"] * p["kws"] * (1 - p["rs"]) * p["rw"] / p["rs"]
        p["kwu"] = p["kuw"] * (1 / p["rw"] - 1) - p["kws"]
        p["ksu"] = p["kws"] * p["rw"] * (1 / p["rs"] - 1)
        p["A"] = p["Aeff"] * p["rs"] / ((1 - p["rs"]) * p["rw"] + p["rs"])
        p["ktm_block"] = (
            p["ku"]
            * p["TRPN50"] ** p["nTM"]
            * 0.5
            / (0.5 - p["rs"] * 0.5 - (1 - p["rs"]) * p["rw"] * 0.5)
        )
        self._cuda_kernel = None
        self.element_scales = None
        self._stack_cuda_parameters()

    def _stack_cuda_parameters(self):
        p = self.parameters
        if self.device.type == "cuda":
            keys = [*p, "tmax", "rate_enabled", "active"]
            self._cuda_parameters = torch.stack(
                [*p.values(), self.tmax, self.rate_enabled.double(), self.active.double()], dim=1
            )
            declarations = "\n".join(f"const double {key}=p[{i}];" for i, key in enumerate(keys))
            self._cuda_source = _LAND17_CUDA.replace("PARAMETER_COUNT", str(len(keys))).replace(
                "PARAMETER_DECLARATIONS", declarations
            )

    def apply_element_scales(self, tref_scale, ca50_scale, *, identity=None):
        """Opt-in per-element ``Tref`` and ``Ca50`` factors (acute-ischaemia candidate).

        Called once before the first evaluation. Only the two parameters change; the
        kernel source and every other parameter stay as constructed. Factors of exactly
        1 reproduce the unscaled parameters bit for bit.
        """
        if self.element_scales is not None or self._cuda_kernel is not None:
            raise ValueError("Land17 element scales are applied once, before evaluation")
        values = []
        for name, scale in (("Tref", tref_scale), ("Ca50", ca50_scale)):
            scale = torch.as_tensor(scale, device=self.device, dtype=torch.float64)
            if scale.shape != self.material_ids.shape or not torch.isfinite(scale).all():
                raise ValueError(f"{name} scale needs one finite value per mechanical element")
            if (scale < 0).any() or (name == "Ca50" and (scale <= 0).any()):
                raise ValueError(f"{name} scale must be positive")
            values.append(scale)
        self.parameters["Tref"] = self.parameters["Tref"] * values[0]
        self.parameters["Ca50"] = self.parameters["Ca50"] * values[1]
        self.element_scales = {"identity": identity}
        self._stack_cuda_parameters()

    def initial_state(self, stretch=None):
        values = self.initial_values.clone()
        if stretch is not None:
            self._check_vector(stretch, "stretch")
            values[:, 7] = stretch
        return Land17State(values)

    def _check_vector(self, value, name):
        if (
            value.shape != self.material_ids.shape
            or value.device != self.device
            or value.dtype != torch.float64
        ):
            raise ValueError(
                f"{name} must be float64, shape {tuple(self.material_ids.shape)}, on {self.device}"
            )

    def evaluate_with_derivative(self, accepted_state, dt_s, stretch, calcium_mm, *, epsilon=1e-7):
        """Return trial history, tension and its material stretch derivative.

        Both perturbations start from the same accepted crossbridge history.
        The default single Euler update is piecewise quadratic in stretch.
        With optional substeps, finite differences differentiate the complete
        composition, including every interpolated stretch and internal state.
        Piecewise-law kinks use a centered secant; no smoothness is inferred.
        All three complete trial evaluations stay on the input device.
        """
        if not math.isfinite(epsilon) or epsilon <= 0:
            raise ValueError("epsilon must be finite and positive")
        state, tension = self.evaluate(accepted_state, dt_s, stretch, calcium_mm)
        _, plus = self.evaluate(accepted_state, dt_s, stretch + epsilon, calcium_mm)
        _, minus = self.evaluate(accepted_state, dt_s, stretch - epsilon, calcium_mm)
        derivative = (plus - minus) / (2 * epsilon)
        return state, tension, derivative

    def evaluate(self, accepted_state, dt_s, stretch, calcium_mm):
        """Reevaluate one trial from accepted history, also during Newton solves.

        The caller commits by retaining the returned state only after accepting
        the mechanical step. Calling this repeatedly with the same accepted
        history never accumulates crossbridge integration or lambda history.
        ``max_activation_dt_s=None`` retains the original single Euler update
        exactly. An explicit maximum enables substeps along a linear stretch
        path, holding this supplied calcium fixed throughout the macrostep.
        """
        if self.max_activation_dt_s is not None:
            from cardioforger.mechanics.activation_integrator import evaluate_substeps

            return evaluate_substeps(self, accepted_state, dt_s, stretch, calcium_mm)
        return self._evaluate_euler(accepted_state, dt_s, stretch, calcium_mm)

    def _evaluate_euler(self, accepted_state, dt_s, stretch, calcium_mm):
        """The unchanged upstream Euler update; also used by explicit substeps."""
        if not math.isfinite(dt_s) or dt_s < 0:
            raise ValueError("dt_s must be finite and nonnegative")
        self._check_vector(stretch, "stretch")
        self._check_vector(calcium_mm, "calcium_mm")
        old = accepted_state.values
        if (
            old.shape != self.initial_values.shape
            or old.device != self.device
            or old.dtype != torch.float64
        ):
            raise ValueError("Land17 history does not match this model")
        if self.device.type == "cuda":
            import cupy

            if self._cuda_kernel is None:
                self._cuda_kernel = cupy.RawKernel(
                    self._cuda_source, "land17", options=("--std=c++17", "--fmad=false")
                )
            values = torch.empty(old.shape, device=self.device, dtype=torch.float64)
            tension = torch.empty(stretch.shape, device=self.device, dtype=torch.float64)
            if len(stretch):
                with (
                    cupy.cuda.Device(self.device.index),
                    cupy.cuda.ExternalStream(torch.cuda.current_stream(self.device).cuda_stream),
                ):
                    arrays = tuple(
                        cupy.from_dlpack(t.contiguous())
                        for t in (stretch, calcium_mm, self._cuda_parameters, values, tension)
                    )
                    self._cuda_kernel(
                        ((len(stretch) + 127) // 128,),
                        (128,),
                        (
                            np.int32(len(stretch)),
                            cupy.from_dlpack(old.contiguous()),
                            np.float64(dt_s * 1000.0),
                            *arrays,
                        ),
                    )
            return Land17State(values, accepted_state.time_s + dt_s), tension
        p = self.parameters
        dt = dt_s * 1000.0
        xs, xw, trpn, blocked, zs, zw, cd, previous_lambda, _, _ = old.unbind(1)
        lm = stretch.clamp(max=1.2)
        overlap = (1 + p["beta0"] * (lm + lm.clamp(max=0.87) - 1.87)).clamp(min=0)
        xu = 1 - blocked - xw - xs
        xb_ws = p["kws"] * xw
        strong_strain = torch.maximum(zs.clamp(min=0), (-zs - 1).clamp(min=0))
        new_xs = xs + dt * (xb_ws - p["ksu"] * xs - p["gammas"] * strong_strain * xs)
        new_xw = xw + dt * (p["kuw"] * xu - p["kwu"] * xw - xb_ws - p["gammaw"] * zw.abs() * xw)
        ca50 = p["Ca50"] + p["beta1"] * (lm - 1)
        new_trpn = trpn + dt * p["TRPNk"] * (
            (calcium_mm * 1000 / ca50) ** p["TRPNn"] * (1 - trpn) - trpn
        )
        trpn_np = (new_trpn ** (-p["nTM"] / 2)).clamp(max=100)
        new_blocked = blocked + dt * (
            p["ktm_block"] * trpn_np * xu - p["ku"] * new_trpn ** (p["nTM"] / 2) * blocked
        )
        rate = (
            torch.where(self.rate_enabled, (stretch - previous_lambda) / dt, 0.0)
            if dt
            else torch.zeros_like(stretch)
        )
        new_zs = zs + dt * (p["A"] * rate - p["cs"] * zs)
        new_zw = zw + dt * (p["A"] * rate - p["cw"] * zw)
        ta = (overlap * p["Tref"] / p["rs"] * ((new_zs + 1) * new_xs + new_zw * new_xw)).clamp(
            min=0
        )
        elastic = stretch - 1 - cd
        eta = torch.where(elastic > 0, p["eta_l"], p["eta_s"])
        new_cd = cd + dt * p["k"] * elastic / eta
        tension = (ta + p["a"] * p["k"] * elastic).clamp(min=0)
        values = torch.stack(
            (new_xs, new_xw, new_trpn, new_blocked, new_zs, new_zw, new_cd, stretch, ta, tension),
            dim=1,
        )
        output = torch.where(self.active, self.tmax * tension, 0.0)
        return Land17State(values, accepted_state.time_s + dt_s), output
