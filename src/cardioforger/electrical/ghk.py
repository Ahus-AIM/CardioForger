"""Independent optional FP64 GHK evaluation; the default source stays upstream.

This changes only five pinned OHara expressions. It extends their removable
zero-voltage singularity analytically, without voltage or concentration clamps.
"""

import hashlib
import math
from pathlib import Path

GHK_MODES = ("upstream", "analytic")
GHK_POLICY = "ohara-analytic-ghk-fp64-v1"
UPSTREAM_SHA256 = "e15f9de9087df031fa9339893410254e744079a7976433486c5367250bd4a3d9"
ASSIGNMENTS = {
    "Psi_Ca": (
        "  const double Psi_Ca   = z_Ca * z_Ca * VFFoverRT*\n"
        "    (gamma_Cai * Ca_ss * exp_z_Ca - gamma_Cao * parameters[6]) / (exp_z_Ca - 1.0);",
        "  const double Psi_Ca = ghk_analytic(z_Ca * VFoverRT,\n"
        "    gamma_Cai * Ca_ss, gamma_Cao * parameters[6], z_Ca * parameters[8]);",
    ),
    "Psi_CaNa": (
        "  const double Psi_CaNa = z_Na * z_Na * VFFoverRT *\n"
        "    (gamma_Nai * Na_ss * exp_z_Na - gamma_Nao * parameters[78]) / (exp_z_Na - 1.0);",
        "  const double Psi_CaNa = ghk_analytic(z_Na * VFoverRT,\n"
        "    gamma_Nai * Na_ss, gamma_Nao * parameters[78], z_Na * parameters[8]);",
    ),
    "Psi_CaK": (
        "  const double Psi_CaK = z_K * z_K * VFFoverRT *\n"
        "    (gamma_Ki * K_ss * exp_z_K - gamma_Ko * parameters[75]) / (exp_z_K - 1.0);",
        "  const double Psi_CaK = ghk_analytic(z_K * VFoverRT,\n"
        "    gamma_Ki * K_ss, gamma_Ko * parameters[75], z_K * parameters[8]);",
    ),
    "I_Nab": (
        "  I_Nab = parameters[30] * P_Nab * z_Na * z_Na * VFFoverRT *\n"
        "    ((Na_i * exp_z_Na - parameters[78]) / (exp_z_Na - 1.0));",
        "  I_Nab = parameters[30] * P_Nab * ghk_analytic(z_Na * VFoverRT,\n"
        "    Na_i, parameters[78], z_Na * parameters[8]);",
    ),
    "I_Cab": (
        "  I_Cab = parameters[21] * P_Cab * z_Ca * z_Ca * VFFoverRT *\n"
        "    ((gamma_Cai * Ca_i * exp_z_Ca - gamma_Cao * parameters[6]) / (exp_z_Ca - 1.0));",
        "  I_Cab = parameters[21] * P_Cab * ghk_analytic(z_Ca * VFoverRT,\n"
        "    gamma_Cai * Ca_i, gamma_Cao * parameters[6], z_Ca * parameters[8]);",
    ),
}


def validate_ghk_mode(mode, *, model=None):
    """Validate before GPU imports, allocation, or input-file access."""
    if mode not in GHK_MODES:
        raise ValueError("GHK mode must be upstream or analytic")
    if mode == "analytic" and model is not None and model != "ohara":
        raise ValueError("Analytic GHK is defined only for OHara cells")
    return mode


def transform_ohara(source):
    """Replace the five reviewed assignments; reject changed generated source."""
    if hashlib.sha256(source.encode()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("Analytic GHK requires the pinned OHara source")
    for old, new in ASSIGNMENTS.values():
        if source.count(old) != 1:
            raise ValueError("Analytic GHK source assignment structure changed")
        source = source.replace(old, new)
    return source


def ionic_cuda_source(model, ghk_mode="upstream"):
    """Build the exact older kernel or the separate FP64 analytic policy."""
    validate_ghk_mode(ghk_mode, model=model)
    root = Path(__file__).parent
    source = (root / f"ionic_{model}.cu").read_text()
    if model != "ohara":
        return source
    header = (root / "sr_release.cuh").read_text()
    if ghk_mode == "upstream":
        return header + source
    return header + Path(__file__).with_suffix(".cuh").read_text() + transform_ohara(source)


def with_ghk_metadata(metadata, mode):
    """Keep default identity unchanged; identify the enabled numerical policy."""
    validate_ghk_mode(mode)
    if mode == "upstream":
        return metadata
    helper = Path(__file__).with_suffix(".cuh").read_bytes()
    return {
        **metadata,
        "ghk_mode": mode,
        "ghk_policy": {
            "name": GHK_POLICY,
            "upstream_source_sha256": UPSTREAM_SHA256,
            "helper_sha256": hashlib.sha256(helper).hexdigest(),
        },
    }


def ghk_policy_identity(metadata):
    """Preflight serialized policy identity before checkpoint state is changed."""
    metadata = metadata or {}
    mode = validate_ghk_mode(metadata.get("ghk_mode", "upstream"))
    policy = metadata.get("ghk_policy")
    if mode == "upstream":
        if policy is not None:
            raise ValueError("Upstream GHK metadata cannot carry an analytic policy")
        return mode, None
    if not isinstance(policy, dict) or set(policy) != {
        "name",
        "upstream_source_sha256",
        "helper_sha256",
    }:
        raise ValueError("Analytic GHK policy identity is incomplete")
    if not isinstance(policy["name"], str) or not policy["name"]:
        raise ValueError("Analytic GHK policy name is missing")
    for key in ("upstream_source_sha256", "helper_sha256"):
        value = policy[key]
        if (
            not isinstance(value, str)
            or len(value) != 64
            or any(char not in "0123456789abcdef" for char in value)
        ):
            raise ValueError("Analytic GHK policy requires source/helper SHA256 identities")
    return mode, policy


def analytic_ghk(x, a, b, z_f):
    """Scalar oracle: x=zVF/(RT), a=gamma_i*Ci, b=gamma_o*Co, z_f=zF.

    Finite bounded inputs avoid exponential overflow. A mathematically
    unrepresentable final product or an invalid input remains nonfinite.
    """
    if x == 0:
        return z_f * (a - b)
    if abs(x) <= 1:
        return z_f * ((a - b) * (x / math.expm1(x)) + a * x)
    if x > 0:
        return z_f * (x * (a - b * math.exp(-x)) / (-math.expm1(-x)))
    return z_f * (x * (a * math.exp(x) - b) / math.expm1(x))
