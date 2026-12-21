"""Explicit approximate transcendental policy for final runtime ionic kernels."""

import math
import re

FAST_IONIC_POLICY = "experimental-rational-float-transcendentals-stable-release-ghk-v2"
FAST_IONIC_PRECISION = (
    "FP64 state, ABI, rational algebra and coefficient interpolation; approximate "
    "FP32 transcendental arguments/results; bounded Courtemanche release sigmoid; "
    "FP64 GHK cancellation-sensitive exponentials; --use_fast_math, no coefficient-builder changes"
)
FAST_IONIC_OPTIONS = ("--std=c++17", "--use_fast_math")

_FUNCTIONS = {
    "exp": "__expf(x)",
    "log": "__logf(x)",
    "log10": "__log10f(x)",
    "pow": "__powf(x,y)",
    "sqrt": "sqrtf(x)",
    "tanh": "tanhf(x)",
    "expm1": "expm1f(x)",
    "log1p": "log1pf(x)",
    "sin": "__sinf(x)",
    "cos": "__cosf(x)",
    "sinh": "sinhf(x)",
    "cosh": "coshf(x)",
}
_HEX = r"0x[0-9a-f]+(?:\.[0-9a-f]*)?p[+-]\d+"


def _stable_release(source):
    """Factor huge immutable release scales into logarithmic sigmoid arguments."""
    matches = list(re.finditer(r"const double Fn\s*= exp\(([^;]+)\);", source))
    if len(matches) != 1:
        raise ValueError("Pinned Courtemanche release exponent changed")
    match = matches[0]
    exponent = match[1]
    canonical = re.sub(r"\s+", "", exponent)
    canonical = re.sub(r"\(" + _HEX + r"\)", "P", canonical)
    expected = "-((P)*I_rel-(0.5*I_CaL-0.2*I_NaCa)*(P))*731.5289"
    if canonical != expected:
        raise ValueError("Pinned specialized Courtemanche release exponent changed")
    source = (
        source[: match.start()]
        + ("const double ionic_fast_release_log_fn=(" + exponent + ");")
        + source[match.end() :]
    )
    logarithms = []
    for name, sign, prefix in (("m_u", "-", ""), ("m_v", "", "1.0-")):
        pattern = r"const double " + name + r"\s*=([^;]+);"
        matches = list(re.finditer(pattern, source))
        if len(matches) != 1:
            raise ValueError("Pinned Courtemanche release gate changed")
        match = matches[0]
        rhs = re.sub(r"\s+", "", match[1])
        constant = re.fullmatch(re.escape(prefix) + r"1\.0/\(1\.0\+Fn\*(\(" + _HEX + r"\))\)", rhs)
        if constant is None:
            raise ValueError("Pinned specialized Courtemanche release scale changed")
        value = float.fromhex(constant[1][1:-1])
        if not math.isfinite(value) or value <= 0.0:
            raise ValueError("Courtemanche release scale must be finite and positive")
        logarithm = math.log(value).hex()
        logarithms.append(logarithm)
        replacement = (
            f"const double {name}=ionic_fast_release_sigmoid("
            f"{sign}(ionic_fast_release_log_fn+({logarithm})));"
        )
        source = source[: match.start()] + replacement + source[match.end() :]
    return source, logarithms


def fast_ionic_source(source, model):
    """Transform only a specialized final runtime source, never a rate builder."""
    if model not in ("ohara", "courtemanche"):
        raise ValueError("Unknown ionic model")
    if "ionic_fast_release" in source or "ionic_fast_exp(" in source:
        raise ValueError("Already transformed fast ionic source")
    if not re.search(r'extern "C" __global__ void ionic\(', source):
        raise ValueError("Expected final runtime ionic kernel")
    if re.search(r"out\s*\[\s*\d+\s*\*\s*cell_count\s*\+\s*cell_index\s*\]", source):
        raise ValueError("Coefficient builders must retain original FP64 functions")
    if model == "ohara" and "ionic_rational_one" not in source:
        raise ValueError("OHara fast policy requires the reviewed rational runtime source")
    logarithms = []
    if model == "courtemanche":
        source, logarithms = _stable_release(source)
    ghk_count = 0
    if model == "ohara":
        # expf rounds to exactly one over a much wider neighborhood of zero.
        # GHK divides by exp(z*VF/RT)-1, so retain these FP64 expressions rather
        # than creating nonfinite currents at finite near-zero voltages.
        for ion in ("Ca", "Na", "K"):
            pattern = (
                r"(const double exp_z_" + ion + r"\s*= )"
                r"exp\(z_" + ion + r" \* VFoverRT\);"
            )
            source, number = re.subn(
                pattern, lambda m: m[0].replace("= exp(", "= ionic_ghk_exp_preserved("), source
            )
            if number not in (1, 2):
                raise ValueError("Pinned GHK exponential declarations changed")
            ghk_count += number
    counts = {}
    for name in _FUNCTIONS:
        source, counts[name] = re.subn(r"\b" + name + r"\s*\(", "ionic_fast_" + name + "(", source)
    source = source.replace("ionic_ghk_exp_preserved(", "exp(")
    helpers = []
    for name, body in _FUNCTIONS.items():
        args = "double a,double b" if name == "pow" else "double a"
        cast = "float x=(float)a,y=(float)b;" if name == "pow" else "float x=(float)a;"
        helpers.append(
            f"__device__ __forceinline__ double ionic_fast_{name}({args})"
            f"{{{cast}return (double)({body});}}"
        )
    if logarithms:
        helpers.append(
            "__device__ __forceinline__ double ionic_fast_release_sigmoid(double x){"
            "double e=(double)__expf((float)(-fabs(x)));"
            "return x>=0. ? 1./(1.+e) : e/(1.+e);}"
        )
    return "\n".join(helpers) + "\n" + source, {
        "policy": FAST_IONIC_POLICY,
        "transcendental_replacements": counts,
        "stable_release_gates": len(logarithms),
        "preserved_fp64_ghk_exponentials": ghk_count,
        "release_scale_log_hex": logarithms,
        "required_compiler_options": list(FAST_IONIC_OPTIONS),
    }
