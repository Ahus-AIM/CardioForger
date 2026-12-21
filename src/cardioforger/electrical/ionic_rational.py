"""Explicit FP64 rational identities with original-expression domain fallbacks.

Only runtime cellular expressions change. Coefficient builders and compiler
options belong to the caller and must remain unchanged.
"""

import re

RATIONAL_POLICY = "experimental-fp64-rational-ionic-v1"
RATIONAL_PRECISION = (
    "FP64 rational identities with original domain fallbacks; unchanged compiler options"
)

_HELPERS = r"""
__device__ __forceinline__ bool ionic_rational_positive(double x){
 return x>=1.e-100 && x<=1.e100;
}
__device__ __forceinline__ double ionic_rational_one(double x,double k){
 if(ionic_rational_positive(x)&&ionic_rational_positive(k))return x/(x+k);
 return 1.0/(1.0+k/x);
}
__device__ __forceinline__ double ionic_rational_square(double x,double k){
 if(ionic_rational_positive(x)&&ionic_rational_positive(k)){
  double xx=x*x,kk=k*k;return xx/(xx+kk);
 }
 return 1.0/(1.0+(k/x)*(k/x));
}
"""


def rational_ionic_source(source, model):
    """Return runtime source and counts; reject changed pinned expression shapes."""
    if model not in ("ohara", "courtemanche"):
        raise ValueError("Unknown ionic model")
    counts = {"activation_ratios": 0, "squared_activation_ratios": 0, "flux_groups": 0}
    if model == "courtemanche":
        return source, {"policy": RATIONAL_POLICY, **counts}
    if "ionic_rational_one" in source:
        raise ValueError("Already rationalized source")
    # Reviewed named expressions only, retaining all macro branch context.
    replacements = {
        "1.0 / (1.0 + KmCaMK / CaMK_active)": "ionic_rational_one(CaMK_active,KmCaMK)",
        "((1.0 - CaMK_trap) / (1.0 + (KmCaM / Ca_ss)))": (
            "((ionic_rational_positive(Ca_ss)&&ionic_rational_positive(KmCaM)"
            "&&fabs(CaMK_trap)<=1.e100)?"
            "((1.0-CaMK_trap)*ionic_rational_one(Ca_ss,KmCaM)):"
            "((1.0 - CaMK_trap) / (1.0 + (KmCaM / Ca_ss))))"
        ),
    }
    for old, new in replacements.items():
        n = source.count(old)
        if not n:
            raise ValueError("Pinned activation expression changed")
        source = source.replace(old, new)
        counts["activation_ratios"] += n
    for calcium in ("Ca_i", "Ca_ss"):
        old = f"1.0 / (1.0 + (KmCaAct / {calcium}) * (KmCaAct / {calcium}))"
        n = source.count(old)
        if not n:
            raise ValueError("Pinned calcium activation expression changed")
        source = source.replace(old, f"ionic_rational_square({calcium},KmCaAct)")
        counts["squared_activation_ratios"] += n
    for suffix, flux in (("_i", "NaCa"), ("_ss", "NaCa"), ("", "NaK")):
        # Remove occupancy divisions from the fast branch. Retain their exact
        # original text in the exceptional branch, including association order.
        names = [f"E_{j}{suffix}" for j in range(1, 5)]
        xs = [f"x_{j}{suffix}" for j in range(1, 5)]
        pattern = r"\s*const double " + re.escape(names[0]) + r"\s*=[^;]+;"
        pattern += "".join(
            r"\s*const double " + re.escape(name) + r"\s*=[^;]+;" for name in names[1:]
        )
        occupancy_blocks = list(re.finditer(pattern, source))
        if not occupancy_blocks:
            raise ValueError("Pinned occupancy expressions changed")
        # Each original direct/table body has one occurrence of this group.
        for occupancy in reversed(occupancy_blocks):
            normalized = re.sub(r"\s+", "", occupancy[0])
            expected = "".join(
                f"constdouble{e}={x}/({'+'.join(xs)});" for e, x in zip(names, xs, strict=True)
            )
            if normalized != expected:
                raise ValueError("Pinned occupancy denominator changed")
            start = occupancy.end()
            flux_names = (
                [f"J_NaCa_Na{suffix}", f"J_NaCa_Ca{suffix}"]
                if flux == "NaCa"
                else ["J_NaK_Na", "J_NaK_K"]
            )
            jp = r"const double " + flux_names[0] + r"\s*=([^;]+);\s*"
            jp += r"const double " + flux_names[1] + r"\s*=([^;]+);"
            match = re.search(jp, source[start:])
            if match is None:
                raise ValueError("Pinned flux expressions changed")
            original = match[0]
            canonical = [re.sub(r"\s+", "", expr) for expr in match.groups()]
            canonical = [
                re.sub(r"parameters\[\d+\]|\(0x[0-9a-f.]+p[+-]\d+\)", "P", expr)
                for expr in canonical
            ]
            expected_flux = (
                [
                    f"3.0*(E_4{suffix}*k_7{suffix}-E_1{suffix}*k_8)"
                    f"+E_3{suffix}*k_4_dd{suffix}-E_2{suffix}*k_3_dd",
                    f"E_2{suffix}*P-E_1{suffix}*P",
                ]
                if flux == "NaCa"
                else ["3.0*(E_1*alpha_3-E_2*beta_3)", "2.0*(E_4*P-E_3*alpha_1)"]
            )
            if canonical != expected_flux:
                raise ValueError("Pinned linear occupancy flux changed")
            numerators = []
            for expression in match.groups():
                for name, x in zip(names, xs, strict=True):
                    expression = re.sub(r"\b" + name + r"\b", x, expression)
                numerators.append(expression)
            rates = sorted(set(re.findall(r"\b(?:k_\w+|alpha_\d|beta_\d)\b", " ".join(numerators))))
            guard = "&&".join(f"({x}>=1.e-40&&{x}<=1.e40)" for x in xs + rates)
            tag = "ionic_rational_" + flux + suffix
            guard += f"&&isfinite({tag}_n0)&&isfinite({tag}_n1)"
            replacement = "\n" + "\n".join(f"double {name};" for name in flux_names)
            replacement += "\n" + "\n".join(
                f"const double {tag}_n{j}=({expr});" for j, expr in enumerate(numerators)
            )
            replacement += f"\nif({guard}){{\nconst double {tag}_inverse=1.0/({' + '.join(xs)});\n"
            replacement += "\n".join(
                f"{name}={tag}_n{j}*{tag}_inverse;" for j, name in enumerate(flux_names)
            )
            replacement += "\n}else{" + occupancy[0] + original.replace("const double ", "") + "}\n"
            a, b = start + match.start(), start + match.end()
            source = source[:a] + replacement + source[b:]
            source = source[: occupancy.start()] + source[occupancy.end() :]
            counts["flux_groups"] += 1
    return _HELPERS + source, {"policy": RATIONAL_POLICY, **counts}
