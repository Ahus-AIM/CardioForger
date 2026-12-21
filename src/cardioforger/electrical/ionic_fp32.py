"""Selective-FP32 ionic kernels: FP32 rates and currents, FP64 concentrations.

Execution backend ``selective_fp32`` of :class:`IonicPopulation`. The source is
built from the pinned upstream kernels by the reviewed transform chain (OHara
algebra with eighth powers, parameter specialization, rational identities, fast
transcendentals), followed by the precision transforms below. Every transform
matches pinned source text exactly and fails on any change. Equations and
parameters are unchanged; only arithmetic width, operation order and storage of
the OHara voltage gates change.

* Rate and current arithmetic is FP32. Concentrations, release fluxes, CaMK,
  troponin, voltage and all compartment differences keep FP64 state; small
  increments are added in FP64. Gate relaxation evaluates its small decrement
  ``(target - gate) * -expm1(-dt/tau)`` and clamps the result to [0, 1].
* OHara voltage gates (state rows 0-28) are stored as float32 in a separate
  array (:class:`GateMirror`) and updated in FP32. The FP64 state rows are
  written from it at interval ends; any other write to the state tensor
  (rollback, checkpoint load) reloads the float gates.
* GHK flux factors in FP32 via ``x/expm1f(x)`` (no cancellation near 0 mV);
  divisions by constant time constants become multiplications by the FP64
  reciprocal.
* The buffered SR subspace inverse starts from an FP32 Newton seed, refines it
  with two FP64 Newton steps on the cleared cubic (FP32 reciprocal slope); the
  original FP64 rational residual test (2e-15) and fallback loop still decide.
* Courtemanche: table gates update from FP32 increment tables (decay rows hold
  ``1 - decay``) with FP64 storage; clamps as integer bit operations; FP32
  transfer currents in the uptake/release rates and an FP32 release sigmoid.
* Kernel ABI takes a node index: voltage, stimulus and stretch are read and the
  reaction voltage written at ``index[cell]`` of tissue-sized vectors. A null
  index uses population-local vectors; a null stimulus means zero stimulus.
  OHara state loads are issued at kernel entry (load order only).
"""

import hashlib
import re

import numpy as np
import torch

from cardioforger.electrical.ghk import ASSIGNMENTS, ionic_cuda_source
from cardioforger.electrical.ionic_mixed_precision import _GHK_DEPENDENCIES
from cardioforger.electrical.ischaemia import ischaemia_source

SELECTIVE_FP32_POLICY = "selective-fp32-v4"
SELECTIVE_FP32_PRECISION = (
    "FP32 rates, currents and GHK factors; FP64 concentrations, voltage and release state; "
    "OHara voltage gates stored and updated in float32 (FP64 rows written at interval ends); "
    "Courtemanche FP32 increment tables with FP64 gates; FP32-seeded FP64 SR buffer inverse "
    "with the original 2e-15 rational acceptance; --use_fast_math"
)
SELECTIVE_FP32_OPTIONS = ("--std=c++17", "--use_fast_math")
OHARA_GATES = 29

_TOKEN = re.compile(
    r'(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|(?P<string>"(?:\\.|[^"\\])*")'
    r"|(?P<number>\b0x[0-9a-fA-F]+(?:\.[0-9a-fA-F]*)?p[+-]?\d+[fFlL]?"
    r"|(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlL]?)"
    r"|(?P<identifier>\b[A-Za-z_]\w*\b)"
)
_SIGNED = frozenset(("J_rel_NP", "J_rel_CaMK"))
_FLOAT_HELPERS = (
    """
__device__ __forceinline__ float ipow2_fp32(float x){return x*x;}
__device__ __forceinline__ float ipow3_fp32(float x){return x*x*x;}
__device__ __forceinline__ float ipow4_fp32(float x){float y=x*x;return y*y;}
__device__ __forceinline__ float ipow8_fp32(float x){float y=x*x; y=y*y;return y*y;}
"""
    "__device__ __forceinline__ float ionic_rational_one_fp32(float x,float k)"
    "{return x/(x+k);}\n"
    "__device__ __forceinline__ float ionic_rational_square_fp32(float x,float k)"
    "{float a=x*x,b=k*k;return a/(a+b);}\n"
)
_SR_SEED = """
  float seed=(float)previous, target=(float)t;
  for(int j=0;j<3;++j){
    float r1=1.f/(.00087f+seed),r2=1.f/(.0087f+seed);
    float error=seed+.047f*seed*r1+1.124f*seed*r2-target;
    float slope=1.f+.047f*.00087f*r1*r1+1.124f*.0087f*r2*r2;
    seed-=error/slope;
    if(!(seed>=0.f && isfinite(seed)))seed=0.f;
  }
  double c=(double)seed;
  // Solve the same rational buffer map after clearing its positive
  // denominators. One double Newton correction makes the float seed accurate;
  // the original rational residual below still decides acceptance.
  double ca=.00087,cb=.0087;
  double aa=ca+cb+.047+1.124-t;
  double bb=ca*cb+.047*cb+1.124*ca-t*(ca+cb);
  double cc=-t*ca*cb;
  double residual=((c+aa)*c+bb)*c+cc;
  double derivative=(3.*c+2.*aa)*c+bb;
  double refined=c-residual/derivative;
  if(refined>=0. && isfinite(refined))c=refined;"""
# |a| < 1e-3: four Taylor terms are exact to double rounding (a^5/120 < 1e-17).
_GHK_EXP = (
    "__device__ __forceinline__ double ghk_exp(double a){return fabs(a)<0.001?"
    "1.0+a*(1.0+a*(0.5+a*(0x1.5555555555555p-3+a*0x1.5555555555555p-5))):"
    "(double)__expf((float)a);}\n"
)


def _narrowing(state_names, functions, extra):
    """FP32 token rewrite: doubles to floats, float literals, cast state operands."""

    def narrow(text):
        def token(match):
            value = match.group()
            if match.lastgroup == "identifier":
                if value in state_names or value in extra:
                    return "((float)" + value + ")"
                return "float" if value == "double" else functions.get(value, value)
            if match.lastgroup == "number" and (
                "." in value or "e" in value.lower() or "p" in value.lower()
            ):
                numeric = float.fromhex(value) if value.startswith("0x") else float(value)
                if abs(numeric) > 3.4e38 or (numeric != 0 and abs(numeric) < 1e-37):
                    return value
                return value.rstrip("fFlL") + "f"
            return value

        return _TOKEN.sub(token, text)

    return narrow


def _selective_ohara(source):
    """FP32 rate/current regions of the table and direct OHara bodies."""
    if source.count("  /// CaMK constants") not in (1, 2):
        raise ValueError("Expected table and fallback OHara bodies")
    state_names = set(re.findall(r"double (\w+)=state\[", source))
    functions = {x: x + "f" for x in ("exp", "log", "pow", "sqrt", "fmin", "fmax", "fabs")}
    functions.update(
        {
            "ionic_fast_exp": "__expf",
            "ionic_fast_log": "__logf",
            "ionic_fast_pow": "__powf",
            "ionic_fast_sqrt": "sqrtf",
        }
    )
    functions.update(
        {
            x: x + "_fp32"
            for x in (
                "ipow2",
                "ipow3",
                "ipow4",
                "ipow8",
                "ionic_rational_one",
                "ionic_rational_square",
            )
        }
    )
    narrow = _narrowing(state_names, functions, ("tinc", "V_m", "lambda_m", "stretch"))

    def body(match):
        middle = match.group()
        protected = []

        def keep(text):
            marker = "FP32PROTECTED" + str(len(protected)) + "TOKEN"
            protected.append((marker, text))
            return marker

        # Preserve all state updates including small increments; do not round
        # nearly-one gate decay or concentration differences in float storage.
        middle = re.sub(r"(?m)^\s*double \w+=state\[[^;]+;", lambda m: keep(m[0]), middle)

        def gate(m):
            name, inf, repeated, decay = m.groups()
            if re.sub(r"\s+", "", inf) != re.sub(r"\s+", "", repeated):
                return m[0]
            # Preserve the small decay increment before narrowing it.
            argument = decay[decay.index("(") + 1 : -1]
            # Narrowing the old value can push a relaxed gate one float ulp past its
            # target; only the unit-interval bound matters for validity, so clamp to it
            # (two double operations). Signed release fluxes are not bounded.
            update = (
                name
                + "+(double)((("
                + narrow(inf)
                + ")-(float)"
                + name
                + ")*(-expm1f("
                + narrow(argument)
                + ")))"
            )
            if name in _SIGNED:
                return keep(name + "=" + update + ";")
            return keep(name + "=fmin(fmax(" + update + ",0.0),1.0);")

        middle = re.sub(
            r"(?m)^\s*(\w+)\s*=\s*([^;]+?)\s*-\s*\(([^;]+?)\s*-\s*\1\)\s*\*\s*((?:exp|ionic_fast_exp)\([^;]+\));",
            gate,
            middle,
        )
        for name in state_names:
            middle = re.sub(
                r"(?m)^\s*" + re.escape(name) + r"\s*(?:\+=|-=|=)[^;]+;",
                lambda m: keep(m[0]),
                middle,
            )
        for name in _GHK_DEPENDENCIES:
            middle = re.sub(
                r"(?m)^\s*(?:const )?double " + name + r"\s*=[^;]+;", lambda m: keep(m[0]), middle
            )
        for old, _ in ASSIGNMENTS.values():
            # Rational/algebra source can retain this expression verbatim.
            if old in middle:
                middle = middle.replace(old, keep(old))
        for name in ("J_tr", "J_diff_Na", "J_diff_K", "J_diff_Ca"):
            middle = re.sub(
                r"(?m)^\s*const double " + name + r"\s*=[^;]+;", lambda m: keep(m[0]), middle
            )
        middle = re.sub(r"sr_buffered_transfer\([^;]+;", lambda m: keep(m[0]), middle)
        middle = narrow(middle)
        for marker, original in protected:
            middle = middle.replace(marker, original)
        return middle

    source = re.sub(r"  /// CaMK constants[\s\S]*?(?=  out\[cell_index\])", body, source)
    source = re.sub(r"\bdouble (I_\w+)=0;", r"float \1=0;", source)

    def current(m):
        if "exp_z_" not in m[2]:
            return m[0]
        rhs = m[2]
        for name in _GHK_DEPENDENCIES:
            rhs = re.sub(r"\b" + name + r"\b", "((float)" + name + ")", rhs)
        return m[1] + "=(fabs(VFoverRT)<0.001?(" + m[2] + "):(" + rhs + "));"

    source = re.sub(r"(?m)^(\s*I_(?:CaL|CaNa|CaK|Nab|Cab))\s*=([^;]+);", current, source)
    # All occupancy operands in this region are already floats. Positive normal
    # finite float values are a strict subset of the original [1e-40,1e40] fast
    # domain; remaining inputs retain the original fallback. This avoids repeated
    # conversions to double solely for guard compares.
    source = re.sub(
        r"(\w+)>=1\.e-40&&\1<=1\.e40",
        lambda m: "isfinite(" + m[1] + ")&&" + m[1] + ">=0x1p-126f",
        source,
    )
    source = _FLOAT_HELPERS + source
    original_total = "return c + 0.047*c/(0.00087+c) + 1.124*c/(0.0087+c);"
    source = source.replace(
        original_total,
        """
  if(c>=0. && c<=1e100){
    double a=.00087+c,b=.0087+c;
    return c+c*(.047*b+1.124*a)/(a*b);
  }
  """
        + original_total,
    )
    source = source.replace("sr_ss_free(double t)", "sr_ss_free(double t,double previous)")
    source = source.replace("double c=0.0;", _SR_SEED)
    source = source.replace("c-=error/slope;", "c-=error/slope; if(c<0.0 || !isfinite(c)) c=0.0;")
    source = source.replace("ionic_fast_pow(0.00087+c,2)", "((0.00087+c)*(0.00087+c))")
    source = source.replace("ionic_fast_pow(0.0087+c,2)", "((0.0087+c)*(0.0087+c))")
    return source.replace("donor_s+volume_ratio*transfer);", "donor_s+volume_ratio*transfer,ss);")


def _selective_atrial(source):
    """FP32 atrial currents and Euler increments with FP64 stored history."""
    state_names = set(re.findall(r"double (\w+)=state\[", source))
    start = source.index("  const double dNa_i")
    end = source.index("  out[cell_index]")
    middle = source[start:end]
    protected = []

    def keep(text):
        marker = "ATRIALPROTECTED" + str(len(protected)) + "TOKEN"
        protected.append((marker, text))
        return marker

    functions = {
        "ionic_fast_exp": "__expf",
        "ionic_fast_log": "__logf",
        "ionic_fast_pow": "__powf",
        "ionic_fast_sqrt": "sqrtf",
        "fmin": "fminf",
        "fmax": "fmaxf",
    }
    narrow = _narrowing(state_names, functions, ("tinc", "stretch", "i_external", "V_int"))

    def table_gate(m):
        name, target, row = m.groups()
        update = (
            name
            + "+(double)(((float)"
            + target
            + "-(float)"
            + name
            + ")*tables["
            + row
            + "*ntable+Vi])"
        )
        return keep(name + "=fmin(fmax(" + update + ",0.0),1.0);")

    middle = re.sub(
        r"(?m)^\s*(\w+)\s*=\s*(\w+)\s*\+\s*\(\1\s*-\s*\2\)\s*\*\s*tables\[(\d+)\*ntable\+Vi\];",
        table_gate,
        middle,
    )
    # Table decay is close to one and must remain double; the stored gate
    # update remains double too. The release exponent has exceptional scales.
    middle = re.sub(
        r"(?m)^\s*const double \w+\s*=\s*tables\[\d+\*ntable\+Vi\];", lambda m: keep(m[0]), middle
    )
    middle = re.sub(
        r"(?m)^\s*const double ionic_fast_release_log_fn\s*=[^;]+;", lambda m: keep(m[0]), middle
    )
    middle = re.sub(r"(?m)^\s*const double I_tr\s*=[^;]+;", lambda m: keep(m[0]), middle)
    for name in state_names:
        middle = re.sub(
            r"(?m)^\s*" + name + r"\s*\+=([^;]+);",
            lambda m, name=name: keep(name + " += (double)(" + narrow(m[1]) + ");"),
            middle,
        )
        middle = re.sub(r"(?m)^\s*" + name + r"\s*=[^;]+;", lambda m: keep(m[0]), middle)
    middle = narrow(middle)
    for marker, text in protected:
        middle = middle.replace(marker, text)
    return (source[:start] + middle + source[end:]).replace(
        "const double* tables", "const float* tables"
    )


def atrial_decay_rows():
    """Courtemanche table rows used as gate decay factors (stored as ``1 - decay``)."""
    source = ionic_cuda_source("courtemanche")
    return sorted({int(x) for x in re.findall(r"\*\s*tables\[(\d+)\*ntable\+Vi\]", source)})


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Selective FP32 transform expected exactly one {old[:60]!r}")
    return source.replace(old, new)


def _canonical(text):
    return re.sub(r"\s+", "", text)


def _statement(source, start):
    """Return (begin, end) of the statement starting with ``start`` (unique)."""
    if source.count(start) != 1:
        raise ValueError(f"Selective FP32 transform expected exactly one statement {start!r}")
    begin = source.index(start)
    return begin, source.index(";", begin) + 1


def _hex(value):
    return float(value).hex()


def _index_abi(source):
    source = _once(
        source,
        'extern "C" __global__ void ionic(int cell_count,double* state,const double* parameters,',
        'extern "C" __global__ void ionic(int cell_count,double* state,float* gates,'
        "const long long* node_index,const double* parameters,",
    )
    source = _once(
        source,
        "double tinc=dt,V=voltage[cell_index],i_external=stimulation[cell_index],"
        "stretch=stretches[cell_index];",
        "const long long node=node_index?node_index[cell_index]:(long long)cell_index;\n"
        "double tinc=dt,V=voltage[node],i_external=stimulation?stimulation[node]:0.0,"
        "stretch=stretches[node];",
    )
    if source.count("out[cell_index]") != 2:
        raise ValueError("Selective FP32 transform expected two voltage outputs")
    return source.replace("out[cell_index]", "out[node]")


def _float_gates(source, names):
    for row, name in enumerate(names):
        load = f"double {name}=state[{row}*cell_count+cell_index];"
        source = _once(source, load, f"float {name}=gates[{row}*cell_count+cell_index];")
        store = f"state[{row}*cell_count+cell_index]=((float){name});"
        source = _once(source, store, f"gates[{row}*cell_count+cell_index]={name};")
        pattern = re.compile(
            r"(?m)^"
            + re.escape(name)
            + r"=fmin\(fmax\("
            + re.escape(name)
            + r"\+\(double\)(\(.*\)),0\.0\),1\.0\);$"
        )
        matches = pattern.findall(source)
        if len(matches) != 1:
            raise ValueError(f"Selective FP32 transform expected one clamped gate {name}")
        source = pattern.sub(
            lambda m, name=name: f"{name}=fminf(fmaxf({name}+{m[1]},0.f),1.f);", source
        )
    return source


_GHK_HELPER = (
    "__device__ __forceinline__ float ghk_g(float x){"
    "return fabsf(x)<1e-4f?1.f-0.5f*x:x/expm1f(x);}\n"
)


def _ohara_ghk(source):
    """FP32 GHK factors: z^2 VFF/RT/(e^{za}-1) = z F g(za), g(x) = x/expm1(x)."""
    begin, end = _statement(source, "const double VFFoverRT")
    vff = source[begin:end]
    match = re.fullmatch(
        r"constdoubleVFFoverRT=\(V_m\*\((\S+?)\)\*\(\1\)\)/\(\((\S+?)\)\*\((\S+?)\)\);",
        _canonical(vff),
    )
    if match is None:
        raise ValueError("Pinned O'Hara VFF/RT expression changed")
    faraday, gas, temperature = (float.fromhex(x) for x in match.groups())
    source = source[:begin] + source[end:]
    begin, end = _statement(source, "const double VFoverRT")
    expected = f"constdoubleVFoverRT=(V_m*({match[1]}))/(({match[2]})*({match[3]}));"
    if _canonical(source[begin:end]) != expected:
        raise ValueError("Pinned O'Hara VF/RT expression changed")
    frt = np.float32(faraday / (gas * temperature))
    source = (
        source[:begin]
        + f"const float VFoverRT=((float)V_m)*({_hex(frt)}f);\n"
        + f"  const float ghk_faraday=({_hex(np.float32(faraday))}f);"
        + source[end:]
    )
    for name, value in (("z_Ca", "2.0"), ("z_Na", "1.0"), ("z_K", "1.0")):
        source = re.sub(
            r"double " + name + r"(\s*)= " + re.escape(value) + ";",
            "float " + name + r"\1= " + value + "f;",
            source,
        )
    for name in ("Cai", "Cao", "Nai", "Nao", "Ki", "Ko"):
        source, count = re.subn(
            r"double gamma_" + name + r"(\s*)= ([0-9.]+);",
            r"float gamma_" + name + r"\1= \2f;",
            source,
        )
        if count != 1:
            raise ValueError("Pinned O'Hara GHK activity coefficients changed")
    for ion in ("Ca", "Na", "K"):
        source = _once(
            source,
            f"const double exp_z_{ion}{' ' if ion == 'K' else ''} = ghk_exp(z_{ion} * VFoverRT);",
            f"const float exp_z_{ion}=__expf(z_{ion}*VFoverRT);"
            f"const float ghk_g_{ion}=ghk_g(z_{ion}*VFoverRT);",
        )
        pattern = re.compile(
            r"(z_"
            + ion
            + r") \* \1 \* VFFoverRT\s*\*(\s*\([^;]*?\)) / \(exp_z_"
            + ion
            + r" - 1\.0f\);"
        )
        source, count = pattern.subn(r"\1 * ghk_faraday * ghk_g_" + ion + r" *\2;", source)
        if count != 1:
            raise ValueError(f"Pinned O'Hara Psi_{ion} expression changed")
    replacements = {
        "I_Nab=": (
            "I_Nab=(0x1.0000000000000p+0f) * P_Nab * z_Na * ghk_faraday * ghk_g_Na *"
            " (((float)Na_i) * exp_z_Na - (0x1.1800000000000p+7f));"
        ),
        "I_Cab=": (
            "I_Cab=(0x1.0000000000000p+0f) * P_Cab * z_Ca * ghk_faraday * ghk_g_Ca *"
            " (gamma_Cai * ((float)Ca_i) * exp_z_Ca - gamma_Cao * (0x1.ccccccccccccdp+0f));"
        ),
    }
    for start, new in replacements.items():
        begin, end = _statement(source, start + "(fabs(VFoverRT)<0.001?")
        old = _canonical(source[begin:end])
        ion = "Na" if start == "I_Nab=" else "Ca"
        if "VFFoverRT*" not in old or f"/(exp_z_{ion}-1.0f)" not in old:
            raise ValueError(f"Pinned O'Hara {start} expression changed")
        source = source[:begin] + new + source[end:]
    if "VFFoverRT" in source or "ghk_exp(" in source.split('extern "C"')[1]:
        raise ValueError("Selective FP32 GHK transform left an FP64 GHK expression")
    return _GHK_HELPER + source


def _ohara_fluxes(source):
    """Constant FP64 divisions become reciprocal multiplications; FP32 rates stay FP32."""
    taus = dict(re.findall(r"float (tau_diff_\w+|tau_tr)\s*= ([0-9.]+)f;", source))
    if set(taus) != {"tau_diff_Na", "tau_diff_Ca", "tau_diff_K", "tau_tr"}:
        raise ValueError("Pinned O'Hara diffusion/transfer time constants changed")
    for name, value in taus.items():
        reciprocal = _hex(1.0 / float(np.float32(value)))
        source = _once(source, f") / {name};", f") * ({reciprocal});")
    # The rate (not the concentration difference) is consumed in FP32.
    for line in (
        "const float dNa_i",
        "const float dNa_ss",
        "const float dK_i",
        "const float dK_ss",
    ):
        begin, end = _statement(source, line)
        statement = re.sub(r"\bJ_diff_(Na|K)\b", r"((float)J_diff_\1)", source[begin:end])
        source = source[:begin] + statement + source[end:]
    begin, end = _statement(source, "const float dCa_i")
    statement = re.sub(r"\bJ_diff_Ca\b", "((float)J_diff_Ca)", source[begin:end])
    source = source[:begin] + statement + source[end:]
    source = _once(
        source,
        "-(I_CaL-2.0*I_NaCa_ss)*0.5*util_3-J_diff_Ca,",
        "(double)(-(I_CaL-2.0f*I_NaCa_ss)*0.5f*util_3-(float)J_diff_Ca),",
    )
    source = _once(
        source, "double lower=-donor_s/volume_ratio;", "double lower=-donor_s*(1.0/volume_ratio);"
    )
    # The stimulus enters FP32 current sums.
    source = _once(source, "    + i_external;", "    + (float)i_external;")
    return _once(source, "I_Kb + i_external - 2.0f", "I_Kb + (float)i_external - 2.0f")


def _ohara_sr(source):
    old = """  double residual=((c+aa)*c+bb)*c+cc;
  double derivative=(3.*c+2.*aa)*c+bb;
  double refined=c-residual/derivative;
  if(refined>=0. && isfinite(refined))c=refined;"""
    new = """  // Two Newton steps with an FP32 reciprocal slope: the slope error (2^-23) only
  // scales the already small step, so 1e-7 -> 1e-14 -> roundoff. The original
  // rational residual test below still accepts or refines the result.
  for(int q=0;q<2;++q){
    double residual=((c+aa)*c+bb)*c+cc;
    double derivative=(3.*c+2.*aa)*c+bb;
    double refined=c-residual*(double)(1.0f/(float)derivative);
    if(refined>=0. && isfinite(refined))c=refined;
  }"""
    return _once(source, old, new)


def _hoist_loads(source):
    """Issue every state load at kernel entry (more loads in flight per warp)."""
    begin = source.index('extern "C" __global__ void ionic(')
    anchor = source.index("stretch=stretches[node];", begin) + len("stretch=stretches[node];")
    pattern = re.compile(
        r"(?m)^(?:float|double) \w+=(?:gates|state)\[\d+\*cell_count\+cell_index\];\n"
    )
    body = source[anchor:]
    loads = pattern.findall(body)
    body = pattern.sub("", body)
    return source[:anchor] + "\n" + "".join(loads) + body


_GATE_CLAMP = """
// fmin(fmax(r,0.0),1.0) for FP64 gates on integer bits (no FP64 pipe): negative and NaN
// values give 0, values above one give 1, others pass unchanged.
__device__ __forceinline__ double gate_clamp(double r){
 const long long b=__double_as_longlong(r);
 if(b<0LL||(b&0x7fffffffffffffffLL)>0x7ff0000000000000LL)return 0.0;
 return b>0x3ff0000000000000LL?1.0:r;
}
"""


def _atrial_fp64(source):
    """Fewer FP64 instructions with unchanged FP64 gate/concentration storage."""
    pattern = re.compile(r"(?m)^(\w+)=fmin\(fmax\((\1\+\(double\)\(.*\)),0\.0\),1\.0\);$")
    source, count = pattern.subn(r"\1=gate_clamp(\2);", source)
    if count != 12:
        raise ValueError(f"Expected 12 clamped atrial table gates, found {count}")
    # The upstream second clamp of m is idempotent after the clamped update.
    source = _once(source, "  m=fmin(1.,fmax(0.,m));\n", "")
    # Transfer and release rates are consumed in FP32 (the difference stays FP64).
    source = _once(
        source, "-I_tr*((0x1.642c8590b2164p-4f))", "-((float)I_tr)*((0x1.642c8590b2164p-4f))"
    )
    source = _once(source, "((I_tr-I_rel)/(1.0f+", "((((float)I_tr)-I_rel)/(1.0f+")
    source = _once(
        source,
        "__device__ __forceinline__ double ionic_fast_release_sigmoid(double x)"
        "{double e=(double)__expf((float)(-fabs(x)));return x>=0. ? 1./(1.+e) : e/(1.+e);}",
        "__device__ __forceinline__ float ionic_fast_release_sigmoid(double x)"
        "{float e=__expf((float)(-fabs(x)));return x>=0. ? 1.f/(1.f+e) : e/(1.f+e);}",
    )
    return _GATE_CLAMP + source


def selective_fp32_source(data):
    """Return ``(source, transforms)`` for one cell model; CPU only, no CUDA."""
    from cardioforger.electrical.ionic_algebra import algebra_ohara_source
    from cardioforger.electrical.ionic_fast_math import fast_ionic_source
    from cardioforger.electrical.ionic_rational import rational_ionic_source
    from cardioforger.electrical.ionic_specialization import specialize_parameters

    model = data.model
    transforms = {}
    source = ionic_cuda_source(model)
    if model == "ohara":
        source, transforms["algebra"] = algebra_ohara_source(source, eighth_powers=True)
    source = specialize_parameters(source, data.parameters)
    source, transforms["rational"] = rational_ionic_source(source, model)
    source, transforms["fast"] = fast_ionic_source(source, model)
    source = _selective_ohara(source) if model == "ohara" else _selective_atrial(source)
    source = _GHK_EXP + re.sub(r"exp\((z_(?:Ca|Na|K) \* VFoverRT)\)", r"ghk_exp(\1)", source)
    if model == "ohara":
        source = _float_gates(_index_abi(source), data.metadata["states"][:OHARA_GATES])
        # Loads at entry: the kernel was memory-latency bound at ~4.5 warps per scheduler.
        source = _hoist_loads(_ohara_sr(_ohara_fluxes(_ohara_ghk(source))))
    else:
        source = _index_abi(_atrial_fp64(source))
    return ischaemia_source(source, data), transforms


def selective_fp32_metadata(data, source, transforms):
    """Execution metadata; ``arithmetic_policy`` is the restart provenance label."""
    return {
        "backend": "selective_fp32",
        "source_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "parameter_sha256": hashlib.sha256(data.parameters.tobytes()).hexdigest(),
        "precision": SELECTIVE_FP32_PRECISION,
        "arithmetic_policy": SELECTIVE_FP32_POLICY,
        "compiler_options": list(SELECTIVE_FP32_OPTIONS),
        "transforms": transforms,
    }


def selective_fp32_tables(data):
    """FP32 lookup tables; Courtemanche decay rows become ``1 - decay`` increments."""
    tables = data.tables.astype(np.float32)
    if data.model == "courtemanche":
        for row in atrial_decay_rows():
            tables[row] = (1.0 - data.tables[row]).astype(np.float32)
    return tables


class GateMirror:
    """Float32 gate rows of an OHara population, mirrored into its FP64 state."""

    def __init__(self, population, rows):
        self.population, self.rows = population, rows
        self.gates = torch.empty(
            (rows, population.count), dtype=torch.float32, device=population.state.device
        )
        self.reload()

    def reload(self):
        state = self.population.state
        self.gates.copy_(state[: self.rows])
        self.source, self.version = state, state._version

    def ensure(self):
        """Reload after a foreign write (rollback ``copy_``, checkpoint rebinding)."""
        state = self.population.state
        if state is not self.source or state._version != self.version:
            self.reload()

    def publish(self):
        state = self.population.state
        state[: self.rows].copy_(self.gates)
        self.source, self.version = state, state._version
