"""Experimental FP64 OHara algebra, with separately identified rounding policy.

Replace small integer powers by multiplication and division by positive literal
constants by multiplication with an FP64 reciprocal. State, tables, accumulation,
transcendentals, clocks and compiler contraction policy remain unchanged. These
rewrites change rounding; they are not bitwise-equivalent execution scheduling.
Only pinned generated sources are accepted. Apply before parameter specialization.
"""

import re

from cardioforger.electrical.ionic_scheduling import schedule_ohara_gate_state

ALGEBRA_POLICY = "experimental-ohara-fp64-algebra-v1"
ALGEBRA_POW8_FMA_POLICY = "experimental-ohara-fp64-algebra-pow8-fma-v1"
ALGEBRA_POW8_FMA_PRECISION = (
    "FP64 state, tables and arithmetic; integer powers 2/3/4/8 by multiplication, "
    "literal divisors by rounded FP64 reciprocals; OHara --fmad=true, no fast-math"
)
ALGEBRA_PRECISION = (
    "FP64 state, tables and arithmetic; integer powers 2/3/4 by multiplication, "
    "literal divisors by rounded FP64 reciprocals; --fmad=false, no fast-math"
)
_PROTECTED = re.compile(r'//[^\n]*|/\*[\s\S]*?\*/|"(?:\\.|[^"\\])*"')
_DIVISOR = re.compile(r"/\s*(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?)(?![\w.])")
_HELPERS = (
    "__device__ double ipow2(double x){return x*x;}\n"
    "__device__ double ipow3(double x){return (x*x)*x;}\n"
    "__device__ double ipow4(double x){double y=x*x;return y*y;}\n"
)


def algebra_ohara_source(source, *, eighth_powers=False):
    """Return the scheduled FP64 source and exact rewrite counts.

    The existing scheduler validates the entire original/analytic generated body
    before any rewrite. Balanced argument parsing evaluates a power's base once;
    fractional/parameter exponents and expression divisors remain untouched.
    """
    source = schedule_ohara_gate_state(source)
    masked = _PROTECTED.sub(lambda match: " " * len(match[0]), source)
    changes = []
    for match in re.finditer(r"\bpow\s*\(", masked):
        start = end = match.end()
        depth, comma = 1, None
        while depth:
            character = masked[end]
            if character == "(":
                depth += 1
            elif character == ")":
                depth -= 1
            elif character == "," and depth == 1:
                comma = end
            end += 1
        exponent = masked[comma + 1 : end - 1].strip() if comma is not None else ""
        if exponent in (("2.0", "3.0", "4.0", "8.0") if eighth_powers else ("2.0", "3.0", "4.0")):
            changes.append(
                (match.start(), end, f"ipow{int(float(exponent))}({source[start:comma]})")
            )
    for start, end, replacement in reversed(changes):
        source = source[:start] + replacement + source[end:]
    source = (
        (
            "__device__ double ipow8(double x){double a=x*x;double b=a*a;return b*b;}\n"
            if eighth_powers
            else ""
        )
        + _HELPERS
        + source
    )
    masked = _PROTECTED.sub(lambda match: " " * len(match[0]), source)
    # Preserve the original invalid-table 0/0 sentinel exactly.
    divisors = [match for match in _DIVISOR.finditer(masked) if float(match["number"]) > 0]
    for match in reversed(divisors):
        value = float(match["number"])
        source = source[: match.start()] + "* (" + (1 / value).hex() + ")" + source[match.end() :]
    return source, {"integer_powers": len(changes), "reciprocals": len(divisors)}
