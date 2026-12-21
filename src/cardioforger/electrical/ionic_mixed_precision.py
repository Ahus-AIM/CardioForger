"""Experimental OHara FP32 rates with FP64 history and sensitive arithmetic.

This is an arithmetic approximation, not an execution-equivalent optimization.
All 41 state values, their accumulation, the voltage, native tables/clock and
buffers remain FP64. Inter-compartment differences, five GHK factors and the
concentration/buffer/conservative-SR tail retain original FP64 expressions.
Upstream release/uptake flux rates still use approximate FP32 intermediates.
Courtemanche is outside this transformation. No new floor or clamp is introduced.
Short component screens do not establish coupled or multi-beat drift accuracy.
"""

import hashlib
import json
import re
from pathlib import Path

from cardioforger.electrical.ghk import ASSIGNMENTS, UPSTREAM_SHA256

MIXED_IONIC_POLICY = "experimental-ohara-fp32-rates-fp64-history-v1"
MIXED_IONIC_PRECISION = (
    "Experimental FP32 OHara rate/current algebra; FP64 state/accumulation, "
    "voltage, GHK factors, compartment differences including J_tr, concentration/"
    "buffer/conservative-SR arithmetic; approximate upstream release/uptake rates; "
    "unchanged FP64 Courtemanche; --fmad=false, no fast-math"
)
_TOKEN = re.compile(
    r'(?P<comment>//[^\n]*|/\*[\s\S]*?\*/)|(?P<string>"(?:\\.|[^"\\])*")'
    r"|(?P<identifier>\b[A-Za-z_]\w*\b)"
    r"|(?P<number>(?:\d+\.\d*|\.\d+|\d+)(?:[eE][+-]?\d+)?[fFlL]?)"
)
_FUNCTIONS = {name: name + "f" for name in ("exp", "log", "pow", "sqrt", "fmin", "fmax", "fabs")}
_GHK_DEPENDENCIES = (
    "VFFoverRT",
    "VFoverRT",
    "z_Ca",
    "z_Na",
    "z_K",
    "exp_z_Ca",
    "exp_z_Na",
    "exp_z_K",
    "gamma_Cai",
    "gamma_Cao",
    "gamma_Nai",
    "gamma_Nao",
    "gamma_Ki",
    "gamma_Ko",
)


def _require(condition, message):
    if not condition:
        raise ValueError("Mixed ionic source structure changed: " + message)


def mixed_ohara_source(source):
    """Transform only the pinned original OHara body, preserving any prefix.

    Apply before parameter specialization. Unknown bodies, scheduled bodies and
    the separate analytic-GHK policy fail closed. Float literals and functions
    are explicit; parameter/state reads enter FP32 only at reviewed boundaries.
    FP64 gate accumulation uses small ``-expm1f`` increments to avoid rounding
    a near-one decay to one. This still quantizes rate equilibria/time constants.
    """
    marker = "// SPDX-License-Identifier: GPL-3.0-only"
    start = source.find(marker)
    if start < 0 or hashlib.sha256(source[start:].encode()).hexdigest() != UPSTREAM_SHA256:
        raise ValueError("Mixed ionic rates require the pinned original OHara body")
    before, body = source.split("  /// CaMK constants", 1)
    middle, after = body.split("  /// Concentrations", 1)
    states = json.loads(Path(__file__).with_name("ionic_ohara.json").read_text())["states"]
    names = {*states, "tinc", "V_m", "lambda_m"}
    read = re.compile(r"\b(" + "|".join(sorted(names, key=len, reverse=True)) + r")\b")

    def fp32(expression):
        def token(match):
            kind, value = match.lastgroup, match.group()
            if kind == "identifier":
                return "float" if value == "double" else _FUNCTIONS.get(value, value)
            if kind == "number" and ("." in value or "e" in value.lower()):
                return value.rstrip("fFlL") + "f"
            return value

        converted = _TOKEN.sub(token, expression)
        converted = read.sub(lambda match: "((float)" + match.group() + ")", converted)
        return re.sub(
            r"parameters\[\d+\]", lambda match: "((float)" + match.group() + ")", converted
        )

    protected = []
    for old, _new in ASSIGNMENTS.values():
        _require(middle.count(old) == 1, "GHK assignment")
        key = "MIXEDGHK" + str(len(protected)) + "TOKEN"
        protected.append((key, old))
        middle = middle.replace(old, key)
    for name in _GHK_DEPENDENCIES:
        declaration = re.compile(r"(?m)^\s*(?:const )?double " + name + r"\s*=[^;]+;")
        matches = list(declaration.finditer(middle))
        _require(len(matches) == 1, "GHK dependency " + name)
        old = matches[0].group()
        key = "MIXEDGHK" + str(len(protected)) + "TOKEN"
        protected.append((key, old))
        middle = middle.replace(old, key)

    updates = []
    pattern = re.compile(r"(?m)^\s*(\w+)\s*=\s*(.*?)\s*-\s*\((.*?)\s*-\s*\1\)\s*\*\s*exp\((.*?)\);")

    def update(match):
        name, inf, repeated, argument = match.groups()
        _require(name in states, "Rush-Larsen state")
        _require(re.sub(r"\s", "", inf) == re.sub(r"\s", "", repeated), "Rush-Larsen target")
        key = "MIXEDUPDATE" + str(len(updates)) + "TOKEN"
        text = (
            name
            + " += ((double)("
            + fp32(inf)
            + ") - "
            + name
            + ") * (double)(-expm1f("
            + fp32(argument)
            + "));"
        )
        updates.append((key, text))
        return "\n" + key

    middle = pattern.sub(update, middle)
    _require(len(updates) == 31, "31 Rush-Larsen updates required")
    # FP64 storage cannot recover a gradient already lost by casting two nearly
    # equal concentrations to FP32 before subtracting them.
    flux_start = middle.index("  /// diffusion fluxes J_diff_Na, J_diff_Ca, J_diff_K")
    flux_end = middle.index("  /// SR Calcuim release flux J_rel", flux_start)
    compartment_flux = middle[flux_start:flux_end]
    middle = middle[:flux_start] + "MIXEDCOMPARTMENTFLUXTOKEN\n" + middle[flux_end:]
    transfer_start = middle.index("  /// J_tr\n")
    transfer_end = middle.index(";", middle.index("const double J_tr", transfer_start)) + 1
    sr_transfer = middle[transfer_start:transfer_end]
    middle = middle[:transfer_start] + "MIXEDSRTRANSFERFLUXTOKEN" + middle[transfer_end:]
    old = "  CaMK_trap += tinc * dCaMK_trap;"
    _require(middle.count(old) == 1, "CaMK Euler update")
    middle = middle.replace(old, "MIXEDEULERTOKEN")
    converted = fp32(middle)
    for key, text in updates:
        _require(converted.count(key) == 1, "Rush-Larsen marker")
        converted = converted.replace(key, text)
    converted = converted.replace(
        "MIXEDEULERTOKEN", "CaMK_trap += (double)(((float)tinc) * dCaMK_trap);"
    )
    converted = converted.replace("MIXEDCOMPARTMENTFLUXTOKEN\n", compartment_flux)
    converted = converted.replace("MIXEDSRTRANSFERFLUXTOKEN", sr_transfer)
    for key, text in protected:
        _require(converted.count(key) == 1, "GHK marker")
        converted = converted.replace(key, text)
    return before + "  /// CaMK constants" + converted + "  /// Concentrations" + after
