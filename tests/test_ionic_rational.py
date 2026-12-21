"""Independent scalar and range checks for optional FP64 identities."""

import ctypes
import shutil
import subprocess
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
import pytest

from cardioforger.electrical.ghk import ionic_cuda_source
from cardioforger.electrical.ionic import CellData
from cardioforger.electrical.ionic_rational import (
    _HELPERS,
    rational_ionic_source,
)

PREAMBLE = """
#include <cmath>
using namespace std;
#define __device__
#define __global__
#define __forceinline__ inline
struct dim {int x=0;}; dim blockIdx,threadIdx; dim blockDim{1};
"""
FIXTURES = Path(__file__).resolve().parents[1] / "data/main-root5/prepared/electrical-main"


def compile_cpp(path, source, functions):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Requires C++ compiler for independent FP64 scalar execution")
    path.write_text(PREAMBLE + source)
    library = path.with_suffix(".so")
    subprocess.run(
        [
            compiler,
            "-O2",
            "-std=c++17",
            "-ffp-contract=off",
            "-fno-fast-math",
            "-shared",
            "-fPIC",
            str(path),
            "-o",
            str(library),
        ],
        check=True,
        capture_output=True,
    )
    lib = ctypes.CDLL(str(library))
    return [getattr(lib, name) for name in functions]


def test_pinned_shapes_counts_and_reference_noop():
    original = ionic_cuda_source("ohara")
    candidate, metadata = rational_ionic_source(original, "ohara")
    assert metadata["flux_groups"] == 3
    assert metadata["activation_ratios"] == metadata["squared_activation_ratios"] == 2
    assert "(0.0/0.0)" in candidate
    assert "double Ca_jsr=state[36*cell_count+cell_index];" in candidate
    assert "float" not in candidate
    assert "pow((3.8e-05 / Ca_i), 1.4)" in candidate
    with pytest.raises(ValueError):
        rational_ionic_source(candidate, "ohara")
    courte = ionic_cuda_source("courtemanche")
    assert rational_ionic_source(courte, "courtemanche")[0] == courte


def test_activation_ranges_high_precision_and_original_fallback(tmp_path):
    one, square = compile_cpp(
        tmp_path / "helpers.cpp",
        _HELPERS
        + """
extern "C" double one(double x,double k){return ionic_rational_one(x,k);}
extern "C" double square(double x,double k){return ionic_rational_square(x,k);}
""",
        ["one", "square"],
    )
    for func in (one, square):
        func.argtypes = [ctypes.c_double, ctypes.c_double]
        func.restype = ctypes.c_double
    with localcontext() as ctx:
        ctx.prec = 80
        for x in np.logspace(-100, 100, 27):
            for k in np.logspace(-100, 100, 27):
                xx, kk = Decimal(float(x)), Decimal(float(k))
                for power, func in ((1, one), (2, square)):
                    expected = float(xx**power / (xx**power + kk**power))
                    assert abs(func(x, k) - expected) <= 4e-16
    # Avoid an overflowing intermediate while retaining a representable
    # subnormal result; this is arithmetic range robustness, not physiology.
    improved = square(1e-100, 1e60)
    with np.errstate(over="ignore"):
        original = 1.0 / (1.0 + (np.float64(1e60) / 1e-100) ** 2)
    assert original == 0.0
    assert improved > 0.0
    assert abs(improved - 1e-320) <= np.nextafter(0.0, 1.0)
    # Outside the guarded positive domain, exactly preserve native expression
    # outcomes, including NaN, infinities, poles and signed zero.
    for x in (0.0, -0.0, -1.0, np.inf, -np.inf, np.nan, 1e-200, 1e200):
        for k in (0.0, -1.0, 1e-4, np.inf, np.nan):
            with np.errstate(all="ignore"):
                ratio = np.float64(k) / np.float64(x)
                expected = [1 / (1 + ratio), 1 / (1 + ratio * ratio)]
            for func, ref in zip((one, square), expected, strict=True):
                actual = func(x, k)
                assert (np.isnan(ref) and np.isnan(actual)) or actual == ref


@pytest.mark.parametrize("sr", (0, 1))
def test_full_cell_100_native_updates_independent_scalar(tmp_path, sr):
    original = ionic_cuda_source("ohara")
    candidate, _ = rational_ionic_source(original, "ohara")
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    functions = []
    for name, source in (("reference", original), ("rational", candidate)):
        func = compile_cpp(tmp_path / (name + ".cpp"), source, ["ionic"])[0]
        func.argtypes = [
            ctypes.c_int,
            pointer,
            pointer,
            pointer,
            ctypes.c_int,
            pointer,
            pointer,
            pointer,
            ctypes.c_double,
            ctypes.c_int,
            pointer,
        ]
        functions.append(func)
    for name in ("ohara_endo", "ohara_mid", "ohara_epi"):
        path = FIXTURES / (name + ".bin")
        if not path.exists():
            pytest.skip("Requires pinned native OHara binary fixtures")
        data = CellData.load(path, "ohara")
        for row in data.references:
            states = [data.initial_state.copy(), data.initial_state.copy()]
            outputs = [np.empty(1), np.empty(1)]
            voltage, stimulus, stretch = [np.array([row[i]]) for i in (0, 2, 1)]
            for _ in range(100):
                for func, state, output in zip(functions, states, outputs, strict=True):
                    func(
                        1,
                        state,
                        data.parameters,
                        data.tables,
                        4000,
                        voltage,
                        stimulus,
                        stretch,
                        data.metadata["dt_seconds"],
                        sr,
                        output,
                    )
                np.testing.assert_allclose(states[1], states[0], rtol=2e-12, atol=2e-14)
                np.testing.assert_allclose(outputs[1], outputs[0], rtol=2e-12, atol=2e-14)


def test_changed_denominator_and_nonlinear_flux_fail_closed():
    source = ionic_cuda_source("ohara")
    for bad in (
        source.replace(
            "x_1_i / (x_1_i + x_2_i + x_3_i + x_4_i)", "x_1_i / (x_1_i + x_2_i + x_3_i - x_4_i)", 1
        ),
        source.replace("E_4_i * k_7_i", "E_4_i * E_4_i * k_7_i", 1),
    ):
        with pytest.raises(ValueError, match="Pinned"):
            rational_ionic_source(bad, "ohara")


def test_flux_cancellation_against_decimal80_absolute_oracle():
    # Independent linear flux identity. Relative error at equilibrium is
    # undefined; bound absolute roundoff against summed gross flux instead.
    rng = np.random.default_rng(61028)
    with localcontext() as context:
        context.prec = 80
        for scale in np.logspace(-30, 30, 13):
            for _ in range(20):
                x = np.exp(rng.uniform(-2, 2, 4)) * scale
                # Both NCXNa subtractions balanced independently, perturbing
                # around equilibrium by a few representable-double ulps.
                a, b = np.exp(rng.uniform(-5, 5, 2))
                c = x[0] * a / x[3]
                d = x[1] * b / x[2]
                for perturb in (1.0, np.nextafter(1.0, 2.0), np.nextafter(1.0, 0.0)):
                    c *= perturb
                    coefficients = np.array([-3 * a, -b, d, 3 * c])
                    for terms in (coefficients, coefficients[:2], coefficients[2:]):
                        indices = (
                            np.arange(4)
                            if len(terms) == 4
                            else (np.arange(2) if terms[0] < 0 else np.arange(2, 4))
                        )
                        denominator = ((x[0] + x[1]) + x[2]) + x[3]
                        folded = (
                            sum(x[i] * v for i, v in zip(indices, terms, strict=True)) / denominator
                        )
                        normalized = sum(
                            (x[i] / denominator) * v for i, v in zip(indices, terms, strict=True)
                        )
                        xx = [Decimal(float(v)) for v in x]
                        exact = float(
                            sum(
                                xx[i] * Decimal(float(v))
                                for i, v in zip(indices, terms, strict=True)
                            )
                            / sum(xx)
                        )
                        gross = sum(
                            abs((x[i] / denominator) * v)
                            for i, v in zip(indices, terms, strict=True)
                        )
                        assert abs(folded - exact) <= 32 * np.finfo(float).eps * gross
                        assert abs(normalized - exact) <= 32 * np.finfo(float).eps * gross


def test_cli_rational_requires_explicit_selection(monkeypatch):
    import cardioforger.cli as cli

    observed = []
    monkeypatch.setattr(cli, "simulate", lambda args: observed.append(args.ionic_execution) or 0)
    command = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        command.extend(("--" + name, "/unused"))
    assert cli.main([*command, "--ionic-execution", "experimental_rational"]) == 0
    assert observed == ["experimental_rational"]
