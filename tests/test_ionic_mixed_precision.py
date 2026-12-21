"""Experimental rate precision: protected arithmetic, history and native fixtures."""

import ctypes
import hashlib
import re
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ghk import ASSIGNMENTS, ionic_cuda_source
from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_health import CONCENTRATION_STATES, SIGNED_FLUX_STATES
from cardioforger.electrical.ionic_mixed_precision import (
    MIXED_IONIC_POLICY,
    mixed_ohara_source,
)

FIXTURES = cell_fixture_directory()


def test_reviewed_generated_body_and_fp64_protected_regions():
    original = ionic_cuda_source("ohara")
    mixed = mixed_ohara_source(original)
    marker = "// SPDX-License-Identifier: GPL-3.0-only"
    assert hashlib.sha256(mixed[mixed.index(marker) :].encode()).hexdigest() == (
        "15e6c6ce97783efc6a442068924c843b7ab58370ed8d0908e36eb89cabca5abf"
    )
    assert mixed.split("  /// CaMK constants", 1)[0] == original.split("  /// CaMK constants", 1)[0]
    assert mixed.split("  /// Concentrations", 1)[1] == original.split("  /// Concentrations", 1)[1]
    for statement, _analytic in ASSIGNMENTS.values():
        assert mixed.count(statement) == 1
    assert mixed.count("expm1f(") == 31
    assert len(re.findall(r"\bdouble \w+=state\[", mixed)) == 41
    assert len(re.findall(r"\bstate\[\d+\*cell_count\+cell_index\]=\w+;", mixed)) == 41
    assert "const double J_diff_K  = (K_ss - K_i) / tau_diff_K;" in mixed
    assert "const double J_diff_Na = (Na_ss - Na_i) / tau_diff_Na;" in mixed
    assert "const double J_diff_Ca = (Ca_ss - Ca_i) / tau_diff_Ca;" in mixed
    assert "const double J_tr = (Ca_nsr - Ca_jsr) / tau_tr;" in mixed
    assert "double tau_tr          = 100.0;" in mixed


@pytest.mark.parametrize("model,ghk", [("courtemanche", "upstream"), ("ohara", "analytic")])
def test_unreviewed_source_fails_closed(model, ghk):
    with pytest.raises(ValueError, match="pinned original OHara"):
        mixed_ohara_source(ionic_cuda_source(model, ghk))


def test_modified_body_and_unsupported_combination_fail_before_cuda_import():
    source = ionic_cuda_source("ohara").replace("tau_m", "different_tau")
    with pytest.raises(ValueError, match="pinned original OHara"):
        mixed_ohara_source(source)
    with pytest.raises(ValueError, match="upstream GHK"):
        IonicPopulation(
            SimpleNamespace(model="ohara"), 1, execution_backend="mixed_rates", ghk_mode="analytic"
        )


def test_fp64_history_and_compartment_subtraction_preserve_small_values():
    initial, delta = np.float64(145), np.float64(1e-8)
    fp32, fp64 = np.float32(initial), initial
    for _ in range(1000):
        fp32 = np.float32(fp32 + np.float32(delta))
        fp64 += delta
    assert fp32 == initial
    assert abs(fp64 - (initial + 1000 * delta)) < 1e-10
    other = initial + np.float64(2e-6)
    assert np.float32(other) - np.float32(initial) == 0
    assert other - initial > 0


def test_near_equilibrium_sr_gradient_is_not_subtracted_after_fp32_cast():
    jsr = np.float64(1.2)
    nsr = jsr + np.float64(1e-8)
    assert np.float32(nsr) - np.float32(jsr) == 0
    assert (nsr - jsr) / 100 > 0
    source = ionic_cuda_source("ohara")
    actual = mixed_ohara_source(source)
    start = source.index("  /// J_tr\n")
    end = source.index(";", source.index("const double J_tr", start)) + 1
    assert source[start:end] in actual
    # Current outputs already have FP64 declarations in the preserved prefix;
    # rate intermediates may be FP32, but the original tail sums FP64 outputs.
    header = actual.split("  /// CaMK constants", 1)[0]
    for name in ("I_to", "I_Kr", "I_Ks", "I_K1", "I_Kb"):
        assert "double " + name + "=0;" in header


@pytest.fixture(scope="module")
def cpu_kernels(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires C++ compiler for independent scalar precision check")
    directory = tmp_path_factory.mktemp("ionic-mixed")
    preamble = """
#include <cmath>
using namespace std;
#define __global__
#define __device__
struct Dimension { int x; };
const Dimension blockDim{1}, blockIdx{0}, threadIdx{0};
"""
    original = ionic_cuda_source("ohara")
    functions = []
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    for name, source in (("native", original), ("mixed", mixed_ohara_source(original))):
        path, library = directory / (name + ".cpp"), directory / (name + ".so")
        path.write_text(preamble + source)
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
            text=True,
        )
        function = ctypes.CDLL(str(library)).ionic
        function.argtypes = [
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
        function.restype = None
        functions.append(function)
    return functions


def fixture(name):
    path = FIXTURES / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires pinned independently exported native C++ fixtures")
    return CellData.load(path, "ohara")


def apply(function, data, state, voltage, *, srmode=0, stimulus=0.0, stretch=1.0):
    output = np.empty(1)
    function(
        1,
        state,
        data.parameters,
        data.tables,
        4000,
        np.array([voltage]),
        np.array([stimulus]),
        np.array([stretch]),
        data.metadata["dt_seconds"],
        srmode,
        output,
    )
    return output[0]


@pytest.mark.parametrize("subtype", ["endo", "epi", "mid"])
def test_independent_native_cpp_records_all_named_states(cpu_kernels, subtype):
    data = fixture("ohara_" + subtype)
    for row in data.references:
        for arm, function in enumerate(cpu_kernels):
            state = data.initial_state.copy()
            output = apply(function, data, state, row[0], stimulus=row[2], stretch=row[1])
            if arm == 0:
                np.testing.assert_array_equal(state, row[4:])
                assert output == row[3]
            else:
                assert abs(output - row[3]) < 2e-7
                assert np.isfinite(state).all()
                for i, name in enumerate(data.metadata["states"]):
                    error = abs(state[i] - row[4 + i])
                    if name in CONCENTRATION_STATES | SIGNED_FLUX_STATES:
                        assert error <= 1e-7 * max(1, abs(row[4 + i]))
                    else:
                        assert error < 2e-6


@pytest.mark.parametrize("exponent", [3, 5, 7, 9, 11, 12])
@pytest.mark.parametrize("sign", [-1, 1])
def test_near_zero_preserves_fp64_ghk_finiteness(cpu_kernels, exponent, sign):
    data = fixture("ohara_endo")
    outputs = []
    for function in cpu_kernels:
        state = data.initial_state.copy()
        state[:29] = 0.5  # Nonzero calcium-channel gates expose GHK total currents.
        output = apply(function, data, state, sign * 10.0 ** (-exponent), srmode=1)
        assert np.isfinite(output) and np.isfinite(state).all()
        outputs.append(output)
    assert abs(outputs[0] - outputs[1]) < 2e-7


def test_exact_zero_keeps_known_upstream_singularity_explicit(cpu_kernels):
    data = fixture("ohara_endo")
    for function in cpu_kernels:
        state = data.initial_state.copy()
        assert not np.isfinite(apply(function, data, state, 0.0, srmode=1))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize(
    "name,model",
    [
        ("ohara_endo", "ohara"),
        ("ohara_epi", "ohara"),
        ("ohara_mid", "ohara"),
        ("CourtemancheEtAl", "courtemanche"),
        ("CourtemancheEtAl_CT", "courtemanche"),
        ("CourtemancheEtAl_APG", "courtemanche"),
    ],
)
def test_cuda_opt_in_keeps_fp64_abi_and_courtemanche_exact(name, model):
    path = FIXTURES / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires pinned independently exported C++ fixtures")
    data = CellData.load(path, model)
    native = IonicPopulation(data, 8, "cuda:0", execution_backend="specialized_scheduled")
    candidate = IonicPopulation(data, 8, "cuda:0", execution_backend="mixed_rates")
    inputs = [torch.tensor(data.references[:, i], device="cuda:0") for i in (0, 2, 1)]
    expected, actual = native.step(*inputs), candidate.step(*inputs)
    assert all(
        getattr(candidate, name).dtype == torch.float64
        for name in ("state", "parameters", "tables", "voltage", "stimulation", "stretch", "output")
    )
    assert candidate.execution_metadata["experimental_precision_policy"] == MIXED_IONIC_POLICY
    assert candidate.execution_metadata["mixed_rate_arithmetic"] == (model == "ohara")
    if model == "courtemanche":
        assert (
            candidate.execution_metadata["source_sha256"]
            == native.execution_metadata["source_sha256"]
        )
        torch.testing.assert_close(candidate.state, native.state, rtol=0, atol=0)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    else:
        torch.testing.assert_close(candidate.state, native.state, rtol=2e-6, atol=2e-7)
        torch.testing.assert_close(actual, expected, rtol=0, atol=2e-7)
    before = candidate.state.clone()
    candidate.parameters[0].add_(0.01)
    with pytest.raises(ValueError, match="immutable"):
        candidate.step(*inputs)
    torch.testing.assert_close(candidate.state, before, rtol=0, atol=0)
