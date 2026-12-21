"""FP64 algebra rewrites retain native ABI and independent scalar accuracy."""

import ctypes
import hashlib
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ghk import ionic_cuda_source
from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_algebra import (
    ALGEBRA_POLICY,
    ALGEBRA_POW8_FMA_POLICY,
    algebra_ohara_source,
)
from cardioforger.electrical.ionic_specialization import specialize_parameters

FIXTURES = cell_fixture_directory()


@pytest.mark.parametrize("mode", ("upstream", "analytic"))
def test_reviewed_algebra_keeps_state_tables_and_fractional_powers(mode):
    original = ionic_cuda_source("ohara", mode)
    candidate, counts = algebra_ohara_source(original)
    assert counts == {"integer_powers": 18, "reciprocals": 65}
    assert "(0.0/0.0)" in candidate
    assert "pow((3.8e-05 / Ca_i), 1.4)" in candidate
    assert "double Ca_jsr=state[36*cell_count+cell_index];" in candidate
    assert "state[36*cell_count+cell_index]=Ca_jsr;" in candidate
    assert len(re.findall(r"\bdouble \w+=state\[", candidate)) == 41
    assert "float" not in candidate
    assert "// Generated from KIT-IBT/CardioMechanics" in candidate


def test_upstream_mid_source_matches_the_archived_80_bit_oracle_candidate():
    path = FIXTURES / "ohara_mid.bin"
    if not path.exists():
        pytest.skip("Requires independently exported upstream ionic fixture")
    source, _ = algebra_ohara_source(ionic_cuda_source("ohara"))
    source = specialize_parameters(source, CellData.load(path, "ohara").parameters)
    # This is the same rewrite as in production, not a new one.
    assert hashlib.sha256(source.encode()).hexdigest() == (
        "33e798a798ad88b56064b14ae64bd72273d9e382c36e1197fb075cdb41c095bb"
    )


def test_unknown_or_already_rewritten_source_is_rejected():
    source = ionic_cuda_source("ohara")
    for invalid in (
        source.replace("tau_m", "different_tau"),
        ionic_cuda_source("courtemanche"),
        algebra_ohara_source(source)[0],
    ):
        with pytest.raises(ValueError, match="pinned"):
            algebra_ohara_source(invalid)


@pytest.mark.parametrize(
    "selected", (None, "experimental_algebra", "experimental_algebra_pow8_fma")
)
def test_cli_requires_explicit_selection_of_the_algebra_backends(monkeypatch, selected):
    import cardioforger.cli as cli

    observed = []
    monkeypatch.setattr(cli, "simulate", lambda args: observed.append(args.ionic_execution) or 0)
    command = ["simulate"]
    for name in ("case", "electrical", "mapping", "settings", "output"):
        command.extend(("--" + name, "/unused"))
    if selected:
        command.extend(("--ionic-execution", selected))
    assert cli.main(command) == 0
    assert observed == [selected or "selective_fp32"]


@pytest.fixture(
    scope="module",
    params=(("upstream", False), ("analytic", False), ("upstream", True), ("analytic", True)),
)
def scalar_kernels(request, tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires C++ compiler for independent scalar accuracy")
    root = tmp_path_factory.mktemp("ionic-algebra")
    mode, pow8_fma = request.param
    original = ionic_cuda_source("ohara", mode)
    candidate, _ = algebra_ohara_source(original, eighth_powers=pow8_fma)
    preamble = """
#include <cmath>
using namespace std;
#define __global__
#define __device__
struct Dimension { int x; };
const Dimension blockDim{1}, blockIdx{0}, threadIdx{0};
"""
    kernels = []
    for label, source in (("original", original), ("algebra", candidate)):
        path, library = root / (label + ".cpp"), root / (label + ".so")
        path.write_text(preamble + source)
        subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++17",
                "-ffp-contract=fast" if label == "algebra" and pow8_fma else "-ffp-contract=off",
                *(["-march=native"] if label == "algebra" and pow8_fma else []),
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
        pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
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
        kernels.append(function)
    return mode, kernels


@pytest.mark.parametrize("name", ("ohara_endo", "ohara_mid", "ohara_epi"))
@pytest.mark.parametrize("sr", (0, 1))
def test_scalar_evolving_states_native_fixtures_and_invalid_voltage(scalar_kernels, name, sr):
    mode, kernels = scalar_kernels
    path = FIXTURES / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires independently exported upstream ionic fixture")
    data = CellData.load(path, "ohara")
    rows = list(data.references)
    if mode == "analytic":
        zero = data.references[0].copy()
        zero[:3] = (0.0, 1.0, 0.0)
        rows.append(zero)
    for row in rows:
        states = [data.initial_state.copy(), data.initial_state.copy()]
        voltage, stimulus, stretch = (np.array([row[index]]) for index in (0, 2, 1))
        outputs = [np.empty(1), np.empty(1)]
        for step in range(100):
            for kernel, state, output in zip(kernels, states, outputs, strict=True):
                kernel(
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
            if step == 0 and sr == 0 and mode == "upstream":
                np.testing.assert_allclose(states[1], row[4:], rtol=2e-12, atol=2e-14)
                np.testing.assert_allclose(outputs[1][0], row[3], rtol=2e-12, atol=2e-14)
        before = states[1].copy()
        voltage[0] = 1.0
        kernels[1](
            1,
            states[1],
            data.parameters,
            data.tables,
            4000,
            voltage,
            stimulus,
            stretch,
            data.metadata["dt_seconds"],
            sr,
            outputs[1],
        )
        np.testing.assert_array_equal(states[1], before)
        assert np.isnan(outputs[1][0])


@pytest.mark.parametrize(
    "model,name", (("ohara", "ohara_epi"), ("courtemanche", "CourtemancheEtAl"))
)
@pytest.mark.parametrize("backend", ("experimental_algebra", "experimental_algebra_pow8_fma"))
def test_cuda_backend_preserves_abi_identity_and_partial_blocks(model, name, backend):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for arithmetic backend qualification")
    path = FIXTURES / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires independently exported upstream ionic fixture")
    data = CellData.load(path, model)
    options = {"sr_release_mode": "conservative"} if model == "ohara" else {}
    reference = IonicPopulation(data, 257, execution_backend="specialized_scheduled", **options)
    candidate = IonicPopulation(data, 257, execution_backend=backend, **options)
    voltage = torch.linspace(-0.085, 0.025, 257, device="cuda", dtype=torch.float64)
    for _ in range(100):
        expected = reference.step(voltage)
        actual = candidate.step(voltage)
    torch.testing.assert_close(actual, expected, rtol=2e-12, atol=2e-14)
    torch.testing.assert_close(candidate.state, reference.state, rtol=2e-12, atol=2e-14)
    assert candidate.state.dtype == torch.float64
    if model == "ohara":
        assert candidate.execution_metadata["experimental_arithmetic_policy"] == (
            ALGEBRA_POW8_FMA_POLICY
            if backend == "experimental_algebra_pow8_fma"
            else ALGEBRA_POLICY
        )
        if backend == "experimental_algebra_pow8_fma":
            assert candidate.execution_metadata["compiler_options"] == [
                "--std=c++17",
                "--fmad=true",
            ]
    else:
        if backend == "experimental_algebra_pow8_fma":
            assert candidate.execution_metadata["compiler_options"] == [
                "--std=c++17",
                "--fmad=false",
            ]
        assert "experimental_arithmetic_policy" not in candidate.execution_metadata
        assert (
            candidate.execution_metadata["source_sha256"]
            == reference.execution_metadata["source_sha256"]
        )
    candidate.parameters[0].add_(0.01)
    with pytest.raises(ValueError, match="immutable"):
        candidate.step(voltage)


@pytest.mark.parametrize("mode", ("upstream", "analytic"))
def test_pow8_is_explicit_and_leaves_reviewed_v1_source_unchanged(mode):
    source = ionic_cuda_source("ohara", mode)
    legacy, legacy_counts = algebra_ohara_source(source)
    candidate, counts = algebra_ohara_source(source, eighth_powers=True)
    assert legacy_counts == {"integer_powers": 18, "reciprocals": 65}
    assert counts == {"integer_powers": 20, "reciprocals": 65}
    assert "double ipow8(" not in legacy
    assert candidate.count("ipow8(") == 3  # declaration plus two SR-release expressions
    assert "pow((3.8e-05 / Ca_i), 1.4)" in candidate
    assert "float" not in candidate
    assert ALGEBRA_POW8_FMA_POLICY != ALGEBRA_POLICY
