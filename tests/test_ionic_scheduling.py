"""Memory scheduling parity, including scalar execution without a CUDA device."""

import ctypes
import re
import shutil
import subprocess

import numpy as np
import pytest
import torch
from cell_fixture_support import cell_fixture_directory

from cardioforger.electrical.ghk import ionic_cuda_source
from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_scheduling import schedule_ohara_gate_state


@pytest.mark.parametrize("ghk_mode", ("upstream", "analytic"))
def test_scheduling_changes_only_gate_load_and_store_positions(ghk_mode):
    source = ionic_cuda_source("ohara", ghk_mode)
    scheduled = schedule_ohara_gate_state(source)
    # Every original memory operation occurs once. After removing gate memory
    # operations the exact remaining tokens, including arithmetic, must agree.
    loads = re.findall(r"double \w+=state\[\d+\*cell_count\+cell_index\];", source)[:29]
    stores = re.findall(r"state\[\d+\*cell_count\+cell_index\]=\w+;", source)[:29]
    for statement in loads + stores:
        assert source.count(statement) == scheduled.count(statement) == 1
        source, scheduled = (text.replace(statement, "") for text in (source, scheduled))
    assert re.findall(r"\w+|[^\w\s]", source) == re.findall(r"\w+|[^\w\s]", scheduled)


def test_unreviewed_source_is_rejected():
    source = ionic_cuda_source("ohara")
    with pytest.raises(ValueError, match="pinned"):
        schedule_ohara_gate_state(source.replace("tau_m", "different_tau_m"))
    with pytest.raises(ValueError, match="pinned"):
        schedule_ohara_gate_state(ionic_cuda_source("courtemanche"))


@pytest.fixture(scope="module", params=("upstream", "analytic"))
def scalar_kernels(request, tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires a C++ compiler for scalar scheduling parity")
    root = tmp_path_factory.mktemp("ionic-scheduling")
    preamble = """
#include <cmath>
using namespace std;
#define __global__
#define __device__
struct dim { int x; };
const dim blockDim{1}, blockIdx{0}, threadIdx{0};
"""
    source = ionic_cuda_source("ohara", request.param)
    kernels = []
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    for label, body in (("original", source), ("scheduled", schedule_ohara_gate_state(source))):
        path = root / (label + ".cpp")
        library = root / (label + ".so")
        path.write_text(preamble + body)
        subprocess.run(
            [
                compiler,
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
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
        kernels.append(function)
    return request.param, kernels


@pytest.mark.parametrize("name", ("ohara_endo", "ohara_mid", "ohara_epi"))
@pytest.mark.parametrize("sr_release_mode", (0, 1))
def test_scalar_scheduling_parity_evolving_gates_and_invalid_voltage(
    scalar_kernels, name, sr_release_mode
):
    ghk_mode, kernels = scalar_kernels
    path = cell_fixture_directory() / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires pinned independently exported C++ fixtures")
    data = CellData.load(path, "ohara")
    for row in data.references:
        states = [data.initial_state.copy(), data.initial_state.copy()]
        voltage, stimulus, stretch = [np.array([value]) for value in (row[0], row[2], row[1])]
        outputs = [np.empty(1), np.empty(1)]
        for update in range(100):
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
                    sr_release_mode,
                    output,
                )
            np.testing.assert_array_equal(states[0].view(np.uint64), states[1].view(np.uint64))
            np.testing.assert_array_equal(outputs[0].view(np.uint64), outputs[1].view(np.uint64))
            assert np.isfinite(states[1]).all()
            if update == 0 and ghk_mode == "upstream" and sr_release_mode == 0:
                np.testing.assert_allclose(outputs[1][0], row[3], atol=2e-14, rtol=2e-12)
                np.testing.assert_allclose(states[1], row[4:], atol=2e-14, rtol=2e-12)
        before = states[1].copy()
        voltage[0] = 1.0  # Invalid table index must return before any state write.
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
            sr_release_mode,
            outputs[1],
        )
        np.testing.assert_array_equal(before, states[1])
        assert np.isnan(outputs[1][0])


@pytest.mark.parametrize("ghk_mode", ("upstream", "analytic"))
@pytest.mark.parametrize("sr_release_mode", ("upstream", "conservative"))
def test_cuda_scheduling_preserves_partial_blocks_and_each_native_update(ghk_mode, sr_release_mode):
    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA; run separately from controlled performance measurements")
    path = cell_fixture_directory() / "ohara_epi.bin"
    if not path.exists():
        pytest.skip("Requires pinned independently exported C++ fixtures")
    data = CellData.load(path, "ohara")
    options = {"ghk_mode": ghk_mode, "sr_release_mode": sr_release_mode}
    reference = IonicPopulation(data, 257, execution_backend="specialized", **options)
    candidate = IonicPopulation(data, 257, execution_backend="specialized_scheduled", **options)
    voltage = torch.linspace(-0.08, 0.04, 257, dtype=torch.float64, device="cuda:0")
    if ghk_mode == "analytic":
        voltage[128] = 0
    stimulus, stretch = (
        torch.zeros_like(voltage),
        torch.linspace(0.95, 1.15, 257, dtype=torch.float64, device="cuda:0"),
    )
    for _ in range(100):
        expected = reference.step(voltage, stimulus, stretch)
        actual = candidate.step(voltage, stimulus, stretch)
        assert torch.equal(actual, expected)
        assert torch.equal(candidate.state, reference.state)
    before = candidate.state.clone()
    candidate.parameters[0].add_(0.01)
    with pytest.raises(ValueError, match="immutable"):
        candidate.step(voltage)
    assert torch.equal(before, candidate.state)
