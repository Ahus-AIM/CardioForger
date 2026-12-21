"""Fast-function source, bounded-release formula and native CUDA ABI checks."""

import ctypes
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from cardioforger.electrical.ghk import ionic_cuda_source
from cardioforger.electrical.ionic import CellData
from cardioforger.electrical.ionic_fast_math import (
    FAST_IONIC_OPTIONS,
    FAST_IONIC_POLICY,
    fast_ionic_source,
)
from cardioforger.electrical.ionic_rational import rational_ionic_source
from cardioforger.electrical.ionic_specialization import specialize_parameters

FIXTURES = Path(__file__).resolve().parents[1] / "data/main-root5/prepared/electrical-main"


def source_for(name, model):
    path = FIXTURES / (name + ".bin")
    if not path.exists():
        pytest.skip("Requires independently exported pinned native ionic fixtures")
    data = CellData.load(path, model)
    source = specialize_parameters(ionic_cuda_source(model), data.parameters)
    source, _ = rational_ionic_source(source, model)
    return data, source


@pytest.mark.parametrize(
    "name,model", [("CourtemancheEtAl", "courtemanche"), ("ohara_mid", "ohara")]
)
def test_runtime_source_keeps_double_abi_and_sentinels(name, model):
    _, source = source_for(name, model)
    candidate, metadata = fast_ionic_source(source, model)
    assert "double* state,const double* parameters" in candidate
    assert "const double* tables" in candidate
    assert "(0.0/0.0)" in candidate
    assert metadata["policy"] == FAST_IONIC_POLICY
    assert metadata["required_compiler_options"] == list(FAST_IONIC_OPTIONS)
    assert "--use_fast_math" in FAST_IONIC_OPTIONS
    assert not re.search(r"\b(?:log|pow|sqrt)\s*\(", candidate)
    if model == "ohara":
        assert "ionic_rational_one" in candidate
        assert metadata["stable_release_gates"] == 0
        assert metadata["preserved_fp64_ghk_exponentials"] == 3
        assert len(re.findall(r"\bexp\s*\(", candidate)) == 3
        assert "double Ca_jsr=state[36*cell_count+cell_index]" in candidate
    else:
        assert metadata["stable_release_gates"] == 2
        assert metadata["preserved_fp64_ghk_exponentials"] == 0
        assert "const double Fn" not in candidate
        assert "ionic_fast_release_log_fn" in candidate
        assert metadata["release_scale_log_hex"] == [float(250).hex(), (169.5).hex()]
    with pytest.raises(ValueError, match="Already"):
        fast_ionic_source(candidate, model)


def test_builder_and_changed_release_shapes_fail_closed():
    _, source = source_for("CourtemancheEtAl", "courtemanche")
    for changed in (
        source.replace("731.5289", "731.5288"),
        source.replace("1.0/(1.0+Fn*", "2.0/(1.0+Fn*", 1),
        source + "\n// out[ 0 * cell_count + cell_index ]=m;",
    ):
        with pytest.raises(ValueError):
            fast_ionic_source(changed, "courtemanche")
    with pytest.raises(ValueError, match="specialized"):
        fast_ionic_source(ionic_cuda_source("courtemanche"), "courtemanche")
    with pytest.raises(ValueError, match="rational"):
        fast_ionic_source(ionic_cuda_source("ohara"), "ohara")


def test_release_helper_cpu_proxy_is_bounded_and_correct_in_tails(tmp_path):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Requires C++ compiler for independent release formula execution")
    _, source = source_for("CourtemancheEtAl", "courtemanche")
    candidate, _ = fast_ionic_source(source, "courtemanche")
    helper = re.search(
        r"__device__ __forceinline__ double ionic_fast_release_sigmoid\(double x\)\{[^}]+\}",
        candidate,
    )[0]
    cpp = tmp_path / "release.cpp"
    lib = tmp_path / "release.so"
    cpp.write_text(
        "#include <cmath>\n#define __device__\n"
        "#define __forceinline__ inline\n#define __expf expf\n"
        + helper
        + '\nextern "C" double probe(double x){return ionic_fast_release_sigmoid(x);}'
    )
    subprocess.run(
        [
            compiler,
            "-O2",
            "-std=c++17",
            "-fno-fast-math",
            "-shared",
            "-fPIC",
            str(cpp),
            "-o",
            str(lib),
        ],
        check=True,
        capture_output=True,
    )
    function = ctypes.CDLL(str(lib)).probe
    function.argtypes = [ctypes.c_double]
    function.restype = ctypes.c_double
    xs = np.concatenate([np.linspace(-1000, 1000, 20001), [np.inf, -np.inf]])
    for x in xs:
        actual = function(x)
        e = np.exp(-abs(x))
        expected = 1 / (1 + e) if x >= 0 else e / (1 + e)
        assert 0 <= actual <= 1
        assert abs(actual - expected) < 5e-8
    assert np.isnan(function(np.nan))


def test_native_cuda_bounded_release_and_immutable_tables():
    import torch

    from cardioforger.electrical.ionic import IonicPopulation

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for combined fast ionic runtime")
    for name, model in (("CourtemancheEtAl", "courtemanche"), ("ohara_mid", "ohara")):
        data, _ = source_for(name, model)
        kwargs = {"sr_release_mode": "conservative"} if model == "ohara" else {}
        reference = IonicPopulation(data, 257, execution_backend="experimental_rational", **kwargs)
        candidate = IonicPopulation(
            data, 257, execution_backend="experimental_rational_fast", **kwargs
        )
        assert torch.equal(reference.tables, candidate.tables)
        assert candidate.state.dtype == torch.float64
        assert candidate.execution_metadata["experimental_arithmetic_policy"] == FAST_IONIC_POLICY
        voltage = torch.linspace(-0.09, 0.05, 257, device="cuda", dtype=torch.float64)
        for _ in range(100):
            reference.step(voltage)
            candidate.step(voltage)
        assert bool(torch.isfinite(candidate.state).all())
        assert bool(torch.isfinite(candidate.voltage).all())
        # Release correction removes the known order-.1 naive-fast Courte
        # release-gate defect; this is a local diagnostic, not a bio gate.
        if model == "courtemanche":
            assert float((candidate.state[17:19] - reference.state[17:19]).abs().max()) < 1e-5


@pytest.mark.parametrize("sr", ("upstream", "conservative"))
def test_native_cuda_ghk_near_zero_retains_original_finite_domain(sr):
    import torch

    from cardioforger.electrical.ionic import IonicPopulation

    if not torch.cuda.is_available():
        pytest.skip("Requires CUDA for GHK cancellation regression")
    data, _ = source_for("ohara_endo", "ohara")
    values = np.r_[-np.logspace(-12, -6, 64), np.logspace(-12, -6, 64)]
    voltage = torch.tensor(values, device="cuda", dtype=torch.float64)
    for backend in ("experimental_rational", "experimental_rational_fast"):
        population = IonicPopulation(
            data, len(values), execution_backend=backend, sr_release_mode=sr
        )
        output = population.step(voltage)
        assert bool(torch.isfinite(output).all())
        assert bool(torch.isfinite(population.state).all())
    # Exactly zero retains the original upstream GHK singularity contract;
    # this change extends no range by clipping/approximating its denominator.
