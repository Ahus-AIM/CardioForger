"""Independent CPU source/algebra checks for optional analytic OHara GHK."""

import ctypes
import hashlib
import math
import shutil
import subprocess
import sys
from decimal import Decimal, localcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from cell_fixture_support import cell_fixture_directory

import cardioforger.electrical.ghk as ghk
from cardioforger.electrical.electrophysiology import Electrophysiology
from cardioforger.electrical.ionic import CellData, IonicPopulation


def test_default_source_and_metadata_are_legacy_exact():
    root = Path(ghk.__file__).parent
    for model in ("ohara", "courtemanche"):
        expected = (root / f"ionic_{model}.cu").read_text()
        if model == "ohara":
            expected = (root / "sr_release.cuh").read_text() + expected
        assert ghk.ionic_cuda_source(model) == expected
    metadata = {"source_sha256": "legacy", "dt_seconds": 1e-5}
    assert ghk.with_ghk_metadata(metadata, "upstream") is metadata
    assert metadata == {"source_sha256": "legacy", "dt_seconds": 1e-5}


def test_analytic_policy_replaces_exactly_five_assignments_and_preserves_sr():
    root = Path(ghk.__file__).parent
    original = (root / "ionic_ohara.cu").read_text()
    transformed = ghk.transform_ohara(original)
    for old, new in ghk.ASSIGNMENTS.values():
        assert transformed.count(new) == 1
        transformed = transformed.replace(new, old)
    assert transformed == original and len(ghk.ASSIGNMENTS) == 5
    assert ghk.ionic_cuda_source("ohara", "analytic").startswith(
        (root / "sr_release.cuh").read_text()
    )
    with pytest.raises(ValueError, match="pinned"):
        ghk.transform_ohara(original + "\n")
    policy = ghk.with_ghk_metadata({}, "analytic")
    assert ghk.ghk_policy_identity(policy)[0] == "analytic"
    assert (
        policy["ghk_policy"]["helper_sha256"]
        == hashlib.sha256(Path(ghk.__file__).with_suffix(".cuh").read_bytes()).hexdigest()
    )


@pytest.mark.parametrize("owner", ("population", "electrical", "unsupported_model"))
def test_unknown_policy_rejected_before_gpu_import_or_file_access(monkeypatch, owner):
    monkeypatch.setitem(sys.modules, "cupy", None)
    with pytest.raises(ValueError, match="GHK"):
        if owner == "population":
            IonicPopulation(SimpleNamespace(model="ohara"), 1, ghk_mode="unknown")
        elif owner == "unsupported_model":
            IonicPopulation(SimpleNamespace(model="courtemanche"), 1, ghk_mode="analytic")
        else:
            Electrophysiology.from_prepared("/unused/missing", ghk_mode="unknown")


@pytest.fixture(scope="module")
def cpu_sources(tmp_path_factory):
    compiler = shutil.which("g++")
    if compiler is None:
        pytest.skip("Complete-source CPU GHK tests require a C++ compiler")
    root = Path(ghk.__file__).parent
    stub = """
#include <cmath>
using std::isfinite;
#define __global__
#define __device__
struct Dim { int x; }; Dim blockDim{1},blockIdx{0},threadIdx{0};
"""
    wrapper = """
extern "C" void run(int n,double* s,const double* p,const double* t,
 const double* v,const double* stimulus,const double* stretch,double* out) {
 for(int i=0;i<n;++i) {threadIdx.x=i;
  ionic(n,s,p,t,4000,v,stimulus,stretch,1e-5,0,out);}
}
extern "C" double factor(double x,double a,double b,double zF) {
 return ghk_analytic(x,a,b,zF);
}
"""
    directory = tmp_path_factory.mktemp("ghk-source")
    libraries = {}
    pointer = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
    for policy in ghk.GHK_MODES:
        source = ghk.ionic_cuda_source("ohara", policy)
        # The upstream factor test hook is outside the unchanged ionic body.
        if policy == "upstream":
            source += Path(ghk.__file__).with_suffix(".cuh").read_text()
        path = directory / f"{policy}.cpp"
        path.write_text(stub + source + wrapper)
        subprocess.run(
            [
                compiler,
                "-shared",
                "-fPIC",
                "-std=c++17",
                "-O2",
                "-ffp-contract=off",
                "-fno-fast-math",
                str(path),
                "-o",
                str(path.with_suffix(".so")),
            ],
            check=True,
            capture_output=True,
        )
        library = ctypes.CDLL(str(path.with_suffix(".so")))
        library.run.argtypes = [ctypes.c_int] + [pointer] * 7
        library.run.restype = None
        library.factor.argtypes = [ctypes.c_double] * 4
        library.factor.restype = ctypes.c_double
        libraries[policy] = library
    assert (root / "sr_release.cuh").read_text() in (directory / "analytic.cpp").read_text()
    return libraries


def fixture_data(name):
    root = cell_fixture_directory()
    path = root / f"ohara_{name}.bin"
    if not path.exists():
        pytest.skip("Requires pinned native C++ ionic fixtures")
    return CellData.load(path, "ohara")


def source_step(library, data, voltage, stimulus, stretch):
    state = np.repeat(data.initial_state[:, None], len(voltage), axis=1).copy()
    out = np.empty(len(voltage), dtype=np.float64)
    library.run(len(voltage), state, data.parameters, data.tables, voltage, stimulus, stretch, out)
    return state, out


@pytest.mark.parametrize("name", ("endo", "epi", "mid"))
def test_native_fixture_control_and_analytic_source(cpu_sources, name):
    data = fixture_data(name)
    inputs = [data.references[:, i].copy() for i in (0, 2, 1)]
    state, out = source_step(cpu_sources["upstream"], data, *inputs)
    np.testing.assert_array_equal(out, data.references[:, 3])
    np.testing.assert_array_equal(state.T, data.references[:, 4:])
    state, out = source_step(cpu_sources["analytic"], data, *inputs)
    np.testing.assert_allclose(out, data.references[:, 3], rtol=2e-12, atol=2e-14)
    np.testing.assert_allclose(state.T, data.references[:, 4:], rtol=2e-12, atol=2e-14)


def test_complete_source_zero_singularity_is_independently_preserved_and_fixed(cpu_sources):
    data = fixture_data("endo")
    for mode in ghk.GHK_MODES:
        state, voltage = source_step(cpu_sources[mode], data, np.zeros(1), np.zeros(1), np.ones(1))
        if mode == "upstream":
            assert np.isnan(voltage[0]) and np.isnan(state).any()
        else:
            assert np.isfinite(voltage).all() and np.isfinite(state).all()


def high_precision(x, a, b, z_f):
    with localcontext() as context:
        context.prec = 120
        xx, aa, bb, ff = map(Decimal.from_float, map(float, (x, a, b, z_f)))
        return ff * (aa - bb) if xx == 0 else ff * xx * (aa * xx.exp() - bb) / (xx.exp() - 1)


@pytest.mark.parametrize("a,b", ((0.0, 0.0), (0.0, 1.0), (1.0, 0.0), (1.0, 1.0), (1e-4, 0.6138)))
@pytest.mark.parametrize("x", (-10000.0, -750.0, -1.0, -1e-16, 0.0, 1e-16, 1.0, 750.0, 10000.0))
def test_signed_factor_against_independent_high_precision(cpu_sources, x, a, b):
    z_f = 96485.0
    value = cpu_sources["analytic"].factor(x, a, b, z_f)
    expected = high_precision(x, a, b, z_f)
    scale = max(1e-300, abs(z_f) * (abs(a) + abs(b)) * max(1.0, abs(x)))
    assert math.isfinite(value)
    assert float(abs(Decimal.from_float(value) - expected)) / scale < 2e-15
    assert value == ghk.analytic_ghk(x, a, b, z_f)


def test_reversal_and_branch_boundaries_preserve_small_absolute_error(cpu_sources):
    a, b, z_f = 7.0, 140.0, 96485.0
    center = math.log(b / a)
    for boundary in (-1.0, 1.0, center):
        for x in (np.nextafter(boundary, -np.inf), boundary, np.nextafter(boundary, np.inf)):
            actual = cpu_sources["analytic"].factor(x, a, b, z_f)
            expected = high_precision(x, a, b, z_f)
            absolute = float(abs(Decimal.from_float(actual) - expected))
            scale = z_f * (a + b) * max(1.0, abs(x))
            assert absolute / scale < 2e-15


def test_actual_fixture_constants_and_physiologic_voltage_range(cpu_sources):
    data = fixture_data("endo")
    f, r, t = [float(data.parameters[i]) for i in (8, 85, 87)]
    for millivolts in (-199.0, -50.0, -1e-12, 0.0, 1e-12, 50.0, 199.0):
        x = 2 * (millivolts * f / (r * t))
        a, b, z_f = 1e-4, 0.341 * float(data.parameters[6]), 2 * f
        actual = cpu_sources["analytic"].factor(x, a, b, z_f)
        expected = high_precision(x, a, b, z_f)
        assert (
            float(abs(Decimal.from_float(actual) - expected)) / (z_f * (a + b) * max(1.0, abs(x)))
            < 2e-15
        )
