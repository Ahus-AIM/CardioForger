"""Selective-FP32 ionic backend: transform guards, buffer inverse, kernels, EP path, graph."""

import ctypes
import json
import shutil
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from scipy import sparse

from cardioforger.electrical.ionic import CellData, IonicPopulation
from cardioforger.electrical.ionic_fp32 import (
    OHARA_GATES,
    SELECTIVE_FP32_POLICY,
    atrial_decay_rows,
    selective_fp32_metadata,
    selective_fp32_source,
    selective_fp32_tables,
)

FIXTURES = Path("/nonexistent/external-fixture")
CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA")
MODELS = (("ohara_mid", "ohara"), ("CourtemancheEtAl", "courtemanche"))


def _data(name, model):
    path = FIXTURES / f"{name}.bin"
    if not path.exists():
        pytest.skip("Requires an independently prepared native cell fixture")
    return CellData.load(path, model)


@pytest.mark.parametrize(("name", "model"), MODELS)
def test_source_transforms_are_complete(name, model):
    source, transforms = selective_fp32_source(_data(name, model))
    kernel = source[source.index('extern "C" __global__ void ionic(') :]
    assert "double* state,float* gates,const long long* node_index" in kernel
    assert "const double* voltage" in kernel and "double* out" in kernel
    assert "out[cell_index]" not in kernel and "voltage[cell_index]" not in kernel
    if model == "ohara":
        assert set(transforms) == {"algebra", "rational", "fast"}
        assert "VFFoverRT" not in source and "ghk_exp(" not in kernel
        assert "x/expm1f(x)" in source and "expm1f(" in kernel
        assert kernel.count("=gates[") == OHARA_GATES
        assert "state[0*cell_count" not in kernel and "state[28*cell_count" not in kernel
        assert "/ tau_diff" not in kernel and "-donor_s/volume_ratio" not in source
        # The original rational acceptance and fallback of the SR buffer inverse remain.
        assert "2e-15*fmax(t,1e-12)" in source and "1e-13*fmax(t,1e-12)" in source
    else:
        assert set(transforms) == {"rational", "fast"}
        assert "const float* tables" in kernel and "const double I_tr" in kernel
        assert kernel.count("gate_clamp(") == 12 and "fmin(1.,fmax(0.,m))" not in kernel
        assert "float ionic_fast_release_sigmoid" in source


def test_transforms_reject_changed_source():
    from cardioforger.electrical import ionic_fp32

    with pytest.raises(ValueError, match="exactly one"):
        ionic_fp32._ohara_sr("double c=0.0;")
    with pytest.raises(ValueError, match="exactly one"):
        ionic_fp32._index_abi('extern "C" __global__ void ionic(int n)')
    with pytest.raises(ValueError, match="12 clamped atrial"):
        ionic_fp32._atrial_fp64("m=fmin(fmax(m+(double)(x),0.0),1.0);")


def test_atrial_decay_rows_become_float_increments():
    assert atrial_decay_rows() == list(range(5, 17))
    data = _data("CourtemancheEtAl", "courtemanche")
    tables = selective_fp32_tables(data)
    assert tables.dtype == np.float32 and tables.shape == data.tables.shape
    for row in range(len(tables)):
        expected = 1.0 - data.tables[row] if 5 <= row < 17 else data.tables[row]
        np.testing.assert_array_equal(tables[row], expected.astype(np.float32))
    assert selective_fp32_tables(_data("ohara_mid", "ohara")).size == 0


def test_metadata_names_the_arithmetic_policy():
    from cardioforger.electrical.ionic_history import precision_policy

    data = SimpleNamespace(parameters=np.arange(3.0))
    metadata = selective_fp32_metadata(data, "kernel source", {"fast": {}})
    assert metadata["backend"] == "selective_fp32"
    assert metadata["arithmetic_policy"] == SELECTIVE_FP32_POLICY
    assert metadata["compiler_options"] == ["--std=c++17", "--use_fast_math"]
    assert precision_policy([metadata]) == [SELECTIVE_FP32_POLICY]


@pytest.fixture(scope="module")
def inverse(tmp_path_factory):
    compiler = shutil.which("c++")
    if compiler is None:
        pytest.skip("Requires a C++ compiler")
    source, _ = selective_fp32_source(_data("ohara_mid", "ohara"))
    # Compile the actual generated buffer routine, not a Python reimplementation.
    prefix = source[: source.index("// SPDX-License-Identifier:")]
    directory = tmp_path_factory.mktemp("fp32-buffer")
    path, library = directory / "inverse.cpp", directory / "inverse.so"
    path.write_text(
        "#include <cmath>\nusing namespace std;\n"
        "#define __device__\n#define __forceinline__ inline\n"
        "#define __expf expf\n#define __logf logf\n#define __log10f log10f\n"
        "#define __powf powf\n#define __sinf sinf\n#define __cosf cosf\n"
        + prefix
        + '\nextern "C" double probe(double t,double previous){return sr_ss_free(t,previous);}'
    )
    subprocess.run(
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", str(path), "-o", str(library)],
        check=True,
        capture_output=True,
    )
    function = ctypes.CDLL(str(library)).probe
    function.argtypes = [ctypes.c_double, ctypes.c_double]
    function.restype = ctypes.c_double
    return function


@pytest.mark.parametrize("previous", (0.0, 1e-8, 1e-4, 0.01, 1.0, 10.0))
def test_buffer_inverse_meets_original_rational_acceptance(inverse, previous):
    for total in np.r_[0.0, np.geomspace(1e-12, 100.0, 300)]:
        free = inverse(total, previous)
        assert np.isfinite(free) and free >= 0
        buffered = free + 0.047 * free / (0.00087 + free) + 1.124 * free / (0.0087 + free)
        # The retained original final acceptance limit, evaluated independently.
        assert abs(buffered - total) <= 1e-13 * max(total, 1e-12)


def _pair(name, model, count=257):
    data = _data(name, model)
    device = torch.device("cuda:0")
    options = {"sr_release_mode": "conservative" if model == "ohara" else "upstream"}
    reference = IonicPopulation(
        data, count, device, execution_backend="experimental_rational_fast", **options
    )
    selective = IonicPopulation(data, count, device, execution_backend="selective_fp32", **options)
    if model == "ohara":
        # Start from gates the float mirror represents exactly.
        for population in (reference, selective):
            population.state[:OHARA_GATES] = population.state[:OHARA_GATES].float().double()
    generator = torch.Generator().manual_seed(3)
    voltage = -0.085 + 0.12 * torch.rand(count, generator=generator, dtype=torch.float64)
    return reference, selective, voltage.to(device)


@CUDA
@pytest.mark.parametrize(("name", "model"), MODELS)
def test_kernel_tracks_the_fp64_rate_kernel(name, model):
    reference, selective, voltage = _pair(name, model)
    zero, one = torch.zeros_like(voltage), torch.ones_like(voltage)
    expected = reference.step(voltage, zero, one).clone()
    actual = selective.step(voltage, zero, one).clone()
    selective.publish_state()
    # Measured 2.5e-11 V and 8.5e-8 (gates) after one update.
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-9)
    torch.testing.assert_close(selective.state, reference.state, rtol=1e-5, atol=1e-6)
    for _ in range(99):
        expected = reference.step(voltage, zero, one).clone()
        actual = selective.step(voltage, zero, one).clone()
    selective.publish_state()
    # 1 ms clamped at random voltages: measured 8.9e-9 V, 6.3e-6 (gates), 1.8e-5 (J_rel).
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-7)
    torch.testing.assert_close(selective.state, reference.state, rtol=1e-4, atol=5e-5)
    assert bool(torch.isfinite(selective.state).all())


@CUDA
@pytest.mark.parametrize(("name", "model"), MODELS)
def test_node_index_abi_scatters_and_matches_population_vectors(name, model):
    _, local, voltage = _pair(name, model)
    _, indexed, _ = _pair(name, model)
    count, device = local.count, voltage.device
    index = torch.arange(1, 2 * count, 2, device=device)
    tissue = torch.zeros(2 * count + 1, dtype=torch.float64, device=device)
    tissue[index] = voltage
    out = torch.full_like(tissue, 7.0)
    expected = local.step(voltage, torch.zeros_like(voltage), torch.ones_like(voltage))
    indexed.refresh_gates()
    indexed.launch(tissue, None, torch.ones_like(tissue), out, index)
    assert torch.equal(out[index], expected)
    assert bool((out[::2] == 7.0).all())
    local.publish_state()
    indexed.publish_state()
    assert torch.equal(indexed.state, local.state)
    with pytest.raises(ValueError, match="node index"):
        indexed.launch(tissue, None, torch.ones_like(tissue), out, index.to(torch.int32))


@CUDA
def test_gate_mirror_publishes_at_request_and_reloads_after_foreign_writes():
    _, population, voltage = _pair("ohara_mid", "ohara")
    zero, one = torch.zeros_like(voltage), torch.ones_like(voltage)
    initial = population.state.clone()
    first = population.step(voltage, zero, one).clone()
    # FP64 gate rows change only when published; concentrations update directly.
    assert torch.equal(population.state[:OHARA_GATES], initial[:OHARA_GATES])
    assert not torch.equal(population.state[OHARA_GATES:], initial[OHARA_GATES:])
    population.publish_state()
    gates = population.gate_mirror.gates
    assert torch.equal(population.state[:OHARA_GATES], gates.double())
    assert not torch.equal(population.state[:OHARA_GATES], initial[:OHARA_GATES])
    # Rollback (in-place copy) and checkpoint load (rebinding) both reload the mirror.
    population.state.copy_(initial)
    assert torch.equal(population.step(voltage, zero, one), first)
    population.state = initial.clone()
    assert torch.equal(population.step(voltage, zero, one), first)


def _tiny_case(path):
    """24 nodes: OHara endo, Courtemanche, 4 uncovered (dummy) nodes; two stimuli."""
    count = 24
    for name in ("ohara_endo", "CourtemancheEtAl"):
        if not (FIXTURES / f"{name}.bin").exists():
            pytest.skip("Requires independently prepared native cell fixtures")
        (path / f"{name}.bin").symlink_to(FIXTURES / f"{name}.bin")
    mass = sparse.diags(
        [np.ones(count - 1), np.full(count, 4.0), np.ones(count - 1)], [-1, 0, 1]
    ).tocsr()
    stiffness = sparse.diags(
        [-np.ones(count - 1), np.r_[1, np.full(count - 2, 2.0), 1], -np.ones(count - 1)],
        [-1, 0, 1],
    ).tocsr()
    sparse.save_npz(path / "mass.npz", mass * 1e-9)
    sparse.save_npz(path / "stiffness.npz", stiffness * 3e-4)
    material = np.r_[np.full(10, 1), np.full(10, 32), np.zeros(4)].astype(np.int32)
    np.save(path / "material.npy", material)
    np.save(path / "points.npy", np.zeros((count, 3)))
    np.save(path / "stimulation.npy", np.array([[0, 80.0, 0.8, 5e-4, 0], [10, 80.0, 0.8, 5e-4, 0]]))
    (path / "manifest.json").write_text(
        json.dumps(
            {
                "dt_seconds": 1e-5,
                "theta": 0.5,
                "surface_to_volume": 140000,
                "membrane_capacitance": 0.01,
            }
        )
    )
    return path


def _ep(path, ionic_execution="selective_fp32", **options):
    from cardioforger.electrical.electrophysiology import Electrophysiology

    return Electrophysiology.from_prepared(
        path,
        ionic_execution=ionic_execution,
        diffusion_solver="conditional_fp32_audited",
        **options,
    )


@CUDA
def test_node_indexed_ep_graph_matches_eager_and_fp64_rate_kernels(tmp_path):
    path = _tiny_case(tmp_path)
    graph, eager, reference = _ep(path), _ep(path), _ep(path, "experimental_rational_fast")
    eager.enable_iteration_trace()  # Reporting counters keep every update eager.
    for _ in range(4):
        for ep in (graph, eager, reference):
            ep.advance(1e-3)
    assert graph._substep_graph is not None and eager._substep_graph is None
    assert set(graph._substep_graph.graphs) <= {(0, False), (1, False), (0, True)}
    # Same kernels in the same order: bitwise identical.
    assert torch.equal(graph.voltage, eager.voltage)
    assert torch.equal(graph.calcium, eager.calcium)
    for (_, a), (_, b) in zip(graph.populations, eager.populations, strict=True):
        assert torch.equal(a.state, b.state)
    # Uncovered nodes diffuse; FP32 rates stay close to FP64 rates (measured 4.5e-7 V).
    torch.testing.assert_close(graph.voltage, reference.voltage, rtol=0, atol=5e-6)
    torch.testing.assert_close(graph.calcium, reference.calcium, rtol=1e-4, atol=1e-9)
    # Interval end: FP64 gate rows and calcium views are current.
    for index, population in graph.populations:
        if population.gate_mirror is not None:
            assert torch.equal(
                population.state[:OHARA_GATES], population.gate_mirror.gates.double()
            )
        assert torch.equal(graph.calcium[index], population.calcium)
    assert float(graph.interval_relative_residual) < 1e-6
    assert int(graph._conditional_diffusion.audit_failures) == 0
    with pytest.raises(ValueError, match="Resting skip"):
        _ep(path, resting_skip=object())


@CUDA
def test_rollback_and_rebinding_replay_through_the_graph(tmp_path):
    from cardioforger.coupling.coupled import CoupledHeart, _StepSnapshot

    path = _tiny_case(tmp_path)
    ep, eager = _ep(path), _ep(path)
    eager.enable_iteration_trace()
    for target in (ep, eager):
        target.advance(1e-3)
    assert ep._substep_graph is not None
    heart = object.__new__(CoupledHeart)
    heart.electrical, heart.feedback = ep, None
    snapshot = _StepSnapshot()
    heart._capture_electrical(snapshot)
    # The diffusion guess history and audit cadence, as the EP pipeline captures them.
    solver = ep._conditional_diffusion
    snapshot.capture(solver, ("replay_count",))
    snapshot.capture(solver.inner, ("increment", "previous_increment"))
    ep.advance(1e-3)
    first = ep.voltage.clone(), [p.state.clone() for _, p in ep.populations]
    snapshot.restore()
    ep.advance(1e-3)
    assert torch.equal(ep.voltage, first[0])
    for (_, population), state in zip(ep.populations, first[1], strict=True):
        assert torch.equal(population.state, state)
    # A checkpoint-style rebinding makes the captured graph stale; it is rebuilt.
    graph = ep._substep_graph
    eager.advance(1e-3)
    for target in (ep, eager):
        for _, population in target.populations:
            population.state = population.state.clone()
        target.voltage = target.voltage.clone()
        target.advance(1e-3)
    assert ep._substep_graph is not None and ep._substep_graph is not graph
    assert torch.equal(ep.voltage, eager.voltage)
