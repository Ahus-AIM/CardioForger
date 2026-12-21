"""Same-operator parity, workspace reset, cache identity and CUDA stream ownership."""

import numpy as np
import pytest
import torch
from scipy import sparse

from cardioforger.electrical.cable_linear import CableDiffusionSolve
from cardioforger.electrical.purkinje import PurkinjeNetwork


def cable(count=73, device="cuda:0"):
    network = PurkinjeNetwork.__new__(PurkinjeNetwork)
    network.device = torch.device(device)
    network.count, network.cg_iterations, network.rtol = count, 20, 1e-12
    network.voltage = torch.linspace(-0.085, 0.03, count, dtype=torch.float64, device=device)
    network.diffusion_solver, network._conditional_diffusion = "fixed", None
    conductance = np.full(count - 1, 0.05)
    diagonal = np.r_[conductance, 0] + np.r_[0, conductance]
    laplacian = sparse.diags([-conductance, diagonal, -conductance], [-1, 0, 1]).tocsr()
    storage = sparse.diags(np.linspace(0.5, 1.5, count))
    left, right = (storage + 0.5 * laplacian).tocsr(), (storage - 0.5 * laplacian).tocsr()
    network.left, network.right = network._csr(left), network._csr(right)
    network.inverse_diagonal = torch.as_tensor(1 / left.diagonal(), device=device)
    return network


def test_unknown_cable_backend_fails_before_input_or_cuda_initialization():
    with pytest.raises(ValueError, match="Purkinje solver"):
        PurkinjeNetwork(
            "missing",
            {},
            device="cpu",
            dt_seconds=1e-5,
            theta=0.5,
            fixtures="missing",
            diffusion_solver="unknown",
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cable graph parity requires CUDA")
@pytest.mark.parametrize("count", [3, 73, 2053])
def test_fused_cable_matches_reference_and_independent_true_residual(count):
    network = cable(count)
    reaction = network.voltage.clone()
    expected = network._diffuse(reaction)
    network.diffusion_solver = "conditional_fused_scalar"
    actual = network._diffuse(reaction)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-13)
    rhs = network.right @ reaction
    independent = (rhs - network.left @ actual).norm() / rhs.norm()
    assert independent <= network.rtol
    torch.testing.assert_close(network.relative_residual, independent, rtol=0, atol=5e-15)
    assert 0 <= int(network.diffusion_iterations) <= network.cg_iterations
    assert torch.equal(reaction, network.voltage)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cable workspace/reset requires CUDA")
def test_other_rhs_does_not_leak_history_or_overwrite_previous_solution():
    network = cable()
    network.diffusion_solver = "conditional_fused_scalar"
    first = network._diffuse(network.voltage)
    saved = first.clone()
    graph = network._conditional_diffusion
    network._diffuse(-network.voltage)
    repeated = network._diffuse(network.voltage)
    assert network._conditional_diffusion is graph
    torch.testing.assert_close(first, saved, rtol=0, atol=0)
    torch.testing.assert_close(repeated, saved, rtol=0, atol=0)
    # Restoring voltage history changes its allocation, not its layout/operator.
    network.voltage = network.voltage.clone()
    torch.testing.assert_close(network._diffuse(network.voltage), saved, rtol=0, atol=0)
    assert network._conditional_diffusion is graph


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cable operator cache requires CUDA")
def test_replaced_operator_allocation_rebuilds_graph_without_changing_equations():
    network = cable()
    network.diffusion_solver = "conditional_fused_scalar"
    expected = network._diffuse(network.voltage)
    graph = network._conditional_diffusion
    network.left = network.left.clone()
    actual = network._diffuse(network.voltage)
    assert network._conditional_diffusion is not graph
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert all(t.dtype == torch.int32 for t in network._conditional_diffusion.storage[:2])
    assert network._conditional_diffusion.storage[2].data_ptr() == network.left.values().data_ptr()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Cable stream ownership requires CUDA")
def test_cable_graph_uses_current_input_stream():
    network = cable()
    network.diffusion_solver = "conditional_fused_scalar"
    network._diffuse(network.voltage)
    stream = torch.cuda.Stream()
    # Construction and warm-up enqueue writes on the original stream.
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        reaction = network.voltage * 0.5
        actual = network._diffuse(reaction)
        rhs = network.right @ reaction
        residual = (rhs - network.left @ actual).norm() / rhs.norm()
    stream.synchronize()
    assert residual <= network.rtol


@pytest.mark.skipif(
    torch.cuda.device_count() < 2, reason="Non-current device control needs two GPUs"
)
def test_cable_graph_on_noncurrent_gpu_restores_device():
    with torch.cuda.device(0):
        network = cable(device="cuda:1")
        network.diffusion_solver = "conditional_fused_scalar"
        actual = network._diffuse(network.voltage)
        assert torch.cuda.current_device() == 0
        rhs = network.right @ network.voltage
        assert (rhs - network.left @ actual).norm() / rhs.norm() <= network.rtol


def test_adapter_rejects_cpu_voltage():
    from types import SimpleNamespace

    with pytest.raises(ValueError, match="CUDA float64"):
        CableDiffusionSolve.signature(SimpleNamespace(voltage=torch.zeros(3)))
