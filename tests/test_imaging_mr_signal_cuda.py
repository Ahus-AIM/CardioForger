"""Stable FP32 bSSFP magnitude retains the strict original signal screen."""

import pytest
import torch

from cardioforger.imaging.mr import signal

CUDA = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA FP32 bSSFP control")


@CUDA
@pytest.mark.parametrize("flip", [5.0, 30.0, 60.0, 90.0, 150.0, 180.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_stable_fp32_signal_matches_original_over_tissue_ranges_and_strides(flip, dtype):
    t1, t2 = torch.meshgrid(
        torch.linspace(150, 3000, 211, device="cuda:0", dtype=dtype),
        torch.linspace(5, 600, 187, device="cuda:0", dtype=dtype),
        indexing="ij",
    )
    # Strided parameter storage; scalar/broadcast PD keeps the original API.
    storage = torch.stack((t1.flatten(), t2.flatten()), 1)
    a, b = storage[:, 0], storage[:, 1]
    before = storage.clone()
    ref = signal.bssfp_steady_state(1, a, b, 3.0, 1.5, flip, backend="torch")
    got = signal.bssfp_steady_state(1, a, b, 3.0, 1.5, flip, backend="fused")
    err = got.double() - ref
    assert got.dtype == torch.float32
    assert err.abs().max() <= 1e-6 * ref.abs().max()
    assert err.square().sum().sqrt() <= 1e-6 * ref.square().sum().sqrt()
    assert torch.equal(storage, before)
    assert torch.equal(got, signal.bssfp_steady_state(1, a, b, 3.0, 1.5, flip))


@CUDA
@pytest.mark.parametrize("n", [0, 1, 37, 65539])
def test_fp32_signal_current_stream_broadcast_and_shape(n):
    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        t1 = torch.full((n,), 1441.0, device="cuda:0", dtype=torch.float64)
        t2 = torch.tensor([290.0], device="cuda:0")
        got = signal.bssfp_flow(0.8, t1, t2, 3.0, 1.5, 60.0, backend="fused")
        ref = signal.bssfp_flow(0.8, t1, t2, 3.0, 1.5, 60.0, backend="torch")
        done = torch.cuda.Event()
        done.record()
    done.synchronize()
    assert got.shape == (n,)
    torch.testing.assert_close(got.double(), ref, rtol=1e-6, atol=1e-8)


@CUDA
def test_fp32_signal_retains_autograd_and_multidimensional_reference_paths():
    t1 = torch.tensor([800.0, 1441.0], device="cuda:0", requires_grad=True)
    args = (1.0, t1, 290.0, 3.0, 1.5, 60.0)
    got, ref = signal.bssfp_steady_state(*args), signal.bssfp_steady_state(*args, backend="torch")
    assert got.dtype == torch.float64 and torch.equal(got, ref)
    a = torch.autograd.grad(got.sum(), t1, retain_graph=True)[0]
    b = torch.autograd.grad(ref.sum(), t1)[0]
    assert torch.equal(a, b)
    with pytest.raises(ValueError, match="autograd"):
        signal.bssfp_steady_state(*args, backend="fused")
    t1 = t1.detach().repeat(3, 1)
    got = signal.bssfp_steady_state(1.0, t1, 290.0, 3.0, 1.5, 60.0)
    ref = signal.bssfp_steady_state(1.0, t1, 290.0, 3.0, 1.5, 60.0, backend="torch")
    assert got.dtype == torch.float64 and torch.equal(got, ref)


def test_fp32_signal_explicit_backend_validation_and_cpu_reference():
    args = (1.0, 1441.0, 290.0, 3.0, 1.5, 60.0)
    assert signal.bssfp_steady_state(*args).dtype == torch.float64
    with pytest.raises(ValueError, match="CUDA"):
        signal.bssfp_steady_state(*args, backend="fused")
    with pytest.raises(ValueError, match="backend"):
        signal.bssfp_steady_state(*args, backend="unknown")
