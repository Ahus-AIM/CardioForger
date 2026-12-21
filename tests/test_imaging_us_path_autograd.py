"""Exact union-path derivatives away from geometric topology changes."""

import pytest
import torch

from cardioforger.imaging.us.realism_paths import MyocardialPaths


def geometry(device="cpu"):
    v = torch.tensor(
        [
            [-0.02, -0.02, 0.02],
            [0.02, -0.02, 0.02],
            [0.02, 0.02, 0.02],
            [-0.02, 0.02, 0.02],
            [-0.02, -0.02, 0.04],
            [0.02, -0.02, 0.04],
            [0.02, 0.02, 0.04],
            [-0.02, 0.02, 0.04],
        ],
        dtype=torch.float64,
        device=device,
    )
    c = torch.tensor(
        [[0, 1, 2, 6], [0, 2, 3, 6], [0, 3, 7, 6], [0, 7, 4, 6], [0, 4, 5, 6], [0, 5, 1, 6]],
        device=device,
    )
    q = torch.tensor(
        [[0.006, -0.003, 0.06], [-0.008, 0.003, 0.03]], dtype=torch.float64, device=device
    )
    x = torch.tensor([-0.002, 0.001], dtype=torch.float64, device=device)
    return v, c, q, x


def evaluate(v, c, q, x, speed=1580.0):
    return MyocardialPaths(v, c, backend="boundary", myocardial_speed_m_s=speed)(q, x)


def test_path_cpu_gradcheck_and_exact_forward():
    v, c, q, x = geometry()
    reference = evaluate(v, c, q, x)
    inputs = [a.requires_grad_() for a in (v, q, x)]
    speed = torch.tensor(1580.0, dtype=torch.float64, requires_grad=True)
    assert torch.equal(reference, evaluate(v, c, q, x, speed))
    # Scale seconds to a convenient loss magnitude, leaving the equations intact.
    assert torch.autograd.gradcheck(
        lambda v, q, x, s: evaluate(v, c, q, x, s) * 1e6,
        (*inputs, speed),
        eps=1e-7,
        atol=2e-6,
        rtol=1e-5,
    )


def test_speed_gradient_at_zero_contrast():
    v, c, q, x = geometry()
    speed = torch.tensor(1540.0, dtype=torch.float64, requires_grad=True)
    out = evaluate(v, c, q, x, speed)
    out.sum().backward()
    chord = MyocardialPaths(v, c, backend="boundary").boundary._forward(q, x, unit_contrast=True)
    assert torch.count_nonzero(out) == 0
    torch.testing.assert_close(speed.grad, -chord.sum() / speed.detach() ** 2)


def test_fp32_speed_keeps_reference_slowness_precision_and_inference_works():
    v, c, q, x = geometry()
    speed = torch.tensor(1580.0, requires_grad=True)
    reference = evaluate(v, c, q, x)
    assert torch.equal(reference, evaluate(v, c, q, x, speed))
    with torch.inference_mode():
        iv, ic, iq, ix = geometry()
        assert torch.equal(reference, evaluate(iv, ic, iq, ix))


def test_stale_geometry_and_nondifferentiable_events_are_explicit():
    v, c, q, x = geometry()
    provider = MyocardialPaths(v, c, backend="boundary")
    v.add_(0.001)
    with pytest.raises(RuntimeError, match="rebuild"):
        provider(q, x)
    v, c, _, _ = geometry()
    q = torch.tensor([[0.0, 0.0, 0.06]], dtype=torch.float64, requires_grad=True)
    out = evaluate(v, c, q, torch.zeros(1, dtype=torch.float64))
    with pytest.raises(RuntimeError, match="undefined"):
        out.sum().backward()


def test_sampled_path_backend_rejects_silent_gradient_loss():
    v, c, q, x = geometry()
    q.requires_grad_()
    with pytest.raises(NotImplementedError, match="boundary"):
        MyocardialPaths(v, c, backend="tetrahedral")(q, x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA path adjoint requires a GPU")
def test_cuda_path_adjoint_matches_independent_cpu_geometry_gradient():
    pytest.importorskip("cupy")
    v, c, q, x = geometry()
    inputs = [a.requires_grad_() for a in (v, q, x)]
    weights = torch.tensor([[1.0, -0.3], [0.7, 1.2]], dtype=torch.float64)
    reference = torch.autograd.grad((evaluate(v, c, q, x) * weights * 1e6).sum(), inputs)
    gv, gc, gq, gx = geometry("cuda")
    gpu_inputs = [a.requires_grad_() for a in (gv, gq, gx)]
    out = evaluate(gv, gc, gq, gx)
    with torch.no_grad():
        assert torch.equal(out, evaluate(gv, gc, gq, gx))
    gradient = torch.autograd.grad((out * weights.cuda() * 1e6).sum(), gpu_inputs)
    for actual, expected in zip(gradient, reference, strict=True):
        torch.testing.assert_close(actual.cpu(), expected, rtol=2e-6, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA path capacity retry requires a GPU")
def test_cuda_crossing_capacity_retry_does_not_double_accumulate():
    pytest.importorskip("cupy")
    v, c, _, x = geometry()
    vertices = torch.cat([v + v.new_tensor([0, 0, 0.04 * i]) for i in range(17)])
    cells = torch.cat([c + len(v) * i for i in range(17)])
    # A 34-crossing ray, a miss, and a source inside the first cube share chunks.
    q = torch.tensor(
        [[0.006, -0.003, 0.7], [0.5, 0.3, 0.06], [0.006, -0.003, 0.03]], dtype=torch.float64
    )
    inputs = [a.requires_grad_() for a in (vertices, q, x)]
    weights = torch.tensor([[0.3, 0.8], [1.0, -0.2], [0.7, 1.2]], dtype=torch.float64)
    expected = torch.autograd.grad((evaluate(vertices, cells, q, x) * weights * 1e6).sum(), inputs)
    gpu_inputs = [a.detach().cuda().requires_grad_() for a in inputs]
    gv, gq, gx = gpu_inputs
    provider = MyocardialPaths(gv, cells.cuda(), backend="boundary")
    provider.boundary.chunk = 3
    output = provider(gq, gx)
    actual = torch.autograd.grad((output * weights.cuda() * 1e6).sum(), gpu_inputs)
    for a, b in zip(actual, expected, strict=True):
        torch.testing.assert_close(a.cpu(), b, rtol=5e-6, atol=1e-8)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA boundary gradient required")
@pytest.mark.parametrize("all_zero", [False, True])
def test_zero_path_cotangents_skip_replay_without_changing_gradients(all_zero):
    v, c, q, x = geometry("cuda:0")
    results = []
    for skip in (False, True):
        vv, qq, xx = (t.clone().requires_grad_() for t in (v, q, x))
        paths = MyocardialPaths(vv, c, backend="boundary")
        paths.boundary.gradient_skip_zero = skip
        values = paths(qq, xx)
        weight = torch.zeros_like(values)
        if not all_zero:
            weight[0, 0] = 1
        results.append(torch.autograd.grad(values, (qq, xx, vv), weight))
    for old, new in zip(*results, strict=True):
        torch.testing.assert_close(new, old, rtol=1e-13, atol=1e-20)
