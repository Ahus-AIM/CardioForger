"""The complete fixed-basis reconstruction and downstream gradient chain."""

import pytest
import torch
import torch.nn.functional as F

from cardioforger.imaging.mr.tensor_pd_basis import PreparedProtonDensityBasis


def prepared(dtype=torch.complex128, device="cpu"):
    generator = torch.Generator(device=device).manual_seed(29)
    arrays = [
        torch.randn(2, 3, 6, 8, dtype=dtype, device=device, generator=generator) for _ in range(5)
    ]
    reference = sum(arrays)
    basis = PreparedProtonDensityBasis(
        reference,
        {"blood": arrays[0], "fat": arrays[1], "myocardium": arrays[2]},
        {"blood": 0.85, "fat": 0.9, "myocardium": 0.8},
        arrays[3],
        0.03,
    )
    return basis, reference, arrays


def test_baseline_reproduces_saved_acquisition_exactly():
    basis, reference, _ = prepared()
    result = basis(**basis.controls())
    assert torch.equal(result.kspace, reference)
    expected = torch.fft.ifft2(reference, norm="ortho").abs().square().sum(0).sqrt()
    torch.testing.assert_close(result.cine, expected, rtol=0, atol=0)


def test_joint_density_noise_matches_independent_component_assembly():
    basis, _, arrays = prepared()
    ratios = torch.tensor([0.83, 1.09, 1.17], dtype=torch.float64)
    pd = basis.controls()["pd_relative"] * ratios
    result = basis(pd, torch.tensor(0.03 * 1.31, dtype=torch.float64))
    expected = (
        ratios[0] * arrays[0]
        + ratios[1] * arrays[1]
        + ratios[2] * arrays[2]
        + ratios[2] * 1.31 * arrays[3]
        + arrays[4]
    )
    torch.testing.assert_close(result.kspace, expected)


def test_material_and_noise_gradcheck_through_complex_fft_and_rss():
    basis, _, _ = prepared()
    controls = basis.controls()
    pd = controls["pd_relative"].requires_grad_()
    noise = controls["noise_relative"].requires_grad_()
    assert torch.autograd.gradcheck(lambda p, n: basis(p, n).cine, (pd, noise))


def test_frozen_segmentation_network_backpropagates_to_renderer_controls():
    basis, _, _ = prepared()
    model = torch.nn.Conv2d(1, 4, 1, dtype=torch.float64).eval().requires_grad_(False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([0.1, -0.2, 0.3, -0.4]).reshape(4, 1, 1, 1))
        model.bias.zero_()
    controls = basis.controls()
    pd = controls["pd_relative"].requires_grad_()
    noise = controls["noise_relative"]
    target = torch.arange(3 * 6 * 8).reshape(3, 6, 8) % 4

    def loss(p):
        return F.cross_entropy(model(basis(p, noise).cine[:, None]), target)

    original = loss(pd)
    (gradient,) = torch.autograd.grad(original, pd)
    assert torch.isfinite(gradient).all() and gradient.abs().max() > 0
    assert loss(pd - 1e-3 * gradient) < original
    assert all(p.grad is None and not p.requires_grad for p in model.parameters())


def test_phase_selection_matches_full_result_and_gradients():
    basis, _, _ = prepared()
    controls = basis.controls()
    controls["pd_relative"].requires_grad_()
    indices = [2, 0, 2]
    result = basis(**controls, phase_indices=indices)
    expected = basis(**controls).cine[indices]
    torch.testing.assert_close(result.cine, expected)
    grad = torch.autograd.grad(result.cine.sum(), controls["pd_relative"])[0]
    expected_grad = torch.autograd.grad(expected.sum(), controls["pd_relative"])[0]
    torch.testing.assert_close(grad, expected_grad)


def test_preparation_owns_source_and_detects_internal_mutation():
    basis, reference, arrays = prepared()
    expected = basis(**basis.controls()).kspace.clone()
    reference.zero_()
    arrays[0].zero_()
    torch.testing.assert_close(basis(**basis.controls()).kspace, expected)
    basis._buffers["blood"].add_(1)
    with pytest.raises(RuntimeError, match="mutated"):
        basis(**basis.controls())


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1.0])
def test_invalid_controls_fail_recoverably(value):
    basis, _, _ = prepared()
    controls = basis.controls()
    controls["noise_relative"] = torch.tensor(value)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        basis(**controls)


def test_invalid_phase_selection_rejected():
    basis, _, _ = prepared()
    with pytest.raises(ValueError, match="Phase selection"):
        basis(**basis.controls(), phase_indices=[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable for stream handoff")
def test_cuda_preparation_and_fit_on_separate_streams():
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    with torch.cuda.stream(producer):
        basis, _, _ = prepared(torch.complex64, "cuda:0")
        controls = basis.controls()
    consumer.wait_stream(producer)
    with torch.cuda.stream(consumer):
        pd = controls["pd_relative"].requires_grad_()
        result = basis(pd, controls["noise_relative"])
        gradient = torch.autograd.grad(result.cine.square().mean(), pd)[0]
    consumer.synchronize()
    assert torch.isfinite(gradient).all()


@pytest.mark.parametrize("value", [0.0, -1.0, 1.001])
def test_original_material_density_domain_is_preserved(value):
    basis, _, _ = prepared()
    controls = basis.controls()
    controls["pd_relative"][0] = value
    with pytest.raises(
        ValueError,
        match=r"nonnegative|\(0, 1\]",
    ):
        basis(**controls)
