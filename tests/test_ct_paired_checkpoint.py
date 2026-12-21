"""Nonreentrant paired CT recomputation retains native equations and gradients."""

import pytest
import torch
from test_imaging_ct_tensor_renderer import setup
from torch.utils import checkpoint as checkpoint_module

from cardioforger.imaging.ct import tensor_effects, tensor_renderer
from cardioforger.imaging.ct.tensor_controls import CTMaterialControls, CTScannerControls


@pytest.mark.parametrize("rich,second_order", [(False, False), (True, False), (True, True)])
def test_paired_checkpoint_matches_direct_forward_and_eligible_gradients(
    monkeypatch, rich, second_order
):
    if second_order:
        # Native/reference FDK grid_sample has no double backward. Use an independent linear
        # reconstruction oracle to check water's gradgrad.
        monkeypatch.setattr(
            tensor_renderer.reconstruction,
            "fdk",
            lambda projections, acq, grid, *args, **kwargs: projections.mean().expand(grid.shape),
        )
    renderer, prepared, frames = setup(rich=rich)
    geometry = renderer.prepare_tensor(prepared, frames)
    original = checkpoint_module.checkpoint

    def evaluate(checkpointed):
        monkeypatch.setattr(
            checkpoint_module,
            "checkpoint",
            original if checkpointed else lambda fn, *args, **kwargs: fn(*args),
        )
        hu, gain, filtration, blur = [
            torch.tensor(v, dtype=torch.float64, requires_grad=True)
            for v in [45.0, 0.01, 6.0, 0.41]
        ]
        result = geometry.render(
            CTMaterialControls(hu_by_role={"myocardium": hu}),
            CTScannerControls(filtration_mm_al=filtration if rich else None, blur_sigma_px=blur),
            counts_transform=lambda x: x * gain.exp(),
        )
        objective = (
            result.reconstruction_hu - result.fidelity_reference_hu
        ).square().mean() + result.reconstruction_hu.square().mean() * 0.001
        leaves = (hu, gain, filtration, blur)
        first = torch.autograd.grad(objective, leaves, create_graph=second_order, allow_unused=True)
        active = [g for g in first if g is not None and g.requires_grad]
        second = (
            torch.autograd.grad(sum(g.sum() for g in active), leaves, allow_unused=True)
            if second_order
            else ()
        )
        return result, first, second

    checkpointed = evaluate(True)
    direct = evaluate(False)
    assert torch.equal(checkpointed[0].reconstruction_hu, direct[0].reconstruction_hu)
    assert torch.equal(checkpointed[0].fidelity_reference_hu, direct[0].fidelity_reference_hu)
    for actual, expected in zip(checkpointed[1:], direct[1:], strict=True):
        for a, e in zip(actual, expected, strict=True):
            if e is None:
                assert a is None
            else:
                torch.testing.assert_close(a, e, rtol=1e-10, atol=1e-10)


def test_recompute_restores_forward_math_and_gaussian_policy(monkeypatch):
    renderer, prepared, frames = setup()
    geometry = renderer.prepare_tensor(prepared, frames)
    records = []
    original = tensor_effects._paired_water_linearise

    def observed(*args, **kwargs):
        records.append(
            (
                torch.get_float32_matmul_precision(),
                torch.backends.cuda.matmul.allow_tf32,
                torch.backends.cudnn.allow_tf32,
                tensor_effects._GAUSSIAN_PRECISION.get(),
                tensor_effects._GAUSSIAN_EXECUTION.get(),
            )
        )
        return original(*args, **kwargs)

    monkeypatch.setattr(tensor_effects, "_paired_water_linearise", observed)
    before = (
        torch.get_float32_matmul_precision(),
        torch.backends.cuda.matmul.allow_tf32,
        torch.backends.cudnn.allow_tf32,
    )
    gain = torch.tensor(0.01, requires_grad=True)
    with tensor_effects.gaussian_execution("torch"):
        result = geometry.render(counts_transform=lambda x: x * gain.exp())
    forward = list(records)
    try:
        torch.set_float32_matmul_precision("medium")
        torch.backends.cudnn.allow_tf32 = not before[2]
        backward_policy = (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        )
        with (
            tensor_effects.gaussian_precision("float32"),
            tensor_effects.gaussian_execution("auto"),
        ):
            torch.autograd.grad(
                result.reconstruction_hu.sum() + result.fidelity_reference_hu.sum(), gain
            )
            assert tensor_effects._GAUSSIAN_PRECISION.get() == "float32"
            assert tensor_effects._GAUSSIAN_EXECUTION.get() == "auto"
        assert len(records) > len(forward)
        assert all(x in forward for x in records[len(forward) :])
        assert (
            torch.get_float32_matmul_precision(),
            torch.backends.cuda.matmul.allow_tf32,
            torch.backends.cudnn.allow_tf32,
        ) == backward_policy
    finally:
        torch.set_float32_matmul_precision(before[0])
        torch.backends.cuda.matmul.allow_tf32 = before[1]
        torch.backends.cudnn.allow_tf32 = before[2]


def test_default_detector_does_not_enter_paired_checkpoint(monkeypatch):
    renderer, prepared, frames = setup()
    geometry = renderer.prepare_tensor(prepared, frames)

    def forbidden(*args, **kwargs):
        raise AssertionError("default path must retain original execution")

    monkeypatch.setattr(tensor_renderer, "_checkpoint_paired_reconstruction", forbidden)
    result = geometry.render()
    assert result.fidelity_reference_hu is None


def test_auto_precision_uses_post_water_storage_and_shared_physical_policy(monkeypatch):
    import numpy as np

    renderer, prepared, frames = setup()
    monkeypatch.setattr(renderer, "fdk_precision", "auto")
    geometry = renderer.prepare_tensor(prepared, frames)
    original_water = tensor_effects._paired_water_linearise
    original_fdk = tensor_renderer.reconstruction.fdk
    chosen = []

    def water_with_external_storage(*args, **kwargs):
        output = original_water(*args, **kwargs)
        return torch.from_numpy(np.array(output.detach().numpy(), copy=True))

    def precision_from_storage(projection, *args):
        assert not projection.untyped_storage().resizable()
        chosen.append("post-water")
        return "mixed"

    def record_fdk(*args, **kwargs):
        assert kwargs["precision"] == "mixed"
        return original_fdk(*args, **kwargs)

    monkeypatch.setattr(tensor_effects, "_paired_water_linearise", water_with_external_storage)
    monkeypatch.setattr(
        tensor_renderer.reconstruction, "execution_precision", precision_from_storage
    )
    monkeypatch.setattr(tensor_renderer.reconstruction, "fdk", record_fdk)
    result = geometry.render(counts_transform=lambda x: x)
    assert chosen == ["post-water"]
    assert result.fidelity_reference_hu is not None


def test_native_fdk_saved_weights_unpack_once_under_nonreentrant_checkpoint(monkeypatch):
    from test_imaging_ct_reconstruction_cuda import acquisition

    from cardioforger.imaging.ct import (
        projector_cuda,
        reconstruction_autograd,
        reconstruction_cuda,
    )
    from cardioforger.imaging.volume import VoxelGrid

    acq = acquisition(3, 5)
    grid = VoxelGrid((-0.01,) * 3, 0.01, (2, 2, 2))
    weights = torch.ones(acq.projections, acq.detector_cols, dtype=torch.float64)

    def fixed_weights(*args):
        return weights, 1.0

    # Exercise the actual native autograd Function/checkpoint protocol on CPU;
    # independent linear operators replace only CUDA kernels for this regression.
    monkeypatch.setattr(projector_cuda, "check_atomic_backward", lambda: None)
    monkeypatch.setattr(
        tensor_renderer.reconstruction,
        "fdk",
        lambda projections, *args, **kwargs: (
            projections.sum().expand(grid.shape) * acq.angular_step_rad
        ),
    )
    monkeypatch.setattr(
        reconstruction_cuda,
        "backproject_transpose_batch",
        lambda cotangent, axes, acquisition, directions, precision: cotangent.sum().expand(
            len(directions), acquisition.detector_rows, acquisition.detector_cols
        ),
    )
    monkeypatch.setattr(reconstruction_autograd, "filter_transpose", lambda values, *args: values)
    projections = torch.ones(
        acq.projections,
        acq.detector_rows,
        acq.detector_cols,
        dtype=torch.float64,
        requires_grad=True,
    )

    def function(values):
        return reconstruction_autograd._FDK.apply(
            values,
            acq,
            grid,
            "ram-lak",
            None,
            1 << 22,
            fixed_weights,
            "float64",
        )

    result = checkpoint_module.checkpoint(function, projections, use_reentrant=False)
    gradient = torch.autograd.grad(result.sum(), projections)[0]
    expected = torch.full_like(projections, 8 * acq.angular_step_rad)
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
