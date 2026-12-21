"""First-order FDK projection VJP with geometry recomputation and bounded storage."""

import torch
import torch.nn.functional as F
from torch.autograd.function import once_differentiable


def filter_transpose(gradient, acquisition, window="ram-lak", column_weights=None):
    """Transpose crop/convolution/pad, then cosine and redundancy weighting.

    The real even ramp response makes the zero-padded convolution self-adjoint.
    Weights belong after that convolution in the transpose.
    """
    from cardioforger.imaging.ct.reconstruction import (
        detector_cosine_weight,
        ramp_kernel_response,
    )

    cols = gradient.shape[-1]
    padded = 1 << (2 * cols - 1).bit_length()
    scale = acquisition.source_to_isocenter_m / acquisition.source_to_detector_m
    response = ramp_kernel_response(
        padded, acquisition.detector_pitch_m[0] * scale, window, gradient.device
    )
    spectrum = torch.fft.fft(F.pad(gradient.double(), (0, padded - cols)), dim=-1)
    result = torch.fft.ifft(spectrum * response[None, :], dim=-1).real[..., :cols]
    if column_weights is not None:
        result = result * column_weights[..., None, :]
    return result * detector_cosine_weight(acquisition, gradient.device)


class _FDK(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx, projections, acquisition, grid, window, selected, voxel_budget, weights, precision
    ):
        from cardioforger.imaging.ct.projector import detector_coordinates
        from cardioforger.imaging.ct.reconstruction import WEIGHTS, fdk

        selected = (
            torch.ones(acquisition.projections, dtype=torch.bool)
            if selected is None
            else torch.as_tensor(selected, dtype=torch.bool).cpu().clone()
        )
        u, _ = detector_coordinates(acquisition, projections.device)
        gamma = torch.atan(u / acquisition.source_to_detector_m)
        if isinstance(weights, str) and weights not in WEIGHTS:
            raise ValueError(f"weights must be one of {tuple(WEIGHTS)}")
        weight_fn = WEIGHTS[weights] if isinstance(weights, str) else weights
        column_weights, factor = weight_fn(
            acquisition.angles_rad, selected.numpy(), acquisition, gamma
        )
        if column_weights is not None and column_weights.requires_grad:
            raise ValueError(
                "native_grad FDK differentiates projections only; weights must be fixed"
            )
        ctx.save_for_backward(*(() if column_weights is None else (column_weights,)))
        ctx.operator_data = (
            acquisition,
            grid,
            window,
            selected,
            factor,
            precision,
            projections.dtype,
        )
        return fdk(
            projections.detach(),
            acquisition,
            grid,
            window,
            selected,
            voxel_budget,
            lambda *args: (column_weights, factor),
            backend="fused",
            precision=precision,
        )

    @staticmethod
    @once_differentiable
    def backward(ctx, gradient):
        from cardioforger.imaging.ct.projector_cuda import check_atomic_backward
        from cardioforger.imaging.ct.reconstruction_cuda import (
            backproject_transpose_batch,
            view_batches,
        )

        check_atomic_backward()
        acquisition, grid, window, selected, factor, precision, dtype = ctx.operator_data
        saved = ctx.saved_tensors
        weights = saved[0] if saved else None
        device = gradient.device
        axes = tuple(grid.centres_1d(i, device) - acquisition.isocenter_m[i] for i in range(3))
        if precision == "float32":
            axes = (*axes[:2], axes[2].float())
        # Reverse the original separate final multiplications in their arithmetic dtype.
        working_dtype = torch.float64 if precision == "float64" else torch.float32
        cotangent = gradient.to(working_dtype) * factor
        cotangent = cotangent * acquisition.angular_step_rad
        result = torch.zeros(
            (acquisition.projections, acquisition.detector_rows, acquisition.detector_cols),
            dtype=dtype,
            device=device,
        )
        for views, directions in view_batches(acquisition, grid, selected, device):
            detector = backproject_transpose_batch(
                cotangent, axes, acquisition, directions, precision
            )
            filtered = filter_transpose(
                detector,
                acquisition,
                window,
                None if weights is None else weights.index_select(0, views),
            )
            result.index_copy_(0, views, filtered.to(dtype))
        return result, None, None, None, None, None, None, None


def fdk(projections, acquisition, grid, window, selected, voxel_budget, weights, precision):
    """Explicit CUDA FDK with a matched first-order projection derivative."""
    if not projections.is_cuda:
        raise ValueError("native_grad FDK execution requires CUDA")
    if type(projections) is not torch.Tensor or projections.layout != torch.strided:
        raise ValueError("native_grad FDK requires a native strided Torch tensor")
    if projections.is_conj() or projections.is_neg():
        raise ValueError("native_grad FDK requires resolved tensor view bits")
    if projections.dtype not in (torch.float32, torch.float64):
        raise ValueError("native_grad FDK requires float32 or float64 projections")
    with torch.cuda.device(projections.device):
        if torch.cuda.is_current_stream_capturing():
            raise ValueError("native_grad FDK does not support CUDA graph capture")
    from cardioforger.imaging.ct.reconstruction import execution_precision

    if execution_precision(projections.detach(), acquisition, grid, precision) != precision:
        raise ValueError("native_grad FDK requires a supported native precision and grid domain")
    return _FDK.apply(
        projections, acquisition, grid, window, selected, voxel_budget, weights, precision
    )
