"""Chunked CT VJP versus the independent former full-cotangent operator."""

import dataclasses

import pytest
import torch
from test_imaging_ct_tensor_renderer import setup
from torch.autograd.function import once_differentiable

from cardioforger.imaging.ct import stream_projector_cuda, stream_scan, tensor_effects
from cardioforger.imaging.ct.effects import ExposureModel, ScatterModel
from cardioforger.imaging.ct.tensor_controls import (
    CTMaterialControls,
    CTScannerControls,
    control_scope,
)

cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="streamed CT adjoint CUDA qualification"
)


def full_transpose(basis, cotangent, shape):
    """Original transpose; no calls to the range-aware transpose."""
    g = basis.geometry
    result = torch.empty(shape, dtype=torch.float64, device=g.device)
    for row, (_frame, angles, slots, owners, cells, fields) in enumerate(basis.poses):
        result[row] = stream_projector_cuda.adjoint(
            owners,
            cells,
            fields,
            cotangent,
            g.prepared.grid,
            g.prepared.acquisition,
            angles,
            slots,
            materials=basis.materials,
        )
    return result


@once_differentiable
def full_backward(ctx, gradient, air_gradient):
    """Independent exact former backward, including one whole cotangent stack."""
    basis, acq = ctx.basis, ctx.basis.geometry.prepared.acquisition
    device = basis.geometry.device
    cotangent = torch.empty_like(ctx.integrals)
    with torch.enable_grad():
        leaves = [leaf.clone().requires_grad_() for leaf in ctx.leaves]
        controls = stream_scan._replace(ctx.scanner_controls, ctx.names, leaves)
        with control_scope():
            model = tensor_effects.build_spectrum(acq, controls, iodine=ctx.iodine, device=device)
            if stream_scan._fused(model, acq, controls):
                air = tensor_effects.scanner_value(acq, controls, "photons_per_ray", device=device)
                air = air * model.air_transmission
                channels = [model.water_ratio, model.bone_ratio]
                if model.iodine_ratio is not None:
                    channels.append(model.iodine_ratio)
                ratios, log_weights, air32 = stream_scan._spectral_inputs(model, air, ctx.integrals)
                with torch.no_grad():
                    logw, ratio = stream_projector_cuda.spectral_backward(
                        ctx.integrals,
                        gradient.detach().double().contiguous(),
                        ratios,
                        log_weights,
                        air32,
                        acq.exposure.samples,
                        cotangent,
                    )
                if any(v.requires_grad for v in (model.profile_log_weights, air, *channels)):
                    logw = logw.reshape(model.profile_log_weights.shape)
                    grad_air = (logw.sum(0) / air).reshape(air.shape)
                    if air_gradient is not None:
                        grad_air = grad_air + air_gradient
                    outputs = [(model.profile_log_weights, logw), (air, grad_air)]
                    outputs.extend(zip(channels, ratio, strict=True))
                    outputs = [(v, g) for v, g in outputs if v.requires_grad]
                    torch.autograd.backward([v for v, _ in outputs], [g for _, g in outputs])
                totals = [
                    torch.zeros_like(v) if v.grad is None else v.grad.detach() for v in leaves
                ]
            else:
                totals = [torch.zeros_like(v) for v in leaves]
                views = 0
                batch = 16 * acq.exposure.samples
                for first in range(0, len(ctx.integrals), batch):
                    values = ctx.integrals[first : first + batch].double().movedim(1, 0)
                    values.requires_grad_()
                    counts, air = stream_scan._counts(values, model, acq, controls)
                    loss = (counts * gradient[views : views + len(counts)]).sum()
                    if first == 0 and air_gradient is not None:
                        loss = loss + (air * air_gradient).sum()
                    grads = torch.autograd.grad(
                        loss, [values, *leaves], retain_graph=True, allow_unused=True
                    )
                    cotangent[first : first + batch] = grads[0].movedim(0, 1).float()
                    for i, value in enumerate(grads[1:]):
                        if value is not None:
                            totals[i] += value
                    views += len(counts)
    return (None, None, None, None, full_transpose(basis, cotangent, ctx.shape), *totals)


def geometries(samples, scatter=False, gated=False):
    renderer, prepared, frames = setup("cuda:0", gating=gated)
    acq = dataclasses.replace(
        prepared.acquisition,
        projections=37,
        exposure=ExposureModel(0 if samples == 1 else 0.0005, samples),
        scatter=ScatterModel(0.1 if scatter else 0, 0.004),
    )
    prepared = dataclasses.replace(prepared, acquisition=acq)
    streamed = renderer.prepare_tensor(prepared, frames, max_cache_bytes=0)
    direct = renderer.prepare_tensor(prepared, frames, cache_basis=False)
    streamed.prepare_basis()
    assert len(streamed._stream.poses) > 1
    assert len(streamed._slot_ids) > 16 * samples
    return streamed, direct


def control_gradient(geometry):
    v = torch.tensor(
        [57.0, 3.5, 5.5, 4.3, 0.9, 0.3, 2e5],
        dtype=torch.float64,
        device="cuda:0",
        requires_grad=True,
    )
    material = CTMaterialControls(
        hu_by_role={"myocardium": v[0]}, iodine_mg_ml_by_role={"myocardium": v[1]}
    )
    scanner = CTScannerControls(
        filtration_mm_al=v[2],
        bowtie_mm_al=v[3],
        heel_mm_al=v[4],
        blur_sigma_px=v[5],
        photons_per_ray=v[6],
    )
    result = geometry.render(material, scanner)
    weight = torch.linspace(0.1, 1.0, result.reconstruction_hu.numel(), device="cuda:0").reshape_as(
        result.reconstruction_hu
    )
    objective = (result.reconstruction_hu * weight).mean() + result.air_reference.mean() * 0.03125
    return torch.autograd.grad(objective, v)[0]


@cuda
@pytest.mark.parametrize(
    "samples,scatter,gated",
    [(1, False, False), (2, False, False), (3, False, True), (3, True, False)],
)
def test_chunked_physical_scanner_gradients_match_full_oracle_and_direct(
    monkeypatch, samples, scatter, gated
):
    streamed, direct = geometries(samples, scatter, gated)
    actual = control_gradient(streamed)
    with monkeypatch.context() as patch:
        patch.setattr(stream_scan._Scan, "backward", staticmethod(full_backward))
        old = control_gradient(streamed)
    reference = control_gradient(direct)
    torch.testing.assert_close(actual, old, rtol=5e-5, atol=1e-9)
    torch.testing.assert_close(actual, reference, rtol=5e-5, atol=1e-9)


@cuda
def test_texture_coefficient_adjoint_across_interleaved_pose_slot_chunks():
    geometry, _ = geometries(3)
    basis = geometry._stream
    geometry._texture_roles = ("myocardium",)
    poses = []
    for frame, angles, slots, owners, _cells, _fields in basis.poses:
        field = torch.linspace(-0.02, 0.02, owners.numel(), device=owners.device).reshape_as(owners)
        owners = (owners | stream_projector_cuda.TEXTURE_FLAG).contiguous()
        poses.append(
            (
                frame,
                angles,
                slots,
                owners,
                stream_projector_cuda.uniform_cells(owners),
                field[None].contiguous(),
            )
        )
    basis.poses = poses
    shape = (len(poses), 3, basis.materials + 1)
    generator = torch.Generator(device="cuda:0").manual_seed(47)
    cotangent = torch.randn(len(geometry._slot_ids), 3, 3, 7, device="cuda:0", generator=generator)
    actual = torch.zeros(shape, dtype=torch.float64, device="cuda:0")
    batch = 16 * geometry.prepared.acquisition.exposure.samples
    for first in range(0, len(cotangent), batch):
        actual += basis.transpose(cotangent[first : first + batch], shape, first)
    expected = full_transpose(basis, cotangent, shape)
    torch.testing.assert_close(actual, expected, rtol=5e-5, atol=1e-9)


def test_pose_slot_chunk_remapping_on_cpu(monkeypatch):
    from types import SimpleNamespace

    basis = stream_scan.StreamedBasis.__new__(stream_scan.StreamedBasis)
    basis.host_storage = False
    acq = SimpleNamespace()
    basis.geometry = SimpleNamespace(
        device="cpu",
        prepared=SimpleNamespace(grid=None, acquisition=acq),
        _slot_ids=list(range(12)),
    )
    basis.materials = 1
    basis.pose_slots = [(0, 3, 5, 8, 11), (1, 2, 4, 6, 7, 9, 10)]
    basis.poses = [
        (row, [float(i + 1) for i in slots], torch.tensor(slots), None, None, [])
        for row, slots in enumerate(basis.pose_slots)
    ]

    def adjoint(owners, cells, fields, cotangent, grid, acquisition, angles, slots, **kwargs):
        weight = torch.tensor(angles, dtype=torch.float64)[:, None, None, None]
        return (cotangent[slots].double() * weight).sum((0, 2, 3))[:, None]

    monkeypatch.setattr(stream_projector_cuda, "adjoint", adjoint)
    cotangent = torch.arange(24.0).reshape(12, 2, 1, 1)
    expected = full_transpose(basis, cotangent, (2, 2, 1))
    actual = sum(
        basis.transpose(cotangent[first : first + 3], (2, 2, 1), first) for first in range(0, 12, 3)
    )
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
