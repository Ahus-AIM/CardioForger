"""Streamed oversized CT basis against the direct volume reference and its own transpose."""

import dataclasses

import numpy as np
import pytest
import torch
from test_imaging_ct_tensor_renderer import setup

from cardioforger.imaging.ct import stream_projector_cuda, tensor_effects
from cardioforger.imaging.ct.effects import ScatterModel
from cardioforger.imaging.ct.spectrum import SpatialWaterLinearisation, build_spectrum
from cardioforger.imaging.ct.tensor_controls import CTMaterialControls, CTScannerControls

cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="streamed CT requires CUDA")


def geometries(scatter):
    renderer, prepared, frames = setup("cuda:0")
    if not scatter:
        acquisition = dataclasses.replace(prepared.acquisition, scatter=ScatterModel())
        prepared = dataclasses.replace(prepared, acquisition=acquisition)
    streamed = renderer.prepare_tensor(prepared, frames, max_cache_bytes=0)
    direct = renderer.prepare_tensor(prepared, frames, cache_basis=False)
    streamed.prepare_basis()
    assert streamed.stats()["cache_execution"] == "streamed"
    assert streamed.stats()["cache_bytes"] == 0
    return streamed, direct


@cuda
@pytest.mark.parametrize("scatter", [False, True])
def test_streamed_outputs_match_direct(scatter):
    streamed, direct = geometries(scatter)
    a, b = streamed.render(), direct.render()
    torch.testing.assert_close(a.expected_counts, b.expected_counts, rtol=1e-6, atol=1e-3)
    torch.testing.assert_close(a.projections, b.projections, rtol=1e-6, atol=1e-6)
    torch.testing.assert_close(a.reconstruction_hu, b.reconstruction_hu, rtol=1e-5, atol=0.01)


@cuda
@pytest.mark.parametrize("scatter", [False, True])
def test_streamed_control_gradients_match_direct(scatter):
    streamed, direct = geometries(scatter)
    gradients = []
    for geometry in (streamed, direct):
        values = torch.tensor(
            [57.0, 3.5, 5.5, 4.3, 0.9, 0.3, 2e5],
            device="cuda:0",
            dtype=torch.float64,
            requires_grad=True,
        )
        material = CTMaterialControls(
            hu_by_role={"myocardium": values[0]},
            iodine_mg_ml_by_role={"myocardium": values[1]},
        )
        scanner = CTScannerControls(
            filtration_mm_al=values[2],
            bowtie_mm_al=values[3],
            heel_mm_al=values[4],
            blur_sigma_px=values[5],
            photons_per_ray=values[6],
        )
        image = geometry.render(material, scanner).reconstruction_hu
        loss = image * torch.linspace(0.1, 1, image.numel(), device="cuda:0").reshape(image.shape)
        gradients.append(torch.autograd.grad(loss.mean(), values)[0])
    # The blur derivative cancels strongly, so FP32 integrals set its 3e-5 relative floor.
    torch.testing.assert_close(gradients[0], gradients[1], rtol=5e-5, atol=1e-9)


@cuda
def test_streamed_repeats_and_changed_controls_keep_one_build():
    streamed, direct = geometries(False)
    for hu in (45.0, 80.0):
        controls = CTMaterialControls(
            hu_by_role={"myocardium": torch.tensor(hu, dtype=torch.float64, device="cuda:0")}
        )
        torch.testing.assert_close(
            streamed.render(controls).projections,
            direct.render(controls).projections,
            rtol=1e-6,
            atol=1e-6,
        )
    assert streamed.stats()["builds"] == 1


@cuda
def test_uniform_cells_match_brute_force():
    owners = torch.randint(0, 3, (6, 5, 4), dtype=torch.uint8, device="cuda:0")
    owners[1:4, 1:4, :] = 7
    owners[2, 2, 2] = 7 | stream_projector_cuda.TEXTURE_FLAG
    cells = stream_projector_cuda.uniform_cells(owners).cpu().numpy()
    values = owners.cpu().numpy()
    for index in np.ndindex(values.shape):
        i, j, k = index
        expected = 255
        if i < 5 and j < 4 and k < 3:
            corners = values[i : i + 2, j : j + 2, k : k + 2]
            if (corners == corners.flat[0]).all() and corners.flat[0] < 128:
                expected = corners.flat[0]
        assert cells[index] == expected


@cuda
def test_streamed_operator_is_its_transpose():
    streamed, _ = geometries(False)
    basis = streamed._stream
    coefficients = torch.randn(
        len(basis.poses),
        3,
        basis.materials + len(streamed._texture_roles),
        device="cuda:0",
        dtype=torch.float64,
    )
    forward = basis.integrals(coefficients)
    cotangent = torch.randn_like(forward)
    left = (forward.double() * cotangent.double()).sum()
    right = (basis.transpose(cotangent, coefficients.shape) * coefficients).sum()
    assert abs(float(left - right)) <= 1e-5 * abs(float(left)) + 1e-5


def test_newton_water_inverse_matches_bisection_reference():
    _renderer, prepared, _ = setup()
    acq = prepared.acquisition
    model = tensor_effects.build_spectrum(acq, iodine=True, device="cpu")
    values = torch.linspace(0, 9, acq.detector_rows * acq.detector_cols, dtype=torch.float64)
    values = values.reshape(acq.detector_rows, acq.detector_cols).expand(2, -1, -1)
    reference = SpatialWaterLinearisation(
        build_spectrum(acq.kvp, acq.spectrum_bins, acq.filtration_mm_al, iodine=True),
        model.profile_weights,
    )(values)
    actual = tensor_effects.water_linearise(values, model, acq)
    torch.testing.assert_close(actual, reference, rtol=1e-12, atol=1e-12)


@cuda
@pytest.mark.parametrize("scatter", [False, True])
def test_host_pose_storage_preserves_images_and_control_gradients(monkeypatch, scatter):
    from cardioforger.imaging.ct import stream_scan

    monkeypatch.setattr(stream_scan, "_host_storage_required", lambda geometry: False)
    resident, _ = geometries(scatter)
    monkeypatch.setattr(stream_scan, "_host_storage_required", lambda geometry: True)
    host, _ = geometries(scatter)
    assert all(pose[3].device.type == "cpu" and pose[3].is_pinned() for pose in host._stream.poses)
    assert host.stats()["streamed_pose_storage"] == "host"
    outputs, gradients = [], []
    for geometry in (resident, host):
        hu = torch.tensor(57.0, dtype=torch.float64, device="cuda:0", requires_grad=True)
        blur = torch.tensor(0.3, dtype=torch.float64, device="cuda:0", requires_grad=True)
        result = geometry.render(
            CTMaterialControls(hu_by_role={"myocardium": hu}),
            CTScannerControls(blur_sigma_px=blur),
        )
        outputs.append(result.reconstruction_hu.detach())
        gradients.append(
            torch.stack(torch.autograd.grad(result.reconstruction_hu.square().mean(), (hu, blur)))
        )
    torch.testing.assert_close(outputs[0], outputs[1], rtol=0, atol=0)
    torch.testing.assert_close(gradients[0], gradients[1], rtol=1e-12, atol=1e-12)


@cuda
def test_host_pose_storage_preserves_nonzero_texture_integrals_and_transpose():
    from cardioforger.imaging.ct import stream_scan

    geometry, _ = geometries(False)
    basis = geometry._stream
    generator = torch.Generator(device="cuda:0").manual_seed(19)
    poses = []
    for frame, angles, slots, owners, _cells, _fields in basis.poses:
        owners = owners | stream_projector_cuda.TEXTURE_FLAG
        fields = torch.randn((1, *owners.shape), device="cuda:0", generator=generator)
        cells = stream_projector_cuda.uniform_cells(owners)
        poses.append((frame, angles, slots, owners, cells, fields))
    basis.poses = poses
    coefficients = torch.randn(
        len(poses), 3, basis.materials + 1, device="cuda:0", generator=generator
    ).double()
    expected = basis.integrals(coefficients)
    cotangent = torch.randn(expected.shape, device="cuda:0", generator=generator)
    gradient = basis.transpose(cotangent, coefficients.shape)
    basis.poses = [
        (frame, angles, slots, *(stream_scan._host_tensor(x) for x in (owners, cells, fields)))
        for frame, angles, slots, owners, cells, fields in poses
    ]
    basis.host_storage = True
    torch.testing.assert_close(basis.integrals(coefficients), expected, rtol=0, atol=0)
    torch.testing.assert_close(
        basis.transpose(cotangent, coefficients.shape), gradient, rtol=0, atol=0
    )
